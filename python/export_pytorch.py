"""Export trained PyTorch models to .nnp files that neuralnet (C++) can load and run.

    from export_pytorch import export_model, export_test_vectors
    export_model(model, "model.nnp", input_shape=[-1, 3, 224, 224], metadata={"task": "photos"})
    export_test_vectors(model, "model_test.nnp", X_test[:16])   # then: neuralnet check model.nnp model_test.nnp

export_model reads the model's structure with torch.fx, so it takes nn.Sequential and ordinary
nn.Module classes with shortcuts and branches (ResNet, MobileNetV2/V3, EfficientNet, YOLO-style
detectors). Supported pieces:

    modules     Linear, Conv1d/2d, BatchNorm1d/2d (folded into the conv before it), LayerNorm,
                MaxPool1d/2d, AvgPool1d/2d, Adaptive{Avg,Max}Pool1d/2d, Upsample, Embedding,
                LSTM/GRU/RNN (batch_first), Flatten, Dropout*, Identity, and the activations ReLU,
                ReLU6, LeakyReLU, Sigmoid, Tanh, SiLU, GELU, Hardswish, Hardsigmoid, Softmax
    in forward  + - * / (tensors, with broadcasting, or numbers), torch.cat, chunk, split,
                slicing (x[:, :4], x[..., 2:4], x[:, -1]), flatten, view/reshape, permute,
                transpose, squeeze/unsqueeze, mean over dims, exp, F.interpolate, F.adaptive_*_pool,
                F.relu & co., F.pad (constant), torchvision's stochastic depth (a no-op when running)

Sizes given to view/reshape are fixed at export (except the batch), so models that reshape should
be exported at the input size they will run at.

PyTorch's LSTM/GRU/RNN return (output, state), which nn.Sequential can't pass on, so build with
the drop-in LSTM/GRU/RNN classes here (batch_first=True, forward returns only the output):

    nn.Sequential(nn.Embedding(1000, 64), LSTM(64, 128), LastStep(), nn.Linear(128, 5))

Text models: export_transformer() takes a Hugging Face BERT / MiniLM / DistilBERT model (plain or
*ForSequenceClassification) plus its tokenizer; C++ then tokenizes and runs it.

Detectors: export_detection_test_vectors() and export_preprocess_test() write test files for the
detection pipeline (see docs/FORMAT.md).

Anything unsupported is refused with a clear message rather than exported into a file that would
run wrongly.
"""

import json
import math
import operator

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F
from torch.fx.passes.shape_prop import ShapeProp

from nnp_format import write_file

PRODUCER = "neuralnet export_pytorch 0.5.0 (torch %s)" % torch.__version__


# ---------------------------------------------------------------- helper modules for training

class LSTM(nn.LSTM):
    """nn.LSTM with batch_first=True whose forward returns only the output sequence."""

    def __init__(self, *args, **kwargs):
        kwargs["batch_first"] = True
        super().__init__(*args, **kwargs)

    def forward(self, x, hx=None):
        return super().forward(x, hx)[0]


class GRU(nn.GRU):
    """nn.GRU with batch_first=True whose forward returns only the output sequence."""

    def __init__(self, *args, **kwargs):
        kwargs["batch_first"] = True
        super().__init__(*args, **kwargs)

    def forward(self, x, hx=None):
        return super().forward(x, hx)[0]


class RNN(nn.RNN):
    """nn.RNN with batch_first=True whose forward returns only the output sequence."""

    def __init__(self, *args, **kwargs):
        kwargs["batch_first"] = True
        super().__init__(*args, **kwargs)

    def forward(self, x, hx=None):
        return super().forward(x, hx)[0]


class LastStep(nn.Module):
    """[batch, time, features] -> [batch, features]: the last time step."""

    def forward(self, x):
        return x[:, -1]


# ---------------------------------------------------------------- small helpers

def _f32(t):
    return t.detach().to("cpu", torch.float32).contiguous().numpy().astype("<f4").tobytes()


def _pair(v, dims):
    v = list(v) if isinstance(v, (tuple, list)) else [v] * dims
    if len(v) != dims:
        raise ValueError("expected %d values, got %r" % (dims, v))
    return [int(x) for x in v]


def _norm_dim(d, rank, what):
    d = int(d)
    d = d + rank if d < 0 else d
    if not 0 <= d < rank:
        raise ValueError("%s: dim %d doesn't fit a %d-D tensor" % (what, d, rank))
    return d


def _conv_padding(m, dims):
    if m.padding_mode != "zeros":
        raise NotImplementedError("%s: only zero padding is supported (padding_mode=%r)" % (type(m).__name__, m.padding_mode))
    if isinstance(m.padding, str):
        if m.padding == "valid":
            return [0] * dims
        pads = []
        for k, d in zip(_pair(m.kernel_size, dims), _pair(m.dilation, dims)):
            total = d * (k - 1)
            if total % 2:
                raise NotImplementedError("%s: padding='same' with an even kernel pads unevenly; use explicit padding" % type(m).__name__)
            pads.append(total // 2)
        return pads
    return _pair(m.padding, dims)


def _bn_scale_shift(bn):
    if bn.running_mean is None or bn.running_var is None:
        raise NotImplementedError("%s: track_running_stats=False can't be exported (no running statistics)" % type(bn).__name__)
    scale = 1.0 / torch.sqrt(bn.running_var.detach().double() + bn.eps)
    if bn.weight is not None:
        scale = scale * bn.weight.detach().double()
    shift = -bn.running_mean.detach().double() * scale
    if bn.bias is not None:
        shift = shift + bn.bias.detach().double()
    return scale, shift


def _upsample_entry(mode, size, scale_factor, align_corners, recompute, in_shape, out_shape):
    if mode not in ("nearest", "bilinear"):
        raise NotImplementedError("upsampling mode %r isn't supported (nearest, bilinear)" % mode)
    if len(in_shape) != 4:
        raise NotImplementedError("only 2-D (image) upsampling is supported")
    entry = {"type": "upsample", "mode": mode}
    if mode == "bilinear":
        entry["align_corners"] = bool(align_corners)
    if scale_factor is not None and not recompute:
        entry["scale_factor"] = [float(s) for s in _pair_f(scale_factor)]
        return entry
    # A size: keep it scale-based when it is a whole multiple of the input, so other input sizes work.
    oh, ow, ih, iw = out_shape[2], out_shape[3], in_shape[2], in_shape[3]
    if size is None or isinstance(size, _Dynamic) or (isinstance(size, (list, tuple)) and any(isinstance(s, _Dynamic) for s in size)):
        if oh % ih == 0 and ow % iw == 0 and mode == "nearest":
            entry["scale_factor"] = [float(oh // ih), float(ow // iw)]
            return entry
    entry["size"] = [int(oh), int(ow)]
    return entry


def _pair_f(v):
    return list(v) if isinstance(v, (tuple, list)) else [v, v]


# ---------------------------------------------------------------- leaf modules -> neuralnet layers

_ACT_MODULES = [(nn.ReLU6, "relu6"), (nn.ReLU, "relu"), (nn.Sigmoid, "sigmoid"), (nn.Tanh, "tanh"), (nn.SiLU, "silu"),
                (nn.Hardswish, "hardswish"), (nn.Hardsigmoid, "hardsigmoid")]
_PASS_MODULES = (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout, nn.Identity)
_LEAF = (nn.Linear, nn.Conv1d, nn.Conv2d, nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm, nn.MaxPool1d, nn.MaxPool2d,
         nn.AvgPool1d, nn.AvgPool2d, nn.AdaptiveAvgPool1d, nn.AdaptiveAvgPool2d, nn.AdaptiveMaxPool1d, nn.AdaptiveMaxPool2d,
         nn.Upsample, nn.Embedding, nn.LSTM, nn.GRU, nn.RNN, LastStep, nn.LeakyReLU, nn.GELU, nn.Softmax, nn.Flatten) \
    + tuple(c for c, _ in _ACT_MODULES) + _PASS_MODULES


def _module_layer(m, in_shape, out_shape):
    """One leaf module -> (entry, params). BatchNorm and pass-through modules are handled by the caller."""
    kind = type(m).__name__
    rank = len(in_shape)
    if isinstance(m, nn.Linear):
        b = m.bias if m.bias is not None else torch.zeros(m.out_features)
        return {"type": "dense", "in_features": m.in_features, "out_features": m.out_features}, \
            {"weight": m.weight.detach().t(), "bias": b}   # neuralnet uses [in, out]
    if isinstance(m, (nn.Conv1d, nn.Conv2d)):
        dims = 1 if isinstance(m, nn.Conv1d) else 2
        b = m.bias if m.bias is not None else torch.zeros(m.out_channels)
        return {"type": "conv%dd" % dims, "in_channels": m.in_channels, "out_channels": m.out_channels,
                "kernel_size": _pair(m.kernel_size, dims), "stride": _pair(m.stride, dims), "padding": _conv_padding(m, dims),
                "dilation": _pair(m.dilation, dims), "groups": m.groups}, {"weight": m.weight, "bias": b}
    if isinstance(m, nn.LayerNorm):
        if len(m.normalized_shape) != 1:
            raise NotImplementedError("LayerNorm: only normalising the last dimension is supported")
        n = m.normalized_shape[0]
        w = m.weight if m.weight is not None else torch.ones(n)
        b = m.bias if getattr(m, "bias", None) is not None else torch.zeros(n)
        return {"type": "layer_norm", "features": n, "eps": float(m.eps)}, {"weight": w, "bias": b}
    if isinstance(m, (nn.MaxPool1d, nn.MaxPool2d)):
        dims = 1 if isinstance(m, nn.MaxPool1d) else 2
        if m.return_indices:
            raise NotImplementedError("%s: return_indices isn't supported" % kind)
        return {"type": "max_pool%dd" % dims, "kernel_size": _pair(m.kernel_size, dims),
                "stride": _pair(m.stride if m.stride is not None else m.kernel_size, dims), "padding": _pair(m.padding, dims),
                "dilation": _pair(m.dilation, dims), "ceil_mode": bool(m.ceil_mode)}, None
    if isinstance(m, (nn.AvgPool1d, nn.AvgPool2d)):
        dims = 1 if isinstance(m, nn.AvgPool1d) else 2
        if getattr(m, "divisor_override", None):
            raise NotImplementedError("%s: divisor_override isn't supported" % kind)
        return {"type": "avg_pool%dd" % dims, "kernel_size": _pair(m.kernel_size, dims),
                "stride": _pair(m.stride if m.stride is not None else m.kernel_size, dims), "padding": _pair(m.padding, dims),
                "ceil_mode": bool(m.ceil_mode), "count_include_pad": bool(m.count_include_pad)}, None
    if isinstance(m, (nn.AdaptiveAvgPool1d, nn.AdaptiveAvgPool2d, nn.AdaptiveMaxPool1d, nn.AdaptiveMaxPool2d)):
        dims = 1 if isinstance(m, (nn.AdaptiveAvgPool1d, nn.AdaptiveMaxPool1d)) else 2
        if getattr(m, "return_indices", False):
            raise NotImplementedError("%s: return_indices isn't supported" % kind)
        mode = "max" if isinstance(m, (nn.AdaptiveMaxPool1d, nn.AdaptiveMaxPool2d)) else "avg"
        return _adaptive_entry(mode, dims, m.output_size, in_shape), None
    if isinstance(m, nn.Upsample):
        return _upsample_entry(m.mode, m.size, m.scale_factor, m.align_corners, getattr(m, "recompute_scale_factor", None),
                               in_shape, out_shape), None
    if isinstance(m, nn.Embedding):
        if m.max_norm is not None:
            raise NotImplementedError("Embedding: max_norm changes weights during lookup and isn't supported")
        return {"type": "embedding", "num_embeddings": m.num_embeddings, "embedding_dim": m.embedding_dim}, {"weight": m.weight}
    if isinstance(m, (nn.LSTM, nn.GRU, nn.RNN)):
        name = "LSTM" if isinstance(m, nn.LSTM) else "GRU" if isinstance(m, nn.GRU) else "RNN"
        if not m.batch_first:
            raise NotImplementedError("%s: needs batch_first=True ([batch, time, features]); use export_pytorch.%s" % (kind, name))
        if isinstance(m, nn.LSTM) and getattr(m, "proj_size", 0):
            raise NotImplementedError("LSTM: proj_size isn't supported")
        entry = {"type": name.lower(), "input_size": m.input_size, "hidden_size": m.hidden_size, "num_layers": m.num_layers,
                 "bidirectional": bool(m.bidirectional)}
        if name == "RNN":
            entry["nonlinearity"] = m.nonlinearity
        gates = {"LSTM": 4, "GRU": 3, "RNN": 1}[name]
        params = {}
        for layer in range(m.num_layers):
            for sfx in ["_l%d" % layer] + (["_l%d_reverse" % layer] if m.bidirectional else []):
                for p in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
                    t = getattr(m, p + sfx, None)
                    params[p + sfx] = t if t is not None else torch.zeros(gates * m.hidden_size)   # bias=False
        return entry, params
    if isinstance(m, LastStep):
        return {"type": "last_step"}, None
    for cls, name in _ACT_MODULES:
        if isinstance(m, cls):
            return {"type": name}, None
    if isinstance(m, nn.LeakyReLU):
        return {"type": "leaky_relu", "negative_slope": float(m.negative_slope)}, None
    if isinstance(m, nn.GELU):
        return {"type": "gelu_tanh" if m.approximate == "tanh" else "gelu"}, None
    if isinstance(m, nn.Softmax):
        _check_softmax_dim(m.dim, rank)
        return {"type": "softmax"}, None
    if isinstance(m, nn.Flatten):
        return _flatten_entry(m.start_dim, m.end_dim, rank), None
    raise NotImplementedError("neuralnet cannot export %s yet" % kind)


def _adaptive_entry(mode, dims, output_size, in_shape):
    out = list(output_size) if isinstance(output_size, (tuple, list)) else [output_size] * dims
    out = [in_shape[2 + i] if o is None else o for i, o in enumerate(out)]
    return {"type": "adaptive_%s_pool%dd" % (mode, dims), "output_size": _pair(out, dims)}


def _check_softmax_dim(dim, rank):
    if dim is None or rank == 0 or int(dim) % rank != rank - 1:
        raise ValueError("Softmax must be over the last dimension (dim=-1); got dim=%r for a %d-D input" % (dim, rank))


def _flatten_entry(start, end, rank):
    s, e = _norm_dim(start, rank, "flatten"), _norm_dim(end, rank, "flatten")
    if s == 0:
        raise NotImplementedError("flatten from dim 0 would merge the batch; use flatten(x, 1)")
    entry = {"type": "flatten"}
    if s != 1:
        entry["start_dim"] = s
    if e != rank - 1:
        entry["end_dim"] = e
    return entry


# ---------------------------------------------------------------- fx graph -> neuralnet graph

class _Tracer(fx.Tracer):
    def is_leaf_module(self, m, qualname):
        if isinstance(m, nn.Sequential):
            return False
        if isinstance(m, _LEAF):
            return True
        return super().is_leaf_module(m, qualname)


class _T:
    """A neuralnet layer output (index; -1 = model input)."""

    def __init__(self, idx):
        self.idx = idx


class _Const:
    """A tensor from the model (buffer/parameter), added as a constant layer when used."""

    def __init__(self, t):
        self.raw = t.detach().cpu()
        self.t = self.raw.to(torch.float32)
        self.idx = None


class _Split:
    """Result of chunk/split: pieces are slices of src along dim."""

    def __init__(self, src, dim, ranges):
        self.src, self.dim, self.ranges = src, dim, ranges


class _Dynamic:
    """Sizes and shapes computed in forward (x.size(0), x.shape...); only usable where neuralnet
    takes sizes from the traced shapes instead."""


_DYN = _Dynamic()

_ACT_FUNCS = {F.relu: "relu", torch.relu: "relu", F.relu6: "relu6", F.silu: "silu", F.hardswish: "hardswish",
              F.hardsigmoid: "hardsigmoid", torch.sigmoid: "sigmoid", torch.tanh: "tanh", torch.exp: "exp",
              F.tanh: "tanh", F.sigmoid: "sigmoid"}
_ACT_METHODS = {"relu": "relu", "relu_": "relu", "sigmoid": "sigmoid", "sigmoid_": "sigmoid", "tanh": "tanh", "tanh_": "tanh",
                "exp": "exp", "exp_": "exp"}
_BIN_FUNCS = {operator.add: "add", operator.iadd: "add", torch.add: "add", operator.sub: "sub", operator.isub: "sub",
              torch.sub: "sub", operator.mul: "mul", operator.imul: "mul", torch.mul: "mul", operator.truediv: "div",
              operator.itruediv: "div", torch.div: "div"}
_BIN_METHODS = {"add": "add", "add_": "add", "sub": "sub", "sub_": "sub", "mul": "mul", "mul_": "mul", "div": "div", "div_": "div"}
_PASS_FUNCS = {F.dropout, F.dropout1d, F.dropout2d, F.dropout3d, F.alpha_dropout}
_PASS_METHODS = {"contiguous", "clone", "detach", "float"}
_RESHAPE_METHODS = {"view", "reshape", "unsqueeze", "squeeze", "view_as", "reshape_as"}


def _live(v):
    if isinstance(v, (_T, _Split, _Dynamic)):
        return True
    return isinstance(v, (list, tuple)) and any(_live(x) for x in v)


def _has_const(v):
    if isinstance(v, _Const):
        return True
    return isinstance(v, (list, tuple)) and any(_has_const(x) for x in v)


def _real(v):
    if isinstance(v, _Const):
        return v.raw
    if isinstance(v, (list, tuple)):
        return type(v)(_real(x) for x in v)
    return v


def _arg(node, i, name, default=None):
    if len(node.args) > i:
        return node.args[i]
    return node.kwargs.get(name, default)


class _Converter:
    def __init__(self, gm, fold_bn):
        self.gm, self.fold_bn = gm, fold_bn
        self.modules = dict(gm.named_modules())
        self.layers, self.tensors, self.env = [], {}, {}
        self.foldable = set()   # conv layers whose only reader is the next node

    # -- building
    def add(self, entry, inputs, params=None):
        idx = len(self.layers)
        name = "layer%d" % idx
        entry = dict(entry)
        entry["name"] = name
        inputs = list(inputs)
        if inputs != ([idx - 1] if idx > 0 else [-1]):
            entry["inputs"] = inputs
        for key, value in (params or {}).items():
            entry[key] = name + "." + key
            self.tensors[name + "." + key] = value.detach().to("cpu", torch.float32).clone()
        self.layers.append(entry)
        return _T(idx)

    def idx(self, v):
        if isinstance(v, _T):
            return v.idx
        if isinstance(v, _Const):
            if v.idx is None:
                v.idx = self.add({"type": "constant"}, [-1], {"value": v.t}).idx
            return v.idx
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return self.idx(_Const(torch.tensor([float(v)])))
        raise NotImplementedError("expected a tensor here, got %r" % (v,))

    def val(self, a):
        if isinstance(a, fx.Node):
            return self.env[a]
        if isinstance(a, (list, tuple)):
            return type(a)(self.val(x) for x in a)
        return a

    @staticmethod
    def shape(node):
        meta = node.meta.get("tensor_meta") if isinstance(node, fx.Node) else None
        if meta is None or not hasattr(meta, "shape"):
            raise NotImplementedError("no tensor shape recorded for %s" % (node,))
        return list(meta.shape)

    def unary(self, x, entry, params=None):
        return self.add(entry, [self.idx(x)], params)

    # -- main loop
    def run(self):
        seen_input = False
        for node in self.gm.graph.nodes:
            try:
                if node.op == "placeholder":
                    if seen_input:
                        raise NotImplementedError("models with more than one input aren't supported")
                    seen_input = True
                    self.env[node] = _T(-1)
                elif node.op == "get_attr":
                    obj = self.gm
                    for part in node.target.split("."):
                        obj = getattr(obj, part)
                    self.env[node] = _Const(obj) if isinstance(obj, torch.Tensor) else obj
                elif node.op == "call_module":
                    self.env[node] = self.module(node)
                elif node.op in ("call_function", "call_method"):
                    self.env[node] = self.function(node)
                elif node.op == "output":
                    out = node.args[0]
                    if isinstance(out, (list, tuple)):
                        if len(out) != 1:
                            raise NotImplementedError("models with several outputs aren't supported; torch.cat them in forward")
                        out = out[0]
                    i = self.idx(self.val(out))
                    if i != len(self.layers) - 1:
                        self.add({"type": "linear"}, [i])
            except Exception as e:  # noqa: BLE001
                raise type(e)("%s\n  while exporting: %s" % (e, node.format_node())) from e
        return self.layers, self.tensors

    def module(self, node):
        m = self.modules[node.target]
        x = self.val(node.args[0])
        in_shape, out_shape = self.shape(node.args[0]), self.shape(node)
        if isinstance(m, _PASS_MODULES):
            return x
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            scale, shift = _bn_scale_shift(m)
            if self.fold_bn and isinstance(x, _T) and x.idx in self.foldable:
                conv = self.layers[x.idx]   # conv -> batch norm == one conv with scaled weights, shifted bias
                w, b = self.tensors[conv["weight"]], self.tensors[conv["bias"]]
                self.tensors[conv["weight"]] = (w.double() * scale.view([-1] + [1] * (w.dim() - 1))).float()
                self.tensors[conv["bias"]] = (b.double() * scale + shift).float()
                self.foldable.discard(x.idx)
                return x
            return self.unary(x, {"type": "batch_norm", "channels": m.num_features}, {"scale": scale.float(), "shift": shift.float()})
        entry, params = _module_layer(m, in_shape, out_shape)
        out = self.unary(x, entry, params)
        if isinstance(m, (nn.Conv1d, nn.Conv2d)) and len(node.users) == 1:
            self.foldable.add(out.idx)
        return out

    def binary(self, kind, a, b):
        if isinstance(a, _Dynamic) or isinstance(b, _Dynamic):
            return _DYN
        num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)  # noqa: E731
        if num(a) and num(b):
            return {"add": operator.add, "sub": operator.sub, "mul": operator.mul, "div": operator.truediv}[kind](a, b)
        if num(b):
            if kind == "div" and b == 0:
                raise ZeroDivisionError("division by the number 0 in the model")
            scale, shift = {"add": lambda: (1.0, b), "sub": lambda: (1.0, -b), "mul": lambda: (b, 0.0),
                            "div": lambda: (1.0 / b, 0.0)}[kind]()
            return self.unary(a, {"type": "affine", "scale": float(scale), "shift": float(shift)})
        if num(a) and kind in ("add", "sub", "mul"):
            scale, shift = {"add": (1.0, a), "sub": (-1.0, a), "mul": (a, 0.0)}[kind]
            return self.unary(b, {"type": "affine", "scale": float(scale), "shift": float(shift)})
        return self.add({"type": kind}, [self.idx(a), self.idx(b)])

    def slice_layer(self, src, dim, start, end, step=1):
        return self.unary(src, {"type": "slice", "axis": dim, "start": int(start), "end": None if end is None else int(end), "step": int(step)})

    def function(self, node):
        t, method = node.target, node.op == "call_method"
        args = [self.val(a) for a in node.args]
        kwargs = {k: self.val(v) for k, v in node.kwargs.items()}
        x = args[0] if args else None

        def rank():
            return len(self.shape(node.args[0]))

        # Only constants (buffers, parameters, numbers) in: compute it now, e.g. self.gamma.view(1, -1, 1, 1)
        everything = list(args) + list(kwargs.values())
        if not any(_live(a) for a in everything) and any(_has_const(a) for a in everything):
            real = [_real(a) for a in args]
            rkw = {k: _real(v) for k, v in kwargs.items()}
            res = getattr(real[0], t)(*real[1:], **rkw) if method else t(*real, **rkw)
            return _Const(res) if isinstance(res, torch.Tensor) else res

        # sizes and shapes: only feed reshape-like calls, which take sizes from the traced shapes
        if (method and t in ("size", "dim")) or (t is getattr and len(args) > 1 and args[1] in ("shape", "ndim")):
            return _DYN
        if t is operator.getitem:
            base, index = args[0], args[1]
            if isinstance(base, _Dynamic):
                return _DYN
            if isinstance(base, _Split):
                i = index if index >= 0 else len(base.ranges) + index
                s, e = base.ranges[i]
                return self.slice_layer(base.src, base.dim, s, e)
            if isinstance(base, (list, tuple)):
                return base[index]
            return self.index(node, base, index)
        if t in (operator.floordiv, operator.mod, operator.pow) or (t is operator.neg and isinstance(x, _Dynamic)):
            if any(isinstance(a, _Dynamic) for a in args):
                return _DYN
        if (method and t in _PASS_METHODS) or (not method and t in _PASS_FUNCS):
            return x
        if not method and getattr(t, "__name__", "") == "stochastic_depth":   # torchvision; off when running
            training = _arg(node, 3, "training", True)
            if training:
                raise NotImplementedError("stochastic_depth traced in training mode; call model.eval() first")
            return x
        if t is operator.neg:
            return self.unary(x, {"type": "affine", "scale": -1.0, "shift": 0.0})
        if t is operator.pos:
            return x

        # element-wise
        if (not method and t in _ACT_FUNCS) or (method and t in _ACT_METHODS):
            return self.unary(x, {"type": _ACT_FUNCS[t] if not method else _ACT_METHODS[t]})
        if not method and t is F.gelu:
            return self.unary(x, {"type": "gelu_tanh" if kwargs.get("approximate", "none") == "tanh" else "gelu"})
        if not method and t is F.leaky_relu:
            return self.unary(x, {"type": "leaky_relu", "negative_slope": float(_arg(node, 1, "negative_slope", 0.01))})
        if not method and t is F.hardtanh:
            lo, hi = _arg(node, 1, "min_val", -1.0), _arg(node, 2, "max_val", 1.0)
            if (lo, hi) != (0.0, 6.0):
                raise NotImplementedError("hardtanh is only supported as relu6 (min 0, max 6)")
            return self.unary(x, {"type": "relu6"})
        if (not method and t in (F.softmax, torch.softmax)) or (method and t == "softmax"):
            _check_softmax_dim(_arg(node, 1, "dim"), rank())
            return self.unary(x, {"type": "softmax"})
        if (not method and t in _BIN_FUNCS) or (method and t in _BIN_METHODS):
            if kwargs.get("alpha", 1) != 1 or kwargs.get("rounding_mode") is not None:
                raise NotImplementedError("add/sub with alpha, or div with rounding_mode, isn't supported")
            return self.binary(_BIN_FUNCS[t] if not method else _BIN_METHODS[t], args[0], args[1])

        # shapes
        if (not method and t is torch.flatten) or (method and t == "flatten"):
            return self.unary(x, _flatten_entry(_arg(node, 1, "start_dim", 0), _arg(node, 2, "end_dim", -1), rank()))
        if (method and t in _RESHAPE_METHODS) or (not method and t in (torch.reshape, torch.squeeze, torch.unsqueeze)):
            in_shape, out_shape = self.shape(node.args[0]), self.shape(node)
            if out_shape[:1] != in_shape[:1]:
                raise NotImplementedError("reshape must keep the batch as the first dimension")
            if out_shape == in_shape:
                return x
            return self.unary(x, {"type": "reshape", "shape": out_shape[1:]})
        if (method and t == "permute") or (not method and t is torch.permute):
            dims = args[1:] if method and not isinstance(args[1], (list, tuple)) else args[1]
            dims = [_norm_dim(d, rank(), "permute") for d in dims]
            if dims == list(range(len(dims))):
                return x
            return self.unary(x, {"type": "permute", "dims": dims})
        if (method and t == "transpose") or (not method and t is torch.transpose):
            r = rank()
            a, b = _norm_dim(args[1], r, "transpose"), _norm_dim(args[2], r, "transpose")
            dims = list(range(r))
            dims[a], dims[b] = dims[b], dims[a]
            if a == b:
                return x
            return self.unary(x, {"type": "permute", "dims": dims})
        if (method and t in ("chunk", "split")) or (not method and t in (torch.chunk, torch.split)):
            name = t if method else t.__name__
            dim = _norm_dim(_arg(node, 2, "dim", 0), rank(), name)
            if dim == 0:
                raise NotImplementedError("%s along the batch isn't supported" % name)
            n = self.shape(node.args[0])[dim]
            if name == "chunk":
                size = math.ceil(n / int(args[1]))
                sizes = [min(size, n - s) for s in range(0, n, size)]
            else:
                spec = args[1]
                sizes = [min(spec, n - s) for s in range(0, n, spec)] if isinstance(spec, int) else list(spec)
            ranges, s = [], 0
            for z in sizes:
                ranges.append((s, s + z))
                s += z
            return _Split(x, dim, ranges)
        if not method and t in (torch.cat, torch.concat, getattr(torch, "concatenate", torch.cat)):
            parts = []
            for p in ([args[0]] if isinstance(args[0], _Split) else args[0]):
                if isinstance(p, _Split):
                    parts += [self.slice_layer(p.src, p.dim, s, e) for s, e in p.ranges]
                else:
                    parts.append(p)
            dim = _norm_dim(kwargs.get("dim", args[1] if len(args) > 1 else 0), len(self.shape(node)), "cat")
            if dim == 0:
                raise NotImplementedError("cat along the batch isn't supported")
            if len(parts) == 1:
                return parts[0]
            return self.add({"type": "concat", "axis": dim}, [self.idx(p) for p in parts])
        if (method and t == "mean") or (not method and t is torch.mean):
            dims = _arg(node, 1, "dim")
            if dims is None:
                raise NotImplementedError("mean over everything would include the batch; give dims")
            dims = [dims] if isinstance(dims, int) else list(dims)
            dims = [_norm_dim(d, rank(), "mean") for d in dims]
            if 0 in dims:
                raise NotImplementedError("mean over the batch isn't supported")
            return self.unary(x, {"type": "mean", "dims": dims, "keepdim": bool(_arg(node, 2, "keepdim", False))})

        if not method and t is F.pad:
            mode = _arg(node, 2, "mode", "constant")
            if mode != "constant":
                raise NotImplementedError("F.pad mode %r isn't supported (constant only)" % mode)
            spec = list(args[1])
            r = rank()
            if len(spec) % 2 or len(spec) // 2 > r - 1:
                raise NotImplementedError("F.pad %r doesn't fit a %d-D tensor without padding the batch" % (spec, r))
            per_dim = [[0, 0] for _ in range(r - 1)]   # dims 1..r-1
            for k in range(len(spec) // 2):           # F.pad lists the last dimension first
                per_dim[r - 2 - k] = [int(spec[2 * k]), int(spec[2 * k + 1])]
            while per_dim and per_dim[-1] == [0, 0] and len(per_dim) > 1:
                per_dim.pop()
            if all(p == [0, 0] for p in per_dim):
                return x
            value = _arg(node, 3, "value", 0.0)
            return self.unary(x, {"type": "pad", "pads": per_dim, "value": float(value or 0.0)})

        # pooling / resizing functions
        if not method and t in (F.adaptive_avg_pool2d, F.adaptive_max_pool2d, F.adaptive_avg_pool1d, F.adaptive_max_pool1d):
            dims = 2 if t in (F.adaptive_avg_pool2d, F.adaptive_max_pool2d) else 1
            mode = "max" if t in (F.adaptive_max_pool2d, F.adaptive_max_pool1d) else "avg"
            return self.unary(x, _adaptive_entry(mode, dims, _arg(node, 1, "output_size"), self.shape(node.args[0])))
        if not method and t is F.interpolate:
            if _arg(node, 6, "antialias", False):
                raise NotImplementedError("interpolate with antialias=True isn't supported")
            return self.unary(x, _upsample_entry(_arg(node, 3, "mode", "nearest"), args[1] if len(args) > 1 else kwargs.get("size"),
                                                 _arg(node, 2, "scale_factor"), _arg(node, 4, "align_corners"),
                                                 _arg(node, 5, "recompute_scale_factor"), self.shape(node.args[0]), self.shape(node)))
        if not method and t in (F.max_pool2d, F.avg_pool2d):
            in_shape = self.shape(node.args[0])
            if t is F.max_pool2d:
                mod = nn.MaxPool2d(_arg(node, 1, "kernel_size"), _arg(node, 2, "stride"), _arg(node, 3, "padding", 0),
                                   _arg(node, 4, "dilation", 1), ceil_mode=_arg(node, 5, "ceil_mode", False))
            else:
                mod = nn.AvgPool2d(_arg(node, 1, "kernel_size"), _arg(node, 2, "stride"), _arg(node, 3, "padding", 0),
                                   _arg(node, 4, "ceil_mode", False), _arg(node, 5, "count_include_pad", True))
            entry, _ = _module_layer(mod, in_shape, self.shape(node))
            return self.unary(x, entry)

        name = t if method else "%s.%s" % (getattr(t, "__module__", "?"), getattr(t, "__name__", t))
        raise NotImplementedError("neuralnet cannot export %s %s yet" % ("method" if method else "function", name))

    def index(self, node, base, index):
        """x[...] with ints, slices, None and Ellipsis."""
        in_shape, out_shape = self.shape(node.args[0]), self.shape(node)
        items = list(index) if isinstance(index, tuple) else [index]
        real = sum(1 for i in items if i is not None and i is not Ellipsis)
        expanded = []
        for it in items:
            if it is Ellipsis:
                expanded += [slice(None)] * (len(in_shape) - real)
            else:
                expanded.append(it)
        cur, dim, reshape = base, 0, False
        for it in expanded:
            if it is None:
                reshape = True
                continue
            if isinstance(it, slice):
                if any(isinstance(v, _Dynamic) for v in (it.start, it.stop, it.step)):
                    raise NotImplementedError("slices with sizes computed in forward aren't supported")
                if it != slice(None):
                    if dim == 0:
                        raise NotImplementedError("slicing the batch isn't supported")
                    cur = self.slice_layer(cur, dim, it.start or 0, it.stop, it.step or 1)
                dim += 1
            elif isinstance(it, int) and not isinstance(it, bool):
                if dim == 0:
                    raise NotImplementedError("indexing the batch isn't supported")
                cur = self.slice_layer(cur, dim, it, None if it == -1 else it + 1)
                reshape = True
                dim += 1
            else:
                raise NotImplementedError("indexing with %r isn't supported" % (it,))
        if reshape:
            cur = self.unary(cur, {"type": "reshape", "shape": out_shape[1:]})
        return cur


def _example_input(model, input_shape):
    shape = [2 if i == 0 else (int(d) if d is not None and d > 0 else 32) for i, d in enumerate(input_shape)]
    if any(isinstance(m, nn.Embedding) for m in model.modules()):   # token ids
        return torch.zeros(shape, dtype=torch.long)
    return torch.zeros(shape)


def export_model(model, path, input_shape, metadata=None, fold_batchnorm=True, example_input=None, tokenizer=None):
    """Writes model to path and returns the header.

    input_shape: e.g. [-1, 64], [-1, 3, 224, 224], or [-1, -1] for token ids of any length. -1 means
    any size (batch, sequence length, image size). The model is traced and run once on example_input
    (default: zeros of input_shape with -1 replaced by 2 for the batch and 32 elsewhere).
    """
    input_shape = [int(d) for d in input_shape]
    was_training = model.training
    model.eval()
    try:
        example = example_input if example_input is not None else _example_input(model, input_shape)
        try:
            graph = _Tracer().trace(model)
        except Exception as e:  # noqa: BLE001
            raise ValueError("torch.fx couldn't trace the model (%s). Python control flow that depends on tensor values "
                             "can't be exported; for LSTM/GRU/RNN use export_pytorch.LSTM/GRU/RNN" % e) from e
        gm = fx.GraphModule(model, graph)
        gm.graph.eliminate_dead_code()
        gm.recompile()
        with torch.no_grad():
            ShapeProp(gm).propagate(example)
        layers, tensors = _Converter(gm, fold_batchnorm).run()
    finally:
        model.train(was_training)
    header = {"format": "nnp-model", "producer": PRODUCER, "input_shape": input_shape, "layers": layers}
    if metadata:
        header["metadata"] = metadata
    if tokenizer:
        header["tokenizer"] = tokenizer   # e.g. byte_tokenizer(...): C++ then takes text directly
    write_file(path, header, {name: (list(t.shape), _f32(t)) for name, t in tensors.items()})
    return header


def byte_tokenizer(max_length=256, min_length=1, lowercase=False):
    """Tokenizer settings for models trained on raw UTF-8 bytes (id = byte + 1, 0 = padding)."""
    return {"type": "bytes", "max_length": int(max_length), "min_length": int(min_length), "lowercase": bool(lowercase)}


def encode_bytes(texts, tok):
    """What C++ makes of texts with byte_tokenizer settings tok: a [batch, longest] long tensor."""
    rows = []
    for t in texts:
        b = t.encode("utf-8")
        if tok.get("lowercase"):
            b = bytes(c + 32 if 65 <= c <= 90 else c for c in b)
        rows.append([c + 1 for c in b[:tok["max_length"]]])
    n = max([tok.get("min_length", 1)] + [len(r) for r in rows])
    out = torch.zeros(len(rows), n, dtype=torch.long)
    for i, r in enumerate(rows):
        out[i, :len(r)] = torch.tensor(r, dtype=torch.long)
    return out


def export_byte_text_test_vectors(model, path, texts, tok, tolerance=1e-4):
    """Test file for a byte-tokenizer text model: C++ encodes the texts itself and must match."""
    ids = encode_bytes(texts, tok)
    model.eval()
    with torch.no_grad():
        y = model.cpu()(ids)
    write_file(path, {"format": "nnp-test", "producer": PRODUCER, "texts": list(texts), "expected": "expected",
                      "tolerance": float(tolerance)},
               {"expected_ids": (list(ids.shape), _f32(ids.float())), "expected": (list(y.shape), _f32(y))})
    return y


def export_test_vectors(model, path, inputs, tolerance=1e-4):
    """Runs model in eval mode on inputs and saves inputs + outputs, for `neuralnet check`.
    Integer inputs (token ids for an Embedding) are passed to the model as integers and saved as floats."""
    was_training = model.training
    model.eval()
    try:
        x = torch.as_tensor(inputs).cpu()
        x = x.float() if x.is_floating_point() else x.long()
        with torch.no_grad():
            y = model.cpu()(x)
    finally:
        model.train(was_training)
    write_file(path, {"format": "nnp-test", "producer": PRODUCER, "input": "input", "expected": "expected",
                      "tolerance": float(tolerance)},
               {"input": (list(x.shape), _f32(x.float())), "expected": (list(y.shape), _f32(y))})
    return y


# ---------------------------------------------------------------- detection test files

def decode_detections(output, conf=0.3, iou=0.5, max_det=300, keypoints=0):
    """The C++ post-processing in PyTorch: output [N, boxes, 5 + classes + 2 * keypoints] (cx, cy, w, h,
    objectness, class probabilities, keypoint x, y...) -> rows [image, x1, y1, x2, y2, score, class,
    keypoints...], best first per image."""
    import torchvision
    rows = []
    C = output.shape[2] - 5 - 2 * keypoints
    for n in range(output.shape[0]):
        r = output[n].float()
        cls_p, cls_i = r[:, 5:5 + C].max(1)
        score = r[:, 4] * cls_p
        keep = score >= conf
        r, score, cls_i = r[keep], score[keep], cls_i[keep]
        boxes = torch.stack([r[:, 0] - r[:, 2] / 2, r[:, 1] - r[:, 3] / 2, r[:, 0] + r[:, 2] / 2, r[:, 1] + r[:, 3] / 2], 1)
        kept = []
        for c in cls_i.unique().tolist():
            idx = (cls_i == c).nonzero().flatten()
            kept += idx[torchvision.ops.nms(boxes[idx], score[idx], iou)].tolist()
        kept.sort(key=lambda i: -score[i].item())
        for i in kept[:max_det]:
            rows.append([float(n)] + boxes[i].tolist() + [score[i].item(), float(cls_i[i].item())] +
                        r[i, 5 + C:5 + C + 2 * keypoints].tolist())
    return torch.tensor(rows, dtype=torch.float32).reshape(-1, 7 + 2 * keypoints)


def export_detection_test_vectors(model, path, inputs, conf=0.3, iou=0.5, max_det=300, tolerance=1e-4, box_tolerance=1e-2,
                                  keypoints=0):
    """Saves inputs, raw outputs and the boxes left after scoring + NMS, for `neuralnet check`."""
    was_training = model.training
    model.eval()
    try:
        x = torch.as_tensor(inputs).float().cpu()
        with torch.no_grad():
            y = model.cpu()(x)
    finally:
        model.train(was_training)
    dets = decode_detections(y, conf, iou, max_det, keypoints)
    write_file(path, {"format": "nnp-test", "kind": "detections", "producer": PRODUCER, "input": "input",
                      "tolerance": float(tolerance), "box_tolerance": float(box_tolerance), "conf": float(conf),
                      "iou": float(iou), "max_det": int(max_det), "keypoints": int(keypoints)},
               {"input": (list(x.shape), _f32(x)), "expected_output": (list(y.shape), _f32(y)),
                "expected_detections": (list(dets.shape), _f32(dets))})
    return dets


def preprocess_image(image_hwc_uint8, pre):
    """The C++ image preparation in PyTorch (pre = the "preprocess" settings). Returns ([1, 3, H, W],
    resize scale x, resize scale y)."""
    img = torch.as_tensor(image_hwc_uint8)
    h, w = img.shape[0], img.shape[1]
    H, W = pre["size"]
    t = img.permute(2, 0, 1).float()[None]
    out = torch.full((1, 3, H, W), float(pre.get("pad_value", 114.0)))
    resize = (lambda img, size: F.interpolate(img, size=size, mode="area")) if pre.get("filter", "bilinear") == "area" else \
        (lambda img, size: F.interpolate(img, size=size, mode="bilinear", align_corners=False))
    if pre.get("resize", "letterbox") == "letterbox":
        r = min(H / h, W / w)
        nh, nw = max(1, int(h * r)), max(1, int(w * r))
        out[:, :, :nh, :nw] = resize(t, (nh, nw))
        sx = sy = r
    else:
        out = resize(t, (H, W))
        sx, sy = W / w, H / h
    if pre.get("channels", "rgb") == "bgr":
        out = out[:, [2, 1, 0]]
    mean = torch.tensor(pre.get("mean", [0, 0, 0]), dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(pre.get("std", [1, 1, 1]), dtype=torch.float32).view(1, 3, 1, 1)
    out = out * float(pre.get("scale", 1 / 255)) - mean
    return out / std, sx, sy


def export_preprocess_test(path, image_file, image_hwc_uint8, pre, tolerance=1e-5):
    """Test file for C++ image loading + resizing: image_file (PNG, next to path) must hold image_hwc_uint8."""
    x, _, _ = preprocess_image(image_hwc_uint8, pre)
    write_file(path, {"format": "nnp-test", "kind": "preprocess", "producer": PRODUCER, "image": image_file,
                      "tolerance": float(tolerance)}, {"expected": (list(x.shape), _f32(x))})
    return x


# ---------------------------------------------------------------- OCR (text lines)

def ocr_preprocess(image_hwc_uint8, ocr):
    """The C++ line preparation in PyTorch (ocr = the "ocr" metadata): [1, 1, height, width]."""
    img = torch.as_tensor(image_hwc_uint8)
    h, w = img.shape[0], img.shape[1]
    H = int(ocr.get("height", 32))
    W = int(math.floor(float(w) * H / h + 0.5))
    W = max(int(ocr.get("min_width", 32)), min(int(ocr.get("max_width", 2048)), W))
    f = img.float()
    grey = 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]
    x = F.interpolate(grey[None, None], size=(H, W), mode="bilinear", align_corners=False)
    return (x / 255.0 - float(ocr.get("mean", 0.5))) / float(ocr.get("std", 0.5))


def ctc_greedy_decode(scores, charset):
    """scores [steps, 1 + len(charset)] -> (text, confidence), as C++ decodes them."""
    logp = torch.log_softmax(scores.double(), -1)
    best = logp.argmax(-1).tolist()
    text, prev = [], -1
    for b in best:
        if b != 0 and b != prev:
            text.append(charset[b - 1])
        prev = b
    return "".join(text), float(torch.exp(logp.max(-1).values.mean()))


def export_ocr_test(model, path, image_files, images_hwc_uint8, ocr, confidence_tolerance=1e-3):
    """Test file for `neuralnet check`: C++ must read the same text from the image files (next to path)."""
    model.eval()
    texts, confs = [], []
    with torch.no_grad():
        for img in images_hwc_uint8:
            t, c = ctc_greedy_decode(model.cpu()(ocr_preprocess(img, ocr))[0], ocr["charset"])
            texts.append(t)
            confs.append(c)
    write_file(path, {"format": "nnp-test", "kind": "ocr", "producer": PRODUCER, "images": list(image_files),
                      "expected_texts": texts, "expected_confidence": confs,
                      "confidence_tolerance": float(confidence_tolerance)}, {})
    return texts, confs


# ---------------------------------------------------------------- text-line detection

def decode_text_lines(prob, cfg, sx, sy, image_w, image_h):
    """Text-line boxes from a detector's probability map, exactly as C++ and PHP do it.

    prob: [h, w] map at 1/stride of the model input (the model ends in a sigmoid). cfg = the
    "textlines" metadata. The model was trained on line boxes shrunk by `shrink` x line height on
    every side; blobs above `threshold` are grown back by the same amount. Returns
    [[x1, y1, x2, y2, score], ...] in image pixels, top to bottom, then left to right.
    """
    import numpy as np
    p = np.asarray(prob, dtype=np.float32)
    h, w = p.shape
    thr, box_thr = float(cfg.get("threshold", 0.3)), float(cfg.get("box_threshold", 0.5))
    stride, shrink, min_px = float(cfg.get("stride", 4)), float(cfg.get("shrink", 0.2)), int(cfg.get("min_pixels", 3))
    on = p.astype(np.float64) > thr
    seen = np.zeros_like(on)
    boxes = []
    for y0 in range(h):
        for x0 in range(w):
            if not on[y0, x0] or seen[y0, x0]:
                continue
            stack, seen[y0, x0] = [(y0, x0)], True
            n, total, x1, y1, x2, y2 = 0, 0.0, x0, y0, x0, y0
            while stack:   # 4-connected flood fill
                y, x = stack.pop()
                n += 1
                total += float(p[y, x])
                x1, y1, x2, y2 = min(x1, x), min(y1, y), max(x2, x), max(y2, y)
                for yy, xx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    if 0 <= yy < h and 0 <= xx < w and on[yy, xx] and not seen[yy, xx]:
                        seen[yy, xx] = True
                        stack.append((yy, xx))
            score = total / n
            if n < min_px or score < box_thr:
                continue
            # map cells [x1, x2 + 1) -> model-input pixels, then undo the training shrink
            bx1, by1, bx2, by2 = x1 * stride, y1 * stride, (x2 + 1) * stride, (y2 + 1) * stride
            grow = shrink * (by2 - by1) / (1.0 - 2.0 * shrink)
            bx1, by1, bx2, by2 = bx1 - grow, by1 - grow, bx2 + grow, by2 + grow
            box = [min(max(bx1 / sx, 0.0), image_w), min(max(by1 / sy, 0.0), image_h),
                   min(max(bx2 / sx, 0.0), image_w), min(max(by2 / sy, 0.0), image_h)]
            if box[2] - box[0] >= 1 and box[3] - box[1] >= 1:
                boxes.append(box + [score])
    boxes.sort(key=lambda b: (b[1], b[0], b[2], b[3]))
    return boxes


def export_text_lines_test(model, path, image_files, images_hwc_uint8, cfg, box_tolerance=0.5, score_tolerance=1e-3):
    """Test file for `neuralnet check`: C++ / PHP must find the same line boxes in the image files."""
    model.eval()
    expected = []
    with torch.no_grad():
        for img in images_hwc_uint8:
            x, sx, sy = preprocess_image(img, cfg["preprocess"])
            prob = model.cpu()(x)[0, 0].numpy()
            h, w = int(img.shape[0]), int(img.shape[1])
            expected.append(decode_text_lines(prob, cfg, sx, sy, w, h))
    write_file(path, {"format": "nnp-test", "kind": "textlines", "producer": PRODUCER, "images": list(image_files),
                      "expected_boxes": expected, "box_tolerance": float(box_tolerance),
                      "score_tolerance": float(score_tolerance)}, {})
    return expected


# ---------------------------------------------------------------- text models (Hugging Face)

def _hf_parts(model):
    """-> (encoder, kind 'bert'|'distilbert', head modules list, forced pooling or None)."""
    if hasattr(model, "distilbert") and hasattr(model, "classifier"):
        return model.distilbert, "distilbert", [model.pre_classifier, nn.ReLU(), model.classifier], "cls"
    if hasattr(model, "bert") and hasattr(model, "classifier"):
        if model.bert.pooler is None:
            raise NotImplementedError("BertForSequenceClassification without a pooler isn't supported")
        return model.bert, "bert", [model.bert.pooler.dense, nn.Tanh(), model.classifier], "cls"
    mt = getattr(model.config, "model_type", "")
    if mt == "distilbert":
        return model, "distilbert", [], None
    if mt == "bert":
        return model, "bert", [], None
    raise NotImplementedError("only BERT-family models (bert, MiniLM, distilbert) are supported, not %r" % mt)


def _hf_activation(name):
    m = {"gelu": "gelu", "gelu_new": "gelu_tanh", "gelu_pytorch_tanh": "gelu_tanh", "relu": "relu"}
    if name not in m:
        raise NotImplementedError("activation %r isn't supported" % name)
    return m[name]


def tokenizer_config(tokenizer, max_length):
    vocab = tokenizer.get_vocab()
    words = [None] * len(vocab)
    for w, i in vocab.items():
        if i >= len(words) or words[i] is not None:
            raise ValueError("tokenizer vocabulary ids aren't 0..n-1")
        words[i] = w
    lowercase, strip, chinese = True, None, True
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None:
        spec = json.loads(backend.to_str())
        norm = spec.get("normalizer") or {}
        if norm.get("type") != "BertNormalizer":
            raise NotImplementedError("only BERT tokenizers (BertNormalizer) are supported, not %r" % norm.get("type"))
        lowercase, strip, chinese = norm.get("lowercase", True), norm.get("strip_accents"), norm.get("handle_chinese_chars", True)
        model = spec.get("model") or {}
        if model.get("type") != "WordPiece" or model.get("continuing_subword_prefix", "##") != "##" or model.get("max_input_chars_per_word", 100) != 100:
            raise NotImplementedError("only standard WordPiece tokenizers are supported")
    else:
        lowercase = getattr(tokenizer, "do_lower_case", True)
        basic = getattr(tokenizer, "basic_tokenizer", None)
        strip = getattr(basic, "strip_accents", None)
        chinese = getattr(basic, "tokenize_chinese_chars", True)
    return {"type": "wordpiece", "vocab": words, "lowercase": bool(lowercase), "strip_accents": strip,
            "tokenize_chinese_chars": bool(chinese), "unk_token": tokenizer.unk_token, "cls_token": tokenizer.cls_token,
            "sep_token": tokenizer.sep_token, "pad_token": tokenizer.pad_token, "max_length": int(max_length)}


def export_transformer(model, tokenizer, path, pooling="mean", normalize=False, max_length=None, metadata=None,
                       output_activation=None):
    """Exports a Hugging Face BERT / MiniLM / DistilBERT (or *ForSequenceClassification) with its tokenizer.
    pooling: "mean" (sentence-transformers), "cls" or "none" (per-token outputs). Classification models
    always use their own head on the first token. Returns the header."""
    encoder, kind, head, forced = _hf_parts(model)
    pooling = forced or pooling
    c = encoder.config
    params = {}
    if kind == "bert":
        if getattr(c, "position_embedding_type", "absolute") != "absolute":
            raise NotImplementedError("only absolute position embeddings are supported")
        e = encoder.embeddings
        params.update(word_embeddings=e.word_embeddings.weight, position_embeddings=e.position_embeddings.weight,
                      token_type_embeddings=e.token_type_embeddings.weight, emb_ln_weight=e.LayerNorm.weight, emb_ln_bias=e.LayerNorm.bias)
        hidden, layers, heads, inter = c.hidden_size, c.num_hidden_layers, c.num_attention_heads, c.intermediate_size
        act, eps, types, blocks = c.hidden_act, c.layer_norm_eps, c.type_vocab_size, encoder.encoder.layer
        for i, b in enumerate(blocks):
            a = b.attention
            for key, mod in (("q", a.self.query), ("k", a.self.key), ("v", a.self.value), ("o", a.output.dense),
                             ("ffn1", b.intermediate.dense), ("ffn2", b.output.dense)):
                params["l%d.%s_weight" % (i, key)], params["l%d.%s_bias" % (i, key)] = mod.weight, mod.bias
            params["l%d.ln1_weight" % i], params["l%d.ln1_bias" % i] = a.output.LayerNorm.weight, a.output.LayerNorm.bias
            params["l%d.ln2_weight" % i], params["l%d.ln2_bias" % i] = b.output.LayerNorm.weight, b.output.LayerNorm.bias
    else:
        e = encoder.embeddings
        params.update(word_embeddings=e.word_embeddings.weight, position_embeddings=e.position_embeddings.weight,
                      emb_ln_weight=e.LayerNorm.weight, emb_ln_bias=e.LayerNorm.bias)
        hidden, layers, heads, inter = c.dim, c.n_layers, c.n_heads, c.hidden_dim
        act, eps, types, blocks = c.activation, 1e-12, 0, encoder.transformer.layer
        for i, b in enumerate(blocks):
            a = b.attention
            for key, mod in (("q", a.q_lin), ("k", a.k_lin), ("v", a.v_lin), ("o", a.out_lin), ("ffn1", b.ffn.lin1), ("ffn2", b.ffn.lin2)):
                params["l%d.%s_weight" % (i, key)], params["l%d.%s_bias" % (i, key)] = mod.weight, mod.bias
            params["l%d.ln1_weight" % i], params["l%d.ln1_bias" % i] = b.sa_layer_norm.weight, b.sa_layer_norm.bias
            params["l%d.ln2_weight" % i], params["l%d.ln2_bias" % i] = b.output_layer_norm.weight, b.output_layer_norm.bias
    max_pos = c.max_position_embeddings
    max_len = int(min(max_length or tokenizer.model_max_length, max_pos))
    entry = {"type": "bert", "name": "layer0", "vocab_size": int(params["word_embeddings"].shape[0]), "hidden_size": hidden,
             "num_layers": layers, "num_heads": heads, "intermediate_size": inter, "max_positions": max_pos,
             "type_vocab_size": types, "layer_norm_eps": float(eps), "activation": _hf_activation(act),
             "pad_id": int(tokenizer.pad_token_id), "pooling": pooling, "normalize": bool(normalize) and not head}
    tensors = {}
    for key, t in params.items():
        entry[key] = "layer0." + key
        tensors["layer0." + key] = t.detach().float().cpu()
    layer_list = [entry]
    for m in head:
        e2, p2 = _module_layer(m, [-1, hidden], [-1, -1])
        name = "layer%d" % len(layer_list)
        e2["name"] = name
        for key, t in (p2 or {}).items():
            e2[key] = name + "." + key
            tensors[name + "." + key] = t.detach().float().cpu()
        layer_list.append(e2)
    if output_activation is not None:   # e.g. "sigmoid" for multi-label classifiers such as toxicity
        if output_activation not in ("sigmoid", "softmax"):
            raise ValueError("output_activation must be sigmoid or softmax")
        layer_list.append({"type": output_activation, "name": "layer%d" % len(layer_list)})
    header = {"format": "nnp-model", "producer": PRODUCER, "input_shape": [-1, -1], "layers": layer_list,
              "tokenizer": tokenizer_config(tokenizer, max_len)}
    if metadata:
        header["metadata"] = metadata
    write_file(path, header, {name: (list(t.shape), _f32(t)) for name, t in tensors.items()})
    return header


def transformer_reference(model, encoded, pooling="mean", normalize=False, output_activation=None):
    """What neuralnet computes, in PyTorch: model outputs for tokenizer(...) output `encoded`."""
    encoder, kind, head, forced = _hf_parts(model)
    pooling = forced or pooling
    model.eval()
    with torch.no_grad():
        if head:
            logits = model(**encoded).logits
            if output_activation == "sigmoid":
                return torch.sigmoid(logits)
            return torch.softmax(logits, -1) if output_activation == "softmax" else logits
        out = encoder(**encoded).last_hidden_state
        if pooling == "none":
            return out
        if pooling == "cls":
            p = out[:, 0]
        else:
            mask = encoded["attention_mask"].unsqueeze(-1).float()
            p = (out * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        return F.normalize(p, p=2, dim=1) if normalize else p


def export_text_test_vectors(model, tokenizer, path, texts, pooling="mean", normalize=False, max_length=None, tolerance=1e-4,
                            output_activation=None):
    """Saves texts, the token ids Hugging Face makes from them and the model's outputs, for `neuralnet check`."""
    c = _hf_parts(model)[0].config
    max_len = int(min(max_length or tokenizer.model_max_length, c.max_position_embeddings))
    enc = tokenizer(list(texts), padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    y = transformer_reference(model, enc, pooling, normalize, output_activation)
    ids = enc["input_ids"].float()
    write_file(path, {"format": "nnp-test", "producer": PRODUCER, "texts": list(texts), "expected": "expected",
                      "tolerance": float(tolerance)},
               {"expected_ids": (list(ids.shape), _f32(ids)), "expected": (list(y.shape), _f32(y))})
    return y
