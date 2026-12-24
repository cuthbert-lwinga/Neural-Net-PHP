"""Trains small dense networks in PyTorch and stores the start, the data and the weights PyTorch ends
with, so php/tests/train.php can check that both engines (PHP and C++) train exactly like PyTorch.

    python3 tools/make_training_fixture.py      # writes php/tests/fixtures/torch_training.nnp

Needs torch. Each case: full-batch or in-order mini-batches (no shuffling, no dropout), so every
library sees the same batches. PyTorch runs in float64 as the reference.
"""
import math
import os
import random
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from nnp_format import write_file  # noqa: E402

torch.set_default_dtype(torch.float64)
OUT = os.path.join(os.path.dirname(__file__), "..", "php", "tests", "fixtures", "torch_training.nnp")


def data(kind, n, seed):
    rnd = random.Random(seed)
    xs, ys = [], []
    for i in range(n):
        a, b = rnd.uniform(-1, 1), rnd.uniform(-1, 1)
        xs.append([a, b, a * b])
        if kind == "classes":
            ys.append([float(int((math.atan2(b, a) + math.pi) / (2 * math.pi) * 3) % 3)])
        elif kind == "binary":
            ys.append([1.0 if a * a + b * b < 0.5 else 0.0, 1.0 if a > b else 0.0])
        else:
            ys.append([math.sin(2 * a) + 0.5 * b, a - b * b])
    return xs, ys


def make_net(sizes, acts, seed):
    torch.manual_seed(seed)
    layers = []
    for (i, o), act in zip(sizes, acts):
        lin = torch.nn.Linear(i, o)
        with torch.no_grad():
            lin.weight.uniform_(-0.6, 0.6)
            lin.bias.uniform_(-0.1, 0.1)
        layers.append(lin)
        if act == "relu":
            layers.append(torch.nn.ReLU())
        elif act == "tanh":
            layers.append(torch.nn.Tanh())
        elif act == "sigmoid":
            layers.append(torch.nn.Sigmoid())
        elif act == "leaky_relu":
            layers.append(torch.nn.LeakyReLU(0.1))
        elif act == "softmax":
            pass  # CrossEntropyLoss takes the logits; our files hold a softmax layer there
    return torch.nn.Sequential(*layers)


def file_layers(net, acts, prefix, tensors):
    """The .nnp "layers" list for a torch net (weights stored [in, out])."""
    entries = []
    lin = [m for m in net if isinstance(m, torch.nn.Linear)]
    for k, (m, act) in enumerate(zip(lin, acts)):
        i = len(entries)
        w, b = f"{prefix}.layer{i}.weight", f"{prefix}.layer{i}.bias"
        entries.append({"type": "dense", "in_features": m.in_features, "out_features": m.out_features, "weight": w, "bias": b})
        tensors[w] = ([m.in_features, m.out_features], m.weight.detach().t().contiguous().flatten().tolist())
        tensors[b] = ([m.out_features], m.bias.detach().tolist())
        if act is not None:
            entries.append({"type": act, **({"negative_slope": 0.1} if act == "leaky_relu" else {})})
    return entries


def flat_weights(net):
    out = []
    for m in net:
        if isinstance(m, torch.nn.Linear):
            out += m.weight.detach().t().contiguous().flatten().tolist() + m.bias.detach().tolist()
    return out


CASES = [
    # name, data kind, sizes, activations, loss, optimizer spec, epochs, batch, l2 on weights
    ("crossentropy + sgd, full batch", "classes", [(3, 12), (12, 3)], ["relu", "softmax"], "categorical_crossentropy",
     {"type": "sgd", "learning_rate": 0.5}, 6, 0, 0.0),
    ("crossentropy + adam, batches of 8, L2", "classes", [(3, 10), (10, 10), (10, 3)], ["tanh", "relu", "softmax"],
     "categorical_crossentropy", {"type": "adam", "learning_rate": 0.01}, 4, 8, 0.001),
    ("binary crossentropy + rmsprop", "binary", [(3, 8), (8, 2)], ["leaky_relu", "sigmoid"], "binary_crossentropy",
     {"type": "rmsprop", "learning_rate": 0.01, "rho": 0.9}, 4, 10, 0.0),
    ("mse + sgd momentum", "real", [(3, 8), (8, 2)], ["tanh", None], "mean_squared_error",
     {"type": "sgd", "learning_rate": 0.05, "momentum": 0.9}, 5, 6, 0.0),
    ("mae + adamw", "real", [(3, 8), (8, 2)], ["relu", None], "mean_absolute_error",
     {"type": "adamw", "learning_rate": 0.02, "weight_decay": 0.05}, 4, 12, 0.0),
    ("crossentropy + adagrad", "classes", [(3, 8), (8, 3)], ["sigmoid", "softmax"], "categorical_crossentropy",
     {"type": "adagrad", "learning_rate": 0.2}, 4, 16, 0.0),
]


def torch_optimizer(spec, params):
    t, lr = spec["type"], spec["learning_rate"]
    if t == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=spec.get("momentum", 0.0))
    if t == "adam":
        return torch.optim.Adam(params, lr=lr, eps=1e-7)
    if t == "adamw":
        return torch.optim.AdamW(params, lr=lr, eps=1e-7, weight_decay=spec["weight_decay"])
    if t == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr, alpha=spec["rho"], eps=1e-7)
    if t == "adagrad":
        return torch.optim.Adagrad(params, lr=lr, eps=1e-7)
    raise ValueError(t)


def main():
    tensors, cases = {}, []
    for k, (name, kind, sizes, acts, loss, spec, epochs, batch, l2) in enumerate(CASES):
        prefix = f"case{k}"
        xs, ys = data(kind, 48, k + 1)
        net = make_net(sizes, acts, 100 + k)
        layers = file_layers(net, acts, prefix, tensors)
        if l2:
            for e in layers:
                if e["type"] == "dense":
                    e["weight_l2"] = l2
        X, Y = torch.tensor(xs), torch.tensor(ys)
        opt = torch_optimizer(spec, net.parameters())
        n = len(xs)
        step = n if batch == 0 else batch
        for _ in range(epochs):
            for s in range(0, n, step):
                xb, yb = X[s:s + step], Y[s:s + step]
                out = net(xb)
                if loss == "categorical_crossentropy":
                    lv = torch.nn.functional.cross_entropy(out, yb[:, 0].long())
                elif loss == "binary_crossentropy":
                    lv = torch.nn.functional.binary_cross_entropy(out, yb)
                elif loss == "mean_squared_error":
                    lv = torch.nn.functional.mse_loss(out, yb)
                else:
                    lv = torch.nn.functional.l1_loss(out, yb)
                if l2:
                    lv = lv + l2 * sum((m.weight ** 2).sum() for m in net if isinstance(m, torch.nn.Linear))
                opt.zero_grad()
                lv.backward()
                opt.step()
        tensors[f"{prefix}.x"] = ([n, 3], [v for row in xs for v in row])
        tensors[f"{prefix}.y"] = ([n, len(ys[0])], [v for row in ys for v in row])
        tensors[f"{prefix}.expected"] = ([len(flat_weights(net))], flat_weights(net))
        accuracy = {"categorical_crossentropy": "categorical", "binary_crossentropy": "binary"}.get(loss)
        cases.append({"name": name, "layers": layers, "x": f"{prefix}.x", "y": f"{prefix}.y", "expected": f"{prefix}.expected",
                      "epochs": epochs, "batch": batch, "spec": {"loss": loss, "optimizer": spec, "accuracy": accuracy}})
        print(f"{name}: {epochs} epochs, final loss {lv.item():.4f}")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    write_file(OUT, {"format": "nnp-training-fixture", "producer": f"torch {torch.__version__}", "cases": cases}, tensors)
    print("wrote", os.path.relpath(OUT))


if __name__ == "__main__":
    main()
