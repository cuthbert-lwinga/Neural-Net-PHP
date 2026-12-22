"""Kaggle notebook body: train real PyTorch models, export them to .gnn, and save test vectors.
Download the outputs and run `python3 kaggle/verify.py build/kaggle` locally; C++ must match PyTorch.

Files: NAME.gnn is a model, NAME_test*.gnn are its test vectors, NAME_labels.json (if present) the true
labels of NAME_test.gnn for an accuracy check.

Not run directly: kaggle/build_kernel.py bundles python/glnn_format.py and python/export_pytorch.py
into one script for Kaggle.
"""

import json
import math
import os
import time

import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

import traceback

import torch.nn.functional as F

from export_pytorch import (GRU, LSTM, RNN, LastStep, decode_detections, export_detection_test_vectors, export_model,
                            export_preprocess_test, export_test_vectors, export_text_test_vectors, export_transformer,
                            preprocess_image)
from glnn_format import read_file

OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
torch.manual_seed(0)
report = {"torch": torch.__version__, "models": {}, "errors": {}}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
report["device"] = DEVICE


def train(net, X, y, loss_fn, epochs, lr=1e-3, batch=64):
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    t0 = time.time()
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(X))
        for i in range(0, len(X), batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss_fn(net(X[idx]), y[idx]).backward()
            opt.step()
    net.eval()
    return round(time.time() - t0, 1)


def save(name, model, input_shape, tests, labels=None, **meta):
    export_model(model, "%s/%s.gnn" % (OUT, name), input_shape=input_shape, metadata=meta or None)
    for suffix, (x, tol) in tests.items():
        export_test_vectors(model, "%s/%s_test%s.gnn" % (OUT, name, suffix), x, tolerance=tol)
    if labels is not None:
        with open("%s/%s_labels.json" % (OUT, name), "w") as f:
            json.dump([int(v) for v in labels], f)
    report["models"][name] = meta


def accuracy(net, X, y):
    with torch.no_grad():
        return round((net(X).argmax(-1) == y).float().mean().item(), 4)


def randomize_batchnorm(model):
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            with torch.no_grad():
                m.running_mean.uniform_(-0.5, 0.5)
                m.running_var.uniform_(0.5, 2.0)
                m.weight.uniform_(0.5, 1.5)
                m.bias.uniform_(-0.3, 0.3)


digits = load_digits()
X = torch.tensor(digits.data / 16.0, dtype=torch.float32)
y = torch.tensor(digits.target, dtype=torch.long)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)

# ================================================================ dense (Phase 1)
mlp = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10))
secs = train(mlp, X_tr, y_tr, nn.CrossEntropyLoss(), 80)
save("digits_mlp", nn.Sequential(*mlp, nn.Softmax(dim=-1)), [-1, 64], {"": (X_te, 1e-5)}, y_te,
     task="sklearn digits, MLP", torch_test_accuracy=accuracy(mlp, X_te, y_te), train_seconds=secs)

# ================================================================ CNN (Phase 2)
# Trained: digits as 1x8x8 images. Conv + BatchNorm (folded on export), depthwise, pointwise, pooling.
img_tr, img_te = X_tr.view(-1, 1, 8, 8), X_te.view(-1, 1, 8, 8)
cnn = nn.Sequential(
    nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
    nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(32, 32, 3, padding=1, groups=32), nn.BatchNorm2d(32), nn.Hardswish(),   # depthwise
    nn.Conv2d(32, 64, 1), nn.SiLU(),                                                 # pointwise
    nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(64, 10),
)
secs = train(cnn, img_tr, y_tr, nn.CrossEntropyLoss(), 40)
save("digits_cnn", nn.Sequential(*cnn, nn.Softmax(dim=-1)), [-1, 1, 8, 8], {"": (img_te, 1e-4)}, y_te,
     task="sklearn digits, CNN", torch_test_accuracy=accuracy(cnn, img_te, y_te), train_seconds=secs)

# Random weights, every 2-D option; any image size.
zoo2d = nn.Sequential(
    nn.Conv2d(3, 8, (3, 5), stride=(2, 1), padding=(1, 2), dilation=(1, 2)), nn.ReLU6(),
    nn.BatchNorm2d(8),                                                  # after an activation: kept as a layer
    nn.MaxPool2d(3, stride=2, padding=1, ceil_mode=True),
    nn.Conv2d(8, 16, 3, padding="same", groups=2), nn.GELU(),
    nn.AvgPool2d(2, ceil_mode=True, count_include_pad=False),
    nn.Conv2d(16, 16, 3, padding=1, groups=16, bias=False), nn.GELU(approximate="tanh"),
    nn.AvgPool2d(3, stride=1, padding=1),                               # count_include_pad=True
    nn.Hardsigmoid(), nn.Conv2d(16, 12, 1), nn.BatchNorm2d(12), nn.LeakyReLU(0.05),
    nn.AdaptiveMaxPool2d((3, 2)), nn.AdaptiveAvgPool2d((2, 2)),
    nn.Flatten(), nn.Linear(48, 5), nn.Tanh(), nn.Linear(5, 4),
)
randomize_batchnorm(zoo2d)
save("zoo_cnn2d", zoo2d, [-1, 3, -1, -1],
     {"_a": (torch.randn(4, 3, 23, 19), 1e-4), "_b": (torch.randn(2, 3, 32, 32), 1e-4), "_c": (torch.randn(1, 3, 7, 41), 1e-4)},
     task="every conv2d/pool option, random weights")

zoo1d = nn.Sequential(
    nn.Conv1d(4, 8, 5, stride=2, padding=2), nn.BatchNorm1d(8), nn.ReLU(),
    nn.MaxPool1d(3, stride=2, padding=1),
    nn.Conv1d(8, 8, 3, groups=8, dilation=2, padding=2), nn.Sigmoid(),
    nn.AvgPool1d(3, stride=1, padding=1), nn.AdaptiveAvgPool1d(4),
    nn.Flatten(), nn.Linear(32, 3),
)
randomize_batchnorm(zoo1d)
save("zoo_cnn1d", zoo1d, [-1, 4, -1], {"_a": (torch.randn(5, 4, 50), 1e-4), "_b": (torch.randn(2, 4, 17), 1e-4)},
     task="conv1d/pool1d, random weights")

# ================================================================ RNN (Phase 3)
# Trained 1: token sequences; label = does token 5 come before token 9? (needs memory of order)
def order_task(n, length=14, vocab=20, seed=0):
    g = torch.Generator().manual_seed(seed)
    seqs = torch.randint(10, vocab, (n, length), generator=g)
    labels = torch.randint(0, 2, (n,), generator=g)
    for k in range(n):
        a, b = sorted(torch.randperm(length, generator=g)[:2].tolist())
        seqs[k, a], seqs[k, b] = (5, 9) if labels[k] else (9, 5)
    return seqs, labels


tok_tr, lab_tr = order_task(6000, seed=1)
tok_te, lab_te = order_task(500, seed=2)
lstm_clf = nn.Sequential(nn.Embedding(20, 16), LSTM(16, 32), LastStep(), nn.Linear(32, 2))
secs = train(lstm_clf, tok_tr, lab_tr, nn.CrossEntropyLoss(), 12, lr=3e-3)
save("order_lstm", nn.Sequential(*lstm_clf, nn.Softmax(dim=-1)), [-1, -1], {"": (tok_te, 1e-5)}, lab_te,
     task="token order (5 before 9?), LSTM", torch_test_accuracy=accuracy(lstm_clf, tok_te, lab_te), train_seconds=secs)

# Trained 2: forecast the next value of a noisy sine wave from the last 24 values (GRU, 2 layers).
t = torch.arange(0, 3000, dtype=torch.float32) * 0.1
wave = torch.sin(t) + 0.5 * torch.sin(0.31 * t) + 0.05 * torch.randn(len(t))
win = torch.stack([wave[i:i + 25] for i in range(len(wave) - 25)])
Xw, yw = win[:, :24, None], win[:, 24:]
gru_reg = nn.Sequential(GRU(1, 24, num_layers=2), LastStep(), nn.Linear(24, 1))
secs = train(gru_reg, Xw[:2500], yw[:2500], nn.MSELoss(), 15, lr=3e-3)
with torch.no_grad():
    mse = nn.functional.mse_loss(gru_reg(Xw[2500:]), yw[2500:]).item()
save("wave_gru", gru_reg, [-1, -1, 1], {"": (Xw[2500:2756], 1e-5)},
     task="next value of a noisy sine wave, 2-layer GRU", torch_test_mse=round(mse, 5), train_seconds=secs)

# Random weights: every recurrent option, output for every time step (dense + softmax per step).
zoo_seq = nn.Sequential(
    nn.Embedding(30, 12),
    LSTM(12, 16, num_layers=2, bidirectional=True, dropout=0.3),
    nn.LayerNorm(32),
    GRU(32, 10, bidirectional=True, bias=False),
    RNN(20, 8, nonlinearity="relu", bidirectional=True),
    nn.Linear(16, 6), nn.Softmax(dim=-1),
)
save("zoo_seq", zoo_seq, [-1, -1],
     {"_a": (torch.randint(0, 30, (8, 15)), 1e-5), "_b": (torch.randint(0, 30, (3, 40)), 1e-5), "_c": (torch.randint(0, 30, (2, 1)), 1e-5)},
     task="lstm/gru/rnn options, per-step output, random weights")

zoo_float = nn.Sequential(LSTM(5, 7), RNN(7, 7), GRU(7, 9, num_layers=3), LastStep(), nn.Tanh(), nn.Linear(9, 2))
save("zoo_float_seq", zoo_float, [-1, -1, 5], {"_a": (torch.randn(6, 11, 5), 1e-5)}, task="float sequences, random weights")

def section(name):
    """Run fn; record a failure instead of stopping the whole notebook."""
    def wrap(fn):
        t0 = time.time()
        try:
            fn()
        except Exception:  # noqa: BLE001
            report["errors"][name] = traceback.format_exc()
            print("SECTION FAILED:", name)
            traceback.print_exc()
        print("section %s: %.1fs" % (name, time.time() - t0))
        return fn
    return wrap


# ================================================================ graph models: shortcuts and branches
@section("graph_zoo")
def _graph_zoo():
    class GraphZoo(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Sequential(nn.Conv2d(3, 16, 3, 2, 1, bias=False), nn.BatchNorm2d(16), nn.SiLU())
            self.a = nn.Conv2d(8, 8, 3, padding=1)
            self.b = nn.Conv2d(8, 8, 1)
            self.bn = nn.BatchNorm2d(16)
            self.se1, self.se2 = nn.Conv2d(16, 4, 1), nn.Conv2d(4, 16, 1)
            self.up = nn.Upsample(scale_factor=2, mode="nearest")
            self.head = nn.Linear(28, 5)
            self.register_buffer("offset", torch.randn(1, 16, 1, 1))
            self.gamma = nn.Parameter(torch.randn(16))

        def forward(self, x):
            x = self.stem(x)
            p, q = x.chunk(2, dim=1)
            p = F.relu(self.a(p)) + p                          # residual
            q = torch.sigmoid(self.b(q)) * q                   # gating
            y = self.bn(torch.cat([p, q], 1))                  # batch norm after a merge: kept as a layer
            s = torch.sigmoid(self.se2(F.relu(self.se1(y.mean((2, 3), keepdim=True)))))
            y = y * s + self.offset                            # squeeze-excite, broadcast buffer
            y = y * self.gamma.view(1, -1, 1, 1)               # constant folded at export
            z = F.max_pool2d(F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False), 2)
            w = self.up(y)[:, :, ::2, 1::2]
            y = 1.0 - (z - w * 0.5 + 1.0)
            y = torch.exp(torch.tanh(-y / 2))
            y = F.interpolate(y, size=(12, 10), mode="bilinear", align_corners=True)
            t = y.flatten(2).transpose(1, 2) + y.permute(0, 2, 3, 1).reshape(y.size(0), -1, 16)
            t = t[..., :12]
            u = t.mean(1)
            r = t.reshape(t.shape[0], -1, 4)[:, 0]
            a1, a2, a3 = torch.cat([u, u[:, 6:] * 2, u[:, :6], r], dim=-1).split([10, 10, 8], dim=1)
            v = torch.cat(torch.cat([a3, a1, a2], 1).unsqueeze(1).chunk(1, 1), 1)[:, -1]
            return F.softmax(self.head(F.hardswish(v)), dim=-1)

    zoo = GraphZoo()
    randomize_batchnorm(zoo)
    zoo.eval()
    save("zoo_graph", zoo, [-1, 3, 32, 32], {"_a": (torch.randn(6, 3, 32, 32), 1e-5)}, task="graph ops zoo, random weights")


def torchvision_models():
    import torchvision
    tv = torchvision.models
    specs = [("resnet18", tv.resnet18), ("resnet50", tv.resnet50), ("mobilenet_v2", tv.mobilenet_v2),
             ("mobilenet_v3_small", tv.mobilenet_v3_small), ("mobilenet_v3_large", tv.mobilenet_v3_large),
             ("efficientnet_b0", tv.efficientnet_b0)]
    g = torch.Generator().manual_seed(7)
    x224 = torch.randn(3, 3, 224, 224, generator=g)
    xodd = torch.randn(1, 3, 160, 200, generator=g)
    for name, ctor in specs:
        @section(name)
        def _one():
            try:
                net, weights = ctor(weights="DEFAULT"), "imagenet (torchvision DEFAULT)"
            except Exception as e:  # noqa: BLE001  (no internet: random weights still test the maths)
                net, weights = ctor(weights=None), "random (download failed: %s)" % str(e)[:80]
                randomize_batchnorm(net)
            net.eval()
            tol = 2e-3 if name == "resnet50" else 1e-3
            save(name, net, [-1, 3, -1, -1], {"_224": (x224, tol), "_160x200": (xodd, tol)}, task="torchvision " + name,
                 weights=weights, license="BSD-3-Clause (torchvision); ImageNet weights: check terms before commercial use")


torchvision_models()


# ================================================================ detection: a small YOLOX-style detector
SHAPES = ["circle", "square", "triangle"]


def draw_scene(h, w, n_shapes, g, device="cpu"):
    """Random background + n filled shapes. Returns image [3, h, w] in 0..1 and boxes [n, 5] (x1, y1, x2, y2, class)."""
    img = torch.rand(3, 1, 1, generator=g).to(device) * 0.6 + 0.2 + 0.08 * torch.randn(3, h, w, generator=g).to(device)
    yy, xx = torch.meshgrid(torch.arange(h, device=device).float() + 0.5, torch.arange(w, device=device).float() + 0.5, indexing="ij")
    boxes = []
    for _ in range(n_shapes):
        c = int(torch.randint(0, 3, (1,), generator=g))
        size = float(torch.empty(1).uniform_(0.09, 0.42, generator=g)) * min(h, w)
        cx = float(torch.empty(1).uniform_(size / 2, w - size / 2, generator=g))
        cy = float(torch.empty(1).uniform_(size / 2, h - size / 2, generator=g))
        r = size / 2
        if c == 0:
            mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
        elif c == 1:
            mask = ((xx - cx).abs() <= r) & ((yy - cy).abs() <= r)
        else:
            mask = (yy >= cy - r) & (yy <= cy + r) & ((xx - cx).abs() <= (yy - (cy - r)) / (2 * r) * r)
        colour = torch.rand(3, generator=g).to(device)
        img = torch.where(mask[None], colour[:, None, None], img)
        boxes.append([cx - r, cy - r, cx + r, cy + r, c])
    return img.clamp(0, 1), torch.tensor(boxes, dtype=torch.float32).reshape(-1, 5)


def letterboxed_scene(size, g, device="cpu"):
    """Half the time a non-square scene fitted into size x size the way C++ letterboxes photos
    (top-left, grey 114 padding), so the detector learns to ignore the padding."""
    n = int(torch.randint(1, 5, (1,), generator=g))
    if float(torch.rand(1, generator=g)) < 0.5:
        return draw_scene(size, size, n, g, device)
    short = int(torch.randint(size // 2, size, (1,), generator=g))
    h, w = (short, size) if float(torch.rand(1, generator=g)) < 0.5 else (size, short)
    im, boxes = draw_scene(h, w, n, g, device)
    out = torch.full((3, size, size), 114 / 255, device=device)
    out[:, :h, :w] = im
    return out, boxes


def conv_bn(cin, cout, k=3, s=1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, k // 2, bias=False), nn.BatchNorm2d(cout), nn.SiLU())


class CSP(nn.Module):
    def __init__(self, cin, cout, n=1):
        super().__init__()
        self.inp = conv_bn(cin, cout, 1)
        self.blocks = nn.ModuleList(nn.Sequential(conv_bn(cout // 2, cout // 2, 3), conv_bn(cout // 2, cout // 2, 3)) for _ in range(n))
        self.out = conv_bn(cout // 2 * (2 + n), cout, 1)

    def forward(self, x):
        a, b = self.inp(x).chunk(2, 1)
        parts = [a, b]
        for blk in self.blocks:
            b = b + blk(b)
            parts.append(b)
        return self.out(torch.cat(parts, 1))


class SPPF(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.a, self.b, self.pool = conv_bn(c, c // 2, 1), conv_bn(c * 2, c, 1), nn.MaxPool2d(5, 1, 2)

    def forward(self, x):
        x = self.a(x)
        y1 = self.pool(x)
        y2 = self.pool(y1)
        return self.b(torch.cat([x, y1, y2, self.pool(y2)], 1))


class TinyYOLOX(nn.Module):
    """Backbone (CSP + SPPF), PAN neck (upsample + concat), decoupled heads at strides 8/16/32.
    forward() returns decoded boxes [N, A, 5 + classes]: cx, cy, w, h (pixels), objectness, class probs."""

    def __init__(self, classes, size=128, w=(16, 32, 64, 128)):
        super().__init__()
        self.classes = classes
        self.stem = conv_bn(3, w[0], 3, 2)
        self.s2 = nn.Sequential(conv_bn(w[0], w[1], 3, 2), CSP(w[1], w[1]))
        self.s3 = nn.Sequential(conv_bn(w[1], w[2], 3, 2), CSP(w[2], w[2]))      # stride 8
        self.s4 = nn.Sequential(conv_bn(w[2], w[3], 3, 2), CSP(w[3], w[3]))      # stride 16
        self.s5 = nn.Sequential(conv_bn(w[3], w[3], 3, 2), SPPF(w[3]), CSP(w[3], w[3]))   # stride 32
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.lat5, self.td4 = conv_bn(w[3], w[2], 1), CSP(w[2] + w[3], w[2])
        self.lat4, self.td3 = conv_bn(w[2], w[1], 1), CSP(w[1] + w[2], w[1])
        self.down3, self.bu4 = conv_bn(w[1], w[1], 3, 2), CSP(w[1] * 2, w[2])
        self.down4, self.bu5 = conv_bn(w[2], w[2], 3, 2), CSP(w[2] * 2, w[3])
        self.heads = nn.ModuleList()
        for c in (w[1], w[2], w[3]):
            hd = nn.Module()
            hd.stem = conv_bn(c, 32, 1)
            hd.cls = nn.Sequential(conv_bn(32, 32), nn.Conv2d(32, classes, 1))
            hd.reg = conv_bn(32, 32)
            hd.box, hd.obj = nn.Conv2d(32, 4, 1), nn.Conv2d(32, 1, 1)
            nn.init.constant_(hd.obj.bias, -4.0)
            nn.init.constant_(hd.cls[1].bias, -2.0)
            self.heads.append(hd)
        grids, strides = [], []
        for s in (8, 16, 32):
            n = size // s
            yy, xx = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
            grids.append(torch.stack([xx, yy], -1).reshape(-1, 2).float())
            strides.append(torch.full((n * n, 1), float(s)))
        self.register_buffer("grid", torch.cat(grids))
        self.register_buffer("stride", torch.cat(strides))

    def raw(self, x):
        c3 = self.s3(self.s2(self.stem(x)))
        c4 = self.s4(c3)
        c5 = self.s5(c4)
        p5 = self.lat5(c5)
        p4 = self.td4(torch.cat([self.up(p5), c4], 1))
        q4 = self.lat4(p4)
        o3 = self.td3(torch.cat([self.up(q4), c3], 1))
        o4 = self.bu4(torch.cat([self.down3(o3), q4], 1))
        o5 = self.bu5(torch.cat([self.down4(o4), p5], 1))
        outs = []
        for feat, hd in zip((o3, o4, o5), self.heads):
            f = hd.stem(feat)
            r = hd.reg(f)
            outs.append(torch.cat([hd.box(r), hd.obj(r), hd.cls(f)], 1).flatten(2))
        return torch.cat(outs, 2).permute(0, 2, 1)          # [N, A, 5 + classes], undecoded

    def forward(self, x):
        o = self.raw(x)
        xy = (o[..., :2] + self.grid) * self.stride
        wh = torch.exp(o[..., 2:4]) * self.stride
        return torch.cat([xy, wh, torch.sigmoid(o[..., 4:])], -1)


def yolox_loss(model, raw, targets):
    """Centre sampling: anchors whose centre is inside a box and within 2.5 strides of its centre are positives
    (smallest box wins). Losses: objectness BCE everywhere, class BCE + box IoU/L1 on positives."""
    grid, stride = model.grid, model.stride[:, 0]
    centres = (grid + 0.5) * stride[:, None]
    obj_t = torch.zeros(raw.shape[:2], device=raw.device)
    cls_loss = box_loss = raw.new_zeros(())
    n_pos = 0
    for i, boxes in enumerate(targets):
        if len(boxes) == 0:
            continue
        b = boxes[:, :4]
        bc, bwh = (b[:, :2] + b[:, 2:]) / 2, b[:, 2:] - b[:, :2]
        inside = (centres[:, None, 0] > b[None, :, 0]) & (centres[:, None, 0] < b[None, :, 2]) & \
                 (centres[:, None, 1] > b[None, :, 1]) & (centres[:, None, 1] < b[None, :, 3])
        near = ((centres[:, None, :] - bc[None]).abs() < 2.5 * stride[:, None, None]).all(-1)
        size = bwh.max(1).values
        level_ok = ((size[None] / stride[:, None]) >= 1.5) & ((size[None] / stride[:, None]) <= 12)
        cand = inside & near & level_ok
        area = (bwh[:, 0] * bwh[:, 1])[None].expand_as(cand).masked_fill(~cand, float("inf"))
        best = area.argmin(1)
        pos = cand.any(1)
        if pos.sum() == 0:
            continue
        gi = best[pos]
        n_pos += int(pos.sum())
        obj_t[i, pos] = 1.0
        o = raw[i, pos]
        cls_t = F.one_hot(boxes[gi, 4].long(), model.classes).float()
        cls_loss = cls_loss + F.binary_cross_entropy_with_logits(o[:, 5:], cls_t, reduction="sum")
        s = stride[pos][:, None]
        pxy, pwh = (o[:, :2] + grid[pos]) * s, torch.exp(o[:, 2:4].clamp(max=6)) * s
        p1, p2 = pxy - pwh / 2, pxy + pwh / 2
        t1, t2 = b[gi, :2], b[gi, 2:]
        inter = (torch.min(p2, t2) - torch.max(p1, t1)).clamp(min=0).prod(1)
        union = pwh.prod(1) + (t2 - t1).prod(1) - inter
        iou = inter / union.clamp(min=1e-6)
        box_loss = box_loss + (1 - iou).sum() * 5 + (F.l1_loss(pxy / s, (t1 + t2) / 2 / s, reduction="sum") +
                                                     F.l1_loss(torch.log(pwh / s), torch.log((t2 - t1) / s), reduction="sum"))
    obj_loss = F.binary_cross_entropy_with_logits(raw[..., 4], obj_t, reduction="sum")
    return (obj_loss + cls_loss + box_loss) / max(n_pos, 1)


def box_iou(a, b):
    lt, rb = torch.max(a[:, None, :2], b[None, :, :2]), torch.min(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    return inter / ((a[:, 2:] - a[:, :2]).prod(1)[:, None] + (b[:, 2:] - b[:, :2]).prod(1)[None] - inter)


@section("shapes_detector")
def _detector():
    size = 128
    torch.manual_seed(3)
    model = TinyYOLOX(len(SHAPES), size).to(DEVICE)
    iters = 6000 if DEVICE == "cuda" else 700
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=iters, pct_start=0.1)
    g = torch.Generator().manual_seed(11)
    t0 = time.time()
    model.train()
    for it in range(iters):
        imgs, targets = [], []
        for _ in range(32):
            im, bx = letterboxed_scene(size, g, DEVICE)
            imgs.append(im)
            targets.append(bx.to(DEVICE))
        loss = yolox_loss(model, model.raw(torch.stack(imgs)), targets)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        sched.step()
        if it % 500 == 0:
            print("detector iter %d loss %.3f" % (it, loss.item()))
    secs = round(time.time() - t0, 1)
    model = model.cpu().eval()

    # Held-out scenes: precision / recall at IoU 0.5 (PyTorch), then test files for C++.
    gt = torch.Generator().manual_seed(99)
    scenes = [letterboxed_scene(size, gt) for _ in range(300)]
    X = torch.stack([s[0] for s in scenes])
    with torch.no_grad():
        dets = decode_detections(model(X), conf=0.3, iou=0.5)
    tp = fp = 0
    total = sum(len(s[1]) for s in scenes)
    for n, (_, boxes) in enumerate(scenes):
        d = dets[dets[:, 0] == n]
        used = set()
        for row in d:
            ious = box_iou(row[None, 1:5], boxes[:, :4])[0]
            ious[boxes[:, 4] != row[6]] = 0
            k = int(ious.argmax()) if len(ious) else -1
            if k >= 0 and ious[k] >= 0.5 and k not in used:
                used.add(k)
                tp += 1
            else:
                fp += 1
    pre = {"size": [size, size], "resize": "letterbox", "pad_value": 114.0, "scale": 1 / 255, "mean": [0, 0, 0],
           "std": [1, 1, 1], "channels": "rgb"}
    meta = {"task": "synthetic shapes detector (YOLOX-style, trained here)", "train_seconds": secs, "train_iters": iters,
            "torch_precision": round(tp / max(tp + fp, 1), 4), "torch_recall": round(tp / max(total, 1), 4),
            "detection": {"preprocess": pre, "labels": SHAPES, "conf": 0.3, "iou": 0.5, "max_det": 100}}
    export_model(model, "%s/shapes_det.gnn" % OUT, input_shape=[-1, 3, size, size], metadata=meta)
    export_detection_test_vectors(model, "%s/shapes_det_test_a.gnn" % OUT, X[:16], conf=0.3, iou=0.5, max_det=100)
    export_detection_test_vectors(model, "%s/shapes_det_test_lowconf.gnn" % OUT, X[16:24], conf=0.05, iou=0.45, max_det=100)
    report["models"]["shapes_det"] = {k: v for k, v in meta.items() if k != "detection"}

    # A real PNG, not square: C++ must load + letterbox it exactly like preprocess_image, then find the same boxes.
    from PIL import Image as PILImage
    gi = torch.Generator().manual_seed(5)
    im, boxes = draw_scene(192, 256, 4, gi)
    hwc = (im.permute(1, 2, 0) * 255).round().to(torch.uint8)
    PILImage.fromarray(hwc.numpy()).save("%s/shapes_scene.png" % OUT)
    export_preprocess_test("%s/shapes_det_test_preprocess.gnn" % OUT, "shapes_scene.png", hwc, pre)
    x, sx, sy = preprocess_image(hwc, pre)
    with torch.no_grad():
        d = decode_detections(model(x), conf=0.3, iou=0.5, max_det=100)
    expected = []
    for row in d.tolist():
        x1, y1, x2, y2 = row[1] / sx, row[2] / sy, row[3] / sx, row[4] / sy
        expected.append({"label": SHAPES[int(row[6])], "score": row[5],
                         "box": [min(max(x1, 0), 256), min(max(y1, 0), 192), min(max(x2, 0), 256), min(max(y2, 0), 192)]})
    with open("%s/shapes_det_e2e.json" % OUT, "w") as f:
        json.dump({"image": "shapes_scene.png", "conf": 0.3, "iou": 0.5, "expected": expected,
                   "truth": [{"label": SHAPES[int(b[4])], "box": [round(v, 1) for v in b[:4].tolist()]} for b in boxes]}, f, indent=1)


# ================================================================ transformers (Hugging Face)
TEXTS = [
    "grilled chicken breast with rice",
    "Café crème brûlée, 2 servings!",
    "JALAPEÑO poppers (spicy) - 350kcal",
    "Phở bò tái, nước dùng đậm đà",
    "Greek yogurt: Γιαούρτι στραγγιστό",
    "Борщ с говядиной и сметаной",
    "麻婆豆腐和米饭 fried rice",
    "おにぎり 梅干し ガーリック ポテト",
    "김치찌개와 밥 한 그릇",
    "شاي أخضر مع إكليل الجبل",
    "दाल मखनी और नान",
    "mâncare tradițională: sarmale și mămăligă",
    "I don't eat 🍕 or 🍔 on weekdays…",
    "  extra   spaces\tand\nnewlines  ",
    "Ünïcödé àccénts — en-dash – em-dash “quotes” ‘single’",
    "e-mail: someone@example.com, url https://example.org/path?q=1",
    "1,234.56 grams; 12% fat; $3.99",
    "supercalifragilisticexpialidociousfoodword",
    "a",
    "Straße Œuf Ærøskøbing İstanbul",
    " ".join(["oatmeal with blueberries and almond milk"] * 60),   # longer than max_length: truncated
]


@section("minilm")
def _minilm():
    from transformers import AutoModel, AutoTokenizer
    name = "sentence-transformers/all-MiniLM-L6-v2"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModel.from_pretrained(name).eval()
    meta = {"task": "sentence embeddings (384-d, mean pooled, L2-normalised)", "source": name, "license": "Apache-2.0"}
    export_transformer(model, tok, "%s/minilm.gnn" % OUT, pooling="mean", normalize=True, max_length=256, metadata=meta)
    y = export_text_test_vectors(model, tok, "%s/minilm_test.gnn" % OUT, TEXTS, pooling="mean", normalize=True, max_length=256, tolerance=1e-4)
    try:   # cross-check against the sentence-transformers library itself, when it's installed
        from sentence_transformers import SentenceTransformer
        st = SentenceTransformer(name, device="cpu")
        ref = torch.tensor(st.encode(TEXTS, normalize_embeddings=True))
        meta["max_diff_vs_sentence_transformers"] = float((ref - y).abs().max())
    except Exception as e:  # noqa: BLE001
        meta["sentence_transformers_check"] = "skipped: %s" % str(e)[:100]
    report["models"]["minilm"] = meta


@section("distilbert_sst2")
def _distilbert():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    name = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name).eval()
    meta = {"task": "sentiment (negative, positive) logits", "source": name, "license": "Apache-2.0",
            "labels": [model.config.id2label[i] for i in range(model.config.num_labels)]}
    export_transformer(model, tok, "%s/distilbert_sst2.gnn" % OUT, max_length=128, metadata=meta)
    texts = TEXTS + ["This meal was absolutely delicious.", "The worst soggy fries I have ever had."]
    export_text_test_vectors(model, tok, "%s/distilbert_sst2_test.gnn" % OUT, texts, max_length=128, tolerance=1e-3)
    report["models"]["distilbert_sst2"] = meta


# ================================================================ sanity: the stdlib reader agrees with torch
_, tensors = read_file(OUT + "/digits_mlp.gnn")
w_shape, w = tensors["layer0.weight"]
assert w_shape == [64, 128] and abs(w[0 * 128 + 5] - mlp[0].weight[5, 0].item()) < 1e-7   # transposed on export

report["files"] = sorted(f for f in os.listdir(OUT) if f.endswith((".gnn", ".json")))
with open(OUT + "/report.json", "w") as f:
    json.dump(report, f, indent=2)
print(json.dumps(report, indent=2))
