"""Python <-> C++ round trips with only the standard library (no numpy, no torch).

1. Python writes a model and the outputs it expects (computed here in plain Python);
   `neuralnet check` must reproduce them.
2. C++ writes a model (the unit tests' build/test_roundtrip.nnp); Python reads it, runs it in
   plain Python, and must match `neuralnet predict`.
3. Damaged files are rejected by both sides.

usage: python3 -I tests/interop.py build/release/neuralnet
"""

import math
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
from nnp_format import read_file, write_file  # noqa: E402

NEURALNET = sys.argv[1] if len(sys.argv) > 1 else "build/release/neuralnet"
BUILD = os.path.join(HERE, "..", "build")
failures = 0


def fail(msg):
    global failures
    failures += 1
    print("  FAIL " + msg)


# ---------------------------------------------------------------- plain-Python reference forward pass

def forward(layers, tensors, rows):
    """rows: list of lists. Mirrors the C++ layers."""
    x = [list(r) for r in rows]
    for layer in layers:
        t = layer["type"]
        if t == "dense":
            wshape, w = tensors[layer["weight"]]
            _, b = tensors[layer["bias"]]
            n_in, n_out = wshape
            x = [[sum(r[i] * w[i * n_out + j] for i in range(n_in)) + b[j] for j in range(n_out)] for r in x]
        elif t == "relu":
            x = [[max(0.0, v) for v in r] for r in x]
        elif t == "leaky_relu":
            s = layer.get("negative_slope", 0.01)
            x = [[v if v > 0 else v * s for v in r] for r in x]
        elif t == "sigmoid":
            x = [[1.0 / (1.0 + math.exp(-v)) for v in r] for r in x]
        elif t == "tanh":
            x = [[math.tanh(v) for v in r] for r in x]
        elif t == "softmax":
            out = []
            for r in x:
                m = max(r)
                e = [math.exp(v - m) for v in r]
                s = sum(e)
                out.append([v / s for v in e])
            x = out
        elif t in ("linear", "dropout", "flatten"):
            pass
        else:
            raise ValueError("reference forward: unknown layer " + t)
    return x


def run(args, stdin=None):
    return subprocess.run([NEURALNET] + args, input=stdin, capture_output=True, text=True)


# ---------------------------------------------------------------- 1. Python -> C++

def python_to_cpp():
    rnd = random.Random(11)
    sizes = [7, 16, 12, 9, 4]
    acts = ["tanh", "leaky_relu", "sigmoid", "relu"]
    layers, tensors = [], {}
    for i in range(len(sizes) - 1):
        n_in, n_out = sizes[i], sizes[i + 1]
        lim = math.sqrt(6.0 / (n_in + n_out))
        tensors["fc%d.weight" % i] = ([n_in, n_out], [rnd.uniform(-lim, lim) for _ in range(n_in * n_out)])
        tensors["fc%d.bias" % i] = ([n_out], [rnd.uniform(-0.1, 0.1) for _ in range(n_out)])
        layers.append({"type": "dense", "name": "fc%d" % i, "in_features": n_in, "out_features": n_out,
                       "weight": "fc%d.weight" % i, "bias": "fc%d.bias" % i})
        if i < len(sizes) - 2:
            layer = {"type": acts[i]}
            if acts[i] == "leaky_relu":
                layer["negative_slope"] = 0.2
            layers.append(layer)
            if i == 0:
                layers.append({"type": "dropout", "rate": 0.3})
    layers.append({"type": "softmax"})

    model_path = os.path.join(BUILD, "interop_py_model.nnp")
    write_file(model_path, {"format": "nnp-model", "producer": "tests/interop.py", "input_shape": [-1, sizes[0]],
                            "layers": layers, "metadata": {"made_by": "python stdlib"}}, tensors)

    # Round floats through float32 so Python computes from exactly what C++ reads.
    _, stored = read_file(model_path)
    rows = [[rnd.uniform(-2, 2) for _ in range(sizes[0])] for _ in range(25)]
    from array import array
    rows = [list(array("f", r)) for r in rows]
    expected = forward(layers, stored, rows)
    test_path = os.path.join(BUILD, "interop_py_test.nnp")
    write_file(test_path, {"format": "nnp-test", "input": "input", "expected": "expected", "tolerance": 1e-5},
               {"input": ([len(rows), sizes[0]], [v for r in rows for v in r]),
                "expected": ([len(rows), sizes[-1]], [v for r in expected for v in r])})

    r = run(["check", model_path, test_path])
    print("  " + r.stdout.strip())
    if r.returncode != 0:
        fail("neuralnet check on a Python-written model: " + r.stderr.strip())
    info = run(["info", model_path])
    if info.returncode != 0 or "python stdlib" not in info.stdout:
        fail("neuralnet info on a Python-written model")


# ---------------------------------------------------------------- 2. C++ -> Python

def cpp_to_python():
    path = os.path.join(BUILD, "test_roundtrip.nnp")
    if not os.path.exists(path):
        fail("%s missing: run the C++ tests first" % path)
        return
    header, tensors = read_file(path)
    if header.get("format") != "nnp-model" or header.get("metadata", {}).get("note") != "unit test":
        fail("C++-written header not read correctly: %r" % header)
    rnd = random.Random(5)
    features = header["input_shape"][1]
    rows = [[round(rnd.uniform(-1, 1), 6) for _ in range(features)] for _ in range(8)]
    ours = forward(header["layers"], tensors, rows)
    r = run(["predict", path], stdin="\n".join(",".join(repr(v) for v in row) for row in rows))
    if r.returncode != 0:
        fail("neuralnet predict: " + r.stderr.strip())
        return
    theirs = [[float(v) for v in line.split(",")] for line in r.stdout.strip().splitlines()]
    worst = max(abs(a - b) for ra, rb in zip(ours, theirs) for a, b in zip(ra, rb))
    print("  C++-written model run in plain Python vs neuralnet predict: max diff %.2g over %d rows" % (worst, len(rows)))
    if len(theirs) != len(ours) or worst > 1e-5:
        fail("C++ model outputs differ from the Python reference")


# ---------------------------------------------------------------- 3. damaged files

def damaged():
    src = os.path.join(BUILD, "interop_py_model.nnp")
    with open(src, "rb") as f:
        good = f.read()
    bad_path = os.path.join(BUILD, "interop_bad.nnp")
    for label, data in [("truncated", good[:-3]), ("bit flip", good[:-1] + bytes([good[-1] ^ 1])), ("bad magic", b"XLNN" + good[4:])]:
        with open(bad_path, "wb") as f:
            f.write(data)
        if run(["info", bad_path]).returncode == 0:
            fail("C++ accepted a %s file" % label)
        try:
            read_file(bad_path)
            fail("Python accepted a %s file" % label)
        except ValueError:
            pass


if __name__ == "__main__":
    print("interop (Python standard library <-> C++)")
    os.makedirs(BUILD, exist_ok=True)
    for test in (python_to_cpp, cpp_to_python, damaged):
        before = failures
        test()
        print(("ok   " if failures == before else "FAIL ") + test.__name__)
    print("%s: %d failure(s)" % ("FAILED" if failures else "PASSED", failures))
    sys.exit(1 if failures else 0)
