"""Check every model the Kaggle parity notebook exported against PyTorch's own outputs.

    python3 -I kaggle/verify.py build/kaggle [build/release/neuralnet]

For each NAME.nnp: runs `neuralnet check` on every NAME_test*.nnp, and if NAME_labels.json exists,
the accuracy C++ gets on NAME_test.nnp. Exit code 1 if anything fails.
"""

import glob
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
from nnp_format import read_file  # noqa: E402

folder = sys.argv[1] if len(sys.argv) > 1 else "build/kaggle"
neuralnet = sys.argv[2] if len(sys.argv) > 2 else "build/release/neuralnet"
failures = 0

for model in sorted(glob.glob(os.path.join(folder, "*.nnp"))):
    name = os.path.basename(model)[:-4]
    if "_test" in name:
        continue
    tests = sorted(glob.glob(os.path.join(folder, name + "_test*.nnp")))
    print(name)
    for test in tests:
        r = subprocess.run([neuralnet, "check", model, test], capture_output=True, text=True)
        line = (r.stdout.strip() or r.stderr.strip()).splitlines()
        print("  %-22s %s" % (os.path.basename(test)[len(name) + 1:-4], line[0] if line else "(no output)"))
        for extra in line[1:]:
            print("  " + extra)
        failures += r.returncode != 0
    labels_path = os.path.join(folder, name + "_labels.json")
    if os.path.exists(labels_path) and tests:
        header, tensors = read_file(os.path.join(folder, name + "_test.nnp"))
        shape, x = tensors["input"]
        width = len(x) // shape[0]
        rows = "\n".join(",".join(repr(v) for v in x[r * width:(r + 1) * width]) for r in range(shape[0]))
        r = subprocess.run([neuralnet, "predict", model], input=rows, capture_output=True, text=True)
        labels = json.load(open(labels_path))
        preds = [max(range(len(p)), key=lambda c: p[c]) for p in ([float(v) for v in line.split(",")] for line in r.stdout.split())]
        right = sum(p == t for p, t in zip(preds, labels))
        rp = next((p for p in (os.path.join(folder, "report.json"), os.path.join(folder, "zoo_report.json")) if os.path.exists(p)), None)
        info = json.load(open(rp))["models"].get(name, {}) if rp else {}
        m = info.get("metrics") or {}
        torch_acc = info.get("torch_test_accuracy", m.get("test_accuracy", m.get("test_top1", "?")))
        print("  accuracy in C++ on these samples: %.4f (%d/%d); PyTorch (full test set): %s" % (right / len(labels), right, len(labels), torch_acc))
        failures += len(preds) != len(labels)

# End to end: `neuralnet detect` on a real image file must find the boxes PyTorch found.
for e2e in sorted(glob.glob(os.path.join(folder, "*_e2e.json"))):
    name = os.path.basename(e2e)[:-len("_e2e.json")]
    spec = json.load(open(e2e))
    r = subprocess.run([neuralnet, "detect", os.path.join(folder, name + ".nnp"), os.path.join(folder, spec["image"]),
                        "--conf", str(spec["conf"]), "--iou", str(spec["iou"])], capture_output=True, text=True)
    got = [json.loads(line) for line in r.stdout.splitlines() if line.strip()]
    want = spec["expected"]
    worst = 0.0
    ok = r.returncode == 0 and len(got) == len(want)
    for g, w in zip(got, want):
        ok = ok and g["label"] == w["label"]
        worst = max([worst, abs(g["score"] - w["score"])] + [abs(a - b) for a, b in zip(g["box"], w["box"])])
    ok = ok and worst <= 0.15   # neuralnet prints boxes to 0.1 px
    print("%s e2e: %s: %d boxes from %s (PyTorch %d, truth %d), max diff %.3g  %s" % (
        name, "PASS" if ok else "FAIL", len(got), spec["image"], len(want), len(spec.get("truth", [])), worst, r.stderr.strip()))
    for g in got:
        print("    %-9s %.3f %s" % (g["label"], g["score"], g["box"]))
    failures += not ok

report_path = os.path.join(folder, "report.json")
if not os.path.exists(report_path):
    report_path = os.path.join(folder, "zoo_report.json")
if os.path.exists(report_path):
    errors = json.load(open(report_path)).get("errors", {})
    for section, tb in errors.items():
        print("NOTEBOOK SECTION FAILED: %s\n%s" % (section, tb.strip().splitlines()[-1]))
    failures += len(errors)

print("%s: %d failure(s)" % ("FAILED" if failures else "PASSED", failures))
sys.exit(1 if failures else 0)
