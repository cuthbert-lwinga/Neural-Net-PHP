"""Turn the model zoo notebook's output into the release catalogue and model cards.

    python3 -I kaggle/make_zoo_release.py build/zoo [--base-url URL]

Writes models/zoo.json (files, sizes, SHA-256, licenses, metrics), models/README.md (one card per
model) and NOTICE. The .nnp files themselves stay in build/zoo: upload them as release assets at
--base-url (default: the repository's GitHub release "models-v2"); they are too big for git.
"""

import argparse
import glob
import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_BASE = "https://github.com/cuthbert-lwinga/Neural-Net-PHP/releases/download/models-v2/"
ORDER = ["minilm_l6", "bge_small_en", "toxicity", "blazeface", "lang_id", "spam", "har", "ocr_line", "textlines", "photo_quality", "doodle"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def entry(path, base):
    name = os.path.basename(path)
    return {"file": name, "url": base + name, "size": os.path.getsize(path), "sha256": sha256(path)}


def fmt_metric(v):
    if isinstance(v, float):
        return "%.4g" % v
    if isinstance(v, dict):
        return ", ".join("%s %s" % (k, fmt_metric(x)) for k, x in v.items())
    return str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--base-url", default=DEFAULT_BASE)
    a = ap.parse_args()
    report = json.load(open(os.path.join(a.folder, "zoo_report.json")))
    catalog = {"format": "nnp-zoo", "version": 1, "base_url": a.base_url, "models": {}}
    cards = ["# neuralnet model zoo", "",
             "Pretrained models for neuralnet, each under a clearly permissive license. Download with",
             "`python3 python/nnp_zoo.py download NAME` (checks SHA-256), then run them with the `neuralnet` tool or the C++ API.",
             "Every model ships with test files: `neuralnet check MODEL TEST` confirms C++ gives the same answers as PyTorch.", "",
             "| model | what it does | size | license |", "|---|---|---|---|"]
    body = []
    names = [n for n in ORDER if n in report["models"]] + [n for n in report["models"] if n not in ORDER]
    for name in names:
        info = report["models"][name]
        model_path = os.path.join(a.folder, name + ".nnp")
        if not os.path.exists(model_path):
            continue
        e = entry(model_path, a.base_url)
        tests = sorted(glob.glob(os.path.join(a.folder, name + "_test*.nnp")))
        assets = sorted(glob.glob(os.path.join(a.folder, name + "_*.png")) + glob.glob(os.path.join(a.folder, name + "_*.json")))
        e["tests"] = [entry(p, a.base_url) for p in tests + assets]
        e.update({k: info[k] for k in ("title", "kind", "output", "source", "license", "attribution", "use", "cli") if k in info})
        if "metrics" in info:
            e["metrics"] = info["metrics"]
        catalog["models"][name] = e
        cards.append("| [`%s`](#%s) | %s | %.1f MB | %s |" % (name, name.replace("_", "-"), info.get("title", ""), e["size"] / 1e6,
                                                         info.get("license", "")))
        body += ["", "## %s" % name, "", "**%s**: %s" % (info.get("title", name), info.get("kind", "")), "",
                 "- **Output:** %s" % info.get("output", ""), "- **Use it for:** %s" % info.get("use", ""),
                 "- **Try:** `%s`" % info.get("cli", ""), "- **Source:** %s" % info.get("source", ""),
                 "- **License:** %s" % info.get("license", ""), "- **Attribution:** %s" % info.get("attribution", ""),
                 "- **File:** `%s` (%.1f MB, SHA-256 `%s…`)" % (e["file"], e["size"] / 1e6, e["sha256"][:16])]
        for k, v in (info.get("metrics") or {}).items():
            if k not in ("sample_reads", "sentences_per_language"):
                body.append("- **%s:** %s" % (k.replace("_", " "), fmt_metric(v)))
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    with open(os.path.join(ROOT, "models", "zoo.json"), "w") as f:
        json.dump(catalog, f, indent=1, ensure_ascii=False)
    with open(os.path.join(ROOT, "models", "README.md"), "w") as f:
        f.write("\n".join(cards + body) + "\n")
    notice = ["neuralnet", "Copyright 2026 Cuthbert Lwinga", "", "Licensed under the Apache License, Version 2.0 (see LICENSE).", "",
              "Bundled third-party code:", "- Eigen (third_party/eigen): MPL-2.0", "- stb_image (third_party/stb): public domain / MIT", "",
              "Pretrained models distributed through the model zoo (models/zoo.json):"]
    for name, e in catalog["models"].items():
        notice.append("- %s: %s. %s" % (name, e.get("license", ""), e.get("attribution", "")))
    with open(os.path.join(ROOT, "NOTICE"), "w") as f:
        f.write("\n".join(notice) + "\n")
    total = sum(e["size"] + sum(t["size"] for t in e["tests"]) for e in catalog["models"].values())
    print("models/zoo.json: %d models, %.1f MB of release assets in %s" % (len(catalog["models"]), total / 1e6, a.folder))


if __name__ == "__main__":
    main()
