"""neuralnet model zoo: list, download and verify pretrained .nnp models. Python standard library only.

    python3 nnp_zoo.py list
    python3 nnp_zoo.py download minilm_l6 [--dir models]     # fetches the .nnp (+ test files), checks SHA-256
    python3 nnp_zoo.py info toxicity

The catalogue is models/zoo.json in the neuralnet repository (or --catalog PATH/URL). Each entry has the
file's download URL, size and SHA-256, its license and attribution, and test files you can run with
`neuralnet check MODEL TEST` to confirm C++ matches PyTorch on your machine.
"""

import argparse
import hashlib
import json
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CATALOG = os.path.join(HERE, "..", "models", "zoo.json")


def load_catalog(where):
    if where.startswith(("http://", "https://")):
        with urllib.request.urlopen(where, timeout=60) as r:
            return json.load(r)
    with open(where) as f:
        return json.load(f)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url, path, expected_sha, size):
    if os.path.exists(path) and sha256(path) == expected_sha:
        print("  ok (cached)  %s" % os.path.basename(path))
        return
    tmp = path + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "nnp-zoo"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        done = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if size:
                sys.stdout.write("\r  %5.1f%%  %s" % (100.0 * done / size, os.path.basename(path)))
                sys.stdout.flush()
    print()
    got = sha256(tmp)
    if got != expected_sha:
        os.remove(tmp)
        raise SystemExit("checksum mismatch for %s: got %s, expected %s" % (path, got, expected_sha))
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["list", "download", "info"])
    ap.add_argument("name", nargs="?")
    ap.add_argument("--dir", default="models")
    ap.add_argument("--catalog", default=DEFAULT_CATALOG)
    ap.add_argument("--no-tests", action="store_true", help="download only the model, not its test files")
    a = ap.parse_args()
    cat = load_catalog(a.catalog)
    models = cat["models"]
    if a.command == "list":
        for name, m in models.items():
            print("%-14s %7.1f MB  %-22s %s" % (name, m["size"] / 1e6, m["license"].split(" ")[0], m["title"]))
        return
    if a.name not in models:
        raise SystemExit("unknown model %r; try: %s" % (a.name, ", ".join(models)))
    m = models[a.name]
    if a.command == "info":
        print(json.dumps(m, indent=2, ensure_ascii=False))
        return
    os.makedirs(a.dir, exist_ok=True)
    files = [m] + ([] if a.no_tests else m.get("tests", []))
    for f in files:
        download(f["url"], os.path.join(a.dir, f["file"]), f["sha256"], f.get("size"))
    print("license: %s\nattribution: %s" % (m["license"], m["attribution"]))
    print("try: %s" % m.get("cli", "neuralnet info %s/%s" % (a.dir, m["file"])))


if __name__ == "__main__":
    main()
