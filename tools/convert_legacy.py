"""Converts .gnn files (magic GLNN, from before the rename) to .nnp (magic NNPF).

Only the preamble and the header's "format"/"producer" strings change; the tensor blob is copied
byte for byte, so its CRC-32 still matches. Other files (images, JSON) are copied as they are.

    python3 tools/convert_legacy.py SRC_DIR DST_DIR
"""
import json, os, shutil, struct, sys

def align64(n):
    return (n + 63) // 64 * 64

def convert(src, dst):
    data = open(src, "rb").read()
    if data[:4] != b"GLNN":
        raise SystemExit(f"{src}: not a legacy file")
    version, header_len = struct.unpack("<IQ", data[4:16])
    header = json.loads(data[16:16 + header_len])
    blob = data[align64(16 + header_len):]
    if len(blob) != header["blob_size"]:
        raise SystemExit(f"{src}: blob size mismatch")
    header["format"] = header["format"].replace("glnn-", "nnp-")
    if "producer" in header:
        header["producer"] = header["producer"].replace("glnn", "neuralnet")
    text = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode()
    head = b"NNPF" + struct.pack("<IQ", version, len(text)) + text
    head += b"\0" * (align64(len(head)) - len(head))
    with open(dst + ".tmp", "wb") as f:
        f.write(head)
        f.write(blob)
    os.replace(dst + ".tmp", dst)

src_dir, dst_dir = sys.argv[1], sys.argv[2]
os.makedirs(dst_dir, exist_ok=True)
for name in sorted(os.listdir(src_dir)):
    src = os.path.join(src_dir, name)
    if name.endswith(".gnn"):
        convert(src, os.path.join(dst_dir, name[:-4] + ".nnp"))
    elif os.path.isfile(src):
        shutil.copy2(src, os.path.join(dst_dir, name))
print("converted", src_dir, "->", dst_dir)
