"""Read and write .nnp files (neuralnet models and test vectors) with only the Python standard library.

The same byte layout as include/neuralnet/format.h; see docs/FORMAT.md.

    from nnp_format import write_file, read_file
    write_file("x.nnp", {"format": "nnp-test", "input": "input", "expected": "expected"},
               {"input": ([2, 3], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]), "expected": ([2, 1], b"...float32 bytes...")})
    header, tensors = read_file("x.nnp")      # tensors: name -> (shape, array('f'))

Tensor data may be given as any iterable of numbers, an array('f'), or raw little-endian float32
bytes (e.g. numpy_array.astype('<f4').tobytes()).
"""

import json
import os
import struct
import sys
import zlib
from array import array

MAGIC = b"NNPF"
LEGACY_MAGIC = b"GLNN"   # files written before the rename
FORMAT_VERSION = 1
ALIGN = 64
RESERVED = ("tensors", "blob_size", "blob_crc32")
MAX_HEADER = 64 << 20

if array("f").itemsize != 4:
    raise RuntimeError("nnp_format: this Python's array('f') is not 32-bit")


def _align(n):
    return (n + ALIGN - 1) // ALIGN * ALIGN


def _count(shape):
    n = 1
    for d in shape:
        if int(d) != d or d < 0:
            raise ValueError("bad dimension %r in shape %r" % (d, shape))
        n *= int(d)
    return n if shape else 0


def _to_bytes(data, count):
    if isinstance(data, (bytes, bytearray, memoryview)):
        raw = bytes(data)
    else:
        arr = data if isinstance(data, array) and data.typecode == "f" else array("f", data)
        if sys.byteorder != "little":
            arr = array("f", arr)
            arr.byteswap()
        raw = arr.tobytes()
    if len(raw) != count * 4:
        raise ValueError("tensor has %d bytes, shape needs %d" % (len(raw), count * 4))
    return raw


def write_file(path, header, tensors):
    """header: dict (JSON-safe, without the reserved keys). tensors: name -> (shape, data); kept in order."""
    for key in RESERVED:
        if key in header:
            raise ValueError("header key %r is reserved" % key)
    table, blob = {}, bytearray()
    for name, (shape, data) in tensors.items():
        if not name:
            raise ValueError("empty tensor name")
        shape = [int(d) for d in shape]
        count = _count(shape)
        blob.extend(b"\0" * (_align(len(blob)) - len(blob)))
        table[name] = {"dtype": "float32", "shape": shape, "offset": len(blob), "nbytes": count * 4}
        blob.extend(_to_bytes(data, count))
    full = dict(header)
    full["tensors"] = table
    full["blob_size"] = len(blob)
    full["blob_crc32"] = zlib.crc32(blob) & 0xFFFFFFFF
    text = json.dumps(full, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    head = bytearray(MAGIC + struct.pack("<IQ", FORMAT_VERSION, len(text)) + text)
    head.extend(b"\0" * (_align(len(head)) - len(head)))
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(head)
        f.write(blob)
    os.replace(tmp, path)


def read_file(path):
    """Returns (header without reserved keys, {name: (shape, array('f'))}). Raises ValueError on a bad file."""
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < 16 or data[:4] not in (MAGIC, LEGACY_MAGIC):
        raise ValueError("%s: not a .nnp file" % path)
    version, header_len = struct.unpack_from("<IQ", data, 4)
    if version == 0 or version > FORMAT_VERSION:
        raise ValueError("%s: format version %d is newer than this reader" % (path, version))
    if header_len > MAX_HEADER or 16 + header_len > len(data):
        raise ValueError("%s: header length is invalid" % path)
    header = json.loads(data[16:16 + header_len].decode("utf-8"))
    start = _align(16 + header_len)
    size = int(header.get("blob_size", -1))
    if size < 0 or start + size > len(data):
        raise ValueError("%s: file is truncated" % path)
    blob = data[start:start + size]
    if "blob_crc32" in header and (zlib.crc32(blob) & 0xFFFFFFFF) != header["blob_crc32"]:
        raise ValueError("%s: checksum mismatch (file is damaged)" % path)
    tensors = {}
    for name, e in header.get("tensors", {}).items():
        if e.get("dtype") != "float32":
            raise ValueError("%s: tensor %r has unsupported dtype" % (path, name))
        shape, off, nbytes = e["shape"], e["offset"], e["nbytes"]
        if nbytes != _count(shape) * 4 or off < 0 or off + nbytes > size:
            raise ValueError("%s: tensor %r is out of bounds" % (path, name))
        arr = array("f")
        arr.frombytes(blob[off:off + nbytes])
        if sys.byteorder != "little":
            arr.byteswap()
        tensors[name] = (list(shape), arr)
    clean = {k: v for k, v in header.items() if k not in RESERVED}
    return clean, tensors
