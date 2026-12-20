"""Messages between the Mac and the cloud learner: one small JSON header plus raw number arrays, over TCP.

    b"LIC1" | 8-byte header length | JSON header | the bytes of each array, in the order the header lists them

No pickle anywhere: what arrives is only ever read as JSON and as plain number arrays, so a bad peer cannot
run code here. Sizes are checked before anything is allocated.
"""
from __future__ import annotations

import json
import socket
import struct
import zlib

import numpy as np

MAGIC = b"LIC1"
MAX_HEADER = 1 << 20          # 1 MB
MAX_PAYLOAD = 4 << 30         # 4 GB per message
PIECE = 256 << 10             # 256 KB
_DTYPES = {"uint8", "int8", "int32", "int64", "float16", "float32", "float64", "bool"}


class WireError(ConnectionError):
    pass


def _read(sock: socket.socket, n: int) -> bytearray:
    buf = bytearray(n)
    view, got = memoryview(buf), 0
    while got < n:
        k = sock.recv_into(view[got:], min(n - got, 1 << 20))
        if k == 0:
            raise WireError("the other side closed the connection")
        got += k
    return buf


def send(sock: socket.socket, header: dict, arrays: dict[str, np.ndarray] | None = None, compress: tuple[str, ...] = ()) -> int:
    """Send one message. Arrays named in `compress` go through zlib level 1. Returns the bytes sent."""
    metas, blobs = [], []
    for name, a in (arrays or {}).items():
        shape = list(np.shape(a))                 # taken first: ascontiguousarray turns a single value into a 1-long array
        a = np.ascontiguousarray(a)
        if a.dtype.name not in _DTYPES:
            raise WireError(f"array {name!r} has a type that is not sent: {a.dtype}")
        raw = a.tobytes() if name in compress else memoryview(a.reshape(-1)).cast("B") if a.size else b""
        data = zlib.compress(raw, 1) if name in compress else raw
        metas.append({"name": name, "dtype": a.dtype.name, "shape": shape, "zlib": name in compress, "nbytes": len(data)})
        blobs.append(data)
    head = json.dumps({**header, "_arrays": metas}).encode()
    sock.sendall(MAGIC + struct.pack(">Q", len(head)) + head)
    for data in blobs:
        # In pieces: a socket's timeout covers a whole sendall, so one call for a 40 MB episode on a slow
        # line would time out however steadily it was moving. Each piece gets the full timeout instead.
        view = memoryview(data)
        for a in range(0, len(view), PIECE):
            sock.sendall(view[a:a + PIECE])
    return 12 + len(head) + sum(m["nbytes"] for m in metas)


def recv(sock: socket.socket) -> tuple[dict, dict[str, np.ndarray], int]:
    """Read one message: (header, arrays, bytes read)."""
    first = _read(sock, 12)
    if bytes(first[:4]) != MAGIC:
        raise WireError("not a learner message")
    (n,) = struct.unpack(">Q", first[4:])
    if n > MAX_HEADER:
        raise WireError("header too large")
    header = json.loads(bytes(_read(sock, n)))
    metas = header.pop("_arrays", [])
    if sum(int(m["nbytes"]) for m in metas) > MAX_PAYLOAD:
        raise WireError("message too large")
    arrays, total = {}, 12 + n
    for m in metas:
        if m["dtype"] not in _DTYPES:
            raise WireError(f"unexpected array type {m['dtype']!r}")
        data = _read(sock, int(m["nbytes"]))
        total += int(m["nbytes"])
        if m["zlib"]:
            data = zlib.decompress(data)
        a = np.frombuffer(data, dtype=m["dtype"])
        arrays[m["name"]] = a.reshape(m["shape"])
    return header, arrays, total
