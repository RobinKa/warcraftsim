"""The remote actors' wire format (fullgame/gateway.py on the learner's machine, fullgame/remoteactor.py on
another): frames over TCP, a handshake with a shared key, and the messages' encodings.

* A frame: its payload's length (uint32), its kind and flags (a byte each), the payload (compressed with
  zstd, or zlib where the other side has no zstd: Python before 3.14 without the zstandard package).
* The handshake: the gateway sends a nonce, the other side the nonce's HMAC under the shared key (a file on
  both machines, KEY_PATH) and its hello (JSON); the gateway answers with its own. A wrong key: closed.
* What the learner reads is never pickled: values go as JSON with their arrays' bytes after it (pack_value),
  so a frame from the network can be no more than data.
* A network call (REQUEST): a game's sides' view steps, the entities' features in float16 (as Trajectory
  keeps them for the learner: the policy acts on what it is trained on), only the step's n entities; the
  answer (REPLY): the orders, their log-probabilities, the value and the memory's state, as SharedRows.answer
  gives them. A view step's ~13 KB in float16 is ~2.8 KB with zstd (recorded Echo Isles games, 56 entities).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import socket
import struct
import zlib
from pathlib import Path

import numpy as np

try:
    from compression import zstd as _zstd  # (Python 3.14)
except ImportError:
    try:
        import zstandard as _zstandard  # noqa: F401

        class _zstd:  # (the zstandard package's, as compression.zstd's two calls)
            @staticmethod
            def compress(b: bytes, level: int = 1) -> bytes:
                return _zstandard.ZstdCompressor(level=level).compress(b)

            @staticmethod
            def decompress(b: bytes) -> bytes:
                return _zstandard.ZstdDecompressor().decompress(b)
    except ImportError:
        _zstd = None

MAGIC = b"WSIM1"
KEY_PATH = Path.home() / ".config" / "warcraftsim" / "remote.key"
HEADER = struct.Struct("<IBB")
MAX_FRAME = 1 << 28
# frame kinds
HELLO, REQUEST, REPLY, PUT, SPEC_ASK, SPEC, BUSY, BYE, READY = range(1, 10)
# flags
ZSTD, ZLIB = 1, 2
CODECS = ("zstd", "zlib") if _zstd is not None else ("zlib",)


class WireError(ConnectionError):
    """The other side closed, or sent what this side cannot read."""


def load_key(path: Path | None = None, create: bool = False) -> bytes:
    """The shared key (hex in a file only its user reads); created with `create` when missing."""
    path = Path(path or KEY_PATH)
    if not path.exists():
        if not create:
            raise FileNotFoundError(f"no key at {path}: copy the learner machine's {KEY_PATH} there")
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(secrets.token_hex(32) + "\n")
    return bytes.fromhex(path.read_text().strip())


# ---- frames ---------------------------------------------------------------------------------------

def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    view, at = memoryview(buf), 0
    while at < n:
        got = sock.recv_into(view[at:], n - at)
        if not got:
            raise WireError("connection closed")
        at += got
    return bytes(buf)


def compress(data: bytes, codec: str | None) -> tuple[bytes, int]:
    if codec == "zstd" and _zstd is not None:
        return _zstd.compress(data, 1), ZSTD
    if codec == "zlib":
        return zlib.compress(data, 1), ZLIB
    return data, 0


def decompress(data: bytes, flags: int) -> bytes:
    if flags & ZSTD:
        if _zstd is None:
            raise WireError("a zstd frame, and no zstd here")
        return _zstd.decompress(data)
    if flags & ZLIB:
        return zlib.decompress(data)
    return data


def send_frame(sock: socket.socket, kind: int, payload: bytes, codec: str | None = None) -> int:
    """-> the bytes sent."""
    data, flags = compress(payload, codec) if codec and len(payload) > 256 else (payload, 0)
    sock.sendall(HEADER.pack(len(data), kind, flags) + data)
    return HEADER.size + len(data)


def recv_frame(sock: socket.socket) -> tuple[int, bytes, int]:
    """-> (kind, payload, the bytes received)."""
    n, kind, flags = HEADER.unpack(_recv_exact(sock, HEADER.size))
    if n > MAX_FRAME:
        raise WireError(f"a frame of {n} bytes")
    return kind, decompress(_recv_exact(sock, n), flags), HEADER.size + n


# ---- the handshake --------------------------------------------------------------------------------

def _mac(key: bytes, nonce: bytes) -> bytes:
    return hmac.new(key, nonce + b"client", hashlib.sha256).digest()


class Refused(WireError):
    """The gateway will not take this side (its code is not the learner's): trying again will not help."""


_CODE: dict[str, str] = {}


def code_version(root: Path | None = None) -> str:
    """A hash of what the actors' games and features run: the package's Python and JASS that they import (not
    the dashboard's, the scripts'), the game's tables the package reads (data/*.json: --full-vocab's order ids,
    order_ids.json, are what a remote game sends the game for the policy's orders; left out until 2026-11-10), the
    native sources and the built shim. A remote machine's must be the learner's: other features, other orders or
    another harness would train the policy on what it does not do here."""
    from .. import paths
    root = Path(root or paths.REPO_ROOT)
    if str(root) not in _CODE:
        pkg = root / "warcraftsim"
        files = [p for p in pkg.glob("*.py")] + [p for d in ("fullgame", "runtime", "harness", "data", "rl")
                                                  for p in (pkg / d).rglob("*")
                                                  if (p.suffix in (".py", ".j") or d == "data" and p.suffix == ".json")
                                                  and "__pycache__" not in p.parts]
        files += [p for p in (root / "native").rglob("*") if p.suffix in (".c", ".h", ".cpp")]
        files += [root / "build" / "shim" / f for f in ("w3shim.dll", "w3launch.exe") if (root / "build" / "shim" / f).exists()]
        h = hashlib.sha256()
        for p in sorted(files):
            h.update(str(p.relative_to(root)).encode() + b"\0" + p.read_bytes() + b"\0")
        _CODE[str(root)] = h.hexdigest()
    return _CODE[str(root)]


def server_handshake(sock: socket.socket, key: bytes, hello: dict | None = None, code: str | None = None,
                     codecs: tuple = CODECS) -> dict:
    """The gateway's side: -> the client's hello (WireError: not a client with the key; with `code`, the
    learner's code_version, one with other code is told so and refused). `codecs`: the compressions it may pick, the
    client's first it has (none: frames uncompressed, selfplay --remote-codec none)."""
    nonce = secrets.token_bytes(32)
    sock.sendall(MAGIC + nonce)
    mac = _recv_exact(sock, 32)
    if not hmac.compare_digest(mac, _mac(key, nonce)):
        raise WireError("wrong key")
    kind, payload, _ = recv_frame(sock)
    if kind != HELLO:
        raise WireError(f"frame {kind} before the hello")
    theirs = json.loads(payload)
    if code is not None and theirs.get("code") != code:
        why = (f"its code ({str(theirs.get('code'))[:12]}) is not the learner's ({code[:12]}): mirror the learner's tree "
               "(warcraftsim/, native/, the built shim) and start again")
        send_frame(sock, HELLO, json.dumps({"refused": why}).encode())
        raise Refused(why)
    mine = dict(hello or {})
    mine["codec"] = next((c for c in theirs.get("codecs", ["zlib"]) if c in CODECS and c in codecs), None)
    send_frame(sock, HELLO, json.dumps(mine).encode())
    return {**theirs, "codec": mine["codec"]}


def client_handshake(sock: socket.socket, key: bytes, hello: dict) -> dict:
    """The remote side's: -> the gateway's hello (its "codec": the frames' compression both sides have).
    Refused: the gateway will not take this machine's code."""
    got = _recv_exact(sock, len(MAGIC) + 32)
    if got[:len(MAGIC)] != MAGIC:
        raise WireError("not a warcraftsim gateway")
    sock.sendall(_mac(key, got[len(MAGIC):]))
    send_frame(sock, HELLO, json.dumps({"code": code_version(), **hello, "codecs": list(CODECS)}).encode())
    kind, payload, _ = recv_frame(sock)
    if kind != HELLO:
        raise WireError(f"frame {kind} instead of the gateway's hello")
    theirs = json.loads(payload)
    if "refused" in theirs:
        raise Refused(theirs["refused"])
    return theirs


# ---- values: JSON and their arrays' bytes (never pickled) -----------------------------------------

_TAGS = ("__a", "__s", "__t", "__d", "__b", "__k")


class PackedChunk:
    """A trajectory's chunk as selfplay.pack_steps packed it (a remote actor's PackedSteps, its "__k" value): from the
    wire into the learner's queue as it came, pickled as PackedSteps pickles (selfplay.unpack_steps of it), never
    unpacked here. Checked whole first (dtypes without objects, each column's bytes, lengths and count as its steps
    ask), so the learner unpacks it as a local actor's; its arrays' bytes as bytearrays, as pack_steps makes them."""

    def __init__(self, packed):
        try:
            layouts, which, cols = packed
            layouts = [tuple(lay) for lay in layouts]
            if not all(isinstance(k, str) for lay in layouts for k in lay) or not isinstance(cols, dict):
                raise WireError("a chunk's layouts")
            which = bytes(which) if isinstance(which, (bytes, bytearray)) else [int(w) for w in which]
            if any(not 0 <= w < len(layouts) for w in which):
                raise WireError("a chunk's step layouts")
            per = [0] * len(layouts)
            for w in which:
                per[w] += 1
            need: dict[str, int] = {}
            for lay, m in zip(layouts, per):
                for k in lay:
                    need[k] = need.get(k, 0) + m
            if set(need) != set(cols):
                raise WireError("a chunk's columns")
            out = {}
            for k, col in cols.items():
                if col[0] is None:
                    vals = list(col[1])
                    if len(vals) != need[k]:
                        raise WireError(f"a chunk's column {k}")
                    out[k] = (None, vals)
                    continue
                blob, lens, dt, trailing = col
                d = np.dtype(dt) if type(dt) is str else None
                if d is None or d.hasobject or not d.itemsize:
                    raise WireError(f"a chunk's column {k}: dtype {dt!r}")
                if type(lens) is tuple:
                    count, total = int(lens[1]), int(lens[0]) * int(lens[1])
                    lens = (int(lens[0]), count)
                else:
                    lens = [int(x) for x in lens]
                    count, total = len(lens), sum(lens)
                trailing = tuple(int(x) for x in trailing)
                if count != need[k] or min(lens if type(lens) is list else lens[:1], default=0) < 0 \
                        or total * int(np.prod(trailing, dtype=np.int64)) * d.itemsize != len(blob):
                    raise WireError(f"a chunk's column {k}: its bytes")
                out[k] = (bytearray(blob), lens, dt, trailing)
        except (TypeError, ValueError, IndexError) as e:
            raise WireError(f"a chunk: {type(e).__name__}: {e}") from None
        self.packed = (layouts, which, out)
        self.n = len(which)

    def __len__(self) -> int:
        return self.n

    def __reduce__(self):
        from .selfplay import unpack_steps
        return unpack_steps, (self.packed,)


def _enc(x, bufs: list):
    if x is None or isinstance(x, (bool, int, float, str)):
        return x
    if isinstance(x, np.ndarray):
        if x.dtype.hasobject:
            raise TypeError("an object array")
        bufs.append(np.ascontiguousarray(x).tobytes())
        return {"__a": [x.dtype.str, list(x.shape), len(bufs) - 1]}
    if isinstance(x, np.generic):
        return {"__s": [x.dtype.str, x.item()]}
    if isinstance(x, dict):
        if all(isinstance(k, str) and not k.startswith("__") for k in x):
            return {k: _enc(v, bufs) for k, v in x.items()}
        return {"__d": [[_enc(k, bufs), _enc(v, bufs)] for k, v in x.items()]}
    if isinstance(x, list):
        pk = getattr(x, "wire_packed", None)  # (selfplay.PackedSteps: its packed arrays, PackedChunk at the other end)
        if pk is not None:
            packed = pk()
            if packed is not None:
                return {"__k": _enc(packed, bufs)}
        return [_enc(v, bufs) for v in x]
    if isinstance(x, tuple):
        return {"__t": [_enc(v, bufs) for v in x]}
    if isinstance(x, (bytes, bytearray)):
        bufs.append(bytes(x))
        return {"__b": len(bufs) - 1}
    if isinstance(x, Path):
        return str(x)
    raise TypeError(f"cannot send a {type(x).__name__}")


def _dec(x, bufs: list):
    if isinstance(x, list):
        return [_dec(v, bufs) for v in x]
    if not isinstance(x, dict):
        return x
    if len(x) == 1:
        (tag, v), = x.items()
        if tag == "__a":
            dtype, shape, i = v
            dt = np.dtype(dtype)
            if dt.hasobject:
                raise WireError("an object array")
            return np.frombuffer(bufs[i], dt).reshape(shape).copy()
        if tag == "__s":
            dt = np.dtype(v[0])
            if dt.hasobject:
                raise WireError("an object scalar")
            return dt.type(v[1])
        if tag == "__t":
            return tuple(_dec(e, bufs) for e in v)
        if tag == "__d":
            return {_dec(k, bufs): _dec(e, bufs) for k, e in v}
        if tag == "__b":
            return bufs[v]
        if tag == "__k":
            return PackedChunk(_dec(v, bufs))
    return {k: _dec(v, bufs) for k, v in x.items()}


def pack_value(x) -> bytes:
    """A value of None, bools, numbers, strings, bytes, lists, tuples, dicts and numpy arrays and scalars (a
    Path as its string) -> bytes: [header length][JSON header][the arrays' bytes, each 8-aligned]."""
    bufs: list[bytes] = []
    head = _enc(x, bufs)
    sizes = [len(b) for b in bufs]
    hj = json.dumps({"v": head, "n": sizes}, separators=(",", ":")).encode()
    out = [struct.pack("<I", len(hj)), hj]
    at = 4 + len(hj)
    for b in bufs:
        pad = -at % 8
        out += [b"\0" * pad, b]
        at += pad + len(b)
    return b"".join(out)


def unpack_value(data: bytes):
    (hn,) = struct.unpack_from("<I", data)
    h = json.loads(data[4:4 + hn])
    bufs, at = [], 4 + hn
    for n in h["n"]:
        at += -at % 8
        if at + n > len(data):
            raise WireError("a value cut short")
        bufs.append(data[at:at + n])
        at += n
    return _dec(h["v"], bufs)


# ---- network calls --------------------------------------------------------------------------------

def _f16(a: np.ndarray) -> np.ndarray:
    """An array as float16 (featnative.to_f16: the CPU's F16C, numpy's values; numpy's conversion took ~27 us a view
    step's ~60 entities)."""
    if a.dtype == np.float16:
        return np.ascontiguousarray(a)
    from .featnative import to_f16
    return to_f16(a)


_ITEM = struct.Struct("<HHHHHBf")  # key length, n, n_own, F, G, flags, guide
_SHARED_NOISE, _AVAIL, _H, _EXPLORE = 1, 2, 4, 8


def pack_request(items: list[tuple[str, dict]]) -> bytes:
    """[(network key, view step)] -> bytes: per item its sizes, then the entities' features (float16, the n
    used), types and current orders (int16), the global vector (float32), the available orders (bits),
    the memory's state going in (float32) and a biased game's bias over the order classes (--explore-bias: its
    nonzero classes, of them the available ones when the step has a mask, as uint16 indices and float32 values; the
    rows encode no other, explore.encode)."""
    out = [struct.pack("<B", len(items))]
    for key, st in items:
        n, kb = int(st["n"]), key.encode()
        ent, glob = st["ent"], np.asarray(st["glob"], np.float32)
        avail, h, bias = st.get("avail"), st.get("h"), st.get("explore")
        flags = (_SHARED_NOISE if st.get("shared_noise") else 0) | (_AVAIL if avail is not None else 0) | \
            (_H if h is not None else 0) | (_EXPLORE if bias is not None else 0)
        out.append(_ITEM.pack(len(kb), n, int(st["n_own"]), ent.shape[1], len(glob), flags, float(st.get("guide") or 0.0)))
        out += [kb, _f16(ent[:n]).tobytes(), np.ascontiguousarray(st["type"][:n], np.int16).tobytes(),
                np.ascontiguousarray(st["cur"][:n], np.int16).tobytes(), glob.tobytes()]
        if avail is not None:
            a = np.asarray(avail).astype(bool, copy=False)
            out += [struct.pack("<H", len(a)), np.packbits(a).tobytes()]
        if h is not None:
            hh = np.asarray(h, np.float32)
            out += [struct.pack("<H", len(hh)), hh.tobytes()]
        if bias is not None:
            b = np.asarray(bias, np.float32)
            keep = b != 0
            if avail is not None:
                k = min(len(a), len(b))
                keep[:k] &= a[:k]
                keep[k:] = False
            idx = np.flatnonzero(keep)
            out += [struct.pack("<HH", len(b), len(idx)), idx.astype(np.uint16).tobytes(), b[idx].tobytes()]
    return b"".join(out)


def unpack_request(data: bytes) -> list[tuple[str, dict]]:
    (count,), at, items = struct.unpack_from("<B", data), 1, []

    def take(nbytes: int) -> bytes:
        nonlocal at
        if at + nbytes > len(data):
            raise WireError("a request cut short")
        b = data[at:at + nbytes]
        at += nbytes
        return b
    for _ in range(count):
        kl, n, n_own, F, G, flags, guide = _ITEM.unpack(take(_ITEM.size))
        key = take(kl).decode()
        st = {"n": n, "n_own": n_own,
              "ent": np.frombuffer(take(2 * n * F), np.float16).reshape(n, F),
              "type": np.frombuffer(take(2 * n), np.int16),
              "cur": np.frombuffer(take(2 * n), np.int16),
              "glob": np.frombuffer(take(4 * G), np.float32)}
        if flags & _AVAIL:
            (na,) = struct.unpack("<H", take(2))
            st["avail"] = np.unpackbits(np.frombuffer(take((na + 7) // 8), np.uint8), count=na).astype(bool)
        if flags & _H:
            (nh,) = struct.unpack("<H", take(2))
            st["h"] = np.frombuffer(take(4 * nh), np.float32)
        if flags & _EXPLORE:  # (--explore-bias: the bias over the order classes, zeros where none came)
            nb, k = struct.unpack("<HH", take(4))
            idx = np.frombuffer(take(2 * k), np.uint16)
            bias = np.zeros(nb, np.float32)
            bias[idx[idx < nb]] = np.frombuffer(take(4 * k), np.float32)[idx < nb]
            st["explore"] = bias
        if flags & _SHARED_NOISE:
            st["shared_noise"] = True
        if guide:
            st["guide"] = guide
        items.append((key, st))
    return items


_ANS = struct.Struct("<iHHff")  # version (-2: no answer), units, memory width, value, entropy


def pack_reply(answers: list[dict | None]) -> bytes:
    """SharedRows.answer's dicts (None: no answer) -> bytes."""
    out = [struct.pack("<B", len(answers))]
    for res in answers:
        if res is None:
            out.append(_ANS.pack(-2, 0, 0, 0.0, 0.0))
            continue
        o, h = len(res["order"]), res.get("h")
        out.append(_ANS.pack(int(res["version"]), o, len(h) if h is not None else 0, res["value"], res["entropy"]))
        out += [np.asarray(res[k], np.int16).tobytes() for k in ("order", "tgt", "bx", "by")]
        out.append(np.asarray(res["logp"], np.float32).tobytes())
        if h is not None:
            out.append(np.asarray(h, np.float32).tobytes())
    return b"".join(out)


def unpack_reply(data: bytes) -> list[dict | None]:
    (count,), at, out = struct.unpack_from("<B", data), 1, []
    for _ in range(count):
        version, o, m, value, entropy = _ANS.unpack_from(data, at)
        at += _ANS.size
        if version == -2:
            out.append(None)
            continue
        res = {}
        for k in ("order", "tgt", "bx", "by"):
            res[k] = np.frombuffer(data, np.int16, o, at).astype(np.int64)
            at += 2 * o
        res["logp"] = np.frombuffer(data, np.float32, o, at).copy()
        at += 4 * o
        res.update(value=float(np.float32(value)), entropy=float(np.float32(entropy)), version=version)
        if m:
            res["h"] = np.frombuffer(data, np.float32, m, at).copy()
            at += 4 * m
        out.append(res)
    return out
