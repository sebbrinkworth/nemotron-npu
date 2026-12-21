#!/usr/bin/env python3
"""Phase 1 exact FP32 CPU golden verifier + real-weight quantization quality auditor
for Nemotron-Labs-Cascade-3-30B-A3B (GGUF v3, nemotron_h_moe).

Usage:
  python3 golden_nemotron.py --gguf model.gguf --token-ids 1,10 --max-new-tokens 4
  python3 golden_nemotron.py --gguf model.gguf --prompt "Hello" --max-new-tokens 8
  python3 golden_nemotron.py --gguf model.gguf --token-ids 1,10 --quant-audit
  python3 golden_nemotron.py --gguf model.gguf --token-ids 1,10 --dump-golden out.npz
"""
import argparse
import ctypes
import json
import math
import mmap
import os
import struct
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LIB_PATH = HERE / "libgguf_ops.so"

# ---------------------------------------------------------------------------
# C library bindings
# ---------------------------------------------------------------------------
_lib = None


def get_lib():
    global _lib
    if _lib is None:
        lib = ctypes.CDLL(str(LIB_PATH))
        lib.gguf_dequant.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
        lib.gguf_dequant.restype = None
        lib.gguf_matmul.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ]
        lib.gguf_matmul.restype = None
        lib.gguf_quant_rows.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int]
        lib.gguf_quant_rows.restype = None
        lib.gguf_round_fp16.argtypes = [ctypes.c_void_p, ctypes.c_int64]
        lib.gguf_round_fp16.restype = None
        lib.gguf_row_bytes.argtypes = [ctypes.c_int, ctypes.c_int64]
        lib.gguf_row_bytes.restype = ctypes.c_int64
        _lib = lib
    return _lib


GGUF_TYPE_F32 = 0
GGUF_TYPE_F16 = 1
GGUF_TYPE_Q8_0 = 8
GGUF_TYPE_IQ4_NL = 20
TYPE_NAMES = {0: "F32", 1: "F16", 8: "Q8_0", 20: "IQ4_NL"}


def _np_ptr(a):
    return ctypes.c_void_p(a.ctypes.data)


def dequant_array(type_id, src_addr, n):
    out = np.empty(n, dtype=np.float32)
    get_lib().gguf_dequant(type_id, ctypes.c_void_p(src_addr), _np_ptr(out), n)
    return out


def quant_rows(W, mode):
    """mode 0 = per-row INT8 (absmax/127), mode 1 = per-row INT4 (absmax/7.5, q in [-8,7])."""
    W = np.ascontiguousarray(W, dtype=np.float32)
    out = np.empty_like(W)
    get_lib().gguf_quant_rows(_np_ptr(W), _np_ptr(out), W.shape[0], W.shape[1], mode)
    return out


# ---------------------------------------------------------------------------
# GGUF v3 streaming/mmap reader
# ---------------------------------------------------------------------------
class _BufReader:
    def __init__(self, buf, pos=0):
        self.buf = buf
        self.pos = pos

    def read(self, n):
        b = self.buf[self.pos:self.pos + n]
        self.pos += n
        return b

    def u32(self):
        return struct.unpack_from("<I", self.buf, self._adv(4))[0]

    def u64(self):
        return struct.unpack_from("<Q", self.buf, self._adv(8))[0]

    def i64(self):
        return struct.unpack_from("<q", self.buf, self._adv(8))[0]

    def _adv(self, n):
        p = self.pos
        self.pos += n
        return p

    def string(self):
        n = self.u64()
        return self.read(n).decode("utf-8", errors="replace")


_GGUF_SCALAR_FMT = {0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2),
                    4: ("<I", 4), 5: ("<i", 4), 6: ("<f", 4), 7: ("<?", 1),
                    10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8)}


class GGUF:
    """Read-only mmap GGUF v3 reader. Only touches pages actually read."""

    def __init__(self, path):
        self.path = str(path)
        self._f = open(self.path, "rb")
        size = os.fstat(self._f.fileno()).st_size
        self.size = size
        # ACCESS_COPY gives a writable Python view without modifying the file;
        # pages are still lazily faulted from page cache (no swap / no RAM spike).
        self.buf = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_COPY)
        self.base_addr = ctypes.addressof(ctypes.c_char.from_buffer(self.buf))
        self._f.close()
        self.meta = {}
        self.tensors = {}
        self._parse()

    def _parse(self):
        r = _BufReader(self.buf)
        magic = r.read(4)
        if magic != b"GGUF":
            raise ValueError(f"not a GGUF file: {magic!r}")
        version = r.u32()
        if version != 3:
            raise ValueError(f"unsupported GGUF version {version}")
        n_tensors = r.u64()
        n_kv = r.u64()
        for _ in range(n_kv):
            key = r.string()
            vtype = r.u32()
            self.meta[key] = self._read_value(r, vtype, key)
        alignment = int(self.meta.get("general.alignment", 32))
        infos = []
        for _ in range(n_tensors):
            name = r.string()
            ndim = r.u32()
            dims = tuple(r.u64() for _ in range(ndim))
            ttype = r.u32()
            offset = r.u64()
            infos.append((name, dims, ttype, offset))
        pos = r.pos
        self.data_offset = (pos + alignment - 1) // alignment * alignment
        for name, dims, ttype, offset in infos:
            self.tensors[name] = {"shape": dims, "type": ttype, "offset": offset,
                                  "addr": self.data_offset + offset}

    def _read_value(self, r, vtype, key):
        if vtype == 8:
            return r.string()
        if vtype == 9:
            etype = r.u32()
            count = r.u64()
            # Skip giant arrays (e.g. 131k token vocab strings) unless small
            if etype == 8:
                if count <= 2048 and key.startswith(("nemotron", "general")):
                    return [r.string() for _ in range(count)]
                for _ in range(count):
                    n = r.u64()
                    r.pos += n
                return None
            fmt, sz = _GGUF_SCALAR_FMT[etype]
            r.pos += sz * count
            return None
        fmt, sz = _GGUF_SCALAR_FMT[vtype]
        return struct.unpack(fmt, r.read(sz))[0]

    def tensor(self, name):
        return self.tensors[name]

    def row_bytes(self, ttype, cols):
        rb = get_lib().gguf_row_bytes(ttype, cols)
        if rb < 0:
            raise ValueError(f"unsupported gguf type {ttype}")
        return rb

    def linear(self, name, X, expert=None):
        """Y = X @ W^T. X float32 [T, cols] -> Y float32 [T, rows].
        For 3D expert tensors, expert selects the expert index (ne2 slice)."""
        t = self.tensors[name]
        shape = t["shape"]
        ttype = t["type"]
        cols = shape[0]
        if len(shape) >= 3 and (expert is not None or shape[2] > 1):
            rows = shape[1]
            assert expert is not None
            n_experts = shape[2]
            assert 0 <= expert < n_experts
            rb = self.row_bytes(ttype, cols)
            addr = t["addr"] + expert * rows * rb
        else:
            rows = shape[1] if len(shape) >= 2 else 1
            rb = self.row_bytes(ttype, cols)
            addr = t["addr"]
        X = np.ascontiguousarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X[None, :]
        T = X.shape[0]
        assert X.shape[1] == cols, f"{name}: expected cols {cols}, got {X.shape[1]}"
        Y = np.empty((T, rows), dtype=np.float32)
        get_lib().gguf_matmul(ttype, ctypes.c_void_p(self.base_addr + addr),
                              _np_ptr(X), _np_ptr(Y), rows, cols, T, rb)
        return Y

    def vector(self, name):
        t = self.tensors[name]
        shape = t["shape"]
        n = int(np.prod(shape))
        return dequant_array(t["type"], self.base_addr + t["addr"], n)

    def matrix(self, name, expert=None):
        """Dequantize full matrix to float32 [rows, cols]."""
        t = self.tensors[name]
        shape = t["shape"]
        ttype = t["type"]
        cols = shape[0]
        if len(shape) >= 3 and (expert is not None or shape[2] > 1):
            rows = shape[1]
            rb = self.row_bytes(ttype, cols)
            addr = t["addr"] + expert * rows * rb
        else:
            rows = shape[1] if len(shape) >= 2 else 1
            rb = self.row_bytes(ttype, cols)
            addr = t["addr"]
        out = np.empty((rows, cols), dtype=np.float32)
        get_lib().gguf_dequant(ttype, ctypes.c_void_p(self.base_addr + addr), _np_ptr(out), rows * cols)
        return out


# ---------------------------------------------------------------------------
# Tokenizer (BPE byte-level + Tekken pre-tokenizer, pure Python)
# ---------------------------------------------------------------------------
def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


class Tokenizer:
    def __init__(self, path):
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        self.vocab = d["model"]["vocab"]
        self.id_to_tok = {v: k for k, v in self.vocab.items()}
        self.merges = {}
        for rank, m in enumerate(d["model"]["merges"]):
            if isinstance(m, str):
                a, b = m.split(" ", 1)
            else:
                a, b = m
            self.merges[(a, b)] = rank
        self.added = {a["content"]: a["id"] for a in d.get("added_tokens", [])}
        for tok, i in self.added.items():
            self.id_to_tok.setdefault(i, tok)
        self._added_sorted = sorted(self.added.keys(), key=len, reverse=True)
        self._b2u = _bytes_to_unicode()
        self._u2b = {v: k for k, v in self._b2u.items()}
        import re
        self._added_re = re.compile("(" + "|".join(re.escape(t) for t in self._added_sorted) + ")") if self._added_sorted else None

    @staticmethod
    def _is_L(c):
        return unicodedata.category(c)[0] == "L"

    @staticmethod
    def _is_N(c):
        return unicodedata.category(c)[0] == "N"

    @staticmethod
    def _is_M(c):
        return unicodedata.category(c)[0] == "M"

    @staticmethod
    def _is_upperish(c):
        return unicodedata.category(c) in ("Lu", "Lt", "Lm", "Lo") or unicodedata.category(c)[0] == "M"

    @staticmethod
    def _is_lowerish(c):
        return unicodedata.category(c) in ("Ll", "Lm", "Lo") or unicodedata.category(c)[0] == "M"

    @classmethod
    def _prefix_ok(cls, c):
        return c not in "\r\n" and not cls._is_L(c) and not cls._is_N(c)

    @classmethod
    def _pretokenize(cls, text):
        """Implements the tokenizer.json Tekken regex alternation (leftmost-first)."""
        n = len(text)
        out = []
        pos = 0
        while pos < n:
            best = None
            # Alt 1: prefix? Upperish* Lowerish+
            for pre in (1, 0):
                if pre and not (pos < n and cls._prefix_ok(text[pos])):
                    continue
                p = pos + pre
                q = p
                while q < n and cls._is_upperish(text[q]):
                    q += 1
                # try all split points? regex greedy upper* then lower+; backtrack
                for mid in range(q, p - 1, -1):
                    e = mid
                    while e < n and cls._is_lowerish(text[e]):
                        e += 1
                    if e > mid:
                        cand = e
                        if best is None or cand > best:
                            best = cand
                        break
                if best is not None:
                    break
            if best is not None:
                out.append(text[pos:best]); pos = best; continue
            # Alt 2: prefix? Upperish+ Lowerish*
            for pre in (1, 0):
                if pre and not (pos < n and cls._prefix_ok(text[pos])):
                    continue
                p = pos + pre
                q = p
                while q < n and cls._is_upperish(text[q]):
                    q += 1
                if q > p:
                    e = q
                    while e < n and cls._is_lowerish(text[e]):
                        e += 1
                    cand = e
                    if best is None or cand > best:
                        best = cand
                    break
            if best is not None:
                out.append(text[pos:best]); pos = best; continue
            c = text[pos]
            # Alt 3: \p{N}
            if cls._is_N(c):
                out.append(c); pos += 1; continue
            # Alt 4: ' '? [^\s\p{L}\p{N}]+ [\r\n/]*
            matched = None
            for pre in (1, 0):
                if pre and c != " ":
                    continue
                p = pos + pre
                q = p
                while q < n and (not text[q].isspace()) and not cls._is_L(text[q]) and not cls._is_N(text[q]):
                    q += 1
                if q > p:
                    e = q
                    while e < n and text[e] in "\r\n/":
                        e += 1
                    matched = e
                    break
            if matched is not None:
                out.append(text[pos:matched]); pos = matched; continue
            # Alt 5: \s*[\r\n]+
            if c.isspace():
                e = pos
                while e < n and text[e].isspace():
                    e += 1
                j = e - 1
                while j >= pos and text[j] not in "\r\n":
                    j -= 1
                if j >= pos:
                    out.append(text[pos:j + 1]); pos = j + 1; continue
                # Alt 6: \s+(?!\S)
                if e == n:
                    out.append(text[pos:e]); pos = e; continue
                if e - pos >= 2:
                    out.append(text[pos:e - 1]); pos = e - 1; continue
                # Alt 7: \s+
                out.append(text[pos:e]); pos = e; continue
            # fallback single char
            out.append(c); pos += 1
        return out

    def _bpe(self, piece):
        s = "".join(self._b2u[b] for b in piece.encode("utf-8"))
        if not s:
            return []
        syms = list(s)
        while len(syms) > 1:
            best_rank = None
            best_i = -1
            for i in range(len(syms) - 1):
                r = self.merges.get((syms[i], syms[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_i = i
            if best_rank is None:
                break
            syms[best_i:best_i + 2] = [syms[best_i] + syms[best_i + 1]]
        ids = []
        for sym in syms:
            i = self.vocab.get(sym)
            if i is None:
                i = self.added.get(sym, self.vocab.get("<unk>", 0))
            ids.append(i)
        return ids

    def encode(self, text, add_bos=True):
        ids = [1] if add_bos else []
        if not text:
            return ids
        parts = self._added_re.split(text) if self._added_re else [text]
        for part in parts:
            if not part:
                continue
            if part in self.added:
                ids.append(self.added[part])
                continue
            for piece in self._pretokenize(part):
                ids.extend(self._bpe(piece))
        return ids

    def decode(self, ids):
        out = []
        buf = bytearray()
        for i in ids:
            tok = self.id_to_tok.get(int(i), "")
            if tok in self.added:
                if buf:
                    out.append(buf.decode("utf-8", errors="replace")); buf.clear()
                out.append(tok)
            else:
                for ch in tok:
                    b = self._u2b.get(ch)
                    if b is not None:
                        buf.append(b)
        if buf:
            out.append(buf.decode("utf-8", errors="replace"))
        return "".join(out)


def format_chat_prompt(prompt, system=None, enable_thinking=True):
    """Matches weights/chat_template.jinja for a single user turn."""
    s = "<|im_start|>system\n"
    if system:
        s += system
    s += "<|im_end|>\n"
    s += "<|im_start|>user\n" + prompt + "<|im_end|>\n"
    s += "<|im_start|>assistant\n"
    s += " thinking" if enable_thinking else " thinking</think>"
    return s


# ---------------------------------------------------------------------------
# Exact math primitives (pure NumPy, unit-testable)
# ---------------------------------------------------------------------------
def silu(x):
    return (x / (1.0 + np.exp(-x))).astype(np.float32)


def softplus(x):
    x = np.asarray(x, dtype=np.float32)
    return (np.logaddexp(np.float32(0.0), x)).astype(np.float32)


def rmsnorm(x, w, eps=1e-5):
    x = np.asarray(x, dtype=np.float32)
    var = np.mean(x * x, axis=-1, keepdims=True)
    return ((x / np.sqrt(var + eps)) * np.asarray(w, dtype=np.float32)).astype(np.float32)


def grouped_rmsnorm(v, w, n_groups=8, eps=1e-5):
    v = np.asarray(v, dtype=np.float32)
    orig = v.shape
    v2 = v.reshape(-1, n_groups, v.shape[-1] // n_groups)
    var = np.mean(v2 * v2, axis=-1, keepdims=True)
    w2 = np.asarray(w, dtype=np.float32).reshape(n_groups, v.shape[-1] // n_groups)
    out = (v2 / np.sqrt(var + eps)) * w2
    return out.reshape(orig).astype(np.float32)


def relu2(x):
    r = np.maximum(x, np.float32(0.0))
    return (r * r).astype(np.float32)


def mamba_conv1d(xbc, conv_w, conv_bias, state=None):
    """Causal depthwise conv1d k=4 + bias + SiLU.
    xbc: [C] current input; conv_w: [C, 4]; conv_bias: [C]; state: [C, 3] or None.
    Returns (out [C], new_state [C, 3])."""
    xbc = np.asarray(xbc, dtype=np.float32)
    C = xbc.shape[0]
    if state is None:
        state = np.zeros((C, 3), dtype=np.float32)
    padded = np.concatenate([state, xbc[:, None]], axis=1)  # [C, 4]
    out = np.sum(padded * conv_w, axis=1) + conv_bias
    out = silu(out)
    return out, padded[:, 1:].copy()


def mamba_ssm_step(x_conv, Bc, Cc, dt, A, D, S, n_groups=8):
    """One token step of Mamba-2 grouped SSM recurrence.
    x_conv [H, D], Bc/Cc [G, N], dt [H], A [H], D [H], S [H, D, N].
    Returns (y [H, D], S_new [H, D, N])."""
    H = x_conv.shape[0]
    G = Bc.shape[0]
    hpg = H // G
    decay = np.exp(dt * A).astype(np.float32)  # [H]
    S_new = S * decay[:, None, None]
    x_dt = x_conv * dt[:, None]  # [H, D]
    B_exp = np.repeat(Bc, hpg, axis=0)  # [H, N]
    S_new = S_new + x_dt[:, :, None] * B_exp[:, None, :]
    C_exp = np.repeat(Cc, hpg, axis=0)  # [H, N]
    y = np.einsum("hdn,hn->hd", S_new, C_exp) + D[:, None] * x_conv
    return y.astype(np.float32), S_new.astype(np.float32)


def moe_route(logits, e_bias, top_k=6, scale=2.5, eps=1e-20):
    """Exact Nemotron-H MoE sigmoid router (n_group=1, topk_group=1).
    Returns (topk_idx [T,k], weights [T,k])."""
    logits = np.asarray(logits, dtype=np.float32)
    single = logits.ndim == 1
    if single:
        logits = logits[None, :]
    scores = (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)
    biased = scores + np.asarray(e_bias, dtype=np.float32)
    idx = np.argsort(-biased, axis=-1)[:, :top_k]
    w = np.take_along_axis(scores, idx, axis=1)
    w = w / (w.sum(axis=-1, keepdims=True) + eps)
    w = (w * scale).astype(np.float32)
    if single:
        return idx[0], w[0]
    return idx, w


def nope_gqa_attention(q, k, v, n_heads=32, n_kv_heads=2, causal=True):
    """NoPE causal GQA attention.
    q: [T, n_heads, D], k/v: [T, n_kv_heads, D]. Returns [T, n_heads*D]."""
    q = np.asarray(q, dtype=np.float32)
    k = np.asarray(k, dtype=np.float32)
    v = np.asarray(v, dtype=np.float32)
    T, H, D = q.shape
    assert k.shape[0] == T and v.shape[0] == T
    group = H // n_kv_heads
    scale = 1.0 / math.sqrt(D)
    k_exp = np.repeat(k, group, axis=1)  # [T, H, D]
    v_exp = np.repeat(v, group, axis=1)
    scores = np.einsum("thd,shd->hts", q, k_exp) * scale  # [H, T, T]
    if causal:
        mask = np.triu(np.ones((T, T), dtype=bool), k=1)
        scores[:, mask] = -np.inf
    scores = scores - scores.max(axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs = probs / probs.sum(axis=-1, keepdims=True)
    out = np.einsum("hts,shd->thd", probs, v_exp)
    return out.reshape(T, H * D).astype(np.float32)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
PATTERN = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"
N_LAYERS = 52
HIDDEN = 2688
MAMBA_HEADS = 64
MAMBA_HEAD_DIM = 64
MAMBA_INNER = 4096
SSM_STATE = 128
SSM_GROUPS = 8
CONV_DIM = 6144
IN_PROJ_OUT = 10304
N_EXPERTS = 128
TOP_K = 6
EXPERT_INTER = 1856
SHARED_INTER = 3712
N_HEADS = 32
N_KV_HEADS = 2
HEAD_DIM = 128
EPS = 1e-5


class QuantScheme:
    def __init__(self, name, non_expert="int8", experts="int4", shared="int8",
                 mamba_io="int8", fp16_act=False):
        self.name = name
        self.non_expert = non_expert  # mamba in/out + attn q/k/v/o + lm_head
        self.experts = experts
        self.shared = shared
        self.mamba_io = mamba_io
        self.fp16_act = fp16_act

    def to_dict(self):
        return dict(name=self.name, non_expert=self.non_expert, experts=self.experts,
                    shared=self.shared, mamba_io=self.mamba_io, fp16_act=self.fp16_act)


def make_scheme(name):
    base = {"name": name, "non_expert": "int8", "experts": "int4", "shared": "int8",
            "mamba_io": "int8", "fp16_act": False}
    parts = name.split("_")
    tag = parts[0].upper()
    if "FP16" in parts[1:]:
        base["fp16_act"] = True
    i4 = "int4_mse" if "MSE" in parts[1:] else "int4"
    base["experts"] = i4
    if tag == "A":
        pass
    elif tag == "B":
        base["shared"] = i4
    elif tag == "C":
        base["shared"] = i4
        base["mamba_io"] = i4
    elif tag == "D":
        base["shared"] = i4
        base["non_expert"] = i4
        base["mamba_io"] = i4
    else:
        raise ValueError(f"unknown audit variant {name}")
    return QuantScheme(**base)


class ModelState:
    def __init__(self, n_layers=N_LAYERS, max_seq=4096):
        self.pos = 0
        self.mamba_conv = {}
        self.mamba_ssm = {}
        self.attn_k = {}
        self.attn_v = {}
        for i, ch in enumerate(PATTERN):
            if ch == "M":
                self.mamba_conv[i] = np.zeros((CONV_DIM, 3), dtype=np.float32)
                self.mamba_ssm[i] = np.zeros((MAMBA_HEADS, MAMBA_HEAD_DIM, SSM_STATE), dtype=np.float32)
            elif ch == "*":
                self.attn_k[i] = np.zeros((max_seq, N_KV_HEADS, HEAD_DIM), dtype=np.float32)
                self.attn_v[i] = np.zeros((max_seq, N_KV_HEADS, HEAD_DIM), dtype=np.float32)


class NemotronModel:
    def __init__(self, gguf):
        self.g = gguf
        # small F32 vectors loaded once (tiny)
        self.vec_cache = {}
        self._load_small()

    def _load_small(self):
        g = self.g
        self.embed = None  # loaded on demand by lookup? token_embd is IQ4_NL huge: use matrix row dequant directly
        self.output_norm = g.vector("output_norm.weight")
        self.layer_norms = {}
        self.ssm_conv_w = {}
        self.ssm_conv_b = {}
        self.ssm_dt_bias = {}
        self.ssm_a = {}
        self.ssm_d = {}
        self.ssm_norm = {}
        self.exp_bias = {}
        for i, ch in enumerate(PATTERN):
            self.layer_norms[i] = g.vector(f"blk.{i}.attn_norm.weight")
            if ch == "M":
                cw = g.matrix(f"blk.{i}.ssm_conv1d.weight")  # ne=(4,6144) -> [6144,4]
                self.ssm_conv_w[i] = np.ascontiguousarray(cw)
                self.ssm_conv_b[i] = g.vector(f"blk.{i}.ssm_conv1d.bias")
                self.ssm_dt_bias[i] = g.vector(f"blk.{i}.ssm_dt.bias")
                self.ssm_a[i] = g.vector(f"blk.{i}.ssm_a")
                self.ssm_d[i] = g.vector(f"blk.{i}.ssm_d")
                self.ssm_norm[i] = g.vector(f"blk.{i}.ssm_norm.weight")  # 4096 (512*8)
            elif ch == "E":
                self.exp_bias[i] = g.vector(f"blk.{i}.exp_probs_b.bias")

    def _embed_token(self, tok_id):
        t = self.g.tensors["token_embd.weight"]
        shape = t["shape"]  # (2688, 131072)
        cols = shape[0]
        ttype = t["type"]
        rb = self.g.row_bytes(ttype, cols)
        addr = t["addr"] + int(tok_id) * rb
        return dequant_array(ttype, self.g.base_addr + addr, cols)

    def _linear(self, name, X, quant=None, kind="none", expert=None):
        """kind: 'non_expert'|'mamba'|'shared'|'expert'|'none'."""
        if quant is None or kind == "none":
            return self.g.linear(name, X, expert=expert)
        mode = "int8"
        if kind == "mamba":
            mode = quant.mamba_io
        elif kind == "shared":
            mode = quant.shared
        elif kind == "expert":
            mode = quant.experts
        else:
            mode = quant.non_expert
        W = self.g.matrix(name, expert=expert)
        qmode = 0 if mode == "int8" else (2 if mode == "int4_mse" else 1)
        Wq = quant_rows(W, qmode)
        X = np.ascontiguousarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X[None, :]
        return (X @ Wq.T).astype(np.float32)

    def step(self, token_id, state, quant=None, layer_stats=None):
        """Run one token through all 52 layers. Returns logits [131072]."""
        x = self._embed_token(token_id).astype(np.float32)
        if quant is not None and quant.fp16_act:
            x = x.astype(np.float16).astype(np.float32)
        T = state.pos
        if T >= state.attn_k.get(5, np.zeros((1,))).shape[0]:
            raise RuntimeError("max_seq exceeded")

        def lin(name, v, kind="none", expert=None):
            y = self._linear(name, v, quant=quant, kind=kind, expert=expert)[0]
            if quant is not None and quant.fp16_act:
                y = y.astype(np.float16).astype(np.float32)
            return y

        for i, ch in enumerate(PATTERN):
            h = rmsnorm(x, self.layer_norms[i], EPS)
            if quant is not None and quant.fp16_act:
                h = h.astype(np.float16).astype(np.float32)
            if ch == "M":
                proj = lin(f"blk.{i}.ssm_in.weight", h, kind="mamba")
                z = proj[0:MAMBA_INNER]
                x_in = proj[MAMBA_INNER:2 * MAMBA_INNER]
                B_flat = proj[8192:9216]
                C_flat = proj[9216:10240]
                dt_raw = proj[10240:10304]
                xbc = np.concatenate([x_in, B_flat, C_flat]).astype(np.float32)
                conv_out, new_conv_state = mamba_conv1d(
                    xbc, self.ssm_conv_w[i], self.ssm_conv_b[i], state.mamba_conv[i])
                state.mamba_conv[i] = new_conv_state
                x_conv = conv_out[0:4096].reshape(MAMBA_HEADS, MAMBA_HEAD_DIM)
                Bc = conv_out[4096:5120].reshape(SSM_GROUPS, SSM_STATE)
                Cc = conv_out[5120:6144].reshape(SSM_GROUPS, SSM_STATE)
                dt = softplus(dt_raw + self.ssm_dt_bias[i])
                y, new_S = mamba_ssm_step(
                    x_conv, Bc, Cc, dt, self.ssm_a[i], self.ssm_d[i],
                    state.mamba_ssm[i], SSM_GROUPS)
                state.mamba_ssm[i] = new_S
                y_flat = y.reshape(MAMBA_INNER)
                if quant is not None and quant.fp16_act:
                    y_flat = y_flat.astype(np.float16).astype(np.float32)
                v = (y_flat * silu(z)).astype(np.float32)
                vnorm = grouped_rmsnorm(v, self.ssm_norm[i], SSM_GROUPS, EPS)
                out = lin(f"blk.{i}.ssm_out.weight", vnorm, kind="mamba")
                delta = out
            elif ch == "E":
                logits_r = self.g.linear(f"blk.{i}.ffn_gate_inp.weight", h)[0]  # F32 router, exact fp32
                idx, w = moe_route(logits_r, self.exp_bias[i], TOP_K, 2.5)
                routed = np.zeros(HIDDEN, dtype=np.float32)
                for k in range(TOP_K):
                    e = int(idx[k])
                    up = lin(f"blk.{i}.ffn_up_exps.weight", h, kind="expert", expert=e)
                    act = relu2(up)
                    if quant is not None and quant.fp16_act:
                        act = act.astype(np.float16).astype(np.float32)
                    down = lin(f"blk.{i}.ffn_down_exps.weight", act, kind="expert", expert=e)
                    routed += w[k] * down
                up_s = lin(f"blk.{i}.ffn_up_shexp.weight", h, kind="shared")
                act_s = relu2(up_s)
                if quant is not None and quant.fp16_act:
                    act_s = act_s.astype(np.float16).astype(np.float32)
                down_s = lin(f"blk.{i}.ffn_down_shexp.weight", act_s, kind="shared")
                delta = routed + down_s
            elif ch == "*":
                q = lin(f"blk.{i}.attn_q.weight", h, kind="non_expert").reshape(N_HEADS, HEAD_DIM)
                k = lin(f"blk.{i}.attn_k.weight", h, kind="non_expert").reshape(N_KV_HEADS, HEAD_DIM)
                v = lin(f"blk.{i}.attn_v.weight", h, kind="non_expert").reshape(N_KV_HEADS, HEAD_DIM)
                state.attn_k[i][T] = k
                state.attn_v[i][T] = v
                # single-query attention over cached keys 0..T (causal, no future)
                q_exp = q  # [H, D]
                K = state.attn_k[i][:T + 1]  # [T+1, KV, D]
                V = state.attn_v[i][:T + 1]
                K_exp = np.repeat(K, N_HEADS // N_KV_HEADS, axis=1)  # [T+1, H, D]
                V_exp = np.repeat(V, N_HEADS // N_KV_HEADS, axis=1)
                scores = np.einsum("hd,shd->hs", q_exp, K_exp) * np.float32(1.0 / math.sqrt(HEAD_DIM))
                scores = scores - scores.max(axis=-1, keepdims=True)
                probs = np.exp(scores)
                probs = probs / probs.sum(axis=-1, keepdims=True)
                attn = np.einsum("hs,shd->hd", probs, V_exp).reshape(4096).astype(np.float32)
                out = lin(f"blk.{i}.attn_output.weight", attn, kind="non_expert")
                delta = out
            else:
                raise ValueError(f"unsupported layer type {ch} at {i}")
            if quant is not None and quant.fp16_act:
                delta = delta.astype(np.float16).astype(np.float32)
            x = (x + delta).astype(np.float32)
            if layer_stats is not None:
                layer_stats.append({
                    "layer": i,
                    "type": ch,
                    "x_rms": float(np.sqrt(np.mean(x * x))),
                    "x_absmax": float(np.max(np.abs(x))),
                    "delta_rms": float(np.sqrt(np.mean(delta * delta))),
                })
        state.pos = T + 1
        xf = rmsnorm(x, self.output_norm, EPS)
        if quant is not None and quant.fp16_act:
            xf = xf.astype(np.float16).astype(np.float32)
        logits = lin("output.weight", xf, kind="non_expert")
        return logits, x

    def forward_ids(self, token_ids, quant=None, collect_stats=False, collect_hidden=False):
        state = ModelState(max_seq=max(len(token_ids), 16))
        stats = [] if collect_stats else None
        hiddens = [] if collect_hidden else None
        logits = None
        for t, tid in enumerate(token_ids):
            ls = [] if collect_stats else None
            logits, x = self.step(int(tid), state, quant=quant, layer_stats=ls)
            if collect_stats:
                stats.append(ls)
            if collect_hidden:
                hiddens.append(x)
        return logits, stats, hiddens


# ---------------------------------------------------------------------------
# Quant audit helpers
# ---------------------------------------------------------------------------
def cosine_sim(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def run_audit(model, token_ids, variants, dump_layer_stats=False):
    t0 = time.time()
    golden_logits, _, golden_hidden = model.forward_ids(
        token_ids, quant=None, collect_stats=dump_layer_stats, collect_hidden=True)
    golden_time = time.time() - t0
    report = {
        "tokens": [int(t) for t in token_ids],
        "golden": {
            "time_s": golden_time,
            "top1": int(np.argmax(golden_logits)),
            "top5": [int(i) for i in np.argsort(-golden_logits)[:5]],
            "logit_norm": float(np.linalg.norm(golden_logits)),
        },
        "variants": {},
    }
    if dump_layer_stats:
        report["golden"]["layer_stats"] = _
    for name in variants:
        scheme = make_scheme(name)
        t1 = time.time()
        logits, stats, hidden = model.forward_ids(
            token_ids, quant=scheme, collect_stats=dump_layer_stats, collect_hidden=True)
        dt = time.time() - t1
        per_layer = [cosine_sim(golden_hidden[i], hidden[i]) for i in range(len(token_ids))]
        vtop1 = int(np.argmax(logits))
        vtop5 = [int(i) for i in np.argsort(-logits)[:5]]
        gtop5 = report["golden"]["top5"]
        entry = {
            "scheme": scheme.to_dict(),
            "time_s": dt,
            "logit_cos_sim": cosine_sim(golden_logits, logits),
            "hidden_cos_sim": per_layer,
            "hidden_cos_sim_min": float(min(per_layer)) if per_layer else None,
            "top1": vtop1,
            "top5": vtop5,
            "top1_match": vtop1 == report["golden"]["top1"],
            "top5_match": vtop1 in gtop5,
            "top5_set_overlap": len(set(vtop5) & set(gtop5)),
            "top1_in_golden_top5": vtop1 in gtop5,
        }
        if dump_layer_stats:
            entry["layer_stats"] = stats
        report["variants"][name] = entry
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def default_gguf():
    cands = sorted((HERE.parent / "weights").glob("*.gguf"))
    return str(cands[0]) if cands else None


def main(argv=None):
    ap = argparse.ArgumentParser(description="Exact FP32 CPU golden verifier for Nemotron Cascade 3 30B-A3B")
    ap.add_argument("--gguf", default=default_gguf(), help="GGUF v3 model path")
    ap.add_argument("--tokenizer", default=str(HERE.parent / "weights" / "tokenizer.json"))
    ap.add_argument("--prompt", default=None, help="Raw prompt text (encoded with chat template if --chat)")
    ap.add_argument("--chat", action="store_true", help="Wrap --prompt with chat_template formatting")
    ap.add_argument("--token-ids", "--tokens", dest="token_ids", default=None,
                    help="Comma-separated raw token IDs (deterministic engine verification)")
    ap.add_argument("--max-new-tokens", type=int, default=0, help="Greedy decode N new tokens")
    ap.add_argument("--dump-layer-stats", action="store_true")
    ap.add_argument("--dump-golden", default=None, help="Write .json or .npz golden dump")
    ap.add_argument("--quant-audit", action="store_true", help="Run quantization quality audit")
    ap.add_argument("--quant-audit-variants", default="A,B,B_FP16",
                    help="Comma-separated variants: A, B (shared INT4), C (+mamba INT4), D (all INT4); suffix _FP16")
    ap.add_argument("--audit-out", default=None, help="Write audit report JSON")
    ap.add_argument("--eos", default="2,11", help="Comma-separated EOS token IDs for generation")
    args = ap.parse_args(argv)

    if args.gguf is None:
        ap.error("no GGUF found; pass --gguf")
    tok = Tokenizer(args.tokenizer) if (args.prompt is not None) else None
    if args.token_ids is not None:
        token_ids = [int(x) for x in args.token_ids.replace(" ", "").split(",") if x != ""]
    elif args.prompt is not None:
        text = format_chat_prompt(args.prompt) if args.chat else args.prompt
        token_ids = tok.encode(text, add_bos=True)
    else:
        ap.error("provide --token-ids or --prompt")

    t0 = time.time()
    g = GGUF(args.gguf)
    model = NemotronModel(g)
    print(f"Loaded GGUF header: {len(g.tensors)} tensors, {len(g.meta)} metadata keys "
          f"({time.time() - t0:.2f}s), tokens={len(token_ids)}", file=sys.stderr)

    eos = {int(x) for x in args.eos.split(",") if x.strip() != ""}

    if args.quant_audit:
        variants = [v.strip() for v in args.quant_audit_variants.split(",") if v.strip()]
        report = run_audit(model, token_ids, variants, dump_layer_stats=args.dump_layer_stats)
        print(json.dumps(report, indent=2))
        if args.audit_out:
            with open(args.audit_out, "w") as f:
                json.dump(report, f, indent=2)
        return 0

    # Golden forward (+ optional greedy generation)
    all_ids = list(token_ids)
    t0 = time.time()
    stats = [] if args.dump_layer_stats else None
    logits = None
    hiddens = []
    state = ModelState(max_seq=len(token_ids) + args.max_new_tokens + 1)
    for t, tid in enumerate(all_ids):
        ls = [] if args.dump_layer_stats else None
        logits, x = model.step(int(tid), state, quant=None, layer_stats=ls)
        if args.dump_layer_stats:
            stats.append(ls)
    if args.dump_layer_stats and logits is not None:
        print(f"Layer stats (last token):")
        for s in stats[-1]:
            print(f"  L{s['layer']:02d} {s['type']}: rms={s['x_rms']:.4f} absmax={s['x_absmax']:.4f} delta_rms={s['delta_rms']:.4f}")

    generated = []
    first_logits = logits.copy()
    for _ in range(args.max_new_tokens):
        nxt = int(np.argmax(logits))
        if nxt in eos:
            break
        generated.append(nxt)
        all_ids.append(nxt)
        logits, x = model.step(nxt, state, quant=None)
    dt = time.time() - t0
    ntok = len(token_ids) + len(generated)
    print(f"Golden forward: {ntok} tokens in {dt:.2f}s ({dt / max(ntok, 1):.2f}s/tok)", file=sys.stderr)
    if args.dump_golden:
        out = {
            "prompt_token_ids": [int(t) for t in token_ids],
            "generated_token_ids": [int(t) for t in generated],
            "all_token_ids": [int(t) for t in all_ids],
            "top1": int(np.argmax(first_logits)),
            "top5": [int(i) for i in np.argsort(-first_logits)[:5]],
        }
        if args.dump_golden.endswith(".npz"):
            np.savez(args.dump_golden, logits=first_logits.astype(np.float32),
                     prompt_token_ids=np.array(token_ids, dtype=np.int64),
                     generated_token_ids=np.array(generated, dtype=np.int64))
        else:
            out["logits"] = [float(v) for v in first_logits]
            if args.dump_layer_stats:
                out["layer_stats"] = stats
            with open(args.dump_golden, "w") as f:
                json.dump(out, f)
    if generated:
        print("Generated token IDs:", generated)
        if tok is not None:
            print("Generated text:", repr(tok.decode(generated)))
    print("Top-5 next tokens:", [int(i) for i in np.argsort(-first_logits)[:5]])
    if tok is not None:
        top5 = [int(i) for i in np.argsort(-first_logits)[:5]]
        print("Top-5 tokens:", [tok.decode([i]) for i in top5])
    return 0


if __name__ == "__main__":
    sys.exit(main())
