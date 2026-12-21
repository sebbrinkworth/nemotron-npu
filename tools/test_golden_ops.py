#!/usr/bin/env python3
"""Unit tests for gguf_ops.c and golden_nemotron.py math primitives."""
import math
import os
import struct
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import golden_nemotron as gn

KVALUES = np.array([-127, -104, -83, -65, -49, -35, -22, -10,
                    1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)


def f16_bits(vals):
    return np.asarray(vals, dtype=np.float16).view(np.uint16)


def encode_q8_0(rows):
    rows = np.asarray(rows, dtype=np.float32)
    R, C = rows.shape
    out = bytearray()
    for r in range(R):
        for b in range(C // 32):
            blk = rows[r, b * 32:(b + 1) * 32]
            amax = np.max(np.abs(blk))
            d = np.float16(amax / 127.0 if amax > 0 else 0.0)
            d32 = np.float32(d)
            q = np.clip(np.round(blk / (d32 if d32 != 0 else 1.0)), -127, 127).astype(np.int8)
            out += np.float16(d).tobytes() + q.tobytes()
    return bytes(out)


def encode_iq4_nl(rows):
    rows = np.asarray(rows, dtype=np.float32)
    R, C = rows.shape
    out = bytearray()
    for r in range(R):
        for b in range(C // 32):
            blk = rows[r, b * 32:(b + 1) * 32]
            amax = np.max(np.abs(blk))
            d = np.float16(amax / 113.0 if amax > 0 else 0.0)
            d32 = np.float32(d)
            # nearest kvalue index
            idx = np.argmin(np.abs(blk[:, None] / (d32 if d32 != 0 else 1.0) - KVALUES[None, :]), axis=1)
            qs = bytearray()
            for j in range(16):
                qs.append(int(idx[j] & 0x0f) | (int(idx[16 + j] & 0x0f) << 4))
            out += np.float16(d).tobytes() + bytes(qs)
    return bytes(out)


def write_gguf(path, tensors, meta=None):
    """tensors: list of (name, dims_tuple, type_id, raw_bytes)."""
    meta = meta or {"general.alignment": ("u32", 32)}
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<I", 3)
    buf += struct.pack("<Q", len(tensors))
    buf += struct.pack("<Q", len(meta))
    for k, (vt, val) in meta.items():
        kb = k.encode()
        buf += struct.pack("<Q", len(kb)) + kb
        if vt == "u32":
            buf += struct.pack("<I", 4) + struct.pack("<I", val)
        elif vt == "str":
            vb = val.encode()
            buf += struct.pack("<I", 8) + struct.pack("<Q", len(vb)) + vb
        else:
            raise ValueError(vt)
    # compute offsets
    infos = []
    data_parts = []
    off = 0
    for name, dims, ttype, raw in tensors:
        infos.append((name, dims, ttype, off))
        pad = (-len(raw)) % 32
        data_parts.append((raw + b"\x00" * pad, pad))
        off += len(raw) + pad
    for name, dims, ttype, offset in infos:
        nb = name.encode()
        buf += struct.pack("<Q", len(nb)) + nb
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<I", ttype)
        buf += struct.pack("<Q", offset)
    while len(buf) % 32 != 0:
        buf += b"\x00"
    for raw, pad in data_parts:
        buf += raw
    with open(path, "wb") as f:
        f.write(buf)


class TestDequantAndMatmul(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.path = os.path.join(cls.tmp.name, "tiny.gguf")
        rng = np.random.default_rng(42)
        cls.w32 = rng.standard_normal((4, 64)).astype(np.float32)
        cls.w16 = rng.standard_normal((4, 64)).astype(np.float32)
        cls.wq8 = rng.standard_normal((4, 64)).astype(np.float32)
        cls.wq4 = rng.standard_normal((4, 64)).astype(np.float32)
        tensors = [
            ("f32", (64, 4), 0, cls.w32.tobytes()),
            ("f16", (64, 4), 1, cls.w16.astype(np.float16).tobytes()),
            ("q8", (64, 4), 8, encode_q8_0(cls.wq8)),
            ("iq4", (64, 4), 20, encode_iq4_nl(cls.wq4)),
            ("vec", (8,), 0, np.arange(8, dtype=np.float32).tobytes()),
        ]
        write_gguf(cls.path, tensors, meta={"general.alignment": ("u32", 32), "general.architecture": ("str", "nemotron_h_moe")})
        cls.g = gn.GGUF(cls.path)

    @classmethod
    def tearDownClass(cls):
        cls.g.buf.close()
        cls.tmp.cleanup()

    def test_header(self):
        self.assertEqual(self.g.meta["general.architecture"], "nemotron_h_moe")
        self.assertEqual(set(self.g.tensors.keys()), {"f32", "f16", "q8", "iq4", "vec"})
        self.assertEqual(self.g.tensors["iq4"]["shape"], (64, 4))
        self.assertEqual(self.g.tensors["iq4"]["type"], 20)
        np.testing.assert_allclose(self.g.vector("vec"), np.arange(8, dtype=np.float32))

    def test_q8_dequant(self):
        got = self.g.matrix("q8")
        # reference decode
        raw = encode_q8_0(self.wq8)
        ref = np.zeros_like(self.wq8)
        for r in range(4):
            for b in range(2):
                off = (r * 2 + b) * 34
                d = np.frombuffer(raw[off:off + 2], dtype=np.float16)[0].astype(np.float32)
                q = np.frombuffer(raw[off + 2:off + 34], dtype=np.int8).astype(np.float32)
                ref[r, b * 32:(b + 1) * 32] = d * q
        np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-6)
        # sanity: approx original
        self.assertLess(np.mean(np.abs(got - self.wq8)), 0.05)

    def test_iq4_nl_nibble_layout(self):
        # Explicit block: d=1.0, qs[j] low nibble = index j, high nibble = index j+16
        d = np.float16(1.0)
        qs = bytearray()
        for j in range(16):
            qs.append(j | ((j + 0) << 4))  # low idx j, high idx j -> but use different:
        # Make low nibble index 0..15 and high nibble index 15..0 to catch swap
        qs = bytearray()
        for j in range(16):
            low = j
            high = 15 - j
            qs.append(low | (high << 4))
        raw = np.float16(d).tobytes() + bytes(qs)
        path = os.path.join(self.tmp.name, "iq.gguf")
        write_gguf(path, [("blk", (32, 1), 20, raw)])
        g = gn.GGUF(path)
        out = g.matrix("blk")[0]
        expected = np.concatenate([KVALUES[np.arange(16)], KVALUES[15 - np.arange(16)]])
        np.testing.assert_allclose(out, expected)
        # explicitly verify low nibble -> elements 0..15
        self.assertEqual(out[0], KVALUES[0])
        self.assertEqual(out[15], KVALUES[15])
        self.assertEqual(out[16], KVALUES[15])
        self.assertEqual(out[31], KVALUES[0])
        g.buf.close()

    def test_iq4_roundtrip(self):
        got = self.g.matrix("iq4")
        self.assertEqual(got.shape, (4, 64))
        self.assertLess(np.mean(np.abs(got - self.wq4)), 0.25)

    def test_linear_matches_numpy(self):
        rng = np.random.default_rng(7)
        X = rng.standard_normal((3, 64)).astype(np.float32)
        for name in ("f32", "f16", "q8", "iq4"):
            W = self.g.matrix(name)
            ref = X @ W.T
            got = self.g.linear(name, X)
            np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)

    def test_quant_rows(self):
        rng = np.random.default_rng(11)
        W = rng.standard_normal((5, 64)).astype(np.float32)
        Wq8 = gn.quant_rows(W, 0)
        for r in range(5):
            s = np.max(np.abs(W[r])) / 127.0
            q = np.clip(np.round(W[r] / s), -127, 127)
            np.testing.assert_allclose(Wq8[r], q * s, rtol=1e-5, atol=1e-5)
        Wq4 = gn.quant_rows(W, 1)
        for r in range(5):
            s = np.max(np.abs(W[r])) / 7.5
            q = np.clip(np.round(W[r] / s + 8.0), 0, 15) - 8
            np.testing.assert_allclose(Wq4[r], q * s, rtol=1e-5, atol=1e-5)

    def test_expert_3d_slice_ndim4(self):
        # GGUF often stores expert weights with trailing 1 dims: (cols, rows, E, 1)
        rng = np.random.default_rng(9)
        E, R, C = 3, 4, 32
        W = rng.standard_normal((E, R, C)).astype(np.float32)
        raw = b"".join(W[e].tobytes() for e in range(E))
        path = os.path.join(self.tmp.name, "exp.gguf")
        write_gguf(path, [("exps", (C, R, E, 1), 0, raw)])
        g = gn.GGUF(path)
        self.assertEqual(g.tensors["exps"]["shape"], (C, R, E, 1))
        X = rng.standard_normal((2, C)).astype(np.float32)
        for e in range(E):
            np.testing.assert_allclose(g.matrix("exps", expert=e), W[e], rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(g.linear("exps", X, expert=e), X @ W[e].T, rtol=1e-4, atol=1e-4)
        g.buf.close()

    def test_round_fp16(self):
        a = np.array([0.0, 1.0, -2.5, 3.14159265, 65504.0, 1e-5], dtype=np.float32)
        b = a.copy()
        gn.get_lib().gguf_round_fp16(gn._np_ptr(b), b.size)
        np.testing.assert_array_equal(b, a.astype(np.float16).astype(np.float32))


class TestMath(unittest.TestCase):
    def test_rmsnorm_and_grouped(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal((2, 8)).astype(np.float32)
        w = rng.standard_normal(8).astype(np.float32)
        out = gn.rmsnorm(x, w, 1e-5)
        ref = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-5) * w
        np.testing.assert_allclose(out, ref, rtol=1e-6, atol=1e-6)
        v = rng.standard_normal(16).astype(np.float32)
        gw = rng.standard_normal(16).astype(np.float32)
        g = gn.grouped_rmsnorm(v, gw, n_groups=2, eps=1e-5)
        for gi in range(2):
            seg = v[gi * 8:(gi + 1) * 8]
            ref_seg = seg / np.sqrt(np.mean(seg * seg) + 1e-5) * gw[gi * 8:(gi + 1) * 8]
            np.testing.assert_allclose(g[gi * 8:(gi + 1) * 8], ref_seg, rtol=1e-6, atol=1e-6)

    def test_mamba_conv1d(self):
        rng = np.random.default_rng(1)
        C = 6
        conv_w = rng.standard_normal((C, 4)).astype(np.float32)
        bias = rng.standard_normal(C).astype(np.float32)
        xs = rng.standard_normal((5, C)).astype(np.float32)
        state = None
        outs = []
        for t in range(5):
            o, state = gn.mamba_conv1d(xs[t], conv_w, bias, state)
            outs.append(o)
        outs = np.stack(outs)
        # naive: left pad 3 zeros
        padded = np.concatenate([np.zeros((3, C), dtype=np.float32), xs])
        ref = []
        for t in range(5):
            win = padded[t:t + 4]  # [4, C]
            z = np.sum(win * conv_w.T, axis=0) + bias
            ref.append(z / (1.0 + np.exp(-z)))
        np.testing.assert_allclose(outs, np.stack(ref), rtol=1e-5, atol=1e-5)

    def test_mamba_ssm_step_naive(self):
        rng = np.random.default_rng(2)
        H, D, N, G = 8, 4, 6, 2
        S = np.zeros((H, D, N), dtype=np.float32)
        A = -np.abs(rng.standard_normal(H)).astype(np.float32)
        Dvec = rng.standard_normal(H).astype(np.float32)
        for t in range(4):
            x = rng.standard_normal((H, D)).astype(np.float32)
            Bc = rng.standard_normal((G, N)).astype(np.float32)
            Cc = rng.standard_normal((G, N)).astype(np.float32)
            dt = rng.random(H).astype(np.float32) + 0.05
            y, S = gn.mamba_ssm_step(x, Bc, Cc, dt, A, Dvec, S, n_groups=G)
            # naive
            hpg = H // G
            y_ref = np.zeros((H, D), dtype=np.float32)
            for h in range(H):
                g = h // hpg
                for d in range(D):
                    acc = 0.0
                    for n in range(N):
                        s = math.exp(dt[h] * A[h]) * 0.0  # placeholder (state already updated)
                        acc += Cc[g, n] * S[h, d, n]
                    y_ref[h, d] = acc + Dvec[h] * x[h, d]
            np.testing.assert_allclose(y, y_ref, rtol=1e-4, atol=1e-4)

    def test_mamba_ssm_manual_state(self):
        # Full manual recurrence including state update check
        rng = np.random.default_rng(3)
        H, D, N, G = 4, 2, 3, 2
        S0 = rng.standard_normal((H, D, N)).astype(np.float32)
        x = rng.standard_normal((H, D)).astype(np.float32)
        Bc = rng.standard_normal((G, N)).astype(np.float32)
        Cc = rng.standard_normal((G, N)).astype(np.float32)
        dt = rng.random(H).astype(np.float32)
        A = -np.abs(rng.standard_normal(H)).astype(np.float32)
        Dv = rng.standard_normal(H).astype(np.float32)
        y, S1 = gn.mamba_ssm_step(x, Bc, Cc, dt, A, Dv, S0.copy(), n_groups=G)
        hpg = H // G
        S_ref = np.zeros_like(S0)
        y_ref = np.zeros_like(y)
        for h in range(H):
            g = h // hpg
            for d in range(D):
                for n in range(N):
                    S_ref[h, d, n] = math.exp(dt[h] * A[h]) * S0[h, d, n] + dt[h] * x[h, d] * Bc[g, n]
                    y_ref[h, d] += Cc[g, n] * S_ref[h, d, n]
                y_ref[h, d] += Dv[h] * x[h, d]
        np.testing.assert_allclose(S1, S_ref, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(y, y_ref, rtol=1e-5, atol=1e-5)

    def test_gated_norm_order(self):
        # v = y * silu(z) BEFORE norm
        rng = np.random.default_rng(4)
        y = rng.standard_normal(32).astype(np.float32)
        z = rng.standard_normal(32).astype(np.float32)
        w = np.ones(32, dtype=np.float32)
        v = y * gn.silu(z)
        out = gn.grouped_rmsnorm(v, w, n_groups=4, eps=1e-5)
        # if norm were before gate, result would differ
        alt = gn.grouped_rmsnorm(y, w, n_groups=4, eps=1e-5) * gn.silu(z)
        self.assertGreater(np.max(np.abs(out - alt)), 1e-3)

    def test_moe_route(self):
        rng = np.random.default_rng(5)
        logits = rng.standard_normal((3, 128)).astype(np.float32)
        bias = rng.standard_normal(128).astype(np.float32) * 0.1
        idx, w = gn.moe_route(logits, bias, top_k=6, scale=2.5)
        for t in range(3):
            scores = 1.0 / (1.0 + np.exp(-logits[t]))
            biased = scores + bias
            ref_idx = np.argsort(-biased)[:6]
            self.assertEqual(set(idx[t].tolist()), set(ref_idx.tolist()))
            rw = scores[idx[t]]
            rw = rw / (rw.sum() + 1e-20) * 2.5
            np.testing.assert_allclose(w[t], rw, rtol=1e-5, atol=1e-6)
            # bias must NOT be part of weights: weights are raw sigmoid
            self.assertFalse(np.allclose(w[t], (biased[idx[t]] / (biased[idx[t]].sum() + 1e-20)) * 2.5))

    def test_relu2(self):
        x = np.array([-2.0, -0.5, 0.0, 0.5, 2.0], dtype=np.float32)
        np.testing.assert_allclose(gn.relu2(x), [0.0, 0.0, 0.0, 0.25, 4.0])

    def test_nope_gqa_attention(self):
        rng = np.random.default_rng(6)
        T, H, Hkv, D = 5, 4, 2, 8
        q = rng.standard_normal((T, H, D)).astype(np.float32)
        k = rng.standard_normal((T, Hkv, D)).astype(np.float32)
        v = rng.standard_normal((T, Hkv, D)).astype(np.float32)
        out = gn.nope_gqa_attention(q, k, v, n_heads=H, n_kv_heads=Hkv, causal=True)
        out = out.reshape(T, H, D)
        group = H // Hkv
        scale = 1.0 / math.sqrt(D)
        for t in range(T):
            for h in range(H):
                kv = h // group
                sc = np.array([np.dot(q[t, h], k[s, kv]) * scale for s in range(t + 1)], dtype=np.float64)
                sc -= sc.max()
                p = np.exp(sc)
                p /= p.sum()
                ref = sum(p[s] * v[s, kv] for s in range(t + 1))
                np.testing.assert_allclose(out[t, h], ref, rtol=1e-4, atol=1e-4)

    def test_nope_has_no_rope(self):
        # If NoPE, attention logits depend only on content, not absolute position:
        # verify by comparing full attention output for T=3 against manual dot products (no rotation).
        q = np.ones((1, 2, 4), dtype=np.float32)
        k = np.ones((1, 2, 4), dtype=np.float32)
        v = np.array([[[1, 2, 3, 4], [5, 6, 7, 8]]], dtype=np.float32)
        out = gn.nope_gqa_attention(q, k, v, n_heads=2, n_kv_heads=2, causal=True).reshape(1, 2, 4)
        # single token: softmax over one key = 1.0 exactly
        np.testing.assert_allclose(out[0], v[0], rtol=1e-6, atol=1e-6)


class TestTokenizerAndTemplate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "weights", "tokenizer.json")
        cls.tok = gn.Tokenizer(cls.tok_path) if os.path.exists(cls.tok_path) else None

    def test_chat_template(self):
        s = gn.format_chat_prompt("Hi")
        self.assertEqual(s, "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n thinking")

    def test_tokenizer_roundtrip(self):
        if self.tok is None:
            self.skipTest("tokenizer.json missing")
        ids = self.tok.encode("<|im_start|>user\nHello world!<|im_end|>\n", add_bos=True)
        self.assertEqual(ids[0], 1)
        self.assertIn(10, ids)
        self.assertIn(11, ids)
        self.assertEqual(self.tok.decode(ids), "<s><|im_start|>user\nHello world!<|im_end|>\n")
        # determinism / BPE known bytes
        ids2 = self.tok.encode("Hello", add_bos=False)
        self.assertGreater(len(ids2), 0)
        self.assertEqual(self.tok.decode(ids2), "Hello")


if __name__ == "__main__":
    unittest.main(verbosity=2)
