//! 3FS-style content-addressed `O_DIRECT` NVMe prefix cache for
//! Nemotron-Cascade-3 `ModelState` checkpoints.
//!
//! Zero external dependencies beyond `libc`. Stores full Mamba-2 (`conv_state`
//! + `ssm_state`) and INT8 GQA KV (`k`, `k_scale`, `v`, `v_scale`) plus token
//! history and optional logits in a 4096-byte aligned binary format keyed by a
//! deterministic 128-bit prefix hash. Quest page min/max boxes are rebuilt from
//! the restored K codes on load (~1-2 ms per 10K tokens, zero disk bytes).
//!
//! Layout matches `crate::state::ModelState` / `KvCache`:
//!   conv_state: `[mamba_layer][3][6144]` f32
//!   ssm_state:  `[mamba_layer][64][64][128]` f32
//!   kv compact: `[attn_layer][kv_head][pos * 128]` i8
//!               `[attn_layer][kv_head][pos]` f32 scales
//!
//! File layout (all sections 4096-byte aligned):
//!   header     4096 B  (`NCHK\0\0\0\x01` + payload checksum)
//!   tokens     pos * 4 B
//!   mamba_conv 23 * 6144 * 3 * 4 B
//!   mamba_ssm  23 * 64 * 64 * 128 * 4 B
//!   kv_data    per layer: k[heads*pos*128] i8, k_scale[heads*pos] f32,
//!              v[heads*pos*128] i8, v_scale[heads*pos] f32
//!   logits     optional 131072 * 4 B

use std::collections::{HashMap, HashSet};
use std::ffi::CString;
use std::fmt;
use std::fs;
use std::io::{self, Read};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};

use crate::cpu_ops::{
    CONV_DIM, HEAD_DIM, MAMBA_HEAD_DIM, MAMBA_HEADS, N_ATTN_LAYERS, N_KV_HEADS, N_MAMBA_LAYERS,
    SSM_STATE,
};
use crate::state::ModelState;

pub const PAGE_SIZE: usize = 4096;
pub const MAGIC: [u8; 8] = *b"NCHK\0\0\0\x01";
pub const FORMAT_VERSION: u32 = 1;

pub const CONV_CHANNELS: usize = 3;
pub const CONV_STATE_PER_LAYER: usize = CONV_CHANNELS * CONV_DIM;
pub const SSM_STATE_PER_LAYER: usize = MAMBA_HEADS * MAMBA_HEAD_DIM * SSM_STATE;
pub const VOCAB_SIZE: usize = 131_072;
pub const LOGITS_BYTES: usize = VOCAB_SIZE * 4;

pub const DEFAULT_LRU_CAP_BYTES: u64 = 8 * 1024 * 1024 * 1024;
pub const DEFAULT_STRIDE: usize = 2048;

// Header field offsets (all little-endian).
const H_MAGIC: usize = 0; // 8
const H_VERSION: usize = 8; // u32
const H_FLAGS: usize = 12; // u32
const H_MODEL_FP: usize = 16; // u64
const H_POS: usize = 24; // u64
const H_N_MAMBA: usize = 32; // u64
const H_N_ATTN: usize = 40; // u64
const H_HAS_LOGITS: usize = 48; // u64
const H_TOKENS_LEN: usize = 56; // u64 logical bytes
const H_CONV_LEN: usize = 64; // u64 logical bytes
const H_SSM_LEN: usize = 72; // u64 logical bytes
const H_KV_LEN: usize = 80; // u64 logical bytes
const H_LOGITS_LEN: usize = 88; // u64 logical bytes
const H_CHECKSUM: usize = 96; // u64
const H_HASH1: usize = 104; // u64
const H_HASH2: usize = 112; // u64

#[derive(Debug)]
pub enum CacheError {
    Io(io::Error),
    InvalidFormat(String),
    ChecksumMismatch { expected: u64, got: u64 },
    TokenMismatch,
    InvalidArgument(String),
}

impl fmt::Display for CacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CacheError::Io(e) => write!(f, "io error: {e}"),
            CacheError::InvalidFormat(s) => write!(f, "invalid format: {s}"),
            CacheError::ChecksumMismatch { expected, got } => {
                write!(f, "checksum mismatch: expected {expected:#018x}, got {got:#018x}")
            }
            CacheError::TokenMismatch => write!(f, "token verification failed"),
            CacheError::InvalidArgument(s) => write!(f, "invalid argument: {s}"),
        }
    }
}

impl std::error::Error for CacheError {}

impl From<io::Error> for CacheError {
    fn from(e: io::Error) -> Self {
        CacheError::Io(e)
    }
}

/// 128-bit content-addressed prefix hash (two independent keyed 64-bit hashes).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PrefixHash {
    pub h1: u64,
    pub h2: u64,
}

impl PrefixHash {
    #[inline]
    pub fn from_u64(lane1: u64, lane2: u64) -> Self {
        Self { h1: lane1, h2: lane2 }
    }

    /// 32 lowercase hex characters (`<h1:016x><h2:016x>`).
    pub fn hex(&self) -> String {
        format!("{:016x}{:016x}", self.h1, self.h2)
    }

    pub fn parse_hex(s: &str) -> Option<Self> {
        if s.len() != 32 || !s.is_ascii() {
            return None;
        }
        let h1 = u64::from_str_radix(&s[..16], 16).ok()?;
        let h2 = u64::from_str_radix(&s[16..], 16).ok()?;
        Some(Self { h1, h2 })
    }

    /// Parse `<32hex>.nchk` filename.
    pub fn parse_filename(name: &str) -> Option<Self> {
        let stem = name.strip_suffix(".nchk")?;
        Self::parse_hex(stem)
    }
}

#[inline(always)]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Deterministic 128-bit keyed rolling prefix hash over
/// `(model_fingerprint, token_ids[0..pos])`.
///
/// Uses two independent 64-bit keyed accumulators over 4-token chunks with
/// rotate/xor rolling mixing and splitmix64 finalization. Intentionally branch-
/// free and unrolled so 10K tokens complete in well under 2 us.
pub fn hash_prefix(model_fingerprint: u64, tokens: &[u32]) -> PrefixHash {
    const K1: u64 = 0x243F_6A88_85A3_08D3;
    const K2: u64 = 0x1319_8A2E_0370_7344;

    let seed1 = splitmix64(model_fingerprint ^ K1);
    let seed2 = splitmix64(model_fingerprint ^ K2);
    let mut a0 = seed1;
    let mut a1 = seed1.rotate_left(23) ^ 0x9E37_79B9_7F4A_7C15;
    let mut a2 = seed1.rotate_left(41) ^ 0xD1B5_4A32_D192_ED03;
    let mut b0 = seed2;
    let mut b1 = seed2.rotate_left(29) ^ 0xC2B2_AE3D_27D4_EB4F;
    let mut b2 = seed2.rotate_left(13) ^ 0x1656_67B1_9E37_79F9;
    let n = tokens.len();
    let mut idx = 0usize;
    // Unrolled 16-token loop: 8 unaligned u64 loads (2 tokens each), two 8-token
    // folds with cheap rotates/xors, two independent accumulator lanes per key.
    while idx + 16 <= n {
        unsafe {
            let p = tokens.as_ptr().add(idx) as *const u64;
            let w0 = u64::from_le(p.read_unaligned());
            let w1 = u64::from_le(p.add(1).read_unaligned());
            let w2 = u64::from_le(p.add(2).read_unaligned());
            let w3 = u64::from_le(p.add(3).read_unaligned());
            let m0 = (w0 ^ w1.rotate_left(13)) ^ ((w2 ^ w3.rotate_left(29)).rotate_left(37));
            let w4 = u64::from_le(p.add(4).read_unaligned());
            let w5 = u64::from_le(p.add(5).read_unaligned());
            let w6 = u64::from_le(p.add(6).read_unaligned());
            let w7 = u64::from_le(p.add(7).read_unaligned());
            let m1 = (w4 ^ w5.rotate_left(17)) ^ ((w6 ^ w7.rotate_left(31)).rotate_left(41));
            a0 = a0.rotate_left(5).wrapping_add(m0);
            b0 = b0.rotate_left(7).wrapping_add(m0);
            a1 = a1.rotate_left(11).wrapping_add(m1);
            b1 = b1.rotate_left(13).wrapping_add(m1);
        }
        idx += 16;
    }
    while idx + 4 <= n {
        unsafe {
            let p = tokens.as_ptr().add(idx) as *const u64;
            let w0 = u64::from_le(p.read_unaligned());
            let w1 = u64::from_le(p.add(1).read_unaligned());
            let m = w0 ^ w1.rotate_left(17);
            a0 = a0.rotate_left(5).wrapping_add(m);
            b0 = b0.rotate_left(7).wrapping_add(m);
        }
        idx += 4;
    }
    while idx < n {
        let x = unsafe { *tokens.get_unchecked(idx) } as u64;
        a2 = a2.rotate_left(17).wrapping_add(x);
        b2 = b2.rotate_left(19).wrapping_add(x.rotate_left(13));
        idx += 1;
    }
    let len_mix = (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let h1 = splitmix64(
        a0.rotate_left(7)
            ^ a1.rotate_left(19)
            ^ a2.rotate_left(37)
            ^ len_mix
            ^ seed1,
    );
    let h2 = splitmix64(
        b0.rotate_left(11)
            ^ b1.rotate_left(23)
            ^ b2.rotate_left(41)
            ^ len_mix
            ^ seed2,
    );
    PrefixHash { h1, h2 }
}

/// Streaming 64-bit checksum (xxh64-style unrolled multiply-xor over 32-byte
/// blocks). Fast enough to run at memory bandwidth on 80 MB payloads.
#[derive(Clone)]
pub struct PayloadHasher {
    lanes: [u64; 4],
    buf: [u8; 32],
    buf_len: usize,
    total: u64,
}

impl PayloadHasher {
    pub fn new() -> Self {
        Self {
            lanes: [
                0x9E37_79B1_85EB_CA87,
                0xC2B2_AE3D_27D4_EB4F,
                0x1656_67B1_9E37_79F9,
                0x27D4_EB2F_1656_67C5,
            ],
            buf: [0u8; 32],
            buf_len: 0,
            total: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        if data.is_empty() {
            return;
        }
        self.total = self.total.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (32 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 32 {
                let blk = self.buf;
                Self::process_block(&mut self.lanes, &blk);
                self.buf_len = 0;
            }
        }
        while data.len() >= 32 {
            Self::process_block(&mut self.lanes, &data[..32]);
            data = &data[32..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    #[inline(always)]
    fn process_block(lanes: &mut [u64; 4], block: &[u8]) {
        const P1: u64 = 0x9E37_79B1_85EB_CA87;
        const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
        for i in 0..4 {
            let off = i * 8;
            let v = u64::from_le_bytes(block[off..off + 8].try_into().unwrap());
            lanes[i] = (lanes[i] ^ v)
                .wrapping_mul(P1)
                .rotate_left(31)
                .wrapping_mul(P2);
        }
    }

    pub fn finish(mut self) -> u64 {
        if self.buf_len > 0 {
            for b in &mut self.buf[self.buf_len..] {
                *b = 0;
            }
            let blk = self.buf;
            Self::process_block(&mut self.lanes, &blk);
        }
        let mut h = self.lanes[0]
            .rotate_left(1)
            .wrapping_add(self.lanes[1].rotate_left(7))
            .wrapping_add(self.lanes[2].rotate_left(12))
            .wrapping_add(self.lanes[3].rotate_left(18))
            ^ self.total.wrapping_mul(0x9E37_79B1_85EB_CA87);
        h = (h ^ (h >> 33)).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
        h = (h ^ (h >> 29)).wrapping_mul(0x1656_67B1_9E37_79F9);
        h ^ (h >> 32)
    }
}

impl Default for PayloadHasher {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
fn pad4096(n: usize) -> usize {
    (n + PAGE_SIZE - 1) & !(PAGE_SIZE - 1)
}

/// 4096-byte aligned bounce buffer (required by `O_DIRECT`).
pub struct AlignedBuf {
    ptr: *mut u8,
    cap: usize,
}

impl AlignedBuf {
    pub fn new(min_len: usize) -> Self {
        let cap = pad4096(min_len.max(1));
        let mut ptr: *mut libc::c_void = std::ptr::null_mut();
        let rc = unsafe { libc::posix_memalign(&mut ptr, PAGE_SIZE, cap) };
        if rc != 0 {
            panic!("posix_memalign({cap}) failed: {rc}");
        }
        Self { ptr: ptr as *mut u8, cap }
    }

    #[inline]
    pub fn cap(&self) -> usize {
        self.cap
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.cap) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.cap) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        unsafe { libc::free(self.ptr as *mut libc::c_void) };
    }
}

/// Compact checkpoint payload matching `ModelState` tensor layouts.
#[derive(Clone, Debug, PartialEq)]
pub struct NvmeCheckpoint {
    pub model_fingerprint: u64,
    /// Exact token ids `[0..pos]`; `pos == tokens.len()`.
    pub tokens: Vec<u32>,
    /// `[mamba_layer][3][6144]` f32.
    pub conv_state: Vec<f32>,
    /// `[mamba_layer][64][64][128]` f32.
    pub ssm_state: Vec<f32>,
    /// `[attn_layer][kv_head][pos * 128]` i8.
    pub kv_k: Vec<i8>,
    /// `[attn_layer][kv_head][pos]` f32.
    pub kv_k_scale: Vec<f32>,
    /// `[attn_layer][kv_head][pos * 128]` i8.
    pub kv_v: Vec<i8>,
    /// `[attn_layer][kv_head][pos]` f32.
    pub kv_v_scale: Vec<f32>,
    /// Optional full-vocab logits (`VOCAB_SIZE` f32).
    pub logits: Option<Vec<f32>>,
}

impl NvmeCheckpoint {
    #[inline]
    pub fn pos(&self) -> usize {
        self.tokens.len()
    }

    pub fn new_zeroed(model_fingerprint: u64, pos: usize, with_logits: bool) -> Self {
        let kv_elems = N_ATTN_LAYERS * N_KV_HEADS * pos * HEAD_DIM;
        let scale_elems = N_ATTN_LAYERS * N_KV_HEADS * pos;
        Self {
            model_fingerprint,
            tokens: vec![0u32; pos],
            conv_state: vec![0f32; N_MAMBA_LAYERS * CONV_STATE_PER_LAYER],
            ssm_state: vec![0f32; N_MAMBA_LAYERS * SSM_STATE_PER_LAYER],
            kv_k: vec![0i8; kv_elems],
            kv_k_scale: vec![0f32; scale_elems],
            kv_v: vec![0i8; kv_elems],
            kv_v_scale: vec![0f32; scale_elems],
            logits: if with_logits { Some(vec![0f32; VOCAB_SIZE]) } else { None },
        }
    }

    pub fn prefix_hash(&self) -> PrefixHash {
        hash_prefix(self.model_fingerprint, &self.tokens)
    }

    fn validate(&self) -> Result<(), CacheError> {
        let pos = self.tokens.len();
        let conv = N_MAMBA_LAYERS * CONV_STATE_PER_LAYER;
        let ssm = N_MAMBA_LAYERS * SSM_STATE_PER_LAYER;
        let kv_elems = N_ATTN_LAYERS * N_KV_HEADS * pos * HEAD_DIM;
        let scale_elems = N_ATTN_LAYERS * N_KV_HEADS * pos;
        if self.conv_state.len() != conv {
            return Err(CacheError::InvalidArgument(format!(
                "conv_state len {} != {conv}",
                self.conv_state.len()
            )));
        }
        if self.ssm_state.len() != ssm {
            return Err(CacheError::InvalidArgument(format!(
                "ssm_state len {} != {ssm}",
                self.ssm_state.len()
            )));
        }
        if self.kv_k.len() != kv_elems || self.kv_v.len() != kv_elems {
            return Err(CacheError::InvalidArgument(format!(
                "kv len ({}, {}) != {kv_elems}",
                self.kv_k.len(),
                self.kv_v.len()
            )));
        }
        if self.kv_k_scale.len() != scale_elems || self.kv_v_scale.len() != scale_elems {
            return Err(CacheError::InvalidArgument(format!(
                "kv_scale len ({}, {}) != {scale_elems}",
                self.kv_k_scale.len(),
                self.kv_v_scale.len()
            )));
        }
        if let Some(l) = &self.logits {
            if l.len() != VOCAB_SIZE {
                return Err(CacheError::InvalidArgument(format!(
                    "logits len {} != {VOCAB_SIZE}",
                    l.len()
                )));
            }
        }
        Ok(())
    }

    /// Capture a `ModelState` into a compact checkpoint payload.
    pub fn from_state(state: &ModelState, model_fingerprint: u64, logits: Option<&[f32]>) -> Self {
        let pos = state.pos.min(state.tokens.len()).min(state.kv.cap);
        let kv_head_elems = pos * HEAD_DIM;
        let k_layer = N_KV_HEADS * kv_head_elems;
        let ks_layer = N_KV_HEADS * pos;
        let mut kv_k = vec![0i8; N_ATTN_LAYERS * k_layer];
        let mut kv_k_scale = vec![0f32; N_ATTN_LAYERS * ks_layer];
        let mut kv_v = vec![0i8; N_ATTN_LAYERS * k_layer];
        let mut kv_v_scale = vec![0f32; N_ATTN_LAYERS * ks_layer];
        for l in 0..N_ATTN_LAYERS {
            for kvh in 0..N_KV_HEADS {
                let dst_off = (l * N_KV_HEADS + kvh) * kv_head_elems;
                let src = &state.kv.k_head(l, kvh)[..kv_head_elems];
                kv_k[dst_off..dst_off + kv_head_elems].copy_from_slice(src);
                let src_v = &state.kv.v_head(l, kvh)[..kv_head_elems];
                kv_v[dst_off..dst_off + kv_head_elems].copy_from_slice(src_v);
                let sdst = (l * N_KV_HEADS + kvh) * pos;
                kv_k_scale[sdst..sdst + pos]
                    .copy_from_slice(&state.kv.k_scale_head(l, kvh)[..pos]);
                kv_v_scale[sdst..sdst + pos]
                    .copy_from_slice(&state.kv.v_scale_head(l, kvh)[..pos]);
            }
        }
        let logits_vec = logits.and_then(|l| {
            if l.len() == VOCAB_SIZE {
                Some(l.to_vec())
            } else {
                None
            }
        });
        Self {
            model_fingerprint,
            tokens: state.tokens[..pos].to_vec(),
            conv_state: state.conv_state.clone(),
            ssm_state: state.ssm_state.clone(),
            kv_k,
            kv_k_scale,
            kv_v,
            kv_v_scale,
            logits: logits_vec,
        }
    }

    /// Restore this checkpoint into `state`, rebuilding Quest page boxes and
    /// the packed-V decode layout. Returns cached logits if present.
    pub fn apply_to_state(&self, state: &mut ModelState) -> Option<Vec<f32>> {
        let pos = self.tokens.len();
        assert!(pos <= state.max_ctx(), "checkpoint pos exceeds max_ctx");
        state.reset();
        state.ensure_ctx(pos.max(1));
        state.tokens = self.tokens.clone();
        state.pos = pos;
        state.conv_state.copy_from_slice(&self.conv_state);
        state.ssm_state.copy_from_slice(&self.ssm_state);
        let kv_head_elems = pos * HEAD_DIM;
        let nb = state.kv.max_blocks();
        for l in 0..N_ATTN_LAYERS {
            for kvh in 0..N_KV_HEADS {
                let src_off = (l * N_KV_HEADS + kvh) * kv_head_elems;
                let s_off = (l * N_KV_HEADS + kvh) * pos;
                let k_src = &self.kv_k[src_off..src_off + kv_head_elems];
                let v_src = &self.kv_v[src_off..src_off + kv_head_elems];
                state.kv.k_head_mut(l, kvh)[..kv_head_elems].copy_from_slice(k_src);
                state.kv.v_head_mut(l, kvh)[..kv_head_elems].copy_from_slice(v_src);
                state.kv.k_scale_head_mut(l, kvh)[..pos]
                    .copy_from_slice(&self.kv_k_scale[s_off..s_off + pos]);
                state.kv.v_scale_head_mut(l, kvh)[..pos]
                    .copy_from_slice(&self.kv_v_scale[s_off..s_off + pos]);
                // Rebuild Quest 64-token page min/max boxes + page_scale.
                for t in 0..pos {
                    let row = &k_src[t * HEAD_DIM..(t + 1) * HEAD_DIM];
                    let ks = self.kv_k_scale[s_off + t];
                    state.kv.update_k_page(l, kvh, t, row, ks);
                }
                // Rebuild packed-V layout for decode attention.
                let base_h = (l * N_KV_HEADS + kvh) * nb * 2048;
                let dst = &mut state.kv.v_packed[base_h..base_h + nb * 2048];
                let nblocks = (pos + 15) / 16;
                for blk in 0..nblocks {
                    let tl_max = (pos - blk * 16).min(16);
                    let block_base = blk * 2048;
                    for kg in 0..4 {
                        for t_in_g in 0..4 {
                            let tl = kg * 4 + t_in_g;
                            if tl >= tl_max {
                                continue;
                            }
                            let row =
                                &v_src[(blk * 16 + tl) * HEAD_DIM..(blk * 16 + tl + 1) * HEAD_DIM];
                            for dg in 0..16 {
                                let dst_row = block_base + (kg * 16 + dg) * 32 + t_in_g;
                                for dl in 0..8 {
                                    dst[dst_row + dl * 4] = row[dg * 8 + dl];
                                }
                            }
                        }
                    }
                }
            }
        }
        self.logits.clone()
    }
}

/// Deterministic model fingerprint from `.nnpu` file size, mtime and first-4KB
/// hash so different model packs never share checkpoints.
pub fn model_fingerprint_from_path(path: &Path) -> io::Result<u64> {
    let meta = fs::metadata(path)?;
    let size = meta.len();
    let mut f = fs::File::open(path)?;
    let mut head = [0u8; 4096];
    let mut got = 0usize;
    while got < head.len() {
        let n = f.read(&mut head[got..])?;
        if n == 0 {
            break;
        }
        got += n;
    }
    let mut h = PayloadHasher::new();
    h.update(&head[..got]);
    let head_hash = h.finish();
    // Deterministic across copies/restarts: header bytes + file size only.
    let fp = splitmix64(head_hash ^ size.rotate_left(17));
    Ok(splitmix64(fp.wrapping_mul(0x0000_0100_0000_01B3)))
}

fn put_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}
fn put_u64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}
fn get_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}
fn get_u64(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
}

#[inline]
fn f32_slice_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}
#[inline]
fn i8_slice_bytes(v: &[i8]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len()) }
}

fn is_einval_or_enotsup(e: &io::Error) -> bool {
    matches!(e.raw_os_error(), Some(libc::EINVAL) | Some(libc::ENOTSUP))
}

struct Fd {
    fd: libc::c_int,
}

impl Fd {
    fn open_read(path: &Path, direct: bool) -> io::Result<Self> {
        let cpath = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path contains NUL"))?;
        let mut flags = libc::O_RDONLY | libc::O_CLOEXEC;
        if direct {
            flags |= libc::O_DIRECT;
        }
        let fd = unsafe { libc::open(cpath.as_ptr(), flags) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(Self { fd })
    }

    fn open_write(path: &Path, direct: bool) -> io::Result<Self> {
        let cpath = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path contains NUL"))?;
        let mut flags = libc::O_WRONLY | libc::O_CREAT | libc::O_TRUNC | libc::O_CLOEXEC;
        if direct {
            flags |= libc::O_DIRECT;
        }
        let fd = unsafe { libc::open(cpath.as_ptr(), flags, 0o644 as libc::c_uint) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(Self { fd })
    }

    fn write_all(&self, buf: &[u8]) -> io::Result<()> {
        let mut pos = 0usize;
        while pos < buf.len() {
            let n = unsafe {
                libc::write(self.fd, buf[pos..].as_ptr() as *const libc::c_void, buf.len() - pos)
            };
            if n < 0 {
                let e = io::Error::last_os_error();
                if e.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(e);
            }
            if n == 0 {
                return Err(io::Error::new(io::ErrorKind::WriteZero, "write returned 0"));
            }
            pos += n as usize;
        }
        Ok(())
    }

    fn pread_exact(&self, buf: &mut [u8], mut offset: libc::off_t) -> io::Result<()> {
        let mut pos = 0usize;
        while pos < buf.len() {
            let n = unsafe {
                libc::pread(
                    self.fd,
                    buf[pos..].as_mut_ptr() as *mut libc::c_void,
                    buf.len() - pos,
                    offset,
                )
            };
            if n < 0 {
                let e = io::Error::last_os_error();
                if e.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(e);
            }
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "unexpected EOF reading checkpoint",
                ));
            }
            pos += n as usize;
            offset += n as libc::off_t;
        }
        Ok(())
    }

    fn seek_start(&self, offset: libc::off_t) -> io::Result<()> {
        let rc = unsafe { libc::lseek(self.fd, offset, libc::SEEK_SET) };
        if rc < 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(())
        }
    }

    fn fsync(&self) -> io::Result<()> {
        let rc = unsafe { libc::fsync(self.fd) };
        if rc < 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(())
        }
    }

    fn touch_now(&self) {
        let ts = libc::timespec { tv_sec: 0, tv_nsec: libc::UTIME_NOW };
        let times = [ts, ts];
        unsafe {
            libc::futimens(self.fd, times.as_ptr());
        }
    }
}

impl Drop for Fd {
    fn drop(&mut self) {
        unsafe { libc::close(self.fd) };
    }
}

/// Returns true if `path` can be opened with `O_DIRECT` on this filesystem.
pub fn probe_direct_io(path: &Path) -> bool {
    Fd::open_read(path, true).is_ok()
}

fn tid() -> u64 {
    unsafe { libc::syscall(libc::SYS_gettid) as u64 }
}

/// Write checkpoint atomically to `path` via temp file + rename.
pub fn write_checkpoint_file(path: &Path, ckpt: &NvmeCheckpoint) -> Result<(), CacheError> {
    ckpt.validate()?;
    let pos = ckpt.pos();
    let hash = ckpt.prefix_hash();
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let fname = path
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| format!("{}.nchk", hash.hex()));
    let tmp = parent.join(format!("{}.tmp.{}.{}", fname, std::process::id(), tid()));

    let tokens_logical = pos * 4;
    let conv_logical = N_MAMBA_LAYERS * CONV_STATE_PER_LAYER * 4;
    let ssm_logical = N_MAMBA_LAYERS * SSM_STATE_PER_LAYER * 4;
    let kv_logical = pos
        * N_ATTN_LAYERS
        * N_KV_HEADS
        * (HEAD_DIM + 4 + HEAD_DIM + 4);
    let logits_logical = if ckpt.logits.is_some() { LOGITS_BYTES } else { 0 };
    let max_section = pad4096(ssm_logical).max(pad4096(kv_logical)).max(PAGE_SIZE);
    let mut bounce = AlignedBuf::new(max_section);

    let mut try_direct = true;
    let result = loop {
        let r = write_attempt(
            &tmp,
            ckpt,
            &hash,
            tokens_logical,
            conv_logical,
            ssm_logical,
            kv_logical,
            logits_logical,
            try_direct,
            &mut bounce,
        );
        match &r {
            Ok(()) => break r,
            Err(CacheError::Io(e)) if try_direct && is_einval_or_enotsup(e) => {
                try_direct = false;
                let _ = fs::remove_file(&tmp);
                continue;
            }
            Err(_) => break r,
        }
    };
    if let Err(e) = result {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }

    let cpath_tmp = CString::new(tmp.as_os_str().as_bytes())
        .map_err(|_| CacheError::InvalidArgument("tmp path contains NUL".into()))?;
    let cpath_dst = CString::new(path.as_os_str().as_bytes())
        .map_err(|_| CacheError::InvalidArgument("path contains NUL".into()))?;
    let rc = unsafe { libc::rename(cpath_tmp.as_ptr(), cpath_dst.as_ptr()) };
    if rc < 0 {
        let e = io::Error::last_os_error();
        let _ = fs::remove_file(&tmp);
        return Err(CacheError::Io(e));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_attempt(
    tmp: &Path,
    ckpt: &NvmeCheckpoint,
    hash: &PrefixHash,
    tokens_logical: usize,
    conv_logical: usize,
    ssm_logical: usize,
    kv_logical: usize,
    logits_logical: usize,
    direct: bool,
    bounce: &mut AlignedBuf,
) -> Result<(), CacheError> {
    let file = Fd::open_write(tmp, direct)?;
    let pos = ckpt.pos();
    // Start payload at offset 4096 so header can be written last with checksum.
    file.seek_start(PAGE_SIZE as libc::off_t)?;
    let mut hasher = PayloadHasher::new();

    // tokens
    {
        let mut tmp_tok = Vec::with_capacity(tokens_logical);
        for &t in &ckpt.tokens {
            tmp_tok.extend_from_slice(&t.to_le_bytes());
        }
        write_section(&file, bounce, &tmp_tok, &mut hasher)?;
    }
    // mamba_conv
    write_section(&file, bounce, f32_slice_bytes(&ckpt.conv_state), &mut hasher)?;
    // mamba_ssm
    write_section(&file, bounce, f32_slice_bytes(&ckpt.ssm_state), &mut hasher)?;
    // kv_data: per layer k, k_scale, v, v_scale (head-major contiguous)
    {
        let kv_head_elems = pos * HEAD_DIM;
        let scale_head_elems = pos;
        let k_layer = N_KV_HEADS * kv_head_elems;
        let ks_layer = N_KV_HEADS * scale_head_elems;
        let ks_bytes = ks_layer * 4;
        let mut off = 0usize;
        {
            let dst = bounce.as_mut_slice();
            for layer in 0..N_ATTN_LAYERS {
                let k_start = layer * k_layer;
                let k_src = &ckpt.kv_k[k_start..k_start + k_layer];
                dst[off..off + k_layer].copy_from_slice(i8_slice_bytes(k_src));
                off += k_layer;

                let s_start = layer * ks_layer;
                let ks_src = &ckpt.kv_k_scale[s_start..s_start + ks_layer];
                dst[off..off + ks_bytes].copy_from_slice(f32_slice_bytes(ks_src));
                off += ks_bytes;

                let v_src = &ckpt.kv_v[k_start..k_start + k_layer];
                dst[off..off + k_layer].copy_from_slice(i8_slice_bytes(v_src));
                off += k_layer;

                let vs_src = &ckpt.kv_v_scale[s_start..s_start + ks_layer];
                dst[off..off + ks_bytes].copy_from_slice(f32_slice_bytes(vs_src));
                off += ks_bytes;
            }
        }
        debug_assert_eq!(off, kv_logical);
        let padded = pad4096(kv_logical);
        for b in &mut bounce.as_mut_slice()[kv_logical..padded] {
            *b = 0;
        }
        hasher.update(&bounce.as_slice()[..kv_logical]);
        file.write_all(&bounce.as_slice()[..padded])?;
    }
    // optional logits
    if let Some(logits) = &ckpt.logits {
        write_section(&file, bounce, f32_slice_bytes(logits), &mut hasher)?;
    } else {
        debug_assert_eq!(logits_logical, 0);
    }

    let checksum = hasher.finish();

    // Build header.
    {
        let hdr = bounce.as_mut_slice();
        for b in &mut hdr[..PAGE_SIZE] {
            *b = 0;
        }
        hdr[H_MAGIC..H_MAGIC + 8].copy_from_slice(&MAGIC);
        put_u32(hdr, H_VERSION, FORMAT_VERSION);
        put_u32(hdr, H_FLAGS, if ckpt.logits.is_some() { 1 } else { 0 });
        put_u64(hdr, H_MODEL_FP, ckpt.model_fingerprint);
        put_u64(hdr, H_POS, pos as u64);
        put_u64(hdr, H_N_MAMBA, N_MAMBA_LAYERS as u64);
        put_u64(hdr, H_N_ATTN, N_ATTN_LAYERS as u64);
        put_u64(hdr, H_HAS_LOGITS, if ckpt.logits.is_some() { 1 } else { 0 });
        put_u64(hdr, H_TOKENS_LEN, tokens_logical as u64);
        put_u64(hdr, H_CONV_LEN, conv_logical as u64);
        put_u64(hdr, H_SSM_LEN, ssm_logical as u64);
        put_u64(hdr, H_KV_LEN, kv_logical as u64);
        put_u64(hdr, H_LOGITS_LEN, logits_logical as u64);
        put_u64(hdr, H_CHECKSUM, checksum);
        put_u64(hdr, H_HASH1, hash.h1);
        put_u64(hdr, H_HASH2, hash.h2);
    }
    file.seek_start(0)?;
    file.write_all(&bounce.as_slice()[..PAGE_SIZE])?;
    file.fsync()?;
    Ok(())
}

fn write_section(
    file: &Fd,
    bounce: &mut AlignedBuf,
    logical: &[u8],
    hasher: &mut PayloadHasher,
) -> Result<(), CacheError> {
    let len = logical.len();
    let padded = pad4096(len);
    debug_assert!(padded <= bounce.cap());
    {
        let dst = bounce.as_mut_slice();
        dst[..len].copy_from_slice(logical);
        for b in &mut dst[len..padded] {
            *b = 0;
        }
    }
    hasher.update(logical);
    file.write_all(&bounce.as_slice()[..padded])?;
    Ok(())
}

/// Read and verify a checkpoint file.
///
/// Verifies magic/version/dimensions, payload checksum, `model_fingerprint`,
/// and exact equality of `tokens[0..pos]` against `expected_tokens` (zero
/// hash-collision risk). Updates file atime/mtime on success for LRU tracking.
pub fn read_checkpoint_file(
    path: &Path,
    model_fingerprint: u64,
    expected_tokens: &[u32],
) -> Result<NvmeCheckpoint, CacheError> {
    let mut direct = true;
    let mut hdr_bounce = AlignedBuf::new(PAGE_SIZE);
    let file = match Fd::open_read(path, true) {
        Ok(f) => f,
        Err(e) if is_einval_or_enotsup(&e) => {
            direct = false;
            Fd::open_read(path, false)?
        }
        Err(e) => return Err(CacheError::Io(e)),
    };

    // Read header; retry buffered if direct read itself is rejected.
    let hdr_res = file.pread_exact(hdr_bounce.as_mut_slice(), 0);
    if let Err(e) = hdr_res {
        if direct && is_einval_or_enotsup(&e) {
            drop(file);
            return read_checkpoint_buffered(path, model_fingerprint, expected_tokens);
        }
        return Err(CacheError::Io(e));
    }
    let hdr = &hdr_bounce.as_slice()[..PAGE_SIZE];
    if hdr[H_MAGIC..H_MAGIC + 8] != MAGIC {
        return Err(CacheError::InvalidFormat("bad magic".into()));
    }
    let version = get_u32(hdr, H_VERSION);
    if version != FORMAT_VERSION {
        return Err(CacheError::InvalidFormat(format!("unsupported version {version}")));
    }
    let stored_fp = get_u64(hdr, H_MODEL_FP);
    if stored_fp != model_fingerprint {
        return Err(CacheError::InvalidFormat(format!(
            "model fingerprint mismatch: {stored_fp:#x} != {model_fingerprint:#x}"
        )));
    }
    let pos = get_u64(hdr, H_POS) as usize;
    let n_mamba = get_u64(hdr, H_N_MAMBA) as usize;
    let n_attn = get_u64(hdr, H_N_ATTN) as usize;
    let has_logits = get_u64(hdr, H_HAS_LOGITS);
    if n_mamba != N_MAMBA_LAYERS || n_attn != N_ATTN_LAYERS || has_logits > 1 {
        return Err(CacheError::InvalidFormat("dimension/flag mismatch".into()));
    }
    if pos != expected_tokens.len() {
        return Err(CacheError::TokenMismatch);
    }
    let tokens_logical = pos
        .checked_mul(4)
        .ok_or_else(|| CacheError::InvalidFormat("pos overflow".into()))?;
    let conv_logical = N_MAMBA_LAYERS * CONV_STATE_PER_LAYER * 4;
    let ssm_logical = N_MAMBA_LAYERS * SSM_STATE_PER_LAYER * 4;
    let kv_logical = pos
        .checked_mul(N_ATTN_LAYERS * N_KV_HEADS * (HEAD_DIM + 4 + HEAD_DIM + 4))
        .ok_or_else(|| CacheError::InvalidFormat("pos overflow".into()))?;
    let logits_logical = if has_logits == 1 { LOGITS_BYTES } else { 0 };
    if get_u64(hdr, H_TOKENS_LEN) as usize != tokens_logical
        || get_u64(hdr, H_CONV_LEN) as usize != conv_logical
        || get_u64(hdr, H_SSM_LEN) as usize != ssm_logical
        || get_u64(hdr, H_KV_LEN) as usize != kv_logical
        || get_u64(hdr, H_LOGITS_LEN) as usize != logits_logical
    {
        return Err(CacheError::InvalidFormat("section length mismatch".into()));
    }
    let expected_checksum = get_u64(hdr, H_CHECKSUM);

    let kv_padded = pad4096(kv_logical);
    let ssm_padded = pad4096(ssm_logical);
    let max_section = ssm_padded.max(kv_padded).max(PAGE_SIZE);
    let mut bounce = AlignedBuf::new(max_section);
    let mut hasher = PayloadHasher::new();
    let mut offset = PAGE_SIZE as libc::off_t;

    // tokens
    let tokens_padded = pad4096(tokens_logical);
    file.pread_exact(&mut bounce.as_mut_slice()[..tokens_padded], offset)?;
    offset += tokens_padded as libc::off_t;
    {
        let bytes = &bounce.as_slice()[..tokens_logical];
        let mut tokens = Vec::with_capacity(pos);
        for c in bytes.chunks_exact(4) {
            tokens.push(u32::from_le_bytes(c.try_into().unwrap()));
        }
        if tokens != expected_tokens {
            return Err(CacheError::TokenMismatch);
        }
        hasher.update(bytes);
        // conv
        let conv_padded = pad4096(conv_logical);
        file.pread_exact(&mut bounce.as_mut_slice()[..conv_padded], offset)?;
        offset += conv_padded as libc::off_t;
        hasher.update(&bounce.as_slice()[..conv_logical]);
        let mut conv_state = vec![0f32; N_MAMBA_LAYERS * CONV_STATE_PER_LAYER];
        unsafe {
            std::ptr::copy_nonoverlapping(
                bounce.as_slice().as_ptr(),
                conv_state.as_mut_ptr() as *mut u8,
                conv_logical,
            );
        }
        // ssm
        file.pread_exact(&mut bounce.as_mut_slice()[..ssm_padded], offset)?;
        offset += ssm_padded as libc::off_t;
        hasher.update(&bounce.as_slice()[..ssm_logical]);
        let mut ssm_state = vec![0f32; N_MAMBA_LAYERS * SSM_STATE_PER_LAYER];
        unsafe {
            std::ptr::copy_nonoverlapping(
                bounce.as_slice().as_ptr(),
                ssm_state.as_mut_ptr() as *mut u8,
                ssm_logical,
            );
        }
        // kv
        file.pread_exact(&mut bounce.as_mut_slice()[..kv_padded], offset)?;
        offset += kv_padded as libc::off_t;
        hasher.update(&bounce.as_slice()[..kv_logical]);
        let kv_head_elems = pos * HEAD_DIM;
        let k_layer = N_KV_HEADS * kv_head_elems;
        let ks_layer = N_KV_HEADS * pos;
        let mut kv_k = vec![0i8; N_ATTN_LAYERS * k_layer];
        let mut kv_k_scale = vec![0f32; N_ATTN_LAYERS * ks_layer];
        let mut kv_v = vec![0i8; N_ATTN_LAYERS * k_layer];
        let mut kv_v_scale = vec![0f32; N_ATTN_LAYERS * ks_layer];
        {
            let bytes = &bounce.as_slice()[..kv_logical];
            let mut off = 0usize;
            for layer in 0..N_ATTN_LAYERS {
                let k_start = layer * k_layer;
                kv_k[k_start..k_start + k_layer]
                    .copy_from_slice(unsafe { std::slice::from_raw_parts(bytes[off..].as_ptr() as *const i8, k_layer) });
                off += k_layer;
                let s_start = layer * ks_layer;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        bytes[off..].as_ptr(),
                        kv_k_scale[s_start..].as_mut_ptr() as *mut u8,
                        ks_layer * 4,
                    );
                }
                off += ks_layer * 4;
                kv_v[k_start..k_start + k_layer]
                    .copy_from_slice(unsafe { std::slice::from_raw_parts(bytes[off..].as_ptr() as *const i8, k_layer) });
                off += k_layer;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        bytes[off..].as_ptr(),
                        kv_v_scale[s_start..].as_mut_ptr() as *mut u8,
                        ks_layer * 4,
                    );
                }
                off += ks_layer * 4;
            }
        }
        // optional logits
        let logits = if has_logits == 1 {
            let lp = pad4096(LOGITS_BYTES);
            file.pread_exact(&mut bounce.as_mut_slice()[..lp], offset)?;
            hasher.update(&bounce.as_slice()[..LOGITS_BYTES]);
            let mut l = vec![0f32; VOCAB_SIZE];
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bounce.as_slice().as_ptr(),
                    l.as_mut_ptr() as *mut u8,
                    LOGITS_BYTES,
                );
            }
            Some(l)
        } else {
            None
        };

        let got = hasher.finish();
        if got != expected_checksum {
            return Err(CacheError::ChecksumMismatch {
                expected: expected_checksum,
                got,
            });
        }
        file.touch_now();
        Ok(NvmeCheckpoint {
            model_fingerprint,
            tokens,
            conv_state,
            ssm_state,
            kv_k,
            kv_k_scale,
            kv_v,
            kv_v_scale,
            logits,
        })
    }
}

fn read_checkpoint_buffered(
    path: &Path,
    model_fingerprint: u64,
    expected_tokens: &[u32],
) -> Result<NvmeCheckpoint, CacheError> {
    // Buffered fallback: read entire file via std::fs and reuse an aligned
    // parse path by writing a small wrapper that avoids O_DIRECT syscalls.
    let data = fs::read(path)?;
    if data.len() < PAGE_SIZE {
        return Err(CacheError::InvalidFormat("file too short".into()));
    }
    let hdr = &data[..PAGE_SIZE];
    if hdr[H_MAGIC..H_MAGIC + 8] != MAGIC {
        return Err(CacheError::InvalidFormat("bad magic".into()));
    }
    let version = get_u32(hdr, H_VERSION);
    if version != FORMAT_VERSION {
        return Err(CacheError::InvalidFormat(format!("unsupported version {version}")));
    }
    let stored_fp = get_u64(hdr, H_MODEL_FP);
    if stored_fp != model_fingerprint {
        return Err(CacheError::InvalidFormat("model fingerprint mismatch".into()));
    }
    let pos = get_u64(hdr, H_POS) as usize;
    if pos != expected_tokens.len() {
        return Err(CacheError::TokenMismatch);
    }
    let has_logits = get_u64(hdr, H_HAS_LOGITS);
    let tokens_logical = pos * 4;
    let conv_logical = N_MAMBA_LAYERS * CONV_STATE_PER_LAYER * 4;
    let ssm_logical = N_MAMBA_LAYERS * SSM_STATE_PER_LAYER * 4;
    let kv_logical = pos * N_ATTN_LAYERS * N_KV_HEADS * (HEAD_DIM + 4 + HEAD_DIM + 4);
    let logits_logical = if has_logits == 1 { LOGITS_BYTES } else { 0 };
    let expected_total = PAGE_SIZE
        + pad4096(tokens_logical)
        + pad4096(conv_logical)
        + pad4096(ssm_logical)
        + pad4096(kv_logical)
        + pad4096(logits_logical);
    if data.len() < expected_total {
        return Err(CacheError::InvalidFormat("file truncated".into()));
    }
    let mut hasher = PayloadHasher::new();
    let mut off = PAGE_SIZE;
    let mut tokens = Vec::with_capacity(pos);
    for c in data[off..off + tokens_logical].chunks_exact(4) {
        tokens.push(u32::from_le_bytes(c.try_into().unwrap()));
    }
    hasher.update(&data[off..off + tokens_logical]);
    off += pad4096(tokens_logical);
    if tokens != expected_tokens {
        return Err(CacheError::TokenMismatch);
    }
    hasher.update(&data[off..off + conv_logical]);
    let mut conv_state = vec![0f32; N_MAMBA_LAYERS * CONV_STATE_PER_LAYER];
    unsafe {
        std::ptr::copy_nonoverlapping(
            data[off..].as_ptr(),
            conv_state.as_mut_ptr() as *mut u8,
            conv_logical,
        );
    }
    off += pad4096(conv_logical);
    hasher.update(&data[off..off + ssm_logical]);
    let mut ssm_state = vec![0f32; N_MAMBA_LAYERS * SSM_STATE_PER_LAYER];
    unsafe {
        std::ptr::copy_nonoverlapping(
            data[off..].as_ptr(),
            ssm_state.as_mut_ptr() as *mut u8,
            ssm_logical,
        );
    }
    off += pad4096(ssm_logical);
    hasher.update(&data[off..off + kv_logical]);
    let kv_head_elems = pos * HEAD_DIM;
    let k_layer = N_KV_HEADS * kv_head_elems;
    let ks_layer = N_KV_HEADS * pos;
    let mut kv_k = vec![0i8; N_ATTN_LAYERS * k_layer];
    let mut kv_k_scale = vec![0f32; N_ATTN_LAYERS * ks_layer];
    let mut kv_v = vec![0i8; N_ATTN_LAYERS * k_layer];
    let mut kv_v_scale = vec![0f32; N_ATTN_LAYERS * ks_layer];
    {
        let bytes = &data[off..off + kv_logical];
        let mut koff = 0usize;
        for layer in 0..N_ATTN_LAYERS {
            let k_start = layer * k_layer;
            kv_k[k_start..k_start + k_layer]
                .copy_from_slice(unsafe { std::slice::from_raw_parts(bytes[koff..].as_ptr() as *const i8, k_layer) });
            koff += k_layer;
            let s_start = layer * ks_layer;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes[koff..].as_ptr(),
                    kv_k_scale[s_start..].as_mut_ptr() as *mut u8,
                    ks_layer * 4,
                );
            }
            koff += ks_layer * 4;
            kv_v[k_start..k_start + k_layer]
                .copy_from_slice(unsafe { std::slice::from_raw_parts(bytes[koff..].as_ptr() as *const i8, k_layer) });
            koff += k_layer;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes[koff..].as_ptr(),
                    kv_v_scale[s_start..].as_mut_ptr() as *mut u8,
                    ks_layer * 4,
                );
            }
            koff += ks_layer * 4;
        }
    }
    off += pad4096(kv_logical);
    let logits = if has_logits == 1 {
        hasher.update(&data[off..off + LOGITS_BYTES]);
        let mut l = vec![0f32; VOCAB_SIZE];
        unsafe {
            std::ptr::copy_nonoverlapping(
                data[off..].as_ptr(),
                l.as_mut_ptr() as *mut u8,
                LOGITS_BYTES,
            );
        }
        Some(l)
    } else {
        None
    };
    let got = hasher.finish();
    let expected_checksum = get_u64(hdr, H_CHECKSUM);
    if got != expected_checksum {
        return Err(CacheError::ChecksumMismatch {
            expected: expected_checksum,
            got,
        });
    }
    if let Ok(f) = fs::OpenOptions::new().read(true).open(path) {
        if let Ok(cpath) = CString::new(path.as_os_str().as_bytes()) {
            drop(f);
            let fd = unsafe { libc::open(cpath.as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC) };
            if fd >= 0 {
                let ts = libc::timespec { tv_sec: 0, tv_nsec: libc::UTIME_NOW };
                unsafe {
                    libc::futimens(fd, [ts, ts].as_ptr());
                    libc::close(fd);
                }
            }
        }
    }
    Ok(NvmeCheckpoint {
        model_fingerprint,
        tokens,
        conv_state,
        ssm_state,
        kv_k,
        kv_k_scale,
        kv_v,
        kv_v_scale,
        logits,
    })
}

/// Content-addressed LRU prefix cache backed by a directory of `.nchk` files.
pub struct NvmePrefixCache {
    pub dir: PathBuf,
    pub lru_cap_bytes: u64,
    pub index: HashMap<PrefixHash, PathBuf>,
    /// Hashes whose on-disk checkpoint includes saved logits.
    pub logits_hashes: HashSet<PrefixHash>,
    pub last_save_direct: bool,
}

fn touch_path_now(path: &Path) {
    if let Ok(cpath) = CString::new(path.as_os_str().as_bytes()) {
        let fd = unsafe { libc::open(cpath.as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC) };
        if fd >= 0 {
            let ts = libc::timespec {
                tv_sec: 0,
                tv_nsec: libc::UTIME_NOW,
            };
            unsafe {
                libc::futimens(fd, [ts, ts].as_ptr());
                libc::close(fd);
            }
        }
    }
}

impl NvmePrefixCache {
    pub fn default_dir() -> PathBuf {
        match std::env::var_os("HOME") {
            Some(home) => PathBuf::from(home).join(".cache/nemotron-npu/prefix_cache"),
            None => PathBuf::from("/tmp/nemotron-npu-prefix-cache"),
        }
    }

    pub fn new(dir: impl Into<PathBuf>, lru_cap_bytes: u64) -> Result<Self, CacheError> {
        let dir = dir.into();
        fs::create_dir_all(&dir)?;
        let mut index = HashMap::new();
        let mut logits_hashes = HashSet::new();
        for entry in fs::read_dir(&dir)? {
            let entry = match entry {
                Ok(e) => e,
                Err(_) => continue,
            };
            let fname = entry.file_name();
            let Some(name) = fname.to_str() else { continue };
            if let Some(hash) = PrefixHash::parse_filename(name) {
                let path = entry.path();
                if let Ok(mut f) = fs::File::open(&path) {
                    let mut hdr = [0u8; PAGE_SIZE];
                    if f.read_exact(&mut hdr).is_ok()
                        && hdr[H_MAGIC..H_MAGIC + 8] == MAGIC
                        && get_u64(&hdr, H_HAS_LOGITS) == 1
                    {
                        logits_hashes.insert(hash);
                    }
                }
                index.insert(hash, path);
            }
        }
        Ok(Self {
            dir,
            lru_cap_bytes,
            index,
            logits_hashes,
            last_save_direct: false,
        })
    }

    pub fn new_default() -> Result<Self, CacheError> {
        Self::new(Self::default_dir(), DEFAULT_LRU_CAP_BYTES)
    }

    pub fn entry_count(&self) -> usize {
        self.index.len()
    }

    #[inline]
    pub fn path_for_hash(&self, hash: PrefixHash) -> PathBuf {
        self.dir.join(format!("{}.nchk", hash.hex()))
    }

    /// Save a checkpoint atomically and enforce the LRU disk cap.
    pub fn save(&mut self, ckpt: &NvmeCheckpoint) -> Result<PrefixHash, CacheError> {
        ckpt.validate()?;
        let hash = ckpt.prefix_hash();
        let path = self.path_for_hash(hash);
        // Probe direct-IO support on the target after writing; write_checkpoint_file
        // itself falls back to buffered I/O on EINVAL. Track by probing the file.
        write_checkpoint_file(&path, ckpt)?;
        self.last_save_direct = probe_direct_io(&path);
        self.index.insert(hash, path);
        if ckpt.logits.is_some() {
            self.logits_hashes.insert(hash);
        }
        self.enforce_lru_cap()?;
        Ok(hash)
    }

    /// Cheap RAM-index check used to skip building/serializing a checkpoint
    /// that is already on disk (refreshes LRU mtime on hit).
    pub fn has_complete(&mut self, hash: PrefixHash, need_logits: bool) -> bool {
        if self.index.contains_key(&hash)
            && (!need_logits || self.logits_hashes.contains(&hash))
        {
            touch_path_now(&self.path_for_hash(hash));
            true
        } else {
            false
        }
    }

    /// Save only if an equivalent entry is not already on disk (skips rewriting
    /// an existing checkpoint; `with_logits` requires saved logits). Updates
    /// mtime on a hit so LRU sees the reuse. Returns the hash if written.
    pub fn save_if_missing(&mut self, ckpt: &NvmeCheckpoint) -> Result<Option<PrefixHash>, CacheError> {
        ckpt.validate()?;
        let hash = ckpt.prefix_hash();
        let need_logits = ckpt.logits.is_some();
        if self.index.contains_key(&hash)
            && (!need_logits || self.logits_hashes.contains(&hash))
        {
            touch_path_now(&self.path_for_hash(hash));
            return Ok(None);
        }
        self.save(ckpt).map(Some)
    }

    /// Remove a corrupt/stale entry from the index and disk.
    pub fn invalidate(&mut self, hash: PrefixHash) {
        self.index.remove(&hash);
        self.logits_hashes.remove(&hash);
        let _ = fs::remove_file(self.path_for_hash(hash));
    }

    /// Load a checkpoint from an index hash, verifying fingerprint + tokens.
    pub fn load_hash(
        &self,
        hash: PrefixHash,
        model_fingerprint: u64,
        expected_tokens: &[u32],
    ) -> Result<NvmeCheckpoint, CacheError> {
        let path = self
            .index
            .get(&hash)
            .ok_or_else(|| CacheError::InvalidArgument("hash not in index".into()))?
            .clone();
        read_checkpoint_file(&path, model_fingerprint, expected_tokens)
    }

    /// O(1)-hash prefix lookup across candidate positions `prompt.len()`,
    /// `sys_boundary`, and multiples of `stride` (default 2048), descending.
    /// Zero disk I/O on misses.
    pub fn find_best_prefix(
        &self,
        model_fingerprint: u64,
        prompt_tokens: &[u32],
        stride: usize,
        sys_boundary: Option<usize>,
    ) -> Option<(usize, PrefixHash)> {
        let len = prompt_tokens.len();
        if len == 0 {
            return None;
        }
        let stride = stride.max(1);
        let mut cands: Vec<usize> = Vec::with_capacity(4 + len / stride);
        cands.push(len);
        if let Some(sb) = sys_boundary {
            if sb > 0 && sb <= len {
                cands.push(sb);
            }
        }
        let mut m = stride;
        while m <= len {
            cands.push(m);
            m += stride;
        }
        cands.sort_unstable_by(|a, b| b.cmp(a));
        cands.dedup();
        for pos in cands {
            let h = hash_prefix(model_fingerprint, &prompt_tokens[..pos]);
            if self.index.contains_key(&h) {
                return Some((pos, h));
            }
        }
        None
    }

    /// Lookup + load highest verified prefix, trying lower candidates if a
    /// stale/corrupt entry fails verification. Returns `(pos, hash, ckpt)`.
    pub fn find_and_load(
        &self,
        model_fingerprint: u64,
        prompt_tokens: &[u32],
        stride: usize,
        sys_boundary: Option<usize>,
    ) -> Option<(usize, PrefixHash, NvmeCheckpoint)> {
        let len = prompt_tokens.len();
        if len == 0 {
            return None;
        }
        let stride = stride.max(1);
        let mut cands: Vec<usize> = Vec::with_capacity(4 + len / stride);
        cands.push(len);
        if let Some(sb) = sys_boundary {
            if sb > 0 && sb <= len {
                cands.push(sb);
            }
        }
        let mut m = stride;
        while m <= len {
            cands.push(m);
            m += stride;
        }
        cands.sort_unstable_by(|a, b| b.cmp(a));
        cands.dedup();
        for pos in cands {
            let h = hash_prefix(model_fingerprint, &prompt_tokens[..pos]);
            if let Some(path) = self.index.get(&h) {
                if let Ok(ckpt) = read_checkpoint_file(path, model_fingerprint, &prompt_tokens[..pos]) {
                    return Some((pos, h, ckpt));
                }
            }
        }
        None
    }

    /// Prune oldest-atime/mtime `.nchk` files until total size <= cap.
    /// Returns number of bytes reclaimed.
    pub fn enforce_lru_cap(&mut self) -> Result<u64, CacheError> {
        let mut files: Vec<(u128, u64, PathBuf, Option<PrefixHash>)> = Vec::new();
        let mut total: u64 = 0;
        for entry in fs::read_dir(&self.dir)? {
            let entry = match entry {
                Ok(e) => e,
                Err(_) => continue,
            };
            let path = entry.path();
            let fname = entry.file_name();
            let Some(name) = fname.to_str() else { continue };
            let Some(hash) = PrefixHash::parse_filename(name) else { continue };
            let meta = match entry.metadata() {
                Ok(m) => m,
                Err(_) => continue,
            };
            if !meta.is_file() {
                continue;
            }
            let size = meta.len();
            let mtime = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let atime = meta
                .accessed()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let stamp = atime.max(mtime);
            total = total.saturating_add(size);
            files.push((stamp, size, path, Some(hash)));
        }
        if total <= self.lru_cap_bytes {
            return Ok(0);
        }
        files.sort_unstable_by_key(|(stamp, _, _, _)| *stamp);
        let mut reclaimed = 0u64;
        for (_, size, path, hash) in files {
            if total <= self.lru_cap_bytes {
                break;
            }
            if fs::remove_file(&path).is_ok() {
                total = total.saturating_sub(size);
                reclaimed = reclaimed.saturating_add(size);
                if let Some(h) = hash {
                    self.logits_hashes.remove(&h);
                    if self.index.get(&h).map(|p| p == &path).unwrap_or(false) {
                        self.index.remove(&h);
                    }
                }
            }
        }
        Ok(reclaimed)
    }

    /// Total size in bytes of all `.nchk` files currently in the directory.
    pub fn disk_usage_bytes(&self) -> u64 {
        let mut total = 0u64;
        if let Ok(rd) = fs::read_dir(&self.dir) {
            for entry in rd.flatten() {
                if let Some(name) = entry.file_name().to_str() {
                    if PrefixHash::parse_filename(name).is_some() {
                        if let Ok(m) = entry.metadata() {
                            total = total.saturating_add(m.len());
                        }
                    }
                }
            }
        }
        total
    }
}

// Keep unused constants referenced for integration mapping.
const _: () = {
    assert!(CONV_STATE_PER_LAYER == 18432);
    assert!(SSM_STATE_PER_LAYER == 524288);
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_hash_deterministic_and_token_sensitive() {
        let fp = 42u64;
        let toks: Vec<u32> = (0..10_000).collect();
        let h = hash_prefix(fp, &toks);
        assert_eq!(h, hash_prefix(fp, &toks));
        assert_eq!(h.hex().len(), 32);
        assert_eq!(PrefixHash::parse_hex(&h.hex()), Some(h));
        assert_eq!(PrefixHash::parse_filename(&format!("{}.nchk", h.hex())), Some(h));
        let mut t2 = toks.clone();
        t2[9999] = 12345;
        assert_ne!(h, hash_prefix(fp, &t2));
        assert_ne!(h, hash_prefix(fp + 1, &toks));
        assert_ne!(hash_prefix(fp, &toks[..10_000 - 1]), h);
    }

    #[test]
    fn payload_hasher_chunking_is_equivalent() {
        let data: Vec<u8> = (0..1000u32).map(|i| (i * 37 % 251) as u8).collect();
        let mut whole = PayloadHasher::new();
        whole.update(&data);
        let a = whole.finish();
        let mut split = PayloadHasher::new();
        for chunk in data.chunks(13) {
            split.update(chunk);
        }
        let b = split.finish();
        assert_eq!(a, b);
    }

    #[test]
    fn small_checkpoint_roundtrip_and_lookup() {
        let dir = std::env::temp_dir().join(format!("nvme_cache_unit_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let fp = 0xFEEDu64;
        let tokens: Vec<u32> = (0..64u32).map(|i| i * 3 + 1).collect();
        let mut ck = NvmeCheckpoint::new_zeroed(fp, 64, true);
        ck.tokens = tokens.clone();
        for (i, v) in ck.conv_state.iter_mut().enumerate() {
            *v = (i % 97) as f32 * 0.25 - 1.0;
        }
        for (i, v) in ck.ssm_state.iter_mut().enumerate() {
            *v = (i % 131) as f32 * 0.5 - 2.0;
        }
        for (i, v) in ck.kv_k.iter_mut().enumerate() {
            *v = (i % 255) as i8 - 127;
        }
        for (i, v) in ck.kv_v.iter_mut().enumerate() {
            *v = (i % 127) as i8 - 63;
        }
        for (i, v) in ck.kv_k_scale.iter_mut().enumerate() {
            *v = i as f32 * 0.01;
        }
        for (i, v) in ck.kv_v_scale.iter_mut().enumerate() {
            *v = i as f32 * 0.02;
        }
        if let Some(l) = ck.logits.as_mut() {
            l[0] = 1.5;
            l[VOCAB_SIZE - 1] = -2.5;
        }
        let mut cache = NvmePrefixCache::new(&dir, 8 * 1024 * 1024 * 1024u64).unwrap();
        let h = cache.save(&ck).unwrap();
        assert_eq!(h, ck.prefix_hash());
        let (pos, hh) = cache.find_best_prefix(fp, &tokens, DEFAULT_STRIDE, None).unwrap();
        assert_eq!((pos, hh), (64, h));
        let loaded = cache.load_hash(h, fp, &tokens).unwrap();
        assert_eq!(loaded, ck);
        let mut bad = tokens.clone();
        bad[0] ^= 1;
        assert!(matches!(
            cache.load_hash(h, fp, &bad),
            Err(CacheError::TokenMismatch)
        ));
        // Fingerprint mismatch rejection.
        assert!(matches!(
            cache.load_hash(h, fp ^ 1, &tokens),
            Err(CacheError::InvalidFormat(_))
        ));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn corruption_rejected_by_checksum() {
        let dir = std::env::temp_dir().join(format!("nvme_cache_corrupt_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let fp = 7u64;
        let tokens: Vec<u32> = (0..16u32).collect();
        let mut ck = NvmeCheckpoint::new_zeroed(fp, 16, false);
        ck.tokens = tokens.clone();
        let mut cache = NvmePrefixCache::new(&dir, 1024 * 1024 * 1024).unwrap();
        let h = cache.save(&ck).unwrap();
        let path = cache.path_for_hash(h);
        // Flip one byte inside the conv_state section (after tokens section).
        let mut data = fs::read(&path).unwrap();
        let tokens_padded = pad4096(16 * 4);
        let off = PAGE_SIZE + tokens_padded + 33;
        data[off] ^= 0xff;
        fs::write(&path, &data).unwrap();
        assert!(matches!(
            cache.load_hash(h, fp, &tokens),
            Err(CacheError::ChecksumMismatch { .. })
        ));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn lru_cap_evicts_oldest_entries() {
        let dir = std::env::temp_dir().join(format!("nvme_cache_lru_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let fp = 9u64;
        let mut cache = NvmePrefixCache::new(&dir, u64::MAX).unwrap();
        let mut ck1 = NvmeCheckpoint::new_zeroed(fp, 8, false);
        ck1.tokens = (0..8u32).collect();
        cache.save(&ck1).unwrap();
        let one_size = cache.disk_usage_bytes();
        assert!(one_size > 40 * 1024 * 1024);
        // Allow only ~1.5 checkpoints.
        cache.lru_cap_bytes = one_size + one_size / 2;
        std::thread::sleep(std::time::Duration::from_millis(20));
        let mut ck2 = NvmeCheckpoint::new_zeroed(fp, 8, false);
        ck2.tokens = (100..108u32).collect();
        cache.save(&ck2).unwrap();
        assert!(
            cache.disk_usage_bytes() <= cache.lru_cap_bytes,
            "disk usage {} exceeds cap {}",
            cache.disk_usage_bytes(),
            cache.lru_cap_bytes
        );
        assert_eq!(cache.entry_count(), 1);
        assert!(cache.index.contains_key(&ck2.prefix_hash()));
        assert!(!cache.index.contains_key(&ck1.prefix_hash()));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cross_restart_restore_rebuilds_state_and_boxes() {
        let dir = std::env::temp_dir().join(format!("nvme_cache_restart_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let fp = 0xABCD_1234u64;
        let pos = 192usize;
        let tokens: Vec<u32> = (0..pos as u32).map(|i| i * 5 + 3).collect();
        let mut state = ModelState::new(4096);
        state.tokens = tokens.clone();
        state.pos = pos;
        state.ensure_ctx(pos);
        for (i, v) in state.conv_state.iter_mut().enumerate() {
            *v = ((i % 251) as f32) * 0.01;
        }
        for (i, v) in state.ssm_state.iter_mut().enumerate() {
            *v = ((i % 199) as f32) * 0.02 - 1.0;
        }
        let mut kc = [0i8; HEAD_DIM];
        let mut vc = [0i8; HEAD_DIM];
        for l in 0..N_ATTN_LAYERS {
            for kvh in 0..N_KV_HEADS {
                for t in 0..pos {
                    for d in 0..HEAD_DIM {
                        kc[d] = ((l * 17 + kvh * 31 + t * 7 + d) % 255) as i8 - 127;
                        vc[d] = ((l * 13 + kvh * 19 + t * 5 + d * 3) % 255) as i8 - 127;
                    }
                    let ks = 0.001 * (1 + (t % 13)) as f32;
                    let vs = 0.002 * (1 + (t % 11)) as f32;
                    state.kv.set_token(l, kvh, t, &kc, ks, &vc, vs);
                    state.kv.pack_v_token(l, kvh, t, &vc);
                }
            }
        }
        let ck = NvmeCheckpoint::from_state(&state, fp, None);
        let mut cache = NvmePrefixCache::new(&dir, 1024 * 1024 * 1024).unwrap();
        let h = cache.save(&ck).unwrap();
        drop(cache);
        // Simulate a full server restart: fresh cache instance from disk only.
        let mut cache2 = NvmePrefixCache::new(&dir, 1024 * 1024 * 1024).unwrap();
        let (found_pos, fh) = cache2.find_best_prefix(fp, &tokens, DEFAULT_STRIDE, None).unwrap();
        assert_eq!((found_pos, fh), (pos, h));
        let loaded = cache2.load_hash(fh, fp, &tokens).unwrap();
        let mut restored = ModelState::new(4096);
        restored.set_sparse(32768, 256);
        loaded.apply_to_state(&mut restored);
        assert_eq!(restored.pos, pos);
        assert_eq!(restored.tokens, tokens);
        assert_eq!(restored.conv_state, state.conv_state);
        assert_eq!(restored.ssm_state, state.ssm_state);
        for l in 0..N_ATTN_LAYERS {
            for kvh in 0..N_KV_HEADS {
                let n = pos * HEAD_DIM;
                assert_eq!(restored.kv.k_head(l, kvh)[..n], state.kv.k_head(l, kvh)[..n]);
                assert_eq!(restored.kv.v_head(l, kvh)[..n], state.kv.v_head(l, kvh)[..n]);
                assert_eq!(restored.kv.k_scale_head(l, kvh)[..pos], state.kv.k_scale_head(l, kvh)[..pos]);
                assert_eq!(restored.kv.v_scale_head(l, kvh)[..pos], state.kv.v_scale_head(l, kvh)[..pos]);
                let nb = restored.kv.max_blocks();
                let base = (l * N_KV_HEADS + kvh) * nb * 2048;
                let sb = (l * N_KV_HEADS + kvh) * state.kv.max_blocks() * 2048;
                assert_eq!(
                    restored.kv.v_packed[base..base + nb * 2048],
                    state.kv.v_packed[sb..sb + nb * 2048]
                );
                let np = restored.kv.n_pages();
                let snp = state.kv.n_pages();
                let pages = (pos + crate::state::KV_PAGE_TOKENS - 1) / crate::state::KV_PAGE_TOKENS;
                for p in 0..pages {
                    let (rmin, rmax) = restored.kv.page_box(l, kvh, p);
                    let (smin, smax) = state.kv.page_box(l, kvh, p);
                    assert_eq!(rmin, smin);
                    assert_eq!(rmax, smax);
                    assert_eq!(
                        restored.kv.page_scale_at(l, kvh, p),
                        state.kv.page_scale_at(l, kvh, p)
                    );
                }
                let _ = (np, snp);
            }
        }
        // Invalidating removes the entry.
        cache2.invalidate(h);
        assert!(cache2.find_best_prefix(fp, &tokens, DEFAULT_STRIDE, None).is_none());
        drop(cache2);
        let _ = fs::remove_dir_all(&dir);
    }
}
