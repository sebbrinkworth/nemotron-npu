//! Full 52-layer Nemotron-Labs-Cascade-3-30B-A3B inference engine on NPU 4.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use crate::cpu_ops::*;
use crate::drm::{Bo, Device, Res};
use crate::kg::{self, Quant};
use crate::nnpu_format::{h64_seed_for_tensor, NnpuFile, TensorDesc, TensorKind};
use crate::op::{Batch, NpuOp};
use crate::state::ModelState;
use crate::stream::{
    build_stream_blob, plan_hetero, plan_stream, DynamicPlan, HeteroChunkSpec, HeteroTileSpec,
    StreamPlan, StreamSpec,
};
use crate::uapi::BO_CACHED_DMA;

pub const TIMEOUT_MS: u64 = 60_000;
const VERIFY_M_MAX: usize = 6;
const VERIFY_PLANS: usize = VERIFY_M_MAX - 1;

const N_LAYERS: usize = 52;
const MAMBA_IN_OUT: usize = 2 * MAMBA_INNER + 2 * 1024 + 64; // 10304
const ATTN_QKV_N: usize = 32 * 128 + 2 * 128 + 2 * 128; // 4608
const PREFILL_M: usize = 64;
const PREFILL_W: usize = 256;
const EXP_BATCH: usize = 8;
const EXP_BUCKETS: [usize; 12] = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64];
const N_BUCKETS: usize = 12;

// Shared hetero MoE plan constants.
const UP_ROUTED_CHUNKS: [usize; 8] = [240, 240, 240, 240, 240, 240, 240, 176];
const DN_ROUTED_CHUNKS: [usize; 9] = [320, 320, 320, 320, 320, 320, 320, 320, 128];
const UP_SHARED_ROWS: [usize; 6] = [624, 624, 624, 624, 608, 608];
const DN_SHARED_ROWS: [usize; 6] = [448; 6];
const UP_SHARED_CHUNKS_624: [usize; 6] = [112, 112, 112, 112, 96, 80];
const UP_SHARED_CHUNKS_608: [usize; 6] = [112, 112, 112, 112, 80, 80];
const DN_SHARED_CHUNKS: [usize; 6] = [80, 80, 80, 80, 80, 48];

fn a64(v: usize) -> usize {
    (v + 63) & !63
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// Greedy chunk split into multiples of 16 (last chunk >= 16).
fn split_rows(total: usize, max_n: usize) -> Vec<usize> {
    assert!(total % 16 == 0 && max_n >= 16);
    let max_n = (max_n / 16) * 16;
    let mut out = Vec::new();
    let mut rem = total;
    while rem > 0 {
        let w = rem.min(max_n).max(16);
        if rem > max_n && rem - max_n < 16 {
            // Avoid a tiny tail: split evenly across two chunks.
            let a = ((rem / 2) / 16) * 16;
            out.push(a);
            rem -= a;
            continue;
        }
        out.push(w);
        rem -= w;
    }
    out
}

fn kind_quant(k: TensorKind) -> Option<Quant> {
    match k {
        TensorKind::KG_I8 => Some(Quant::I8),
        TensorKind::KG_I4 => Some(Quant::I4),
        _ => None,
    }
}

fn quant_kind(q: Quant) -> TensorKind {
    match q {
        Quant::I8 => TensorKind::KG_I8,
        Quant::I4 => TensorKind::KG_I4,
    }
}

#[inline]
unsafe fn bo_f16<'a>(ptr: *const u8, off: usize, n: usize) -> &'a [u16] {
    std::slice::from_raw_parts(ptr.add(off) as *const u16, n)
}

#[inline]
unsafe fn bo_f16_mut<'a>(ptr: *mut u8, off: usize, n: usize) -> &'a mut [u16] {
    std::slice::from_raw_parts_mut(ptr.add(off) as *mut u16, n)
}

#[inline]
fn bo_ptr_at(bo: &Arc<Bo>, off: usize) -> *const u8 {
    unsafe { (bo.cpu() as *const u8).add(off) }
}

/// Round an f32 vector through f16 using a small reusable scratch buffer.
fn round_f32_via_f16_inplace(buf: &mut [f32], tmp: &mut [u16]) {
    assert!(!tmp.is_empty());
    for part in buf.chunks_mut(tmp.len()) {
        let n = part.len();
        f32_to_f16_slice(part, &mut tmp[..n]);
        f16_to_f32_slice(&tmp[..n], part);
    }
}

fn par_rows_rmsnorm(
    x_ptr: usize,
    norm_ptr: usize,
    out_ptr: usize,
    signs_ptr: usize,
    m: usize,
) {
    parallel_for(m, |j| unsafe {
        let x = std::slice::from_raw_parts((x_ptr as *const f32).add(j * HIDDEN), HIDDEN);
        let norm = std::slice::from_raw_parts(norm_ptr as *const f32, HIDDEN);
        let out = std::slice::from_raw_parts_mut((out_ptr as *mut u16).add(j * HIDDEN), HIDDEN);
        rmsnorm_f32_to_f16(x, norm, EPS, out);
        if signs_ptr != 0 {
            let signs = std::slice::from_raw_parts(signs_ptr as *const f32, HIDDEN);
            fwht64_signed_f16_inplace(out, signs);
        }
    });
}

fn par_add_f16_rows(f16_ptr: usize, x_ptr: usize, m: usize) {
    parallel_for(m, |j| unsafe {
        let src = std::slice::from_raw_parts((f16_ptr as *const u16).add(j * HIDDEN), HIDDEN);
        let dst = std::slice::from_raw_parts_mut((x_ptr as *mut f32).add(j * HIDDEN), HIDDEN);
        add_f16_slice(src, dst);
    });
}

fn par_fwht64_rows(buf_ptr: usize, signs_ptr: usize, rows: usize, cols: usize) {
    parallel_for(rows, |r| unsafe {
        let row = std::slice::from_raw_parts_mut((buf_ptr as *mut u16).add(r * cols), cols);
        let signs = std::slice::from_raw_parts(signs_ptr as *const f32, cols);
        fwht64_signed_f16_inplace(row, signs);
    });
}

/// 4-thread contiguous f32 memcpy used for the bit-exact Mamba-2 snapshot.
fn parallel_copy_f32(dst: &mut [f32], src: &[f32]) {
    assert_eq!(dst.len(), src.len());
    let n = src.len();
    if n == 0 {
        return;
    }
    let per = (n + 3) / 4;
    std::thread::scope(|sc| {
        let mut dst_rest = dst;
        let mut off = 0usize;
        for t in 0..4usize {
            if off >= n {
                break;
            }
            let len = per.min(n - off);
            let (d, rest) = dst_rest.split_at_mut(len);
            dst_rest = rest;
            let s = &src[off..off + len];
            let last = t == 4 - 1 || off + len >= n;
            let handle = sc.spawn(move || d.copy_from_slice(s));
            if last {
                let _ = handle.join();
            }
            off += len;
        }
    });
}

struct VerifyResult {
    logits: Vec<Vec<f32>>,
    pos_before: usize,
    tokens: Vec<u32>,
    t_start: Instant,
    snap_us: f64,
}

#[derive(Clone, Debug)]
pub struct Telemetry {
    pub mamba_npu_us: f64,
    pub mamba_cpu_us: f64,
    pub moe_route_us: f64,
    pub moe_npu_us: f64,
    pub moe_cpu_us: f64,
    pub attn_npu_us: f64,
    pub attn_cpu_us: f64,
    pub lm_head_us: f64,
    pub total_us: f64,
    pub prefill_tok_s: f64,
    pub decode_tok_s: f64,
    pub active_experts: u64,
    /// Rolling cumulative routed-expert selection counts (128 experts).
    pub expert_counts: [u32; 128],
    pub rss_mb: f64,
    pub swap_bytes: u64,
}

impl Default for Telemetry {
    fn default() -> Self {
        Self {
            mamba_npu_us: 0.0,
            mamba_cpu_us: 0.0,
            moe_route_us: 0.0,
            moe_npu_us: 0.0,
            moe_cpu_us: 0.0,
            attn_npu_us: 0.0,
            attn_cpu_us: 0.0,
            lm_head_us: 0.0,
            total_us: 0.0,
            prefill_tok_s: 0.0,
            decode_tok_s: 0.0,
            active_experts: 0,
            expert_counts: [0u32; 128],
            rss_mb: 0.0,
            swap_bytes: 0,
        }
    }
}

// The NPU model owns raw CPU mappings and command buffers that are only ever
// touched by whichever single thread owns the Model (moved once to the
// dedicated inference worker). Moving ownership across threads is safe.
unsafe impl Send for Model {}

impl Telemetry {
    pub fn reset_timings(&mut self) {
        self.mamba_npu_us = 0.0;
        self.mamba_cpu_us = 0.0;
        self.moe_route_us = 0.0;
        self.moe_npu_us = 0.0;
        self.moe_cpu_us = 0.0;
        self.attn_npu_us = 0.0;
        self.attn_cpu_us = 0.0;
        self.lm_head_us = 0.0;
        self.total_us = 0.0;
        self.active_experts = 0;
        self.expert_counts = [0u32; 128];
    }
}

fn proc_status_kb(field: &str) -> u64 {
    let text = match std::fs::read_to_string("/proc/self/status") {
        Ok(t) => t,
        Err(_) => return 0,
    };
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix(field) {
            if let Some(tok) = rest.split_whitespace().next() {
                return tok.parse().unwrap_or(0);
            }
        }
    }
    0
}

pub fn peak_rss_mb() -> f64 {
    proc_status_kb("VmHWM:") as f64 / 1024.0
}

pub fn current_rss_mb() -> f64 {
    proc_status_kb("VmRSS:") as f64 / 1024.0
}

pub fn swap_bytes() -> u64 {
    proc_status_kb("VmSwap:") * 1024
}

// ---------------------------------------------------------------------------
// Host / weight metadata
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Mamba,
    Attn,
    Moe,
}

#[derive(Clone, Copy)]
struct LayerInfo {
    kind: Kind,
    idx: usize,
}

#[derive(Clone, Copy, Default)]
struct LayerH64 {
    mamba_in: bool,
    mamba_out: bool,
    attn_qkv: bool,
    attn_out: bool,
    up_exps: bool,
    up_shexp: bool,
    down_exps: bool,
    down_shexp: bool,
}

struct MambaHost {
    conv_w_soa: Vec<f32>,
    conv_bias: Vec<f32>,
    dt_bias: Vec<f32>,
    ssm_a: Vec<f32>,
    ssm_d: Vec<f32>,
    ssm_norm: Vec<f32>,
}

struct MoeHost {
    gate_w: Vec<u16>,
    exp_bias: Vec<f32>,
}

#[derive(Clone, Copy, Default)]
struct MambaMeta {
    bo_idx: usize,
    in_i4: bool,
    in_data: usize,
    in_tab_m1: usize,
    in_tab_m16: usize,
    out_data: usize,
    out_tab_m1: usize,
    out_tab_m16: usize,
    in_tab_v: [usize; VERIFY_PLANS],
    out_tab_v: [usize; VERIFY_PLANS],
}

#[derive(Clone, Copy, Default)]
struct AttnMeta {
    qkv_data: usize,
    qkv_tab_m1: usize,
    qkv_tab_m16: usize,
    out_data: usize,
    out_tab_m1: usize,
    out_tab_m16: usize,
    qkv_tab_v: [usize; VERIFY_PLANS],
    out_tab_v: [usize; VERIFY_PLANS],
}

#[derive(Clone, Copy, Default)]
struct MoeMeta {
    up_routed_data: usize,
    up_routed_table: usize,
    down_routed_data: usize,
    down_routed_table: usize,
    shared_up_data: usize,
    shared_up_tab_fused: usize,
    shared_up_tab_m16: usize,
    shared_up_tab_m128: usize,
    shared_up_tab_v: [usize; VERIFY_PLANS],
    shared_down_data: usize,
    shared_down_tab_fused: usize,
    shared_down_tab_m16: usize,
    shared_down_tab_m128: usize,
    shared_down_tab_v: [usize; VERIFY_PLANS],
    up_expert_stride: usize,
    up_expert_table_stride: usize,
    down_expert_stride: usize,
    down_expert_table_stride: usize,
    up_exp_table: usize,
    down_exp_table: usize,
}

#[derive(Clone, Copy, Default)]
struct LmMeta {
    data: usize,
    table: usize,
}

struct VerifyPlans {
    mamba_in_i8: Vec<(StreamSpec, StreamPlan)>,
    mamba_in_i4: Vec<(StreamSpec, StreamPlan)>,
    out_proj: Vec<(StreamSpec, StreamPlan)>,
    attn_qkv: Vec<(StreamSpec, StreamPlan)>,
    shared_up: Vec<(StreamSpec, StreamPlan)>,
    shared_down: Vec<(StreamSpec, StreamPlan)>,
    /// [M-2][fuse-2] grouped-expert fused blobs (fuse=2..6).
    fused_up: Vec<Vec<(StreamSpec, StreamPlan)>>,
    fused_dn: Vec<Vec<(StreamSpec, StreamPlan)>>,
    /// [M-2][segment] lm_head plans.
    lm_segments: Vec<Vec<(usize, usize, StreamSpec, StreamPlan)>>,
}

struct Plans {
    mamba_in_m1: StreamPlan,
    mamba_in_m16: StreamPlan,
    mamba_in_m1_i4: StreamPlan,
    mamba_in_m16_i4: StreamPlan,
    out_proj_m1: StreamPlan,
    out_proj_m16: StreamPlan,
    attn_qkv_m1: StreamPlan,
    attn_qkv_m16: StreamPlan,
    shared_up_m16: StreamPlan,
    shared_down_m16: StreamPlan,
    shared_up_m128: StreamPlan,
    shared_down_m128: StreamPlan,
    spec_mamba_in_m1: StreamSpec,
    spec_mamba_in_m16: StreamSpec,
    spec_mamba_in_m1_i4: StreamSpec,
    spec_mamba_in_m16_i4: StreamSpec,
    spec_out_m1: StreamSpec,
    spec_out_m16: StreamSpec,
    spec_attn_qkv_m1: StreamSpec,
    spec_attn_qkv_m16: StreamSpec,
    spec_shared_up_m16: StreamSpec,
    spec_shared_down_m16: StreamSpec,
    spec_shared_up_m128: StreamSpec,
    spec_shared_down_m128: StreamSpec,
    up_fused_plan: StreamPlan,
    down_fused_plan: StreamPlan,
    up_routed_plan: StreamPlan,
    down_routed_plan: StreamPlan,
    up_fused_spec: StreamSpec,
    down_fused_spec: StreamSpec,
    up_routed_spec: StreamSpec,
    down_routed_spec: StreamSpec,
    prefill_up_exp: Vec<(StreamSpec, StreamPlan)>,
    prefill_dn_exp: Vec<(StreamSpec, StreamPlan)>,
    lm_segments: Vec<(usize, usize, StreamSpec, StreamPlan)>,
    verify: VerifyPlans,
}

struct DynOp {
    op: NpuOp,
    plan: DynamicPlan,
    m: usize,
    k: usize,
    n: usize,
}

impl DynOp {
    fn new(
        dev: &Arc<Device>,
        spec: &StreamSpec,
        plan: &StreamPlan,
        m: usize,
        k: usize,
        n: usize,
        weight_bos: &[Arc<Bo>],
    ) -> Res<Self> {
        let (blob, dynp) = build_stream_blob(spec, plan, None, &[])?;
        let plan = dynp.ok_or_else(|| "missing dynamic plan for dense op".to_string())?;
        let op = NpuOp::new_owned(dev, &blob, m * k * 2, m * n * 2, weight_bos.to_vec())?;
        Ok(Self {
            op,
            plan,
            m,
            k,
            n,
        })
    }

    fn patch(&self, data_base: u64, table_base: u64) {
        self.op.patch_dynamic(&self.plan, data_base, table_base);
    }

    fn write_input_active(&self, active_m: usize, bits: &[u16]) {
        let need = self.k * active_m;
        assert!(bits.len() >= need);
        if active_m == self.m {
            self.op.write_input_f16(&bits[..need]);
        } else {
            let mut pad = vec![0u16; self.m * self.k];
            pad[..need].copy_from_slice(&bits[..need]);
            self.op.write_input_f16(&pad);
        }
    }

    fn read_output_active(&self, active_m: usize, dst: &mut [u16]) {
        let count = active_m * self.n;
        assert!(dst.len() >= count);
        unsafe {
            let src = self
                .op
                .output
                .cpu()
                .add(self.op.output_off) as *const u16;
            std::ptr::copy_nonoverlapping(src, dst.as_mut_ptr(), count);
        }
    }
}

struct FusedDynOp {
    op: NpuOp,
    plan: DynamicPlan,
    m: usize,
    k: usize,
    n: usize,
    fuse: usize,
}

impl FusedDynOp {
    fn new(
        dev: &Arc<Device>,
        spec: &StreamSpec,
        plan: &StreamPlan,
        m: usize,
        k: usize,
        n: usize,
        fuse: usize,
        weight_bos: &[Arc<Bo>],
    ) -> Res<Self> {
        let (blob, dynp) = build_stream_blob(spec, plan, None, &[])?;
        let plan = dynp.ok_or_else(|| "missing fused dynamic plan".to_string())?;
        let op = NpuOp::new_owned(
            dev,
            &blob,
            m * fuse * k * 2,
            m * fuse * n * 2,
            weight_bos.to_vec(),
        )?;
        Ok(Self {
            op,
            plan,
            m,
            k,
            n,
            fuse,
        })
    }
}

struct HeteroOp {
    op: NpuOp,
    plan: DynamicPlan,
    tile_out_start: Vec<usize>,
}

impl HeteroOp {
    fn new(
        dev: &Arc<Device>,
        spec: &StreamSpec,
        plan: &StreamPlan,
        in_bytes: usize,
        out_bytes: usize,
        weight_bos: &[Arc<Bo>],
    ) -> Res<Self> {
        let tile_out_start = plan.tile_out_start.clone();
        let (blob, dynp) = build_stream_blob(spec, plan, None, &[])?;
        let plan = dynp.ok_or_else(|| "missing dynamic plan for hetero op".to_string())?;
        let op = NpuOp::new_owned(dev, &blob, in_bytes, out_bytes, weight_bos.to_vec())?;
        Ok(Self {
            op,
            plan,
            tile_out_start,
        })
    }
}

struct VerifyOps {
    mamba_in_i8: Vec<DynOp>,
    mamba_in_i4: Vec<DynOp>,
    out_proj: Vec<DynOp>,
    attn_qkv: Vec<DynOp>,
    shared_up: Vec<DynOp>,
    shared_down: Vec<DynOp>,
    fused_up: Vec<Vec<FusedDynOp>>,
    fused_dn: Vec<Vec<FusedDynOp>>,
    lm_ops: Vec<Vec<NpuOp>>,
    lm_batches: Vec<Batch>,
    lm_segs: Vec<Vec<(usize, usize)>>,
}

struct ModelOps {
    mamba_in_m1: DynOp,
    mamba_in_m16: DynOp,
    mamba_in_m1_i4: DynOp,
    mamba_in_m16_i4: DynOp,
    out_proj_m1: DynOp,
    out_proj_m16: DynOp,
    attn_qkv_m1: DynOp,
    attn_qkv_m16: DynOp,
    shared_up_m16: DynOp,
    shared_down_m16: DynOp,
    shared_up_m128: DynOp,
    shared_down_m128: DynOp,
    up_fused: HeteroOp,
    down_fused: HeteroOp,
    up_routed: HeteroOp,
    down_routed: HeteroOp,
    pf_up_exp_ops: Vec<Vec<DynOp>>,
    pf_dn_exp_ops: Vec<Vec<DynOp>>,
    pf_up_exp_batches: Vec<Vec<Batch>>,
    pf_dn_exp_batches: Vec<Vec<Batch>>,
    lm_ops: Vec<NpuOp>,
    lm_batch: Batch,
    verify: VerifyOps,
}

pub struct Model {
    dev: Arc<Device>,
    emb_data: Vec<u8>,
    emb_scale: Vec<f32>,
    emb_row_stride: usize,
    output_norm: Vec<f32>,
    layer_norms: Vec<Vec<f32>>,
    layers: Vec<LayerInfo>,
    mamba_host: Vec<MambaHost>,
    moe_host: Vec<MoeHost>,
    mamba_metas: Vec<MambaMeta>,
    attn_metas: Vec<AttnMeta>,
    moe_metas: Vec<MoeMeta>,
    lm_meta: LmMeta,
    mamba_bos: Vec<Arc<Bo>>,
    attn_bo: Arc<Bo>,
    moe_bos: Vec<Arc<Bo>>,
    lmhead_bo: Arc<Bo>,
    weight_bos: Vec<Arc<Bo>>,
    layer_h64: Vec<LayerH64>,
    lm_h64: bool,
    verify_snap_conv: Vec<f32>,
    verify_snap_ssm: Vec<f32>,
    verify_proj: Vec<f32>,
    sign_h: Vec<f32>,
    sign_o: Vec<f32>,
    sign_edown: Vec<f32>,
    sign_shdown: Vec<f32>,
    sign_lm: Vec<f32>,
    moe_shared_i4: Vec<bool>,
    lm_i4: bool,
    prefill_backend: crate::igpu::PrefillBackend,
    active_prefill_backend: &'static str,
    igpu: Option<crate::igpu::IgpuPrefill>,
    igpu_unavailable: bool,
    ops: ModelOps,
    pub telemetry: Telemetry,
}

// ---------------------------------------------------------------------------
// File/mapping copy helpers (streamed + MADV_DONTNEED)
// ---------------------------------------------------------------------------

fn copy_range_advise(nnpu: &NnpuFile, off: u64, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    nnpu.read_range_into(off, &mut out)
        .expect("O_DIRECT nnpu range read failed");
    crate::state::advise_hugepage_slice(&out);
    out
}

fn read_f32_desc(nnpu: &NnpuFile, desc: &TensorDesc) -> Res<Vec<f32>> {
    let raw = copy_range_advise(nnpu, desc.data_off, desc.data_len as usize);
    let n = raw.len() / 4;
    let mut out = vec![0f32; n];
    for i in 0..n {
        out[i] = f32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap());
    }
    Ok(out)
}

fn read_scales_desc(nnpu: &NnpuFile, desc: &TensorDesc) -> Res<Vec<f32>> {
    if desc.scale_len == 0 {
        return Ok(Vec::new());
    }
    let raw = copy_range_advise(nnpu, desc.scale_off, desc.scale_len as usize);
    let n = raw.len() / 4;
    let mut out = vec![0f32; n];
    for i in 0..n {
        out[i] = f32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap());
    }
    Ok(out)
}

fn copy_desc_to_bo_advise(
    nnpu: &NnpuFile,
    desc: &TensorDesc,
    bo: &Bo,
    bo_off: usize,
) -> Res<()> {
    const CHUNK: usize = 8 * 1024 * 1024;
    let total = desc.data_len as usize;
    let mut buf = vec![0u8; CHUNK.min(total).max(1)];
    let mut pos = 0usize;
    while pos < total {
        let n = (total - pos).min(CHUNK);
        nnpu.read_range_into(desc.data_off + pos as u64, &mut buf[..n])
            .map_err(|e| format!("O_DIRECT nnpu read {}: {e}", desc.name))?;
        bo.write(bo_off + pos, &buf[..n]);
        pos += n;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Plan / KG table helpers
// ---------------------------------------------------------------------------

fn plan_locals(plan: &StreamPlan, n: usize) -> Vec<usize> {
    let mut loc = vec![0usize; n];
    let mut seen = vec![false; n];
    for ci in 0..plan.chunks.len() {
        let cw = plan.chunks[ci];
        let st = plan.starts[ci];
        for e in 0..cw {
            loc[st + e] = e;
            seen[st + e] = true;
        }
    }
    debug_assert!(seen.iter().all(|&x| x));
    loc
}

fn hetero_locals(plan: &StreamPlan, seg: usize, total_rows: usize) -> Vec<usize> {
    let mut loc = vec![0usize; total_rows];
    let mut seen = vec![false; total_rows];
    for ci in 0..plan.chunks.len() {
        if plan.chunk_seg[ci] != seg {
            continue;
        }
        let cw = plan.chunks[ci];
        let st = plan.chunk_row[ci];
        for e in 0..cw {
            assert!(st + e < total_rows);
            loc[st + e] = e;
            seen[st + e] = true;
        }
    }
    assert!(
        seen.iter().all(|&x| x),
        "hetero locals seg {seg} incomplete for {total_rows} rows"
    );
    loc
}

fn build_table(scales: &[f32], stride: usize, locals: &[usize]) -> Vec<u8> {
    let rows = scales.len();
    assert_eq!(locals.len(), rows);
    let mut out = vec![0u8; rows * 16];
    for r in 0..rows {
        let o = r * 16;
        let data_off = (0x240usize + locals[r] * stride) as u32;
        out[o..o + 4].copy_from_slice(&data_off.to_le_bytes());
        out[o + 4..o + 8].copy_from_slice(&kg::SPARSITY_PTR_WHEN_NO_SPARSITY.to_le_bytes());
        out[o + 8..o + 12].copy_from_slice(&scales[r].to_le_bytes());
        out[o + 12..o + 16].copy_from_slice(&0u32.to_le_bytes());
    }
    out
}

fn build_routed_table(
    scales: &[f32],
    rows: usize,
    stride: usize,
    locals: &[usize],
) -> Vec<u8> {
    assert_eq!(locals.len(), rows);
    let n_experts = scores_experts(scales, rows);
    let mut out = vec![0u8; n_experts * rows * 16];
    for e in 0..n_experts {
        let dst = &mut out[e * rows * 16..(e + 1) * rows * 16];
        let sc = &scales[e * rows..(e + 1) * rows];
        for r in 0..rows {
            let o = r * 16;
            let data_off = (0x240usize + locals[r] * stride) as u32;
            dst[o..o + 4].copy_from_slice(&data_off.to_le_bytes());
            dst[o + 4..o + 8].copy_from_slice(&kg::SPARSITY_PTR_WHEN_NO_SPARSITY.to_le_bytes());
            dst[o + 8..o + 12].copy_from_slice(&sc[r].to_le_bytes());
            dst[o + 12..o + 16].copy_from_slice(&0u32.to_le_bytes());
        }
    }
    out
}

fn scores_experts(scales: &[f32], rows: usize) -> usize {
    assert_eq!(scales.len() % rows, 0);
    scales.len() / rows
}

fn make_segments(total: usize, count: usize) -> Vec<(usize, usize)> {
    let unit = total / 16;
    let base = unit / count;
    let rem = unit % count;
    let mut out = Vec::with_capacity(count);
    let mut pos = 0usize;
    for i in 0..count {
        let sz = 16 * (base + usize::from(i < rem));
        out.push((pos, sz));
        pos += sz;
    }
    assert_eq!(pos, total);
    out
}

fn build_plans(shared_q: Quant, lm_q: Quant) -> Res<Plans> {
    // M=1 dense blobs.
    let dense_tiles = env_usize("NEMOTRON_DENSE_TILES", 4).clamp(2, 6);
    let dense_depth = env_usize("NEMOTRON_DENSE_DEPTH", 3).clamp(2, 4);
    let mut spec_mamba_in_m1 = StreamSpec::new(1, 2688, 10304, Quant::I8);
    spec_mamba_in_m1.max_tiles = dense_tiles;
    spec_mamba_in_m1.depth = dense_depth;
    let mamba_in_m1 = plan_stream(&spec_mamba_in_m1)?;

    let mut spec_out_m1 = StreamSpec::new(1, 4096, 2688, Quant::I8);
    spec_out_m1.max_tiles = dense_tiles;
    spec_out_m1.depth = dense_depth;
    let out_proj_m1 = plan_stream(&spec_out_m1)?;

    let mut spec_attn_qkv_m1 = StreamSpec::new(1, 2688, 4608, Quant::I8);
    spec_attn_qkv_m1.max_tiles = dense_tiles;
    spec_attn_qkv_m1.depth = dense_depth;
    let attn_qkv_m1 = plan_stream(&spec_attn_qkv_m1)?;

    // M=64 chunked prefill dense blobs (depth 2, <=128 chunks guard).
    let mut spec_mamba_in_m16 = StreamSpec::new(PREFILL_M, 2688, 10304, Quant::I8);
    spec_mamba_in_m16.max_tiles = 6;
    spec_mamba_in_m16.depth = 2;
    spec_mamba_in_m16.max_total_chunks = 128;
    let mamba_in_m16 = plan_stream(&spec_mamba_in_m16)?;

    // Reusable I4 Mamba-in blobs for middle layers (per-layer quant).
    let mut spec_mamba_in_m1_i4 = StreamSpec::new(1, 2688, 10304, Quant::I4);
    spec_mamba_in_m1_i4.max_tiles = env_usize("NEMOTRON_MAMBA_I4_TILES", 4).clamp(2, 6);
    spec_mamba_in_m1_i4.depth = env_usize("NEMOTRON_MAMBA_I4_DEPTH", 3).clamp(2, 4);
    let mamba_in_m1_i4 = plan_stream(&spec_mamba_in_m1_i4)?;
    let mut spec_mamba_in_m16_i4 = StreamSpec::new(PREFILL_M, 2688, 10304, Quant::I4);
    spec_mamba_in_m16_i4.max_tiles = 6;
    spec_mamba_in_m16_i4.depth = 2;
    spec_mamba_in_m16_i4.max_total_chunks = 128;
    let mamba_in_m16_i4 = plan_stream(&spec_mamba_in_m16_i4)?;

    let mut spec_out_m16 = StreamSpec::new(PREFILL_M, 4096, 2688, Quant::I8);
    spec_out_m16.max_tiles = 6;
    spec_out_m16.depth = 2;
    spec_out_m16.max_total_chunks = 128;
    let out_proj_m16 = plan_stream(&spec_out_m16)?;

    let mut spec_attn_qkv_m16 = StreamSpec::new(PREFILL_M, 2688, 4608, Quant::I8);
    spec_attn_qkv_m16.max_tiles = 6;
    spec_attn_qkv_m16.depth = 2;
    spec_attn_qkv_m16.max_total_chunks = 128;
    let attn_qkv_m16 = plan_stream(&spec_attn_qkv_m16)?;

    let mut spec_shared_up_m16 = StreamSpec::new(PREFILL_M, 2688, 3712, shared_q);
    spec_shared_up_m16.max_tiles = 6;
    spec_shared_up_m16.depth = 2;
    spec_shared_up_m16.max_total_chunks = 128;
    let shared_up_m16 = plan_stream(&spec_shared_up_m16)?;

    let mut spec_shared_down_m16 = StreamSpec::new(PREFILL_M, 3712, 2688, shared_q);
    spec_shared_down_m16.max_tiles = 6;
    spec_shared_down_m16.depth = 2;
    spec_shared_down_m16.max_total_chunks = 128;
    let shared_down_m16 = plan_stream(&spec_shared_down_m16)?;

    let mut spec_shared_up_m128 = StreamSpec::new(128, 2688, 3712, shared_q);
    spec_shared_up_m128.max_tiles = 6;
    spec_shared_up_m128.depth = 2;
    spec_shared_up_m128.max_total_chunks = 128;
    let shared_up_m128 = plan_stream(&spec_shared_up_m128)?;
    let mut spec_shared_down_m128 = StreamSpec::new(128, 3712, 2688, shared_q);
    spec_shared_down_m128.max_tiles = 6;
    spec_shared_down_m128.depth = 2;
    spec_shared_down_m128.max_total_chunks = 128;
    let shared_down_m128 = plan_stream(&spec_shared_down_m128)?;

    // Heterogeneous fused MoE up/down (6 routed I4 + shared, decode M=1).
    // Plan knobs adapt chunk width / ping-pong depth to the weight quant class
    // (INT4 halves row stride, so wider chunks fit in CMX).
    let moe_depth = env_usize("NEMOTRON_MOE_DEPTH", 3).clamp(2, 4);
    let moe_up_chunk = env_usize("NEMOTRON_MOE_UP_CHUNK", 320).max(16);
    let moe_dn_chunk = env_usize("NEMOTRON_MOE_DN_CHUNK", 448).max(16);
    let old_shared = env_usize("NEMOTRON_MOE_OLD_SHARED", 0) != 0;
    let shared_up_starts = {
        let mut v = Vec::new();
        let mut a = 0usize;
        for &r in &UP_SHARED_ROWS {
            v.push(a);
            a += r;
        }
        v
    };
    let up_routed_chunks: Vec<usize> = if moe_up_chunk == 240 {
        UP_ROUTED_CHUNKS.to_vec()
    } else {
        split_rows(1856, moe_up_chunk)
    };
    let dn_routed_chunks: Vec<usize> = if moe_dn_chunk == 320 {
        DN_ROUTED_CHUNKS.to_vec()
    } else {
        split_rows(2688, moe_dn_chunk)
    };
    let up_fused_tiles: Vec<HeteroTileSpec> = (0..6)
        .map(|t| {
            let mut ch = Vec::new();
            let mut rrow = 0usize;
            for &cw in &up_routed_chunks {
                ch.push(HeteroChunkSpec {
                    k: 2688,
                    n: cw,
                    quant: Quant::I4,
                    seg: t,
                    row_start: rrow,
                    act_slot: 0,
                });
                rrow += cw;
            }
            let widths_owned: Vec<usize>;
            let widths: &[usize] = if old_shared {
                if UP_SHARED_ROWS[t] == 624 {
                    &UP_SHARED_CHUNKS_624
                } else {
                    &UP_SHARED_CHUNKS_608
                }
            } else {
                widths_owned = split_rows(UP_SHARED_ROWS[t], moe_up_chunk);
                &widths_owned
            };
            let mut acc = 0usize;
            for &w in widths {
                ch.push(HeteroChunkSpec {
                    k: 2688,
                    n: w,
                    quant: shared_q,
                    seg: 6,
                    row_start: shared_up_starts[t] + acc,
                    act_slot: 0,
                });
                acc += w;
            }
            HeteroTileSpec { chunks: ch }
        })
        .collect();
    let up_fused_plan = plan_hetero(1, &[2688], &up_fused_tiles, moe_depth)?;
    let mut up_fused_spec = StreamSpec::new(1, 2688, 1856, Quant::I4);
    up_fused_spec.external_weights = true;

    let dn_shared_max = (moe_dn_chunk / 2).max(16);
    let down_fused_tiles: Vec<HeteroTileSpec> = (0..6)
        .map(|t| {
            let mut ch = Vec::new();
            let mut rrow = 0usize;
            for &cw in &dn_routed_chunks {
                ch.push(HeteroChunkSpec {
                    k: 1856,
                    n: cw,
                    quant: Quant::I4,
                    seg: t,
                    row_start: rrow,
                    act_slot: 0,
                });
                rrow += cw;
            }
            let widths_owned: Vec<usize>;
            let widths: &[usize] = if old_shared {
                &DN_SHARED_CHUNKS
            } else {
                widths_owned = split_rows(DN_SHARED_ROWS[t], dn_shared_max);
                &widths_owned
            };
            let mut srow = 0usize;
            for &cw in widths {
                ch.push(HeteroChunkSpec {
                    k: 3712,
                    n: cw,
                    quant: shared_q,
                    seg: 6,
                    row_start: t * DN_SHARED_ROWS[t] + srow,
                    act_slot: 1,
                });
                srow += cw;
            }
            HeteroTileSpec { chunks: ch }
        })
        .collect();
    let down_fused_plan = plan_hetero(1, &[1856, 3712], &down_fused_tiles, moe_depth)?;
    let mut down_fused_spec = StreamSpec::new(1, 1856, 2688, Quant::I4);
    down_fused_spec.external_weights = true;

    // Routed-only fused MoE for token-by-token chunked prefill.
    let up_routed_tiles: Vec<HeteroTileSpec> = (0..6)
        .map(|t| {
            let mut ch = Vec::new();
            let mut rrow = 0usize;
            for &cw in &UP_ROUTED_CHUNKS {
                ch.push(HeteroChunkSpec {
                    k: 2688,
                    n: cw,
                    quant: Quant::I4,
                    seg: t,
                    row_start: rrow,
                    act_slot: 0,
                });
                rrow += cw;
            }
            HeteroTileSpec { chunks: ch }
        })
        .collect();
    let up_routed_plan = plan_hetero(1, &[2688], &up_routed_tiles, 4)?;
    let mut up_routed_spec = StreamSpec::new(1, 2688, 1856, Quant::I4);
    up_routed_spec.external_weights = true;

    let down_routed_tiles: Vec<HeteroTileSpec> = (0..6)
        .map(|t| {
            let mut ch = Vec::new();
            let mut rrow = 0usize;
            for &cw in &DN_ROUTED_CHUNKS {
                ch.push(HeteroChunkSpec {
                    k: 1856,
                    n: cw,
                    quant: Quant::I4,
                    seg: t,
                    row_start: rrow,
                    act_slot: 0,
                });
                rrow += cw;
            }
            HeteroTileSpec { chunks: ch }
        })
        .collect();
    let down_routed_plan = plan_hetero(1, &[1856], &down_routed_tiles, 4)?;
    let mut down_routed_spec = StreamSpec::new(1, 1856, 2688, Quant::I4);
    down_routed_spec.external_weights = true;

    // Variable-M routed-expert prefill plans (I4 per expert).
    let mut prefill_up_exp = Vec::with_capacity(N_BUCKETS);
    let mut prefill_dn_exp = Vec::with_capacity(N_BUCKETS);
    for &bm in &EXP_BUCKETS {
        let max_tiles = 6;
        let mut up = StreamSpec::new(bm, 2688, EXPERT_INTER, Quant::I4);
        up.max_tiles = max_tiles;
        up.depth = 2;
        up.external_weights = true;
        up.max_total_chunks = 128;
        up.chunk_hint = Some(320);
        let up_plan = plan_stream(&up)?;
        prefill_up_exp.push((up, up_plan));
        let mut dn = StreamSpec::new(bm, EXPERT_INTER, 2688, Quant::I4);
        dn.max_tiles = max_tiles;
        dn.depth = 2;
        dn.external_weights = true;
        dn.max_total_chunks = 128;
        dn.chunk_hint = Some(448);
        let dn_plan = plan_stream(&dn)?;
        prefill_dn_exp.push((dn, dn_plan));
    }

    // Segmented lm_head: I4 -> 3 segs x depth 2; I8 -> 6 segs x depth 2,
    // capped at 128 total chunks (verified configs total 114 <= 128).
    let lm_nseg = env_usize(
        "NEMOTRON_LM_SEGS",
        if lm_q == Quant::I4 { 3 } else { 6 },
    )
    .clamp(1, 6);
    let lm_depth = env_usize("NEMOTRON_LM_DEPTH", 2).clamp(2, 4);
    let lm_tiles = env_usize("NEMOTRON_LM_TILES", 6).clamp(2, 6);
    let mut lm_segments = Vec::new();
    for (start, sz) in make_segments(VOCAB, lm_nseg) {
        let mut spec = StreamSpec::new(1, 2688, sz, lm_q);
        spec.max_tiles = lm_tiles;
        spec.depth = lm_depth;
        spec.external_weights = true;
        spec.max_total_chunks = 128;
        let plan = plan_stream(&spec)?;
        lm_segments.push((start, sz, spec, plan));
    }

    // M=2..=6 verification blobs for lossless speculative decoding.
    let mut v_mamba_in_i8 = Vec::new();
    let mut v_mamba_in_i4 = Vec::new();
    let mut v_out_proj = Vec::new();
    let mut v_attn_qkv = Vec::new();
    let mut v_shared_up = Vec::new();
    let mut v_shared_down = Vec::new();
    let mut v_fused_up = Vec::new();
    let mut v_fused_dn = Vec::new();
    let mut v_lm_segments = Vec::new();
    for m in 2..=VERIFY_M_MAX {
        let mut sm = StreamSpec::new(m, 2688, 10304, Quant::I8);
        sm.max_tiles = 6;
        sm.depth = 2;
        sm.max_total_chunks = 128;
        let pm = plan_stream(&sm)?;
        v_mamba_in_i8.push((sm, pm));
        let mut sm4 = StreamSpec::new(m, 2688, 10304, Quant::I4);
        sm4.max_tiles = 6;
        sm4.depth = 2;
        sm4.max_total_chunks = 128;
        let pm4 = plan_stream(&sm4)?;
        v_mamba_in_i4.push((sm4, pm4));
        let mut so = StreamSpec::new(m, 4096, 2688, Quant::I8);
        so.max_tiles = 6;
        so.depth = 2;
        so.max_total_chunks = 128;
        let po = plan_stream(&so)?;
        v_out_proj.push((so, po));
        let mut sq = StreamSpec::new(m, 2688, 4608, Quant::I8);
        sq.max_tiles = 6;
        sq.depth = 2;
        sq.max_total_chunks = 128;
        let pq = plan_stream(&sq)?;
        v_attn_qkv.push((sq, pq));
        let mut su = StreamSpec::new(m, 2688, 3712, shared_q);
        su.max_tiles = 6;
        su.depth = 2;
        su.max_total_chunks = 128;
        let pu = plan_stream(&su)?;
        v_shared_up.push((su, pu));
        let mut sd = StreamSpec::new(m, 3712, 2688, shared_q);
        sd.max_tiles = 6;
        sd.depth = 2;
        sd.max_total_chunks = 128;
        let pd = plan_stream(&sd)?;
        v_shared_down.push((sd, pd));
        let mut fu_m = Vec::new();
        let mut fd_m = Vec::new();
        for f in 2..=6usize {
            let mut su = StreamSpec::new(m, 2688, 1856, Quant::I4);
            su.max_tiles = f;
            su.fuse_segments = f;
            su.seg_input = true;
            su.depth = env_usize("NEMOTRON_SPEC_FUSED_DEPTH", 2).clamp(2, 4);
            su.external_weights = true;
            su.chunk_hint = Some(320);
            su.max_total_chunks = 128;
            let pu = plan_stream(&su)?;
            fu_m.push((su, pu));
            let mut sd = StreamSpec::new(m, 1856, 2688, Quant::I4);
            sd.max_tiles = f;
            sd.fuse_segments = f;
            sd.seg_input = true;
            sd.depth = env_usize("NEMOTRON_SPEC_FUSED_DEPTH", 2).clamp(2, 4);
            sd.external_weights = true;
            sd.chunk_hint = Some(448);
            sd.max_total_chunks = 128;
            let pd = plan_stream(&sd)?;
            fd_m.push((sd, pd));
        }
        v_fused_up.push(fu_m);
        v_fused_dn.push(fd_m);
        // Match the main lm_head segmentation exactly so lm_table row
        // offsets stay valid, while capping total chunks at 128.
        let mut segs = Vec::new();
        for (start, sz) in make_segments(VOCAB, lm_nseg) {
            let mut sl = StreamSpec::new(m, 2688, sz, lm_q);
            sl.max_tiles = lm_tiles;
            sl.depth = lm_depth;
            sl.external_weights = true;
            sl.max_total_chunks = 128;
            let pl = plan_stream(&sl)?;
            segs.push((start, sz, sl, pl));
        }
        v_lm_segments.push(segs);
    }
    let verify = VerifyPlans {
        mamba_in_i8: v_mamba_in_i8,
        mamba_in_i4: v_mamba_in_i4,
        out_proj: v_out_proj,
        attn_qkv: v_attn_qkv,
        shared_up: v_shared_up,
        shared_down: v_shared_down,
        fused_up: v_fused_up,
        fused_dn: v_fused_dn,
        lm_segments: v_lm_segments,
    };

    Ok(Plans {
        mamba_in_m1,
        mamba_in_m16,
        mamba_in_m1_i4,
        mamba_in_m16_i4,
        out_proj_m1,
        out_proj_m16,
        attn_qkv_m1,
        attn_qkv_m16,
        shared_up_m16,
        shared_down_m16,
        shared_up_m128,
        shared_down_m128,
        spec_mamba_in_m1,
        spec_mamba_in_m16,
        spec_mamba_in_m1_i4,
        spec_mamba_in_m16_i4,
        spec_out_m1,
        spec_out_m16,
        spec_attn_qkv_m1,
        spec_attn_qkv_m16,
        spec_shared_up_m16,
        spec_shared_down_m16,
        spec_shared_up_m128,
        spec_shared_down_m128,
        up_fused_plan,
        down_fused_plan,
        up_routed_plan,
        down_routed_plan,
        up_fused_spec,
        down_fused_spec,
        up_routed_spec,
        down_routed_spec,
        prefill_up_exp,
        prefill_dn_exp,
        lm_segments,
        verify,
    })
}

impl Model {
    pub fn load<P: AsRef<Path>>(path: P) -> Res<Self> {
        let nnpu = NnpuFile::open(path.as_ref()).map_err(|e| format!("open nnpu: {e}"))?;
        let dev = Device::open("/dev/accel/accel0")?;

        // Identify layer types.
        let mut layers = Vec::with_capacity(N_LAYERS);
        let mut mamba_ids = Vec::new();
        let mut attn_ids = Vec::new();
        let mut moe_ids = Vec::new();
        for i in 0..N_LAYERS {
            let p = format!("blk.{i}.");
            if nnpu.find(&format!("{p}ssm_in.weight")).is_some() {
                layers.push(LayerInfo {
                    kind: Kind::Mamba,
                    idx: mamba_ids.len(),
                });
                mamba_ids.push(i);
            } else if nnpu.find(&format!("{p}ffn_up_exps.weight")).is_some() {
                layers.push(LayerInfo {
                    kind: Kind::Moe,
                    idx: moe_ids.len(),
                });
                moe_ids.push(i);
            } else if nnpu.find(&format!("{p}attn_qkv")).is_some() {
                layers.push(LayerInfo {
                    kind: Kind::Attn,
                    idx: attn_ids.len(),
                });
                attn_ids.push(i);
            } else {
                return Err(format!("cannot classify layer {i}"));
            }
        }
        if mamba_ids.len() != 23 || moe_ids.len() != 23 || attn_ids.len() != 6 {
            return Err(format!(
                "unexpected layer mix: mamba={} moe={} attn={}",
                mamba_ids.len(),
                moe_ids.len(),
                attn_ids.len()
            ));
        }

        // Per-tensor H64 flags + per-file shared/lm quant classes.
        let mut layer_h64 = vec![LayerH64::default(); N_LAYERS];
        for i in 0..N_LAYERS {
            let p = format!("blk.{i}.");
            match layers[i].kind {
                Kind::Mamba => {
                    let din = nnpu.tensor(&format!("{p}ssm_in.weight"))
                        .map_err(|e| e.to_string())?;
                    let dout = nnpu.tensor(&format!("{p}ssm_out.weight"))
                        .map_err(|e| e.to_string())?;
                    layer_h64[i].mamba_in = din.h64_signed;
                    layer_h64[i].mamba_out = dout.h64_signed;
                }
                Kind::Attn => {
                    let dqkv = nnpu.tensor(&format!("{p}attn_qkv"))
                        .or_else(|_| nnpu.tensor(&format!("{p}attn_qkv.weight")))
                        .map_err(|e| e.to_string())?;
                    let dout = nnpu.tensor(&format!("{p}attn_output.weight"))
                        .map_err(|e| e.to_string())?;
                    layer_h64[i].attn_qkv = dqkv.h64_signed;
                    layer_h64[i].attn_out = dout.h64_signed;
                }
                Kind::Moe => {
                    let dup = nnpu.tensor(&format!("{p}ffn_up_exps.weight"))
                        .map_err(|e| e.to_string())?;
                    let ddn = nnpu.tensor(&format!("{p}ffn_down_exps.weight"))
                        .map_err(|e| e.to_string())?;
                    let dsu = nnpu.tensor(&format!("{p}ffn_up_shexp.weight"))
                        .map_err(|e| e.to_string())?;
                    let dsd = nnpu.tensor(&format!("{p}ffn_down_shexp.weight"))
                        .map_err(|e| e.to_string())?;
                    layer_h64[i].up_exps = dup.h64_signed;
                    layer_h64[i].down_exps = ddn.h64_signed;
                    layer_h64[i].up_shexp = dsu.h64_signed;
                    layer_h64[i].down_shexp = dsd.h64_signed;
                }
            }
            let h = layer_h64[i];
            if h.attn_qkv || h.attn_out || h.mamba_out {
                return Err(format!("unsupported H64 flag on attn/mamba_out layer {i}"));
            }
            if h.up_exps != h.up_shexp {
                return Err(format!("mixed H64 on fused up inputs layer {i}"));
            }
        }
        let first_moe = moe_ids[0];
        let dsu0 = nnpu
            .tensor(&format!("blk.{first_moe}.ffn_up_shexp.weight"))
            .map_err(|e| e.to_string())?;
        let shared_q = kind_quant(dsu0.kind)
            .ok_or_else(|| "bad shared-shexp quant kind".to_string())?;
        for &l in &moe_ids {
            let dsu = nnpu
                .tensor(&format!("blk.{l}.ffn_up_shexp.weight"))
                .map_err(|e| e.to_string())?;
            let dsd = nnpu
                .tensor(&format!("blk.{l}.ffn_down_shexp.weight"))
                .map_err(|e| e.to_string())?;
            if dsu.kind != quant_kind(shared_q) || dsd.kind != quant_kind(shared_q) {
                return Err(format!("inconsistent shared quant on layer {l}"));
            }
        }
        let dlm0 = nnpu
            .tensor("output.weight")
            .map_err(|e| e.to_string())?;
        let lm_q = kind_quant(dlm0.kind)
            .ok_or_else(|| "bad output.weight quant kind".to_string())?;
        let plans = build_plans(shared_q, lm_q)?;

        // Deterministic H64 sign vectors (zero bytes stored on disk).
        let mut sign_h = vec![0f32; N_LAYERS * HIDDEN];
        let mut sign_o = vec![0f32; N_LAYERS * 4096];
        let mut sign_edown = vec![0f32; N_LAYERS * EXPERT_INTER];
        let mut sign_shdown = vec![0f32; N_LAYERS * SHARED_INTER];
        for i in 0..N_LAYERS {
            let se = |name: String, n: usize| h64_make_signs(h64_seed_for_tensor(&name), n);
            let vh = se(format!("blk.{i}.ssm_in.weight"), HIDDEN);
            sign_h[i * HIDDEN..(i + 1) * HIDDEN].copy_from_slice(&vh);
            let vo = se(format!("blk.{i}.attn_output.weight"), 4096);
            sign_o[i * 4096..(i + 1) * 4096].copy_from_slice(&vo);
            let ve = se(format!("blk.{i}.ffn_down_exps.weight"), EXPERT_INTER);
            sign_edown[i * EXPERT_INTER..(i + 1) * EXPERT_INTER].copy_from_slice(&ve);
            let vs = se(format!("blk.{i}.ffn_down_shexp.weight"), SHARED_INTER);
            sign_shdown[i * SHARED_INTER..(i + 1) * SHARED_INTER].copy_from_slice(&vs);
        }
        let sign_lm = h64_make_signs(h64_seed_for_tensor("output.weight"), HIDDEN);
        let lm_h64 = dlm0.h64_signed;

        // Host small tensors.
        let output_norm = read_f32_desc(&nnpu, nnpu.tensor("output_norm.weight")
            .map_err(|e| e.to_string())?)?;
        let mut layer_norms = Vec::with_capacity(N_LAYERS);
        let mut mamba_host = Vec::with_capacity(mamba_ids.len());
        let mut moe_host = Vec::with_capacity(moe_ids.len());

        for i in 0..N_LAYERS {
            let p = format!("blk.{i}.");
            let norm_desc = nnpu
                .tensor(&format!("{p}attn_norm.weight"))
                .map_err(|e| e.to_string())?;
            let norm = read_f32_desc(&nnpu, norm_desc)?;
            if norm.len() != HIDDEN {
                return Err(format!("bad norm len layer {i}: {}", norm.len()));
            }
            layer_norms.push(norm);
            let li = &layers[i];
            match li.kind {
                Kind::Mamba => {
                    let conv_w_raw = read_f32_desc(
                        &nnpu,
                        nnpu.tensor(&format!("{p}ssm_conv1d.weight"))
                            .map_err(|e| e.to_string())?,
                    )?;
                    if conv_w_raw.len() != CONV_DIM * 4 {
                        return Err(format!("bad conv w len layer {i}: {}", conv_w_raw.len()));
                    }
                    let mut conv_w_soa = vec![0f32; 4 * CONV_DIM];
                    for c in 0..CONV_DIM {
                        for k in 0..4 {
                            conv_w_soa[k * CONV_DIM + c] = conv_w_raw[c * 4 + k];
                        }
                    }
                    let conv_bias = read_f32_desc(
                        &nnpu,
                        nnpu.tensor(&format!("{p}ssm_conv1d.bias"))
                            .map_err(|e| e.to_string())?,
                    )?;
                    let dt_bias = read_f32_desc(
                        &nnpu,
                        nnpu.tensor(&format!("{p}ssm_dt.bias"))
                            .map_err(|e| e.to_string())?,
                    )?;
                    let ssm_a = read_f32_desc(
                        &nnpu,
                        nnpu.tensor(&format!("{p}ssm_a")).map_err(|e| e.to_string())?,
                    )?;
                    let ssm_d = read_f32_desc(
                        &nnpu,
                        nnpu.tensor(&format!("{p}ssm_d")).map_err(|e| e.to_string())?,
                    )?;
                    let ssm_norm = read_f32_desc(
                        &nnpu,
                        nnpu.tensor(&format!("{p}ssm_norm.weight"))
                            .map_err(|e| e.to_string())?,
                    )?;
                    if conv_bias.len() != CONV_DIM
                        || dt_bias.len() != MAMBA_HEADS
                        || ssm_a.len() != MAMBA_HEADS
                        || ssm_d.len() != MAMBA_HEADS
                        || ssm_norm.len() != MAMBA_INNER
                    {
                        return Err(format!("bad mamba small tensor lens layer {i}"));
                    }
                    mamba_host.push(MambaHost {
                        conv_w_soa,
                        conv_bias,
                        dt_bias,
                        ssm_a,
                        ssm_d,
                        ssm_norm,
                    });
                }
                Kind::Moe => {
                    let gate_w = read_f32_desc(
                        &nnpu,
                        nnpu.tensor(&format!("{p}ffn_gate_inp.weight"))
                            .map_err(|e| e.to_string())?,
                    )?;
                    let exp_bias = read_f32_desc(
                        &nnpu,
                        nnpu.tensor(&format!("{p}exp_probs_b.bias"))
                            .map_err(|e| e.to_string())?,
                    )?;
                    if gate_w.len() != N_EXPERTS * HIDDEN || exp_bias.len() != N_EXPERTS {
                        return Err(format!(
                            "bad router sizes layer {i}: {} {}",
                            gate_w.len(),
                            exp_bias.len()
                        ));
                    }
                    let mut gate_f16 = vec![0u16; gate_w.len()];
                    f32_to_f16_slice(&gate_w, &mut gate_f16);
                    moe_host.push(MoeHost { gate_w: gate_f16, exp_bias });
                }
                Kind::Attn => {}
            }
        }

        // Token embedding (host RAM, I8_EMBD with per-row scale).
        let emb_desc = nnpu
            .tensor("token_embd.weight")
            .map_err(|e| e.to_string())?;
        if emb_desc.kind != TensorKind::I8_EMBD || emb_desc.rows as usize != VOCAB {
            return Err(format!("unexpected token_embd descriptor {:?}", emb_desc.kind));
        }
        let emb_row_stride = emb_desc.row_stride();
        let emb_data = copy_range_advise(&nnpu, emb_desc.data_off, emb_desc.data_len as usize);
        let emb_scale = read_scales_desc(&nnpu, emb_desc)?;
        if emb_scale.len() != VOCAB {
            return Err(format!("bad emb scales {}", emb_scale.len()));
        }

        // Precompute table locals.
        let loc_mamba_in_m1 = plan_locals(&plans.mamba_in_m1, 10304);
        let loc_mamba_in_m16 = plan_locals(&plans.mamba_in_m16, 10304);
        let loc_mamba_in_m1_i4 = plan_locals(&plans.mamba_in_m1_i4, 10304);
        let loc_mamba_in_m16_i4 = plan_locals(&plans.mamba_in_m16_i4, 10304);
        let loc_out_m1 = plan_locals(&plans.out_proj_m1, 2688);
        let loc_out_m16 = plan_locals(&plans.out_proj_m16, 2688);
        let loc_qkv_m1 = plan_locals(&plans.attn_qkv_m1, 4608);
        let loc_qkv_m16 = plan_locals(&plans.attn_qkv_m16, 4608);
        let loc_shared_up_m16 = plan_locals(&plans.shared_up_m16, 3712);
        let loc_shared_dn_m16 = plan_locals(&plans.shared_down_m16, 2688);
        let loc_shared_up_m128 = plan_locals(&plans.shared_up_m128, 3712);
        let loc_shared_dn_m128 = plan_locals(&plans.shared_down_m128, 2688);
        let loc_up_routed = hetero_locals(&plans.up_fused_plan, 0, 1856);
        let loc_dn_routed = hetero_locals(&plans.down_fused_plan, 0, 2688);
        let loc_shared_up_fused = hetero_locals(&plans.up_fused_plan, 6, 3712);
        let loc_shared_dn_fused = hetero_locals(&plans.down_fused_plan, 6, 2688);
        let loc_pf_up_exp = plan_locals(&plans.prefill_up_exp[0].1, EXPERT_INTER);
        let loc_pf_dn_exp = plan_locals(&plans.prefill_dn_exp[0].1, 2688);
        for b in 1..N_BUCKETS {
            assert_eq!(
                plan_locals(&plans.prefill_up_exp[b].1, EXPERT_INTER),
                loc_pf_up_exp,
                "canonical up table mismatch at bucket {b}"
            );
            assert_eq!(
                plan_locals(&plans.prefill_dn_exp[b].1, 2688),
                loc_pf_dn_exp,
                "canonical down table mismatch at bucket {b}"
            );
        }
        let loc_v_mamba_i8: Vec<Vec<usize>> = plans
            .verify
            .mamba_in_i8
            .iter()
            .map(|(_, p)| plan_locals(p, 10304))
            .collect();
        let loc_v_mamba_i4: Vec<Vec<usize>> = plans
            .verify
            .mamba_in_i4
            .iter()
            .map(|(_, p)| plan_locals(p, 10304))
            .collect();
        let loc_v_out: Vec<Vec<usize>> = plans
            .verify
            .out_proj
            .iter()
            .map(|(_, p)| plan_locals(p, 2688))
            .collect();
        let loc_v_qkv: Vec<Vec<usize>> = plans
            .verify
            .attn_qkv
            .iter()
            .map(|(_, p)| plan_locals(p, 4608))
            .collect();
        let loc_v_shared_up: Vec<Vec<usize>> = plans
            .verify
            .shared_up
            .iter()
            .map(|(_, p)| plan_locals(p, 3712))
            .collect();
        let loc_v_shared_dn: Vec<Vec<usize>> = plans
            .verify
            .shared_down
            .iter()
            .map(|(_, p)| plan_locals(p, 2688))
            .collect();

        // --- Mamba BOs (4 BOs, ~6 layers each) ---------------------------
        let stride_out = Quant::I8.stride(4096); // 4096
        let mut mamba_metas = vec![MambaMeta::default(); mamba_ids.len()];
        let mut mamba_bos = Vec::new();
        for g in 0..4usize {
            let lo = g * 6;
            let hi = ((g + 1) * 6).min(mamba_ids.len());
            if lo >= hi {
                break;
            }
            struct Layout {
                mi: usize,
                layer: usize,
                meta: MambaMeta,
            }
            let mut layouts = Vec::new();
            let mut cursor = 0usize;
            for mi in lo..hi {
                let layer = mamba_ids[mi];
                let din = nnpu
                    .tensor(&format!("blk.{layer}.ssm_in.weight"))
                    .map_err(|e| e.to_string())?;
                let dout = nnpu
                    .tensor(&format!("blk.{layer}.ssm_out.weight"))
                    .map_err(|e| e.to_string())?;
                if (din.kind != TensorKind::KG_I8 && din.kind != TensorKind::KG_I4)
                    || din.rows as usize != 10304
                    || din.cols as usize != 2688
                {
                    return Err(format!("bad ssm_in desc layer {layer}"));
                }
                if dout.kind != TensorKind::KG_I8 || dout.rows as usize != 2688 || dout.cols as usize != 4096 {
                    return Err(format!("bad ssm_out desc layer {layer}"));
                }
                let mut m = MambaMeta {
                    bo_idx: mamba_bos.len(),
                    in_i4: din.kind == TensorKind::KG_I4,
                    ..Default::default()
                };
                m.in_data = cursor;
                cursor += a64(din.data_len as usize);
                m.in_tab_m1 = cursor;
                cursor += a64(din.rows as usize * 16);
                m.in_tab_m16 = cursor;
                cursor += a64(din.rows as usize * 16);
                for v in 0..VERIFY_PLANS {
                    m.in_tab_v[v] = cursor;
                    cursor += a64(din.rows as usize * 16);
                }
                m.out_data = cursor;
                cursor += a64(dout.data_len as usize);
                m.out_tab_m1 = cursor;
                cursor += a64(dout.rows as usize * 16);
                m.out_tab_m16 = cursor;
                cursor += a64(dout.rows as usize * 16);
                for v in 0..VERIFY_PLANS {
                    m.out_tab_v[v] = cursor;
                    cursor += a64(dout.rows as usize * 16);
                }
                layouts.push(Layout { mi, layer, meta: m });
            }
            let bo = dev.create_bo(cursor, BO_CACHED_DMA)?;
            for l in &layouts {
                let layer = l.layer;
                let din = nnpu
                    .tensor(&format!("blk.{layer}.ssm_in.weight"))
                    .map_err(|e| e.to_string())?;
                let dout = nnpu
                    .tensor(&format!("blk.{layer}.ssm_out.weight"))
                    .map_err(|e| e.to_string())?;
                let sc_in = read_scales_desc(&nnpu, din)?;
                let sc_out = read_scales_desc(&nnpu, dout)?;
                let (in_stride, loc_m1, loc_m16) = if din.kind == TensorKind::KG_I4 {
                    (
                        Quant::I4.stride(2688),
                        &loc_mamba_in_m1_i4,
                        &loc_mamba_in_m16_i4,
                    )
                } else {
                    (
                        Quant::I8.stride(2688),
                        &loc_mamba_in_m1,
                        &loc_mamba_in_m16,
                    )
                };
                let loc_v_in = if din.kind == TensorKind::KG_I4 {
                    &loc_v_mamba_i4
                } else {
                    &loc_v_mamba_i8
                };
                let t_in_m1 = build_table(&sc_in[..10304], in_stride, loc_m1);
                let t_in_m16 = build_table(&sc_in[..10304], in_stride, loc_m16);
                let t_out_m1 = build_table(&sc_out[..2688], stride_out, &loc_out_m1);
                let t_out_m16 = build_table(&sc_out[..2688], stride_out, &loc_out_m16);
                bo.write(l.meta.in_tab_m1, &t_in_m1);
                bo.write(l.meta.in_tab_m16, &t_in_m16);
                bo.write(l.meta.out_tab_m1, &t_out_m1);
                bo.write(l.meta.out_tab_m16, &t_out_m16);
                for v in 0..VERIFY_PLANS {
                    let tiv = build_table(&sc_in[..10304], in_stride, &loc_v_in[v]);
                    let tov = build_table(&sc_out[..2688], stride_out, &loc_v_out[v]);
                    bo.write(l.meta.in_tab_v[v], &tiv);
                    bo.write(l.meta.out_tab_v[v], &tov);
                }
                copy_desc_to_bo_advise(&nnpu, din, &bo, l.meta.in_data)?;
                copy_desc_to_bo_advise(&nnpu, dout, &bo, l.meta.out_data)?;
                mamba_metas[l.mi] = l.meta;
            }
            mamba_bos.push(bo);
        }

        // --- Attention BO -------------------------------------------------
        let mut attn_metas = vec![AttnMeta::default(); attn_ids.len()];
        let mut cursor = 0usize;
        struct AttnLayout {
            ai: usize,
            layer: usize,
            meta: AttnMeta,
        }
        let mut attn_layouts = Vec::new();
        for ai in 0..attn_ids.len() {
            let layer = attn_ids[ai];
            let dqkv = nnpu
                .tensor(&format!("blk.{layer}.attn_qkv"))
                .map_err(|e| e.to_string())?;
            let dout = nnpu
                .tensor(&format!("blk.{layer}.attn_output.weight"))
                .map_err(|e| e.to_string())?;
            if dqkv.kind != TensorKind::KG_I8
                || dqkv.rows as usize != ATTN_QKV_N
                || dqkv.cols as usize != 2688
            {
                return Err(format!("bad attn_qkv desc layer {layer}"));
            }
            if dout.kind != TensorKind::KG_I8
                || dout.rows as usize != 2688
                || dout.cols as usize != 4096
            {
                return Err(format!("bad attn_output desc layer {layer}"));
            }
            let mut m = AttnMeta::default();
            m.qkv_data = cursor;
            cursor += a64(dqkv.data_len as usize);
            m.qkv_tab_m1 = cursor;
            cursor += a64(dqkv.rows as usize * 16);
            m.qkv_tab_m16 = cursor;
            cursor += a64(dqkv.rows as usize * 16);
            for v in 0..VERIFY_PLANS {
                m.qkv_tab_v[v] = cursor;
                cursor += a64(dqkv.rows as usize * 16);
            }
            m.out_data = cursor;
            cursor += a64(dout.data_len as usize);
            m.out_tab_m1 = cursor;
            cursor += a64(dout.rows as usize * 16);
            m.out_tab_m16 = cursor;
            cursor += a64(dout.rows as usize * 16);
            for v in 0..VERIFY_PLANS {
                m.out_tab_v[v] = cursor;
                cursor += a64(dout.rows as usize * 16);
            }
            attn_layouts.push(AttnLayout { ai, layer, meta: m });
        }
        let attn_bo = dev.create_bo(cursor, BO_CACHED_DMA)?;
        for l in &attn_layouts {
            let layer = l.layer;
            let dqkv = nnpu
                .tensor(&format!("blk.{layer}.attn_qkv"))
                .map_err(|e| e.to_string())?;
            let dout = nnpu
                .tensor(&format!("blk.{layer}.attn_output.weight"))
                .map_err(|e| e.to_string())?;
            let sc_qkv = read_scales_desc(&nnpu, dqkv)?;
            let sc_out = read_scales_desc(&nnpu, dout)?;
            let t_qkv_m1 = build_table(&sc_qkv[..ATTN_QKV_N], 2688, &loc_qkv_m1);
            let t_qkv_m16 = build_table(&sc_qkv[..ATTN_QKV_N], 2688, &loc_qkv_m16);
            let t_out_m1 = build_table(&sc_out[..2688], stride_out, &loc_out_m1);
            let t_out_m16 = build_table(&sc_out[..2688], stride_out, &loc_out_m16);
            attn_bo.write(l.meta.qkv_tab_m1, &t_qkv_m1);
            attn_bo.write(l.meta.qkv_tab_m16, &t_qkv_m16);
            attn_bo.write(l.meta.out_tab_m1, &t_out_m1);
            attn_bo.write(l.meta.out_tab_m16, &t_out_m16);
            for v in 0..VERIFY_PLANS {
                let tq = build_table(&sc_qkv[..ATTN_QKV_N], 2688, &loc_v_qkv[v]);
                let to = build_table(&sc_out[..2688], stride_out, &loc_v_out[v]);
                attn_bo.write(l.meta.qkv_tab_v[v], &tq);
                attn_bo.write(l.meta.out_tab_v[v], &to);
            }
            copy_desc_to_bo_advise(&nnpu, dqkv, &attn_bo, l.meta.qkv_data)?;
            copy_desc_to_bo_advise(&nnpu, dout, &attn_bo, l.meta.out_data)?;
            attn_metas[l.ai] = l.meta;
        }

        // --- MoE BOs (one per MoE layer) ---------------------------------
        let stride_up_routed = Quant::I4.stride(2688); // 1344
        let stride_dn_routed = Quant::I4.stride(1856); // 928
        let stride_shared_up = shared_q.stride(2688);
        let stride_shared_dn = shared_q.stride(3712);
        let mut moe_metas = vec![MoeMeta::default(); moe_ids.len()];
        let mut moe_bos = Vec::new();
        for mi in 0..moe_ids.len() {
            let layer = moe_ids[mi];
            let dup = nnpu
                .tensor(&format!("blk.{layer}.ffn_up_exps.weight"))
                .map_err(|e| e.to_string())?;
            let ddn = nnpu
                .tensor(&format!("blk.{layer}.ffn_down_exps.weight"))
                .map_err(|e| e.to_string())?;
            let dsu = nnpu
                .tensor(&format!("blk.{layer}.ffn_up_shexp.weight"))
                .map_err(|e| e.to_string())?;
            let dsd = nnpu
                .tensor(&format!("blk.{layer}.ffn_down_shexp.weight"))
                .map_err(|e| e.to_string())?;
            if dup.kind != TensorKind::KG_I4
                || dup.rows as usize != EXPERT_INTER
                || dup.cols as usize != 2688
                || dup.n_experts as usize != N_EXPERTS
            {
                return Err(format!("bad up_exps desc layer {layer}"));
            }
            if ddn.kind != TensorKind::KG_I4
                || ddn.rows as usize != 2688
                || ddn.cols as usize != EXPERT_INTER
                || ddn.n_experts as usize != N_EXPERTS
            {
                return Err(format!("bad down_exps desc layer {layer}"));
            }
            if dsu.kind != quant_kind(shared_q)
                || dsu.rows as usize != SHARED_INTER
                || dsu.cols as usize != 2688
            {
                return Err(format!("bad up_shexp desc layer {layer}"));
            }
            if dsd.kind != quant_kind(shared_q)
                || dsd.rows as usize != 2688
                || dsd.cols as usize != SHARED_INTER
            {
                return Err(format!("bad down_shexp desc layer {layer}"));
            }
            let up_expert_stride = dup.expert_data_stride as usize;
            let dn_expert_stride = ddn.expert_data_stride as usize;
            if up_expert_stride != EXPERT_INTER * stride_up_routed
                || dn_expert_stride != 2688 * stride_dn_routed
            {
                return Err(format!("unexpected expert stride layer {layer}"));
            }
            if dup.expert_scale_stride as usize != EXPERT_INTER * 4
                || ddn.expert_scale_stride as usize != 2688 * 4
            {
                return Err(format!("unexpected expert scale stride layer {layer}"));
            }
            let mut m = MoeMeta::default();
            m.up_expert_stride = up_expert_stride;
            m.up_expert_table_stride = EXPERT_INTER * 16;
            m.down_expert_stride = dn_expert_stride;
            m.down_expert_table_stride = 2688 * 16;
            let mut cursor = 0usize;
            m.up_routed_data = cursor;
            cursor += a64(dup.data_len as usize);
            m.up_routed_table = cursor;
            cursor += a64(N_EXPERTS * EXPERT_INTER * 16);
            m.down_routed_data = cursor;
            cursor += a64(ddn.data_len as usize);
            m.down_routed_table = cursor;
            cursor += a64(N_EXPERTS * 2688 * 16);
            m.shared_up_data = cursor;
            cursor += a64(dsu.data_len as usize);
            m.shared_up_tab_fused = cursor;
            cursor += a64(SHARED_INTER * 16);
            m.shared_up_tab_m16 = cursor;
            cursor += a64(SHARED_INTER * 16);
            m.shared_up_tab_m128 = cursor;
            cursor += a64(SHARED_INTER * 16);
            for v in 0..VERIFY_PLANS {
                m.shared_up_tab_v[v] = cursor;
                cursor += a64(SHARED_INTER * 16);
            }
            m.shared_down_data = cursor;
            cursor += a64(dsd.data_len as usize);
            m.shared_down_tab_fused = cursor;
            cursor += a64(2688 * 16);
            m.shared_down_tab_m16 = cursor;
            cursor += a64(2688 * 16);
            m.shared_down_tab_m128 = cursor;
            cursor += a64(2688 * 16);
            for v in 0..VERIFY_PLANS {
                m.shared_down_tab_v[v] = cursor;
                cursor += a64(2688 * 16);
            }
            m.up_exp_table = cursor;
            cursor += a64(N_EXPERTS * EXPERT_INTER * 16);
            m.down_exp_table = cursor;
            cursor += a64(N_EXPERTS * 2688 * 16);
            let bo = dev.create_bo(cursor, BO_CACHED_DMA)?;

            let sc_up = read_scales_desc(&nnpu, dup)?;
            let sc_dn = read_scales_desc(&nnpu, ddn)?;
            let sc_su = read_scales_desc(&nnpu, dsu)?;
            let sc_sd = read_scales_desc(&nnpu, dsd)?;
            let t_up_r = build_routed_table(
                &sc_up,
                EXPERT_INTER,
                stride_up_routed,
                &loc_up_routed,
            );
            let t_dn_r =
                build_routed_table(&sc_dn, 2688, stride_dn_routed, &loc_dn_routed);
            let t_su_fused = build_table(
                &sc_su[..SHARED_INTER],
                stride_shared_up,
                &loc_shared_up_fused,
            );
            let t_su_m16 = build_table(
                &sc_su[..SHARED_INTER],
                stride_shared_up,
                &loc_shared_up_m16,
            );
            let t_sd_fused = build_table(
                &sc_sd[..2688],
                stride_shared_dn,
                &loc_shared_dn_fused,
            );
            let t_sd_m16 = build_table(
                &sc_sd[..2688],
                stride_shared_dn,
                &loc_shared_dn_m16,
            );
            let t_su_m128 = build_table(
                &sc_su[..SHARED_INTER],
                stride_shared_up,
                &loc_shared_up_m128,
            );
            let t_sd_m128 = build_table(
                &sc_sd[..2688],
                stride_shared_dn,
                &loc_shared_dn_m128,
            );
            let t_up_exp = build_routed_table(
                &sc_up,
                EXPERT_INTER,
                stride_up_routed,
                &loc_pf_up_exp,
            );
            let t_dn_exp = build_routed_table(
                &sc_dn,
                2688,
                stride_dn_routed,
                &loc_pf_dn_exp,
            );
            bo.write(m.up_routed_table, &t_up_r);
            bo.write(m.down_routed_table, &t_dn_r);
            bo.write(m.shared_up_tab_fused, &t_su_fused);
            bo.write(m.shared_up_tab_m16, &t_su_m16);
            bo.write(m.shared_up_tab_m128, &t_su_m128);
            bo.write(m.shared_down_tab_fused, &t_sd_fused);
            bo.write(m.shared_down_tab_m16, &t_sd_m16);
            bo.write(m.shared_down_tab_m128, &t_sd_m128);
            for v in 0..VERIFY_PLANS {
                let tuv = build_table(&sc_su[..SHARED_INTER], stride_shared_up, &loc_v_shared_up[v]);
                let tdv = build_table(&sc_sd[..2688], stride_shared_dn, &loc_v_shared_dn[v]);
                bo.write(m.shared_up_tab_v[v], &tuv);
                bo.write(m.shared_down_tab_v[v], &tdv);
            }
            bo.write(m.up_exp_table, &t_up_exp);
            bo.write(m.down_exp_table, &t_dn_exp);
            copy_desc_to_bo_advise(&nnpu, dup, &bo, m.up_routed_data)?;
            copy_desc_to_bo_advise(&nnpu, ddn, &bo, m.down_routed_data)?;
            copy_desc_to_bo_advise(&nnpu, dsu, &bo, m.shared_up_data)?;
            copy_desc_to_bo_advise(&nnpu, dsd, &bo, m.shared_down_data)?;
            moe_metas[mi] = m;
            moe_bos.push(bo);
        }

        // --- lm_head BO (3 segments) -------------------------------------
        let dlm = nnpu
            .tensor("output.weight")
            .map_err(|e| e.to_string())?;
        if dlm.kind != quant_kind(lm_q)
            || dlm.rows as usize != VOCAB
            || dlm.cols as usize != 2688
        {
            return Err("bad output.weight descriptor".to_string());
        }
        let stride_lm = lm_q.stride(2688);
        let lm_meta = LmMeta {
            data: 0,
            table: a64(dlm.data_len as usize),
        };
        let lm_size = lm_meta.table + a64(VOCAB * 16);
        let lmhead_bo = dev.create_bo(lm_size, BO_CACHED_DMA)?;
        let lm_scales = read_scales_desc(&nnpu, dlm)?;
        let mut lm_table = vec![0u8; VOCAB * 16];
        for (start, sz, _spec, plan) in &plans.lm_segments {
            let loc = plan_locals(plan, *sz);
            for r in 0..*sz {
                let row = *start + r;
                let o = row * 16;
                let data_off = (0x240usize + loc[r] * stride_lm) as u32;
                lm_table[o..o + 4].copy_from_slice(&data_off.to_le_bytes());
                lm_table[o + 4..o + 8]
                    .copy_from_slice(&kg::SPARSITY_PTR_WHEN_NO_SPARSITY.to_le_bytes());
                lm_table[o + 8..o + 12].copy_from_slice(&lm_scales[row].to_le_bytes());
                lm_table[o + 12..o + 16].copy_from_slice(&0u32.to_le_bytes());
            }
        }
        lmhead_bo.write(lm_meta.table, &lm_table);
        copy_desc_to_bo_advise(&nnpu, dlm, &lmhead_bo, lm_meta.data)?;
        drop(lm_table);
        drop(lm_scales);
        drop(nnpu);

        // Weight BO list for every NpuOp.
        let mut weight_bos: Vec<Arc<Bo>> = Vec::new();
        weight_bos.extend(mamba_bos.iter().cloned());
        weight_bos.push(attn_bo.clone());
        weight_bos.extend(moe_bos.iter().cloned());
        weight_bos.push(lmhead_bo.clone());

        // --- Build NpuOps ------------------------------------------------
        let mamba_in_m1 = DynOp::new(
            &dev,
            &plans.spec_mamba_in_m1,
            &plans.mamba_in_m1,
            1,
            2688,
            10304,
            &weight_bos,
        )?;
        let mamba_in_m16 = DynOp::new(
            &dev,
            &plans.spec_mamba_in_m16,
            &plans.mamba_in_m16,
            PREFILL_M,
            2688,
            10304,
            &weight_bos,
        )?;
        let mamba_in_m1_i4 = DynOp::new(
            &dev,
            &plans.spec_mamba_in_m1_i4,
            &plans.mamba_in_m1_i4,
            1,
            2688,
            10304,
            &weight_bos,
        )?;
        let mamba_in_m16_i4 = DynOp::new(
            &dev,
            &plans.spec_mamba_in_m16_i4,
            &plans.mamba_in_m16_i4,
            PREFILL_M,
            2688,
            10304,
            &weight_bos,
        )?;
        let out_proj_m1 = DynOp::new(
            &dev,
            &plans.spec_out_m1,
            &plans.out_proj_m1,
            1,
            4096,
            2688,
            &weight_bos,
        )?;
        let out_proj_m16 = DynOp::new(
            &dev,
            &plans.spec_out_m16,
            &plans.out_proj_m16,
            PREFILL_M,
            4096,
            2688,
            &weight_bos,
        )?;
        let attn_qkv_m1 = DynOp::new(
            &dev,
            &plans.spec_attn_qkv_m1,
            &plans.attn_qkv_m1,
            1,
            2688,
            ATTN_QKV_N,
            &weight_bos,
        )?;
        let attn_qkv_m16 = DynOp::new(
            &dev,
            &plans.spec_attn_qkv_m16,
            &plans.attn_qkv_m16,
            PREFILL_M,
            2688,
            ATTN_QKV_N,
            &weight_bos,
        )?;
        let shared_up_m16 = DynOp::new(
            &dev,
            &plans.spec_shared_up_m16,
            &plans.shared_up_m16,
            PREFILL_M,
            2688,
            SHARED_INTER,
            &weight_bos,
        )?;
        let shared_down_m16 = DynOp::new(
            &dev,
            &plans.spec_shared_down_m16,
            &plans.shared_down_m16,
            PREFILL_M,
            SHARED_INTER,
            2688,
            &weight_bos,
        )?;
        let shared_up_m128 = DynOp::new(
            &dev,
            &plans.spec_shared_up_m128,
            &plans.shared_up_m128,
            128,
            2688,
            SHARED_INTER,
            &weight_bos,
        )?;
        let shared_down_m128 = DynOp::new(
            &dev,
            &plans.spec_shared_down_m128,
            &plans.shared_down_m128,
            128,
            SHARED_INTER,
            2688,
            &weight_bos,
        )?;
        let up_fused = HeteroOp::new(
            &dev,
            &plans.up_fused_spec,
            &plans.up_fused_plan,
            2688 * 2,
            14848 * 2,
            &weight_bos,
        )?;
        let down_fused = HeteroOp::new(
            &dev,
            &plans.down_fused_spec,
            &plans.down_fused_plan,
            (6 * EXPERT_INTER + SHARED_INTER) * 2,
            18816 * 2,
            &weight_bos,
        )?;
        let up_routed = HeteroOp::new(
            &dev,
            &plans.up_routed_spec,
            &plans.up_routed_plan,
            2688 * 2,
            11136 * 2,
            &weight_bos,
        )?;
        let down_routed = HeteroOp::new(
            &dev,
            &plans.down_routed_spec,
            &plans.down_routed_plan,
            11136 * 2,
            16128 * 2,
            &weight_bos,
        )?;
        let mut pf_up_exp_ops: Vec<Vec<DynOp>> = Vec::with_capacity(N_BUCKETS);
        let mut pf_dn_exp_ops: Vec<Vec<DynOp>> = Vec::with_capacity(N_BUCKETS);
        let mut pf_up_exp_batches: Vec<Vec<Batch>> = Vec::with_capacity(N_BUCKETS);
        let mut pf_dn_exp_batches: Vec<Vec<Batch>> = Vec::with_capacity(N_BUCKETS);
        for b in 0..N_BUCKETS {
            let bm = EXP_BUCKETS[b];
            let mut ups = Vec::with_capacity(EXP_BATCH);
            let mut dns = Vec::with_capacity(EXP_BATCH);
            for _ in 0..EXP_BATCH {
                ups.push(DynOp::new(
                    &dev,
                    &plans.prefill_up_exp[b].0,
                    &plans.prefill_up_exp[b].1,
                    bm,
                    2688,
                    EXPERT_INTER,
                    &moe_bos,
                )?);
                dns.push(DynOp::new(
                    &dev,
                    &plans.prefill_dn_exp[b].0,
                    &plans.prefill_dn_exp[b].1,
                    bm,
                    EXPERT_INTER,
                    2688,
                    &moe_bos,
                )?);
            }
            let mut ub = Vec::with_capacity(4);
            let mut db = Vec::with_capacity(4);
            for &sz in &[1usize, 2, 4, 8] {
                let urefs: Vec<&NpuOp> = ups[..sz].iter().map(|d| &d.op).collect();
                ub.push(Batch::new(&dev, &urefs)?);
                let drefs: Vec<&NpuOp> = dns[..sz].iter().map(|d| &d.op).collect();
                db.push(Batch::new(&dev, &drefs)?);
            }
            pf_up_exp_ops.push(ups);
            pf_dn_exp_ops.push(dns);
            pf_up_exp_batches.push(ub);
            pf_dn_exp_batches.push(db);
        }

        let lm_in = dev.create_bo(2688 * 2, BO_CACHED_DMA)?;
        lm_in.zero();
        let lm_out = dev.create_bo(VOCAB * 2, BO_CACHED_DMA)?;
        lm_out.zero();
        let mut lm_ops = Vec::with_capacity(plans.lm_segments.len());
        for (start, sz, spec, plan) in &plans.lm_segments {
            let (blob, dynp) = build_stream_blob(spec, plan, None, &[])?;
            let dynp = dynp.ok_or_else(|| "missing lm_head dynamic plan".to_string())?;
            let op = NpuOp::new_shared(
                &dev,
                &blob,
                lm_in.clone(),
                lm_out.clone(),
                0,
                start * 2,
                weight_bos.clone(),
            )?;
            let data_base = lmhead_bo.vpu_addr()
                + (lm_meta.data + start * stride_lm) as u64;
            let table_base = lmhead_bo.vpu_addr() + (lm_meta.table + start * 16) as u64;
            op.patch_dynamic(&dynp, data_base, table_base);
            let _ = sz;
            lm_ops.push(op);
        }
        let lm_refs: Vec<&NpuOp> = lm_ops.iter().collect();
        let lm_batch = Batch::new(&dev, &lm_refs)?;

        // --- M=2..6 verification ops (speculative decoding) --------------
        let mut v_mamba_in_i8 = Vec::with_capacity(VERIFY_PLANS);
        let mut v_mamba_in_i4 = Vec::with_capacity(VERIFY_PLANS);
        let mut v_out_proj = Vec::with_capacity(VERIFY_PLANS);
        let mut v_attn_qkv = Vec::with_capacity(VERIFY_PLANS);
        let mut v_shared_up = Vec::with_capacity(VERIFY_PLANS);
        let mut v_shared_down = Vec::with_capacity(VERIFY_PLANS);
        for v in 0..VERIFY_PLANS {
            let m = v + 2;
            let (si8, pi8) = &plans.verify.mamba_in_i8[v];
            v_mamba_in_i8.push(DynOp::new(&dev, si8, pi8, m, 2688, 10304, &weight_bos)?);
            let (si4, pi4) = &plans.verify.mamba_in_i4[v];
            v_mamba_in_i4.push(DynOp::new(&dev, si4, pi4, m, 2688, 10304, &weight_bos)?);
            let (so, po) = &plans.verify.out_proj[v];
            v_out_proj.push(DynOp::new(&dev, so, po, m, 4096, 2688, &weight_bos)?);
            let (sq, pq) = &plans.verify.attn_qkv[v];
            v_attn_qkv.push(DynOp::new(&dev, sq, pq, m, 2688, ATTN_QKV_N, &weight_bos)?);
            let (su, pu) = &plans.verify.shared_up[v];
            v_shared_up.push(DynOp::new(&dev, su, pu, m, 2688, SHARED_INTER, &weight_bos)?);
            let (sd, pd) = &plans.verify.shared_down[v];
            v_shared_down.push(DynOp::new(&dev, sd, pd, m, SHARED_INTER, 2688, &weight_bos)?);
        }
        let mut v_fused_up: Vec<Vec<FusedDynOp>> = Vec::with_capacity(VERIFY_PLANS);
        let mut v_fused_dn: Vec<Vec<FusedDynOp>> = Vec::with_capacity(VERIFY_PLANS);
        for v in 0..VERIFY_PLANS {
            let m = v + 2;
            let mut fus = Vec::with_capacity(5);
            let mut fds = Vec::with_capacity(5);
            for fi in 0..5usize {
                let f = fi + 2;
                let (su, pu) = &plans.verify.fused_up[v][fi];
                fus.push(FusedDynOp::new(
                    &dev, su, pu, m, 2688, EXPERT_INTER, f, &moe_bos,
                )?);
                let (sd, pd) = &plans.verify.fused_dn[v][fi];
                fds.push(FusedDynOp::new(
                    &dev, sd, pd, m, EXPERT_INTER, HIDDEN, f, &moe_bos,
                )?);
            }
            v_fused_up.push(fus);
            v_fused_dn.push(fds);
        }
        let mut v_lm_ops: Vec<Vec<NpuOp>> = Vec::with_capacity(VERIFY_PLANS);
        let mut v_lm_batches: Vec<Batch> = Vec::with_capacity(VERIFY_PLANS);
        for v in 0..VERIFY_PLANS {
            let m = v + 2;
            let lm_in_v = dev.create_bo(m * 2688 * 2, BO_CACHED_DMA)?;
            lm_in_v.zero();
            let mut ops = Vec::with_capacity(plans.verify.lm_segments[v].len());
            for (start, sz, spec, plan) in &plans.verify.lm_segments[v] {
                let lm_out_v = dev.create_bo(m * sz * 2, BO_CACHED_DMA)?;
                lm_out_v.zero();
                let (blob, dynp) = build_stream_blob(spec, plan, None, &[])?;
                let dynp = dynp.ok_or_else(|| "missing verify lm_head dynamic plan".to_string())?;
                let op = NpuOp::new_shared(
                    &dev,
                    &blob,
                    lm_in_v.clone(),
                    lm_out_v,
                    0,
                    0,
                    weight_bos.clone(),
                )?;
                let data_base = lmhead_bo.vpu_addr()
                    + (lm_meta.data + start * stride_lm) as u64;
                let table_base =
                    lmhead_bo.vpu_addr() + (lm_meta.table + start * 16) as u64;
                op.patch_dynamic(&dynp, data_base, table_base);
                ops.push(op);
            }
            let refs: Vec<&NpuOp> = ops.iter().collect();
            let batch = Batch::new(&dev, &refs)?;
            v_lm_ops.push(ops);
            v_lm_batches.push(batch);
        }
        let v_lm_segs: Vec<Vec<(usize, usize)>> = plans
            .verify
            .lm_segments
            .iter()
            .map(|segs| segs.iter().map(|(start, sz, _, _)| (*start, *sz)).collect())
            .collect();
        let verify_ops = VerifyOps {
            mamba_in_i8: v_mamba_in_i8,
            mamba_in_i4: v_mamba_in_i4,
            out_proj: v_out_proj,
            attn_qkv: v_attn_qkv,
            shared_up: v_shared_up,
            shared_down: v_shared_down,
            fused_up: v_fused_up,
            fused_dn: v_fused_dn,
            lm_ops: v_lm_ops,
            lm_batches: v_lm_batches,
            lm_segs: v_lm_segs,
        };
        let snap_conv = vec![0f32; N_MAMBA_LAYERS * crate::state::CONV_STATE_PER_LAYER];
        let snap_ssm = vec![0f32; N_MAMBA_LAYERS * crate::state::SSM_STATE_PER_LAYER];
        let vproj = vec![0f32; N_MAMBA_LAYERS * VERIFY_M_MAX * MAMBA_IN_OUT];
        crate::state::advise_hugepage_slice(&snap_conv);
        crate::state::advise_hugepage_slice(&snap_ssm);
        crate::state::advise_hugepage_slice(&vproj);

        let dev_keep = dev.clone();
        let telemetry = Telemetry {
            rss_mb: current_rss_mb(),
            swap_bytes: swap_bytes(),
            ..Default::default()
        };
        Ok(Model {
            dev: dev_keep,
            emb_data,
            emb_scale,
            emb_row_stride,
            output_norm,
            layer_norms,
            layers,
            mamba_host,
            moe_host,
            mamba_metas,
            attn_metas,
            moe_metas,
            lm_meta,
            mamba_bos,
            attn_bo,
            moe_bos,
            lmhead_bo,
            weight_bos,
            layer_h64,
            lm_h64,
            verify_snap_conv: snap_conv,
            verify_snap_ssm: snap_ssm,
            verify_proj: vproj,
            sign_h,
            sign_o,
            sign_edown,
            sign_shdown,
            sign_lm,
            moe_shared_i4: vec![shared_q == Quant::I4; moe_ids.len()],
            lm_i4: lm_q == Quant::I4,
            prefill_backend: crate::igpu::PrefillBackend::Auto,
            active_prefill_backend: "npu",
            igpu: None,
            igpu_unavailable: false,
            ops: ModelOps {
                mamba_in_m1,
                mamba_in_m16,
                mamba_in_m1_i4,
                mamba_in_m16_i4,
                out_proj_m1,
                out_proj_m16,
                attn_qkv_m1,
                attn_qkv_m16,
                shared_up_m16,
                shared_down_m16,
                shared_up_m128,
                shared_down_m128,
                up_fused,
                down_fused,
                up_routed,
                down_routed,
                pf_up_exp_ops,
                pf_dn_exp_ops,
                pf_up_exp_batches,
                pf_dn_exp_batches,
                lm_ops,
                lm_batch,
                verify: verify_ops,
            },
            telemetry,
        })
    }

    pub fn telemetry(&self) -> &Telemetry {
        &self.telemetry
    }

    pub fn set_prefill_backend(&mut self, backend: crate::igpu::PrefillBackend) {
        self.prefill_backend = backend;
        if backend != crate::igpu::PrefillBackend::Npu {
            let _ = self.ensure_igpu();
        }
    }

    pub fn active_prefill_backend(&self) -> &'static str {
        self.active_prefill_backend
    }

    /// Lazily initialize the Arc 140V Vulkan cooperative-matrix prefill engine.
    pub fn ensure_igpu(&mut self) -> bool {
        if self.igpu.is_some() {
            return true;
        }
        if self.igpu_unavailable {
            return false;
        }
        match crate::igpu::IgpuPrefill::new() {
            Ok(g) => {
                self.igpu = Some(g);
                true
            }
            Err(e) => {
                eprintln!("nemotron: xkv-bridge iGPU prefill unavailable ({e}); falling back to NPU 4");
                self.igpu_unavailable = true;
                false
            }
        }
    }

    /// Effective backend label for observability (`"igpu"` or `"npu"`).
    pub fn prefill_backend_name(&mut self) -> &'static str {
        match self.prefill_backend {
            crate::igpu::PrefillBackend::Npu => {
                self.active_prefill_backend = "npu";
                "npu"
            }
            crate::igpu::PrefillBackend::Igpu | crate::igpu::PrefillBackend::Auto => {
                if self.ensure_igpu() {
                    "igpu"
                } else {
                    "npu"
                }
            }
        }
    }

    #[inline]
    fn sh(&self, li: usize) -> &[f32] {
        &self.sign_h[li * HIDDEN..(li + 1) * HIDDEN]
    }
    #[inline]
    fn se(&self, li: usize) -> &[f32] {
        &self.sign_edown[li * EXPERT_INTER..(li + 1) * EXPERT_INTER]
    }
    #[inline]
    fn ss(&self, li: usize) -> &[f32] {
        &self.sign_shdown[li * SHARED_INTER..(li + 1) * SHARED_INTER]
    }

    fn lookup_embedding(&self, token: u32, out: &mut [f32]) {
        let t = token as usize;
        assert!(t < VOCAB && out.len() >= HIDDEN);
        let off = t * self.emb_row_stride;
        let row = &self.emb_data[off..off + HIDDEN];
        dequant_i8_row(row, self.emb_scale[t], &mut out[..HIDDEN]);
    }

    fn mamba_patch(&self, idx: usize, m16: bool) -> (u64, u64) {
        let mt = &self.mamba_metas[idx];
        let bo = &self.mamba_bos[mt.bo_idx];
        let base = bo.vpu_addr();
        let (d, t) = if m16 {
            (mt.in_data, mt.in_tab_m16)
        } else {
            (mt.in_data, mt.in_tab_m1)
        };
        (base + d as u64, base + t as u64)
    }

    fn mamba_out_patch(&self, idx: usize, m16: bool) -> (u64, u64) {
        let mt = &self.mamba_metas[idx];
        let bo = &self.mamba_bos[mt.bo_idx];
        let base = bo.vpu_addr();
        let (d, t) = if m16 {
            (mt.out_data, mt.out_tab_m16)
        } else {
            (mt.out_data, mt.out_tab_m1)
        };
        (base + d as u64, base + t as u64)
    }

    fn attn_qkv_patch(&self, idx: usize, m16: bool) -> (u64, u64) {
        let mt = &self.attn_metas[idx];
        let base = self.attn_bo.vpu_addr();
        let (d, t) = if m16 {
            (mt.qkv_data, mt.qkv_tab_m16)
        } else {
            (mt.qkv_data, mt.qkv_tab_m1)
        };
        (base + d as u64, base + t as u64)
    }

    fn attn_out_patch(&self, idx: usize, m16: bool) -> (u64, u64) {
        let mt = &self.attn_metas[idx];
        let base = self.attn_bo.vpu_addr();
        let (d, t) = if m16 {
            (mt.out_data, mt.out_tab_m16)
        } else {
            (mt.out_data, mt.out_tab_m1)
        };
        (base + d as u64, base + t as u64)
    }

    fn mamba_patch_v(&self, idx: usize, v: usize) -> (u64, u64) {
        let mt = &self.mamba_metas[idx];
        let base = self.mamba_bos[mt.bo_idx].vpu_addr();
        (base + mt.in_data as u64, base + mt.in_tab_v[v] as u64)
    }

    fn mamba_out_patch_v(&self, idx: usize, v: usize) -> (u64, u64) {
        let mt = &self.mamba_metas[idx];
        let base = self.mamba_bos[mt.bo_idx].vpu_addr();
        (base + mt.out_data as u64, base + mt.out_tab_v[v] as u64)
    }

    fn attn_qkv_patch_v(&self, idx: usize, v: usize) -> (u64, u64) {
        let mt = &self.attn_metas[idx];
        let base = self.attn_bo.vpu_addr();
        (base + mt.qkv_data as u64, base + mt.qkv_tab_v[v] as u64)
    }

    fn attn_out_patch_v(&self, idx: usize, v: usize) -> (u64, u64) {
        let mt = &self.attn_metas[idx];
        let base = self.attn_bo.vpu_addr();
        (base + mt.out_data as u64, base + mt.out_tab_v[v] as u64)
    }

    fn patch_shared_up_v(&self, mi: usize, v: usize) {
        let mt = &self.moe_metas[mi];
        let base = self.moe_bos[mi].vpu_addr();
        self.ops.verify.shared_up[v].patch(
            base + mt.shared_up_data as u64,
            base + mt.shared_up_tab_v[v] as u64,
        );
    }

    fn patch_shared_down_v(&self, mi: usize, v: usize) {
        let mt = &self.moe_metas[mi];
        let base = self.moe_bos[mi].vpu_addr();
        self.ops.verify.shared_down[v].patch(
            base + mt.shared_down_data as u64,
            base + mt.shared_down_tab_v[v] as u64,
        );
    }

    fn patch_shared_up_m16(&self, mi: usize) {
        let mt = &self.moe_metas[mi];
        let base = self.moe_bos[mi].vpu_addr();
        self.ops.shared_up_m16.patch(
            base + mt.shared_up_data as u64,
            base + mt.shared_up_tab_m16 as u64,
        );
    }

    fn patch_shared_down_m16(&self, mi: usize) {
        let mt = &self.moe_metas[mi];
        let base = self.moe_bos[mi].vpu_addr();
        self.ops.shared_down_m16.patch(
            base + mt.shared_down_data as u64,
            base + mt.shared_down_tab_m16 as u64,
        );
    }

    fn patch_shared_up_m128(&self, mi: usize) {
        let mt = &self.moe_metas[mi];
        let base = self.moe_bos[mi].vpu_addr();
        self.ops.shared_up_m128.patch(
            base + mt.shared_up_data as u64,
            base + mt.shared_up_tab_m128 as u64,
        );
    }

    fn patch_shared_down_m128(&self, mi: usize) {
        let mt = &self.moe_metas[mi];
        let base = self.moe_bos[mi].vpu_addr();
        self.ops.shared_down_m128.patch(
            base + mt.shared_down_data as u64,
            base + mt.shared_down_tab_m128 as u64,
        );
    }

    fn patch_up_fused(&self, mi: usize, experts: &[u32; TOP_K]) {
        let mt = &self.moe_metas[mi];
        let base = self.moe_bos[mi].vpu_addr();
        let mut bases: Vec<(u64, u64)> = Vec::with_capacity(7);
        for k in 0..TOP_K {
            let e = experts[k] as usize;
            bases.push((
                base + (mt.up_routed_data + e * mt.up_expert_stride) as u64,
                base + (mt.up_routed_table + e * mt.up_expert_table_stride) as u64,
            ));
        }
        bases.push((
            base + mt.shared_up_data as u64,
            base + mt.shared_up_tab_fused as u64,
        ));
        let in_addr = self.ops.up_fused.op.input.vpu_addr();
        let srcs: Vec<Vec<u64>> = (0..6).map(|_| vec![in_addr]).collect();
        self.ops
            .up_fused
            .op
            .patch_custom(&self.ops.up_fused.plan, &bases, Some(&srcs));
    }

    fn patch_down_fused(&self, mi: usize, experts: &[u32; TOP_K]) {
        let mt = &self.moe_metas[mi];
        let base = self.moe_bos[mi].vpu_addr();
        let mut bases: Vec<(u64, u64)> = Vec::with_capacity(7);
        for k in 0..TOP_K {
            let e = experts[k] as usize;
            bases.push((
                base + (mt.down_routed_data + e * mt.down_expert_stride) as u64,
                base + (mt.down_routed_table + e * mt.down_expert_table_stride) as u64,
            ));
        }
        bases.push((
            base + mt.shared_down_data as u64,
            base + mt.shared_down_tab_fused as u64,
        ));
        let in_base = self.ops.down_fused.op.input.vpu_addr();
        let srcs: Vec<Vec<u64>> = (0..6)
            .map(|t| {
                vec![
                    in_base + (t * EXPERT_INTER * 2) as u64,
                    in_base + (TOP_K * EXPERT_INTER * 2) as u64,
                ]
            })
            .collect();
        self.ops
            .down_fused
            .op
            .patch_custom(&self.ops.down_fused.plan, &bases, Some(&srcs));
    }

    fn patch_up_routed_pre(&self, mi: usize, experts: &[u32; TOP_K]) {
        let mt = &self.moe_metas[mi];
        let base = self.moe_bos[mi].vpu_addr();
        let mut bases = Vec::with_capacity(6);
        for k in 0..TOP_K {
            let e = experts[k] as usize;
            bases.push((
                base + (mt.up_routed_data + e * mt.up_expert_stride) as u64,
                base + (mt.up_routed_table + e * mt.up_expert_table_stride) as u64,
            ));
        }
        let in_addr = self.ops.up_routed.op.input.vpu_addr();
        let srcs: Vec<Vec<u64>> = (0..6).map(|_| vec![in_addr]).collect();
        self.ops
            .up_routed
            .op
            .patch_custom(&self.ops.up_routed.plan, &bases, Some(&srcs));
    }

    fn patch_down_routed_pre(&self, mi: usize, experts: &[u32; TOP_K]) {
        let mt = &self.moe_metas[mi];
        let base = self.moe_bos[mi].vpu_addr();
        let mut bases = Vec::with_capacity(6);
        for k in 0..TOP_K {
            let e = experts[k] as usize;
            bases.push((
                base + (mt.down_routed_data + e * mt.down_expert_stride) as u64,
                base + (mt.down_routed_table + e * mt.down_expert_table_stride) as u64,
            ));
        }
        let in_base = self.ops.down_routed.op.input.vpu_addr();
        let srcs: Vec<Vec<u64>> = (0..6)
            .map(|t| vec![in_base + (t * EXPERT_INTER * 2) as u64])
            .collect();
        self.ops
            .down_routed
            .op
            .patch_custom(&self.ops.down_routed.plan, &bases, Some(&srcs));
    }

    fn finish_telemetry(&mut self, total_us: f64, decode: bool) {
        let tel = &mut self.telemetry;
        tel.total_us += total_us;
        tel.rss_mb = current_rss_mb();
        tel.swap_bytes = swap_bytes();
        if decode {
            tel.decode_tok_s = if total_us > 0.0 {
                1e6 / total_us
            } else {
                0.0
            };
        }
    }

    // -----------------------------------------------------------------------
    // Track 4: lossless speculative verification (M = 2..=6 in one pass)
    // -----------------------------------------------------------------------

    fn snapshot_mamba(&mut self, state: &ModelState) {
        parallel_copy_f32(&mut self.verify_snap_conv, &state.conv_state);
        parallel_copy_f32(&mut self.verify_snap_ssm, &state.ssm_state);
    }

    fn rollback_mamba(
        &mut self,
        state: &mut ModelState,
        pos_before: usize,
        keep: usize,
        tokens: &[u32],
    ) {
        // Restore bit-exact Mamba-2 (conv + SSM) state from the pre-verify
        // snapshot, then replay only the accepted prefix's CPU recurrence
        // using the NPU in-projection rows already computed during verify.
        parallel_copy_f32(&mut state.conv_state, &self.verify_snap_conv);
        parallel_copy_f32(&mut state.ssm_state, &self.verify_snap_ssm);
        let mut vnorm = vec![0u16; MAMBA_INNER];
        set_decode_spin(true);
        for t in 0..keep {
            for mi in 0..N_MAMBA_LAYERS {
                let p = &self.mamba_host[mi];
                let mp = MambaParams {
                    conv_w_soa: &p.conv_w_soa,
                    conv_bias: &p.conv_bias,
                    dt_bias: &p.dt_bias,
                    ssm_a: &p.ssm_a,
                    ssm_d: &p.ssm_d,
                    ssm_norm: &p.ssm_norm,
                };
                let off = (mi * VERIFY_M_MAX + t) * MAMBA_IN_OUT;
                let proj = &self.verify_proj[off..off + MAMBA_IN_OUT];
                let (conv, ssm) = state.mamba_layer_mut(mi);
                mamba2_step(proj, conv, ssm, &mp, &mut vnorm);
            }
        }
        set_decode_spin(false);
        state.tokens.truncate(pos_before);
        state.tokens.extend_from_slice(&tokens[..keep]);
        state.pos = pos_before + keep;
    }

    fn verify_forward_raw(
        &mut self,
        state: &mut ModelState,
        current_tok: u32,
        draft: &[u32],
    ) -> Res<VerifyResult> {
        let m = 1 + draft.len();
        if m < 2 || m > VERIFY_M_MAX {
            return Err(format!("speculative verify requires M=2..={}, got {m}", VERIFY_M_MAX));
        }
        if state.pos + m > state.kv.max_ctx {
            return Err(format!(
                "context overflow verify pos={} m={} max={}",
                state.pos, m, state.kv.max_ctx
            ));
        }
        state.ensure_ctx(state.pos + m);
        if current_tok as usize >= VOCAB {
            return Err(format!("bad token id {current_tok}"));
        }
        for &d in draft {
            if d as usize >= VOCAB {
                return Err(format!("bad draft token id {d}"));
            }
        }
        struct SpinGuard;
        impl Drop for SpinGuard {
            fn drop(&mut self) {
                set_decode_spin(false);
            }
        }
        set_decode_spin(true);
        let _guard = SpinGuard;
        let t_start = Instant::now();
        let pos_before = state.pos;
        self.snapshot_mamba(state);
        let snap_us = t_start.elapsed().as_secs_f64() * 1e6;
        let mut tokens = Vec::with_capacity(m);
        tokens.push(current_tok);
        tokens.extend_from_slice(draft);
        let logits = self.forward_multi(state, &tokens)?;
        Ok(VerifyResult {
            logits,
            pos_before,
            tokens,
            t_start,
            snap_us,
        })
    }

    fn verify_finish(&mut self, state: &mut ModelState, r: &VerifyResult, keep: usize) {
        let m = r.tokens.len();
        let mut rb_us = 0.0f64;
        if keep < m {
            let t0 = Instant::now();
            self.rollback_mamba(state, r.pos_before, keep, &r.tokens);
            rb_us = t0.elapsed().as_secs_f64() * 1e6;
        }
        let total_us = r.t_start.elapsed().as_secs_f64() * 1e6;
        let tel = &mut self.telemetry;
        tel.mamba_cpu_us += r.snap_us + rb_us;
        tel.total_us += total_us;
        tel.rss_mb = current_rss_mb();
        tel.swap_bytes = swap_bytes();
        tel.decode_tok_s = if total_us > 0.0 {
            keep as f64 * 1e6 / total_us
        } else {
            0.0
        };
    }

    /// Verify a prompt-lookup draft with exact greedy acceptance.
    ///
    /// Runs M = 1 + draft.len() tokens in one batched forward pass, returns
    /// all M logits vectors, rolls the Mamba-2/KV state back to the accepted
    /// prefix (1 + L tokens, L = greedy draft matches), and keeps all M tokens
    /// with zero rollback on full acceptance.
    pub fn verify_step(
        &mut self,
        state: &mut ModelState,
        current_tok: u32,
        draft: &[u32],
    ) -> Res<Vec<Vec<f32>>> {
        let r = self.verify_forward_raw(state, current_tok, draft)?;
        let l = crate::spec::greedy_accept_len(&r.logits, draft);
        let keep = 1 + l;
        self.verify_finish(state, &r, keep);
        Ok(r.logits)
    }

    /// Lossless verify for arbitrary (temperature / top-k / top-p) sampling
    /// with optional repetition/presence penalties and deterministic
    /// prompt-lookup drafts. Returns all M logits (post-penalty when active),
    /// accepted draft count L, and a residual correction token on rejection.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_step_sampled(
        &mut self,
        state: &mut ModelState,
        current_tok: u32,
        draft: &[u32],
        temperature: f32,
        top_k: usize,
        top_p: f32,
        rng: &mut u64,
    ) -> Res<(Vec<Vec<f32>>, usize, Option<u32>)> {
        self.verify_step_sampled_penalized(
            state,
            current_tok,
            draft,
            temperature,
            top_k,
            top_p,
            &[],
            1.0,
            0.0,
            rng,
        )
    }

    /// Penalty-aware variant of [`Self::verify_step_sampled`]. Applies
    /// `repetition_penalty` / `presence_penalty` over `recent_generated` plus
    /// the previously verified prefix tokens at each draft position so
    /// speculative verification remains mathematically lossless.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_step_sampled_penalized(
        &mut self,
        state: &mut ModelState,
        current_tok: u32,
        draft: &[u32],
        temperature: f32,
        top_k: usize,
        top_p: f32,
        recent_generated: &[u32],
        repetition_penalty: f32,
        presence_penalty: f32,
        rng: &mut u64,
    ) -> Res<(Vec<Vec<f32>>, usize, Option<u32>)> {
        let mut r = self.verify_forward_raw(state, current_tok, draft)?;
        let has_pen = repetition_penalty > 1.0 || presence_penalty != 0.0;
        if has_pen {
            let mut seen = recent_generated.to_vec();
            for i in 0..r.logits.len() {
                if i > 0 {
                    seen.push(draft[i - 1]);
                }
                crate::cpu_ops::apply_penalties(
                    &mut r.logits[i],
                    &seen,
                    repetition_penalty,
                    presence_penalty,
                );
            }
        }
        let mut l = 0usize;
        let mut correction = None;
        if !(temperature > 0.0) {
            l = crate::spec::greedy_accept_len(&r.logits, draft);
        } else {
            for i in 0..draft.len() {
                let dist = crate::spec::truncated_distribution(
                    &r.logits[i],
                    temperature,
                    top_k,
                    top_p,
                );
                if crate::spec::accept_draft_dist(&dist, draft[i], rng) {
                    l += 1;
                } else {
                    correction = Some(crate::spec::sample_residual(
                        &r.logits[i],
                        temperature,
                        top_k,
                        top_p,
                        draft[i],
                        rng,
                    ));
                    break;
                }
            }
        }
        let keep = 1 + l;
        self.verify_finish(state, &r, keep);
        Ok((r.logits, l, correction))
    }

    /// Batched M-token (M = 2..=6) forward pass through all 52 layers.
    fn forward_multi(&mut self, state: &mut ModelState, tokens: &[u32]) -> Res<Vec<Vec<f32>>> {
        let m = tokens.len();
        debug_assert!((2..=VERIFY_M_MAX).contains(&m));
        let v = m - 2;
        let pos0 = state.pos;
        let t_total = Instant::now();
        let mut mamba_npu_us = 0.0f64;
        let mut mamba_cpu_us = 0.0f64;
        let mut moe_route_us = 0.0f64;
        let mut moe_npu_us = 0.0f64;
        let mut moe_cpu_us = 0.0f64;
        let mut attn_npu_us = 0.0f64;
        let mut attn_cpu_us = 0.0f64;
        let mut lm_head_us = 0.0f64;
        let mut expert_counts = [0u32; N_EXPERTS];

        let mut x = vec![0f32; m * HIDDEN];
        for t in 0..m {
            self.lookup_embedding(tokens[t], &mut x[t * HIDDEN..(t + 1) * HIDDEN]);
        }
        let mut h_norm = vec![0u16; m * HIDDEN];
        let mut h_r = vec![0f32; m * HIDDEN];
        let mut proj_bits = vec![0u16; m * MAMBA_IN_OUT];
        let mut proj_f32 = vec![0f32; m * MAMBA_IN_OUT];
        let mut vnorm_bits = vec![0u16; m * MAMBA_INNER];
        let mut out_bits = vec![0u16; m * HIDDEN];
        let mut qkv_bits = vec![0u16; m * ATTN_QKV_N];
        let mut attn_bits = vec![0u16; m * 4096];
        let mut up_inputs = vec![0u16; m * HIDDEN];
        let mut shared_up_bits = vec![0u16; m * SHARED_INTER];
        let mut shared_dn_bits = vec![0u16; m * HIDDEN];
        let mut routed_down = vec![0u16; m * TOP_K * HIDDEN];
        let mut tmp_combine = vec![0u16; 6 * (HIDDEN + 448)];

        for li in 0..N_LAYERS {
            let info = self.layers[li];
            match info.kind {
                Kind::Mamba => {
                    let tc = Instant::now();
                    let din_i4 = self.mamba_metas[info.idx].in_i4;
                    let op = if din_i4 {
                        &self.ops.verify.mamba_in_i4[v]
                    } else {
                        &self.ops.verify.mamba_in_i8[v]
                    };
                    if self.layer_h64[li].mamba_in {
                        for t in 0..m {
                            let mut hbuf = [0f32; HIDDEN];
                            rmsnorm_f32_to_f32(
                                &x[t * HIDDEN..(t + 1) * HIDDEN],
                                &self.layer_norms[li],
                                EPS,
                                &mut hbuf,
                            );
                            fwht64_signed_f32_to_f16(
                                &hbuf,
                                self.sh(li),
                                &mut h_norm[t * HIDDEN..(t + 1) * HIDDEN],
                            );
                        }
                    } else {
                        for t in 0..m {
                            rmsnorm_f32_to_f16(
                                &x[t * HIDDEN..(t + 1) * HIDDEN],
                                &self.layer_norms[li],
                                EPS,
                                &mut h_norm[t * HIDDEN..(t + 1) * HIDDEN],
                            );
                        }
                    }
                    op.op.write_input_f16(&h_norm);
                    mamba_cpu_us += tc.elapsed().as_secs_f64() * 1e6;

                    let (d, tb) = self.mamba_patch_v(info.idx, v);
                    op.patch(d, tb);
                    let ms = op.op.exec_bo(
                        &self.mamba_bos[self.mamba_metas[info.idx].bo_idx],
                        TIMEOUT_MS,
                    )?;
                    mamba_npu_us += ms * 1000.0;
                    let tc = Instant::now();
                    op.read_output_active(m, &mut proj_bits);
                    f16_to_f32_slice(&proj_bits, &mut proj_f32);
                    for t in 0..m {
                        let src = &proj_f32[t * MAMBA_IN_OUT..(t + 1) * MAMBA_IN_OUT];
                        let off = (info.idx * VERIFY_M_MAX + t) * MAMBA_IN_OUT;
                        self.verify_proj[off..off + MAMBA_IN_OUT].copy_from_slice(src);
                    }
                    mamba_cpu_us += tc.elapsed().as_secs_f64() * 1e6;

                    let tc = Instant::now();
                    let p = &self.mamba_host[info.idx];
                    let mp = MambaParams {
                        conv_w_soa: &p.conv_w_soa,
                        conv_bias: &p.conv_bias,
                        dt_bias: &p.dt_bias,
                        ssm_a: &p.ssm_a,
                        ssm_d: &p.ssm_d,
                        ssm_norm: &p.ssm_norm,
                    };
                    {
                        let (conv_state, ssm_state) = state.mamba_layer_mut(info.idx);
                        for t in 0..m {
                            let proj =
                                &proj_f32[t * MAMBA_IN_OUT..(t + 1) * MAMBA_IN_OUT];
                            let out = &mut vnorm_bits[t * MAMBA_INNER..(t + 1) * MAMBA_INNER];
                            mamba2_step(proj, conv_state, ssm_state, &mp, out);
                        }
                    }
                    mamba_cpu_us += tc.elapsed().as_secs_f64() * 1e6;

                    let op = &self.ops.verify.out_proj[v];
                    op.op.write_input_f16(&vnorm_bits);
                    let (d, tb) = self.mamba_out_patch_v(info.idx, v);
                    op.patch(d, tb);
                    let ms = op.op.exec_bo(
                        &self.mamba_bos[self.mamba_metas[info.idx].bo_idx],
                        TIMEOUT_MS,
                    )?;
                    mamba_npu_us += ms * 1000.0;
                    let tc = Instant::now();
                    op.read_output_active(m, &mut out_bits);
                    for t in 0..m {
                        add_f16_slice(
                            &out_bits[t * HIDDEN..(t + 1) * HIDDEN],
                            &mut x[t * HIDDEN..(t + 1) * HIDDEN],
                        );
                    }
                    mamba_cpu_us += tc.elapsed().as_secs_f64() * 1e6;
                }
                Kind::Attn => {
                    let tc = Instant::now();
                    for t in 0..m {
                        rmsnorm_f32_to_f16(
                            &x[t * HIDDEN..(t + 1) * HIDDEN],
                            &self.layer_norms[li],
                            EPS,
                            &mut h_norm[t * HIDDEN..(t + 1) * HIDDEN],
                        );
                    }
                    attn_cpu_us += tc.elapsed().as_secs_f64() * 1e6;
                    let op = &self.ops.verify.attn_qkv[v];
                    op.op.write_input_f16(&h_norm);
                    let (d, tb) = self.attn_qkv_patch_v(info.idx, v);
                    op.patch(d, tb);
                    let ms = op.op.exec_bo(&self.attn_bo, TIMEOUT_MS)?;
                    attn_npu_us += ms * 1000.0;
                    let tc = Instant::now();
                    op.read_output_active(m, &mut qkv_bits);
                    for t in 0..m {
                        gqa_nope_step(
                            &mut state.kv,
                            info.idx,
                            pos0 + t,
                            &qkv_bits[t * ATTN_QKV_N..(t + 1) * ATTN_QKV_N],
                            &mut attn_bits[t * 4096..(t + 1) * 4096],
                        );
                    }
                    attn_cpu_us += tc.elapsed().as_secs_f64() * 1e6;
                    let op = &self.ops.verify.out_proj[v];
                    op.op.write_input_f16(&attn_bits);
                    let (d, tb) = self.attn_out_patch_v(info.idx, v);
                    op.patch(d, tb);
                    let ms = op.op.exec_bo(&self.attn_bo, TIMEOUT_MS)?;
                    attn_npu_us += ms * 1000.0;
                    let tc = Instant::now();
                    op.read_output_active(m, &mut out_bits);
                    for t in 0..m {
                        add_f16_slice(
                            &out_bits[t * HIDDEN..(t + 1) * HIDDEN],
                            &mut x[t * HIDDEN..(t + 1) * HIDDEN],
                        );
                    }
                    attn_cpu_us += tc.elapsed().as_secs_f64() * 1e6;
                }
                Kind::Moe => {
                    let tc = Instant::now();
                    for t in 0..m {
                        rmsnorm_f32_to_f16(
                            &x[t * HIDDEN..(t + 1) * HIDDEN],
                            &self.layer_norms[li],
                            EPS,
                            &mut h_norm[t * HIDDEN..(t + 1) * HIDDEN],
                        );
                    }
                    f16_to_f32_slice(&h_norm, &mut h_r);
                    let tr = Instant::now();
                    let mut route_idx = [[0u32; TOP_K]; VERIFY_M_MAX];
                    let mut route_w = [[0f32; TOP_K]; VERIFY_M_MAX];
                    for t in 0..m {
                        let route = moe_route_f16(
                            &self.moe_host[info.idx].gate_w,
                            &self.moe_host[info.idx].exp_bias,
                            &h_r[t * HIDDEN..(t + 1) * HIDDEN],
                        );
                        route_idx[t] = route.idx;
                        route_w[t] = route.weights;
                        for k in 0..TOP_K {
                            expert_counts[route.idx[k] as usize] += 1;
                        }
                    }
                    moe_route_us += tr.elapsed().as_secs_f64() * 1e6;
                    let up_h64 = self.layer_h64[li].up_exps;
                    for t in 0..m {
                        if up_h64 {
                            fwht64_signed_f32_to_f16(
                                &h_r[t * HIDDEN..(t + 1) * HIDDEN],
                                self.sh(li),
                                &mut up_inputs[t * HIDDEN..(t + 1) * HIDDEN],
                            );
                        } else {
                            up_inputs[t * HIDDEN..(t + 1) * HIDDEN]
                                .copy_from_slice(&h_norm[t * HIDDEN..(t + 1) * HIDDEN]);
                        }
                    }
                    moe_cpu_us += tc.elapsed().as_secs_f64() * 1e6;

                    // --- Routed experts (fused multi-expert blobs) --------
                    let tc = Instant::now();
                    let mut counts = [0usize; N_EXPERTS];
                    for t in 0..m {
                        for k in 0..TOP_K {
                            counts[route_idx[t][k] as usize] += 1;
                        }
                    }
                    let mut offs = [0usize; N_EXPERTS + 1];
                    for e in 0..N_EXPERTS {
                        offs[e + 1] = offs[e] + counts[e];
                    }
                    let total_assign = offs[N_EXPERTS];
                    let mut fill = offs;
                    let mut assign_tok = vec![0usize; total_assign];
                    let mut assign_k = vec![0usize; total_assign];
                    for t in 0..m {
                        for k in 0..TOP_K {
                            let e = route_idx[t][k] as usize;
                            let posn = fill[e];
                            fill[e] += 1;
                            assign_tok[posn] = t;
                            assign_k[posn] = k;
                        }
                    }
                    let uniq: Vec<(usize, usize, usize)> = (0..N_EXPERTS)
                        .filter(|&e| counts[e] > 0)
                        .map(|e| (e, offs[e], counts[e]))
                        .collect();
                    moe_cpu_us += tc.elapsed().as_secs_f64() * 1e6;

                    let mt = self.moe_metas[info.idx];
                    let mbase = self.moe_bos[info.idx].vpu_addr();
                    let down_h64 = self.layer_h64[li].down_exps;
                    let mut pos_i = 0usize;
                    while pos_i < uniq.len() {
                        let rem = uniq.len() - pos_i;
                        let f = if rem > 6 {
                            if rem == 7 {
                                5
                            } else {
                                6
                            }
                        } else {
                            rem
                        };
                        let group = &uniq[pos_i..pos_i + f];
                        let up_op = &self.ops.verify.fused_up[v][f - 2];
                        let dn_op = &self.ops.verify.fused_dn[v][f - 2];
                        let bases_up: Vec<(u64, u64)> = group
                            .iter()
                            .map(|&(e, _, _)| {
                                (
                                    mbase + (mt.up_routed_data
                                        + e * mt.up_expert_stride) as u64,
                                    mbase + (mt.up_exp_table
                                        + e * EXPERT_INTER * 16) as u64,
                                )
                            })
                            .collect();
                        let bases_dn: Vec<(u64, u64)> = group
                            .iter()
                            .map(|&(e, _, _)| {
                                (
                                    mbase + (mt.down_routed_data
                                        + e * mt.down_expert_stride) as u64,
                                    mbase + (mt.down_exp_table + e * 2688 * 16) as u64,
                                )
                            })
                            .collect();
                        let in_up_bytes = m * 2688 * 2;
                        let up_base = up_op.op.input.vpu_addr();
                        let srcs_up: Vec<Vec<u64>> = (0..f)
                            .map(|seg| vec![up_base + (seg * in_up_bytes) as u64])
                            .collect();
                        up_op.op.patch_custom(&up_op.plan, &bases_up, Some(&srcs_up));
                        let up_in_ptr = up_op.op.input.cpu() as *mut u8;
                        for (seg, &(_e, astart, cnt)) in group.iter().enumerate() {
                            for r in 0..m {
                                let off = (seg * m + r) * HIDDEN * 2;
                                let dst = unsafe { bo_f16_mut(up_in_ptr, off, HIDDEN) };
                                if r < cnt {
                                    let tok = assign_tok[astart + r];
                                    dst.copy_from_slice(
                                        &up_inputs[tok * HIDDEN..(tok + 1) * HIDDEN],
                                    );
                                } else {
                                    dst.fill(0);
                                }
                            }
                        }
                        let ms = up_op.op.exec_bo(&self.moe_bos[info.idx], TIMEOUT_MS)?;
                        moe_npu_us += ms * 1000.0;
                        let tc = Instant::now();
                        let mut up_out = vec![0u16; m * f * EXPERT_INTER];
                        unsafe {
                            let src = up_op.op.output.cpu().add(up_op.op.output_off)
                                as *const u16;
                            std::ptr::copy_nonoverlapping(src, up_out.as_mut_ptr(), up_out.len());
                        }
                        let in_dn_bytes = m * EXPERT_INTER * 2;
                        let dn_base = dn_op.op.input.vpu_addr();
                        let srcs_dn: Vec<Vec<u64>> = (0..f)
                            .map(|seg| vec![dn_base + (seg * in_dn_bytes) as u64])
                            .collect();
                        dn_op.op.patch_custom(&dn_op.plan, &bases_dn, Some(&srcs_dn));
                        let dn_in_ptr = dn_op.op.input.cpu() as *mut u8;
                        unsafe {
                            std::ptr::write_bytes(dn_in_ptr, 0, m * f * EXPERT_INTER * 2);
                        }
                        for (seg, &(_e, _astart, cnt)) in group.iter().enumerate() {
                            for r in 0..cnt {
                                let src = &up_out
                                    [(r * f + seg) * EXPERT_INTER..(r * f + seg + 1) * EXPERT_INTER];
                                let off = (seg * m + r) * EXPERT_INTER * 2;
                                let dst = unsafe {
                                    bo_f16_mut(dn_in_ptr, off, EXPERT_INTER)
                                };
                                relu2_f16_to_f16(src, dst);
                                if down_h64 {
                                    fwht64_signed_f16_inplace(dst, self.se(li));
                                }
                            }
                        }
                        moe_cpu_us += tc.elapsed().as_secs_f64() * 1e6;
                        let ms = dn_op.op.exec_bo(&self.moe_bos[info.idx], TIMEOUT_MS)?;
                        moe_npu_us += ms * 1000.0;
                        let tc = Instant::now();
                        let mut dn_out = vec![0u16; m * f * HIDDEN];
                        unsafe {
                            let src = dn_op.op.output.cpu().add(dn_op.op.output_off)
                                as *const u16;
                            std::ptr::copy_nonoverlapping(src, dn_out.as_mut_ptr(), dn_out.len());
                        }
                        for (seg, &(_e, astart, cnt)) in group.iter().enumerate() {
                            for r in 0..cnt {
                                let idx = astart + r;
                                let tok = assign_tok[idx];
                                let kslot = assign_k[idx];
                                let src = &dn_out
                                    [(r * f + seg) * HIDDEN..(r * f + seg + 1) * HIDDEN];
                                let dst = &mut routed_down
                                    [(tok * TOP_K + kslot) * HIDDEN
                                        ..(tok * TOP_K + kslot + 1) * HIDDEN];
                                dst.copy_from_slice(src);
                            }
                        }
                        moe_cpu_us += tc.elapsed().as_secs_f64() * 1e6;
                        pos_i += f;
                    }

                    // --- Shared expert ------------------------------------
                    self.patch_shared_up_v(info.idx, v);
                    self.ops.verify.shared_up[v].op.write_input_f16(&up_inputs);
                    let ms = self.ops.verify.shared_up[v].op.exec_bo(
                        &self.moe_bos[info.idx],
                        TIMEOUT_MS,
                    )?;
                    moe_npu_us += ms * 1000.0;
                    let tc = Instant::now();
                    self.ops.verify.shared_up[v]
                        .read_output_active(m, &mut shared_up_bits);
                    for t in 0..m {
                        relu2_f16_inplace(
                            &mut shared_up_bits
                                [t * SHARED_INTER..(t + 1) * SHARED_INTER],
                        );
                    }
                    if self.layer_h64[li].down_shexp {
                        for t in 0..m {
                            fwht64_signed_f16_inplace(
                                &mut shared_up_bits
                                    [t * SHARED_INTER..(t + 1) * SHARED_INTER],
                                self.ss(li),
                            );
                        }
                    }
                    moe_cpu_us += tc.elapsed().as_secs_f64() * 1e6;
                    self.patch_shared_down_v(info.idx, v);
                    self.ops.verify.shared_down[v]
                        .op
                        .write_input_f16(&shared_up_bits);
                    let ms = self.ops.verify.shared_down[v].op.exec_bo(
                        &self.moe_bos[info.idx],
                        TIMEOUT_MS,
                    )?;
                    moe_npu_us += ms * 1000.0;
                    let tc = Instant::now();
                    self.ops.verify.shared_down[v]
                        .read_output_active(m, &mut shared_dn_bits);
                    for t in 0..m {
                        let per_tile = HIDDEN + 448;
                        for k in 0..6 {
                            let base = k * per_tile;
                            tmp_combine[base..base + HIDDEN].copy_from_slice(
                                &routed_down
                                    [(t * TOP_K + k) * HIDDEN..(t * TOP_K + k + 1) * HIDDEN],
                            );
                            tmp_combine[base + HIDDEN..base + HIDDEN + 448]
                                .copy_from_slice(
                                    &shared_dn_bits
                                        [t * HIDDEN + k * 448..t * HIDDEN + (k + 1) * 448],
                                );
                        }
                        let starts = [0usize, 3136, 6272, 9408, 12544, 15680];
                        moe_combine_tiled(
                            &tmp_combine,
                            &starts,
                            &route_w[t],
                            &mut x[t * HIDDEN..(t + 1) * HIDDEN],
                        );
                    }
                    moe_cpu_us += tc.elapsed().as_secs_f64() * 1e6;
                }
            }
        }

        // Final norm + batched lm_head for all M tokens.
        let mut lm_in_bits = vec![0u16; m * HIDDEN];
        for t in 0..m {
            let row = &mut lm_in_bits[t * HIDDEN..(t + 1) * HIDDEN];
            if self.lm_h64 {
                let mut hbuf = [0f32; HIDDEN];
                rmsnorm_f32_to_f32(
                    &x[t * HIDDEN..(t + 1) * HIDDEN],
                    &self.output_norm,
                    EPS,
                    &mut hbuf,
                );
                fwht64_signed_f32_to_f16(&hbuf, &self.sign_lm, row);
            } else {
                rmsnorm_f32_to_f16(
                    &x[t * HIDDEN..(t + 1) * HIDDEN],
                    &self.output_norm,
                    EPS,
                    row,
                );
            }
        }
        self.ops.verify.lm_ops[v][0].write_input_f16(&lm_in_bits);
        let ms = self
            .ops
            .verify
            .lm_batches[v]
            .exec_bo(&self.dev, &self.lmhead_bo, TIMEOUT_MS)?;
        lm_head_us += ms * 1000.0;
        let mut logits = vec![vec![0f32; VOCAB]; m];
        let mut tok_logits = vec![0f32; VOCAB];
        let segs = self.ops.verify.lm_segs[v].clone();
        for (seg_i, &(start, sz)) in segs.iter().enumerate() {
            let op = &self.ops.verify.lm_ops[v][seg_i];
            let bytes = op.read_output_f16(m * sz);
            for t in 0..m {
                f16_to_f32_slice(&bytes[t * sz..(t + 1) * sz], &mut tok_logits[..sz]);
                logits[t][start..start + sz].copy_from_slice(&tok_logits[..sz]);
            }
        }

        state.tokens.extend_from_slice(tokens);
        state.pos += m;

        let _ = t_total.elapsed();
        let tel = &mut self.telemetry;
        tel.mamba_npu_us += mamba_npu_us;
        tel.mamba_cpu_us += mamba_cpu_us;
        tel.moe_route_us += moe_route_us;
        tel.moe_npu_us += moe_npu_us;
        tel.moe_cpu_us += moe_cpu_us;
        tel.attn_npu_us += attn_npu_us;
        tel.attn_cpu_us += attn_cpu_us;
        tel.lm_head_us += lm_head_us;
        tel.active_experts += (m as u64) * 23 * TOP_K as u64;
        for e in 0..N_EXPERTS {
            tel.expert_counts[e] += expert_counts[e];
        }
        Ok(logits)
    }

    pub fn decode_step(&mut self, state: &mut ModelState, token_id: u32) -> Res<Vec<f32>> {
        struct SpinGuard;
        impl Drop for SpinGuard {
            fn drop(&mut self) {
                set_decode_spin(false);
            }
        }
        set_decode_spin(true);
        let _spin_guard = SpinGuard;
        let t_total = Instant::now();
        if state.pos >= state.kv.max_ctx {
            return Err(format!("context overflow at {}", state.kv.max_ctx));
        }
        if token_id as usize >= VOCAB {
            return Err(format!("bad token id {token_id}"));
        }
        state.ensure_ctx(state.pos + 1);
        let pos = state.pos;
        let mut mamba_npu_us = 0.0f64;
        let mut mamba_cpu_us = 0.0f64;
        let mut moe_route_us = 0.0f64;
        let mut moe_npu_us = 0.0f64;
        let mut moe_cpu_us = 0.0f64;
        let mut attn_npu_us = 0.0f64;
        let mut attn_cpu_us = 0.0f64;
        let mut lm_head_us = 0.0f64;
        let mut expert_counts = [0u32; N_EXPERTS];

        let mut x = vec![0f32; HIDDEN];
        self.lookup_embedding(token_id, &mut x);

        let mut h_r = vec![0f32; HIDDEN];
        let mut proj_f32 = vec![0f32; MAMBA_IN_OUT];
        let up_tile_starts: Vec<usize> = self.ops.up_fused.tile_out_start.clone();
        let dn_tile_starts: Vec<usize> = self.ops.down_fused.tile_out_start.clone();
        let dn_tile_starts: [usize; TOP_K] = std::array::from_fn(|i| dn_tile_starts[i]);
        let shared_up_starts = {
            let mut v = [0usize; 6];
            let mut a = 0usize;
            for t in 0..6 {
                v[t] = a;
                a += UP_SHARED_ROWS[t];
            }
            v
        };

        for li in 0..N_LAYERS {
            let info = self.layers[li];
            match info.kind {
                Kind::Mamba => {
                    let m1 = if self.mamba_metas[info.idx].in_i4 {
                        &self.ops.mamba_in_m1_i4
                    } else {
                        &self.ops.mamba_in_m1
                    };
                    let tc = Instant::now();
                    let in_ptr = m1.op.input.cpu();
                    if self.layer_h64[li].mamba_in {
                        let mut hbuf = [0f32; HIDDEN];
                        rmsnorm_f32_to_f32(
                            &x,
                            &self.layer_norms[li],
                            EPS,
                            &mut hbuf,
                        );
                        unsafe {
                            fwht64_signed_f32_to_f16(
                                &hbuf,
                                self.sh(li),
                                bo_f16_mut(in_ptr, 0, HIDDEN),
                            );
                        }
                    } else {
                        unsafe {
                            rmsnorm_f32_to_f16(
                                &x,
                                &self.layer_norms[li],
                                EPS,
                                bo_f16_mut(in_ptr, 0, HIDDEN),
                            );
                        }
                    }
                    mamba_cpu_us += tc.elapsed().as_secs_f64() * 1e6;

                    let (d, tb) = self.mamba_patch(info.idx, false);
                    m1.patch(d, tb);
                    let ms = m1.op.exec_bo(&self.mamba_bos[self.mamba_metas[info.idx].bo_idx], TIMEOUT_MS)?;
                    mamba_npu_us += ms * 1000.0;
                    {
                        let out_ptr = m1.op.output.cpu();
                        let off = m1.op.output_off;
                        let out_buf = unsafe { bo_f16(out_ptr, off, MAMBA_IN_OUT) };
                        f16_to_f32_slice(out_buf, &mut proj_f32);
                    }

                    let tc = Instant::now();
                    let p = &self.mamba_host[info.idx];
                    let mp = MambaParams {
                        conv_w_soa: &p.conv_w_soa,
                        conv_bias: &p.conv_bias,
                        dt_bias: &p.dt_bias,
                        ssm_a: &p.ssm_a,
                        ssm_d: &p.ssm_d,
                        ssm_norm: &p.ssm_norm,
                    };
                    let (conv_state, ssm_state) = state.mamba_layer_mut(info.idx);
                    let out_in_ptr = self.ops.out_proj_m1.op.input.cpu();
                    let vnorm_slice = unsafe { bo_f16_mut(out_in_ptr, 0, MAMBA_INNER) };
                    mamba2_step(&proj_f32, conv_state, ssm_state, &mp, vnorm_slice);
                    mamba_cpu_us += tc.elapsed().as_secs_f64() * 1e6;

                    let (d, tb) = self.mamba_out_patch(info.idx, false);
                    self.ops.out_proj_m1.patch(d, tb);
                    let ms = self.ops.out_proj_m1.op.exec_bo(&self.mamba_bos[self.mamba_metas[info.idx].bo_idx], TIMEOUT_MS)?;
                    mamba_npu_us += ms * 1000.0;
                    let tc = Instant::now();
                    {
                        let ptr = self.ops.out_proj_m1.op.output.cpu();
                        let off = self.ops.out_proj_m1.op.output_off;
                        let out_buf = unsafe { bo_f16(ptr, off, HIDDEN) };
                        add_f16_slice(out_buf, &mut x);
                    }
                    mamba_cpu_us += tc.elapsed().as_secs_f64() * 1e6;
                }
                Kind::Attn => {
                    let tc = Instant::now();
                    let in_ptr = self.ops.attn_qkv_m1.op.input.cpu();
                    unsafe {
                        rmsnorm_f32_to_f16(
                            &x,
                            &self.layer_norms[li],
                            EPS,
                            bo_f16_mut(in_ptr, 0, HIDDEN),
                        );
                    }
                    attn_cpu_us += tc.elapsed().as_secs_f64() * 1e6;

                    let (d, tb) = self.attn_qkv_patch(info.idx, false);
                    self.ops.attn_qkv_m1.patch(d, tb);
                    let ms = self.ops.attn_qkv_m1.op.exec_bo(&self.attn_bo, TIMEOUT_MS)?;
                    attn_npu_us += ms * 1000.0;

                    let tc = Instant::now();
                    {
                        let qkv_ptr = self.ops.attn_qkv_m1.op.output.cpu();
                        let qkv_off = self.ops.attn_qkv_m1.op.output_off;
                        let out_ptr = self.ops.out_proj_m1.op.input.cpu();
                        let qkv_buf = unsafe { bo_f16(qkv_ptr, qkv_off, ATTN_QKV_N) };
                        let attn_buf = unsafe { bo_f16_mut(out_ptr, 0, 4096) };
                        gqa_nope_step(&mut state.kv, info.idx, pos, qkv_buf, attn_buf);
                    }
                    attn_cpu_us += tc.elapsed().as_secs_f64() * 1e6;

                    let (d, tb) = self.attn_out_patch(info.idx, false);
                    self.ops.out_proj_m1.patch(d, tb);
                    let ms = self.ops.out_proj_m1.op.exec_bo(&self.attn_bo, TIMEOUT_MS)?;
                    attn_npu_us += ms * 1000.0;
                    let tc = Instant::now();
                    {
                        let ptr = self.ops.out_proj_m1.op.output.cpu();
                        let off = self.ops.out_proj_m1.op.output_off;
                        let out_buf = unsafe { bo_f16(ptr, off, HIDDEN) };
                        add_f16_slice(out_buf, &mut x);
                    }
                    attn_cpu_us += tc.elapsed().as_secs_f64() * 1e6;
                }
                Kind::Moe => {
                    let tc = Instant::now();
                    {
                        let in_ptr = self.ops.up_fused.op.input.cpu();
                        let in_buf = unsafe { bo_f16_mut(in_ptr, 0, HIDDEN) };
                        rmsnorm_f32_to_f16(&x, &self.layer_norms[li], EPS, in_buf);
                        f16_to_f32_slice(in_buf, &mut h_r);
                    }
                    let tr = Instant::now();
                    let route = moe_route_f16(
                        &self.moe_host[info.idx].gate_w,
                        &self.moe_host[info.idx].exp_bias,
                        &h_r,
                    );
                    for k in 0..TOP_K {
                        expert_counts[route.idx[k] as usize] += 1;
                    }
                    moe_route_us += tr.elapsed().as_secs_f64() * 1e6;
                    if self.layer_h64[li].up_exps {
                        let mut th = [0u16; HIDDEN];
                        fwht64_signed_f32_to_f16(&h_r, self.sh(li), &mut th);
                        self.ops.up_fused.op.write_input_f16(&th);
                    }
                    moe_cpu_us += tc.elapsed().as_secs_f64() * 1e6;

                    self.patch_up_fused(info.idx, &route.idx);
                    let ms = self.ops.up_fused.op.exec_bo(&self.moe_bos[info.idx], TIMEOUT_MS)?;
                    moe_npu_us += ms * 1000.0;

                    let tc = Instant::now();
                    {
                        let up_ptr = self.ops.up_fused.op.output.cpu();
                        let up_off = self.ops.up_fused.op.output_off;
                        let up_out = unsafe { bo_f16(up_ptr, up_off, 14848) };
                        let din_ptr = self.ops.down_fused.op.input.cpu();
                        let din = unsafe {
                            bo_f16_mut(
                                din_ptr,
                                0,
                                TOP_K * EXPERT_INTER + SHARED_INTER,
                            )
                        };
                        let down_e_h64 = self.layer_h64[li].down_exps;
                        let down_s_h64 = self.layer_h64[li].down_shexp;
                        for t in 0..6 {
                            let to = up_tile_starts[t];
                            let dst_e = &mut din[t * EXPERT_INTER..(t + 1) * EXPERT_INTER];
                            relu2_f16_to_f16(&up_out[to..to + EXPERT_INTER], dst_e);
                            if down_e_h64 {
                                fwht64_signed_f16_inplace(dst_e, self.se(li));
                            }
                            let srow = UP_SHARED_ROWS[t];
                            let ss = shared_up_starts[t];
                            let dst_s = &mut din[TOP_K * EXPERT_INTER + ss
                                ..TOP_K * EXPERT_INTER + ss + srow];
                            relu2_f16_to_f16(
                                &up_out[to + EXPERT_INTER..to + EXPERT_INTER + srow],
                                dst_s,
                            );
                        }
                        if down_s_h64 {
                            fwht64_signed_f16_inplace(
                                &mut din[TOP_K * EXPERT_INTER..TOP_K * EXPERT_INTER + SHARED_INTER],
                                self.ss(li),
                            );
                        }
                    }
                    moe_cpu_us += tc.elapsed().as_secs_f64() * 1e6;

                    self.patch_down_fused(info.idx, &route.idx);
                    let ms = self.ops.down_fused.op.exec_bo(&self.moe_bos[info.idx], TIMEOUT_MS)?;
                    moe_npu_us += ms * 1000.0;

                    let tc = Instant::now();
                    {
                        let ptr = self.ops.down_fused.op.output.cpu();
                        let off = self.ops.down_fused.op.output_off;
                        let down_out = unsafe { bo_f16(ptr, off, 18816) };
                        moe_combine_tiled(
                            down_out,
                            &dn_tile_starts,
                            &route.weights,
                            &mut x,
                        );
                    }
                    moe_cpu_us += tc.elapsed().as_secs_f64() * 1e6;
                }
            }
        }

        // Final norm + lm_head.
        {
            let in_ptr = self.ops.lm_ops[0].input.cpu();
            if self.lm_h64 {
                let mut hbuf = [0f32; HIDDEN];
                rmsnorm_f32_to_f32(&x, &self.output_norm, EPS, &mut hbuf);
                unsafe {
                    fwht64_signed_f32_to_f16(
                        &hbuf,
                        &self.sign_lm,
                        bo_f16_mut(in_ptr, 0, HIDDEN),
                    );
                }
            } else {
                unsafe {
                    rmsnorm_f32_to_f16(
                        &x,
                        &self.output_norm,
                        EPS,
                        bo_f16_mut(in_ptr, 0, HIDDEN),
                    );
                }
            }
        }
        let ms = self.ops.lm_batch.exec_bo(&self.dev, &self.lmhead_bo, TIMEOUT_MS)?;
        lm_head_us += ms * 1000.0;
        let mut logits = vec![0f32; VOCAB];
        {
            let ptr = self.ops.lm_ops[0].output.cpu();
            let off = self.ops.lm_ops[0].output_off;
            let lbuf = unsafe { bo_f16(ptr, off, VOCAB) };
            f16_to_f32_slice(lbuf, &mut logits);
        }

        state.tokens.push(token_id);
        state.pos += 1;

        let total_us = t_total.elapsed().as_secs_f64() * 1e6;
        let tel = &mut self.telemetry;
        tel.mamba_npu_us += mamba_npu_us;
        tel.mamba_cpu_us += mamba_cpu_us;
        tel.moe_route_us += moe_route_us;
        tel.moe_npu_us += moe_npu_us;
        tel.moe_cpu_us += moe_cpu_us;
        tel.attn_npu_us += attn_npu_us;
        tel.attn_cpu_us += attn_cpu_us;
        tel.lm_head_us += lm_head_us;
        tel.active_experts += 23 * TOP_K as u64;
        for e in 0..N_EXPERTS {
            tel.expert_counts[e] += expert_counts[e];
        }
        self.finish_telemetry(total_us, true);
        Ok(logits)
    }

    pub fn prefill(
        &mut self,
        state: &mut ModelState,
        token_ids: &[u32],
    ) -> Res<Vec<f32>> {
        self.prefill_with_progress(state, token_ids, |_, _| true)
    }

    /// Chunked prefill with automatic multi-point Mamba-2 checkpoints:
    /// system-prompt boundary (first `<|im_end|>` + 1 when >= 128 tokens),
    /// periodic 2048-token stride checkpoints, and the prompt-end logits.
    pub fn prefill_with_checkpoints<F, G>(
        &mut self,
        state: &mut ModelState,
        token_ids: &[u32],
        mut progress: F,
        mut on_checkpoint: G,
    ) -> Res<Vec<f32>>
    where
        F: FnMut(usize, usize) -> bool,
        G: FnMut(usize, &ModelState),
    {
        if token_ids.is_empty() {
            return Err("empty prompt".to_string());
        }
        let base = state.pos;
        let end = base + token_ids.len();
        let targets: Vec<usize> = {
            let mut full = Vec::with_capacity(end);
            full.extend_from_slice(&state.tokens);
            full.extend_from_slice(token_ids);
            crate::state::checkpoint_targets(&full, base, end)
        };
        let total_tokens = token_ids.len();
        let mut last_logits = Vec::new();
        let mut cursor = base;
        for &t in targets.iter().chain(std::iter::once(&end)) {
            if t <= cursor {
                continue;
            }
            let seg = &token_ids[cursor - base..t - base];
            let seg_base = cursor - base;
            let logits = self.prefill_segment_with_progress(
                state,
                seg,
                |d, _tot| progress(seg_base + d, total_tokens),
            )?;
            last_logits = logits;
            cursor = t;
            if t < end {
                on_checkpoint(t, state);
            }
        }
        Ok(last_logits)
    }

    /// Chunked prefill with a progress callback `(done_tokens, total_tokens) -> keep_going`.
    /// Returning `false` aborts with `"cancelled"`.
    pub fn prefill_with_progress<F: FnMut(usize, usize) -> bool>(
        &mut self,
        state: &mut ModelState,
        token_ids: &[u32],
        progress: F,
    ) -> Res<Vec<f32>> {
        self.prefill_with_checkpoints(state, token_ids, progress, |_, _| {})
    }

    /// Wave 6 `xkv-bridge` helper: stage a dense KG weight matrix once and
    /// run `M` rows in Y-buffer-sized chunks.
    #[allow(clippy::too_many_arguments)]
    fn igpu_gemm_chunked(
        &mut self,
        is_i4: bool,
        x: &[u16],
        w: *const u8,
        scales_kg: *const u8,
        m: usize,
        k: usize,
        n: usize,
        m_chunk: usize,
        out: &mut [f32],
    ) -> Res<()> {
        assert!(x.len() >= m * k);
        assert!(out.len() >= m * n);
        let g = self
            .igpu
            .as_mut()
            .ok_or_else(|| "xkv-bridge igpu not initialized".to_string())?;
        g.gemm_chunked(
            is_i4,
            x.as_ptr(),
            w,
            scales_kg,
            false,
            m,
            k,
            n,
            m_chunk,
            out.as_mut_ptr(),
        )
        .map_err(|e| format!("xkv-bridge igpu gemm m={m} k={k} n={n}: {e}"))
    }

    /// Wave 6 `xkv-bridge`: Arc 140V iGPU cooperative-matrix prefill.
    ///
    /// Layer-major over each checkpoint segment (<= 2048 tokens): each active
    /// KG tensor is staged once per layer from the already-resident NPU weight
    /// BO host mmap into the fixed 81 MiB reusable UMA buffer set (zero 15.8 GiB
    /// weight duplication, `swap_bytes == 0`) and all dense projections
    /// (`Mamba in_proj/out_proj`, `Attn QKV/O`, shared expert up/down, batched
    /// routed MoE experts, `lm_head`) run on Vulkan `VK_KHR_cooperative_matrix`.
    /// The CPU runs the exact same Mamba-2 scan, MoE router/relu2/H64-FWHT/
    /// combine, and tiled Flash-GQA INT8 attention, updating the same
    /// `ModelState` in RAM.
    fn prefill_segment_igpu<F: FnMut(usize, usize) -> bool>(
        &mut self,
        state: &mut ModelState,
        token_ids: &[u32],
        mut progress: F,
    ) -> Res<Vec<f32>> {
        if token_ids.len() > 2048 {
            return Err("xkv-bridge segment exceeds 2048 tokens".to_string());
        }
        let m = token_ids.len();
        assert!(m >= 32);
        let t_total = Instant::now();
        let mut mamba_npu_us = 0.0f64;
        let mut mamba_cpu_us = 0.0f64;
        let mut moe_route_us = 0.0f64;
        let mut moe_npu_us = 0.0f64;
        let mut moe_cpu_us = 0.0f64;
        let mut attn_npu_us = 0.0f64;
        let mut attn_cpu_us = 0.0f64;
        let mut lm_head_us = 0.0f64;
        let mut expert_counts = [0u32; N_EXPERTS];
        let total_tokens = token_ids.len();
        let pos_start = state.pos;
        if pos_start + m > state.kv.max_ctx {
            return Err(format!(
                "context overflow prefill {} + {} > {}",
                pos_start, m, state.kv.max_ctx
            ));
        }
        state.ensure_ctx(pos_start + m);

        // Cross-token activations for this checkpoint segment.
        let mut x_all = vec![0f32; m * HIDDEN];
        for j in 0..m {
            self.lookup_embedding(token_ids[j], &mut x_all[j * HIDDEN..(j + 1) * HIDDEN]);
        }
        let mut hidden_full = vec![0u16; m * HIDDEN];
        let mut hidden_h64 = vec![0u16; m * HIDDEN];
        let mut hidden_f32 = vec![0f32; m * HIDDEN];
        let mut routed_sums = vec![0f32; m * HIDDEN];
        let work_len = (m * MAMBA_IN_OUT)
            .max(m * ATTN_QKV_N)
            .max(m * SHARED_INTER)
            .max(crate::igpu::Y_BUF_BYTES / 4);
        let mut work_f32 = vec![0f32; work_len];
        let mut round_tmp = vec![0u16; 1 << 20];
        let mut f16_tmp = vec![0u16; (m * HIDDEN).max(crate::igpu::X_BUF_BYTES / 2)];
        let mut vnorm_buf = vec![0u16; m * MAMBA_INNER];
        let mut qkv_buf = vec![0u16; m * ATTN_QKV_N];
        let mut attn_buf = vec![0u16; m * 4096];
        let mut shared_up_buf = vec![0u16; m * SHARED_INTER];
        let mut shared_dn_buf = vec![0u16; m * HIDDEN];
        let moe_x_len = (TOP_K * m * HIDDEN)
            .min(crate::igpu::X_BUF_BYTES / 2)
            .max(1);
        let mut moe_x = vec![0u16; moe_x_len];
        let moe_dn_len = (TOP_K * m * EXPERT_INTER)
            .min(crate::igpu::X_BUF_BYTES / 2)
            .max(1);
        let mut moe_dn_in = vec![0u16; moe_dn_len];
        let mut moe_jobs: Vec<crate::igpu::IgpuJob> = Vec::with_capacity(13);
        let mut moe_ranges: Vec<(usize, usize, usize)> = Vec::with_capacity(13);

        for li in 0..N_LAYERS {
            let info = self.layers[li];
            match info.kind {
                Kind::Mamba => {
                    let tc = Instant::now();
                    let signs_ptr = if self.layer_h64[li].mamba_in {
                        self.sh(li).as_ptr() as usize
                    } else {
                        0
                    };
                    par_rows_rmsnorm(
                        x_all.as_ptr() as usize,
                        self.layer_norms[li].as_ptr() as usize,
                        hidden_full.as_mut_ptr() as usize,
                        signs_ptr,
                        m,
                    );
                    mamba_cpu_us += tc.elapsed().as_secs_f64() * 1e6;

                    let mt = self.mamba_metas[info.idx];
                    let in_w = bo_ptr_at(&self.mamba_bos[mt.bo_idx], mt.in_data);
                    let in_sc = bo_ptr_at(&self.mamba_bos[mt.bo_idx], mt.in_tab_m16);
                    let tg = Instant::now();
                    self.igpu_gemm_chunked(
                        mt.in_i4,
                        &hidden_full[..m * HIDDEN],
                        in_w,
                        in_sc,
                        m,
                        HIDDEN,
                        MAMBA_IN_OUT,
                        512,
                        &mut work_f32[..m * MAMBA_IN_OUT],
                    )?;
                    mamba_npu_us += tg.elapsed().as_secs_f64() * 1e6;

                    let tc = Instant::now();
                    round_f32_via_f16_inplace(
                        &mut work_f32[..m * MAMBA_IN_OUT],
                        &mut round_tmp,
                    );
                    let p = &self.mamba_host[info.idx];
                    let mp = MambaParams {
                        conv_w_soa: &p.conv_w_soa,
                        conv_bias: &p.conv_bias,
                        dt_bias: &p.dt_bias,
                        ssm_a: &p.ssm_a,
                        ssm_d: &p.ssm_d,
                        ssm_norm: &p.ssm_norm,
                    };
                    let (conv_state, ssm_state) = state.mamba_layer_mut(info.idx);
                    for sub in (0..m).step_by(PREFILL_M) {
                        let mm = (m - sub).min(PREFILL_M);
                        mamba2_chunk(
                            &work_f32[sub * MAMBA_IN_OUT..(sub + mm) * MAMBA_IN_OUT],
                            mm,
                            conv_state,
                            ssm_state,
                            &mp,
                            &mut vnorm_buf[sub * MAMBA_INNER..(sub + mm) * MAMBA_INNER],
                        );
                    }
                    mamba_cpu_us += tc.elapsed().as_secs_f64() * 1e6;

                    let out_w = bo_ptr_at(&self.mamba_bos[mt.bo_idx], mt.out_data);
                    let out_sc = bo_ptr_at(&self.mamba_bos[mt.bo_idx], mt.out_tab_m16);
                    let tg = Instant::now();
                    self.igpu_gemm_chunked(
                        false,
                        &vnorm_buf[..m * MAMBA_INNER],
                        out_w,
                        out_sc,
                        m,
                        MAMBA_INNER,
                        HIDDEN,
                        m,
                        &mut work_f32[..m * HIDDEN],
                    )?;
                    mamba_npu_us += tg.elapsed().as_secs_f64() * 1e6;
                    let tc = Instant::now();
                    f32_to_f16_slice(&work_f32[..m * HIDDEN], &mut f16_tmp[..m * HIDDEN]);
                    par_add_f16_rows(
                        f16_tmp.as_ptr() as usize,
                        x_all.as_mut_ptr() as usize,
                        m,
                    );
                    mamba_cpu_us += tc.elapsed().as_secs_f64() * 1e6;
                }
                Kind::Attn => {
                    let tc = Instant::now();
                    par_rows_rmsnorm(
                        x_all.as_ptr() as usize,
                        self.layer_norms[li].as_ptr() as usize,
                        hidden_full.as_mut_ptr() as usize,
                        0,
                        m,
                    );
                    attn_cpu_us += tc.elapsed().as_secs_f64() * 1e6;
                    let mt = self.attn_metas[info.idx];
                    let qkv_w = bo_ptr_at(&self.attn_bo, mt.qkv_data);
                    let qkv_sc = bo_ptr_at(&self.attn_bo, mt.qkv_tab_m16);
                    let tg = Instant::now();
                    self.igpu_gemm_chunked(
                        false,
                        &hidden_full[..m * HIDDEN],
                        qkv_w,
                        qkv_sc,
                        m,
                        HIDDEN,
                        ATTN_QKV_N,
                        1024,
                        &mut work_f32[..m * ATTN_QKV_N],
                    )?;
                    attn_npu_us += tg.elapsed().as_secs_f64() * 1e6;
                    let tc = Instant::now();
                    f32_to_f16_slice(
                        &work_f32[..m * ATTN_QKV_N],
                        &mut qkv_buf[..m * ATTN_QKV_N],
                    );
                    for sub in (0..m).step_by(PREFILL_M) {
                        let mm = (m - sub).min(PREFILL_M);
                        gqa_nope_prefill_chunk(
                            &mut state.kv,
                            info.idx,
                            pos_start + sub,
                            &qkv_buf[sub * ATTN_QKV_N..(sub + mm) * ATTN_QKV_N],
                            mm,
                            &mut attn_buf[sub * 4096..(sub + mm) * 4096],
                        );
                    }
                    attn_cpu_us += tc.elapsed().as_secs_f64() * 1e6;
                    let out_w = bo_ptr_at(&self.attn_bo, mt.out_data);
                    let out_sc = bo_ptr_at(&self.attn_bo, mt.out_tab_m16);
                    let tg = Instant::now();
                    self.igpu_gemm_chunked(
                        false,
                        &attn_buf[..m * 4096],
                        out_w,
                        out_sc,
                        m,
                        4096,
                        HIDDEN,
                        m,
                        &mut work_f32[..m * HIDDEN],
                    )?;
                    attn_npu_us += tg.elapsed().as_secs_f64() * 1e6;
                    let tc = Instant::now();
                    f32_to_f16_slice(&work_f32[..m * HIDDEN], &mut f16_tmp[..m * HIDDEN]);
                    par_add_f16_rows(
                        f16_tmp.as_ptr() as usize,
                        x_all.as_mut_ptr() as usize,
                        m,
                    );
                    attn_cpu_us += tc.elapsed().as_secs_f64() * 1e6;
                }
                Kind::Moe => {
                    let tc = Instant::now();
                    let up_h64 = self.layer_h64[li].up_exps;
                    par_rows_rmsnorm(
                        x_all.as_ptr() as usize,
                        self.layer_norms[li].as_ptr() as usize,
                        hidden_full.as_mut_ptr() as usize,
                        0,
                        m,
                    );
                    if up_h64 {
                        hidden_h64[..m * HIDDEN].copy_from_slice(&hidden_full[..m * HIDDEN]);
                        par_fwht64_rows(
                            hidden_h64.as_mut_ptr() as usize,
                            self.sh(li).as_ptr() as usize,
                            m,
                            HIDDEN,
                        );
                    }
                    f16_to_f32_slice(
                        &hidden_full[..m * HIDDEN],
                        &mut hidden_f32[..m * HIDDEN],
                    );
                    moe_cpu_us += tc.elapsed().as_secs_f64() * 1e6;

                    let tr = Instant::now();
                    let routes = moe_route_batch_f16(
                        &self.moe_host[info.idx].gate_w,
                        &self.moe_host[info.idx].exp_bias,
                        &hidden_f32[..m * HIDDEN],
                        m,
                    );
                    moe_route_us += tr.elapsed().as_secs_f64() * 1e6;

                    let tc = Instant::now();
                    let mut counts = [0usize; N_EXPERTS];
                    for j in 0..m {
                        for k in 0..TOP_K {
                            counts[routes[j].idx[k] as usize] += 1;
                        }
                    }
                    for e in 0..N_EXPERTS {
                        expert_counts[e] += counts[e] as u32;
                    }
                    let mut offs = [0usize; N_EXPERTS + 1];
                    for e in 0..N_EXPERTS {
                        offs[e + 1] = offs[e] + counts[e];
                    }
                    let total_assign = offs[N_EXPERTS];
                    let mut fill = offs;
                    let mut assign_tok = vec![0usize; total_assign];
                    let mut assign_w = vec![0f32; total_assign];
                    for j in 0..m {
                        for k in 0..TOP_K {
                            let e = routes[j].idx[k] as usize;
                            let pos = fill[e];
                            fill[e] += 1;
                            assign_tok[pos] = j;
                            assign_w[pos] = routes[j].weights[k];
                        }
                    }
                    drop(routes);
                    routed_sums[..m * HIDDEN].fill(0.0);
                    let mut active: Vec<usize> =
                        (0..N_EXPERTS).filter(|&e| counts[e] > 0).collect();
                    active.sort_by_key(|&e| {
                        let rem = counts[e];
                        let bi = if rem >= 64 {
                            N_BUCKETS - 1
                        } else {
                            EXP_BUCKETS
                                .iter()
                                .position(|&v| v >= rem)
                                .unwrap_or(N_BUCKETS - 1)
                        };
                        (bi, e)
                    });
                    moe_cpu_us += tc.elapsed().as_secs_f64() * 1e6;

                    let mt = self.moe_metas[info.idx];
                    let base = self.moe_bos[info.idx].cpu();
                    let down_h64 = self.layer_h64[li].down_exps;
                    let stride_up = mt.up_expert_stride;
                    let stride_dn = mt.down_expert_stride;
                    let mut cursor = 0usize;
                    while cursor < active.len() {
                        // Pack consecutive experts that fit both the up and
                        // down batch limits of W/X/Y UMA + descriptor sets.
                        let mut end = cursor;
                        let (mut w_up, mut w_dn) = (0usize, 0usize);
                        let (mut xup, mut yup, mut xdn, mut ydn) = (0usize, 0usize, 0usize, 0usize);
                        while end < active.len() && end - cursor < 24 {
                            let e = active[end];
                            let cnt = counts[e];
                            let mp = ((cnt + 63) / 64) * 64;
                            let nw_up = EXPERT_INTER * 1344;
                            let nw_dn = HIDDEN * 928;
                            let nxu = mp * HIDDEN * 2;
                            let nyu = mp * EXPERT_INTER * 4;
                            let nxd = mp * EXPERT_INTER * 2;
                            let nyd = mp * HIDDEN * 4;
                            let slack = (end - cursor + 2) * 256 + 4096;
                            if end > cursor
                                && (w_up + nw_up + slack > crate::igpu::W_BUF_BYTES
                                    || w_dn + nw_dn + slack > crate::igpu::W_BUF_BYTES
                                    || xup + nxu + slack > crate::igpu::X_BUF_BYTES
                                    || yup + nyu + slack > crate::igpu::Y_BUF_BYTES
                                    || xdn + nxd + slack > crate::igpu::X_BUF_BYTES
                                    || ydn + nyd + slack > crate::igpu::Y_BUF_BYTES)
                            {
                                break;
                            }
                            w_up += nw_up;
                            w_dn += nw_dn;
                            xup += nxu;
                            yup += nyu;
                            xdn += nxd;
                            ydn += nyd;
                            end += 1;
                        }
                        if end == cursor {
                            end = cursor + 1;
                        }
                        let group = &active[cursor..end];
                        cursor = end;

                        // --- Routed up_proj batch (one queue submit) ---
                        moe_jobs.clear();
                        moe_ranges.clear();
                        let mut row_off = 0usize;
                        let mut out_off = 0usize;
                        for &e in group {
                            let cnt = counts[e];
                            let astart = offs[e];
                            let x_start = row_off;
                            for r in 0..cnt {
                                let tok = assign_tok[astart + r];
                                let src = if up_h64 {
                                    &hidden_h64[tok * HIDDEN..(tok + 1) * HIDDEN]
                                } else {
                                    &hidden_full[tok * HIDDEN..(tok + 1) * HIDDEN]
                                };
                                moe_x[x_start + r * HIDDEN..x_start + (r + 1) * HIDDEN]
                                    .copy_from_slice(src);
                            }
                            moe_jobs.push(crate::igpu::IgpuJob {
                                is_i4: true,
                                x: unsafe { moe_x.as_ptr().add(x_start) },
                                w: unsafe {
                                    base.add(mt.up_routed_data + e * stride_up) as *const u8
                                },
                                scales: unsafe {
                                    base.add(mt.up_exp_table + e * EXPERT_INTER * 16)
                                        as *const u8
                                },
                                scales_f32: false,
                                m: cnt,
                                k: HIDDEN,
                                n: EXPERT_INTER,
                                out_off,
                            });
                            moe_ranges.push((e, astart, cnt));
                            row_off += cnt * HIDDEN;
                            out_off += cnt * EXPERT_INTER;
                        }
                        let tg = Instant::now();
                        {
                            let g = self.igpu.as_mut().unwrap();
                            g.run_batch(&moe_jobs, &mut work_f32[..out_off])
                                .map_err(|e| format!("xkv-bridge moe up: {e}"))?;
                        }
                        moe_npu_us += tg.elapsed().as_secs_f64() * 1e6;

                        // CPU relu² (+H64 FWHT) -> f16 down inputs.
                        let tc = Instant::now();
                        f32_to_f16_slice(
                            &work_f32[..out_off],
                            &mut moe_dn_in[..out_off],
                        );
                        relu2_f16_inplace(&mut moe_dn_in[..out_off]);
                        if down_h64 {
                            par_fwht64_rows(
                                moe_dn_in.as_mut_ptr() as usize,
                                self.se(li).as_ptr() as usize,
                                out_off / EXPERT_INTER,
                                EXPERT_INTER,
                            );
                        }
                        moe_cpu_us += tc.elapsed().as_secs_f64() * 1e6;

                        // --- Routed down_proj batch (one queue submit) ---
                        moe_jobs.clear();
                        let mut dn_row = 0usize;
                        let mut out_dn = 0usize;
                        for &(e, _astart, cnt) in &moe_ranges {
                            moe_jobs.push(crate::igpu::IgpuJob {
                                is_i4: true,
                                x: unsafe { moe_dn_in.as_ptr().add(dn_row) },
                                w: unsafe {
                                    base.add(mt.down_routed_data + e * stride_dn)
                                        as *const u8
                                },
                                scales: unsafe {
                                    base.add(mt.down_exp_table + e * 2688 * 16)
                                        as *const u8
                                },
                                scales_f32: false,
                                m: cnt,
                                k: EXPERT_INTER,
                                n: HIDDEN,
                                out_off: out_dn,
                            });
                            dn_row += cnt * EXPERT_INTER;
                            out_dn += cnt * HIDDEN;
                        }
                        let tg = Instant::now();
                        {
                            let g = self.igpu.as_mut().unwrap();
                            g.run_batch(&moe_jobs, &mut work_f32[..out_dn])
                                .map_err(|e| format!("xkv-bridge moe down: {e}"))?;
                        }
                        moe_npu_us += tg.elapsed().as_secs_f64() * 1e6;
                        let tc = Instant::now();
                        f32_to_f16_slice(&work_f32[..out_dn], &mut f16_tmp[..out_dn]);
                        let mut down_pos = 0usize;
                        for &(_e, astart, cnt) in &moe_ranges {
                            for r in 0..cnt {
                                let tok = assign_tok[astart + r];
                                axpy_f16_row(
                                    &mut routed_sums[tok * HIDDEN..(tok + 1) * HIDDEN],
                                    &f16_tmp[down_pos + r * HIDDEN..down_pos + (r + 1) * HIDDEN],
                                    assign_w[astart + r],
                                );
                            }
                            down_pos += cnt * HIDDEN;
                        }
                        moe_cpu_us += tc.elapsed().as_secs_f64() * 1e6;
                    }

                    // --- Shared expert up/down ---
                    let shared_i4 = self.moe_shared_i4[info.idx];
                    let sh_in: &[u16] = if self.layer_h64[li].up_shexp {
                        &hidden_h64[..m * HIDDEN]
                    } else {
                        &hidden_full[..m * HIDDEN]
                    };
                    let su_w = bo_ptr_at(&self.moe_bos[info.idx], mt.shared_up_data);
                    let su_sc = bo_ptr_at(&self.moe_bos[info.idx], mt.shared_up_tab_m16);
                    let tg = Instant::now();
                    self.igpu_gemm_chunked(
                        shared_i4,
                        sh_in,
                        su_w,
                        su_sc,
                        m,
                        HIDDEN,
                        SHARED_INTER,
                        m,
                        &mut work_f32[..m * SHARED_INTER],
                    )?;
                    moe_npu_us += tg.elapsed().as_secs_f64() * 1e6;
                    let tc = Instant::now();
                    f32_to_f16_slice(
                        &work_f32[..m * SHARED_INTER],
                        &mut shared_up_buf[..m * SHARED_INTER],
                    );
                    relu2_f16_inplace(&mut shared_up_buf[..m * SHARED_INTER]);
                    if self.layer_h64[li].down_shexp {
                        par_fwht64_rows(
                            shared_up_buf.as_mut_ptr() as usize,
                            self.ss(li).as_ptr() as usize,
                            m,
                            SHARED_INTER,
                        );
                    }
                    moe_cpu_us += tc.elapsed().as_secs_f64() * 1e6;
                    let sd_w = bo_ptr_at(&self.moe_bos[info.idx], mt.shared_down_data);
                    let sd_sc = bo_ptr_at(&self.moe_bos[info.idx], mt.shared_down_tab_m16);
                    let tg = Instant::now();
                    self.igpu_gemm_chunked(
                        shared_i4,
                        &shared_up_buf[..m * SHARED_INTER],
                        sd_w,
                        sd_sc,
                        m,
                        SHARED_INTER,
                        HIDDEN,
                        m,
                        &mut work_f32[..m * HIDDEN],
                    )?;
                    moe_npu_us += tg.elapsed().as_secs_f64() * 1e6;
                    let tc = Instant::now();
                    f32_to_f16_slice(
                        &work_f32[..m * HIDDEN],
                        &mut shared_dn_buf[..m * HIDDEN],
                    );
                    for j in 0..m {
                        moe_finish_shared(
                            &mut routed_sums[j * HIDDEN..(j + 1) * HIDDEN],
                            &shared_dn_buf[j * HIDDEN..(j + 1) * HIDDEN],
                            &mut x_all[j * HIDDEN..(j + 1) * HIDDEN],
                        );
                    }
                    moe_cpu_us += tc.elapsed().as_secs_f64() * 1e6;
                }
            }
        }

        state.pos += m;
        state.tokens.extend_from_slice(token_ids);
        if !progress(total_tokens, total_tokens) {
            return Err("cancelled".to_string());
        }

        // Final norm + chunked lm_head on the last token of the segment.
        let tc = Instant::now();
        let last = &x_all[(m - 1) * HIDDEN..m * HIDDEN];
        let mut h_f16 = vec![0u16; HIDDEN];
        rmsnorm_f32_to_f16(last, &self.output_norm, EPS, &mut h_f16);
        if self.lm_h64 {
            fwht64_signed_f16_inplace(&mut h_f16, &self.sign_lm);
        }
        moe_cpu_us += tc.elapsed().as_secs_f64() * 1e6;
        let row_b = if self.lm_i4 {
            crate::kg::kg_set_stride(HIDDEN)
        } else {
            crate::kg::align_up(HIDDEN, 16)
        };
        let chunk_rows = if self.lm_i4 { 24576 } else { 12288 };
        let lm_cpu = self.lmhead_bo.cpu();
        let data_off = self.lm_meta.data;
        let tab_off = self.lm_meta.table;
        let mut logits_f32 = vec![0f32; VOCAB];
        let mut chunk_out = vec![0f32; chunk_rows];
        let tg = Instant::now();
        let mut start = 0usize;
        while start < VOCAB {
            let n = (VOCAB - start).min(chunk_rows);
            let job = crate::igpu::IgpuJob {
                is_i4: self.lm_i4,
                x: h_f16.as_ptr(),
                w: unsafe { lm_cpu.add(data_off + start * row_b) as *const u8 },
                scales: unsafe { lm_cpu.add(tab_off + start * 16) as *const u8 },
                scales_f32: false,
                m: 1,
                k: HIDDEN,
                n,
                out_off: 0,
            };
            {
                let g = self.igpu.as_mut().unwrap();
                g.run_batch(&[job], &mut chunk_out[..n])
                    .map_err(|e| format!("xkv-bridge lm_head: {e}"))?;
            }
            logits_f32[start..start + n].copy_from_slice(&chunk_out[..n]);
            start += n;
        }
        lm_head_us += tg.elapsed().as_secs_f64() * 1e6;
        let mut bits = vec![0u16; VOCAB];
        f32_to_f16_slice(&logits_f32, &mut bits);
        let mut logits = vec![0f32; VOCAB];
        f16_to_f32_slice(&bits, &mut logits);

        let total_us = t_total.elapsed().as_secs_f64() * 1e6;
        let tel = &mut self.telemetry;
        tel.mamba_npu_us += mamba_npu_us;
        tel.mamba_cpu_us += mamba_cpu_us;
        tel.moe_route_us += moe_route_us;
        tel.moe_npu_us += moe_npu_us;
        tel.moe_cpu_us += moe_cpu_us;
        tel.attn_npu_us += attn_npu_us;
        tel.attn_cpu_us += attn_cpu_us;
        tel.lm_head_us += lm_head_us;
        for e in 0..N_EXPERTS {
            tel.expert_counts[e] += expert_counts[e];
        }
        tel.prefill_tok_s = if total_us > 0.0 {
            total_tokens as f64 * 1e6 / total_us
        } else {
            0.0
        };
        self.finish_telemetry(total_us, false);
        Ok(logits)
    }

    fn prefill_segment_with_progress<F: FnMut(usize, usize) -> bool>(
        &mut self,
        state: &mut ModelState,
        token_ids: &[u32],
        mut progress: F,
    ) -> Res<Vec<f32>> {
        if token_ids.is_empty() {
            return Err("empty prompt".to_string());
        }
        if token_ids.len() < 8 {
            let mut logits = Vec::new();
            let total = token_ids.len();
            for (i, &t) in token_ids.iter().enumerate() {
                if !progress(i + 1, total) {
                    return Err("cancelled".to_string());
                }
                logits = self.decode_step(state, t)?;
            }
            return Ok(logits);
        }
        let use_igpu = self.prefill_backend != crate::igpu::PrefillBackend::Npu
            && token_ids.len() >= 32
            && token_ids.len() <= 2048
            && self.ensure_igpu();
        if use_igpu {
            self.active_prefill_backend = "igpu";
            return self.prefill_segment_igpu(state, token_ids, progress);
        }
        self.active_prefill_backend = "npu";
        let t_total = Instant::now();
        let mut mamba_npu_us = 0.0f64;
        let mut mamba_cpu_us = 0.0f64;
        let mut moe_route_us = 0.0f64;
        let mut moe_npu_us = 0.0f64;
        let mut moe_cpu_us = 0.0f64;
        let mut attn_npu_us = 0.0f64;
        let mut attn_cpu_us = 0.0f64;
        let mut lm_head_us = 0.0f64;
        let mut expert_counts = [0u32; N_EXPERTS];
        let mut last_logits = Vec::new();
        let total_tokens = token_ids.len();
        let n_windows = (total_tokens + PREFILL_W - 1) / PREFILL_W;

        let mut mamba_proj_pad = vec![0u16; PREFILL_M * MAMBA_IN_OUT];
        let mut mamba_proj_f32 = vec![0f32; PREFILL_M * MAMBA_IN_OUT];
        let mut vnorm_pad = vec![0u16; PREFILL_M * MAMBA_INNER];
        let mut out_bits = vec![0u16; PREFILL_M * HIDDEN];
        let mut qkv_pad = vec![0u16; PREFILL_M * ATTN_QKV_N];
        let mut attn_pad = vec![0u16; PREFILL_M * 4096];
        let mut hidden_pad = vec![0u16; PREFILL_M * HIDDEN];
        let mut hidden_full = vec![0u16; PREFILL_W * HIDDEN];
        let mut hidden_h64 = vec![0u16; PREFILL_W * HIDDEN];
        let mut hidden_f32_full = vec![0f32; PREFILL_W * HIDDEN];
        let mut routed_sums = vec![0f32; PREFILL_W * HIDDEN];
        let mut add_tmp = vec![0f32; HIDDEN];
        let mut shared_in_pad = vec![0u16; 128 * HIDDEN];
        let mut shared_up_pad = vec![0u16; 128 * SHARED_INTER];
        let mut shared_down_pad = vec![0u16; 128 * HIDDEN];

        for (win_i, window) in token_ids.chunks(PREFILL_W).enumerate() {
            let m = window.len();
            let pos_start = state.pos;
            if pos_start + m > state.kv.max_ctx {
                return Err(format!(
                    "context overflow prefill {} + {} > {}",
                    pos_start,
                    m,
                    state.kv.max_ctx
                ));
            }
            state.ensure_ctx(pos_start + m);
            let mut x_chunk = vec![0f32; m * HIDDEN];
            for j in 0..m {
                self.lookup_embedding(
                    window[j],
                    &mut x_chunk[j * HIDDEN..(j + 1) * HIDDEN],
                );
            }

            for li in 0..N_LAYERS {
                let info = self.layers[li];
                match info.kind {
                    Kind::Mamba => {
                        let m16 = if self.mamba_metas[info.idx].in_i4 {
                            &self.ops.mamba_in_m16_i4
                        } else {
                            &self.ops.mamba_in_m16
                        };
                        let m16_h64 = self.layer_h64[li].mamba_in;
                        for sub in (0..m).step_by(PREFILL_M) {
                            let mm = (m - sub).min(PREFILL_M);
                            let ts = Instant::now();
                            for j in 0..mm {
                                rmsnorm_f32_to_f16(
                                    &x_chunk[(sub + j) * HIDDEN..(sub + j + 1) * HIDDEN],
                                    &self.layer_norms[li],
                                    EPS,
                                    &mut hidden_pad[j * HIDDEN..(j + 1) * HIDDEN],
                                );
                            }
                            if m16_h64 {
                                for j in 0..mm {
                                    fwht64_signed_f16_inplace(
                                        &mut hidden_pad[j * HIDDEN..(j + 1) * HIDDEN],
                                        self.sh(li),
                                    );
                                }
                            }
                            mamba_cpu_us += ts.elapsed().as_secs_f64() * 1e6;

                            let (d, tb) = self.mamba_patch(info.idx, true);
                            m16.patch(d, tb);
                            m16.op.write_input_f16(&hidden_pad);
                            let ms = m16.op.exec_bo(
                                &self.mamba_bos[self.mamba_metas[info.idx].bo_idx],
                                TIMEOUT_MS,
                            ).map_err(|e| format!("prefill mamba_in li={li} mm={mm}: {e}"))?;
                            mamba_npu_us += ms * 1000.0;
                            unsafe {
                                let src = m16.op.output.cpu().add(m16.op.output_off)
                                    as *const u16;
                                std::ptr::copy_nonoverlapping(
                                    src,
                                    mamba_proj_pad.as_mut_ptr(),
                                    mm * MAMBA_IN_OUT,
                                );
                            }

                            let ts = Instant::now();
                            let p = &self.mamba_host[info.idx];
                            let mp = MambaParams {
                                conv_w_soa: &p.conv_w_soa,
                                conv_bias: &p.conv_bias,
                                dt_bias: &p.dt_bias,
                                ssm_a: &p.ssm_a,
                                ssm_d: &p.ssm_d,
                                ssm_norm: &p.ssm_norm,
                            };
                            let need = mm * MAMBA_IN_OUT;
                            f16_to_f32_slice(
                                &mamba_proj_pad[..need],
                                &mut mamba_proj_f32[..need],
                            );
                            let (conv_state, ssm_state) = state.mamba_layer_mut(info.idx);
                            mamba2_chunk(
                                &mamba_proj_f32[..need],
                                mm,
                                conv_state,
                                ssm_state,
                                &mp,
                                &mut vnorm_pad[..mm * MAMBA_INNER],
                            );
                            mamba_cpu_us += ts.elapsed().as_secs_f64() * 1e6;

                            let (d, tb) = self.mamba_out_patch(info.idx, true);
                            self.ops.out_proj_m16.patch(d, tb);
                            self.ops.out_proj_m16.op.write_input_f16(&vnorm_pad);
                            let ms = self.ops.out_proj_m16.op.exec_bo(
                                &self.mamba_bos[self.mamba_metas[info.idx].bo_idx],
                                TIMEOUT_MS,
                            ).map_err(|e| format!("prefill mamba_out li={li} mm={mm}: {e}"))?;
                            mamba_npu_us += ms * 1000.0;
                            unsafe {
                                let src = self
                                    .ops
                                    .out_proj_m16
                                    .op
                                    .output
                                    .cpu()
                                    .add(self.ops.out_proj_m16.op.output_off)
                                    as *const u16;
                                std::ptr::copy_nonoverlapping(
                                    src,
                                    out_bits.as_mut_ptr(),
                                    mm * HIDDEN,
                                );
                            }
                            let ts = Instant::now();
                            for j in 0..mm {
                                f16_to_f32_slice(
                                    &out_bits[j * HIDDEN..(j + 1) * HIDDEN],
                                    &mut add_tmp,
                                );
                                let xr = &mut x_chunk[(sub + j) * HIDDEN..(sub + j + 1) * HIDDEN];
                                for i in 0..HIDDEN {
                                    xr[i] += add_tmp[i];
                                }
                            }
                            mamba_cpu_us += ts.elapsed().as_secs_f64() * 1e6;
                        }
                    }
                    Kind::Attn => {
                        for sub in (0..m).step_by(PREFILL_M) {
                            let mm = (m - sub).min(PREFILL_M);
                            let tc = Instant::now();
                            for j in 0..mm {
                                rmsnorm_f32_to_f16(
                                    &x_chunk[(sub + j) * HIDDEN..(sub + j + 1) * HIDDEN],
                                    &self.layer_norms[li],
                                    EPS,
                                    &mut hidden_pad[j * HIDDEN..(j + 1) * HIDDEN],
                                );
                            }
                            attn_cpu_us += tc.elapsed().as_secs_f64() * 1e6;

                            let (d, tb) = self.attn_qkv_patch(info.idx, true);
                            self.ops.attn_qkv_m16.patch(d, tb);
                            self.ops.attn_qkv_m16.op.write_input_f16(&hidden_pad);
                            let ms = self.ops.attn_qkv_m16.op.exec_bo(&self.attn_bo, TIMEOUT_MS).map_err(|e| format!("prefill qkv li={li} mm={mm}: {e}"))?;
                            attn_npu_us += ms * 1000.0;
                            unsafe {
                                let src = self
                                    .ops
                                    .attn_qkv_m16
                                    .op
                                    .output
                                    .cpu()
                                    .add(self.ops.attn_qkv_m16.op.output_off)
                                    as *const u16;
                                std::ptr::copy_nonoverlapping(
                                    src,
                                    qkv_pad.as_mut_ptr(),
                                    mm * ATTN_QKV_N,
                                );
                            }

                            let tc = Instant::now();
                            gqa_nope_prefill_chunk(
                                &mut state.kv,
                                info.idx,
                                pos_start + sub,
                                &qkv_pad[..mm * ATTN_QKV_N],
                                mm,
                                &mut attn_pad[..mm * 4096],
                            );
                            attn_cpu_us += tc.elapsed().as_secs_f64() * 1e6;

                            let (d, tb) = self.attn_out_patch(info.idx, true);
                            self.ops.out_proj_m16.patch(d, tb);
                            self.ops.out_proj_m16.op.write_input_f16(&attn_pad);
                            let ms = self.ops.out_proj_m16.op.exec_bo(&self.attn_bo, TIMEOUT_MS).map_err(|e| format!("prefill attn_out li={li} mm={mm}: {e}"))?;
                            attn_npu_us += ms * 1000.0;
                            unsafe {
                                let src = self
                                    .ops
                                    .out_proj_m16
                                    .op
                                    .output
                                    .cpu()
                                    .add(self.ops.out_proj_m16.op.output_off)
                                    as *const u16;
                                std::ptr::copy_nonoverlapping(
                                    src,
                                    out_bits.as_mut_ptr(),
                                    mm * HIDDEN,
                                );
                            }
                            let tc = Instant::now();
                            for j in 0..mm {
                                f16_to_f32_slice(
                                    &out_bits[j * HIDDEN..(j + 1) * HIDDEN],
                                    &mut add_tmp,
                                );
                                let xr = &mut x_chunk[(sub + j) * HIDDEN..(sub + j + 1) * HIDDEN];
                                for i in 0..HIDDEN {
                                    xr[i] += add_tmp[i];
                                }
                            }
                            attn_cpu_us += tc.elapsed().as_secs_f64() * 1e6;
                        }
                    }
                    Kind::Moe => {
                        let tc = Instant::now();
                        for j in 0..m {
                            rmsnorm_f32_to_f16(
                                &x_chunk[j * HIDDEN..(j + 1) * HIDDEN],
                                &self.layer_norms[li],
                                EPS,
                                &mut hidden_full[j * HIDDEN..(j + 1) * HIDDEN],
                            );
                        }
                        if self.layer_h64[li].up_exps {
                            hidden_h64[..m * HIDDEN].copy_from_slice(&hidden_full[..m * HIDDEN]);
                            for j in 0..m {
                                fwht64_signed_f16_inplace(
                                    &mut hidden_h64[j * HIDDEN..(j + 1) * HIDDEN],
                                    self.sh(li),
                                );
                            }
                        }
                        moe_cpu_us += tc.elapsed().as_secs_f64() * 1e6;
                        routed_sums[..m * HIDDEN].fill(0.0);

                        let tr = Instant::now();
                        let hneed = m * HIDDEN;
                        f16_to_f32_slice(
                            &hidden_full[..hneed],
                            &mut hidden_f32_full[..hneed],
                        );
                        let routes = moe_route_batch_f16(
                            &self.moe_host[info.idx].gate_w,
                            &self.moe_host[info.idx].exp_bias,
                            &hidden_f32_full[..hneed],
                            m,
                        );
                        moe_route_us += tr.elapsed().as_secs_f64() * 1e6;
                        let mut route_idx = vec![[0u32; TOP_K]; m];
                        let mut route_w = vec![[0f32; TOP_K]; m];
                        for j in 0..m {
                            route_idx[j] = routes[j].idx;
                            route_w[j] = routes[j].weights;
                        }
                        let tc = Instant::now();
                        let mut counts = [0usize; N_EXPERTS];
                        for j in 0..m {
                            for k in 0..TOP_K {
                                counts[route_idx[j][k] as usize] += 1;
                            }
                        }
                        for e in 0..N_EXPERTS {
                            expert_counts[e] += counts[e] as u32;
                        }
                        let mut offs = [0usize; N_EXPERTS + 1];
                        for e in 0..N_EXPERTS {
                            offs[e + 1] = offs[e] + counts[e];
                        }
                        let total_assign = offs[N_EXPERTS];
                        let mut fill = offs;
                        let mut assign_tok = vec![0usize; total_assign];
                        let mut assign_w = vec![0f32; total_assign];
                        for j in 0..m {
                            for k in 0..TOP_K {
                                let e = route_idx[j][k] as usize;
                                let pos = fill[e];
                                fill[e] += 1;
                                assign_tok[pos] = j;
                                assign_w[pos] = route_w[j][k];
                            }
                        }
                        let mut bucket_items: Vec<Vec<(usize, usize, usize)>> =
                            (0..N_BUCKETS).map(|_| Vec::new()).collect();
                        for e in 0..N_EXPERTS {
                            let mut r = 0usize;
                            while r < counts[e] {
                                let rem = counts[e] - r;
                                let (bi, actual) = if rem >= 64 {
                                    (N_BUCKETS - 1, 64)
                                } else {
                                    let bi = EXP_BUCKETS
                                        .iter()
                                        .position(|&v| v >= rem)
                                        .unwrap_or(N_BUCKETS - 1);
                                    (bi, rem)
                                };
                                bucket_items[bi].push((e, offs[e] + r, actual));
                                r += actual;
                            }
                        }
                        moe_cpu_us += tc.elapsed().as_secs_f64() * 1e6;

                        let mt = self.moe_metas[info.idx];
                        let base = self.moe_bos[info.idx].vpu_addr();
                        for b in 0..N_BUCKETS {
                            let items = &bucket_items[b];
                            let mut pos_i = 0usize;
                            while pos_i < items.len() {
                                let rem = items.len() - pos_i;
                                let (slot_count, batch_sel) = if rem >= 8 {
                                    (8usize, 3usize)
                                } else if rem >= 4 {
                                    (4, 2)
                                } else if rem >= 2 {
                                    (2, 1)
                                } else {
                                    (1, 0)
                                };
                                let group = &items[pos_i..pos_i + slot_count];
                                for (s, &(e, astart, cnt)) in group.iter().enumerate() {
                                    let up_data = base
                                        + (mt.up_routed_data + e * mt.up_expert_stride) as u64;
                                    let up_tab = base
                                        + (mt.up_exp_table + e * EXPERT_INTER * 16) as u64;
                                    self.ops.pf_up_exp_ops[b][s].patch(up_data, up_tab);
                                    let dn_data = base
                                        + (mt.down_routed_data + e * mt.down_expert_stride) as u64;
                                    let dn_tab = base
                                        + (mt.down_exp_table + e * 2688 * 16) as u64;
                                    self.ops.pf_dn_exp_ops[b][s].patch(dn_data, dn_tab);
                                    let in_ptr = self.ops.pf_up_exp_ops[b][s].op.input.cpu();
                                    for r in 0..cnt {
                                        let tok = assign_tok[astart + r];
                                        unsafe {
                                            let dst = bo_f16_mut(
                                                in_ptr,
                                                r * HIDDEN * 2,
                                                HIDDEN,
                                            );
                                            let src = if self.layer_h64[li].up_exps {
                                                &hidden_h64[tok * HIDDEN..(tok + 1) * HIDDEN]
                                            } else {
                                                &hidden_full[tok * HIDDEN..(tok + 1) * HIDDEN]
                                            };
                                            std::ptr::copy_nonoverlapping(
                                                src.as_ptr(),
                                                dst.as_mut_ptr(),
                                                HIDDEN,
                                            );
                                        }
                                    }
                                }
                                let ms = self.ops.pf_up_exp_batches[b][batch_sel].exec_bo(
                                    &self.dev,
                                    &self.moe_bos[info.idx],
                                    TIMEOUT_MS,
                                ).map_err(|e| format!("prefill moe_up li={li} b={b} sc={slot_count}: {e}"))?;
                                moe_npu_us += ms * 1000.0;
                                let tc2 = Instant::now();
                                for (s, &(_e, _astart, cnt)) in group.iter().enumerate() {
                                    let up_out_ptr =
                                        self.ops.pf_up_exp_ops[b][s].op.output.cpu();
                                    let up_off = self.ops.pf_up_exp_ops[b][s].op.output_off;
                                    let dn_in_ptr =
                                        self.ops.pf_dn_exp_ops[b][s].op.input.cpu();
                                    unsafe {
                                        for r in 0..cnt {
                                            let src = bo_f16(
                                                up_out_ptr,
                                                up_off + r * EXPERT_INTER * 2,
                                                EXPERT_INTER,
                                            );
                                            let dst = bo_f16_mut(
                                                dn_in_ptr,
                                                r * EXPERT_INTER * 2,
                                                EXPERT_INTER,
                                            );
                                            relu2_f16_to_f16(src, dst);
                                            if self.layer_h64[li].down_exps {
                                                fwht64_signed_f16_inplace(
                                                    dst,
                                                    self.se(li),
                                                );
                                            }
                                        }
                                    }
                                }
                                moe_cpu_us += tc2.elapsed().as_secs_f64() * 1e6;
                                let ms = self.ops.pf_dn_exp_batches[b][batch_sel].exec_bo(
                                    &self.dev,
                                    &self.moe_bos[info.idx],
                                    TIMEOUT_MS,
                                ).map_err(|e| format!("prefill moe_dn li={li} b={b} sc={slot_count}: {e}"))?;
                                moe_npu_us += ms * 1000.0;
                                let tc3 = Instant::now();
                                for (s, &(_e, astart, cnt)) in group.iter().enumerate() {
                                    let out_ptr = self.ops.pf_dn_exp_ops[b][s].op.output.cpu();
                                    let out_off = self.ops.pf_dn_exp_ops[b][s].op.output_off;
                                    unsafe {
                                        for r in 0..cnt {
                                            let src = bo_f16(
                                                out_ptr,
                                                out_off + r * HIDDEN * 2,
                                                HIDDEN,
                                            );
                                            let tok = assign_tok[astart + r];
                                            axpy_f16_row(
                                                &mut routed_sums
                                                    [tok * HIDDEN..(tok + 1) * HIDDEN],
                                                src,
                                                assign_w[astart + r],
                                            );
                                        }
                                    }
                                }
                                moe_cpu_us += tc3.elapsed().as_secs_f64() * 1e6;
                                pos_i += slot_count;
                            }
                        }

                        // Shared expert in M=128 subchunks (2 per 256 window).
                        for sub in (0..m).step_by(128) {
                            let mm = (m - sub).min(128);
                            let sh_h64 = self.layer_h64[li].up_shexp;
                            for j in 0..mm {
                                let src = if sh_h64 {
                                    &hidden_h64[(sub + j) * HIDDEN..(sub + j + 1) * HIDDEN]
                                } else {
                                    &hidden_full[(sub + j) * HIDDEN..(sub + j + 1) * HIDDEN]
                                };
                                let dst =
                                    &mut shared_in_pad[j * HIDDEN..(j + 1) * HIDDEN];
                                dst.copy_from_slice(src);
                            }
                            self.patch_shared_up_m128(info.idx);
                            self.ops.shared_up_m128.op.write_input_f16(&shared_in_pad);
                            let ms = self.ops.shared_up_m128.op.exec_bo(
                                &self.moe_bos[info.idx],
                                TIMEOUT_MS,
                            ).map_err(|e| format!("prefill shared_up li={li} mm={mm}: {e}"))?;
                            moe_npu_us += ms * 1000.0;
                            unsafe {
                                let src = self
                                    .ops
                                    .shared_up_m128
                                    .op
                                    .output
                                    .cpu()
                                    .add(self.ops.shared_up_m128.op.output_off)
                                    as *const u16;
                                std::ptr::copy_nonoverlapping(
                                    src,
                                    shared_up_pad.as_mut_ptr(),
                                    mm * SHARED_INTER,
                                );
                            }
                            let tc = Instant::now();
                            for j in 0..mm {
                                relu2_f16_inplace(
                                    &mut shared_up_pad
                                        [j * SHARED_INTER..(j + 1) * SHARED_INTER],
                                );
                            }
                            if self.layer_h64[li].down_shexp {
                                for j in 0..mm {
                                    fwht64_signed_f16_inplace(
                                        &mut shared_up_pad
                                            [j * SHARED_INTER..(j + 1) * SHARED_INTER],
                                        self.ss(li),
                                    );
                                }
                            }
                            moe_cpu_us += tc.elapsed().as_secs_f64() * 1e6;
                            self.patch_shared_down_m128(info.idx);
                            self.ops.shared_down_m128.op.write_input_f16(&shared_up_pad);
                            let ms = self.ops.shared_down_m128.op.exec_bo(
                                &self.moe_bos[info.idx],
                                TIMEOUT_MS,
                            ).map_err(|e| format!("prefill shared_dn li={li} mm={mm}: {e}"))?;
                            moe_npu_us += ms * 1000.0;
                            unsafe {
                                let src = self
                                    .ops
                                    .shared_down_m128
                                    .op
                                    .output
                                    .cpu()
                                    .add(self.ops.shared_down_m128.op.output_off)
                                    as *const u16;
                                std::ptr::copy_nonoverlapping(
                                    src,
                                    shared_down_pad.as_mut_ptr(),
                                    mm * HIDDEN,
                                );
                            }
                            let tc = Instant::now();
                            for j in 0..mm {
                                moe_finish_shared(
                                    &mut routed_sums
                                        [(sub + j) * HIDDEN..(sub + j + 1) * HIDDEN],
                                    &shared_down_pad[j * HIDDEN..(j + 1) * HIDDEN],
                                    &mut x_chunk[(sub + j) * HIDDEN..(sub + j + 1) * HIDDEN],
                                );
                            }
                            moe_cpu_us += tc.elapsed().as_secs_f64() * 1e6;
                        }
                    }
                }
            }

            state.pos += m;
            state.tokens.extend_from_slice(window);
            let done_chunk = total_tokens.min((win_i + 1) * PREFILL_W);
            if !progress(done_chunk, total_tokens) {
                return Err("cancelled".to_string());
            }

            if win_i + 1 == n_windows {
                let last = &x_chunk[(m - 1) * HIDDEN..m * HIDDEN];
                let mut h_f16 = vec![0u16; HIDDEN];
                rmsnorm_f32_to_f16(last, &self.output_norm, EPS, &mut h_f16);
                if self.lm_h64 {
                    fwht64_signed_f16_inplace(&mut h_f16, &self.sign_lm);
                }
                self.ops.lm_ops[0].write_input_f16(&h_f16);
                let ms = self.ops.lm_batch.exec_bo(&self.dev, &self.lmhead_bo, TIMEOUT_MS)?;
                lm_head_us += ms * 1000.0;
                let bits = self.ops.lm_ops[0].read_output_f16(VOCAB);
                let mut logits = vec![0f32; VOCAB];
                f16_to_f32_slice(&bits, &mut logits);
                last_logits = logits;
            }
        }

        let total_us = t_total.elapsed().as_secs_f64() * 1e6;
        let tel = &mut self.telemetry;
        tel.mamba_npu_us += mamba_npu_us;
        tel.mamba_cpu_us += mamba_cpu_us;
        tel.moe_route_us += moe_route_us;
        tel.moe_npu_us += moe_npu_us;
        tel.moe_cpu_us += moe_cpu_us;
        tel.attn_npu_us += attn_npu_us;
        tel.attn_cpu_us += attn_cpu_us;
        tel.lm_head_us += lm_head_us;
        for e in 0..N_EXPERTS {
            tel.expert_counts[e] += expert_counts[e];
        }
        tel.prefill_tok_s = if total_us > 0.0 {
            total_tokens as f64 * 1e6 / total_us
        } else {
            0.0
        };
        self.finish_telemetry(total_us, false);
        Ok(last_logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_lm_layout(lm_q: Quant) {
        let plans = build_plans(Quant::I4, lm_q).expect("build plans");
        for (_, _, _, p) in &plans.lm_segments {
            assert!(p.total_chunks() <= 128, "main lm chunks {}", p.total_chunks());
        }
        assert_eq!(plans.verify.lm_segments.len(), 5, "M=2..=6 verify plans");
        for segs in &plans.verify.lm_segments {
            assert_eq!(segs.len(), plans.lm_segments.len());
            for (main, v) in plans.lm_segments.iter().zip(segs.iter()) {
                assert_eq!(main.3.chunks, v.3.chunks, "verify lm layout mismatch");
                assert_eq!(main.3.starts, v.3.starts, "verify lm starts mismatch");
                assert!(v.3.total_chunks() <= 128, "verify lm chunks {}", v.3.total_chunks());
            }
        }
    }

    #[test]
    fn verify_lm_segments_match_main_for_i4_and_i8() {
        check_lm_layout(Quant::I4);
        check_lm_layout(Quant::I8);
    }
}
