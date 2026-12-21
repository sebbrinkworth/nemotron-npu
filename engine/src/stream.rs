//! Multi-tile streamed MatMul DPU blob builder for NPU 40xx.
//!
//! Layout invariants preserved from the hardware-proven reference:
//! - 4/6 tile N-split with ping-pong (default depth 2) KG data slots;
//! - dual DDR DMA engines: even tiles on task.dma.0.0, odd on task.dma.1.0;
//! - DMA_OO weight streaming;
//! - resident per-tile KG tables (embedded weights) or streamed KG tables
//!   from an external pool (dynamic weights);
//! - per-OC INT4 (WMODE_I4) and INT8 (WMODE_I8) KG tables;
//! - local workload_id = per-tile variant slot, profiling-overflow floor.

use std::cell::Cell;

use crate::dpu::*;
use crate::elf_writer::*;
use crate::kg::{self, Quant};
use crate::drm::Res;

pub const DEPTH_DEFAULT: usize = 2;

#[derive(Clone, Debug)]
pub struct StreamSpec {
    pub m: usize,
    pub k: usize,
    pub n: usize,
    pub quant: Quant,
    pub max_tiles: usize,
    pub chunk_hint: Option<usize>,
    pub depth: usize,
    pub external_weights: bool,
    /// Number of equal-N segment matmuls fused into one blob (one segment per tile).
    pub fuse_segments: usize,
    /// If true, each fused segment reads its own input slice (seg_input = true).
    pub seg_input: bool,
    /// Optional cap on total DPU variant chunks (usize::MAX = no cap).
    pub max_total_chunks: usize,
    pub input_name: String,
    pub output_name: String,
}

impl StreamSpec {
    pub fn new(m: usize, k: usize, n: usize, quant: Quant) -> StreamSpec {
        StreamSpec {
            m,
            k,
            n,
            quant,
            max_tiles: 6,
            chunk_hint: None,
            depth: DEPTH_DEFAULT,
            external_weights: true,
            fuse_segments: 1,
            seg_input: false,
            max_total_chunks: usize::MAX,
            input_name: "input".to_string(),
            output_name: "output".to_string(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct TableSeg {
    pub tile: usize,
    pub seg: usize,
    pub row_off: usize,
    pub rows: usize,
    pub dst_off_rows: usize,
}

#[derive(Clone, Debug)]
pub struct StreamPlan {
    pub m: usize,
    pub k: usize,
    pub n: usize,
    pub quant: Quant,
    pub kg_stride: usize,
    pub active_tiles: usize,
    pub depth: usize,
    pub fuse_segments: usize,
    pub chunks: Vec<usize>,
    pub starts: Vec<usize>,
    pub tile_chunks: Vec<Vec<usize>>,
    pub max_slice_n: usize,
    pub max_cnt: usize,
    pub max_chunk: usize,
    // Per-chunk descriptors (heterogeneous-aware).
    pub chunk_k: Vec<usize>,
    pub chunk_quant: Vec<Quant>,
    pub chunk_stride: Vec<usize>,
    pub chunk_seg: Vec<usize>,
    pub chunk_row: Vec<usize>,
    pub chunk_act: Vec<usize>,
    pub chunk_table_off: Vec<usize>,
    pub tile_out_start: Vec<usize>,
    pub tile_input_ks: Vec<usize>,
    pub table_segs: Vec<TableSeg>,
    pub out_total: usize,
    pub data_slot_bytes: usize,
}

impl StreamPlan {
    pub fn total_chunks(&self) -> usize {
        self.chunks.len()
    }

    pub fn out_n(&self) -> usize {
        self.out_total
    }

    pub fn tile_slice(&self, t: usize) -> usize {
        self.tile_chunks[t].iter().map(|&ci| self.chunks[ci]).sum()
    }

    pub fn tile_slice_n(&self, t: usize) -> usize {
        self.tile_slice(t)
    }

    /// Per-row local index inside its chunk (for KG table word 0).
    pub fn local_rows(&self) -> Vec<usize> {
        let total = self.n * self.fuse_segments;
        let mut out = vec![0usize; total];
        for (&st, &cw) in self.starts.iter().zip(self.chunks.iter()) {
            for e in 0..cw {
                out[st + e] = e;
            }
        }
        out
    }

    pub fn tile_input_offsets(&self, m_rows: usize) -> Vec<usize> {
        let mut offs = Vec::with_capacity(self.tile_input_ks.len());
        let mut acc = 0usize;
        for &ki in &self.tile_input_ks {
            offs.push(acc);
            acc += ki * m_rows * 2;
        }
        offs
    }

    fn init_homogeneous(&mut self) {
        let total = self.chunks.len();
        let n = self.n;
        self.chunk_k = vec![self.k; total];
        self.chunk_quant = vec![self.quant; total];
        self.chunk_stride = vec![self.kg_stride; total];
        self.chunk_seg = (0..total).map(|ci| self.starts[ci] / n).collect();
        self.chunk_row = (0..total).map(|ci| self.starts[ci] % n).collect();
        self.chunk_act = vec![0; total];
        self.chunk_table_off = vec![0; total];
        self.tile_out_start = Vec::with_capacity(self.active_tiles);
        self.table_segs = Vec::with_capacity(self.active_tiles);
        self.tile_input_ks = vec![self.k];
        for t in 0..self.active_tiles {
            let tc = &self.tile_chunks[t];
            let rows = self.tile_slice(t);
            self.tile_out_start.push(self.starts[tc[0]]);
            let mut z0 = 0usize;
            for &ci in tc {
                self.chunk_table_off[ci] = z0;
                z0 += self.chunks[ci];
            }
            let ci0 = tc[0];
            self.table_segs.push(TableSeg {
                tile: t,
                seg: self.chunk_seg[ci0],
                row_off: self.chunk_row[ci0],
                rows,
                dst_off_rows: 0,
            });
        }
        self.out_total = self.n * self.fuse_segments;
        self.data_slot_bytes = self.max_chunk * self.kg_stride;
    }
}

pub fn slot_off(v: usize) -> u64 {
    kg::align_up(224 * v, 64) as u64
}

fn up64(v: usize) -> u64 {
    kg::align_up(v.max(64), 64) as u64
}

pub fn tile_base(t: usize) -> u64 {
    0x4000_0000u64 + (1u64 << (21 + t))
}

pub fn tile_addr(t: usize, local_abs: u64) -> u64 {
    tile_base(t) + (local_abs - VPU_WORKSPACE_BASE)
}

pub fn plan_stream(spec: &StreamSpec) -> Res<StreamPlan> {
    let (m_rows, k, n) = (spec.m, spec.k, spec.n);
    if m_rows == 0 || m_rows > 512 {
        return Err(format!("M must be 1..=512, got {m_rows}"));
    }
    if k < 16 || k > 8192 || k % 16 != 0 {
        return Err(format!("K must be a multiple of 16 in 16..=8192, got {k}"));
    }
    if n < 32 || n % 16 != 0 {
        return Err(format!("N must be a multiple of 16 and >= 32, got {n}"));
    }
    if spec.max_tiles < 2 || spec.max_tiles > 6 {
        return Err(format!("tiles must be 2..=6, got {}", spec.max_tiles));
    }
    let depth = spec.depth.clamp(2, 4);
    let quant = spec.quant;
    let kg_stride = quant.stride(k);
    let max_c = spec.chunk_hint.unwrap_or(8192).min(8192);
    if max_c < 16 || max_c % 16 != 0 {
        return Err("chunk hint must be a multiple of 16".to_string());
    }
    let fuse = spec.fuse_segments;
    if fuse == 0 || fuse > 6 {
        return Err(format!("fuse_segments must be 1..=6, got {fuse}"));
    }
    if fuse > 1 && !spec.external_weights {
        return Err("fused segments require external weights".to_string());
    }
    if fuse > 1 && (spec.max_tiles < fuse || n > 8192) {
        return Err(format!(
            "fused segments need max_tiles >= {fuse} and n <= 8192, got {} / {n}",
            spec.max_tiles
        ));
    }
    let mut best: Option<(usize, StreamPlan)> = None;
    for c in (16..=max_c).step_by(16) {
        if let Some(h) = spec.chunk_hint {
            if c != h {
                continue;
            }
        }
        if fuse > 1 {
            let full = n / c;
            let rem = n % c;
            if rem != 0 && rem % 16 != 0 {
                continue;
            }
            let mut seg_w = vec![c; full];
            if rem > 0 {
                seg_w.push(rem);
            }
            let max_cnt = seg_w.len();
            if max_cnt == 0 || fuse * max_cnt > spec.max_total_chunks {
                continue;
            }
            let max_slice = n;
            let active = fuse;
            let cursor0 =
                (0x18000u64 + kg::align_up(32 * max_cnt, 64) as u64).max(PROFILING_FLOOR);
            let var_region_size = (slot_off(max_cnt.max(1) - 1) + 224) as usize;
            let table_need = up64(max_slice * 16);
            let need = cursor0
                + up64(m_rows * k * 2)
                + up64(m_rows * max_slice * 2)
                + depth as u64 * up64(c * kg_stride)
                + table_need
                + up64(352 * max_cnt)
                + up64(var_region_size);
            if need > WORKSPACE_CAP {
                continue;
            }
            let score = max_slice + max_cnt * 8;
            let better = match &best {
                None => true,
                Some((bs, bp)) => score < *bs || (score == *bs && c > bp.max_chunk),
            };
            if better {
                let mut chunks = Vec::with_capacity(fuse * seg_w.len());
                let mut starts = Vec::with_capacity(fuse * seg_w.len());
                let mut tile_chunks = Vec::with_capacity(active);
                let mut idx = 0usize;
                for seg in 0..fuse {
                    let mut acc = 0usize;
                    let first = idx;
                    for &w in &seg_w {
                        chunks.push(w);
                        starts.push(seg * n + acc);
                        acc += w;
                        idx += 1;
                    }
                    tile_chunks.push((first..first + seg_w.len()).collect());
                }
                let mut p = StreamPlan {
                    m: m_rows,
                    k,
                    n,
                    quant,
                    kg_stride,
                    active_tiles: active,
                    depth,
                    fuse_segments: fuse,
                    chunks,
                    starts,
                    tile_chunks,
                    max_slice_n: max_slice,
                    max_cnt,
                    max_chunk: c,
                    chunk_k: Vec::new(),
                    chunk_quant: Vec::new(),
                    chunk_stride: Vec::new(),
                    chunk_seg: Vec::new(),
                    chunk_row: Vec::new(),
                    chunk_act: Vec::new(),
                    chunk_table_off: Vec::new(),
                    tile_out_start: Vec::new(),
                    tile_input_ks: Vec::new(),
                    table_segs: Vec::new(),
                    out_total: 0,
                    data_slot_bytes: 0,
                };
                p.init_homogeneous();
                best = Some((score, p));
            }
            continue;
        }
        let full = n / c;
        let rem = n % c;
        if rem != 0 && rem % 16 != 0 {
            continue;
        }
        let mut chunks = vec![c; full];
        if rem > 0 {
            chunks.push(rem);
        }
        let total = chunks.len();
        if total < 2 || total > spec.max_total_chunks {
            continue;
        }
        let active = total.min(spec.max_tiles);
        if active < 2 {
            continue;
        }
        let base = total / active;
        let rem_c = total % active;
        let mut tile_chunks = Vec::with_capacity(active);
        let mut next_chunk = 0usize;
        for t in 0..active {
            let cnt = base + usize::from(t < rem_c);
            let v: Vec<usize> = (next_chunk..next_chunk + cnt).collect();
            next_chunk += cnt;
            tile_chunks.push(v);
        }
        let mut max_slice = 0usize;
        let mut max_cnt = 0usize;
        for tc in &tile_chunks {
            let slice: usize = tc.iter().map(|&ci| chunks[ci]).sum();
            max_slice = max_slice.max(slice);
            max_cnt = max_cnt.max(tc.len());
        }
        if max_slice > 8192 || max_cnt == 0 {
            continue;
        }
        let cursor0 = (0x18000u64 + kg::align_up(32 * max_cnt, 64) as u64).max(PROFILING_FLOOR);
        let var_region_size = (slot_off(max_cnt.max(1) - 1) + 224) as usize;
        let table_need = up64(max_slice * 16);
        let need = cursor0
            + up64(m_rows * k * 2)
            + up64(m_rows * max_slice * 2)
            + depth as u64 * up64(c * kg_stride)
            + table_need
            + up64(352 * max_cnt)
            + up64(var_region_size);
        if need > WORKSPACE_CAP {
            continue;
        }
        let score = max_slice + max_cnt * 8;
        let better = match &best {
            None => true,
            Some((bs, bp)) => score < *bs || (score == *bs && c > bp.max_chunk),
        };
        if better {
            let mut starts = Vec::with_capacity(chunks.len());
            let mut acc = 0usize;
            for &w in &chunks {
                starts.push(acc);
                acc += w;
            }
            let mut p = StreamPlan {
                m: m_rows,
                k,
                n,
                quant,
                kg_stride,
                active_tiles: active,
                depth,
                fuse_segments: 1,
                chunks,
                starts,
                tile_chunks,
                max_slice_n: max_slice,
                max_cnt,
                max_chunk: c,
                chunk_k: Vec::new(),
                chunk_quant: Vec::new(),
                chunk_stride: Vec::new(),
                chunk_seg: Vec::new(),
                chunk_row: Vec::new(),
                chunk_act: Vec::new(),
                chunk_table_off: Vec::new(),
                tile_out_start: Vec::new(),
                tile_input_ks: Vec::new(),
                table_segs: Vec::new(),
                out_total: 0,
                data_slot_bytes: 0,
            };
            p.init_homogeneous();
            best = Some((score, p));
        }
    }
    best.map(|(_, p)| p)
        .ok_or_else(|| format!("no CMX-fitting stream plan for M={m_rows} K={k} N={n} q={quant:?}"))
}

#[derive(Clone, Debug)]
pub struct HeteroChunkSpec {
    pub k: usize,
    pub n: usize,
    pub quant: Quant,
    pub seg: usize,
    pub row_start: usize,
    pub act_slot: usize,
}

#[derive(Clone, Debug)]
pub struct HeteroTileSpec {
    pub chunks: Vec<HeteroChunkSpec>,
}

/// Plan a heterogeneous fused blob: each tile runs its own chunk list with
/// per-chunk K/quant/segment/row-start/act-slot. Output is tile-major.
pub fn plan_hetero(
    m_rows: usize,
    input_ks: &[usize],
    tiles: &[HeteroTileSpec],
    depth: usize,
) -> Res<StreamPlan> {
    if m_rows == 0 || m_rows > 512 {
        return Err("bad M".to_string());
    }
    if tiles.is_empty() || tiles.len() > 6 {
        return Err("hetero tiles must be 1..=6".to_string());
    }
    if input_ks.is_empty() || tiles.iter().any(|t| t.chunks.is_empty()) {
        return Err("hetero tiles need chunks and >=1 input slot".to_string());
    }
    let depth = depth.clamp(2, 4);
    let active = tiles.len();
    let mut chunks = Vec::new();
    let mut starts = Vec::new();
    let mut tile_chunks = Vec::with_capacity(active);
    let mut chunk_k = Vec::new();
    let mut chunk_quant = Vec::new();
    let mut chunk_stride = Vec::new();
    let mut chunk_seg = Vec::new();
    let mut chunk_row = Vec::new();
    let mut chunk_act = Vec::new();
    let mut chunk_table_off = Vec::new();
    let mut tile_out_start = Vec::with_capacity(active);
    let mut table_segs = Vec::new();
    let mut out_cursor = 0usize;
    let mut max_slice = 0usize;
    let mut max_cnt = 0usize;
    let mut max_chunk = 0usize;
    let mut max_slot = 0usize;
    let mut q0 = tiles[0].chunks[0].quant;
    let mut k0 = tiles[0].chunks[0].k;
    for (t, tile) in tiles.iter().enumerate() {
        let tile_start = out_cursor;
        let mut z0 = 0usize;
        let mut idxs = Vec::with_capacity(tile.chunks.len());
        let mut run_seg: Option<(usize, usize, usize)> = None; // (seg, row_off, rows)
        let mut run_dst = 0usize;
        for ch in &tile.chunks {
            if ch.n == 0 || ch.n % 16 != 0 {
                return Err("chunk n must be multiple of 16".to_string());
            }
            if ch.k < 16 || ch.k > 8192 || ch.k % 16 != 0 {
                return Err("chunk k must be 16..=8192 mult 16".to_string());
            }
            if ch.act_slot >= input_ks.len() {
                return Err("bad act_slot".to_string());
            }
            let stride = ch.quant.stride(ch.k);
            let bytes = ch.n * stride;
            max_slot = max_slot.max(bytes);
            max_chunk = max_chunk.max(ch.n);
            let ci = chunks.len();
            chunks.push(ch.n);
            starts.push(out_cursor);
            out_cursor += ch.n;
            chunk_k.push(ch.k);
            chunk_quant.push(ch.quant);
            chunk_stride.push(stride);
            chunk_seg.push(ch.seg);
            chunk_row.push(ch.row_start);
            chunk_act.push(ch.act_slot);
            chunk_table_off.push(z0);
            idxs.push(ci);
            q0 = ch.quant;
            k0 = ch.k;
            z0 += ch.n;
            match run_seg {
                Some((seg, ro, rows)) if seg == ch.seg && ro + rows == ch.row_start => {
                    run_seg = Some((seg, ro, rows + ch.n));
                }
                Some((seg, ro, rows)) => {
                    table_segs.push(TableSeg {
                        tile: t,
                        seg,
                        row_off: ro,
                        rows,
                        dst_off_rows: run_dst,
                    });
                    run_dst += rows;
                    run_seg = Some((ch.seg, ch.row_start, ch.n));
                }
                None => {
                    run_seg = Some((ch.seg, ch.row_start, ch.n));
                }
            }
        }
        if let Some((seg, ro, rows)) = run_seg {
            table_segs.push(TableSeg {
                tile: t,
                seg,
                row_off: ro,
                rows,
                dst_off_rows: run_dst,
            });
        }
        let rows = out_cursor - tile_start;
        max_slice = max_slice.max(rows);
        max_cnt = max_cnt.max(tile.chunks.len());
        tile_out_start.push(tile_start);
        tile_chunks.push(idxs);
    }
    if max_slice > 8192 {
        return Err("hetero tile slice > 8192".to_string());
    }
    if chunks.len() > 128 {
        return Err(format!("hetero total chunks {} > 128", chunks.len()));
    }
    let act_total: usize = input_ks.iter().map(|&ki| ki * m_rows * 2).sum();
    let cursor0 = (0x18000u64 + kg::align_up(32 * max_cnt, 64) as u64).max(PROFILING_FLOOR);
    let var_region_size = (slot_off(max_cnt.max(1) - 1) + 224) as usize;
    let up64 = |v: usize| kg::align_up(v.max(64), 64) as u64;
    let need = cursor0
        + up64(act_total)
        + up64(m_rows * max_slice * 2)
        + depth as u64 * up64(max_slot)
        + up64(max_slice * 16)
        + up64(352 * max_cnt)
        + up64(var_region_size);
    if need > WORKSPACE_CAP {
        return Err(format!("hetero CMX need {need} > cap"));
    }
    Ok(StreamPlan {
        m: m_rows,
        k: k0,
        n: out_cursor,
        quant: q0,
        kg_stride: 0,
        active_tiles: active,
        depth,
        fuse_segments: 1,
        chunks,
        starts,
        tile_chunks,
        max_slice_n: max_slice,
        max_cnt,
        max_chunk,
        chunk_k,
        chunk_quant,
        chunk_stride,
        chunk_seg,
        chunk_row,
        chunk_act,
        chunk_table_off,
        tile_out_start,
        tile_input_ks: input_ks.to_vec(),
        table_segs,
        out_total: out_cursor,
        data_slot_bytes: max_slot,
    })
}

#[derive(Clone, Debug)]
pub struct DynamicChunkDma {
    pub tile: usize,
    pub chunk_idx: usize,
    pub out_start: usize,
    pub row_start: usize,
    pub seg: usize,
    pub chunk_n: usize,
    pub data_engine: u8,
    pub data_desc_idx: usize,
    pub data_bytes: usize,
    pub stride: usize,
}

#[derive(Clone, Debug)]
pub struct DynamicPlan {
    pub m: usize,
    pub k: usize,
    pub n: usize,
    pub kg_stride: usize,
    pub active_tiles: usize,
    pub fuse_segments: usize,
    pub seg_input: bool,
    pub descs: Vec<DynamicChunkDma>,
    /// (tile_slot_index, desc_idx_in_d00) for each input-slot copy.
    pub input_descs: Vec<(usize, usize, usize)>,
    /// (tile, engine, desc_idx, seg, row_off) for bulk KG table loads.
    pub table_bulk: Vec<(usize, u8, usize, usize, usize)>,
    pub dma00_descs: usize,
    pub dma10_descs: usize,
    pub dma01_descs: usize,
}

impl DynamicPlan {
    pub fn desc_segments(&self) -> usize {
        let mut m = self.fuse_segments.max(1);
        for d in &self.descs {
            m = m.max(d.seg + 1);
        }
        for &(_, _, _, seg, _) in &self.table_bulk {
            m = m.max(seg + 1);
        }
        m
    }
}

#[derive(Clone, Copy)]
enum MtReloc {
    None,
    Const(usize),
    InvT(usize),
    VarT(usize),
    Input(usize),
    Output(usize),
}

#[derive(Clone, Copy)]
struct MtDesc {
    d: DmaDescriptor40xx,
    src: MtReloc,
    dst: MtReloc,
}

fn pack_descriptors(ds: &[MtDesc]) -> Vec<u8> {
    let mut out = Vec::with_capacity(ds.len() * 224);
    for d in ds {
        out.extend_from_slice(struct_bytes(&d.d));
        out.extend_from_slice(&[0u8; 32]);
    }
    out
}

fn patch_phys_barriers(n_barriers: usize, active: usize, tile_bw: &[u64], tile_bc: &[Vec<u64>])
    -> (Vec<usize>, Vec<u32>, Vec<u32>)
{
    if n_barriers <= 96 {
        let phys: Vec<usize> = (0..n_barriers).collect();
        let bootstrap: Vec<u32> = (0..n_barriers as u32).collect();
        return (phys, vec![u32::MAX; n_barriers], bootstrap);
    }
    const BC_RING: usize = 12;
    let mut phys = vec![0usize; n_barriers];
    for v in 0..4 {
        phys[v] = v;
    }
    for (t, &b) in tile_bw.iter().enumerate() {
        phys[b as usize] = 4 + t;
    }
    let ring_base = 4 + active;
    for t in 0..active {
        for (f, &b) in tile_bc[t].iter().enumerate() {
            phys[b as usize] = ring_base + t * BC_RING + (f % BC_RING);
        }
    }
    let n_phys = ring_base + active * BC_RING;
    assert!(n_phys <= 96);
    let mut next_same = vec![u32::MAX; n_barriers];
    for v in 4..n_barriers {
        next_same[v] = (v + 1..n_barriers)
            .find(|&v2| phys[v2] == phys[v])
            .map(|v2| v2 as u32)
            .unwrap_or(u32::MAX);
    }
    let mut first = vec![u32::MAX; n_phys];
    let mut bootstrap = Vec::new();
    for v in 0..n_barriers {
        let p = phys[v];
        if first[p] == u32::MAX {
            first[p] = v as u32;
            bootstrap.push(v as u32);
        }
    }
    (phys, next_same, bootstrap)
}

/// Build a streamed MatMul ELF blob. With `external_weights` the constant
/// section has no weights; the returned DynamicPlan lists the DMA descriptor
/// slots to patch. With `weights` and `scales` embedded, the per-tile KG
/// tables are resident and one bulk table DMA per tile is emitted.
pub fn build_stream_blob(
    spec: &StreamSpec,
    plan: &StreamPlan,
    mut weights: Option<&mut dyn FnMut(usize, usize) -> f32>,
    scales: &[f32],
) -> Res<(Vec<u8>, Option<DynamicPlan>)> {
    let m_rows = plan.m;
    let k = plan.k;
    let n = plan.n;
    let n_total = plan.out_n();
    let fuse_segments = plan.fuse_segments;
    let seg_input = spec.seg_input;
    let q = plan.quant;
    let kg_stride = plan.kg_stride;
    let chunks = &plan.chunks;
    let starts = &plan.starts;
    let tile_chunks = &plan.tile_chunks;
    let active = plan.active_tiles;
    let max_slice_n = plan.max_slice_n;
    let max_cnt = plan.max_cnt;
    let _max_chunk = plan.max_chunk;
    let depth = plan.depth;
    let external_weights = spec.external_weights;
    let in_offs = plan.tile_input_offsets(m_rows);
    let act_total = in_offs.last().copied().unwrap_or(0)
        + plan.tile_input_ks.last().copied().unwrap_or(0) * m_rows * 2;
    if external_weights {
        weights = None;
    } else {
        if weights.is_none() || scales.len() != n {
            return Err("resident weights and per-OC scales are required".to_string());
        }
    }
    let total_chunks = chunks.len();

    let cursor0 = (0x18000u64 + kg::align_up(32 * max_cnt, 64) as u64).max(PROFILING_FLOOR);
    let cursor = Cell::new(cursor0);
    let next = |size: usize| -> u64 {
        let a = VPU_WORKSPACE_BASE + cursor.get();
        cursor.set(cursor.get() + kg::align_up(size.max(64), 64) as u64);
        a
    };
    let act0 = next(act_total);
    let out_local = next(max_slice_n * m_rows * 2);
    let data_slots: Vec<u64> = (0..depth)
        .map(|_| next(plan.data_slot_bytes))
        .collect();
    // One bulk KG table per tile slice (resident embedded or patched external).
    let table_local = next(max_slice_n * 16);
    let inv_local = next(352 * max_cnt);
    let var_region_size = (slot_off(max_cnt.max(1) - 1) + 224) as usize;
    let var_local = next(var_region_size);
    if cursor.get() > WORKSPACE_CAP {
        return Err(format!(
            "CMX budget exceeded: {} > {}",
            cursor.get(),
            WORKSPACE_CAP
        ));
    }

    // Constant section and resident KG placement.
    let mut constant: Vec<u8> = vec![0u8; 64];
    let mut kg_place: Vec<Vec<(usize, usize)>> = Vec::with_capacity(active);
    for t in 0..active {
        let mut pt = Vec::with_capacity(tile_chunks[t].len());
        for &ci in &tile_chunks[t] {
            let cw = chunks[ci];
            let oz = starts[ci];
            if external_weights {
                pt.push((0, 0));
                continue;
            }
            let kg_data_off = kg::align_up(constant.len(), 64);
            constant.resize(kg_data_off + cw * kg_stride, 0);
            let wfn = weights.as_mut().unwrap();
            for e in 0..cw {
                let gn = oz + e;
                let scale = scales[gn];
                let set_off = kg_data_off + kg_stride * e;
                for kk in 0..k {
                    let w = wfn(gn, kk);
                    let code = q.code(w, scale);
                    kg::write_set_code(&mut constant, q, set_off, kk, code);
                }
            }
            pt.push((kg_data_off, 0));
        }
        if !external_weights {
            for f in 0..tile_chunks[t].len() {
                let ci = tile_chunks[t][f];
                let cw = chunks[ci];
                let oz = starts[ci];
                let kg_table_off = kg::align_up(constant.len(), 64);
                constant.resize(kg_table_off + cw * 16, 0);
                for e in 0..cw {
                    let gn = oz + e;
                    let data_off = 0x240 + (kg_stride * e) as u32;
                    kg::write_kg_entry(
                        &mut constant[kg_table_off..],
                        e,
                        data_off,
                        scales[gn],
                    );
                }
                pt[f].1 = kg_table_off;
            }
        }
        kg_place.push(pt);
    }

    // Barrier plan.
    const B_FINAL: u64 = 2;
    const B_EOUT: u64 = 3;
    let mut bid = 4u64;
    let tile_bw: Vec<u64> = (0..active)
        .map(|_| {
            let id = bid;
            bid += 1;
            id
        })
        .collect();
    let max_bc = tile_chunks
        .iter()
        .map(|tc| tc.len().saturating_sub(1))
        .max()
        .unwrap_or(0);
    let mut tile_bc: Vec<Vec<u64>> = tile_chunks
        .iter()
        .map(|tc| vec![0u64; tc.len().saturating_sub(1)])
        .collect();
    for f in 0..max_bc {
        for t in 0..active {
            if f < tile_bc[t].len() {
                tile_bc[t][f] = bid;
                bid += 1;
            }
        }
    }
    let n_barriers = bid as usize;
    let (phys, next_same, bootstrap_list) =
        patch_phys_barriers(n_barriers, active, &tile_bw, &tile_bc);
    let pm = |v: u64| -> u128 { 1u128 << phys[v as usize] };
    let mut prod_counts = vec![0u16; n_barriers];
    let mut cons_counts = vec![0u16; n_barriers];
    let post = |b: u64, c: &mut Vec<u16>| c[b as usize] += 1;
    let wait = |b: u64, c: &mut Vec<u16>| c[b as usize] += 1;

    // Invariant/variant records per tile.
    let mut tile_inv_bytes: Vec<Vec<u8>> = Vec::with_capacity(active);
    let mut tile_var_bytes: Vec<Vec<u8>> = Vec::with_capacity(active);
    let act_t_base = |t: usize| tile_addr(t, act0);
    let out_t_base = |t: usize| tile_addr(t, out_local);
    for t in 0..active {
        let tc = &tile_chunks[t];
        let cnt = tc.len();
        let slice_n = plan.tile_slice_n(t);
        let mut ib = Vec::with_capacity(cnt * 352);
        let mut vb = Vec::with_capacity(var_region_size);
        let mut z0 = 0usize;
        for f in 0..cnt {
            let ci = tc[f];
            let cw = chunks[ci];
            let ck = plan.chunk_k[ci];
            let cq = plan.chunk_quant[ci];
            let table_f_off = plan.chunk_table_off[ci] * 16;
            let wait_p = if f == 0 {
                pm(1) | pm(tile_bw[t])
            } else {
                pm(tile_bc[t][f - 1])
            };
            let post_p = if f + 1 == cnt {
                pm(B_EOUT)
            } else {
                pm(tile_bc[t][f])
            };
            let inv_local_addr = tile_addr(t, inv_local) + 352 * f as u64;
            let var_local_addr = tile_addr(t, var_local) + slot_off(f);
            let data_slot_addr = tile_addr(t, data_slots[f % depth]);
            let wt_base = data_slot_addr - 0x240;
            let kg_table_addr = tile_addr(t, table_local) + table_f_off as u64;
            let inv = gen_matmul_invariant(
                cq,
                m_rows,
                ck,
                slice_n,
                act_t_base(t) + in_offs[plan.chunk_act[ci]] as u64,
                out_t_base(t),
                wt_base,
                post_p,
                wait_p,
                inv_local_addr,
                f as u32,
            );
            ib.extend_from_slice(struct_bytes(&inv));
            let next_addr = if f + 1 < cnt {
                Some(tile_addr(t, var_local) + slot_off(f + 1))
            } else {
                None
            };
            let var = gen_matmul_variant(
                m_rows,
                ck,
                z0,
                cw,
                inv_local_addr,
                var_local_addr,
                next_addr,
                kg_table_addr,
                post_p,
                wait_p,
                f as u32,
            );
            vb.resize(slot_off(f) as usize, 0);
            vb.extend_from_slice(struct_bytes(&var));
            if f == 0 {
                wait(1, &mut cons_counts);
                wait(tile_bw[t], &mut cons_counts);
            } else {
                wait(tile_bc[t][f - 1], &mut cons_counts);
            }
            if f + 1 == cnt {
                post(B_EOUT, &mut prod_counts);
            } else {
                post(tile_bc[t][f], &mut prod_counts);
            }
            z0 += cw;
        }
        tile_inv_bytes.push(ib);
        tile_var_bytes.push(vb);
    }

    // DMA descriptors.
    let mk = |cfg_word: u64, w: u32, prod: u128, cons: u128, src: MtReloc, dst: MtReloc| -> MtDesc {
        MtDesc {
            d: DmaDescriptor40xx {
                cfg: cfg_word,
                width_src: w,
                width_dst: w,
                src_word: 0,
                dst_word: 0,
                barrier: [
                    prod as u64,
                    cons as u64,
                    (prod >> 64) as u64,
                    (cons >> 64) as u64,
                ],
                ..Default::default()
            },
            src,
            dst,
        }
    };

    let in_bytes = k * m_rows * 2;
    let mut d00: Vec<MtDesc> = Vec::new();
    let mut d10: Vec<MtDesc> = Vec::new();
    let mut d01: Vec<MtDesc> = Vec::new();

    for t in 0..active {
        let mut inv_d = mk(
            DMA_CFG_1D_COPY,
            tile_inv_bytes[t].len() as u32,
            0,
            0,
            MtReloc::InvT(t),
            MtReloc::None,
        );
        inv_d.d.dst_word = tile_addr(t, inv_local);
        let mut var_d = mk(
            DMA_CFG_1D_COPY,
            tile_var_bytes[t].len() as u32,
            0,
            0,
            MtReloc::VarT(t),
            MtReloc::None,
        );
        var_d.d.dst_word = tile_addr(t, var_local);
        d00.push(inv_d);
        d00.push(var_d);
    }

    let mut table_bulk: Vec<(usize, u8, usize, usize, usize)> = Vec::with_capacity(active);
    for ts in &plan.table_segs {
        let t = ts.tile;
        let tb_off = if external_weights {
            0
        } else {
            kg_place[t].first().map(|p| p.1).unwrap_or(0)
        };
        let src = if external_weights {
            MtReloc::None
        } else {
            MtReloc::Const(tb_off)
        };
        let mut table_d = mk(
            DMA_CFG_1D_KGTAB,
            (ts.rows * 16) as u32,
            pm(tile_bw[t]),
            0,
            src,
            MtReloc::None,
        );
        table_d.d.dst_word = tile_addr(t, table_local) + (ts.dst_off_rows * 16) as u64;
        post(tile_bw[t], &mut prod_counts);
        if t % 2 == 1 {
            table_bulk.push((t, 1u8, d10.len(), ts.seg, ts.row_off));
            d10.push(table_d);
        } else {
            table_bulk.push((t, 0u8, d00.len(), ts.seg, ts.row_off));
            d00.push(table_d);
        }
    }

    {
        let tick = mk(
            DMA_CFG_B0_TICK,
            0,
            pm(0),
            0,
            MtReloc::Const(constant.len() - 64),
            MtReloc::Const(constant.len() - 64),
        );
        post(0, &mut prod_counts);
        d00.push(tick);
    }

    let mut input_descs: Vec<(usize, usize, usize)> = Vec::new();
    for t in 0..active {
        for (slot, &ki) in plan.tile_input_ks.iter().enumerate() {
            let w = ki * m_rows * 2;
            let mut inp = mk(
                DMA_CFG_1D_COPY,
                w as u32,
                pm(1),
                pm(0),
                MtReloc::Input(0),
                MtReloc::None,
            );
            inp.d.dst_word = tile_addr(t, act0) + in_offs[slot] as u64;
            wait(0, &mut cons_counts);
            post(1, &mut prod_counts);
            input_descs.push((t, slot, d00.len()));
            d00.push(inp);
        }
    }

    let mut dyn_descs: Vec<DynamicChunkDma> = Vec::new();
    if external_weights {
        for t in 0..active {
            let use_engine1 = t % 2 == 1;
            for f in 0..tile_chunks[t].len() {
                let ci = tile_chunks[t][f];
                let cw = chunks[ci];
                let dwait = if f >= depth {
                    Some(tile_bc[t][f - depth])
                } else {
                    None
                };
                let dprod = if f == 0 {
                    tile_bw[t]
                } else {
                    tile_bc[t][f - 1]
                };
                let cstride = plan.chunk_stride[ci];
                let mut data_d = mk(
                    DMA_CFG_1D_WT_OO,
                    (cw * cstride) as u32,
                    pm(dprod),
                    dwait.map(pm).unwrap_or(0),
                    MtReloc::None,
                    MtReloc::None,
                );
                data_d.d.dst_word = tile_addr(t, data_slots[f % depth]);
                post(dprod, &mut prod_counts);
                if let Some(w) = dwait {
                    wait(w, &mut cons_counts);
                }
                let (engine, base) = if use_engine1 {
                    let b = d10.len();
                    d10.push(data_d);
                    (1u8, b)
                } else {
                    let b = d00.len();
                    d00.push(data_d);
                    (0u8, b)
                };
                dyn_descs.push(DynamicChunkDma {
                    tile: t,
                    chunk_idx: ci,
                    out_start: starts[ci],
                    row_start: plan.chunk_row[ci],
                    seg: plan.chunk_seg[ci],
                    chunk_n: cw,
                    data_engine: engine,
                    data_desc_idx: base,
                    data_bytes: cw * cstride,
                    stride: cstride,
                });
            }
        }
    } else {
        let mut tile_dma: Vec<Vec<MtDesc>> = Vec::with_capacity(active);
        for t in 0..active {
            let mut td = Vec::new();
            for f in 0..tile_chunks[t].len() {
                let cw = chunks[tile_chunks[t][f]];
                let dwait = if f >= depth {
                    Some(tile_bc[t][f - depth])
                } else {
                    None
                };
                let dprod = if f == 0 {
                    tile_bw[t]
                } else {
                    tile_bc[t][f - 1]
                };
                let (data_off, _) = kg_place[t][f];
                let cstride = plan.chunk_stride[tile_chunks[t][f]];
                let mut data_d = mk(
                    DMA_CFG_1D_WT_OO,
                    (cw * cstride) as u32,
                    pm(dprod),
                    dwait.map(pm).unwrap_or(0),
                    MtReloc::Const(data_off),
                    MtReloc::None,
                );
                data_d.d.dst_word = tile_addr(t, data_slots[f % depth]);
                post(dprod, &mut prod_counts);
                if let Some(w) = dwait {
                    wait(w, &mut cons_counts);
                }
                td.push(data_d);
            }
            tile_dma.push(td);
        }
        let max_len = tile_dma.iter().map(|td| td.len()).max().unwrap_or(0);
        for f in 0..max_len {
            for t in 0..active {
                if f < tile_dma[t].len() {
                    let d = tile_dma[t][f];
                    if t % 2 == 1 {
                        d10.push(d);
                    } else {
                        d00.push(d);
                    }
                }
            }
        }
    }

    for t in 0..active {
        let slice_n = plan.tile_slice_n(t);
        let oz = plan.tile_out_start[t];
        let row_bytes = (slice_n * 2) as u32;
        if m_rows > 1 {
            // 2-D result copy: [m_rows][slice_n] -> [m_rows][n_total] at col oz.
            let mut rd = mk(
                DMA_CFG_1D_RESULT | 1,
                row_bytes,
                pm(B_FINAL),
                pm(B_EOUT),
                MtReloc::None,
                MtReloc::Output(oz * 2),
            );
            rd.d.width_dst = row_bytes;
            rd.d.dim_size_1_src = (m_rows - 1) as u32;
            rd.d.dim_size_1_dst = (m_rows - 1) as u32;
            rd.d.stride_src_1 = row_bytes;
            rd.d.stride_dst_1 = (n_total * 2) as u32;
            rd.d.src_word = tile_addr(t, out_local);
            wait(B_EOUT, &mut cons_counts);
            post(B_FINAL, &mut prod_counts);
            d01.push(rd);
        } else {
            let mut rd = mk(
                DMA_CFG_1D_RESULT,
                row_bytes,
                pm(B_FINAL),
                pm(B_EOUT),
                MtReloc::None,
                MtReloc::Output(oz * 2),
            );
            rd.d.src_word = tile_addr(t, out_local);
            wait(B_EOUT, &mut cons_counts);
            post(B_FINAL, &mut prod_counts);
            d01.push(rd);
        }
    }

    // Managed barrier maps.
    let mut mb_bytes = Vec::with_capacity(n_barriers * 24);
    for v in 0..n_barriers {
        let b = VpuTaskBarrierMap {
            next_same_id: next_same[v],
            producer_count: prod_counts[v],
            consumer_count: cons_counts[v],
            real_id: phys[v] as u8,
            pad0: [0; 3],
            work_item_idx: if v == 0 { 3 } else { 0 },
            enqueue_count: if v == 0 { active as u32 } else { 0 },
            reserved: 0,
        };
        mb_bytes.extend_from_slice(struct_bytes(&b));
    }

    // Work items: 3 DMA lists + one DPU work item per tile.
    let mut work_items = vec![
        VpuWorkItem {
            wi_desc_ptr: 0,
            type_: 1,
            unit: 0,
            sub_unit: 0,
            ..Default::default()
        },
        VpuWorkItem {
            wi_desc_ptr: 0,
            type_: 1,
            unit: 1,
            sub_unit: 0,
            ..Default::default()
        },
        VpuWorkItem {
            wi_desc_ptr: 0,
            type_: 1,
            unit: 0,
            sub_unit: 1,
            ..Default::default()
        },
    ];
    for t in 0..active {
        work_items.push(VpuWorkItem {
            wi_desc_ptr: tile_addr(t, var_local) + slot_off(0),
            type_: 0,
            unit: t as u8,
            sub_unit: 0,
            ..Default::default()
        });
    }
    let mut wi_bytes = Vec::with_capacity(work_items.len() * 64);
    for w in &work_items {
        wi_bytes.extend_from_slice(struct_bytes(w));
    }
    let mut ib_bytes = Vec::with_capacity(bootstrap_list.len() * 4);
    for b in &bootstrap_list {
        ib_bytes.extend_from_slice(&b.to_le_bytes());
    }

    let mut nnrt = VpuNNRTConfig::default();
    nnrt.shv_rt_configs = golden_shv_rt_configs();
    nnrt.logaddr_dma_hwp = 0x4037_FA00;
    let mut nc_bytes = struct_bytes(&nnrt).to_vec();

    let mut mmi = VpuManagedMappedInference::default();
    mmi.vpu_nnrt_api_ver = (BLOB_MI_VERSION.0 << 16) | BLOB_MI_VERSION.1;
    mmi.final_barrier = B_FINAL as u32;
    mmi.work_items.count = work_items.len() as u64;
    mmi.task_configs.count = n_barriers as u64;
    mmi.initial_barriers.count = bootstrap_list.len() as u64;
    mmi.nnrt_config.count = 1;
    mmi.actshv_used = 0;
    mmi.dpu_used = ((1u16 << active) - 1) as u8;
    mmi.dma_from_ddr_used = if d10.is_empty() { 0b01 } else { 0b11 };
    mmi.dma_from_cmx_used = 0b01;
    mmi.barrier_programming_mode = 0;
    mmi.bootstrap_workitems_count = 3;

    let mut mi = VpuMappedInference::default();
    mi.vpu_nnrt_api_ver = (BLOB_MI_VERSION.0 << 16) | BLOB_MI_VERSION.1;
    mi.logaddr_dma_hwp = 0x4037_FA00;
    mi.task_storage_counts.dma_ddr_count = 64.max((d00.len() + d10.len()) as u32);
    mi.task_storage_counts.dma_cmx_count = 16;
    mi.task_storage_counts.dpu_invariant_count = 64.max(total_chunks as u32);
    mi.task_storage_counts.dpu_variant_count = 128.max(total_chunks as u32);
    mi.task_storage_counts.act_range_count = 64;
    mi.task_storage_counts.act_invo_count = 64;
    mi.task_storage_counts.media_count = 4;
    mi.dma_tasks_ddr[0].count = d00.len() as u64;
    mi.dma_tasks_ddr[1].count = d10.len() as u64;
    mi.dma_tasks_cmx[0].count = d01.len() as u64;
    for t in 0..active {
        mi.invariants[t].count = tile_chunks[t].len() as u64;
        mi.variants[t].count = tile_chunks[t].len() as u64;
    }
    mi.media_tasks.count = 1;
    mi.managed_inference.count = 1;
    mi.shv_rt_configs = golden_shv_rt_configs();
    let mut mi_bytes = struct_bytes(&mi).to_vec();
    mi_bytes.extend_from_slice(struct_bytes(&mmi));
    let _ = &mut nc_bytes;

    let d00_bytes = pack_descriptors(&d00);
    let d10_bytes = pack_descriptors(&d10);
    let d01_bytes = pack_descriptors(&d01);

    // --- ELF emission ------------------------------------------------------
    let mut w = ElfWriter::new();
    let note_abi = w.add_data(
        "note.LoaderABIVersion",
        SHT_NOTE,
        0,
        4,
        version_note(b"GNU\0", 1, ELF_LIB_ABI_VERSION),
    );
    let note_mi = w.add_data(
        "note.MIVersion",
        SHT_NOTE,
        0,
        4,
        version_note(b"MIV\0", NT_NPU_MPI_VERSION, BLOB_MI_VERSION),
    );
    let in_meta = if plan.tile_input_ks.len() == 1 {
        if seg_input {
            in_bytes * fuse_segments
        } else {
            plan.tile_input_ks[0] * m_rows * 2
        }
    } else {
        active * plan.tile_input_ks[0] * m_rows * 2
            + plan.tile_input_ks[1..].iter().sum::<usize>() * m_rows * 2
    };
    let netdesc = w.add_data(
        "meta.NetworkMetadata",
        VPU_SHT_NETDESC,
        0,
        8,
        build_network_metadata(
            &spec.input_name,
            in_meta,
            &spec.output_name,
            n_total * m_rows * 2,
        ),
    );
    let plat = w.add_data(
        "meta.PlatformInfo",
        VPU_SHT_PLATFORM_INFO,
        0,
        8,
        build_platform_info(),
    );
    let const_sec = w.add_data(
        "buffer.Constant.0.constant",
        SHT_PROGBITS,
        SHF_ALLOC | VPU_SHF_PROC_DMA,
        64,
        constant,
    );
    let mut inv_secs = Vec::with_capacity(active);
    let mut var_secs = Vec::with_capacity(active);
    for t in 0..active {
        inv_secs.push(w.add_data(
            &format!("task.dpu.invariant.{t}.0"),
            SHT_PROGBITS,
            SHF_ALLOC | VPU_SHF_PROC_DMA,
            64,
            tile_inv_bytes[t].clone(),
        ));
        var_secs.push(w.add_data(
            &format!("task.dpu.variant.{t}.0"),
            SHT_PROGBITS,
            SHF_ALLOC | VPU_SHF_PROC_DMA,
            64,
            tile_var_bytes[t].clone(),
        ));
    }
    let dma00_sec = w.add_data(
        "task.dma.0.0",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_WRITE | SHF_EXECINSTR | VPU_SHF_PROC_DMA,
        64,
        d00_bytes,
    );
    let dma10_sec = w.add_data(
        "task.dma.1.0",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_WRITE | SHF_EXECINSTR | VPU_SHF_PROC_DMA,
        64,
        d10_bytes,
    );
    let dma01_sec = w.add_data(
        "task.dma.0.1",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_WRITE | SHF_EXECINSTR | VPU_SHF_PROC_DMA,
        64,
        d01_bytes,
    );
    let mb_sec = w.add_data(
        "program.managedBarrier",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        64,
        mb_bytes,
    );
    let wi_sec = w.add_data(
        "program.workItem",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        64,
        wi_bytes,
    );
    let ib_sec = w.add_data(
        "program.bootstrap",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        64,
        ib_bytes,
    );
    let mi_sec = w.add_data(
        "program.mapped_inference",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        64,
        mi_bytes,
    );
    let nc_sec = w.add_data(
        "program.nnrt_config",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        64,
        nc_bytes,
    );
    let text_sec = w.add_data(
        "shave.text",
        SHT_PROGBITS,
        SHF_ALLOC | VPU_SHF_PROC_SHAVE,
        1024,
        vec![0u8; 128],
    );
    let data_sec = w.add_data(
        "shave.data",
        SHT_PROGBITS,
        SHF_ALLOC | VPU_SHF_PROC_SHAVE,
        1024,
        vec![0u8; 128],
    );
    let params_sec = w.add_data(
        "shave.params",
        SHT_PROGBITS,
        SHF_ALLOC | VPU_SHF_PROC_SHAVE,
        64,
        vec![0u8; 64],
    );
    let rt_sec = w.add_data(
        "shave.runtime",
        SHT_PROGBITS,
        SHF_ALLOC | VPU_SHF_PROC_SHAVE,
        1024,
        vec![0u8; 9408],
    );
    let prof_sec = w.add_nobits(
        "io.ProfilingOutput.0",
        SHT_NOBITS,
        SHF_WRITE | SHF_ALLOC | VPU_SHF_PROC_DMA | VPU_SHF_PROFOUTPUT,
        64,
        SHAVE_PROFILING_BYTES as u64,
    );
    let _ = (text_sec, data_sec, params_sec);

    let symtab = w.add_symtab(".symtab", 0);
    let s_const = w.add_symbol(symtab, "symConstantSection", STT_OBJECT, const_sec as u16, 0, 0);
    let s_dma00 = w.add_symbol(symtab, "symDma00Section", STT_OBJECT, dma00_sec as u16, 0, 0);
    let s_dma10 = w.add_symbol(symtab, "symDma10Section", STT_OBJECT, dma10_sec as u16, 0, 0);
    let s_dma01 = w.add_symbol(symtab, "symDma01Section", STT_OBJECT, dma01_sec as u16, 0, 0);
    let mut s_inv_t = Vec::new();
    let mut s_var_t = Vec::new();
    for t in 0..active {
        s_inv_t.push(w.add_symbol(
            symtab,
            &format!("symDpuInvariantSection{t}"),
            STT_OBJECT,
            inv_secs[t] as u16,
            0,
            0,
        ));
        s_var_t.push(w.add_symbol(
            symtab,
            &format!("symDpuVariantSection{t}"),
            STT_OBJECT,
            var_secs[t] as u16,
            0,
            0,
        ));
    }
    let s_rt = w.add_symbol(symtab, "symShaveRuntimeSection", STT_OBJECT, rt_sec as u16, 0, 0);
    let s_prof = w.add_symbol(symtab, "symProfilingOutput", STT_OBJECT, prof_sec as u16, 0, 0);
    let s_mmi = w.add_symbol(symtab, "symManagedInference", STT_OBJECT, mi_sec as u16, 1728, 704);
    let s_mb = w.add_symbol(symtab, "symManagedBarrier", STT_OBJECT, mb_sec as u16, 0, 0);
    let s_wi = w.add_symbol(symtab, "symWorkItems", STT_OBJECT, wi_sec as u16, 0, 0);
    let s_ib = w.add_symbol(symtab, "symBootstrap", STT_OBJECT, ib_sec as u16, 0, 0);
    let s_nc = w.add_symbol(symtab, "symNnrtConfig", STT_OBJECT, nc_sec as u16, 0, 0);
    w.add_symbol(symtab, "MappedInference", VPU_STT_ENTRY, mi_sec as u16, 0, 0);

    let inputs_symtab = w.add_symtab(".symtab.inputs", VPU_SHF_USERINPUT);
    let s_in = w.add_symbol(
        inputs_symtab,
        &spec.input_name,
        STT_OBJECT,
        0,
        0,
        in_meta as u64,
    );
    let outputs_symtab = w.add_symtab(".symtab.outputs", VPU_SHF_USEROUTPUT);
    let s_out = w.add_symbol(
        outputs_symtab,
        &spec.output_name,
        STT_OBJECT,
        0,
        0,
        (n_total * m_rows * 2) as u64,
    );

    let rlt_mi = w.add_rela_section(".rlt.mappedInference", SHF_INFO_LINK, mi_sec, symtab);
    for (off, sym) in [
        (88u64, s_dma00),
        (128, s_dma10),
        (328, s_dma01),
        (1568, s_mb),
        (1600, s_rt),
        (1712, s_mmi),
        (1760, s_wi),
        (1800, s_mb),
        (2080, s_ib),
        (2120, s_nc),
    ] {
        w.add_reloc(rlt_mi, off, sym, 0, R_VPU_64);
    }
    for t in 0..active {
        w.add_reloc(rlt_mi, 568 + 40 * t as u64, s_inv_t[t], 0, R_VPU_64);
        w.add_reloc(rlt_mi, 808 + 40 * t as u64, s_var_t[t], 0, R_VPU_64);
    }
    w.add_reloc(rlt_mi, 1680, s_prof, 280, R_VPU_64);

    let rlt_nc = w.add_rela_section(
        ".rlt.program.nnrt_config",
        SHF_INFO_LINK,
        nc_sec,
        symtab,
    );
    w.add_reloc(rlt_nc, 16, s_rt, 0, R_VPU_64);
    w.add_reloc(rlt_nc, 104, s_prof, 280, R_VPU_64);

    let rlt_wi = w.add_rela_section(".rlt.workItems", SHF_INFO_LINK, wi_sec, symtab);
    w.add_reloc(rlt_wi, 0, s_dma00, 0, R_VPU_64);
    w.add_reloc(rlt_wi, 64, s_dma10, 0, R_VPU_64);
    w.add_reloc(rlt_wi, 128, s_dma01, 0, R_VPU_64);

    let rlt_d00 = w.add_rela_section(".rlt.task.dma.0.0", SHF_INFO_LINK, dma00_sec, symtab);
    let rlt_d10 = w.add_rela_section(".rlt.task.dma.1.0", SHF_INFO_LINK, dma10_sec, symtab);
    let rlt_d01 = w.add_rela_section(".rlt.task.dma.1.1", SHF_INFO_LINK, dma01_sec, symtab);
    for i in 0..d00.len().saturating_sub(1) {
        w.add_reloc(rlt_d00, i as u64 * 224, s_dma00, ((i + 1) * 224) as i64, R_VPU_64);
    }
    for i in 0..d10.len().saturating_sub(1) {
        w.add_reloc(rlt_d10, i as u64 * 224, s_dma10, ((i + 1) * 224) as i64, R_VPU_64);
    }
    for i in 0..d01.len().saturating_sub(1) {
        w.add_reloc(rlt_d01, i as u64 * 224, s_dma01, ((i + 1) * 224) as i64, R_VPU_64);
    }

    let rlt_in = w.add_rela_section(
        ".rlt.inputs",
        SHF_INFO_LINK | VPU_SHF_JIT | VPU_SHF_USERINPUT,
        dma00_sec,
        inputs_symtab,
    );
    let rlt_out = w.add_rela_section(
        ".rlt.outputs",
        SHF_INFO_LINK | VPU_SHF_JIT | VPU_SHF_USEROUTPUT,
        dma01_sec,
        outputs_symtab,
    );

    let add_desc_relocs = |w: &mut ElfWriter,
                           rel: usize,
                           ds: &[MtDesc],
                           inv: &[usize],
                           var: &[usize]| {
        for (i, d) in ds.iter().enumerate() {
            let off = i as u64 * 224;
            match d.src {
                MtReloc::Const(o) => w.add_reloc(rel, off + 40, s_const, o as i64, R_VPU_64),
                MtReloc::InvT(t) => w.add_reloc(rel, off + 40, inv[t], 0, R_VPU_64),
                MtReloc::VarT(t) => w.add_reloc(rel, off + 40, var[t], 0, R_VPU_64),
                _ => {}
            }
        }
    };
    add_desc_relocs(&mut w, rlt_d00, &d00, &s_inv_t, &s_var_t);
    add_desc_relocs(&mut w, rlt_d10, &d10, &s_inv_t, &s_var_t);
    for (i, d) in d00.iter().enumerate() {
        if let MtReloc::Input(o) = d.src {
            w.add_reloc(rlt_in, i as u64 * 224 + 40, s_in, o as i64, R_VPU_64);
        }
    }
    for (i, d) in d01.iter().enumerate() {
        if let MtReloc::Output(o) = d.dst {
            w.add_reloc(rlt_out, i as u64 * 224 + 48, s_out, o as i64, R_VPU_64);
        }
    }

    let _ = (note_abi, note_mi, netdesc, plat);
    let blob = w.finish();
    let dyn_plan = if external_weights {
        Some(DynamicPlan {
            m: m_rows,
            k,
            n,
            kg_stride,
            active_tiles: active,
            fuse_segments,
            seg_input,
            descs: dyn_descs,
            input_descs,
            table_bulk,
            dma00_descs: d00.len(),
            dma10_descs: d10.len(),
            dma01_descs: d01.len(),
        })
    } else {
        None
    };
    Ok((blob, dyn_plan))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plans_fit_cmx_for_nemotron_shapes() {
        for (k, n, q, tiles) in [
            (2688, 1856, Quant::I4, 6),
            (1856, 2688, Quant::I4, 6),
            (2688, 10304, Quant::I8, 6),
            (4096, 2688, Quant::I8, 6),
            (2688, 4608, Quant::I8, 4),
            (2688, 3712, Quant::I8, 6),
            (2688, 1856, Quant::I4, 4),
        ] {
            let mut s = StreamSpec::new(1, k, n, q);
            s.max_tiles = tiles;
            let p = plan_stream(&s).unwrap();
            assert!(p.active_tiles >= 2 && p.active_tiles <= tiles);
            assert!(p.max_slice_n <= 8192);
            assert_eq!(p.starts.last().copied().unwrap() + p.chunks[p.chunks.len() - 1], n);
        }
    }

    #[test]
    fn dynamic_blob_has_unpatched_weight_descs() {
        let s = StreamSpec::new(1, 2688, 1856, Quant::I4);
        let p = plan_stream(&s).unwrap();
        let (blob, plan) = build_stream_blob(&s, &p, None, &[]).unwrap();
        let plan = plan.unwrap();
        assert_eq!(plan.k, 2688);
        assert_eq!(plan.n, 1856);
        assert!(plan.active_tiles >= 2);
        assert!(plan.descs.len() >= plan.active_tiles);
        // Parse ELF and check task.dma.0.0 exists and is 224*count.
        let shoff = u64::from_le_bytes(blob[40..48].try_into().unwrap()) as usize;
        let shnum = u16::from_le_bytes(blob[60..62].try_into().unwrap()) as usize;
        let shstr = u16::from_le_bytes(blob[62..64].try_into().unwrap()) as usize;
        let shstr_hdr = shoff + shstr * 64;
        let names_off = u64::from_le_bytes(blob[shstr_hdr + 24..shstr_hdr + 32].try_into().unwrap()) as usize;
        let names_sz = u64::from_le_bytes(blob[shstr_hdr + 32..shstr_hdr + 40].try_into().unwrap()) as usize;
        let names = &blob[names_off..names_off + names_sz];
        let mut found = false;
        for i in 0..shnum {
            let h = shoff + i * 64;
            let noff = u32::from_le_bytes(blob[h..h + 4].try_into().unwrap()) as usize;
            let nm = names[noff..].split(|&b| b == 0).next().unwrap_or(&[]);
            if nm == b"task.dma.0.0" {
                let sz = u64::from_le_bytes(blob[h + 32..h + 40].try_into().unwrap()) as usize;
                assert_eq!(sz, plan.dma00_descs * 224);
                found = true;
            }
        }
        assert!(found);
    }


    #[test]
    fn nemotron_engine_mixed_hetero_and_m16_plans_build() {
        use super::{plan_hetero, HeteroChunkSpec, HeteroTileSpec, StreamSpec};
        // Dense M=1 and M=16 I8 shapes.
        for (m, k, n, depth) in [
            (1usize, 2688usize, 10304usize, 2usize),
            (1, 4096, 2688, 2),
            (1, 2688, 4608, 2),
            (16, 2688, 10304, 3),
            (16, 4096, 2688, 3),
            (16, 2688, 4608, 3),
            (16, 2688, 3712, 3),
            (16, 3712, 2688, 3),
            (1, 2688, 43696, 4),
            (1, 2688, 43680, 4),
        ] {
            let mut s = StreamSpec::new(m, k, n, Quant::I8);
            s.max_tiles = 6;
            s.depth = depth;
            s.external_weights = true;
            let p = plan_stream(&s).unwrap_or_else(|e| panic!("plan m={m} k={k} n={n}: {e}"));
            let (blob, dp) = build_stream_blob(&s, &p, None, &[]).unwrap();
            assert!(dp.is_some() && blob.len() > 1000);
        }
        // Hetero mixed I4 routed + I8 shared up plan.
        let up_r = [240usize, 240, 240, 240, 240, 240, 240, 176];
        let rows_s = [624usize, 624, 624, 624, 608, 608];
        let starts_s = [0usize, 624, 1248, 1872, 2496, 3104];
        let tiles: Vec<HeteroTileSpec> = (0..6)
            .map(|t| {
                let mut ch = Vec::new();
                let mut rrow = 0usize;
                for &cw in &up_r {
                    ch.push(HeteroChunkSpec { k: 2688, n: cw, quant: Quant::I4, seg: t, row_start: rrow, act_slot: 0 });
                    rrow += cw;
                }
                let widths: &[usize] = if rows_s[t] == 624 { &[208, 208, 208] } else { &[208, 208, 192] };
                let mut acc = 0usize;
                for &w in widths {
                    ch.push(HeteroChunkSpec { k: 2688, n: w, quant: Quant::I8, seg: 6, row_start: starts_s[t] + acc, act_slot: 0 });
                    acc += w;
                }
                HeteroTileSpec { chunks: ch }
            })
            .collect();
        let p = plan_hetero(1, &[2688], &tiles, 2).unwrap();
        let mut s = StreamSpec::new(1, 2688, 1856, Quant::I4);
        s.external_weights = true;
        let (blob, dp) = build_stream_blob(&s, &p, None, &[]).unwrap();
        assert!(dp.is_some() && blob.len() > 1000);
        // Hetero mixed I4 routed + I8 shared down plan.
        let dn_r = [320usize, 320, 320, 320, 320, 320, 320, 320, 128];
        let tiles: Vec<HeteroTileSpec> = (0..6)
            .map(|t| {
                let mut ch = Vec::new();
                let mut rrow = 0usize;
                for &cw in &dn_r {
                    ch.push(HeteroChunkSpec { k: 1856, n: cw, quant: Quant::I4, seg: t, row_start: rrow, act_slot: 0 });
                    rrow += cw;
                }
                let mut srow = 0usize;
                for &cw in &[160usize, 160, 128] {
                    ch.push(HeteroChunkSpec { k: 3712, n: cw, quant: Quant::I8, seg: 6, row_start: t * 448 + srow, act_slot: 1 });
                    srow += cw;
                }
                HeteroTileSpec { chunks: ch }
            })
            .collect();
        let p = plan_hetero(1, &[1856, 3712], &tiles, 2).unwrap();
        let mut s = StreamSpec::new(1, 1856, 2688, Quant::I4);
        s.external_weights = true;
        let (blob, dp) = build_stream_blob(&s, &p, None, &[]).unwrap();
        assert!(dp.is_some() && blob.len() > 1000);
        // Routed-only depth 4 plans.
        for (k, n, chunks, in_ks) in [
            (2688usize, 1856usize, &up_r[..], &[2688usize][..]),
            (1856, 2688, &dn_r[..], &[1856usize][..]),
        ] {
            let tiles: Vec<HeteroTileSpec> = (0..6)
                .map(|t| {
                    let mut ch = Vec::new();
                    let mut rrow = 0usize;
                    for &cw in chunks {
                        ch.push(HeteroChunkSpec { k, n: cw, quant: Quant::I4, seg: t, row_start: rrow, act_slot: 0 });
                        rrow += cw;
                    }
                    HeteroTileSpec { chunks: ch }
                })
                .collect();
            let p = plan_hetero(1, in_ks, &tiles, 4).unwrap();
            let mut s = StreamSpec::new(1, k, n, Quant::I4);
            s.external_weights = true;
            let (blob, dp) = build_stream_blob(&s, &p, None, &[]).unwrap();
            assert!(dp.is_some() && blob.len() > 1000);
        }
    }

    #[test]
    fn plans_fit_128_variants() {
        let vals: &[(usize, usize, usize, Quant, usize)] = &[
            (1, 2688, 10304, Quant::I8, 3),
            (64, 2688, 10304, Quant::I8, 2),
            (64, 4096, 2688, Quant::I8, 2),
            (64, 2688, 4608, Quant::I8, 2),
            (64, 2688, 3712, Quant::I8, 2),
            (64, 3712, 2688, Quant::I8, 2),
            (128, 2688, 3712, Quant::I8, 2),
            (128, 3712, 2688, Quant::I8, 2),
            (1, 2688, 1856, Quant::I4, 2),
            (2, 2688, 1856, Quant::I4, 2),
            (4, 2688, 1856, Quant::I4, 2),
            (8, 2688, 1856, Quant::I4, 2),
            (16, 2688, 1856, Quant::I4, 2),
            (32, 2688, 1856, Quant::I4, 2),
            (64, 2688, 1856, Quant::I4, 2),
            (1, 1856, 2688, Quant::I4, 2),
            (2, 1856, 2688, Quant::I4, 2),
            (4, 1856, 2688, Quant::I4, 2),
            (8, 1856, 2688, Quant::I4, 2),
            (16, 1856, 2688, Quant::I4, 2),
            (32, 1856, 2688, Quant::I4, 2),
            (64, 1856, 2688, Quant::I4, 2),
        ];
        for &(m, k, n, q, depth) in vals {
            let mut sp = StreamSpec::new(m, k, n, q);
            sp.max_tiles = 6;
            sp.depth = depth;
            sp.external_weights = true;
            sp.max_total_chunks = 128;
            let pl = plan_stream(&sp).unwrap_or_else(|e| panic!("m={m} k={k} n={n}: {e}"));
            assert!(pl.total_chunks() <= 128, "m={m} k={k} n={n} chunks={}", pl.total_chunks());
            assert!(pl.active_tiles >= 2 && pl.active_tiles <= 6);
        }
    }

    #[test]
    fn resident_blob_builds_and_embeds_tables() {
        let mut s = StreamSpec::new(1, 256, 64, Quant::I4);
        s.external_weights = false;
        let p = plan_stream(&s).unwrap();
        let scales = vec![0.01f32; 64];
        let mut w = |n: usize, k: usize| ((n * 7 + k * 13) % 31) as f32 * 0.01;
        let (blob, plan) = build_stream_blob(&s, &p, Some(&mut w), &scales).unwrap();
        assert!(plan.is_none());
        assert!(blob.len() > 1000);
    }
}
