//! Inference state (Mamba-2 conv/SSM + INT8 GQA KV cache) and multi-slot
//! prefix cache with checkpointing and largest-prefix pinning.

use crate::cpu_ops::{
    CONV_DIM, MAMBA_HEAD_DIM, MAMBA_HEADS, N_ATTN_LAYERS, N_KV_HEADS, N_MAMBA_LAYERS,
    SSM_STATE, HEAD_DIM,
};
use crate::nvme_cache::{NvmeCheckpoint, NvmePrefixCache, DEFAULT_STRIDE};

pub const DEFAULT_MAX_CTX: usize = 32768;
pub const DEFAULT_CACHE_SLOTS: usize = 4;
pub const CONV_STATE_PER_LAYER: usize = 3 * CONV_DIM;
pub const SSM_STATE_PER_LAYER: usize = MAMBA_HEADS * MAMBA_HEAD_DIM * SSM_STATE;
pub const KV_HEAD_STRIDE: usize = HEAD_DIM;
pub const KV_PAGE_TOKENS: usize = 64;
pub const KV_INIT_CAP: usize = 4096;
pub const KV_BUDGET_MB_DEFAULT: usize = 3600;
pub const MAX_CHECKPOINTS_PINNED: usize = 8;
pub const MAX_CHECKPOINTS_UNPINNED: usize = 2;

/// Advise the kernel to back a large host buffer with 2 MiB transparent
/// huge pages (`MADV_HUGEPAGE`). No-op for buffers smaller than 2 MiB.
pub fn advise_hugepage(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len < 2 * 1024 * 1024 {
        return;
    }
    let page = 4096usize;
    let addr = ptr as usize;
    let start = addr & !(page - 1);
    let end = (addr + len + page - 1) & !(page - 1);
    unsafe {
        let _ = libc::madvise(start as *mut libc::c_void, end - start, libc::MADV_HUGEPAGE);
    }
}

/// Convenience wrapper over a typed slice.
#[inline]
pub fn advise_hugepage_slice<T>(v: &[T]) {
    advise_hugepage(v.as_ptr() as *mut u8, std::mem::size_of_val(v));
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn update_box_avx(kmin: *mut i8, kmax: *mut i8, codes: *const i8) {
    use std::arch::x86_64::*;
    for c in 0..4 {
        let v = _mm256_loadu_si256(codes.add(c * 32) as *const __m256i);
        let lo = _mm256_loadu_si256(kmin.add(c * 32) as *const __m256i);
        let hi = _mm256_loadu_si256(kmax.add(c * 32) as *const __m256i);
        _mm256_storeu_si256(kmin.add(c * 32) as *mut __m256i, _mm256_min_epi8(lo, v));
        _mm256_storeu_si256(kmax.add(c * 32) as *mut __m256i, _mm256_max_epi8(hi, v));
    }
}

#[derive(Clone, Debug)]
pub struct KvCache {
    /// Logical maximum context length allowed for this slot.
    pub max_ctx: usize,
    /// Currently allocated token capacity (lazily grown 4096 -> 8192 -> ...).
    pub cap: usize,
    /// `[layer][kv_head][pos * 128]` signed int8 K codes.
    pub k: Vec<i8>,
    /// `[layer][kv_head][pos * 128]` signed int8 V codes.
    pub v: Vec<i8>,
    /// `[layer][kv_head][pos]` per-token-head K scale.
    pub k_scale: Vec<f32>,
    /// `[layer][kv_head][pos]` per-token-head V scale.
    pub v_scale: Vec<f32>,
    /// Packed 16-token block layout for Track-5 Q7 GQA decode:
    /// `[layer][kv_head][block][4 token-groups][16 dim-groups][32 bytes]`.
    pub v_packed: Vec<i8>,
    /// Quest page bounds per 64-token page:
    /// `[layer][kv_head][page][128]` min/max int8 K codes.
    pub k_min: Vec<i8>,
    pub k_max: Vec<i8>,
    /// `[layer][kv_head][page]` max K scale within page.
    pub page_scale: Vec<f32>,
    /// Quest page-sparse attention configuration.
    pub sparse_threshold: usize,
    pub sparse_pages: usize,
}

impl KvCache {
    pub fn new(max_ctx: usize) -> Self {
        let max_ctx = max_ctx.max(8);
        Self::new_lazy(max_ctx, max_ctx)
    }

    /// Allocate only `init_cap` token capacity even if `max_ctx` is much larger.
    pub fn new_lazy(max_ctx: usize, init_cap: usize) -> Self {
        let max_ctx = max_ctx.max(8);
        let cap = init_cap.clamp(8, max_ctx);
        let kv_elems = N_ATTN_LAYERS * N_KV_HEADS * cap * HEAD_DIM;
        let scale_elems = N_ATTN_LAYERS * N_KV_HEADS * cap;
        let max_blocks = (cap + 15) / 16;
        let packed_elems = N_ATTN_LAYERS * N_KV_HEADS * max_blocks * 2048;
        let n_pages = (cap + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS;
        let box_elems = N_ATTN_LAYERS * N_KV_HEADS * n_pages * HEAD_DIM;
        let page_elems = N_ATTN_LAYERS * N_KV_HEADS * n_pages;
        let cache = Self {
            max_ctx,
            cap,
            k: vec![0i8; kv_elems],
            v: vec![0i8; kv_elems],
            k_scale: vec![0f32; scale_elems],
            v_scale: vec![0f32; scale_elems],
            v_packed: vec![0i8; packed_elems],
            k_min: vec![127i8; box_elems],
            k_max: vec![-127i8; box_elems],
            page_scale: vec![0f32; page_elems],
            sparse_threshold: 32768,
            sparse_pages: 256,
        };
        advise_hugepage_slice(&cache.k);
        advise_hugepage_slice(&cache.v);
        advise_hugepage_slice(&cache.v_packed);
        cache
    }

    #[inline]
    pub fn bytes_core(&self) -> usize {
        let kv = N_ATTN_LAYERS * N_KV_HEADS * self.cap * HEAD_DIM;
        let sc = N_ATTN_LAYERS * N_KV_HEADS * self.cap;
        kv * 2 + sc * 8 + self.k_min.len() + self.k_max.len() + self.page_scale.len() * 4
    }

    #[inline]
    pub fn bytes_alloc(&self) -> usize {
        self.bytes_core() + self.v_packed.len()
    }

    #[inline]
    pub fn n_pages(&self) -> usize {
        (self.cap + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS
    }

    #[inline]
    pub fn k_head(&self, layer: usize, kv: usize) -> &[i8] {
        let base = (layer * N_KV_HEADS + kv) * self.cap * HEAD_DIM;
        &self.k[base..base + self.cap * HEAD_DIM]
    }

    #[inline]
    pub fn v_head(&self, layer: usize, kv: usize) -> &[i8] {
        let base = (layer * N_KV_HEADS + kv) * self.cap * HEAD_DIM;
        &self.v[base..base + self.cap * HEAD_DIM]
    }

    #[inline]
    pub fn k_head_mut(&mut self, layer: usize, kv: usize) -> &mut [i8] {
        let base = (layer * N_KV_HEADS + kv) * self.cap * HEAD_DIM;
        &mut self.k[base..base + self.cap * HEAD_DIM]
    }

    #[inline]
    pub fn v_head_mut(&mut self, layer: usize, kv: usize) -> &mut [i8] {
        let base = (layer * N_KV_HEADS + kv) * self.cap * HEAD_DIM;
        &mut self.v[base..base + self.cap * HEAD_DIM]
    }

    #[inline]
    pub fn k_scale_head(&self, layer: usize, kv: usize) -> &[f32] {
        let base = (layer * N_KV_HEADS + kv) * self.cap;
        &self.k_scale[base..base + self.cap]
    }

    #[inline]
    pub fn v_scale_head(&self, layer: usize, kv: usize) -> &[f32] {
        let base = (layer * N_KV_HEADS + kv) * self.cap;
        &self.v_scale[base..base + self.cap]
    }

    #[inline]
    pub fn k_scale_head_mut(&mut self, layer: usize, kv: usize) -> &mut [f32] {
        let base = (layer * N_KV_HEADS + kv) * self.cap;
        &mut self.k_scale[base..base + self.cap]
    }

    #[inline]
    pub fn v_scale_head_mut(&mut self, layer: usize, kv: usize) -> &mut [f32] {
        let base = (layer * N_KV_HEADS + kv) * self.cap;
        &mut self.v_scale[base..base + self.cap]
    }

    #[inline]
    pub fn max_blocks(&self) -> usize {
        (self.cap + 15) / 16
    }

    #[inline]
    pub fn v_packed_head(&self, layer: usize, kv: usize) -> &[i8] {
        let nb = self.max_blocks();
        let base = (layer * N_KV_HEADS + kv) * nb * 2048;
        &self.v_packed[base..base + nb * 2048]
    }

    #[inline]
    fn box_base(&self, layer: usize, kv: usize, page: usize) -> usize {
        ((layer * N_KV_HEADS + kv) * self.n_pages() + page) * HEAD_DIM
    }

    #[inline]
    pub fn page_box(&self, layer: usize, kv: usize, page: usize) -> (&[i8], &[i8]) {
        let base = self.box_base(layer, kv, page);
        (&self.k_min[base..base + HEAD_DIM], &self.k_max[base..base + HEAD_DIM])
    }

    #[inline]
    pub fn page_scale_at(&self, layer: usize, kv: usize, page: usize) -> f32 {
        let idx = (layer * N_KV_HEADS + kv) * self.n_pages() + page;
        self.page_scale[idx]
    }

    /// Incrementally update the 64-token page bounding box for one K vector.
    #[inline]
    pub fn update_k_page(&mut self, layer: usize, kv: usize, pos: usize, codes: &[i8], k_scale: f32) {
        let page = pos / KV_PAGE_TOKENS;
        let base = self.box_base(layer, kv, page);
        let psidx = (layer * N_KV_HEADS + kv) * self.n_pages() + page;
        if k_scale > self.page_scale[psidx] {
            self.page_scale[psidx] = k_scale;
        }
        #[cfg(target_arch = "x86_64")]
        {
            if crate::cpu_ops::has_avx2() {
                unsafe {
                    update_box_avx(
                        self.k_min.as_mut_ptr().add(base),
                        self.k_max.as_mut_ptr().add(base),
                        codes.as_ptr(),
                    );
                }
                return;
            }
        }
        for d in 0..HEAD_DIM {
            let c = codes[d];
            if c < self.k_min[base + d] {
                self.k_min[base + d] = c;
            }
            if c > self.k_max[base + d] {
                self.k_max[base + d] = c;
            }
        }
    }

    /// Insert one token's signed INT8 V codes into the packed block layout.
    #[inline]
    pub fn pack_v_token(&mut self, layer: usize, kv: usize, pos: usize, codes: &[i8]) {
        debug_assert_eq!(codes.len(), HEAD_DIM);
        let nb = self.max_blocks();
        let block = pos / 16;
        let tl = pos % 16;
        let kg = tl / 4;
        let t_in_g = tl % 4;
        let base = ((layer * N_KV_HEADS + kv) * nb + block) * 2048;
        for d in 0..HEAD_DIM {
            let dg = d / 8;
            let dl = d % 8;
            let off = base + (kg * 16 + dg) * 32 + dl * 4 + t_in_g;
            self.v_packed[off] = codes[d];
        }
    }

    pub fn set_token(
        &mut self,
        layer: usize,
        kv: usize,
        pos: usize,
        k_codes: &[i8],
        k_scale: f32,
        v_codes: &[i8],
        v_scale: f32,
    ) {
        assert!(pos < self.cap);
        let off = pos * HEAD_DIM;
        self.k_head_mut(layer, kv)[off..off + HEAD_DIM].copy_from_slice(k_codes);
        self.v_head_mut(layer, kv)[off..off + HEAD_DIM].copy_from_slice(v_codes);
        self.k_scale_head_mut(layer, kv)[pos] = k_scale;
        self.v_scale_head_mut(layer, kv)[pos] = v_scale;
        self.update_k_page(layer, kv, pos, k_codes, k_scale);
    }

    /// Reallocate to an exact new token capacity, preserving positions `< keep_pos`.
    pub fn resize_cap(&mut self, new_cap: usize, keep_pos: usize) {
        let new_cap = new_cap.max(keep_pos.max(8)).min(self.max_ctx.max(8));
        if new_cap == self.cap {
            return;
        }
        let old_cap = self.cap;
        let old_pages = self.n_pages();
        let old_nb = self.max_blocks();
        let old_k = std::mem::take(&mut self.k);
        let old_v = std::mem::take(&mut self.v);
        let old_ks = std::mem::take(&mut self.k_scale);
        let old_vs = std::mem::take(&mut self.v_scale);
        let old_vp = std::mem::take(&mut self.v_packed);
        let old_min = std::mem::take(&mut self.k_min);
        let old_max = std::mem::take(&mut self.k_max);
        let old_ps = std::mem::take(&mut self.page_scale);
        let max_ctx = self.max_ctx;
        let sparse_threshold = self.sparse_threshold;
        let sparse_pages = self.sparse_pages;
        *self = KvCache::new_lazy(max_ctx, new_cap);
        self.max_ctx = max_ctx;
        self.sparse_threshold = sparse_threshold;
        self.sparse_pages = sparse_pages;
        let copy_pos = keep_pos.min(old_cap).min(new_cap);
        let new_nb = self.max_blocks();
        let copy_blocks = ((copy_pos + 15) / 16).min(old_nb).min(new_nb);
        let copy_pages = ((copy_pos + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS)
            .min(old_pages)
            .min(self.n_pages());
        for l in 0..N_ATTN_LAYERS {
            for kvh in 0..N_KV_HEADS {
                let ob = (l * N_KV_HEADS + kvh) * old_cap * HEAD_DIM;
                let nb = (l * N_KV_HEADS + kvh) * new_cap * HEAD_DIM;
                self.k[nb..nb + copy_pos * HEAD_DIM]
                    .copy_from_slice(&old_k[ob..ob + copy_pos * HEAD_DIM]);
                self.v[nb..nb + copy_pos * HEAD_DIM]
                    .copy_from_slice(&old_v[ob..ob + copy_pos * HEAD_DIM]);
                let os = (l * N_KV_HEADS + kvh) * old_cap;
                let ns = (l * N_KV_HEADS + kvh) * new_cap;
                self.k_scale[ns..ns + copy_pos].copy_from_slice(&old_ks[os..os + copy_pos]);
                self.v_scale[ns..ns + copy_pos].copy_from_slice(&old_vs[os..os + copy_pos]);
                if copy_blocks > 0 {
                    let obp = ((l * N_KV_HEADS + kvh) * old_nb) * 2048;
                    let nbp = ((l * N_KV_HEADS + kvh) * new_nb) * 2048;
                    let nbytes = copy_blocks * 2048;
                    self.v_packed[nbp..nbp + nbytes]
                        .copy_from_slice(&old_vp[obp..obp + nbytes]);
                }
                if copy_pages > 0 {
                    let obx = ((l * N_KV_HEADS + kvh) * old_pages) * HEAD_DIM;
                    let nbx = ((l * N_KV_HEADS + kvh) * self.n_pages()) * HEAD_DIM;
                    let nbytes = copy_pages * HEAD_DIM;
                    self.k_min[nbx..nbx + nbytes]
                        .copy_from_slice(&old_min[obx..obx + nbytes]);
                    self.k_max[nbx..nbx + nbytes]
                        .copy_from_slice(&old_max[obx..obx + nbytes]);
                    let op = (l * N_KV_HEADS + kvh) * old_pages;
                    let np = (l * N_KV_HEADS + kvh) * self.n_pages();
                    self.page_scale[np..np + copy_pages]
                        .copy_from_slice(&old_ps[op..op + copy_pages]);
                }
            }
        }
    }

    pub fn resize_ctx(&mut self, new_max_ctx: usize, keep_pos: usize) {
        let new_max_ctx = new_max_ctx.max(keep_pos.max(8));
        self.max_ctx = new_max_ctx;
        if self.cap > new_max_ctx {
            self.resize_cap(new_max_ctx, keep_pos);
        }
    }
}

#[derive(Clone, Debug)]
pub struct ModelState {
    /// `[mamba_layer][3][6144]` f32 depthwise conv history (oldest..newest).
    pub conv_state: Vec<f32>,
    /// `[mamba_layer][64][64][128]` f32 SSM state.
    pub ssm_state: Vec<f32>,
    pub kv: KvCache,
    /// All tokens already consumed (prompt + generated) for this cache state.
    pub tokens: Vec<u32>,
    /// Number of positions consumed; equals `tokens.len()`.
    pub pos: usize,
}

impl ModelState {
    pub fn new(max_ctx: usize) -> Self {
        let conv_state = vec![0f32; N_MAMBA_LAYERS * CONV_STATE_PER_LAYER];
        let ssm_state = vec![0f32; N_MAMBA_LAYERS * SSM_STATE_PER_LAYER];
        advise_hugepage_slice(&conv_state);
        advise_hugepage_slice(&ssm_state);
        Self {
            conv_state,
            ssm_state,
            kv: KvCache::new_lazy(max_ctx, KV_INIT_CAP),
            tokens: Vec::new(),
            pos: 0,
        }
    }

    pub fn with_max_ctx(max_ctx: usize) -> Self {
        Self::new(max_ctx)
    }

    pub fn max_ctx(&self) -> usize {
        self.kv.max_ctx
    }

    pub fn new_with_init_cap(max_ctx: usize, init_cap: usize) -> Self {
        let conv_state = vec![0f32; N_MAMBA_LAYERS * CONV_STATE_PER_LAYER];
        let ssm_state = vec![0f32; N_MAMBA_LAYERS * SSM_STATE_PER_LAYER];
        advise_hugepage_slice(&conv_state);
        advise_hugepage_slice(&ssm_state);
        Self {
            conv_state,
            ssm_state,
            kv: KvCache::new_lazy(max_ctx, init_cap),
            tokens: Vec::new(),
            pos: 0,
        }
    }

    pub fn reset(&mut self) {
        self.conv_state.fill(0.0);
        self.ssm_state.fill(0.0);
        self.kv.k.fill(0);
        self.kv.v.fill(0);
        self.kv.k_scale.fill(0.0);
        self.kv.v_scale.fill(0.0);
        self.kv.v_packed.fill(0);
        self.kv.k_min.fill(127);
        self.kv.k_max.fill(-127);
        self.kv.page_scale.fill(0.0);
        self.tokens.clear();
        self.pos = 0;
    }

    /// Resize the logical max context, preserving the live prefix.
    pub fn set_max_ctx(&mut self, max_ctx: usize) {
        let keep = self.pos.min(max_ctx.saturating_sub(1));
        self.kv.resize_ctx(max_ctx, keep);
        self.tokens.truncate(keep);
        self.pos = keep;
    }

    pub fn kv_cap(&self) -> usize {
        self.kv.cap
    }

    /// Lazily grow the allocated KV capacity so positions `< needed` fit.
    pub fn ensure_ctx(&mut self, needed: usize) {
        let needed = needed.min(self.kv.max_ctx);
        if needed <= self.kv.cap {
            return;
        }
        let max_ctx = self.kv.max_ctx;
        let mut c = self.kv.cap.max(KV_INIT_CAP);
        while c < needed {
            c = if c < 32768 { c * 2 } else { c + 32768 };
        }
        let new_cap = c.min(max_ctx).max(needed);
        let keep = self.pos;
        self.kv.resize_cap(new_cap, keep);
    }

    /// Shrink KV allocation down to fit the live prefix (min 4096 when allowed).
    pub fn shrink_kv(&mut self) {
        let desired = {
            let mut c = KV_INIT_CAP;
            while c < self.pos {
                c = if c < 32768 { c * 2 } else { c + 32768 };
            }
            c.min(self.kv.max_ctx).max(self.pos).max(8)
        };
        if desired < self.kv.cap {
            let keep = self.pos;
            self.kv.resize_cap(desired, keep);
        }
    }

    pub fn set_sparse(&mut self, threshold: usize, pages: usize) {
        self.kv.sparse_threshold = threshold;
        self.kv.sparse_pages = pages;
    }

    /// Clone a prefix `len` tokens (shallow-sized KV copy, not full capacity)
    /// used when forking a checkpoint from a pinned slot.
    pub fn clone_prefix(&self, len: usize) -> ModelState {
        let len = len.min(self.pos).min(self.tokens.len());
        let max_ctx = self.kv.max_ctx;
        let desired = {
            let mut c = KV_INIT_CAP.min(max_ctx).max(8);
            while c < len {
                c = if c < 32768 { c * 2 } else { c + 32768 };
            }
            c.min(max_ctx).max(len)
        };
        let mut kv = KvCache::new_lazy(max_ctx, desired);
        kv.sparse_threshold = self.kv.sparse_threshold;
        kv.sparse_pages = self.kv.sparse_pages;
        let old_nb = self.kv.max_blocks();
        let new_nb = kv.max_blocks();
        let blocks = (len + 15) / 16;
        let pages = (len + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS;
        for l in 0..N_ATTN_LAYERS {
            for kvh in 0..N_KV_HEADS {
                let src = &self.kv;
                let ob = (l * N_KV_HEADS + kvh) * src.cap * HEAD_DIM;
                let nb = (l * N_KV_HEADS + kvh) * desired * HEAD_DIM;
                kv.k[nb..nb + len * HEAD_DIM]
                    .copy_from_slice(&src.k[ob..ob + len * HEAD_DIM]);
                kv.v[nb..nb + len * HEAD_DIM]
                    .copy_from_slice(&src.v[ob..ob + len * HEAD_DIM]);
                let os = (l * N_KV_HEADS + kvh) * src.cap;
                let ns = (l * N_KV_HEADS + kvh) * desired;
                kv.k_scale[ns..ns + len].copy_from_slice(&src.k_scale[os..os + len]);
                kv.v_scale[ns..ns + len].copy_from_slice(&src.v_scale[os..os + len]);
                if blocks > 0 {
                    let obp = ((l * N_KV_HEADS + kvh) * old_nb) * 2048;
                    let nbp = ((l * N_KV_HEADS + kvh) * new_nb) * 2048;
                    let nbytes = blocks.min(old_nb) * 2048;
                    kv.v_packed[nbp..nbp + nbytes]
                        .copy_from_slice(&src.v_packed[obp..obp + nbytes]);
                }
                if pages > 0 {
                    let obx = ((l * N_KV_HEADS + kvh) * src.n_pages()) * HEAD_DIM;
                    let nbx = ((l * N_KV_HEADS + kvh) * kv.n_pages()) * HEAD_DIM;
                    let nbytes = pages * HEAD_DIM;
                    kv.k_min[nbx..nbx + nbytes]
                        .copy_from_slice(&src.k_min[obx..obx + nbytes]);
                    kv.k_max[nbx..nbx + nbytes]
                        .copy_from_slice(&src.k_max[obx..obx + nbytes]);
                    let op = (l * N_KV_HEADS + kvh) * src.n_pages();
                    let np = (l * N_KV_HEADS + kvh) * kv.n_pages();
                    kv.page_scale[np..np + pages]
                        .copy_from_slice(&src.page_scale[op..op + pages]);
                }
            }
        }
        ModelState {
            conv_state: self.conv_state.clone(),
            ssm_state: self.ssm_state.clone(),
            kv,
            tokens: self.tokens[..len].to_vec(),
            pos: len,
        }
    }

    #[inline]
    pub fn conv_layer_mut(&mut self, mamba_idx: usize) -> &mut [f32] {
        let off = mamba_idx * CONV_STATE_PER_LAYER;
        &mut self.conv_state[off..off + CONV_STATE_PER_LAYER]
    }

    #[inline]
    pub fn ssm_layer_mut(&mut self, mamba_idx: usize) -> &mut [f32] {
        let off = mamba_idx * SSM_STATE_PER_LAYER;
        &mut self.ssm_state[off..off + SSM_STATE_PER_LAYER]
    }

    #[inline]
    pub fn mamba_layer_mut(&mut self, mamba_idx: usize) -> (&mut [f32], &mut [f32]) {
        let coff = mamba_idx * CONV_STATE_PER_LAYER;
        let soff = mamba_idx * SSM_STATE_PER_LAYER;
        (
            &mut self.conv_state[coff..coff + CONV_STATE_PER_LAYER],
            &mut self.ssm_state[soff..soff + SSM_STATE_PER_LAYER],
        )
    }
}

/// Compute automatic multi-point Mamba-2 checkpoint target positions.
/// `full_tokens` is the complete token history `[0..end]`, `base` is the
/// number of already-consumed tokens and `end = base + suffix_len`.
pub fn checkpoint_targets(full_tokens: &[u32], base: usize, end: usize) -> Vec<usize> {
    let mut targets: Vec<usize> = Vec::new();
    if let Some(idx) = full_tokens.iter().position(|&t| t == 11) {
        let cp = idx + 1;
        if cp >= 128 && cp > base && cp < end {
            targets.push(cp);
        }
    }
    let mut m = ((base / 2048) + 1) * 2048;
    while m < end {
        targets.push(m);
        m += 2048;
    }
    targets.sort_unstable();
    targets.dedup();
    targets
}

/// Lightweight Mamba-2 (conv + SSM) snapshot at a prefix boundary. The GQA
/// KV cache for positions `< len` lives in the owning slot state, so restoring
/// a checkpoint only needs to restore these recurrent tensors.
#[derive(Clone, Debug)]
pub struct MambaCheckpoint {
    pub len: usize,
    pub conv: Vec<f32>,
    pub ssm: Vec<f32>,
    /// Optional logits produced for the last token at `len` (allows a 100%
    /// cached-prefix repeat to decode immediately without re-running prefill).
    pub logits: Option<Vec<f32>>,
}

impl MambaCheckpoint {
    pub fn capture(state: &ModelState, logits: Option<Vec<f32>>) -> Self {
        Self {
            len: state.pos,
            conv: state.conv_state.clone(),
            ssm: state.ssm_state.clone(),
            logits,
        }
    }
}

/// Cached session slot.
pub struct CacheSlot {
    pub tokens: Vec<u32>,
    pub state: ModelState,
    /// Saved checkpoints at prompt / turn boundaries.
    pub checkpoints: Vec<MambaCheckpoint>,
    pub pinned: bool,
    pub last_used: u64,
    pub last_used_ms: u64,
    pub hits: u64,
    pub evictions: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResumeKind {
    ExactSlot,
    Checkpoint,
}

#[derive(Clone, Copy, Debug)]
pub struct ResumeCandidate {
    pub slot: usize,
    /// Checkpoint index for `Checkpoint`, or `usize::MAX` for exact slot tail.
    pub checkpoint: Option<usize>,
    pub matched_len: usize,
    pub kind: ResumeKind,
}

/// Multi-slot prefix cache.
///
/// The largest cached prefix slot is automatically protected from eviction so
/// small background requests (e.g. ~500-token title generation) never evict a
/// long-context foreground slot.
pub struct PrefixCache {
    pub max_slots: usize,
    pub max_ctx: usize,
    pub max_checkpoints_per_slot: usize,
    pub max_checkpoints_pinned: usize,
    pub max_checkpoints_unpinned: usize,
    pub kv_budget_mb: usize,
    pub forks: u64,
    pub slots: Vec<CacheSlot>,
    pub disk_cache: Option<NvmePrefixCache>,
    pub model_fingerprint: u64,
    pub disk_cache_hits: u64,
    pub disk_cache_saves: u64,
    pub last_disk_restore_ms: f64,
    tick: u64,
}

#[derive(Debug)]
pub struct Acquired {
    pub state: ModelState,
    pub logits: Option<Vec<f32>>,
    pub matched_len: usize,
    /// Slot to update in place when the request finishes.
    pub slot: Option<usize>,
    pub source_slot: Option<usize>,
    pub forked: bool,
    pub checkpoint_index: Option<usize>,
    pub exact: bool,
}

impl PrefixCache {
    pub fn new(max_slots: usize, max_ctx: usize) -> Self {
        Self {
            max_slots: max_slots.max(1),
            max_ctx,
            max_checkpoints_per_slot: MAX_CHECKPOINTS_UNPINNED,
            max_checkpoints_pinned: MAX_CHECKPOINTS_PINNED,
            max_checkpoints_unpinned: MAX_CHECKPOINTS_UNPINNED,
            kv_budget_mb: KV_BUDGET_MB_DEFAULT,
            forks: 0,
            slots: Vec::new(),
            disk_cache: None,
            model_fingerprint: 0,
            disk_cache_hits: 0,
            disk_cache_saves: 0,
            last_disk_restore_ms: 0.0,
            tick: 0,
        }
    }

    pub fn set_kv_budget_mb(&mut self, mb: usize) {
        self.kv_budget_mb = mb;
    }

    /// Enable the persistent NVMe prefix cache for this model fingerprint.
    pub fn set_disk_cache(&mut self, cache: NvmePrefixCache, model_fingerprint: u64) {
        self.disk_cache = Some(cache);
        self.model_fingerprint = model_fingerprint;
    }

    pub fn disk_cache_entries(&self) -> usize {
        self.disk_cache.as_ref().map(|c| c.entry_count()).unwrap_or(0)
    }

    pub fn disk_cache_mb(&self) -> f64 {
        self.disk_cache
            .as_ref()
            .map(|c| c.disk_usage_bytes() as f64 / (1024.0 * 1024.0))
            .unwrap_or(0.0)
    }

    /// Persist a full state checkpoint to NVMe if configured (skips existing
    /// entries; refreshes LRU mtime on reuse). Returns true if written.
    pub fn disk_save_checkpoint(&mut self, state: &ModelState, logits: Option<&[f32]>) -> bool {
        let fp = self.model_fingerprint;
        let pos = state.pos.min(state.tokens.len());
        if pos == 0 {
            return false;
        }
        let logits = logits.filter(|l| l.len() == crate::nvme_cache::VOCAB_SIZE);
        let hash = crate::nvme_cache::hash_prefix(fp, &state.tokens[..pos]);
        let Some(nvme) = self.disk_cache.as_mut() else {
            return false;
        };
        if nvme.has_complete(hash, logits.is_some()) {
            return false;
        }
        let ckpt = NvmeCheckpoint::from_state(state, fp, logits);
        match nvme.save_if_missing(&ckpt) {
            Ok(Some(_)) => {
                self.disk_cache_saves += 1;
                true
            }
            Ok(None) => false,
            Err(_) => false,
        }
    }

    /// Try to restore a strictly longer prefix from the NVMe cache into a
    /// free/unpinned slot. Returns `None` on miss (zero disk I/O) or when RAM
    /// already has an equal-or-longer prefix.
    fn try_acquire_disk(&mut self, tokens: &[u32], ram_len: usize) -> Option<Acquired> {
        let nvme = self.disk_cache.as_ref()?;
        let sys_boundary = tokens
            .iter()
            .position(|&t| t == 11)
            .map(|i| i + 1)
            .filter(|&p| p >= 128);
        let (pos, hash) = nvme.find_best_prefix(
            self.model_fingerprint,
            tokens,
            DEFAULT_STRIDE,
            sys_boundary,
        )?;
        if pos <= ram_len || pos == 0 || pos > self.max_ctx || pos > tokens.len() {
            return None;
        }
        let t0 = std::time::Instant::now();
        let loaded = match nvme.load_hash(hash, self.model_fingerprint, &tokens[..pos]) {
            Ok(c) => c,
            Err(_) => {
                if let Some(n) = self.disk_cache.as_mut() {
                    n.invalidate(hash);
                }
                return None;
            }
        };
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mut st = ModelState::new(self.max_ctx);
        let logits = loaded.apply_to_state(&mut st);
        let mut matched_len = pos;
        let mut logits_out = if pos == tokens.len() { logits } else { None };
        if logits_out.is_none() && matched_len == tokens.len() && matched_len > 0 {
            // Exact-length hit without saved logits: re-run the last token.
            matched_len -= 1;
            st.tokens.truncate(matched_len);
            st.pos = matched_len;
        }
        if matched_len == 0 {
            return None;
        }
        self.disk_cache_hits += 1;
        self.last_disk_restore_ms = elapsed_ms;
        let exact = matched_len == tokens.len() && logits_out.is_some();
        if matched_len != pos {
            logits_out = None;
        }
        let slot_tokens = st.tokens.clone();
        let tick = self.next_tick();
        let target = if self.slots.len() < self.max_slots {
            Some(self.slots.len())
        } else {
            self.find_fork_target(usize::MAX)
        };
        let slot = match target {
            Some(target) => {
                let new_slot = CacheSlot {
                    tokens: slot_tokens,
                    state: st.clone(),
                    checkpoints: Vec::new(),
                    pinned: false,
                    last_used: tick,
                    last_used_ms: 0,
                    hits: 0,
                    evictions: 0,
                };
                if target == self.slots.len() {
                    self.slots.push(new_slot);
                } else {
                    let ev = self.slots[target].evictions;
                    let mut ns = new_slot;
                    ns.evictions = ev + 1;
                    self.slots[target] = ns;
                }
                Some(target)
            }
            None => None,
        };
        self.enforce_kv_budget();
        Some(Acquired {
            state: st,
            logits: logits_out,
            matched_len,
            slot,
            source_slot: slot,
            forked: false,
            checkpoint_index: None,
            exact,
        })
    }

    /// Longest reusable prefix across exact tails and all checkpoint points,
    /// then acquire it for a request. When a pinned slot's interior checkpoint
    /// matches, fork into a free/unpinned slot so the pinned tail is preserved.
    pub fn acquire(&mut self, tokens: &[u32]) -> Acquired {
        let ram = self.find_resume(tokens);
        let ram_len = ram.map(|c| c.matched_len).unwrap_or(0);
        if let Some(acq) = self.try_acquire_disk(tokens, ram_len) {
            return acq;
        }
        let Some(cand) = ram else {
            let mut st = ModelState::new(self.max_ctx);
            let _ = &mut st;
            return Acquired {
                state: st,
                logits: None,
                matched_len: 0,
                slot: None,
                source_slot: None,
                forked: false,
                checkpoint_index: None,
                exact: false,
            };
        };
        let slot_len = self.slots[cand.slot].tokens.len();
        let pinned = self.slots[cand.slot].pinned;
        let interior = cand.matched_len < slot_len;
        if cand.kind == ResumeKind::Checkpoint && pinned && interior {
            if let Some(target) = self.find_fork_target(cand.slot) {
                let (st, logits) = self.build_fork(cand, target);
                self.forks += 1;
                return Acquired {
                    state: st,
                    logits,
                    matched_len: cand.matched_len,
                    slot: Some(target),
                    source_slot: Some(cand.slot),
                    forked: true,
                    checkpoint_index: cand.checkpoint,
                    exact: false,
                };
            }
        }
        let (st, logits) = self.resume_with_logits(cand);
        Acquired {
            state: st,
            logits,
            matched_len: cand.matched_len,
            slot: Some(cand.slot),
            source_slot: Some(cand.slot),
            forked: false,
            checkpoint_index: cand.checkpoint,
            exact: cand.kind == ResumeKind::ExactSlot,
        }
    }

    fn find_fork_target(&self, exclude: usize) -> Option<usize> {
        if self.slots.len() < self.max_slots {
            return Some(self.slots.len());
        }
        let mut best: Option<(usize, u64)> = None;
        for (i, s) in self.slots.iter().enumerate() {
            if i == exclude || s.pinned {
                continue;
            }
            match best {
                Some((_, t)) if t <= s.last_used => {}
                _ => best = Some((i, s.last_used)),
            }
        }
        best.map(|(i, _)| i)
    }

    fn build_fork(&mut self, cand: ResumeCandidate, target: usize) -> (ModelState, Option<Vec<f32>>) {
        let (mut st, mut logits, cps, src_last_ms) = {
            let src = &self.slots[cand.slot];
            let mut st = src.state.clone_prefix(cand.matched_len);
            let mut logits = None;
            if let Some(ci) = cand.checkpoint {
                let ck = &src.checkpoints[ci];
                st.conv_state.clone_from(&ck.conv);
                st.ssm_state.clone_from(&ck.ssm);
                logits = ck.logits.clone();
            }
            st.tokens.truncate(cand.matched_len);
            st.pos = cand.matched_len;
            let cps: Vec<MambaCheckpoint> = src
                .checkpoints
                .iter()
                .filter(|c| c.len <= cand.matched_len)
                .cloned()
                .collect();
            (st, logits, cps, src.last_used_ms)
        };
        let _ = (&mut st, &mut logits);
        let tokens = st.tokens.clone();
        let tick = self.next_tick();
        let new_slot = CacheSlot {
            tokens,
            state: st.clone(),
            checkpoints: cps,
            pinned: false,
            last_used: tick,
            last_used_ms: src_last_ms,
            hits: 0,
            evictions: 0,
        };
        if target == self.slots.len() {
            self.slots.push(new_slot);
        } else {
            let ev = self.slots[target].evictions;
            let mut ns = new_slot;
            ns.evictions = ev + 1;
            self.slots[target] = ns;
        }
        self.touch(cand.slot);
        self.enforce_kv_budget();
        (st, logits)
    }

    /// Shrink/evict unpinned slots if total KV allocation exceeds budget.
    pub fn enforce_kv_budget(&mut self) {
        let budget = self.kv_budget_mb.saturating_mul(1024 * 1024);
        if budget == 0 {
            return;
        }
        let mut total: usize = self.slots.iter().map(|s| s.state.kv.bytes_core()).sum();
        if total <= budget {
            return;
        }
        for i in 0..self.slots.len() {
            if self.slots[i].pinned {
                continue;
            }
            if self.slots[i].state.kv.cap > KV_INIT_CAP {
                self.slots[i].state.shrink_kv();
            }
            total = self.slots.iter().map(|x| x.state.kv.bytes_core()).sum::<usize>();
            if total <= budget {
                return;
            }
        }
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    fn next_tick(&mut self) -> u64 {
        self.tick += 1;
        self.tick
    }

    /// Longest slot that is a prefix of `tokens` (i.e. can be extended).
    pub fn find_prefix(&self, tokens: &[u32]) -> Option<(usize, usize)> {
        let mut best: Option<(usize, usize)> = None;
        for (i, s) in self.slots.iter().enumerate() {
            let n = s.tokens.len();
            if n == 0 || n > tokens.len() {
                continue;
            }
            if tokens[..n] == s.tokens[..] {
                match best {
                    Some((_, bn)) if bn >= n => {}
                    _ => best = Some((i, n)),
                }
            }
        }
        best
    }

    /// Best resumable match across exact tails and saved checkpoints.
    pub fn find_resume(&self, tokens: &[u32]) -> Option<ResumeCandidate> {
        let mut best: Option<ResumeCandidate> = None;
        for (si, slot) in self.slots.iter().enumerate() {
            let n = slot.tokens.len();
            if n > 0 && n <= tokens.len() && tokens[..n] == slot.tokens[..] {
                let cand = ResumeCandidate {
                    slot: si,
                    checkpoint: None,
                    matched_len: n,
                    kind: ResumeKind::ExactSlot,
                };
                if best.map_or(true, |b| cand.matched_len > b.matched_len) {
                    best = Some(cand);
                }
            }
            for (ci, ck) in slot.checkpoints.iter().enumerate() {
                let n = ck.len;
                if n == 0 || n > tokens.len() || n > slot.tokens.len() {
                    continue;
                }
                if tokens[..n] == slot.tokens[..n] {
                    let cand = ResumeCandidate {
                        slot: si,
                        checkpoint: Some(ci),
                        matched_len: n,
                        kind: ResumeKind::Checkpoint,
                    };
                    if best.map_or(true, |b| cand.matched_len > b.matched_len) {
                        best = Some(cand);
                    }
                }
            }
        }
        best
    }

    pub fn resume_state(&mut self, cand: ResumeCandidate) -> ModelState {
        self.resume_with_logits(cand).0
    }

    /// Resume a slot and return `(state, optional cached logits)`.
    pub fn resume_with_logits(&mut self, cand: ResumeCandidate) -> (ModelState, Option<Vec<f32>>) {
        let slot = &self.slots[cand.slot];
        let mut st = slot.state.clone();
        let mut logits = None;
        if let Some(ci) = cand.checkpoint {
            let ck = &slot.checkpoints[ci];
            st.conv_state.clone_from(&ck.conv);
            st.ssm_state.clone_from(&ck.ssm);
            logits = ck.logits.clone();
        }
        // Defensive: state must correspond exactly to matched_len.
        st.tokens.truncate(cand.matched_len);
        st.pos = cand.matched_len;
        self.touch(cand.slot);
        (st, logits)
    }

    /// Record a cache hit on a slot (with wall-clock timestamp for HUD).
    pub fn record_hit(&mut self, slot: usize, now_ms: u64) {
        if let Some(s) = self.slots.get_mut(slot) {
            s.hits += 1;
            s.last_used_ms = now_ms;
        }
        self.touch(slot);
    }

    pub fn record_use(&mut self, slot: usize, now_ms: u64) {
        if let Some(s) = self.slots.get_mut(slot) {
            s.last_used_ms = now_ms;
        }
        self.touch(slot);
    }

    pub fn touch(&mut self, slot: usize) {
        let t = self.next_tick();
        if let Some(s) = self.slots.get_mut(slot) {
            s.last_used = t;
        }
    }

    /// Explicitly pin a slot (or unpin).
    pub fn set_pinned(&mut self, slot: usize, pinned: bool) {
        if let Some(s) = self.slots.get_mut(slot) {
            s.pinned = pinned;
        }
    }

    /// Largest cached prefix slot index.
    pub fn largest_slot(&self) -> Option<usize> {
        self.slots
            .iter()
            .enumerate()
            .max_by_key(|(i, s)| (s.tokens.len(), std::cmp::Reverse(*i)))
            .map(|(i, _)| i)
    }

    /// Pin the largest cached prefix slot (auto-protection helper).
    pub fn pin_largest(&mut self) -> Option<usize> {
        let idx = self.largest_slot()?;
        if let Some(s) = self.slots.get_mut(idx) {
            s.pinned = true;
        }
        Some(idx)
    }

    pub fn slot_tokens(&self, slot: usize) -> &[u32] {
        &self.slots[slot].tokens
    }

    pub fn slot_max_ctx(&self, slot: usize) -> usize {
        self.slots[slot].state.max_ctx()
    }

    /// Save an automatic lightweight checkpoint (at a turn boundary) for a slot.
    pub fn save_checkpoint(&mut self, slot_idx: usize) {
        if slot_idx >= self.slots.len() {
            return;
        }
        let cp = MambaCheckpoint::capture(&self.slots[slot_idx].state, None);
        self.push_checkpoint(slot_idx, cp);
    }

    /// Add (or replace) a prompt-boundary checkpoint with captured logits.
    pub fn add_checkpoint(&mut self, slot_idx: usize, cp: MambaCheckpoint) {
        if slot_idx >= self.slots.len() {
            return;
        }
        self.push_checkpoint(slot_idx, cp);
    }

    fn push_checkpoint(&mut self, slot_idx: usize, cp: MambaCheckpoint) {
        let pinned = self.slots[slot_idx].pinned;
        let max_cp = if pinned {
            self.max_checkpoints_pinned
                .max(self.max_checkpoints_unpinned)
                .max(1)
        } else {
            self.max_checkpoints_unpinned.max(1)
        };
        let cps = &mut self.slots[slot_idx].checkpoints;
        if let Some(pos) = cps.iter().position(|c| c.len == cp.len) {
            cps[pos] = cp;
        } else {
            cps.push(cp);
            while cps.len() > max_cp {
                // Preserve the earliest (system-prompt boundary) checkpoint,
                // evict the oldest interior stride checkpoint.
                if cps.len() > 2 {
                    cps.remove(1);
                } else {
                    cps.remove(0);
                }
            }
        }
    }

    /// Highest checkpoint token length for a slot (0 if none).
    pub fn checkpoint_tokens(&self, slot: usize) -> usize {
        self.slots
            .get(slot)
            .map(|s| s.checkpoints.iter().map(|c| c.len).max().unwrap_or(0))
            .unwrap_or(0)
    }

    pub fn checkpoint_count(&self, slot: usize) -> usize {
        self.slots.get(slot).map(|s| s.checkpoints.len()).unwrap_or(0)
    }

    pub fn total_checkpoints(&self) -> usize {
        self.slots.iter().map(|s| s.checkpoints.len()).sum()
    }

    fn is_turn_boundary_token(tok: u32) -> bool {
        // <|im_end|> = 11, </s> = 2, <tool_call> boundaries = 14/15
        matches!(tok, 2 | 11 | 14 | 15)
    }

    /// Choose an eviction victim, protecting pinned slots and the largest
    /// cached prefix slot. Prefers the least-recently-used non-protected slot.
    fn choose_victim(&mut self) -> Option<usize> {
        if self.slots.is_empty() {
            return None;
        }
        let largest = self.largest_slot();
        let largest_len = largest.map(|i| self.slots[i].tokens.len()).unwrap_or(0);
        // First candidate: unpinned, non-largest, LRU.
        let mut best: Option<(usize, u64)> = None;
        for (i, s) in self.slots.iter().enumerate() {
            if s.pinned {
                continue;
            }
            if Some(i) == largest && largest_len > 0 {
                continue;
            }
            match best {
                Some((_, t)) if t <= s.last_used => {}
                _ => best = Some((i, s.last_used)),
            }
        }
        if let Some((i, _)) = best {
            return Some(i);
        }
        // Next: largest slot itself if unpinned (single-slot cache case).
        if let Some(i) = largest {
            if !self.slots[i].pinned {
                return Some(i);
            }
        }
        // Never evict a pinned slot unless every slot is pinned; then fall
        // back to the shortest one.
        self.slots
            .iter()
            .enumerate()
            .filter(|(_, s)| !s.pinned)
            .min_by_key(|(_, s)| s.tokens.len())
            .map(|(i, _)| i)
            .or_else(|| {
                self.slots
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, s)| s.tokens.len())
                    .map(|(i, _)| i)
            })
    }

    /// Insert (or replace) a session state. Automatically checkpoints states
    /// ending at a chat turn boundary. Returns the slot index.
    pub fn insert(&mut self, state: ModelState) -> usize {
        self.insert_tracked(state).0
    }

    /// Insert a state and report `(slot_index, evicted_slot)`.
    pub fn insert_tracked(&mut self, mut state: ModelState) -> (usize, Option<usize>) {
        // Reclaim overly large KV capacity on non-pinned short states.
        if !state.tokens.is_empty() && state.kv.cap > 16384 && state.pos <= 16384 {
            state.shrink_kv();
        }
        let tokens = state.tokens.clone();
        let tick = self.next_tick();
        let (idx, evicted) = if self.slots.len() < self.max_slots {
            let idx = self.slots.len();
            self.slots.push(CacheSlot {
                tokens,
                state,
                checkpoints: Vec::new(),
                pinned: false,
                last_used: tick,
                last_used_ms: 0,
                hits: 0,
                evictions: 0,
            });
            (idx, None)
        } else {
            let victim = self.choose_victim().unwrap_or(0);
            let ev = self.slots[victim].evictions;
            self.slots[victim] = CacheSlot {
                tokens,
                state,
                checkpoints: Vec::new(),
                pinned: false,
                last_used: tick,
                last_used_ms: 0,
                hits: 0,
                evictions: ev + 1,
            };
            (victim, Some(victim))
        };
        // Automatic checkpoint at turn boundaries.
        let ends_turn = self.slots[idx]
            .tokens
            .last()
            .map(|&t| Self::is_turn_boundary_token(t))
            .unwrap_or(false);
        if ends_turn {
            self.save_checkpoint(idx);
        }
        // Auto-pin only the largest cached prefix slot; all smaller slots stay
        // evictable so small background requests use a separate slot.
        if let Some(largest) = self.largest_slot() {
            let l_len = self.slots[largest].tokens.len();
            if l_len > 0 {
                for (i, s) in self.slots.iter_mut().enumerate() {
                    s.pinned = i == largest;
                }
            }
        }
        self.enforce_kv_budget();
        (idx, evicted)
    }

    /// Update an existing slot's state/tokens in place.
    pub fn update_slot(&mut self, slot: usize, mut state: ModelState) {
        if !state.tokens.is_empty() && state.kv.cap > 16384 && state.pos <= 16384 {
            state.shrink_kv();
        }
        let tokens = state.tokens.clone();
        let tick = self.next_tick();
        if let Some(s) = self.slots.get_mut(slot) {
            s.tokens = tokens;
            s.state = state;
            s.last_used = tick;
        }
        let ends_turn = self.slots[slot]
            .tokens
            .last()
            .map(|&t| Self::is_turn_boundary_token(t))
            .unwrap_or(false);
        if ends_turn {
            self.save_checkpoint(slot);
        }
        if let Some(largest) = self.largest_slot() {
            if !self.slots[largest].tokens.is_empty() {
                for (i, s) in self.slots.iter_mut().enumerate() {
                    s.pinned = i == largest;
                }
            }
        }
        self.enforce_kv_budget();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_cache_pins_largest_and_resumes_checkpoints() {
        let mut cache = PrefixCache::new(2, 8);

        let mut long = ModelState::new(8);
        long.tokens = vec![1, 2, 3, 4, 5];
        long.pos = 5;
        let idx_long = cache.insert(long);
        assert_eq!(idx_long, 0);
        assert!(cache.slots[0].pinned, "largest slot must be auto-pinned");

        // Turn-boundary state -> automatic checkpoint at len 3.
        let mut turn = ModelState::new(8);
        turn.tokens = vec![1, 2, 11];
        turn.pos = 3;
        let idx_small = cache.insert(turn);
        assert_eq!(idx_small, 1);
        assert_eq!(cache.slots[1].checkpoints.len(), 1);
        assert_eq!(cache.slots[1].checkpoints[0].len, 3);

        // Evolve the small slot past its checkpoint at len 3.
        cache.slots[1].state.tokens.push(99);
        cache.slots[1].state.pos = 4;
        cache.slots[1].tokens.push(99);

        // Exact tail match wins for a matching extension; divergent extension
        // falls back to the saved checkpoint at length 3.
        let exact = cache.find_resume(&[1, 2, 11, 99, 100]).unwrap();
        assert_eq!(exact.kind, ResumeKind::ExactSlot);
        assert_eq!(exact.matched_len, 4);
        let cp = cache.find_resume(&[1, 2, 11, 555]).unwrap();
        assert_eq!(cp.kind, ResumeKind::Checkpoint);
        assert_eq!(cp.matched_len, 3);
        let st = cache.resume_state(cp);
        assert_eq!(st.pos, 3);
        assert_eq!(st.tokens, vec![1, 2, 11]);

        // A tiny background request must evict the small unpinned slot,
        // never the pinned long slot.
        let mut tiny = ModelState::new(8);
        tiny.tokens = vec![77, 78];
        tiny.pos = 2;
        let idx_tiny = cache.insert(tiny);
        assert_eq!(idx_tiny, 1, "tiny request reuses small slot");
        assert_eq!(cache.slots[0].tokens, vec![1, 2, 3, 4, 5]);
        assert_eq!(cache.find_prefix(&[1, 2, 3, 4, 5, 6]), Some((0, 5)));
    }


    #[test]
    fn opencode_title_gen_never_evicts_pinned_long_context() {
        let mut cache = PrefixCache::new(4, 16);

        // Slot 0: 4096-token foreground conversation (also runs to a turn
        // boundary end so insert saves its automatic checkpoint).
        let mut long = ModelState::new(16);
        long.tokens = vec![1u32; 4096];
        long.tokens[4095] = 11; // <|im_end|>
        long.pos = 4096;
        let s0 = cache.insert(long);
        assert_eq!(s0, 0);
        assert!(cache.slots[0].pinned, "long slot auto-pinned");
        assert_eq!(cache.slot_tokens(0).len(), 4096);
        let slot0_hits_before = cache.slots[0].hits;

        // Background OpenCode title-generator request: 488 tokens (new prompt
        // unrelated to slot 0) must land in Slot 1 and leave Slot 0 intact.
        let mut title = ModelState::new(16);
        title.tokens = vec![7u32; 488];
        title.pos = 488;
        let s1 = cache.insert(title);
        assert_eq!(s1, 1, "title-gen lands in free Slot 1");
        assert!(!cache.slots[1].pinned);
        assert!(cache.slots[0].pinned, "Slot 0 stays pinned");
        assert_eq!(cache.slots[0].tokens.len(), 4096, "Slot 0 untouched");
        assert_eq!(cache.slots[0].evictions, 0);

        // Next turn extends the 4096-token prompt: exact slot match at 4096
        // (100% of the prior prefix reusable).
        let mut next_turn = cache.slot_tokens(0).to_vec();
        next_turn.extend_from_slice(&[42, 43, 44, 45]);
        let cand = cache.find_resume(&next_turn).expect("slot 0 resumes");
        assert_eq!(cand.slot, 0);
        assert_eq!(cand.matched_len, 4096);
        assert_eq!(cand.kind, ResumeKind::ExactSlot);
        cache.record_hit(0, 1000);
        assert_eq!(cache.slots[0].hits, slot0_hits_before + 1);

        // Even repeated title-gen traffic must never evict Slot 0: the next
        // 488-token background request replaces Slot 1 / free slots only.
        for _ in 0..6 {
            let mut t = ModelState::new(16);
            t.tokens = vec![8u32; 488];
            t.pos = 488;
            let idx = cache.insert(t);
            assert_ne!(idx, 0, "title-gen must never reuse Slot 0");
            assert_eq!(cache.slots[0].tokens.len(), 4096);
            assert_eq!(cache.slots[0].evictions, 0);
            assert!(cache.slots[0].pinned);
        }
        assert_eq!(cache.find_prefix(&next_turn), Some((0, 4096)));
    }

    #[test]
    fn checkpoint_resume_restores_mamba_only_and_logits() {
        let mut cache = PrefixCache::new(2, 8);
        let mut st = ModelState::new(8);
        st.tokens = vec![1, 2, 3];
        st.pos = 3;
        st.conv_state[0] = 1.5;
        st.ssm_state[0] = 2.5;
        let idx = cache.insert(st);
        assert_eq!(idx, 0);
        // Simulate a later slot state with different Mamba tensors and tokens.
        let mut later = ModelState::new(8);
        later.tokens = vec![1, 2, 3, 9, 10];
        later.pos = 5;
        later.conv_state[0] = 9.0;
        later.ssm_state[0] = 9.0;
        cache.update_slot(0, later);
        // Add a prompt-boundary checkpoint at len 3 with logits.
        let mut cp_state = ModelState::new(8);
        cp_state.tokens = vec![1, 2, 3];
        cp_state.pos = 3;
        cp_state.conv_state[0] = 4.0;
        cp_state.ssm_state[0] = 5.0;
        cache.add_checkpoint(
            0,
            MambaCheckpoint::capture(&cp_state, Some(vec![0.5f32; 4])),
        );
        // Divergent extension matches the checkpoint at len 3.
        let cand = cache.find_resume(&[1, 2, 3, 77]).expect("checkpoint hit");
        assert_eq!(cand.kind, ResumeKind::Checkpoint);
        assert_eq!(cand.matched_len, 3);
        let (st2, logits) = cache.resume_with_logits(cand);
        assert_eq!(st2.pos, 3);
        assert_eq!(st2.tokens, vec![1, 2, 3]);
        assert_eq!(st2.conv_state[0], 4.0);
        assert_eq!(st2.ssm_state[0], 5.0);
        assert_eq!(logits, Some(vec![0.5f32; 4]));
        // Exact repeated prompt (same length) can reuse cached logits.
        let cand_exact = cache.find_resume(&[1, 2, 3]).expect("exact tail or cp");
        let (st3, logits3) = cache.resume_with_logits(cand_exact);
        assert_eq!(st3.pos, 3);
        assert_eq!(logits3, Some(vec![0.5f32; 4]));
    }

    #[test]
    fn state_resize_preserves_prefix() {
        let mut st = ModelState::new(8);
        st.tokens = vec![1, 2, 3, 4];
        st.pos = 4;
        st.kv.set_token(0, 0, 3, &[7i8; 128], 0.5, &[-3i8; 128], 0.25);
        st.set_max_ctx(16);
        assert_eq!(st.max_ctx(), 16);
        assert_eq!(st.pos, 4);
        assert_eq!(st.tokens, vec![1, 2, 3, 4]);
        assert_eq!(st.kv.k_head(0, 0)[3 * 128], 7);
        assert_eq!(st.kv.v_scale_head(0, 0)[3], 0.25);
    }

    #[test]
    fn multi_point_checkpoint_targets_system_and_stride() {
        let mut full = vec![5u32; 6000];
        full[199] = 11; // <|im_end|> at index 199 -> target 200 (>=128)
        let t = checkpoint_targets(&full, 0, 6000);
        assert_eq!(t, vec![200, 2048, 4096]);
        // System boundary earlier than 128 tokens is ignored.
        let mut short_sys = vec![5u32; 3000];
        short_sys[63] = 11;
        let t2 = checkpoint_targets(&short_sys, 0, 3000);
        assert_eq!(t2, vec![2048]);
        // Suffix prefill from an existing 4096-token prefix only targets 6144.
        let t3 = checkpoint_targets(&short_sys, 4096, 7000);
        assert_eq!(t3, vec![6144]);
        // System boundary before base is not re-snapshotted.
        let t4 = checkpoint_targets(&full, 1000, 1500);
        assert!(t4.is_empty());
    }

    #[test]
    fn pinned_slot_checkpoint_forks_without_evicting_pinned_slot() {
        let mut cache = PrefixCache::new(2, 16384);
        // Slot 0: pinned long session with system checkpoint at 8192 and a
        // different trailing suffix (8192..9000).
        let mut long = ModelState::new(16384);
        let mut toks = vec![7u32; 9000];
        toks[199] = 11;
        long.tokens = toks.clone();
        long.pos = 9000;
        long.ensure_ctx(9000);
        let s0 = cache.insert(long);
        assert_eq!(s0, 0);
        assert!(cache.slots[0].pinned);
        let mut cp8162 = ModelState::new(16384);
        cp8162.tokens = toks[..8192].to_vec();
        cp8162.pos = 8192;
        cp8162.conv_state[0] = 3.0;
        cp8162.ssm_state[0] = 4.0;
        cache.add_checkpoint(0, MambaCheckpoint::capture(&cp8162, None));
        // Cross-session request shares 8192 prefix then diverges.
        let mut other = toks[..8192].to_vec();
        other.extend(std::iter::repeat(99u32).take(500));
        let acq = cache.acquire(&other);
        assert_eq!(acq.matched_len, 8192);
        assert!(acq.forked, "must fork from pinned slot checkpoint");
        assert_eq!(acq.source_slot, Some(0));
        assert_eq!(acq.slot, Some(1));
        assert_eq!(acq.state.pos, 8192);
        assert_eq!(acq.state.conv_state[0], 3.0);
        assert_eq!(acq.state.ssm_state[0], 4.0);
        // Pinned slot tail and checkpoints are untouched.
        assert_eq!(cache.slots[0].tokens.len(), 9000);
        assert_eq!(cache.slots[0].tokens[8192], 7);
        assert_eq!(cache.slots[0].evictions, 0);
        assert!(cache.slots[0].checkpoints.iter().any(|c| c.len == 8192));
        // Exact continuation still reuses pinned slot directly.
        let mut cont = toks.clone();
        cont.push(123);
        let acq2 = cache.acquire(&cont);
        assert_eq!(acq2.matched_len, 9000);
        assert!(!acq2.forked);
        assert_eq!(acq2.slot, Some(0));
    }

    #[test]
    fn checkpoint_caps_eight_pinned_two_unpinned() {
        let mut cache = PrefixCache::new(3, 8192);
        let mut a = ModelState::new(8192);
        a.tokens = vec![1u32; 5000];
        a.pos = 5000;
        cache.insert(a);
        assert!(cache.slots[0].pinned);
        let mut b = ModelState::new(8192);
        b.tokens = vec![2u32; 5000];
        b.pos = 5000;
        b.ensure_ctx(5000);
        cache.insert(b);
        assert!(!cache.slots[1].pinned);
        for i in 0..12usize {
            let mut st = ModelState::new(8192);
            let len = 100 + i * 100;
            st.tokens = vec![1u32; len];
            st.pos = len;
            cache.add_checkpoint(0, MambaCheckpoint::capture(&st, None));
            cache.add_checkpoint(1, MambaCheckpoint::capture(&st, None));
        }
        assert_eq!(cache.slots[0].checkpoints.len(), 8);
        assert_eq!(cache.slots[1].checkpoints.len(), 2);
        assert_eq!(cache.checkpoint_count(0), 8);
        assert_eq!(cache.checkpoint_count(1), 2);
        // Longest checkpoint across all slots (not just slot 0) is chosen.
        let mut q = vec![2u32; 1200];
        q.extend(std::iter::repeat(88u32).take(20));
        let acq = cache.acquire(&q);
        assert_eq!(acq.matched_len, 1200);
        assert_eq!(acq.slot, Some(1));
    }

    #[test]
    fn lazy_kv_grows_4096_to_131072_and_shrinks_on_eviction() {
        let mut st = ModelState::new(1_048_576);
        assert_eq!(st.kv_cap(), 4096);
        assert_eq!(st.max_ctx(), 1_048_576);
        st.kv.set_token(0, 0, 3, &[9i8; 128], 0.5, &[-3i8; 128], 0.25);
        st.pos = 4;
        st.ensure_ctx(4097);
        assert_eq!(st.kv_cap(), 8192);
        st.ensure_ctx(131072);
        assert_eq!(st.kv_cap(), 131072);
        assert_eq!(st.kv.k_head(0, 0)[3 * 128], 9);
        assert_eq!(st.kv.page_box(0, 0, 0).0[0], 9);
        // Eviction/insert of a short non-pinned state reclaims oversized KV.
        st.tokens = vec![1u32; 10];
        st.pos = 10;
        let mut cache = PrefixCache::new(2, 1_048_576);
        cache.insert(st);
        assert!(cache.slots[0].state.kv_cap() <= 4096);

        // Growth via ensure_ctx to 131072 and shrink_kv back down.
        let mut st2 = ModelState::new(1_048_576);
        st2.pos = 70000;
        st2.ensure_ctx(70000);
        assert!(st2.kv_cap() >= 70000);
        let big = st2.kv_cap();
        assert!(big <= 131072);
        st2.pos = 500;
        st2.shrink_kv();
        assert_eq!(st2.kv_cap(), 4096);
    }
}
