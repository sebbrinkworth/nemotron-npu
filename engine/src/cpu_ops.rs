//! Fast AVX2+FMA (+ F16C) CPU ops with a persistent lightweight worker pool.
//! Scalar fallbacks are provided for every op.

use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use crate::state::{KvCache, KV_PAGE_TOKENS};

pub const HIDDEN: usize = 2688;
pub const MAMBA_INNER: usize = 4096;
pub const CONV_DIM: usize = 6144;
pub const MAMBA_HEADS: usize = 64;
pub const MAMBA_HEAD_DIM: usize = 64;
pub const SSM_STATE: usize = 128;
pub const SSM_GROUPS: usize = 8;
pub const VOCAB: usize = 131072;
pub const N_HEADS: usize = 32;
pub const N_KV_HEADS: usize = 2;
pub const HEAD_DIM: usize = 128;
pub const N_EXPERTS: usize = 128;
pub const TOP_K: usize = 6;
pub const EXPERT_INTER: usize = 1856;
pub const SHARED_INTER: usize = 3712;
pub const EPS: f32 = 1e-5;
pub const N_MAMBA_LAYERS: usize = 23;
pub const N_MOE_LAYERS: usize = 23;
pub const N_ATTN_LAYERS: usize = 6;
pub const HIDDEN_DIV_SQRT_HEAD: f32 = 1.0 / 11.313708498984761; // 1/sqrt(128)

// ---------------------------------------------------------------------------
// Persistent thread pool (main thread participates as worker 0)
// ---------------------------------------------------------------------------

struct SharedPool {
    n: usize,
    gen: AtomicUsize,
    used: AtomicUsize,
    done: AtomicUsize,
    func: AtomicPtr<()>,
    ctx: AtomicPtr<()>,
    threads: Mutex<Vec<Option<std::thread::Thread>>>,
    /// When set, idle workers spin instead of parking (decode spin-pool).
    spin_flag: AtomicBool,
    lock: Mutex<()>,
    name: &'static str,
}

unsafe impl Send for SharedPool {}
unsafe impl Sync for SharedPool {}

type JobFn = unsafe fn(*const (), usize);

#[inline]
unsafe fn job_trampoline<F: Fn(usize) + Sync>(ctx: *const (), wid: usize) {
    let f = &*(ctx as *const F);
    f(wid);
}

static PREFILL_POOL: OnceLock<&'static SharedPool> = OnceLock::new();
static DECODE_POOL: OnceLock<&'static SharedPool> = OnceLock::new();

fn make_pool(max_n: usize, name: &'static str) -> &'static SharedPool {
    let n = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(4)
        .clamp(1, max_n);
    let sp: &'static SharedPool = Box::leak(Box::new(SharedPool {
        n,
        gen: AtomicUsize::new(0),
        used: AtomicUsize::new(1),
        done: AtomicUsize::new(0),
        func: AtomicPtr::new(std::ptr::null_mut()),
        ctx: AtomicPtr::new(std::ptr::null_mut()),
        threads: Mutex::new((0..n).map(|_| None).collect()),
        spin_flag: AtomicBool::new(false),
        lock: Mutex::new(()),
        name,
    }));
    for wid in 1..n {
        std::thread::Builder::new()
            .name(format!("nemotron-{name}-{wid}"))
            .stack_size(1024 * 1024)
            .spawn(move || {
                {
                    let mut ths = sp.threads.lock().unwrap_or_else(|e| e.into_inner());
                    ths[wid] = Some(std::thread::current());
                }
                let mut last = 0usize;
                let mut idle = 0usize;
                loop {
                    let g = sp.gen.load(Ordering::Acquire);
                    if g == last {
                        // Decode spin-pool: spin hot while a decode step is in
                        // flight and for a short linger after it so back-to-back
                        // decode tokens never pay a futex wakeup. Prefill pool
                        // parks quickly to keep cores free for NPU streaming.
                        if sp.spin_flag.load(Ordering::Relaxed) {
                            idle = 0;
                            std::hint::spin_loop();
                        } else if idle < 20_000 {
                            std::hint::spin_loop();
                            idle += 1;
                        } else {
                            idle = 0;
                            std::thread::park_timeout(std::time::Duration::from_millis(50));
                        }
                        continue;
                    }
                    idle = 0;
                    last = g;
                    let f = sp.func.load(Ordering::Relaxed);
                    let c = sp.ctx.load(Ordering::Relaxed);
                    let used = sp.used.load(Ordering::Relaxed);
                    if !f.is_null() && wid < used {
                        let func: JobFn = unsafe { std::mem::transmute(f) };
                        unsafe { func(c, wid) };
                        sp.done.fetch_add(1, Ordering::Release);
                    }
                }
            })
            .expect("spawn cpu worker");
    }
    sp
}

fn prefill_pool() -> &'static SharedPool {
    PREFILL_POOL.get_or_init(|| make_pool(8, "prefill"))
}

fn decode_pool() -> &'static SharedPool {
    DECODE_POOL.get_or_init(|| make_pool(4, "decode"))
}

pub fn num_cpu_threads() -> usize {
    prefill_pool().n
}

pub fn decode_threads() -> usize {
    decode_pool().n
}

/// Enable/disable hot spinning for the 4-thread decode pool. Called by the
/// model around each decode step; outside decode all workers stay parked.
pub fn set_decode_spin(on: bool) {
    decode_pool().spin_flag.store(on, Ordering::Relaxed);
}

fn run_workers<F>(sp: &'static SharedPool, ntasks: usize, f: F)
where
    F: Fn(usize) + Sync,
{
    if sp.n <= 1 || ntasks <= 1 {
        f(0);
        return;
    }
    let _guard = sp.lock.lock().unwrap_or_else(|e| e.into_inner());
    let used = sp.n.min(ntasks);
    sp.used.store(used, Ordering::Relaxed);
    sp.func.store(job_trampoline::<F> as *mut (), Ordering::Relaxed);
    sp.ctx.store(&f as *const F as *mut (), Ordering::Relaxed);
    sp.done.store(0, Ordering::Relaxed);
    let g = sp.gen.load(Ordering::Relaxed);
    sp.gen.store(g.wrapping_add(1), Ordering::Release);
    {
        let ths = sp.threads.lock().unwrap_or_else(|e| e.into_inner());
        for i in 1..used {
            if let Some(t) = &ths[i] {
                t.unpark();
            }
        }
    }
    // Main thread is worker 0.
    f(0);
    while sp.done.load(Ordering::Acquire) < used - 1 {
        std::hint::spin_loop();
    }
    sp.func.store(std::ptr::null_mut(), Ordering::Relaxed);
    sp.ctx.store(std::ptr::null_mut(), Ordering::Relaxed);
}

fn run_for<F>(sp: &'static SharedPool, ntasks: usize, f: F)
where
    F: Fn(usize) + Sync,
{
    if ntasks == 0 {
        return;
    }
    if ntasks == 1 || sp.n <= 1 {
        for t in 0..ntasks {
            f(t);
        }
        return;
    }
    let used = sp.n.min(ntasks);
    run_workers(sp, used, |wid| {
        let mut t = wid;
        while t < ntasks {
            f(t);
            t += used;
        }
    });
}

/// Execute `f(wid)` on up to `min(nthreads, ntasks)` prefill workers; tasks
/// are strided by the used worker count so `f` receives a worker id in
/// `0..used` and must process tasks `for t in (wid..ntasks).step_by(used)`.
pub fn parallel_workers<F>(ntasks: usize, f: F)
where
    F: Fn(usize) + Sync,
{
    run_workers(prefill_pool(), ntasks, f);
}

/// Convenience: run tasks `0..ntasks` with strided assignment (prefill pool).
pub fn parallel_for<F>(ntasks: usize, f: F)
where
    F: Fn(usize) + Sync,
{
    run_for(prefill_pool(), ntasks, f);
}

/// Decode variants: 4-thread spin-pool, never wakes the 8-thread prefill pool.
pub fn parallel_workers_decode<F>(ntasks: usize, f: F)
where
    F: Fn(usize) + Sync,
{
    run_workers(decode_pool(), ntasks, f);
}

pub fn parallel_for_decode<F>(ntasks: usize, f: F)
where
    F: Fn(usize) + Sync,
{
    run_for(decode_pool(), ntasks, f);
}

// ---------------------------------------------------------------------------
// AVX2/FMA/F16C detection + fp16 conversions
// ---------------------------------------------------------------------------

#[inline]
pub fn has_avx2() -> bool {
    has_avx2_fma()
}

#[inline]
fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[target_feature(enable = "avx2,f16c")]
unsafe fn f32_to_f16_avx(src: &[f32], dst: &mut [u16]) {
    let n = src.len().min(dst.len());
    let mut i = 0usize;
    while i + 8 <= n {
        let v = _mm256_loadu_ps(src.as_ptr().add(i));
        let h = _mm256_cvtps_ph::<0x00>(v);
        _mm_storeu_si128(dst.as_mut_ptr().add(i) as *mut __m128i, h);
        i += 8;
    }
    while i < n {
        dst[i] = crate::dpu::f32_to_f16(src[i]);
        i += 1;
    }
}

#[target_feature(enable = "avx2,f16c")]
unsafe fn f16_to_f32_avx(src: &[u16], dst: &mut [f32]) {
    let n = src.len().min(dst.len());
    let mut i = 0usize;
    while i + 8 <= n {
        let h = _mm_loadu_si128(src.as_ptr().add(i) as *const __m128i);
        let v = _mm256_cvtph_ps(h);
        _mm256_storeu_ps(dst.as_mut_ptr().add(i), v);
        i += 8;
    }
    while i < n {
        dst[i] = crate::dpu::f16_to_f32(src[i]);
        i += 1;
    }
}

pub fn f32_to_f16_slice(src: &[f32], dst: &mut [u16]) {
    let n = src.len().min(dst.len());
    if has_avx2_fma() {
        unsafe { f32_to_f16_avx(&src[..n], &mut dst[..n]) };
    } else {
        for i in 0..n {
            dst[i] = crate::dpu::f32_to_f16(src[i]);
        }
    }
}

pub fn f16_to_f32_slice(src: &[u16], dst: &mut [f32]) {
    let n = src.len().min(dst.len());
    if has_avx2_fma() {
        unsafe { f16_to_f32_avx(&src[..n], &mut dst[..n]) };
    } else {
        for i in 0..n {
            dst[i] = crate::dpu::f16_to_f32(src[i]);
        }
    }
}

pub fn f16_slice_to_f32(src: &[u16]) -> Vec<f32> {
    let mut out = vec![0f32; src.len()];
    f16_to_f32_slice(src, &mut out);
    out
}

// ---------------------------------------------------------------------------
// SIMD building blocks
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn exp8_avx(x: __m256) -> __m256 {
    let x = _mm256_min_ps(
        _mm256_max_ps(x, _mm256_set1_ps(-88.0)),
        _mm256_set1_ps(88.0),
    );
    let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let ln2 = _mm256_set1_ps(std::f32::consts::LN_2);
    let z = _mm256_mul_ps(x, log2e);
    let n = _mm256_round_ps(z, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    let r = _mm256_sub_ps(x, _mm256_mul_ps(n, ln2));
    let mut p = _mm256_set1_ps(1.0 / 720.0);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 120.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 24.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 6.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
    let ni = _mm256_cvtps_epi32(n);
    let pow2 = _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_add_epi32(ni, _mm256_set1_epi32(127)),
        23,
    ));
    _mm256_mul_ps(p, pow2)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn silu8_avx(x: __m256) -> __m256 {
    let neg = _mm256_sub_ps(_mm256_setzero_ps(), x);
    let denom = _mm256_add_ps(_mm256_set1_ps(1.0), exp8_avx(neg));
    _mm256_div_ps(x, denom)
}

#[inline]
fn exp_scalar_fast(x: f32) -> f32 {
    x.exp()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hsum256_ps(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let s = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s);
    let sums = _mm_add_ps(s, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    let sum = _mm_add_ss(sums, shuf2);
    _mm_cvtss_f32(sum)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        acc0 = _mm256_fmadd_ps(
            _mm256_loadu_ps(a.as_ptr().add(i)),
            _mm256_loadu_ps(b.as_ptr().add(i)),
            acc0,
        );
        acc1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(a.as_ptr().add(i + 8)),
            _mm256_loadu_ps(b.as_ptr().add(i + 8)),
            acc1,
        );
        i += 16;
    }
    while i + 8 <= n {
        acc0 = _mm256_fmadd_ps(
            _mm256_loadu_ps(a.as_ptr().add(i)),
            _mm256_loadu_ps(b.as_ptr().add(i)),
            acc0,
        );
        i += 8;
    }
    let mut s = hsum256_ps(_mm256_add_ps(acc0, acc1));
    while i < n {
        s += a[i] * b[i];
        i += 1;
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f16w_f32h_avx(w: &[u16], h: &[f32]) -> f32 {
    let n = w.len().min(h.len());
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let w16 = _mm256_loadu_si256(w.as_ptr().add(i) as *const __m256i);
        let lo = _mm256_cvtph_ps(_mm256_castsi256_si128(w16));
        let hi = _mm256_cvtph_ps(_mm256_extracti128_si256(w16, 1));
        acc0 = _mm256_fmadd_ps(lo, _mm256_loadu_ps(h.as_ptr().add(i)), acc0);
        acc1 = _mm256_fmadd_ps(hi, _mm256_loadu_ps(h.as_ptr().add(i + 8)), acc1);
        i += 16;
    }
    while i + 8 <= n {
        let w8 = _mm_loadu_si128(w.as_ptr().add(i) as *const __m128i);
        let wf = _mm256_cvtph_ps(w8);
        acc0 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(h.as_ptr().add(i)), acc0);
        i += 8;
    }
    let mut sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
    while i < n {
        sum += crate::dpu::f16_to_f32(w[i]) * h[i];
        i += 1;
    }
    sum
}

pub fn moe_route_f16(gate_w: &[u16], exp_bias: &[f32], h: &[f32]) -> MoeRoute {
    assert!(gate_w.len() >= N_EXPERTS * HIDDEN && h.len() >= HIDDEN);
    let mut logits = [0f32; N_EXPERTS];
    let avx = has_avx2_fma();
    let lp = logits.as_mut_ptr() as usize;
    let gate_w = &gate_w[..N_EXPERTS * HIDDEN];
    let hv = &h[..HIDDEN];
    let nt = decode_threads();
    if nt <= 1 {
        for row in 0..N_EXPERTS {
            let w = &gate_w[row * HIDDEN..(row + 1) * HIDDEN];
            logits[row] = if avx {
                unsafe { dot_f16w_f32h_avx(w, hv) }
            } else {
                let mut s = 0f32;
                for j in 0..HIDDEN {
                    s += crate::dpu::f16_to_f32(w[j]) * hv[j];
                }
                s
            };
        }
    } else {
        parallel_workers_decode(nt, move |wid| {
            let lo = wid * N_EXPERTS / nt;
            let hi = (wid + 1) * N_EXPERTS / nt;
            for row in lo..hi {
                let w = &gate_w[row * HIDDEN..(row + 1) * HIDDEN];
                let v = if avx {
                    unsafe { dot_f16w_f32h_avx(w, hv) }
                } else {
                    let mut s = 0f32;
                    for j in 0..HIDDEN {
                        s += crate::dpu::f16_to_f32(w[j]) * hv[j];
                    }
                    s
                };
                unsafe { *(lp as *mut f32).add(row) = v };
            }
        });
    }
    let mut scores = [0f32; N_EXPERTS];
    let mut biased = [0f32; N_EXPERTS];
    for i in 0..N_EXPERTS {
        let s = 1.0 / (1.0 + (-logits[i]).exp());
        scores[i] = s;
        biased[i] = s + exp_bias[i];
    }
    let mut used = [false; N_EXPERTS];
    let mut idx = [0u32; TOP_K];
    let mut w = [0f32; TOP_K];
    let mut sum = 0f32;
    for k in 0..TOP_K {
        let mut best = -1isize;
        let mut best_v = f32::NEG_INFINITY;
        for i in 0..N_EXPERTS {
            if !used[i] && biased[i] > best_v {
                best_v = biased[i];
                best = i as isize;
            }
        }
        let bi = best as usize;
        used[bi] = true;
        idx[k] = bi as u32;
        w[k] = scores[bi];
        sum += scores[bi];
    }
    let denom = sum + 1e-20;
    for k in 0..TOP_K {
        w[k] = w[k] / denom * 2.5;
    }
    MoeRoute { idx, weights: w }
}

fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut acc0 = 0f32;
    let mut acc1 = 0f32;
    let mut acc2 = 0f32;
    let mut acc3 = 0f32;
    let mut i = 0;
    while i + 4 <= a.len().min(b.len()) {
        acc0 += a[i] * b[i];
        acc1 += a[i + 1] * b[i + 1];
        acc2 += a[i + 2] * b[i + 2];
        acc3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut s = acc0 + acc1 + acc2 + acc3;
    while i < a.len().min(b.len()) {
        s += a[i] * b[i];
        i += 1;
    }
    s
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    if has_avx2_fma() {
        unsafe { dot_f32_avx(a, b) }
    } else {
        dot_f32_scalar(a, b)
    }
}

// ---------------------------------------------------------------------------
// RMSNorm
// ---------------------------------------------------------------------------

pub fn rmsnorm_f32_to_f32(input: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let n = input.len();
    assert!(weight.len() >= n && out.len() >= n);
    let sumsq = dot_f32(input, input);
    let inv = 1.0 / (sumsq / n as f32 + eps).sqrt();
    if has_avx2_fma() {
        unsafe {
            #[target_feature(enable = "avx2,fma")]
            unsafe fn go(input: &[f32], weight: &[f32], inv: f32, out: &mut [f32]) {
                let n = input.len();
                let vi = _mm256_set1_ps(inv);
                let mut i = 0;
                while i + 8 <= n {
                    let x = _mm256_loadu_ps(input.as_ptr().add(i));
                    let w = _mm256_loadu_ps(weight.as_ptr().add(i));
                    let y = _mm256_mul_ps(_mm256_mul_ps(x, vi), w);
                    _mm256_storeu_ps(out.as_mut_ptr().add(i), y);
                    i += 8;
                }
                while i < n {
                    out[i] = input[i] * inv * weight[i];
                    i += 1;
                }
            }
            go(input, weight, inv, out);
        }
    } else {
        for i in 0..n {
            out[i] = input[i] * inv * weight[i];
        }
    }
}

pub fn rmsnorm_f32_to_f16(input: &[f32], weight: &[f32], eps: f32, out: &mut [u16]) {
    let n = input.len();
    assert!(weight.len() >= n && out.len() >= n);
    let sumsq = dot_f32(input, input);
    let inv = 1.0 / (sumsq / n as f32 + eps).sqrt();
    if has_avx2_fma() {
        unsafe {
            #[target_feature(enable = "avx2,fma,f16c")]
            unsafe fn go(input: &[f32], weight: &[f32], inv: f32, out: &mut [u16]) {
                let n = input.len();
                let vi = _mm256_set1_ps(inv);
                let mut i = 0;
                while i + 8 <= n {
                    let x = _mm256_loadu_ps(input.as_ptr().add(i));
                    let w = _mm256_loadu_ps(weight.as_ptr().add(i));
                    let y = _mm256_mul_ps(_mm256_mul_ps(x, vi), w);
                    let h = _mm256_cvtps_ph::<0x00>(y);
                    _mm_storeu_si128(out.as_mut_ptr().add(i) as *mut __m128i, h);
                    i += 8;
                }
                while i < n {
                    out[i] = crate::dpu::f32_to_f16(input[i] * inv * weight[i]);
                    i += 1;
                }
            }
            go(input, weight, inv, out);
        }
    } else {
        for i in 0..n {
            out[i] = crate::dpu::f32_to_f16(input[i] * inv * weight[i]);
        }
    }
}

// ---------------------------------------------------------------------------
// Mamba-2 step
// ---------------------------------------------------------------------------

pub struct MambaParams<'a> {
    /// `[4][6144]` SoA depthwise conv weights.
    pub conv_w_soa: &'a [f32],
    pub conv_bias: &'a [f32],
    pub dt_bias: &'a [f32],
    /// Already `-exp(A_log)`.
    pub ssm_a: &'a [f32],
    pub ssm_d: &'a [f32],
    pub ssm_norm: &'a [f32],
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn mamba_conv_avx(
    xbc: &[f32; CONV_DIM],
    conv_w: &[f32],
    bias: &[f32],
    state: &mut [f32],
    out: &mut [f32; CONV_DIM],
) {
    let cs = CONV_DIM;
    for c in (0..cs).step_by(8) {
        let s0 = _mm256_loadu_ps(state.as_ptr().add(c));
        let s1 = _mm256_loadu_ps(state.as_ptr().add(cs + c));
        let s2 = _mm256_loadu_ps(state.as_ptr().add(2 * cs + c));
        let x = _mm256_loadu_ps(xbc.as_ptr().add(c));
        let w0 = _mm256_loadu_ps(conv_w.as_ptr().add(c));
        let w1 = _mm256_loadu_ps(conv_w.as_ptr().add(cs + c));
        let w2 = _mm256_loadu_ps(conv_w.as_ptr().add(2 * cs + c));
        let w3 = _mm256_loadu_ps(conv_w.as_ptr().add(3 * cs + c));
        let b = _mm256_loadu_ps(bias.as_ptr().add(c));
        let mut z = _mm256_mul_ps(w0, s0);
        z = _mm256_fmadd_ps(w1, s1, z);
        z = _mm256_fmadd_ps(w2, s2, z);
        z = _mm256_fmadd_ps(w3, x, z);
        z = _mm256_add_ps(z, b);
        let y = silu8_avx(z);
        _mm256_storeu_ps(out.as_mut_ptr().add(c), y);
        _mm256_storeu_ps(state.as_mut_ptr().add(c), s1);
        _mm256_storeu_ps(state.as_mut_ptr().add(cs + c), s2);
        _mm256_storeu_ps(state.as_mut_ptr().add(2 * cs + c), x);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn ssm_head_avx(
    h: usize,
    decay: f32,
    dt_h: f32,
    conv_out: *const f32,
    a_d: f32,
    ssm_base: *mut f32,
    y_out: *mut f32,
) {
    let decay_v = _mm256_set1_ps(decay);
    let b_ptr = conv_out.add(MAMBA_INNER + (h / 8) * SSM_STATE);
    let c_ptr = conv_out.add(MAMBA_INNER + 1024 + (h / 8) * SSM_STATE);
    let x_base = conv_out.add(h * MAMBA_HEAD_DIM);
    let s_head = ssm_base.add(h * MAMBA_HEAD_DIM * SSM_STATE);
    let y_head = y_out.add(h * MAMBA_HEAD_DIM);
    for d in 0..MAMBA_HEAD_DIM {
        let xv = *x_base.add(d);
        let xdt = xv * dt_h;
        let xdt_v = _mm256_set1_ps(xdt);
        let row = s_head.add(d * SSM_STATE);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut j = 0usize;
        while j < SSM_STATE {
            let sv0 = _mm256_loadu_ps(row.add(j));
            let sv1 = _mm256_loadu_ps(row.add(j + 8));
            let bv0 = _mm256_loadu_ps(b_ptr.add(j));
            let bv1 = _mm256_loadu_ps(b_ptr.add(j + 8));
            let cv0 = _mm256_loadu_ps(c_ptr.add(j));
            let cv1 = _mm256_loadu_ps(c_ptr.add(j + 8));
            let nv0 = _mm256_fmadd_ps(sv0, decay_v, _mm256_mul_ps(bv0, xdt_v));
            let nv1 = _mm256_fmadd_ps(sv1, decay_v, _mm256_mul_ps(bv1, xdt_v));
            _mm256_storeu_ps(row.add(j), nv0);
            _mm256_storeu_ps(row.add(j + 8), nv1);
            acc0 = _mm256_fmadd_ps(nv0, cv0, acc0);
            acc1 = _mm256_fmadd_ps(nv1, cv1, acc1);
            j += 16;
        }
        let sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
        *y_head.add(d) = sum + a_d * xv;
    }
}

/// One token Mamba-2 layer step. `proj` is f32 dequantized from the NPU
/// in_proj f16 output (`[10304]`). Writes gated+grouped-RMSNorm f16 `[4096]`
/// ready for out_proj. `conv_state` is `[3][6144]`; `ssm_state` is
/// `[64][64][128]` f32.
pub fn mamba2_step(
    proj: &[f32],
    conv_state: &mut [f32],
    ssm_state: &mut [f32],
    p: &MambaParams,
    out_vnorm_f16: &mut [u16],
) {
    assert!(proj.len() >= 10304);
    assert_eq!(conv_state.len(), 3 * CONV_DIM);
    assert_eq!(ssm_state.len(), MAMBA_HEADS * MAMBA_HEAD_DIM * SSM_STATE);
    assert!(out_vnorm_f16.len() >= MAMBA_INNER);

    // xBC = [x(4096), B(1024), C(1024)]
    let mut xbc = [0f32; CONV_DIM];
    xbc[0..MAMBA_INNER].copy_from_slice(&proj[MAMBA_INNER..2 * MAMBA_INNER]);
    xbc[MAMBA_INNER..MAMBA_INNER + 1024].copy_from_slice(&proj[2 * MAMBA_INNER..2 * MAMBA_INNER + 1024]);
    xbc[MAMBA_INNER + 1024..CONV_DIM]
        .copy_from_slice(&proj[2 * MAMBA_INNER + 1024..2 * MAMBA_INNER + 2048]);

    let mut conv_out = [0f32; CONV_DIM];
    if has_avx2_fma() {
        unsafe { mamba_conv_avx(&xbc, p.conv_w_soa, p.conv_bias, conv_state, &mut conv_out) };
    } else {
        let mid = CONV_DIM;
        for c in 0..CONV_DIM {
            let s0 = conv_state[c];
            let s1 = conv_state[mid + c];
            let s2 = conv_state[2 * mid + c];
            let w0 = p.conv_w_soa[c];
            let w1 = p.conv_w_soa[mid + c];
            let w2 = p.conv_w_soa[2 * mid + c];
            let w3 = p.conv_w_soa[3 * mid + c];
            let z = w0 * s0 + w1 * s1 + w2 * s2 + w3 * xbc[c] + p.conv_bias[c];
            conv_out[c] = z / (1.0 + (-z).exp());
            conv_state[c] = s1;
            conv_state[mid + c] = s2;
            conv_state[2 * mid + c] = xbc[c];
        }
    }

    // dt = softplus(dt_raw + dt_bias)
    let mut dt = [0f32; MAMBA_HEADS];
    for h in 0..MAMBA_HEADS {
        let x = proj[2 * MAMBA_INNER + 2048 + h] + p.dt_bias[h];
        dt[h] = if x > 20.0 {
            x
        } else {
            x.exp().ln_1p()
        };
    }

    let mut y = [0f32; MAMBA_INNER];
    let conv_addr = conv_out.as_ptr() as usize;
    let ssm_addr = ssm_state.as_mut_ptr() as usize;
    let y_addr = y.as_mut_ptr() as usize;
    let d_addr = p.ssm_d.as_ptr() as usize;
    let avx = has_avx2_fma();
    let mut decay_v = [0f32; MAMBA_HEADS];
    for h in 0..MAMBA_HEADS {
        decay_v[h] = (dt[h] * p.ssm_a[h]).exp();
    }
    if avx {
        let nt = decode_threads();
        if nt <= 1 {
            for h in 0..MAMBA_HEADS {
                unsafe {
                    ssm_head_avx(
                        h,
                        decay_v[h],
                        dt[h],
                        conv_addr as *const f32,
                        *(d_addr as *const f32).add(h),
                        ssm_addr as *mut f32,
                        y_addr as *mut f32,
                    );
                }
            }
        } else {
            parallel_workers_decode(nt, move |wid| {
                let lo = wid * MAMBA_HEADS / nt;
                let hi = (wid + 1) * MAMBA_HEADS / nt;
                for h in lo..hi {
                    unsafe {
                        ssm_head_avx(
                            h,
                            decay_v[h],
                            dt[h],
                            conv_addr as *const f32,
                            *(d_addr as *const f32).add(h),
                            ssm_addr as *mut f32,
                            y_addr as *mut f32,
                        );
                    }
                }
            });
        }
    } else {
        unsafe {
            let conv = &*(conv_addr as *const [f32; CONV_DIM]);
            let ssm = &mut *(ssm_addr as *mut [f32; MAMBA_HEADS * MAMBA_HEAD_DIM * SSM_STATE]);
            let yv = &mut *(y_addr as *mut [f32; MAMBA_INNER]);
            for h in 0..MAMBA_HEADS {
                let dt_h = dt[h];
                let decay = decay_v[h];
                let b_pos = MAMBA_INNER + (h / 8) * SSM_STATE;
                let c_pos = b_pos + 1024;
                let x_base = h * MAMBA_HEAD_DIM;
                let s_head = h * MAMBA_HEAD_DIM * SSM_STATE;
                for d in 0..MAMBA_HEAD_DIM {
                    let xv = conv[x_base + d];
                    let xdt = xv * dt_h;
                    let row = s_head + d * SSM_STATE;
                    let mut acc = 0f32;
                    for n in 0..SSM_STATE {
                        let s_new = ssm[row + n] * decay + xdt * conv[b_pos + n];
                        ssm[row + n] = s_new;
                        acc += s_new * conv[c_pos + n];
                    }
                    yv[x_base + d] = acc + p.ssm_d[h] * xv;
                }
            }
        }
    }

    // v = round_f16(y) * silu(z); z = proj[0..4096]
    let mut v = [0f32; MAMBA_INNER];
    if has_avx2_fma() {
        unsafe {
            #[target_feature(enable = "avx2,fma,f16c")]
            unsafe fn gate_avx(y: &[f32], z: &[f32], v: &mut [f32]) {
                let n = y.len();
                let mut i = 0;
                while i + 8 <= n {
                    let yv = _mm256_loadu_ps(y.as_ptr().add(i));
                    let yh = _mm256_cvtps_ph::<0x00>(yv);
                    let yr = _mm256_cvtph_ps(yh);
                    let zv = _mm256_loadu_ps(z.as_ptr().add(i));
                    let g = silu8_avx(zv);
                    _mm256_storeu_ps(v.as_mut_ptr().add(i), _mm256_mul_ps(yr, g));
                    i += 8;
                }
                while i < n {
                    let yr = crate::dpu::f16_to_f32(crate::dpu::f32_to_f16(y[i]));
                    let zz = z[i];
                    v[i] = yr * (zz / (1.0 + (-zz).exp()));
                    i += 1;
                }
            }
            gate_avx(&y, &proj[0..MAMBA_INNER], &mut v);
        }
    } else {
        for i in 0..MAMBA_INNER {
            let yr = crate::dpu::f16_to_f32(crate::dpu::f32_to_f16(y[i]));
            let zz = proj[i];
            v[i] = yr * (zz / (1.0 + (-zz).exp()));
        }
    }

    // Gated grouped RMSNorm (8 groups of 512) -> f16.
    let gsize = MAMBA_INNER / SSM_GROUPS;
    if has_avx2_fma() {
        unsafe {
            #[target_feature(enable = "avx2,fma,f16c")]
            unsafe fn grouped_avx(
                v: &[f32],
                w: &[f32],
                out: &mut [u16],
                gsize: usize,
                groups: usize,
            ) {
                for g in 0..groups {
                    let base = g * gsize;
                    let vg = &v[base..base + gsize];
                    let sumsq = dot_f32_avx(vg, vg);
                    let inv = 1.0 / (sumsq / gsize as f32 + EPS).sqrt();
                    let vi = _mm256_set1_ps(inv);
                    let mut i = 0;
                    while i + 8 <= gsize {
                        let vv = _mm256_loadu_ps(vg.as_ptr().add(i));
                        let ww = _mm256_loadu_ps(w.as_ptr().add(base + i));
                        let y = _mm256_mul_ps(_mm256_mul_ps(vv, vi), ww);
                        let h = _mm256_cvtps_ph::<0x00>(y);
                        _mm_storeu_si128(out.as_mut_ptr().add(base + i) as *mut __m128i, h);
                        i += 8;
                    }
                    while i < gsize {
                        out[base + i] =
                            crate::dpu::f32_to_f16(vg[i] * inv * w[base + i]);
                        i += 1;
                    }
                }
            }
            grouped_avx(&v, p.ssm_norm, out_vnorm_f16, gsize, SSM_GROUPS);
        }
    } else {
        for g in 0..SSM_GROUPS {
            let base = g * gsize;
            let vg = &v[base..base + gsize];
            let mut ss = 0f32;
            for &x in vg {
                ss += x * x;
            }
            let inv = 1.0 / (ss / gsize as f32 + EPS).sqrt();
            for i in 0..gsize {
                out_vnorm_f16[base + i] =
                    crate::dpu::f32_to_f16(vg[i] * inv * p.ssm_norm[base + i]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Mamba-2 chunk (multi-token, head-major L1d scan)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn conv_chunk_range_avx(
    proj: *const f32,
    w: usize,
    conv_w: *const f32,
    bias: *const f32,
    state: *mut f32,
    out: *mut f32,
    b_lo: usize,
    b_hi: usize,
) {
    for blk in b_lo..b_hi {
        let c = blk * 8;
        let w0 = _mm256_loadu_ps(conv_w.add(c));
        let w1 = _mm256_loadu_ps(conv_w.add(CONV_DIM + c));
        let w2 = _mm256_loadu_ps(conv_w.add(2 * CONV_DIM + c));
        let w3 = _mm256_loadu_ps(conv_w.add(3 * CONV_DIM + c));
        let b = _mm256_loadu_ps(bias.add(c));
        let mut s0 = _mm256_loadu_ps(state.add(c));
        let mut s1 = _mm256_loadu_ps(state.add(CONV_DIM + c));
        let mut s2 = _mm256_loadu_ps(state.add(2 * CONV_DIM + c));
        for t in 0..w {
            let x = _mm256_loadu_ps(proj.add(t * 10304 + MAMBA_INNER + c));
            let mut z = _mm256_mul_ps(w0, s0);
            z = _mm256_fmadd_ps(w1, s1, z);
            z = _mm256_fmadd_ps(w2, s2, z);
            z = _mm256_fmadd_ps(w3, x, z);
            z = _mm256_add_ps(z, b);
            let y = silu8_avx(z);
            _mm256_storeu_ps(out.add(t * CONV_DIM + c), y);
            s0 = s1;
            s1 = s2;
            s2 = x;
        }
        _mm256_storeu_ps(state.add(c), s0);
        _mm256_storeu_ps(state.add(CONV_DIM + c), s1);
        _mm256_storeu_ps(state.add(2 * CONV_DIM + c), s2);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn ssm_chunk_range_avx(
    proj: *const f32,
    w: usize,
    conv_out: *const f32,
    dt_bias: *const f32,
    ssm_a: *const f32,
    ssm_d: *const f32,
    ssm_state: *mut f32,
    y_all: *mut f32,
    h_lo: usize,
    h_hi: usize,
) {
    for h in h_lo..h_hi {
        let s_head = ssm_state.add(h * MAMBA_HEAD_DIM * SSM_STATE);
        let d_h = *ssm_d.add(h);
        let a_h = *ssm_a.add(h);
        let dt_b = *dt_bias.add(h);
        for t in 0..w {
            let raw = *proj.add(t * 10304 + 10240 + h) + dt_b;
            let dt_h = if raw > 20.0 { raw } else { raw.exp().ln_1p() };
            let decay = (dt_h * a_h).exp();
            let decay_v = _mm256_set1_ps(decay);
            let conv_t = conv_out.add(t * CONV_DIM);
            let x_base = conv_t.add(h * MAMBA_HEAD_DIM);
            let b_ptr = conv_t.add(MAMBA_INNER + (h / 8) * SSM_STATE);
            let c_ptr = conv_t.add(MAMBA_INNER + 1024 + (h / 8) * SSM_STATE);
            let y_base = y_all.add(t * MAMBA_INNER + h * MAMBA_HEAD_DIM);
            for d in 0..MAMBA_HEAD_DIM {
                let xv = *x_base.add(d);
                let xdt_v = _mm256_set1_ps(xv * dt_h);
                let row = s_head.add(d * SSM_STATE);
                let mut acc0 = _mm256_setzero_ps();
                let mut acc1 = _mm256_setzero_ps();
                let mut j = 0usize;
                while j < SSM_STATE {
                    let sv0 = _mm256_loadu_ps(row.add(j));
                    let sv1 = _mm256_loadu_ps(row.add(j + 8));
                    let bv0 = _mm256_loadu_ps(b_ptr.add(j));
                    let bv1 = _mm256_loadu_ps(b_ptr.add(j + 8));
                    let cv0 = _mm256_loadu_ps(c_ptr.add(j));
                    let cv1 = _mm256_loadu_ps(c_ptr.add(j + 8));
                    let nv0 = _mm256_fmadd_ps(sv0, decay_v, _mm256_mul_ps(bv0, xdt_v));
                    let nv1 = _mm256_fmadd_ps(sv1, decay_v, _mm256_mul_ps(bv1, xdt_v));
                    _mm256_storeu_ps(row.add(j), nv0);
                    _mm256_storeu_ps(row.add(j + 8), nv1);
                    acc0 = _mm256_fmadd_ps(nv0, cv0, acc0);
                    acc1 = _mm256_fmadd_ps(nv1, cv1, acc1);
                    j += 16;
                }
                let sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
                *y_base.add(d) = sum + d_h * xv;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gate_norm_row_avx(y: *mut f32, z: *const f32, norm: *const f32, out: *mut u16) {
    let zero = _mm256_setzero_ps();
    let mut i = 0usize;
    while i < MAMBA_INNER {
        let yv = _mm256_loadu_ps(y.add(i));
        let yh = _mm256_cvtps_ph::<0x00>(yv);
        let yr = _mm256_cvtph_ps(yh);
        let zv = _mm256_loadu_ps(z.add(i));
        let g = silu8_avx(zv);
        _mm256_storeu_ps(y.add(i), _mm256_mul_ps(yr, g));
        i += 8;
    }
    let gsize = MAMBA_INNER / SSM_GROUPS;
    for g in 0..SSM_GROUPS {
        let base = g * gsize;
        let mut acc = zero;
        let mut j = 0usize;
        while j < gsize {
            let v = _mm256_loadu_ps(y.add(base + j));
            acc = _mm256_fmadd_ps(v, v, acc);
            j += 8;
        }
        let sumsq = hsum256_ps(acc);
        let inv = 1.0 / (sumsq / gsize as f32 + EPS).sqrt();
        let vi = _mm256_set1_ps(inv);
        let mut j = 0usize;
        while j < gsize {
            let v = _mm256_loadu_ps(y.add(base + j));
            let w = _mm256_loadu_ps(norm.add(base + j));
            let o = _mm256_mul_ps(_mm256_mul_ps(v, vi), w);
            let h = _mm256_cvtps_ph::<0x00>(o);
            _mm_storeu_si128(out.add(base + j) as *mut __m128i, h);
            j += 8;
        }
    }
}

/// Multi-token Mamba-2 chunk: parallel depthwise conv1d, head-major SSM scan
/// (each head's 32 KiB state stays in L1d across all `w` tokens), then
/// token-parallel gate + grouped RMSNorm to f16.
pub fn mamba2_chunk(
    proj: &[f32],
    w: usize,
    conv_state: &mut [f32],
    ssm_state: &mut [f32],
    p: &MambaParams,
    out_vnorm_f16: &mut [u16],
) {
    assert!(w >= 1);
    assert!(proj.len() >= w * 10304);
    assert_eq!(conv_state.len(), 3 * CONV_DIM);
    assert_eq!(ssm_state.len(), MAMBA_HEADS * MAMBA_HEAD_DIM * SSM_STATE);
    assert!(out_vnorm_f16.len() >= w * MAMBA_INNER);
    if !has_avx2_fma() {
        for t in 0..w {
            mamba2_step(
                &proj[t * 10304..(t + 1) * 10304],
                conv_state,
                ssm_state,
                p,
                &mut out_vnorm_f16[t * MAMBA_INNER..(t + 1) * MAMBA_INNER],
            );
        }
        return;
    }
    let mut conv_out = vec![0f32; w * CONV_DIM];
    let mut y_all = vec![0f32; w * MAMBA_INNER];
    let nt = num_cpu_threads();
    {
        let proj_addr = proj.as_ptr() as usize;
        let cw_addr = p.conv_w_soa.as_ptr() as usize;
        let bias_addr = p.conv_bias.as_ptr() as usize;
        let state_addr = conv_state.as_mut_ptr() as usize;
        let out_addr = conv_out.as_mut_ptr() as usize;
        let blocks = CONV_DIM / 8;
        parallel_workers(nt, move |wid| {
            let lo = wid * blocks / nt;
            let hi = (wid + 1) * blocks / nt;
            unsafe {
                conv_chunk_range_avx(
                    proj_addr as *const f32,
                    w,
                    cw_addr as *const f32,
                    bias_addr as *const f32,
                    state_addr as *mut f32,
                    out_addr as *mut f32,
                    lo,
                    hi,
                );
            }
        });
    }
    {
        let proj_addr = proj.as_ptr() as usize;
        let conv_addr = conv_out.as_ptr() as usize;
        let dtb_addr = p.dt_bias.as_ptr() as usize;
        let a_addr = p.ssm_a.as_ptr() as usize;
        let d_addr = p.ssm_d.as_ptr() as usize;
        let ssm_addr = ssm_state.as_mut_ptr() as usize;
        let y_addr = y_all.as_mut_ptr() as usize;
        parallel_workers(nt, move |wid| {
            let lo = wid * MAMBA_HEADS / nt;
            let hi = (wid + 1) * MAMBA_HEADS / nt;
            unsafe {
                ssm_chunk_range_avx(
                    proj_addr as *const f32,
                    w,
                    conv_addr as *const f32,
                    dtb_addr as *const f32,
                    a_addr as *const f32,
                    d_addr as *const f32,
                    ssm_addr as *mut f32,
                    y_addr as *mut f32,
                    lo,
                    hi,
                );
            }
        });
    }
    {
        let proj_addr = proj.as_ptr() as usize;
        let y_addr = y_all.as_mut_ptr() as usize;
        let norm_addr = p.ssm_norm.as_ptr() as usize;
        let out_addr = out_vnorm_f16.as_mut_ptr() as usize;
        parallel_workers(nt, move |wid| {
            let mut t = wid;
            while t < w {
                unsafe {
                    gate_norm_row_avx(
                        (y_addr as *mut f32).add(t * MAMBA_INNER),
                        (proj_addr as *const f32).add(t * 10304),
                        norm_addr as *const f32,
                        (out_addr as *mut u16).add(t * MAMBA_INNER),
                    );
                }
                t += nt;
            }
        });
    }
}

// ---------------------------------------------------------------------------
// MoE router / activation / combine
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub struct MoeRoute {
    pub idx: [u32; TOP_K],
    pub weights: [f32; TOP_K],
}

pub fn moe_route(gate_w: &[f32], exp_bias: &[f32], h: &[f32]) -> MoeRoute {
    assert!(gate_w.len() >= N_EXPERTS * HIDDEN && h.len() >= HIDDEN);
    let mut logits = [0f32; N_EXPERTS];
    let avx = has_avx2_fma();
    let lp = logits.as_mut_ptr() as usize;
    let gate_w = &gate_w[..N_EXPERTS * HIDDEN];
    let hv = &h[..HIDDEN];
    let nt = num_cpu_threads();
    if nt <= 1 {
        for row in 0..N_EXPERTS {
            let w = &gate_w[row * HIDDEN..(row + 1) * HIDDEN];
            logits[row] = if avx {
                unsafe { dot_f32_avx(w, hv) }
            } else {
                dot_f32_scalar(w, hv)
            };
        }
    } else {
        parallel_workers(nt, move |wid| {
            let lo = wid * N_EXPERTS / nt;
            let hi = (wid + 1) * N_EXPERTS / nt;
            for row in lo..hi {
                let w = &gate_w[row * HIDDEN..(row + 1) * HIDDEN];
                let v = if avx {
                    unsafe { dot_f32_avx(w, hv) }
                } else {
                    dot_f32_scalar(w, hv)
                };
                unsafe {
                    *(lp as *mut f32).add(row) = v;
                }
            }
        });
    }

    let mut scores = [0f32; N_EXPERTS];
    let mut biased = [0f32; N_EXPERTS];
    for i in 0..N_EXPERTS {
        let s = 1.0 / (1.0 + (-logits[i]).exp());
        scores[i] = s;
        biased[i] = s + exp_bias[i];
    }
    let mut used = [false; N_EXPERTS];
    let mut idx = [0u32; TOP_K];
    let mut w = [0f32; TOP_K];
    let mut sum = 0f32;
    for k in 0..TOP_K {
        let mut best = -1isize;
        let mut best_v = f32::NEG_INFINITY;
        for i in 0..N_EXPERTS {
            if !used[i] && biased[i] > best_v {
                best_v = biased[i];
                best = i as isize;
            }
        }
        let bi = best as usize;
        used[bi] = true;
        idx[k] = bi as u32;
        w[k] = scores[bi];
        sum += scores[bi];
    }
    let denom = sum + 1e-20;
    for k in 0..TOP_K {
        w[k] = w[k] / denom * 2.5;
    }
    MoeRoute { idx, weights: w }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn router_dot_block8_avx(
    gate_w: *const u16,
    h: *const f32,
    m: usize,
    t0: usize,
    logits: *mut f32,
) {
    let ntok = (m - t0).min(8);
    let mut hs = [0usize; 8];
    for t in 0..ntok {
        hs[t] = h.add((t0 + t) * HIDDEN) as usize;
    }
    for row in 0..N_EXPERTS {
        let wptr = gate_w.add(row * HIDDEN);
        let mut acc = [_mm256_setzero_ps(); 8];
        let mut i = 0usize;
        while i + 16 <= HIDDEN {
            let w16 = _mm256_loadu_si256(wptr.add(i) as *const __m256i);
            let wlo = _mm256_cvtph_ps(_mm256_castsi256_si128(w16));
            let whi = _mm256_cvtph_ps(_mm256_extracti128_si256(w16, 1));
            for t in 0..ntok {
                let hp = hs[t] as *const f32;
                acc[t] = _mm256_fmadd_ps(wlo, _mm256_loadu_ps(hp.add(i)), acc[t]);
                acc[t] = _mm256_fmadd_ps(whi, _mm256_loadu_ps(hp.add(i + 8)), acc[t]);
            }
            i += 16;
        }
        for t in 0..ntok {
            *logits.add((t0 + t) * N_EXPERTS + row) = hsum256_ps(acc[t]);
        }
    }
}

/// Batched router for prefill: computes logits for `m` tokens in 8-token
/// blocks (gate matrix loaded once per 8 tokens), then top-k per token.
pub fn moe_route_batch_f16(
    gate_w: &[u16],
    exp_bias: &[f32],
    h: &[f32],
    m: usize,
) -> Vec<MoeRoute> {
    assert!(gate_w.len() >= N_EXPERTS * HIDDEN);
    assert!(h.len() >= m * HIDDEN);
    let mut logits = vec![0f32; m * N_EXPERTS];
    if m == 0 {
        return Vec::new();
    }
    let avx = has_avx2_fma();
    if avx {
        let gw_addr = gate_w.as_ptr() as usize;
        let h_addr = h.as_ptr() as usize;
        let l_addr = logits.as_mut_ptr() as usize;
        let nblocks = (m + 7) / 8;
        parallel_for(nblocks, move |blk| {
            unsafe {
                router_dot_block8_avx(
                    gw_addr as *const u16,
                    h_addr as *const f32,
                    m,
                    blk * 8,
                    l_addr as *mut f32,
                );
            }
        });
    } else {
        let gate_w = &gate_w[..N_EXPERTS * HIDDEN];
        for t in 0..m {
            let hv = &h[t * HIDDEN..(t + 1) * HIDDEN];
            for row in 0..N_EXPERTS {
                let w = &gate_w[row * HIDDEN..(row + 1) * HIDDEN];
                let mut sum = 0f32;
                for j in 0..HIDDEN {
                    sum += crate::dpu::f16_to_f32(w[j]) * hv[j];
                }
                logits[t * N_EXPERTS + row] = sum;
            }
        }
    }
    let mut out = vec![
        MoeRoute {
            idx: [0u32; TOP_K],
            weights: [0f32; TOP_K],
        };
        m
    ];
    let out_addr = out.as_mut_ptr() as usize;
    let log_addr = logits.as_ptr() as usize;
    let bias = &exp_bias[..N_EXPERTS];
    parallel_for(m, move |t| {
        unsafe {
            let row = std::slice::from_raw_parts(
                (log_addr as *const f32).add(t * N_EXPERTS),
                N_EXPERTS,
            );
            let mut scores = [0f32; N_EXPERTS];
            let mut biased = [0f32; N_EXPERTS];
            for i in 0..N_EXPERTS {
                let sg = 1.0 / (1.0 + (-row[i]).exp());
                scores[i] = sg;
                biased[i] = sg + bias[i];
            }
            let mut used = [false; N_EXPERTS];
            let mut idx = [0u32; TOP_K];
            let mut w = [0f32; TOP_K];
            let mut sum = 0f32;
            for k in 0..TOP_K {
                let mut best = 0usize;
                let mut best_v = f32::NEG_INFINITY;
                for i in 0..N_EXPERTS {
                    if !used[i] && biased[i] > best_v {
                        best_v = biased[i];
                        best = i;
                    }
                }
                used[best] = true;
                idx[k] = best as u32;
                w[k] = scores[best];
                sum += scores[best];
            }
            let denom = sum + 1e-20;
            for k in 0..TOP_K {
                w[k] = w[k] / denom * 2.5;
            }
            *(out_addr as *mut MoeRoute).add(t) = MoeRoute { idx, weights: w };
        }
    });
    out
}

pub fn relu2_f16_to_f16(src: &[u16], dst: &mut [u16]) {
    let n = src.len().min(dst.len());
    if has_avx2_fma() {
        unsafe {
            #[target_feature(enable = "avx2,fma,f16c")]
            unsafe fn go(src: &[u16], dst: &mut [u16]) {
                let n = src.len();
                let zero = _mm256_setzero_ps();
                let mut i = 0;
                while i + 8 <= n {
                    let h = _mm_loadu_si128(src.as_ptr().add(i) as *const __m128i);
                    let x = _mm256_cvtph_ps(h);
                    let r = _mm256_max_ps(zero, x);
                    let y = _mm256_mul_ps(r, r);
                    let oh = _mm256_cvtps_ph::<0x00>(y);
                    _mm_storeu_si128(dst.as_mut_ptr().add(i) as *mut __m128i, oh);
                    i += 8;
                }
                while i < n {
                    let x = crate::dpu::f16_to_f32(src[i]);
                    let r = x.max(0.0);
                    dst[i] = crate::dpu::f32_to_f16(r * r);
                    i += 1;
                }
            }
            go(&src[..n], &mut dst[..n]);
        }
    } else {
        for i in 0..n {
            let x = crate::dpu::f16_to_f32(src[i]);
            let r = if x > 0.0 { x } else { 0.0 };
            dst[i] = crate::dpu::f32_to_f16(r * r);
        }
    }
}

pub fn relu2_f16_inplace(buf: &mut [u16]) {
    if has_avx2_fma() {
        unsafe {
            #[target_feature(enable = "avx2,fma,f16c")]
            unsafe fn go(buf: &mut [u16]) {
                let n = buf.len();
                let zero = _mm256_setzero_ps();
                let mut i = 0;
                while i + 8 <= n {
                    let h = _mm_loadu_si128(buf.as_ptr().add(i) as *const __m128i);
                    let x = _mm256_cvtph_ps(h);
                    let r = _mm256_max_ps(zero, x);
                    let y = _mm256_mul_ps(r, r);
                    let oh = _mm256_cvtps_ph::<0x00>(y);
                    _mm_storeu_si128(buf.as_mut_ptr().add(i) as *mut __m128i, oh);
                    i += 8;
                }
                while i < n {
                    let x = crate::dpu::f16_to_f32(buf[i]);
                    let r = if x > 0.0 { x } else { 0.0 };
                    buf[i] = crate::dpu::f32_to_f16(r * r);
                    i += 1;
                }
            }
            go(buf);
        }
    } else {
        for v in buf.iter_mut() {
            let x = crate::dpu::f16_to_f32(*v);
            let r = if x > 0.0 { x } else { 0.0 };
            *v = crate::dpu::f32_to_f16(r * r);
        }
    }
}

/// `dst[i] += coeff * f16(src[i])` for f32 routed-expert accumulation.
pub fn axpy_f16_row(dst: &mut [f32], src: &[u16], coeff: f32) {
    let n = dst.len().min(src.len());
    if has_avx2_fma() {
        unsafe {
            #[target_feature(enable = "avx2,fma,f16c")]
            unsafe fn go(dst: &mut [f32], src: &[u16], coeff: f32) {
                let c = _mm256_set1_ps(coeff);
                let n = dst.len();
                let mut i = 0;
                while i + 8 <= n {
                    let h = _mm_loadu_si128(src.as_ptr().add(i) as *const __m128i);
                    let v = _mm256_cvtph_ps(h);
                    let d = _mm256_loadu_ps(dst.as_ptr().add(i));
                    _mm256_storeu_ps(
                        dst.as_mut_ptr().add(i),
                        _mm256_fmadd_ps(v, c, d),
                    );
                    i += 8;
                }
                while i < n {
                    dst[i] += coeff * crate::dpu::f16_to_f32(src[i]);
                    i += 1;
                }
            }
            go(&mut dst[..n], &src[..n], coeff);
        }
    } else {
        for i in 0..n {
            dst[i] += coeff * crate::dpu::f16_to_f32(src[i]);
        }
    }
}

/// Fused f16 -> f32 residual add: `dst[i] += f16(src[i])`.
pub fn add_f16_slice(src: &[u16], dst: &mut [f32]) {    let n = src.len().min(dst.len());
    if has_avx2_fma() {
        unsafe {
            #[target_feature(enable = "avx2,fma,f16c")]
            unsafe fn go(src: &[u16], dst: &mut [f32]) {
                let n = src.len();
                let mut i = 0;
                while i + 8 <= n {
                    let h = _mm_loadu_si128(src.as_ptr().add(i) as *const __m128i);
                    let v = _mm256_cvtph_ps(h);
                    let d = _mm256_loadu_ps(dst.as_ptr().add(i));
                    _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_add_ps(d, v));
                    i += 8;
                }
                while i < n {
                    dst[i] += crate::dpu::f16_to_f32(src[i]);
                    i += 1;
                }
            }
            go(&src[..n], &mut dst[..n]);
        }
    } else {
        for i in 0..n {
            dst[i] += crate::dpu::f16_to_f32(src[i]);
        }
    }
}

/// Combine tile-interleaved down_fused output directly into the residual:
/// routed tile k lives at `out[tile_starts[k] .. +HIDDEN]`, shared rows for
/// hidden block t (448 each) at `out[tile_starts[t] + HIDDEN .. +448]`.
pub fn moe_combine_tiled(
    out_f16: &[u16],
    tile_starts: &[usize; TOP_K],
    weights: &[f32; TOP_K],
    residual: &mut [f32],
) {
    const SH_ROWS: usize = 448;
    let n = residual.len().min(HIDDEN);
    if has_avx2_fma() {
        unsafe {
            #[target_feature(enable = "avx2,fma,f16c")]
            unsafe fn go(
                out: &[u16],
                starts: &[usize; TOP_K],
                weights: &[f32; TOP_K],
                residual: &mut [f32],
            ) {
                let n = residual.len();
                let ws: [__m256; TOP_K] =
                    std::array::from_fn(|k| _mm256_set1_ps(weights[k]));
                let mut i = 0usize;
                while i < n {
                    let t = i / SH_ROWS;
                    let local = i % SH_ROWS;
                    let sh_off = starts[t.min(TOP_K - 1)] + HIDDEN + local;
                    let mut acc = _mm256_cvtph_ps(_mm_loadu_si128(
                        out.as_ptr().add(sh_off) as *const __m128i
                    ));
                    for k in 0..TOP_K {
                        let base = starts[k] + i;
                        let h = _mm_loadu_si128(out.as_ptr().add(base) as *const __m128i);
                        let v = _mm256_cvtph_ps(h);
                        acc = _mm256_fmadd_ps(v, ws[k], acc);
                    }
                    let dh = _mm256_cvtps_ph::<0x00>(acc);
                    let dr = _mm256_cvtph_ps(dh);
                    let res = _mm256_loadu_ps(residual.as_ptr().add(i));
                    _mm256_storeu_ps(residual.as_mut_ptr().add(i), _mm256_add_ps(res, dr));
                    i += 8;
                }
            }
            go(out_f16, tile_starts, weights, &mut residual[..n]);
        }
    } else {
        for i in 0..n {
            let t = i / SH_ROWS;
            let local = i % SH_ROWS;
            let mut acc =
                crate::dpu::f16_to_f32(out_f16[tile_starts[t.min(TOP_K - 1)] + HIDDEN + local]);
            for k in 0..TOP_K {
                acc += weights[k] * crate::dpu::f16_to_f32(out_f16[tile_starts[k] + i]);
            }
            let dr = crate::dpu::f16_to_f32(crate::dpu::f32_to_f16(acc));
            residual[i] += dr;
        }
    }
}

/// Sum six weighted routed-expert f16 down outputs into f32 `[2688]`.
pub fn moe_routed_sum(routed_tiles: &[u16], weights: &[f32; TOP_K], out: &mut [f32]) {
    assert!(routed_tiles.len() >= TOP_K * HIDDEN && out.len() >= HIDDEN);
    let n = HIDDEN;
    if has_avx2_fma() {
        unsafe {
            #[target_feature(enable = "avx2,fma,f16c")]
            unsafe fn go(routed: &[u16], weights: &[f32; TOP_K], out: &mut [f32]) {
                let ws: [__m256; TOP_K] = std::array::from_fn(|k| _mm256_set1_ps(weights[k]));
                let mut i = 0;
                while i + 8 <= HIDDEN {
                    let mut acc = _mm256_setzero_ps();
                    for k in 0..TOP_K {
                        let h = _mm_loadu_si128(
                            routed.as_ptr().add(k * HIDDEN + i) as *const __m128i
                        );
                        let v = _mm256_cvtph_ps(h);
                        acc = _mm256_fmadd_ps(v, ws[k], acc);
                    }
                    _mm256_storeu_ps(out.as_mut_ptr().add(i), acc);
                    i += 8;
                }
                while i < HIDDEN {
                    let mut acc = 0f32;
                    for k in 0..TOP_K {
                        acc += weights[k] * crate::dpu::f16_to_f32(routed[k * HIDDEN + i]);
                    }
                    out[i] = acc;
                    i += 1;
                }
            }
            go(&routed_tiles[..TOP_K * HIDDEN], weights, &mut out[..HIDDEN]);
        }
    } else {
        for i in 0..n {
            let mut acc = 0f32;
            for k in 0..TOP_K {
                acc += weights[k] * crate::dpu::f16_to_f32(routed_tiles[k * HIDDEN + i]);
            }
            out[i] = acc;
        }
    }
}

/// Add shared down to a precomputed routed sum, round delta to f16, add to residual.
pub fn moe_finish_shared(routed_sum: &mut [f32], shared_down: &[u16], residual: &mut [f32]) {
    let n = HIDDEN;
    if has_avx2_fma() {
        unsafe {
            #[target_feature(enable = "avx2,fma,f16c")]
            unsafe fn go(routed: &mut [f32], shared: &[u16], residual: &mut [f32]) {
                let mut i = 0;
                while i + 8 <= HIDDEN {
                    let r = _mm256_loadu_ps(routed.as_ptr().add(i));
                    let h = _mm_loadu_si128(shared.as_ptr().add(i) as *const __m128i);
                    let s = _mm256_cvtph_ps(h);
                    let d = _mm256_add_ps(r, s);
                    let dh = _mm256_cvtps_ph::<0x00>(d);
                    let dr = _mm256_cvtph_ps(dh);
                    let x = _mm256_loadu_ps(residual.as_ptr().add(i));
                    _mm256_storeu_ps(residual.as_mut_ptr().add(i), _mm256_add_ps(x, dr));
                    i += 8;
                }
                while i < HIDDEN {
                    let d = routed[i] + crate::dpu::f16_to_f32(shared[i]);
                    let dr = crate::dpu::f16_to_f32(crate::dpu::f32_to_f16(d));
                    residual[i] += dr;
                    i += 1;
                }
            }
            go(routed_sum, shared_down, residual);
        }
    } else {
        for i in 0..n {
            let d = routed_sum[i] + crate::dpu::f16_to_f32(shared_down[i]);
            let dr = crate::dpu::f16_to_f32(crate::dpu::f32_to_f16(d));
            residual[i] += dr;
        }
    }
}

/// Combine weighted routed down outputs + shared down and add to residual:
/// `residual += sum_k w[k] * routed[k] + shared`, rounding the delta to f16.
pub fn moe_combine(
    routed: &[u16], // [TOP_K][HIDDEN]
    shared: &[u16], // [HIDDEN]
    weights: &[f32; TOP_K],
    residual: &mut [f32],
) {
    assert!(routed.len() >= TOP_K * HIDDEN && shared.len() >= HIDDEN);
    let n = residual.len().min(HIDDEN);
    if has_avx2_fma() {
        unsafe {
            #[target_feature(enable = "avx2,fma,f16c")]
            unsafe fn go(
                routed: &[u16],
                shared: &[u16],
                weights: &[f32; TOP_K],
                residual: &mut [f32],
            ) {
                let n = residual.len();
                let ws: [__m256; TOP_K] = std::array::from_fn(|k| _mm256_set1_ps(weights[k]));
                let mut i = 0;
                while i + 8 <= n {
                    let mut acc = _mm256_cvtph_ps(_mm_loadu_si128(
                        shared.as_ptr().add(i) as *const __m128i
                    ));
                    for k in 0..TOP_K {
                        let base = k * HIDDEN + i;
                        let h = _mm_loadu_si128(routed.as_ptr().add(base) as *const __m128i);
                        let v = _mm256_cvtph_ps(h);
                        acc = _mm256_fmadd_ps(v, ws[k], acc);
                    }
                    let dh = _mm256_cvtps_ph::<0x00>(acc);
                    let dr = _mm256_cvtph_ps(dh);
                    let res = _mm256_loadu_ps(residual.as_ptr().add(i));
                    _mm256_storeu_ps(residual.as_mut_ptr().add(i), _mm256_add_ps(res, dr));
                    i += 8;
                }
                while i < n {
                    let mut acc = crate::dpu::f16_to_f32(shared[i]);
                    for k in 0..TOP_K {
                        acc += weights[k] * crate::dpu::f16_to_f32(routed[k * HIDDEN + i]);
                    }
                    let dr = crate::dpu::f16_to_f32(crate::dpu::f32_to_f16(acc));
                    residual[i] += dr;
                    i += 1;
                }
            }
            go(routed, shared, weights, &mut residual[..n]);
        }
    } else {
        for i in 0..n {
            let mut acc = crate::dpu::f16_to_f32(shared[i]);
            for k in 0..TOP_K {
                acc += weights[k] * crate::dpu::f16_to_f32(routed[k * HIDDEN + i]);
            }
            let dr = crate::dpu::f16_to_f32(crate::dpu::f32_to_f16(acc));
            residual[i] += dr;
        }
    }
}

// ---------------------------------------------------------------------------
// INT8 KV-cache GQA NoPE attention
// ---------------------------------------------------------------------------

fn quantize_i8_len(src_f32: &[f32], dst: &mut [i8]) -> f32 {
    let mut amax = 0f32;
    for &x in src_f32 {
        let a = x.abs();
        if a > amax {
            amax = a;
        }
    }
    let scale = if amax == 0.0 { 1.0 } else { amax / 127.0 };
    let inv = 1.0 / scale;
    for i in 0..src_f32.len() {
        let c = (src_f32[i] * inv).round().clamp(-127.0, 127.0) as i8;
        dst[i] = c;
    }
    scale
}

fn quantize_i8_f16(src: &[u16], dst: &mut [i8], tmp: &mut [f32]) -> f32 {
    f16_to_f32_slice(src, tmp);
    quantize_i8_len(tmp, dst)
}

fn quantize_i16_f16(src: &[u16], dst: &mut [i16], tmp: &mut [f32]) -> f32 {
    f16_to_f32_slice(src, tmp);
    let mut amax = 0f32;
    for &x in tmp.iter() {
        let a = x.abs();
        if a > amax {
            amax = a;
        }
    }
    let scale = if amax == 0.0 { 1.0 } else { amax / 32767.0 };
    let inv = 1.0 / scale;
    for i in 0..tmp.len() {
        dst[i] = (tmp[i] * inv).round().clamp(-32767.0, 32767.0) as i16;
    }
    scale
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_i8_128_avx(q: *const i8, k: *const i8) -> i32 {
    let ones16 = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_si256();
    for c in 0..4 {
        let qv = _mm256_loadu_si256(q.add(c * 32) as *const __m256i);
        let kv = _mm256_loadu_si256(k.add(c * 32) as *const __m256i);
        let aq = _mm256_abs_epi8(qv);
        let sk = _mm256_sign_epi8(kv, qv);
        let prod16 = _mm256_maddubs_epi16(aq, sk);
        let prod32 = _mm256_madd_epi16(prod16, ones16);
        acc = _mm256_add_epi32(acc, prod32);
    }
    let mut lanes = [0i32; 8];
    _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc);
    lanes.iter().sum()
}

#[inline]
fn dot_i8_128(q: &[i8], k: &[i8]) -> i32 {
    if has_avx2_fma() {
        unsafe { dot_i8_128_avx(q.as_ptr(), k.as_ptr()) }
    } else {
        let mut s = 0i32;
        for i in 0..128 {
            s += q[i] as i32 * k[i] as i32;
        }
        s
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn i8_to_f32_128_avx(src: *const i8, dst: *mut f32) {
    for c in 0..16 {
        let bytes = _mm_loadl_epi64(src.add(c * 8) as *const __m128i);
        let iv = _mm256_cvtepi8_epi32(bytes);
        let fv = _mm256_cvtepi32_ps(iv);
        _mm256_storeu_ps(dst.add(c * 8), fv);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_i8_128_avx(acc: *mut f32, v_i8: *const i8, coeff: f32) {
    let c = _mm256_set1_ps(coeff);
    for ch in 0..8 {
        // 16 int8 per iteration -> two 8-wide f32 FMAs
        let b = _mm_loadu_si128(v_i8.add(ch * 16) as *const __m128i);
        let i16v = _mm256_cvtepi8_epi16(b);
        let lo_i = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(i16v));
        let hi_i = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(i16v, 1));
        let lo = _mm256_cvtepi32_ps(lo_i);
        let hi = _mm256_cvtepi32_ps(hi_i);
        let a0 = _mm256_loadu_ps(acc.add(ch * 16));
        let a1 = _mm256_loadu_ps(acc.add(ch * 16 + 8));
        _mm256_storeu_ps(acc.add(ch * 16), _mm256_fmadd_ps(lo, c, a0));
        _mm256_storeu_ps(acc.add(ch * 16 + 8), _mm256_fmadd_ps(hi, c, a1));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn scale_acc_128_avx(acc: *mut f32, alpha: f32) {
    let a = _mm256_set1_ps(alpha);
    for c in 0..16 {
        let v = _mm256_loadu_ps(acc.add(c * 8));
        _mm256_storeu_ps(acc.add(c * 8), _mm256_mul_ps(v, a));
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn exp_slice16_avx(row: &mut [f32; 16]) {
    for ch in 0..2 {
        let p = row.as_mut_ptr().add(ch * 8);
        let v = _mm256_loadu_ps(p);
        let e = exp8_avx(v);
        _mm256_storeu_ps(p, e);
    }
}

/// Append M tokens' K/V from fused QKV f16 output rows to the INT8 cache.
fn append_kv_chunk(
    kv: &mut KvCache,
    layer: usize,
    pos_start: usize,
    qkv_f16: &[u16],
    m: usize,
) {
    let mut tmp = [0f32; HEAD_DIM];
    let mut codes = [0i8; HEAD_DIM];
    for j in 0..m {
        let pos = pos_start + j;
        let row = &qkv_f16[j * 4608..(j + 1) * 4608];
        for kvh in 0..N_KV_HEADS {
            // K at 4096 + kvh*128, V at 4352 + kvh*128
            let ksrc = &row[4096 + kvh * HEAD_DIM..4096 + (kvh + 1) * HEAD_DIM];
            let ks = quantize_i8_f16(ksrc, &mut codes, &mut tmp);
            kv.set_token(layer, kvh, pos, &codes, ks, &codes, 0.0);
            let vsrc = &row[4352 + kvh * HEAD_DIM..4352 + (kvh + 1) * HEAD_DIM];
            let vs = quantize_i8_f16(vsrc, &mut codes, &mut tmp);
            let voff = pos * HEAD_DIM;
            kv.v_head_mut(layer, kvh)[voff..voff + HEAD_DIM].copy_from_slice(&codes);
            kv.v_scale_head_mut(layer, kvh)[pos] = vs;
            kv.pack_v_token(layer, kvh, pos, &codes);
        }
    }
}

// Shared scratch layout uses const capacity: 8 heads * 16 tokens = 128 states.
const ATTN_BLOCK: usize = 16;

struct AttnScratch {
    q_i8: [i8; 128 * 128],
    q_scale: [f32; 128],
    m_run: [f32; 128],
    l_run: [f32; 128],
    acc: [f32; 128 * 128],
    scores: [f32; 128 * ATTN_BLOCK],
    v_f32: [f32; ATTN_BLOCK * 128],
}

fn attend_group_fallback(
    k_head: &[i8],
    v_head: &[i8],
    k_scales: &[f32],
    v_scales: &[f32],
    qkv_f16: &[u16],
    pos_start: usize,
    m: usize,
    head_base: usize,
    out_f16: &mut [u16],
) {
    let nst = m * 8;
    let mut tmp = [0f32; HEAD_DIM];
    let mut scratch = AttnScratch {
        q_i8: [0i8; 128 * 128],
        q_scale: [0f32; 128],
        m_run: [0f32; 128],
        l_run: [0f32; 128],
        acc: [0f32; 128 * 128],
        scores: [0f32; 128 * ATTN_BLOCK],
        v_f32: [0f32; ATTN_BLOCK * 128],
    };
    let s = &mut scratch;
    for j in 0..m {
        let row = &qkv_f16[j * 4608..(j + 1) * 4608];
        for hh in 0..8 {
            let st = j * 8 + hh;
            let h_abs = head_base + hh;
            let qsrc = &row[h_abs * HEAD_DIM..(h_abs + 1) * HEAD_DIM];
            let qs = quantize_i8_f16(qsrc, &mut s.q_i8[st * 128..st * 128 + 128], &mut tmp);
            s.q_scale[st] = qs;
            s.m_run[st] = f32::NEG_INFINITY;
            s.l_run[st] = 0.0;
        }
    }
    // acc already zeroed by Box alloc.
    let avx = has_avx2_fma();
    let total_keys = pos_start + m;
    let mut s0 = 0usize;
    while s0 < total_keys {
        let len = ATTN_BLOCK.min(total_keys - s0);
        // Dequantize V block into f32 once.
        for si in 0..len {
            let vptr = &v_head[(s0 + si) * HEAD_DIM..(s0 + si + 1) * HEAD_DIM];
            let dst = &mut s.v_f32[si * HEAD_DIM..(si + 1) * HEAD_DIM];
            if avx {
                unsafe { i8_to_f32_128_avx(vptr.as_ptr(), dst.as_mut_ptr()) };
            } else {
                for i in 0..HEAD_DIM {
                    dst[i] = vptr[i] as f32;
                }
            }
        }
        // Compute QK scores for all states/keys in the block.
        for si in 0..len {
            let key_pos = s0 + si;
            let kptr = &k_head[key_pos * HEAD_DIM..(key_pos + 1) * HEAD_DIM];
            let ksc = k_scales[key_pos];
            for j in 0..m {
                let invalid = key_pos > pos_start + j;
                for hh in 0..8 {
                    let st = j * 8 + hh;
                    let slot = &mut s.scores[st * ATTN_BLOCK + si];
                    if invalid {
                        *slot = -1.0e30;
                    } else {
                        let qptr = &s.q_i8[st * 128..st * 128 + 128];
                        let d = dot_i8_128(qptr, kptr) as f32;
                        *slot = d * s.q_scale[st] * ksc * HIDDEN_DIV_SQRT_HEAD;
                    }
                }
            }
        }
        if len < ATTN_BLOCK {
            for st in 0..nst {
                let row = &mut s.scores[st * ATTN_BLOCK..st * ATTN_BLOCK + ATTN_BLOCK];
                for t in len..ATTN_BLOCK {
                    row[t] = -1.0e30;
                }
            }
        }
        // Softmax update + V accumulation per state.
        for st in 0..nst {
            let row_ptr = unsafe { s.scores.as_mut_ptr().add(st * ATTN_BLOCK) };
            let row: &mut [f32; ATTN_BLOCK] =
                unsafe { &mut *(row_ptr as *mut [f32; ATTN_BLOCK]) };
            let mut bmax = f32::NEG_INFINITY;
            for t in 0..len {
                if row[t] > bmax {
                    bmax = row[t];
                }
            }
            let old = s.m_run[st];
            let newmax = old.max(bmax);
            let alpha = if old == f32::NEG_INFINITY || newmax == old {
                1.0
            } else {
                exp_scalar_fast(old - newmax)
            };
            if alpha != 1.0 {
                let acc_ptr = unsafe { s.acc.as_mut_ptr().add(st * 128) };
                if avx {
                    unsafe { scale_acc_128_avx(acc_ptr, alpha) };
                } else {
                    for i in 0..128 {
                        unsafe { *acc_ptr.add(i) *= alpha };
                    }
                }
                s.l_run[st] *= alpha;
            }
            s.m_run[st] = newmax;
            // Vectorized exp(score - newmax) over 16 slots.
            let negmax = -newmax;
            for t in 0..ATTN_BLOCK {
                // invalid entries (-1e30) stay effectively zero after clamp
                if t >= len {
                    row[t] = -1.0e30;
                } else {
                    row[t] += negmax;
                }
            }
            if avx {
                unsafe { exp_slice16_avx(row) };
            } else {
                for t in 0..len {
                    row[t] = row[t].exp();
                }
                for t in len..ATTN_BLOCK {
                    row[t] = 0.0;
                }
            }
            let mut sumw = 0f32;
            for t in 0..len {
                if row[t] < 1.0e-30 {
                    row[t] = 0.0;
                }
                sumw += row[t];
            }
            s.l_run[st] += sumw;
            if sumw == 0.0 {
                continue;
            }
            let acc_ptr = unsafe { s.acc.as_mut_ptr().add(st * 128) };
            for si in 0..len {
                let w = row[si];
                if w == 0.0 {
                    continue;
                }
                let coeff = w * v_scales[s0 + si];
                let vptr = &s.v_f32[si * HEAD_DIM..(si + 1) * HEAD_DIM];
                if avx {
                    unsafe {
                        let c = _mm256_set1_ps(coeff);
                        for ch in 0..16 {
                            let vv = _mm256_loadu_ps(vptr.as_ptr().add(ch * 8));
                            let av = _mm256_loadu_ps(acc_ptr.add(ch * 8));
                            _mm256_storeu_ps(
                                acc_ptr.add(ch * 8),
                                _mm256_fmadd_ps(vv, c, av),
                            );
                        }
                    }
                } else {
                    for i in 0..HEAD_DIM {
                        unsafe { *acc_ptr.add(i) += coeff * vptr[i] };
                    }
                }
            }
        }
        s0 += ATTN_BLOCK;
    }
    // Normalize and write f16 attention outputs.
    for j in 0..m {
        for hh in 0..8 {
            let st = j * 8 + hh;
            let h_abs = head_base + hh;
            let invl = if s.l_run[st] > 0.0 {
                1.0 / s.l_run[st]
            } else {
                0.0
            };
            let acc = &s.acc[st * 128..st * 128 + 128];
            let dst = &mut out_f16[j * 4096 + h_abs * HEAD_DIM
                ..j * 4096 + (h_abs + 1) * HEAD_DIM];
            if avx {
                unsafe {
                    #[target_feature(enable = "avx2,f16c")]
                    unsafe fn store_norm(acc: &[f32], invl: f32, dst: &mut [u16]) {
                        let vi = _mm256_set1_ps(invl);
                        let mut i = 0;
                        while i + 8 <= 128 {
                            let v = _mm256_mul_ps(_mm256_loadu_ps(acc.as_ptr().add(i)), vi);
                            let h = _mm256_cvtps_ph::<0x00>(v);
                            _mm_storeu_si128(dst.as_mut_ptr().add(i) as *mut __m128i, h);
                            i += 8;
                        }
                        while i < 128 {
                            dst[i] = crate::dpu::f32_to_f16(acc[i] * invl);
                            i += 1;
                        }
                    }
                    store_norm(acc, invl, dst);
                }
            } else {
                for i in 0..128 {
                    dst[i] = crate::dpu::f32_to_f16(acc[i] * invl);
                }
            }
        }
    }
}


#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn attend_group_avx(
    k_head: &[i8],
    v_head: &[i8],
    k_scales: &[f32],
    v_scales: &[f32],
    qkv_f16: &[u16],
    pos_start: usize,
    m: usize,
    head_base: usize,
    out_f16: &mut [u16],
) {
    let nst = m * 8;
    let mut tmp = [0f32; HEAD_DIM];
    let mut q_i16 = [0i16; 128 * 128];
    let mut q_scale = [0f32; 128];
    let mut m_run = [f32::NEG_INFINITY; 128];
    let mut l_run = [0f32; 128];
    let mut acc = [0f32; 128 * 128];
    let mut scores = [0f32; 128 * ATTN_BLOCK];
    let mut v_f32 = [0f32; ATTN_BLOCK * 128];
    let mut cvec = [_mm256_setzero_ps(); ATTN_BLOCK];

    // Quantize Q per (token, head) to int16 (near-exact vs f16 NPU output).
    for j in 0..m {
        let row = &qkv_f16[j * 4608..(j + 1) * 4608];
        for hh in 0..8 {
            let st = j * 8 + hh;
            let h_abs = head_base + hh;
            let qsrc = &row[h_abs * HEAD_DIM..(h_abs + 1) * HEAD_DIM];
            let qs = quantize_i16_f16(
                qsrc,
                &mut q_i16[st * 128..st * 128 + 128],
                &mut tmp,
            );
            q_scale[st] = qs;
        }
    }
    let total_keys = pos_start + m;
    let inv_scale = HIDDEN_DIV_SQRT_HEAD;
    let mut s0 = 0usize;
    while s0 < total_keys {
        let len = ATTN_BLOCK.min(total_keys - s0);
        // Dequantize V block once.
        for si in 0..len {
            let src = v_head.as_ptr().add((s0 + si) * HEAD_DIM);
            let dst = v_f32.as_mut_ptr().add(si * HEAD_DIM);
            for c in 0..16 {
                let b = _mm_loadl_epi64(src.add(c * 8) as *const __m128i);
                let iv = _mm256_cvtepi8_epi32(b);
                let fv = _mm256_cvtepi32_ps(iv);
                _mm256_storeu_ps(dst.add(c * 8), fv);
            }
        }
        // Compute scores: key outer, load K once for 8 query heads x M.
        for si in 0..len {
            let key_pos = s0 + si;
            let kptr = k_head.as_ptr().add(key_pos * HEAD_DIM);
            let ksc = *k_scales.get_unchecked(key_pos);
            for j in 0..m {
                let invalid = key_pos > pos_start + j;
                for hh in 0..8 {
                    let st = j * 8 + hh;
                    let slot = scores.as_mut_ptr().add(st * ATTN_BLOCK + si);
                    if invalid {
                        *slot = -1.0e30;
                    } else {
                        let qptr = q_i16.as_ptr().add(st * 128);
                        let mut av = _mm256_setzero_si256();
                        for c in 0..8 {
                            let qv = _mm256_loadu_si256(qptr.add(c * 16) as *const __m256i);
                            let kb = _mm_loadu_si128(kptr.add(c * 16) as *const __m128i);
                            let kv16 = _mm256_cvtepi8_epi16(kb);
                            let p32 = _mm256_madd_epi16(qv, kv16);
                            av = _mm256_add_epi32(av, p32);
                        }
                        let lo = _mm256_castsi256_si128(av);
                        let hi = _mm256_extracti128_si256(av, 1);
                        let mut hsum = _mm_add_epi32(lo, hi);
                        hsum = _mm_hadd_epi32(hsum, hsum);
                        hsum = _mm_hadd_epi32(hsum, hsum);
                        let dot = _mm_cvtsi128_si32(hsum);
                        *slot = dot as f32
                            * *q_scale.get_unchecked(st)
                            * ksc
                            * inv_scale;
                    }
                }
            }
        }
        // Fill tail scores for partial block.
        if len < ATTN_BLOCK {
            for st in 0..nst {
                let row = scores.as_mut_ptr().add(st * ATTN_BLOCK);
                for t in len..ATTN_BLOCK {
                    *row.add(t) = -1.0e30;
                }
            }
        }
        // Softmax update + blocked V accumulation.
        let vscale_base = s0;
        for st in 0..nst {
            let row_ptr = scores.as_mut_ptr().add(st * ATTN_BLOCK);
            let mut bmax = f32::NEG_INFINITY;
            for t in 0..len {
                let v = *row_ptr.add(t);
                if v > bmax {
                    bmax = v;
                }
            }
            let old = m_run[st];
            let newmax = if old > bmax { old } else { bmax };
            if newmax > old {
                let alpha = if old == f32::NEG_INFINITY {
                    0.0
                } else {
                    (old - newmax).exp()
                };
                let ap = acc.as_mut_ptr().add(st * 128);
                let av = _mm256_set1_ps(alpha);
                for c in 0..16 {
                    let v = _mm256_loadu_ps(ap.add(c * 8));
                    _mm256_storeu_ps(ap.add(c * 8), _mm256_mul_ps(v, av));
                }
                l_run[st] *= alpha;
            }
            m_run[st] = newmax;
            let negmax = _mm256_set1_ps(-newmax);
            let r0 = _mm256_loadu_ps(row_ptr);
            let r1 = _mm256_loadu_ps(row_ptr.add(8));
            let e0 = exp8_avx(_mm256_add_ps(r0, negmax));
            let e1 = exp8_avx(_mm256_add_ps(r1, negmax));
            _mm256_storeu_ps(row_ptr, e0);
            _mm256_storeu_ps(row_ptr.add(8), e1);
            let mut sumw = 0f32;
            for si in 0..len {
                let w = *row_ptr.add(si);
                if w >= 1.0e-30 {
                    sumw += w;
                    cvec[si] = _mm256_set1_ps(w * *v_scales.get_unchecked(vscale_base + si));
                } else {
                    cvec[si] = _mm256_setzero_ps();
                }
            }
            for si in len..ATTN_BLOCK {
                cvec[si] = _mm256_setzero_ps();
            }
            l_run[st] += sumw;
            if sumw > 0.0 {
                let ap = acc.as_mut_ptr().add(st * 128);
                for ch in 0..16 {
                    let mut av = _mm256_loadu_ps(ap.add(ch * 8));
                    for si in 0..len {
                        let vv = _mm256_loadu_ps(v_f32.as_ptr().add(si * 128 + ch * 8));
                        av = _mm256_fmadd_ps(vv, cvec[si], av);
                    }
                    _mm256_storeu_ps(ap.add(ch * 8), av);
                }
            }
        }
        s0 += ATTN_BLOCK;
    }
    // Normalize and write f16 output.
    for j in 0..m {
        for hh in 0..8 {
            let st = j * 8 + hh;
            let h_abs = head_base + hh;
            let invl = if l_run[st] > 0.0 {
                1.0 / l_run[st]
            } else {
                0.0
            };
            let acc_ptr = acc.as_ptr().add(st * 128);
            let dst = out_f16.as_mut_ptr().add(j * 4096 + h_abs * HEAD_DIM);
            let vi = _mm256_set1_ps(invl);
            for c in 0..16 {
                let v = _mm256_mul_ps(_mm256_loadu_ps(acc_ptr.add(c * 8)), vi);
                let h = _mm256_cvtps_ph::<0x00>(v);
                _mm_storeu_si128(dst.add(c * 8) as *mut __m128i, h);
            }
        }
    }
}

fn attend_group(
    k_head: &[i8],
    v_head: &[i8],
    k_scales: &[f32],
    v_scales: &[f32],
    qkv_f16: &[u16],
    pos_start: usize,
    m: usize,
    head_base: usize,
    out_f16: &mut [u16],
) {
    if has_avx2_fma() {
        unsafe {
            attend_group_avx(
                k_head,
                v_head,
                k_scales,
                v_scales,
                qkv_f16,
                pos_start,
                m,
                head_base,
                out_f16,
            )
        };
    } else {
        attend_group_fallback(
            k_head,
            v_head,
            k_scales,
            v_scales,
            qkv_f16,
            pos_start,
            m,
            head_base,
            out_f16,
        );
    }
}

/// One decode step using 16 Q heads per KV load, with 2-way split-K over
/// keys x 2 KV heads = 4 worker tasks. Writes 16 partial online-softmax
/// accumulators for a key range `[key_start, key_end)`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn attend16_range_avx(
    k_head: *const i8,
    v_head: *const i8,
    k_scales: *const f32,
    v_scales: *const f32,
    q_base: *const i16,
    q_scale: *const f32,
    key_start: usize,
    key_end: usize,
    acc_out: *mut f32,
    m_out: *mut f32,
    l_out: *mut f32,
) {
    let inv_scale = HIDDEN_DIV_SQRT_HEAD;
    let mut v_buf = [0f32; ATTN_BLOCK * 128];
    let v_f32 = v_buf.as_mut_ptr();
    std::ptr::write_bytes(acc_out, 0, 16 * 128);
    for hh in 0..16 {
        *m_out.add(hh) = f32::NEG_INFINITY;
        *l_out.add(hh) = 0.0;
    }
    let mut scores = [0f32; 16 * ATTN_BLOCK];
    let mut k16 = [0i16; 128];
    let _ones16 = _mm256_set1_epi16(1);
    let mut s0 = key_start;
    while s0 < key_end {
        let len = ATTN_BLOCK.min(key_end - s0);
        // Dequantize V block once for all 16 heads.
        for si in 0..len {
            let src = v_head.add((s0 + si) * 128);
            let dst = v_f32.add(si * 128);
            for c in 0..16 {
                let b = _mm_loadl_epi64(src.add(c * 8) as *const __m128i);
                let iv = _mm256_cvtepi8_epi32(b);
                let fv = _mm256_cvtepi32_ps(iv);
                _mm256_storeu_ps(dst.add(c * 8), fv);
            }
        }
        // Scores: load/convert each K once, dot against all 16 Q heads.
        for si in 0..len {
            let key_pos = s0 + si;
            let kptr = k_head.add(key_pos * 128);
            for c in 0..8 {
                let kb = _mm_loadu_si128(kptr.add(c * 16) as *const __m128i);
                let kv16 = _mm256_cvtepi8_epi16(kb);
                _mm256_storeu_si256(k16.as_mut_ptr().add(c * 16) as *mut __m256i, kv16);
            }
            let ksc = *k_scales.add(key_pos);
            for hh in 0..16 {
                let qptr = q_base.add(hh * 128);
                let mut av = _mm256_setzero_si256();
                for c in 0..8 {
                    let qv = _mm256_loadu_si256(qptr.add(c * 16) as *const __m256i);
                    let kv = _mm256_loadu_si256(k16.as_ptr().add(c * 16) as *const __m256i);
                    let p32 = _mm256_madd_epi16(qv, kv);
                    av = _mm256_add_epi32(av, p32);
                }
                let lo = _mm256_castsi256_si128(av);
                let hi = _mm256_extracti128_si256(av, 1);
                let mut hs = _mm_add_epi32(lo, hi);
                hs = _mm_hadd_epi32(hs, hs);
                hs = _mm_hadd_epi32(hs, hs);
                let dot = _mm_cvtsi128_si32(hs);
                scores[hh * ATTN_BLOCK + si] =
                    dot as f32 * *q_scale.add(hh) * ksc * inv_scale;
            }
        }
        for hh in 0..16 {
            let row = &mut scores[hh * ATTN_BLOCK..hh * ATTN_BLOCK + ATTN_BLOCK];
            if len < ATTN_BLOCK {
                for t in len..ATTN_BLOCK {
                    row[t] = -1.0e30;
                }
            }
            let mut bmax = f32::NEG_INFINITY;
            for t in 0..len {
                if row[t] > bmax {
                    bmax = row[t];
                }
            }
            let old = *m_out.add(hh);
            let newmax = if old > bmax { old } else { bmax };
            if newmax > old {
                let alpha = if old == f32::NEG_INFINITY {
                    0.0
                } else {
                    (old - newmax).exp()
                };
                let ap = acc_out.add(hh * 128);
                let av = _mm256_set1_ps(alpha);
                for c in 0..16 {
                    let v = _mm256_loadu_ps(ap.add(c * 8));
                    _mm256_storeu_ps(ap.add(c * 8), _mm256_mul_ps(v, av));
                }
                *l_out.add(hh) *= alpha;
            }
            *m_out.add(hh) = newmax;
            let negmax = _mm256_set1_ps(-newmax);
            let r0 = _mm256_loadu_ps(row.as_ptr());
            let r1 = _mm256_loadu_ps(row.as_ptr().add(8));
            let e0 = exp8_avx(_mm256_add_ps(r0, negmax));
            let e1 = exp8_avx(_mm256_add_ps(r1, negmax));
            let mut ew = [0f32; ATTN_BLOCK];
            _mm256_storeu_ps(ew.as_mut_ptr(), e0);
            _mm256_storeu_ps(ew.as_mut_ptr().add(8), e1);
            let mut sumw = 0f32;
            for t in 0..len {
                if ew[t] < 1.0e-30 {
                    ew[t] = 0.0;
                }
                sumw += ew[t];
            }
            *l_out.add(hh) += sumw;
            if sumw > 0.0 {
                let mut cvec = [_mm256_setzero_ps(); ATTN_BLOCK];
                for t in 0..len {
                    if ew[t] != 0.0 {
                        cvec[t] = _mm256_set1_ps(ew[t] * *v_scales.add(s0 + t));
                    }
                }
                let ap = acc_out.add(hh * 128);
                for ch in 0..16 {
                    let mut av = _mm256_loadu_ps(ap.add(ch * 8));
                    for t in 0..len {
                        let vv = _mm256_loadu_ps(v_f32.add(t * 128 + ch * 8));
                        av = _mm256_fmadd_ps(vv, cvec[t], av);
                    }
                    _mm256_storeu_ps(ap.add(ch * 8), av);
                }
            }
        }
        s0 += ATTN_BLOCK;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn merge_attend16_avx(
    acc0: *const f32,
    acc1: *const f32,
    m0: f32,
    m1: f32,
    l0: f32,
    l1: f32,
    out: *mut u16,
) {
    if l0 <= 0.0 {
        let inv = if l1 > 0.0 { 1.0 / l1 } else { 0.0 };
        let vi = _mm256_set1_ps(inv);
        for c in 0..16 {
            let v = _mm256_mul_ps(_mm256_loadu_ps(acc1.add(c * 8)), vi);
            _mm_storeu_si128(out.add(c * 8) as *mut __m128i, _mm256_cvtps_ph::<0x00>(v));
        }
        return;
    }
    if l1 <= 0.0 {
        let inv = 1.0 / l0;
        let vi = _mm256_set1_ps(inv);
        for c in 0..16 {
            let v = _mm256_mul_ps(_mm256_loadu_ps(acc0.add(c * 8)), vi);
            _mm_storeu_si128(out.add(c * 8) as *mut __m128i, _mm256_cvtps_ph::<0x00>(v));
        }
        return;
    }
    let mx = if m0 > m1 { m0 } else { m1 };
    let a0 = (m0 - mx).exp();
    let a1 = (m1 - mx).exp();
    let inv = 1.0 / (l0 * a0 + l1 * a1);
    let v0 = _mm256_set1_ps(a0 * inv);
    let v1 = _mm256_set1_ps(a1 * inv);
    for c in 0..16 {
        let x0 = _mm256_loadu_ps(acc0.add(c * 8));
        let x1 = _mm256_loadu_ps(acc1.add(c * 8));
        let y = _mm256_fmadd_ps(x1, v1, _mm256_mul_ps(x0, v0));
        _mm_storeu_si128(out.add(c * 8) as *mut __m128i, _mm256_cvtps_ph::<0x00>(y));
    }
}

/// Decode attention with 16 Q heads per KV head: each cached INT8 K/V token
/// is loaded once and applied to all 16 query heads sharing that KV head.
/// Uses 2-way split-K so all 4 workers stay busy.
unsafe fn gqa_nope_attend16_step(
    kv: &KvCache,
    layer: usize,
    pos: usize,
    qkv_f16: &[u16],
    out_f16: &mut [u16],
) {
    let mut tmp = [0f32; HEAD_DIM];
    let mut q_i16 = [0i16; 32 * 128];
    let mut q_scale = [0f32; 32];
    for hh in 0..32 {
        let qsrc = &qkv_f16[hh * HEAD_DIM..(hh + 1) * HEAD_DIM];
        let qs = quantize_i16_f16(qsrc, &mut q_i16[hh * 128..(hh + 1) * 128], &mut tmp);
        q_scale[hh] = qs;
    }
    let mut acc_uninit = std::mem::MaybeUninit::<[f32; 4 * 16 * 128]>::uninit();
    let mut m_all = [f32::NEG_INFINITY; 64];
    let mut l_all = [0f32; 64];
    let total_keys = pos + 1;
    let split = total_keys / 2;
    let r0k = kv.k_head(layer, 0);
    let r1k = kv.k_head(layer, 1);
    let r0v = kv.v_head(layer, 0);
    let r1v = kv.v_head(layer, 1);
    let ks0 = kv.k_scale_head(layer, 0);
    let ks1 = kv.k_scale_head(layer, 1);
    let vs0 = kv.v_scale_head(layer, 0);
    let vs1 = kv.v_scale_head(layer, 1);
    let q_base = q_i16.as_ptr() as usize;
    let qsc_base = q_scale.as_ptr() as usize;
    let acc_base = acc_uninit.as_mut_ptr() as *mut f32 as usize;
    let m_base = m_all.as_mut_ptr() as usize;
    let l_base = l_all.as_mut_ptr() as usize;
    parallel_for(4, move |task| {
        let kvh = task >> 1;
        let part = task & 1;
        let (start, end) = if part == 0 {
            (0usize, split)
        } else {
            (split, total_keys)
        };
        let (kh, vh, ks, vs) = if kvh == 0 {
            (r0k, r0v, ks0, vs0)
        } else {
            (r1k, r1v, ks1, vs1)
        };
        unsafe {
            attend16_range_avx(
                kh.as_ptr(),
                vh.as_ptr(),
                ks.as_ptr(),
                vs.as_ptr(),
                (q_base as *const i16).add(kvh * 16 * 128),
                (qsc_base as *const f32).add(kvh * 16),
                start,
                end,
                (acc_base as *mut f32).add(task * 16 * 128),
                (m_base as *mut f32).add(task * 16),
                (l_base as *mut f32).add(task * 16),
            );
        }
    });
    let out_addr = out_f16.as_mut_ptr() as usize;
    for kvh in 0..2usize {
        for hh in 0..16usize {
            let i0 = (kvh * 2) * 16 + hh;
            let i1 = (kvh * 2 + 1) * 16 + hh;
            let head_abs = kvh * 16 + hh;
            unsafe {
                let acc_ptr = acc_base as *const f32;
                merge_attend16_avx(
                    acc_ptr.add(i0 * 128),
                    acc_ptr.add(i1 * 128),
                    m_all[i0],
                    m_all[i1],
                    l_all[i0],
                    l_all[i1],
                    (out_addr as *mut u16).add(head_abs * 128),
                );
            }
        }
    }
}


// ---------------------------------------------------------------------------
// Track 5: AVX-VNNI (vpdpbusd) Q7 x INT8 K + packed INT8 V decode GQA
// ---------------------------------------------------------------------------
mod gqa_vnni {
    use std::arch::x86_64::*;

    pub const HD: usize = 128;
    pub const NQ: usize = 16;
    pub const BLOCK: usize = 16;
    pub const V_BLOCK_BYTES: usize = BLOCK * HD; // 2048
    const INV_SQRT_HD: f32 = 0.08838834764831845;

    #[inline(always)]
    unsafe fn hsum256_ps(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s = _mm_add_ps(lo, hi);
        let sh = _mm_movehdup_ps(s);
        let s = _mm_add_ps(s, sh);
        let sh2 = _mm_movehl_ps(sh, s);
        _mm_cvtss_f32(_mm_add_ss(s, sh2))
    }
    #[inline(always)]
    unsafe fn hmax256_ps(v: __m256) -> f32 {
        let lo = _mm256_castps256_ps128(v);
        let hi = _mm256_extractf128_ps(v, 1);
        let mut m = _mm_max_ps(lo, hi);
        m = _mm_max_ps(m, _mm_movehl_ps(m, m));
        m = _mm_max_ps(m, _mm_shuffle_ps(m, m, 1));
        _mm_cvtss_f32(m)
    }
    #[inline(always)]
    unsafe fn hsum_i32(v: __m256i) -> i32 {
        let lo = _mm256_castsi256_si128(v);
        let hi = _mm256_extracti128_si256(v, 1);
        let mut s = _mm_add_epi32(lo, hi);
        s = _mm_hadd_epi32(s, s);
        s = _mm_hadd_epi32(s, s);
        _mm_cvtsi128_si32(s)
    }

    // Q7 quantization: scale = amax/63, q in [-63,63], sumQ for offset correction
    pub fn quantize_q7_f16(src: &[u16]) -> ([i8; HD], f32, i32) {
        let mut tmp = [0f32; HD];
        for d in 0..HD {
            tmp[d] = crate::dpu::f16_to_f32(src[d]);
        }
        let mut amax = 0f32;
        for &x in tmp.iter() {
            let a = x.abs();
            if a > amax {
                amax = a;
            }
        }
        let sc = if amax == 0.0 { 1.0 } else { amax / 63.0 };
        let inv = 1.0 / sc;
        let mut q = [0i8; HD];
        let mut sum = 0i32;
        for d in 0..HD {
            let v = (tmp[d] * inv).round().clamp(-63.0, 63.0) as i8;
            q[d] = v;
            sum += v as i32;
        }
        (q, sc, sum)
    }

    // Process one 16-token block `s0` (with `len <= 16` valid keys).
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub unsafe fn attend16_one_block_packed(
        k_head: *const i8,
        k_scales: *const f32,
        v_scales: *const f32,
        v_packed: *const i8,
        q_i8: *const i8,
        q_scale: *const f32,
        q_sum: *const i32,
        s0: usize,
        len: usize,
        acc_out: *mut f32,
        m_out: *mut f32,
        l_out: *mut f32,
    ) {
        let flip = _mm256_set1_epi8(-128i8);
        let ones = _mm256_set1_epi16(1);
        let mut scores = [0f32; NQ * BLOCK];
        let blk = s0 / BLOCK;
        let vpack = v_packed.add(blk * V_BLOCK_BYTES);
        for si in 0..len {
            let kp = k_head.add((s0 + si) * HD);
            let ku0 = _mm256_xor_si256(_mm256_loadu_si256(kp.add(0) as *const __m256i), flip);
            let ku1 = _mm256_xor_si256(_mm256_loadu_si256(kp.add(32) as *const __m256i), flip);
            let ku2 = _mm256_xor_si256(_mm256_loadu_si256(kp.add(64) as *const __m256i), flip);
            let ku3 = _mm256_xor_si256(_mm256_loadu_si256(kp.add(96) as *const __m256i), flip);
            let ksc = *k_scales.add(s0 + si);
            for hh in 0..NQ {
                let qp = q_i8.add(hh * HD);
                let q0 = _mm256_loadu_si256(qp.add(0) as *const __m256i);
                let q1 = _mm256_loadu_si256(qp.add(32) as *const __m256i);
                let q2 = _mm256_loadu_si256(qp.add(64) as *const __m256i);
                let q3 = _mm256_loadu_si256(qp.add(96) as *const __m256i);
                let a0 = _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(ku0, q0), ones),
                    _mm256_madd_epi16(_mm256_maddubs_epi16(ku1, q1), ones),
                );
                let a1 = _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(ku2, q2), ones),
                    _mm256_madd_epi16(_mm256_maddubs_epi16(ku3, q3), ones),
                );
                let dot = hsum_i32(_mm256_add_epi32(a0, a1)) - 128 * *q_sum.add(hh);
                scores[hh * BLOCK + si] = dot as f32 * *q_scale.add(hh) * ksc * INV_SQRT_HD;
            }
        }
        for hh in 0..NQ {
            for si in len..BLOCK {
                scores[hh * BLOCK + si] = -1.0e30;
            }
        }
        for hh in 0..NQ {
            let row = scores.as_mut_ptr().add(hh * BLOCK);
            let bmax = hmax256_ps(_mm256_max_ps(
                _mm256_loadu_ps(row),
                _mm256_loadu_ps(row.add(8)),
            ));
            let old = *m_out.add(hh);
            let nmax = old.max(bmax);
            if nmax > old {
                let alpha = if old == f32::NEG_INFINITY {
                    0.0
                } else {
                    (old - nmax).exp()
                };
                let av = _mm256_set1_ps(alpha);
                let accp = acc_out.add(hh * HD);
                for c in (0..HD).step_by(8) {
                    _mm256_storeu_ps(
                        accp.add(c),
                        _mm256_mul_ps(_mm256_loadu_ps(accp.add(c)), av),
                    );
                }
                *l_out.add(hh) *= alpha;
            }
            *m_out.add(hh) = nmax;
            let negv = _mm256_set1_ps(-nmax);
            let e0 = super::exp8_avx(_mm256_add_ps(_mm256_loadu_ps(row), negv));
            let e1 = super::exp8_avx(_mm256_add_ps(_mm256_loadu_ps(row.add(8)), negv));
            let (sumw, wv0, wv1);
            if len == BLOCK {
                sumw = hsum256_ps(_mm256_add_ps(e0, e1));
                wv0 = _mm256_mul_ps(e0, _mm256_loadu_ps(v_scales.add(s0)));
                wv1 = _mm256_mul_ps(e1, _mm256_loadu_ps(v_scales.add(s0 + 8)));
            } else {
                let mut ew = [0f32; 16];
                _mm256_storeu_ps(ew.as_mut_ptr(), e0);
                _mm256_storeu_ps(ew.as_mut_ptr().add(8), e1);
                let mut sm = 0f32;
                for t in 0..len {
                    sm += ew[t];
                }
                for t in 0..len {
                    ew[t] *= *v_scales.add(s0 + t);
                }
                for t in len..16 {
                    ew[t] = 0.0;
                }
                sumw = sm;
                wv0 = _mm256_loadu_ps(ew.as_ptr());
                wv1 = _mm256_loadu_ps(ew.as_ptr().add(8));
            }
            *l_out.add(hh) += sumw;
            if sumw <= 0.0 {
                continue;
            }
            let wmax = hmax256_ps(_mm256_max_ps(wv0, wv1));
            if !(wmax > 0.0) {
                continue;
            }
            let invw = _mm256_set1_ps(127.0 / wmax);
            let z = _mm256_setzero_si256();
            let c127 = _mm256_set1_epi32(127);
            let q0 = _mm256_min_epi32(
                _mm256_max_epi32(
                    _mm256_cvtps_epi32(_mm256_mul_ps(wv0, invw)),
                    z,
                ),
                c127,
            );
            let q1 = _mm256_min_epi32(
                _mm256_max_epi32(
                    _mm256_cvtps_epi32(_mm256_mul_ps(wv1, invw)),
                    z,
                ),
                c127,
            );
            let mut p16 = _mm256_packs_epi32(q0, q1);
            p16 = _mm256_permutevar8x32_epi32(
                p16,
                _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7),
            );
            let p8 = _mm256_packus_epi16(p16, p16);
            let bytes = _mm_unpacklo_epi64(
                _mm256_castsi256_si128(p8),
                _mm256_extracti128_si256(p8, 1),
            );
            let mut qw = [0u8; 16];
            _mm_storeu_si128(qw.as_mut_ptr() as *mut __m128i, bytes);
            let w4: [u32; 4] = std::array::from_fn(|kg| {
                u32::from_ne_bytes(qw[kg * 4..kg * 4 + 4].try_into().unwrap())
            });
            let wv: [__m256i; 4] =
                std::array::from_fn(|kg| _mm256_set1_epi32(w4[kg] as i32));
            let scale = _mm256_set1_ps(wmax / 127.0);
            let accp = acc_out.add(hh * HD);
            for dg in (0..16).step_by(2) {
                let mut a0 = _mm256_setzero_si256();
                let mut a1 = _mm256_setzero_si256();
                for kg in 0..4 {
                    let bp = vpack.add((kg * 16 + dg) * 32) as *const __m256i;
                    let b0 = _mm256_loadu_si256(bp);
                    let b1 = _mm256_loadu_si256(bp.add(1));
                    let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(wv[kg], b0), ones);
                    let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(wv[kg], b1), ones);
                    a0 = _mm256_add_epi32(a0, p0);
                    a1 = _mm256_add_epi32(a1, p1);
                }
                let f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(a0), scale);
                let f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(a1), scale);
                _mm256_storeu_ps(
                    accp.add(dg * 8),
                    _mm256_add_ps(_mm256_loadu_ps(accp.add(dg * 8)), f0),
                );
                _mm256_storeu_ps(
                    accp.add(dg * 8 + 8),
                    _mm256_add_ps(_mm256_loadu_ps(accp.add(dg * 8 + 8)), f1),
                );
            }
        }
    }

    #[inline]
    pub unsafe fn init_accum(acc_out: *mut f32, m_out: *mut f32, l_out: *mut f32) {
        std::ptr::write_bytes(acc_out, 0, NQ * HD);
        for hh in 0..NQ {
            *m_out.add(hh) = f32::NEG_INFINITY;
            *l_out.add(hh) = 0.0;
        }
    }

    // One split-K worker: keys in [start,end), block-aligned start/end.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn attend16_range_packed_avx(
        k_head: *const i8,
        k_scales: *const f32,
        v_scales: *const f32,
        v_packed: *const i8,
        q_i8: *const i8,
        q_scale: *const f32,
        q_sum: *const i32,
        start: usize,
        end: usize,
        acc_out: *mut f32,
        m_out: *mut f32,
        l_out: *mut f32,
    ) {
        init_accum(acc_out, m_out, l_out);
        let mut s0 = start;
        while s0 < end {
            let len = BLOCK.min(end - s0);
            attend16_one_block_packed(
                k_head, k_scales, v_scales, v_packed, q_i8, q_scale, q_sum,
                s0, len, acc_out, m_out, l_out,
            );
            s0 += BLOCK;
        }
    }

    // Sparse worker over explicit 16-token block list.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn attend16_blocks_packed_avx(
        k_head: *const i8,
        k_scales: *const f32,
        v_scales: *const f32,
        v_packed: *const i8,
        q_i8: *const i8,
        q_scale: *const f32,
        q_sum: *const i32,
        blocks: *const u32,
        nblocks: usize,
        total_keys: usize,
        acc_out: *mut f32,
        m_out: *mut f32,
        l_out: *mut f32,
    ) {
        init_accum(acc_out, m_out, l_out);
        for bi in 0..nblocks {
            let blk = *blocks.add(bi) as usize;
            let s0 = blk * BLOCK;
            if s0 >= total_keys {
                continue;
            }
            let len = BLOCK.min(total_keys - s0);
            attend16_one_block_packed(
                k_head, k_scales, v_scales, v_packed, q_i8, q_scale, q_sum,
                s0, len, acc_out, m_out, l_out,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Quest page-sparse attention (bounding boxes per 64-token KV page)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quest_page_score_avx_i16(
    kmin: *const i8,
    kmax: *const i8,
    qlo16: *const i16,
    qhi16: *const i16,
) -> i32 {
    let mut acc = _mm256_setzero_si256();
    for c in 0..8 {
        let m8 = _mm_loadu_si128(kmin.add(c * 16) as *const __m128i);
        let x8 = _mm_loadu_si128(kmax.add(c * 16) as *const __m128i);
        let m16 = _mm256_cvtepi8_epi16(m8);
        let x16 = _mm256_cvtepi8_epi16(x8);
        let ql = _mm256_loadu_si256(qlo16.add(c * 16) as *const __m256i);
        let qh = _mm256_loadu_si256(qhi16.add(c * 16) as *const __m256i);
        let a = _mm256_madd_epi16(ql, m16);
        let b = _mm256_madd_epi16(qh, x16);
        acc = _mm256_add_epi32(acc, _mm256_add_epi32(a, b));
    }
    let lo = _mm256_castsi256_si128(acc);
    let hi = _mm256_extracti128_si256(acc, 1);
    let mut t = _mm_add_epi32(lo, hi);
    t = _mm_hadd_epi32(t, t);
    t = _mm_hadd_epi32(t, t);
    _mm_cvtsi128_si32(t)
}

#[inline]
fn quest_quantize_q_bounds(qlo: &[f32], qhi: &[f32]) -> ([i16; HEAD_DIM], [i16; HEAD_DIM], f32) {
    let mut maxabs = 0f32;
    for d in 0..HEAD_DIM {
        maxabs = maxabs.max(qlo[d].abs()).max(qhi[d].abs());
    }
    let scale = if maxabs > 0.0 { 16000.0 / maxabs } else { 1.0 };
    let mut ql = [0i16; HEAD_DIM];
    let mut qh = [0i16; HEAD_DIM];
    for d in 0..HEAD_DIM {
        ql[d] = (qlo[d] * scale).floor().clamp(-32767.0, 0.0) as i16;
        qh[d] = (qhi[d] * scale).ceil().clamp(0.0, 32767.0) as i16;
    }
    (ql, qh, scale)
}

#[inline]
fn quest_page_score(
    kv: &KvCache,
    layer: usize,
    kvh: usize,
    page: usize,
    qlo16: &[i16; HEAD_DIM],
    qhi16: &[i16; HEAD_DIM],
    inv_scale: f32,
) -> f32 {
    let (kmin, kmax) = kv.page_box(layer, kvh, page);
    let ps = kv.page_scale_at(layer, kvh, page);
    if !(ps > 0.0) {
        return f32::NEG_INFINITY;
    }
    let sum = {
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx2_fma() {
                unsafe {
                    quest_page_score_avx_i16(
                        kmin.as_ptr(),
                        kmax.as_ptr(),
                        qlo16.as_ptr(),
                        qhi16.as_ptr(),
                    ) as f32
                        * inv_scale
                }
            } else {
                let mut a = 0f32;
                for d in 0..HEAD_DIM {
                    a += qlo16[d] as f32 * kmin[d] as f32
                        + qhi16[d] as f32 * kmax[d] as f32;
                }
                a * inv_scale
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let mut a = 0f32;
            for d in 0..HEAD_DIM {
                a += qlo16[d] as f32 * kmin[d] as f32 + qhi16[d] as f32 * kmax[d] as f32;
            }
            a * inv_scale
        }
    };
    sum * ps
}

/// Grouped-mean Quest query envelope across the 16 Q heads sharing one KV
/// head: returns the per-dim mean of the negative and positive query parts
/// (`neg <= 0`, `pos >= 0`), from i8 codes + per-head scales.
pub fn quest_grouped_mean_parts_i8(
    qi8: &[i8],
    qsc: &[f32],
) -> ([f32; HEAD_DIM], [f32; HEAD_DIM]) {
    let n = qsc.len();
    let mut neg = [0f32; HEAD_DIM];
    let mut pos = [0f32; HEAD_DIM];
    if n == 0 {
        return (neg, pos);
    }
    let inv = 1.0 / n as f32;
    for h in 0..n {
        let sc = qsc[h] * inv;
        let base = h * HEAD_DIM;
        for d in 0..HEAD_DIM {
            let v = qi8[base + d] as f32 * sc;
            if v < 0.0 {
                neg[d] += v;
            } else {
                pos[d] += v;
            }
        }
    }
    (neg, pos)
}

/// Batched AVX2 scorer over a contiguous page range (page-major min/max
/// boxes), prefetching ahead to hide the 256-byte/page DRAM stream.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn quest_score_pages_avx_i16(
    kmin_base: *const i8,
    kmax_base: *const i8,
    ps_base: *const f32,
    qlo16: *const i16,
    qhi16: *const i16,
    p_start: usize,
    p_end: usize,
    inv_scale: f32,
    out: *mut f32,
) {
    let mut p = p_start;
    while p < p_end {
        if p + 4 < p_end {
            let pf = (p + 4) * HEAD_DIM;
            _mm_prefetch(kmin_base.add(pf) as *const i8, _MM_HINT_T0);
            _mm_prefetch(kmax_base.add(pf) as *const i8, _MM_HINT_T0);
        }
        let kmin = kmin_base.add(p * HEAD_DIM);
        let kmax = kmax_base.add(p * HEAD_DIM);
        let mut acc = _mm256_setzero_si256();
        for c in 0..8 {
            let m8 = _mm_loadu_si128(kmin.add(c * 16) as *const __m128i);
            let x8 = _mm_loadu_si128(kmax.add(c * 16) as *const __m128i);
            let m16 = _mm256_cvtepi8_epi16(m8);
            let x16 = _mm256_cvtepi8_epi16(x8);
            let ql = _mm256_loadu_si256(qlo16.add(c * 16) as *const __m256i);
            let qh = _mm256_loadu_si256(qhi16.add(c * 16) as *const __m256i);
            let a = _mm256_madd_epi16(ql, m16);
            let b = _mm256_madd_epi16(qh, x16);
            acc = _mm256_add_epi32(acc, _mm256_add_epi32(a, b));
        }
        let lo = _mm256_castsi256_si128(acc);
        let hi = _mm256_extracti128_si256(acc, 1);
        let mut t = _mm_add_epi32(lo, hi);
        t = _mm_hadd_epi32(t, t);
        t = _mm_hadd_epi32(t, t);
        let sum = _mm_cvtsi128_si32(t) as f32;
        let ps = *ps_base.add(p);
        *out.add(p - p_start) = if ps > 0.0 {
            sum * inv_scale * ps
        } else {
            f32::NEG_INFINITY
        };
        p += 1;
    }
}

/// Select Quest pages for one layer/KV head and expand to 16-token blocks.
/// `qlo` / `qhi` are the grouped-mean negative/positive query envelope over
/// the 16 Q heads sharing this KV head (mean per-Q-head upper bound, i8 K
/// bounds). Always includes 2 sink pages (128 tokens), the top `sparse_pages`
/// scored pages, and the most recent 64 pages (4K local tokens).
pub fn quest_select_blocks(
    kv: &KvCache,
    layer: usize,
    kvh: usize,
    qlo: &[f32],
    qhi: &[f32],
    total_keys: usize,
) -> Vec<u32> {
    let np = (total_keys + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS;
    let nblk = (total_keys + 15) / 16;
    let recent_pages = 64usize;
    let mut selected: Vec<u32> = Vec::new();
    let recent_start = np.saturating_sub(recent_pages);
    let sink_end = np.min(2);
    let mid_end = recent_start.max(sink_end);
    let p_budget = kv.sparse_pages;
    if p_budget > 0 && mid_end > sink_end {
        let (ql16, qh16, qscale) = quest_quantize_q_bounds(qlo, qhi);
        let inv_scale = if qscale > 0.0 { 1.0 / qscale } else { 1.0 };
        let n_pages_kv = kv.n_pages();
        let count = mid_end - sink_end;
        let mut scores = vec![f32::NEG_INFINITY; count];
        #[cfg(target_arch = "x86_64")]
        let used_avx = if has_avx2_fma() {
            let box_base = (layer * N_KV_HEADS + kvh) * n_pages_kv * HEAD_DIM;
            let ps_base = (layer * N_KV_HEADS + kvh) * n_pages_kv;
            unsafe {
                quest_score_pages_avx_i16(
                    kv.k_min.as_ptr().add(box_base),
                    kv.k_max.as_ptr().add(box_base),
                    kv.page_scale.as_ptr().add(ps_base),
                    ql16.as_ptr(),
                    qh16.as_ptr(),
                    sink_end,
                    mid_end,
                    inv_scale,
                    scores.as_mut_ptr(),
                );
            }
            true
        } else {
            false
        };
        #[cfg(not(target_arch = "x86_64"))]
        let used_avx = false;
        if !used_avx {
            for (i, p) in (sink_end..mid_end).enumerate() {
                scores[i] = quest_page_score(kv, layer, kvh, p, &ql16, &qh16, inv_scale);
            }
        }
        let mut scored: Vec<(f32, u32)> = Vec::with_capacity(count);
        for (i, sc) in scores.into_iter().enumerate() {
            scored.push((sc, (sink_end + i) as u32));
        }
        let take = p_budget.min(scored.len());
        if take < scored.len() {
            let nth = scored.len() - take;
            scored.select_nth_unstable_by(nth, |a, b| {
                a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)
            });
            for &(_, p) in &scored[nth..] {
                selected.push(p);
            }
        } else {
            for &(_, p) in &scored {
                selected.push(p);
            }
        }
    } else if p_budget > 0 {
        for p in sink_end..mid_end {
            selected.push(p as u32);
        }
    }
    for p in 0..sink_end {
        selected.push(p as u32);
    }
    for p in recent_start..np {
        selected.push(p as u32);
    }
    selected.sort_unstable();
    selected.dedup();
    if selected.len() >= np {
        return (0..nblk as u32).collect();
    }
    let mut blocks: Vec<u32> = Vec::with_capacity(selected.len() * 4);
    for p in selected {
        let b0 = p as usize * (KV_PAGE_TOKENS / 16);
        for b in b0..(b0 + KV_PAGE_TOKENS / 16).min(nblk) {
            blocks.push(b as u32);
        }
    }
    blocks
}

#[inline]
pub fn q_bounds_from_i8(qi8: &[i8], qsc: &[f32]) -> ([f32; HEAD_DIM], [f32; HEAD_DIM]) {
    let mut qlo = [0f32; HEAD_DIM];
    let mut qhi = [0f32; HEAD_DIM];
    for hh in 0..16 {
        let sc = qsc[hh];
        let base = hh * HEAD_DIM;
        for d in 0..HEAD_DIM {
            let v = qi8[base + d] as f32 * sc;
            if v < qlo[d] {
                qlo[d] = v;
            }
            if v > qhi[d] {
                qhi[d] = v;
            }
        }
    }
    (qlo, qhi)
}

/// Packed-V decode attention for medium/long context (`pos + 1 >= 512`).
#[cfg(target_arch = "x86_64")]
unsafe fn gqa_nope_packed_step(
    kv: &KvCache,
    layer: usize,
    pos: usize,
    qkv_f16: &[u16],
    out_f16: &mut [u16],
) {
    use gqa_vnni::*;
    let total_keys = pos + 1;
    let nsplit = 2usize;
    let max_ctx = kv.max_ctx;
    let max_blk = kv.max_blocks();
    let mut qi8 = [0i8; 32 * HD];
    let mut qsc = [0f32; 32];
    let mut qsum = [0i32; 32];
    for h in 0..32 {
        let (q, sc, sm) = quantize_q7_f16(&qkv_f16[h * HD..(h + 1) * HD]);
        qi8[h * HD..(h + 1) * HD].copy_from_slice(&q);
        qsc[h] = sc;
        qsum[h] = sm;
    }
    let ntasks = 2 * nsplit;
    let nblk = (total_keys + BLOCK - 1) / BLOCK;
    let mut acc_part = vec![0f32; ntasks * NQ * HD];
    let mut m_part = vec![f32::NEG_INFINITY; ntasks * NQ];
    let mut l_part = vec![0f32; ntasks * NQ];
    let (k0, k1) = (kv.k_head(layer, 0), kv.k_head(layer, 1));
    let (ks0, ks1) = (kv.k_scale_head(layer, 0), kv.k_scale_head(layer, 1));
    let (vs0, vs1) = (kv.v_scale_head(layer, 0), kv.v_scale_head(layer, 1));
    let (vp0, vp1) = (kv.v_packed_head(layer, 0), kv.v_packed_head(layer, 1));
    let k0p = k0.as_ptr() as usize;
    let k1p = k1.as_ptr() as usize;
    let ks0p = ks0.as_ptr() as usize;
    let ks1p = ks1.as_ptr() as usize;
    let vs0p = vs0.as_ptr() as usize;
    let vs1p = vs1.as_ptr() as usize;
    let vp0p = vp0.as_ptr() as usize;
    let vp1p = vp1.as_ptr() as usize;
    let q_addr = qi8.as_ptr() as usize;
    let qsc_addr = qsc.as_ptr() as usize;
    let qsum_addr = qsum.as_ptr() as usize;
    let acc_addr = acc_part.as_mut_ptr() as usize;
    let m_addr = m_part.as_mut_ptr() as usize;
    let l_addr = l_part.as_mut_ptr() as usize;
    let sparse = kv.sparse_pages > 0 && total_keys > kv.sparse_threshold;
    let mut sparse_blocks: [Vec<u32>; 2] = [Vec::new(), Vec::new()];
    let mut sparse_ptrs = [0usize; 2];
    let mut sparse_lens = [0usize; 2];
    let mut sparse_dense = [false; 2];
    if sparse {
        for kvh in 0..2usize {
            let (qneg, qpos) = quest_grouped_mean_parts_i8(
                &qi8[kvh * NQ * HD..(kvh + 1) * NQ * HD],
                &qsc[kvh * NQ..(kvh + 1) * NQ],
            );
            let blocks = quest_select_blocks(kv, layer, kvh, &qneg, &qpos, total_keys);
            sparse_dense[kvh] = blocks.len() >= nblk;
            sparse_blocks[kvh] = blocks;
        }
        for kvh in 0..2usize {
            sparse_ptrs[kvh] = sparse_blocks[kvh].as_ptr() as usize;
            sparse_lens[kvh] = sparse_blocks[kvh].len();
        }
    }
    let _ = (max_ctx, max_blk);
    parallel_for_decode(ntasks, move |task| {
        let kvh = task / nsplit;
        let sp_i = task % nsplit;
        let (kp, ksp, vsp, vpp) = if kvh == 0 {
            (k0p, ks0p, vs0p, vp0p)
        } else {
            (k1p, ks1p, vs1p, vp1p)
        };
        unsafe {
            if sparse && !sparse_dense[kvh] {
                let nb = sparse_lens[kvh];
                let b0 = nb * sp_i / nsplit;
                let b1 = nb * (sp_i + 1) / nsplit;
                attend16_blocks_packed_avx(
                    kp as *const i8,
                    ksp as *const f32,
                    vsp as *const f32,
                    vpp as *const i8,
                    (q_addr as *const i8).add(kvh * NQ * HD),
                    (qsc_addr as *const f32).add(kvh * NQ),
                    (qsum_addr as *const i32).add(kvh * NQ),
                    (sparse_ptrs[kvh] as *const u32).add(b0),
                    b1 - b0,
                    total_keys,
                    (acc_addr as *mut f32).add(task * NQ * HD),
                    (m_addr as *mut f32).add(task * NQ),
                    (l_addr as *mut f32).add(task * NQ),
                );
            } else {
                let blk0 = nblk * sp_i / nsplit;
                let blk1 = nblk * (sp_i + 1) / nsplit;
                let start = blk0 * BLOCK;
                let end = (blk1 * BLOCK).min(total_keys);
                attend16_range_packed_avx(
                    kp as *const i8,
                    ksp as *const f32,
                    vsp as *const f32,
                    vpp as *const i8,
                    (q_addr as *const i8).add(kvh * NQ * HD),
                    (qsc_addr as *const f32).add(kvh * NQ),
                    (qsum_addr as *const i32).add(kvh * NQ),
                    start,
                    end,
                    (acc_addr as *mut f32).add(task * NQ * HD),
                    (m_addr as *mut f32).add(task * NQ),
                    (l_addr as *mut f32).add(task * NQ),
                );
            }
        }
    });
    // Merge S split-K partials into f16 output.
    for kvh in 0..2 {
        for hh in 0..NQ {
            let mut mx = f32::NEG_INFINITY;
            for s in 0..nsplit {
                let idx = (kvh * nsplit + s) * NQ + hh;
                mx = mx.max(m_part[idx]);
            }
            let mut wsum = 0f32;
            for s in 0..nsplit {
                let idx = (kvh * nsplit + s) * NQ + hh;
                if l_part[idx] > 0.0 {
                    wsum += l_part[idx] * (m_part[idx] - mx).exp();
                }
            }
            let inv = if wsum > 0.0 { 1.0 / wsum } else { 0.0 };
            let dst = (kvh * NQ + hh) * HD;
            for d in 0..HD {
                let mut v = 0f32;
                for s in 0..nsplit {
                    let idx = (kvh * nsplit + s) * NQ + hh;
                    if l_part[idx] > 0.0 {
                        let w = (m_part[idx] - mx).exp() * inv;
                        v += w * acc_part[idx * HD + d];
                    }
                }
                out_f16[dst + d] = crate::dpu::f32_to_f16(v);
            }
        }
    }
}


// ---------------------------------------------------------------------------
// Signed Block-64 Walsh-Hadamard transform (H64s) for INT4 weight activations
// ---------------------------------------------------------------------------

pub const H64_BLOCK: usize = 64;

#[inline]
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Deterministic ±1 sign vector from seed (matches Track 2 fast_nemotron.c).
pub fn h64_make_signs(seed: u64, n: usize) -> Vec<f32> {
    let mut out = vec![0f32; n];
    for j in 0..n {
        let h = splitmix64(seed.wrapping_add((j as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
        out[j] = if (h >> 63) != 0 { -1.0 } else { 1.0 };
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn fwht64_vecs(mut r: [__m256; 8]) -> [__m256; 8] {
    // H8 across the 8 lanes of each vector (low 3 index bits).
    for v in r.iter_mut() {
        let mut x = *v;
        // len 1: swap adjacent lanes, blend lower=sum upper=partner-x
        let p = _mm256_permute_ps(x, 0xB1);
        let sum = _mm256_add_ps(x, p);
        let diff = _mm256_sub_ps(p, x);
        x = _mm256_blend_ps(sum, diff, 0xAA);
        // len 2
        let p = _mm256_permute_ps(x, 0x4E);
        let sum = _mm256_add_ps(x, p);
        let diff = _mm256_sub_ps(p, x);
        x = _mm256_blend_ps(sum, diff, 0xCC);
        // len 4 (halves)
        let p = _mm256_permute2f128_ps(x, x, 0x01);
        let sum = _mm256_add_ps(x, p);
        let diff = _mm256_sub_ps(p, x);
        *v = _mm256_blend_ps(sum, diff, 0xF0);
    }
    // H8 across the 8 vectors (high 3 index bits).
    let mut len = 1usize;
    while len < 8 {
        let mut i = 0usize;
        while i < 8 {
            for j in 0..len {
                let a = r[i + j];
                let b = r[i + j + len];
                r[i + j] = _mm256_add_ps(a, b);
                r[i + j + len] = _mm256_sub_ps(a, b);
            }
            i += 2 * len;
        }
        len <<= 1;
    }
    r
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fwht64_f32_avx(
    src: *const f32,
    signs: *const f32,
    dst: *mut f32,
    n: usize,
) {
    let inv = _mm256_set1_ps(0.125);
    let mut base = 0usize;
    while base < n {
        let mut r = [_mm256_setzero_ps(); 8];
        for i in 0..8 {
            let x = _mm256_loadu_ps(src.add(base + i * 8));
            let sg = _mm256_loadu_ps(signs.add(base + i * 8));
            r[i] = _mm256_mul_ps(x, sg);
        }
        let r = fwht64_vecs(r);
        for i in 0..8 {
            _mm256_storeu_ps(dst.add(base + i * 8), _mm256_mul_ps(r[i], inv));
        }
        base += 64;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn fwht64_f32_f16_avx(
    src: *const f32,
    signs: *const f32,
    dst: *mut u16,
    n: usize,
) {
    let inv = _mm256_set1_ps(0.125);
    let mut base = 0usize;
    while base < n {
        let mut r = [_mm256_setzero_ps(); 8];
        for i in 0..8 {
            let x = _mm256_loadu_ps(src.add(base + i * 8));
            let sg = _mm256_loadu_ps(signs.add(base + i * 8));
            r[i] = _mm256_mul_ps(x, sg);
        }
        let r = fwht64_vecs(r);
        for i in 0..8 {
            let v = _mm256_mul_ps(r[i], inv);
            let h = _mm256_cvtps_ph::<0x00>(v);
            _mm_storeu_si128(dst.add(base + i * 8) as *mut __m128i, h);
        }
        base += 64;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn fwht64_f16_avx(src: *const u16, signs: *const f32, dst: *mut u16, n: usize) {
    let inv = _mm256_set1_ps(0.125);
    let mut base = 0usize;
    while base < n {
        let mut r = [_mm256_setzero_ps(); 8];
        for i in 0..8 {
            let h = _mm_loadu_si128(src.add(base + i * 8) as *const __m128i);
            let x = _mm256_cvtph_ps(h);
            let sg = _mm256_loadu_ps(signs.add(base + i * 8));
            r[i] = _mm256_mul_ps(x, sg);
        }
        let r = fwht64_vecs(r);
        for i in 0..8 {
            let v = _mm256_mul_ps(r[i], inv);
            let h = _mm256_cvtps_ph::<0x00>(v);
            _mm_storeu_si128(dst.add(base + i * 8) as *mut __m128i, h);
        }
        base += 64;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fwht64_f32_inplace_avx(buf: *mut f32, signs: *const f32, n: usize) {
    let inv = _mm256_set1_ps(0.125);
    let mut base = 0usize;
    while base < n {
        let mut r = [_mm256_setzero_ps(); 8];
        for i in 0..8 {
            let x = _mm256_loadu_ps(buf.add(base + i * 8));
            let sg = _mm256_loadu_ps(signs.add(base + i * 8));
            r[i] = _mm256_mul_ps(x, sg);
        }
        let r = fwht64_vecs(r);
        for i in 0..8 {
            _mm256_storeu_ps(buf.add(base + i * 8), _mm256_mul_ps(r[i], inv));
        }
        base += 64;
    }
}

fn fwht64_scalar_block(v: &mut [f32; 64]) {
    let mut len = 1usize;
    while len < 64 {
        let mut i = 0usize;
        while i < 64 {
            for j in 0..len {
                let a = v[i + j];
                let b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
            i += 2 * len;
        }
        len <<= 1;
    }
    for x in v.iter_mut() {
        *x *= 0.125;
    }
}

/// `dst = FWHT_64(src * signs) / 8`, per 64-element block.
pub fn fwht64_signed_f32(src: &[f32], signs: &[f32], dst: &mut [f32]) {
    let n = src.len().min(dst.len()).min(signs.len());
    assert!(src.len() >= n && signs.len() >= n && n % 64 == 0);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe {
            fwht64_f32_avx(src.as_ptr(), signs.as_ptr(), dst.as_mut_ptr(), n);
        }
        return;
    }
    for base in (0..n).step_by(64) {
        let mut v = [0f32; 64];
        for j in 0..64 {
            v[j] = src[base + j] * signs[base + j];
        }
        fwht64_scalar_block(&mut v);
        dst[base..base + 64].copy_from_slice(&v);
    }
}

/// `dst_f16 = f16(FWHT_64(src_f32 * signs) / 8)`.
pub fn fwht64_signed_f32_to_f16(src: &[f32], signs: &[f32], dst: &mut [u16]) {
    let n = src.len().min(dst.len()).min(signs.len());
    assert!(n % 64 == 0);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe {
            fwht64_f32_f16_avx(src.as_ptr(), signs.as_ptr(), dst.as_mut_ptr(), n);
        }
        return;
    }
    let mut tmp = vec![0f32; n];
    fwht64_signed_f32(&src[..n], &signs[..n], &mut tmp);
    f32_to_f16_slice(&tmp, &mut dst[..n]);
}

/// In-place `buf = f16(FWHT_64(buf * signs) / 8)` on an f16 slice.
pub fn fwht64_signed_f16_inplace(buf: &mut [u16], signs: &[f32]) {
    let n = buf.len().min(signs.len());
    assert!(n % 64 == 0);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe {
            let p = buf.as_mut_ptr();
            fwht64_f16_avx(p, signs.as_ptr(), p, n);
        }
        return;
    }
    let mut f = vec![0f32; n];
    f16_to_f32_slice(&buf[..n], &mut f);
    fwht64_signed_f32_inplace(&mut f, &signs[..n]);
    f32_to_f16_slice(&f, &mut buf[..n]);
}

/// In-place `buf = FWHT_64(buf * signs) / 8` on an f32 slice.
pub fn fwht64_signed_f32_inplace(buf: &mut [f32], signs: &[f32]) {
    let n = buf.len().min(signs.len());
    assert!(n % 64 == 0);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe {
            fwht64_f32_inplace_avx(buf.as_mut_ptr(), signs.as_ptr(), n);
        }
        return;
    }
    for base in (0..n).step_by(64) {
        let mut v = [0f32; 64];
        for j in 0..64 {
            v[j] = buf[base + j] * signs[base + j];
        }
        fwht64_scalar_block(&mut v);
        buf[base..base + 64].copy_from_slice(&v);
    }
}

/// Decode one token for a NoPE GQA layer: appends K/V at `pos` and writes
/// f16 attention output `[4096]`.
pub fn gqa_nope_step(
    kv: &mut KvCache,
    layer: usize,
    pos: usize,
    qkv_f16: &[u16],
    out_f16: &mut [u16],
) {
    assert!(qkv_f16.len() >= 4608 && out_f16.len() >= 4096);
    assert!(pos < kv.max_ctx);
    append_kv_chunk(kv, layer, pos, qkv_f16, 1);
    #[cfg(target_arch = "x86_64")]
    if pos + 1 >= 512 && has_avx2_fma() && std::is_x86_feature_detected!("avxvnni") {
        unsafe { gqa_nope_packed_step(kv, layer, pos, qkv_f16, out_f16) };
        return;
    }
    // Fast small-context decode: run directly on the calling thread with zero
    // worker-pool wakeups, using the 16-heads-per-KV-load kernel.
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe { gqa_nope_small_direct(kv, layer, pos, qkv_f16, out_f16) };
        return;
    }
    let k0 = kv.k_head(layer, 0);
    let k1 = kv.k_head(layer, 1);
    let v0 = kv.v_head(layer, 0);
    let v1 = kv.v_head(layer, 1);
    let ks0 = kv.k_scale_head(layer, 0);
    let ks1 = kv.k_scale_head(layer, 1);
    let vs0 = kv.v_scale_head(layer, 0);
    let vs1 = kv.v_scale_head(layer, 1);
    for kvh in 0..2usize {
        let (kh, vh, ks, vs) = if kvh == 0 {
            (k0, v0, ks0, vs0)
        } else {
            (k1, v1, ks1, vs1)
        };
        for half in 0..2usize {
            let head_base = kvh * 16 + half * 8;
            attend_group(kh, vh, ks, vs, qkv_f16, pos, 1, head_base, out_f16);
        }
    }
}

/// Single-thread small-context decode: 16 Q heads per KV head, no wakeups.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gqa_nope_small_direct(
    kv: &KvCache,
    layer: usize,
    pos: usize,
    qkv_f16: &[u16],
    out_f16: &mut [u16],
) {
    let mut tmp = [0f32; HEAD_DIM];
    let mut q_i16 = [0i16; 32 * 128];
    let mut q_scale = [0f32; 32];
    for hh in 0..32 {
        let qsrc = &qkv_f16[hh * HEAD_DIM..(hh + 1) * HEAD_DIM];
        let qs = quantize_i16_f16(qsrc, &mut q_i16[hh * 128..(hh + 1) * 128], &mut tmp);
        q_scale[hh] = qs;
    }
    let mut acc = [0f32; 16 * 128];
    let mut m = [f32::NEG_INFINITY; 16];
    let mut l = [0f32; 16];
    let total_keys = pos + 1;
    for kvh in 0..2usize {
        attend16_range_avx(
            kv.k_head(layer, kvh).as_ptr(),
            kv.v_head(layer, kvh).as_ptr(),
            kv.k_scale_head(layer, kvh).as_ptr(),
            kv.v_scale_head(layer, kvh).as_ptr(),
            q_i16.as_ptr().add(kvh * 16 * 128),
            q_scale.as_ptr().add(kvh * 16),
            0,
            total_keys,
            acc.as_mut_ptr(),
            m.as_mut_ptr(),
            l.as_mut_ptr(),
        );
        for hh in 0..16usize {
            let invl = if l[hh] > 0.0 { 1.0 / l[hh] } else { 0.0 };
            let vi = _mm256_set1_ps(invl);
            let dst = out_f16
                .as_mut_ptr()
                .add((kvh * 16 + hh) * 128);
            let ap = acc.as_ptr().add(hh * 128);
            for c in 0..16 {
                let v = _mm256_mul_ps(_mm256_loadu_ps(ap.add(c * 8)), vi);
                let h = _mm256_cvtps_ph::<0x00>(v);
                _mm_storeu_si128(dst.add(c * 8) as *mut __m128i, h);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn attend_prefill_qblock_avx(
    k_head: *const i8,
    v_head: *const i8,
    k_scales: *const f32,
    v_scales: *const f32,
    q_i16: *const i16,
    q_scale: *const f32,
    j_start: usize,
    mq: usize,
    kvh: usize,
    pos_start: usize,
    total_keys: usize,
    blocks: *const u32,
    nblocks: usize,
    out_f16: *mut u16,
) {
    const KB: usize = ATTN_BLOCK;
    let inv_scale = HIDDEN_DIV_SQRT_HEAD;
    let nst = mq * 16;
    let mut acc = vec![0f32; nst * 128];
    let mut m_run = vec![f32::NEG_INFINITY; nst];
    let mut l_run = vec![0f32; nst];
    let mut v_f32 = [0f32; KB * 128];
    let mut k16 = [0i16; KB * 128];
    let mut scores = vec![0f32; nst * KB];
    let mut cvec = [_mm256_setzero_ps(); KB];
    let dense_nblk = (total_keys + KB - 1) / KB;
    let block_count = if nblocks > 0 { nblocks } else { dense_nblk };
    for bi in 0..block_count {
        let blk = if nblocks > 0 {
            *blocks.add(bi) as usize
        } else {
            bi
        };
        let s0 = blk * KB;
        if s0 >= total_keys {
            continue;
        }
        let len = KB.min(total_keys - s0);
        for si in 0..len {
            let src = v_head.add((s0 + si) * 128);
            let dst = v_f32.as_mut_ptr().add(si * 128);
            for c in 0..16 {
                let b = _mm_loadl_epi64(src.add(c * 8) as *const __m128i);
                let iv = _mm256_cvtepi8_epi32(b);
                let fv = _mm256_cvtepi32_ps(iv);
                _mm256_storeu_ps(dst.add(c * 8), fv);
            }
            let kptr = k_head.add((s0 + si) * 128);
            for c in 0..8 {
                let kb = _mm_loadu_si128(kptr.add(c * 16) as *const __m128i);
                let kv16 = _mm256_cvtepi8_epi16(kb);
                _mm256_storeu_si256(
                    k16.as_mut_ptr().add(si * 128 + c * 16) as *mut __m256i,
                    kv16,
                );
            }
        }
        // QK scores for this query block (all 16 heads of kvh).
        for si in 0..len {
            let key_pos = s0 + si;
            let kptr = k16.as_ptr().add(si * 128);
            let ksc = *k_scales.add(key_pos);
            for jj in 0..mq {
                let j = j_start + jj;
                let valid = key_pos <= pos_start + j;
                for hh in 0..16 {
                    let st = jj * 16 + hh;
                    let slot = scores.as_mut_ptr().add(st * KB + si);
                    if !valid {
                        *slot = -1.0e30;
                    } else {
                        let head_idx = j * 32 + kvh * 16 + hh;
                        let qptr = q_i16.add(head_idx * 128);
                        let mut av0 = _mm256_setzero_si256();
                        let mut av1 = _mm256_setzero_si256();
                        for c in (0..8).step_by(2) {
                            let qv0 = _mm256_loadu_si256(qptr.add(c * 16) as *const __m256i);
                            let kv0 = _mm256_loadu_si256(kptr.add(c * 16) as *const __m256i);
                            let qv1 = _mm256_loadu_si256(qptr.add((c + 1) * 16) as *const __m256i);
                            let kv1 = _mm256_loadu_si256(kptr.add((c + 1) * 16) as *const __m256i);
                            av0 = _mm256_add_epi32(av0, _mm256_madd_epi16(qv0, kv0));
                            av1 = _mm256_add_epi32(av1, _mm256_madd_epi16(qv1, kv1));
                        }
                        let av = _mm256_add_epi32(av0, av1);
                        let lo = _mm256_castsi256_si128(av);
                        let hi = _mm256_extracti128_si256(av, 1);
                        let mut hs = _mm_add_epi32(lo, hi);
                        hs = _mm_hadd_epi32(hs, hs);
                        hs = _mm_hadd_epi32(hs, hs);
                        let dot = _mm_cvtsi128_si32(hs);
                        *slot = dot as f32
                            * *q_scale.add(head_idx)
                            * ksc
                            * inv_scale;
                    }
                }
            }
        }
        if len < KB {
            for st in 0..nst {
                let row = scores.as_mut_ptr().add(st * KB);
                for t in len..KB {
                    *row.add(t) = -1.0e30;
                }
            }
        }
        for jj in 0..mq {
            let j = j_start + jj;
            if s0 > pos_start + j {
                continue;
            }
            for hh in 0..16 {
                let st = jj * 16 + hh;
                let row_ptr = scores.as_mut_ptr().add(st * KB);
                let mut bmax = f32::NEG_INFINITY;
                for t in 0..len {
                    let v = *row_ptr.add(t);
                    if v > bmax {
                        bmax = v;
                    }
                }
                let old = m_run[st];
                let newmax = if old > bmax { old } else { bmax };
                if newmax > old {
                    let alpha = if old == f32::NEG_INFINITY {
                        0.0
                    } else {
                        (old - newmax).exp()
                    };
                    let ap = acc.as_mut_ptr().add(st * 128);
                    let av = _mm256_set1_ps(alpha);
                    for c in 0..16 {
                        let v = _mm256_loadu_ps(ap.add(c * 8));
                        _mm256_storeu_ps(ap.add(c * 8), _mm256_mul_ps(v, av));
                    }
                    l_run[st] *= alpha;
                }
                m_run[st] = newmax;
                let negmax = _mm256_set1_ps(-newmax);
                let r0 = _mm256_loadu_ps(row_ptr);
                let r1 = _mm256_loadu_ps(row_ptr.add(8));
                let e0 = exp8_avx(_mm256_add_ps(r0, negmax));
                let e1 = exp8_avx(_mm256_add_ps(r1, negmax));
                _mm256_storeu_ps(row_ptr, e0);
                _mm256_storeu_ps(row_ptr.add(8), e1);
                let mut sumw = 0f32;
                for t in 0..len {
                    let w = *row_ptr.add(t);
                    if w >= 1.0e-30 {
                        sumw += w;
                        cvec[t] = _mm256_set1_ps(w * *v_scales.add(s0 + t));
                    } else {
                        cvec[t] = _mm256_setzero_ps();
                    }
                }
                for t in len..KB {
                    cvec[t] = _mm256_setzero_ps();
                }
                l_run[st] += sumw;
                if sumw > 0.0 {
                    let ap = acc.as_mut_ptr().add(st * 128);
                    for pair in 0..8 {
                        let ch0 = pair * 2;
                        let ch1 = ch0 + 1;
                        let mut a = [
                            _mm256_loadu_ps(ap.add(ch0 * 8)),
                            _mm256_setzero_ps(),
                            _mm256_setzero_ps(),
                            _mm256_setzero_ps(),
                        ];
                        let mut b = [
                            _mm256_loadu_ps(ap.add(ch1 * 8)),
                            _mm256_setzero_ps(),
                            _mm256_setzero_ps(),
                            _mm256_setzero_ps(),
                        ];
                        let mut t = 0usize;
                        while t + 4 <= len {
                            for u in 0..4 {
                                let va = _mm256_loadu_ps(v_f32.as_ptr().add((t + u) * 128 + ch0 * 8));
                                let vb = _mm256_loadu_ps(v_f32.as_ptr().add((t + u) * 128 + ch1 * 8));
                                a[u] = _mm256_fmadd_ps(va, cvec[t + u], a[u]);
                                b[u] = _mm256_fmadd_ps(vb, cvec[t + u], b[u]);
                            }
                            t += 4;
                        }
                        while t < len {
                            let va = _mm256_loadu_ps(v_f32.as_ptr().add(t * 128 + ch0 * 8));
                            let vb = _mm256_loadu_ps(v_f32.as_ptr().add(t * 128 + ch1 * 8));
                            a[0] = _mm256_fmadd_ps(va, cvec[t], a[0]);
                            b[0] = _mm256_fmadd_ps(vb, cvec[t], b[0]);
                            t += 1;
                        }
                        let sa = _mm256_add_ps(_mm256_add_ps(a[0], a[1]), _mm256_add_ps(a[2], a[3]));
                        let sb = _mm256_add_ps(_mm256_add_ps(b[0], b[1]), _mm256_add_ps(b[2], b[3]));
                        _mm256_storeu_ps(ap.add(ch0 * 8), sa);
                        _mm256_storeu_ps(ap.add(ch1 * 8), sb);
                    }
                }
            }
        }
    }
    for jj in 0..mq {
        let j = j_start + jj;
        for hh in 0..16 {
            let st = jj * 16 + hh;
            let invl = if l_run[st] > 0.0 { 1.0 / l_run[st] } else { 0.0 };
            let ap = acc.as_ptr().add(st * 128);
            let dst = out_f16.add(j * 4096 + (kvh * 16 + hh) * 128);
            let vi = _mm256_set1_ps(invl);
            for c in 0..16 {
                let v = _mm256_mul_ps(_mm256_loadu_ps(ap.add(c * 8)), vi);
                let h = _mm256_cvtps_ph::<0x00>(v);
                _mm_storeu_si128(dst.add(c * 8) as *mut __m128i, h);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gqa_nope_prefill_tiled_avx(
    kv: &KvCache,
    layer: usize,
    pos_start: usize,
    qkv_f16: &[u16],
    m: usize,
    out_f16: &mut [u16],
) {
    let mut tmp = [0f32; HEAD_DIM];
    let mut q_i16 = vec![0i16; m * 32 * 128];
    let mut q_scale = vec![0f32; m * 32];
    for j in 0..m {
        let row = &qkv_f16[j * 4608..(j + 1) * 4608];
        for h in 0..32 {
            let qsrc = &row[h * HEAD_DIM..(h + 1) * HEAD_DIM];
            let off = (j * 32 + h) * 128;
            let qs = quantize_i16_f16(qsrc, &mut q_i16[off..off + 128], &mut tmp);
            q_scale[j * 32 + h] = qs;
        }
    }
    let total_keys = pos_start + m;
    let sparse = kv.sparse_pages > 0 && total_keys > kv.sparse_threshold;
    let mut sparse_blocks: [Vec<u32>; 2] = [Vec::new(), Vec::new()];
    let mut sparse_dense = [false; 2];
    if sparse {
        let nblk = (total_keys + 15) / 16;
        for kvh in 0..2usize {
            let mut qneg = [0f32; HEAD_DIM];
            let mut qpos = [0f32; HEAD_DIM];
            let inv = 1.0 / (m * 16).max(1) as f32;
            for j in 0..m {
                for hh in 0..16 {
                    let h = j * 32 + kvh * 16 + hh;
                    let sc = q_scale[h] * inv;
                    let base = h * HEAD_DIM;
                    for d in 0..HEAD_DIM {
                        let v = q_i16[base + d] as f32 * sc;
                        if v < 0.0 {
                            qneg[d] += v;
                        } else {
                            qpos[d] += v;
                        }
                    }
                }
            }
            let blocks = quest_select_blocks(kv, layer, kvh, &qneg, &qpos, total_keys);
            sparse_dense[kvh] = blocks.len() >= nblk;
            sparse_blocks[kvh] = blocks;
        }
    }
    let mut sparse_ptrs = [0usize; 2];
    let mut sparse_lens = [0usize; 2];
    if sparse {
        for kvh in 0..2usize {
            sparse_ptrs[kvh] = sparse_blocks[kvh].as_ptr() as usize;
            sparse_lens[kvh] = sparse_blocks[kvh].len();
        }
    }
    let qblocks = (m + 15) / 16;
    let ntasks = 2 * qblocks;
    let r0k = kv.k_head(layer, 0);
    let r1k = kv.k_head(layer, 1);
    let r0v = kv.v_head(layer, 0);
    let r1v = kv.v_head(layer, 1);
    let ks0 = kv.k_scale_head(layer, 0);
    let ks1 = kv.k_scale_head(layer, 1);
    let vs0 = kv.v_scale_head(layer, 0);
    let vs1 = kv.v_scale_head(layer, 1);
    let q_addr = q_i16.as_ptr() as usize;
    let qs_addr = q_scale.as_ptr() as usize;
    let out_addr = out_f16.as_mut_ptr() as usize;
    parallel_for(ntasks, move |task| {
        let kvh = task / qblocks;
        let qb = task % qblocks;
        let j_start = qb * 16;
        let mq = (m - j_start).min(16);
        let (kh, vh, ks, vs) = if kvh == 0 {
            (r0k, r0v, ks0, vs0)
        } else {
            (r1k, r1v, ks1, vs1)
        };
        let (bptr, nb) = if sparse && !sparse_dense[kvh] {
            (sparse_ptrs[kvh] as *const u32, sparse_lens[kvh])
        } else {
            (std::ptr::null(), 0usize)
        };
        unsafe {
            attend_prefill_qblock_avx(
                kh.as_ptr(),
                vh.as_ptr(),
                ks.as_ptr(),
                vs.as_ptr(),
                q_addr as *const i16,
                qs_addr as *const f32,
                j_start,
                mq,
                kvh,
                pos_start,
                total_keys,
                bptr,
                nb,
                out_addr as *mut u16,
            );
        }
    });
}

/// Chunked prefill (M tokens) for a NoPE GQA layer with causal mask.
/// `qkv_f16` is row-major `[M][4608]`, `out_f16` is `[M][4096]`.
pub fn gqa_nope_prefill_chunk(
    kv: &mut KvCache,
    layer: usize,
    pos_start: usize,
    qkv_f16: &[u16],
    m: usize,
    out_f16: &mut [u16],
) {
    assert!(m >= 1 && m <= 64);
    assert!(qkv_f16.len() >= m * 4608 && out_f16.len() >= m * 4096);
    assert!(pos_start + m <= kv.max_ctx);
    append_kv_chunk(kv, layer, pos_start, qkv_f16, m);
    if m == 1 && has_avx2_fma() && pos_start + 1 >= 256 {
        unsafe { gqa_nope_attend16_step(kv, layer, pos_start, qkv_f16, out_f16) };
        return;
    }
    if m >= 2 && has_avx2_fma() {
        unsafe { gqa_nope_prefill_tiled_avx(kv, layer, pos_start, qkv_f16, m, out_f16) };
        return;
    }
    let k0 = kv.k_head(layer, 0);
    let k1 = kv.k_head(layer, 1);
    let v0 = kv.v_head(layer, 0);
    let v1 = kv.v_head(layer, 1);
    let ks0 = kv.k_scale_head(layer, 0);
    let ks1 = kv.k_scale_head(layer, 1);
    let vs0 = kv.v_scale_head(layer, 0);
    let vs1 = kv.v_scale_head(layer, 1);
    let out_addr = out_f16.as_mut_ptr() as usize;
    let qkv_ptr = qkv_f16.as_ptr() as usize;
    let mut j0 = 0usize;
    while j0 < m {
        let mm = (m - j0).min(16);
        let pos_j = pos_start + j0;
        let q_base = qkv_ptr + j0 * 4608 * 2;
        let o_base = out_addr + j0 * 4096 * 2;
        parallel_for(4, move |task| {
            let kvh = task >> 1;
            let half = task & 1;
            let head_base = kvh * 16 + half * 8;
            let (kh, vh, ks, vs) = if kvh == 0 {
                (k0, v0, ks0, vs0)
            } else {
                (k1, v1, ks1, vs1)
            };
            let qkv = unsafe { std::slice::from_raw_parts(q_base as *const u16, mm * 4608) };
            let out = unsafe {
                std::slice::from_raw_parts_mut(o_base as *mut u16, mm * 4096)
            };
            attend_group(kh, vh, ks, vs, qkv, pos_j, mm, head_base, out);
        });
        j0 += mm;
    }
}

// ---------------------------------------------------------------------------
// Embedding row dequant + sampling
// ---------------------------------------------------------------------------

pub fn dequant_i8_row(data: &[u8], scale: f32, out: &mut [f32]) {
    let n = data.len().min(out.len());
    if has_avx2_fma() {
        unsafe {
            #[target_feature(enable = "avx2,fma")]
            unsafe fn go(data: &[u8], scale: f32, out: &mut [f32]) {
                let sc = _mm256_set1_ps(scale);
                let n = data.len();
                let mut i = 0;
                while i + 16 <= n {
                    let b = _mm_loadu_si128(data.as_ptr().add(i) as *const __m128i);
                    let i16v = _mm256_cvtepi8_epi16(b);
                    let lo = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(
                        _mm256_castsi256_si128(i16v),
                    ));
                    let hi = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(
                        _mm256_extracti128_si256(i16v, 1),
                    ));
                    _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_mul_ps(lo, sc));
                    _mm256_storeu_ps(out.as_mut_ptr().add(i + 8), _mm256_mul_ps(hi, sc));
                    i += 16;
                }
                while i < n {
                    out[i] = (data[i] as i8) as f32 * scale;
                    i += 1;
                }
            }
            go(&data[..n], scale, &mut out[..n]);
        }
    } else {
        for i in 0..n {
            out[i] = (data[i] as i8) as f32 * scale;
        }
    }
}

pub fn argmax_f32(v: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > best_v {
            best_v = x;
            best = i;
        }
    }
    best as u32
}

#[inline]
fn next_rand(rng: &mut u64) -> f32 {
    let mut x = *rng;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *rng = x;
    ((x >> 40) as f32) / ((1u64 << 24) as f32)
}

/// Apply HuggingFace/llama.cpp-style repetition and presence penalties in-place
/// over unique tokens in `recent_tokens`. Zero effect when `rep <= 1.0 && pres == 0.0`.
#[inline]
pub fn apply_penalties(
    logits: &mut [f32],
    recent_tokens: &[u32],
    repetition_penalty: f32,
    presence_penalty: f32,
) {
    let do_rep = repetition_penalty > 1.0 && repetition_penalty.is_finite();
    let do_pres = presence_penalty != 0.0 && presence_penalty.is_finite();
    if (!do_rep && !do_pres) || recent_tokens.is_empty() {
        return;
    }
    let mut seen: Vec<u32> = recent_tokens.to_vec();
    seen.sort_unstable();
    seen.dedup();
    let n = logits.len();
    for tid in seen {
        let i = tid as usize;
        if i >= n {
            continue;
        }
        let mut v = logits[i];
        if do_rep {
            if v > 0.0 {
                v /= repetition_penalty;
            } else {
                v *= repetition_penalty;
            }
        }
        if do_pres {
            v -= presence_penalty;
        }
        logits[i] = v;
    }
}

/// Greedy when temperature <= 0; otherwise temperature + top-k + top-p
/// (nucleus) sampling using a tiny xorshift RNG.
pub fn sample_logits(
    logits: &[f32],
    temperature: f32,
    top_k: usize,
    top_p: f32,
    rng: &mut u64,
) -> u32 {
    if !(temperature > 0.0) {
        return argmax_f32(logits);
    }
    let inv_t = 1.0 / temperature;
    let n = logits.len();
    let mut idx: Vec<usize> = (0..n).collect();
    // Partial sort by score descending (full sort acceptable for CLI).
    idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap_or(std::cmp::Ordering::Equal));
    let k = if top_k == 0 || top_k >= n {
        n
    } else {
        top_k
    };
    let maxl = logits[idx[0]];
    let mut probs = Vec::with_capacity(k);
    let mut sum = 0f64;
    for &i in &idx[..k] {
        let p = ((logits[i] - maxl) as f64 * inv_t as f64).exp();
        probs.push(p);
        sum += p;
    }
    let mut cutoff = k;
    if top_p > 0.0 && top_p < 1.0 {
        let mut cum = 0f64;
        for j in 0..k {
            cum += probs[j] / sum;
            if cum >= top_p as f64 {
                cutoff = j + 1;
                break;
            }
        }
    }
    let total: f64 = probs[..cutoff].iter().sum();
    let r = next_rand(rng) as f64 * total;
    let mut cum = 0f64;
    for j in 0..cutoff {
        cum += probs[j];
        if r <= cum {
            return idx[j] as u32;
        }
    }
    idx[cutoff.saturating_sub(1)] as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apply_penalties_scales_positive_negative_and_presence() {
        let mut logits = vec![4.0f32, -2.0, 1.0, 3.0];
        apply_penalties(&mut logits, &[0, 0, 1], 2.0, 0.5);
        assert!((logits[0] - 1.5).abs() < 1e-6); // 4/2 - 0.5
        assert!((logits[1] - (-4.5)).abs() < 1e-6); // -2*2 - 0.5
        assert!((logits[2] - 1.0).abs() < 1e-6); // untouched
        assert!((logits[3] - 3.0).abs() < 1e-6); // untouched
        // No-op when neutral
        let before = logits.clone();
        apply_penalties(&mut logits, &[0, 1, 2, 3], 1.0, 0.0);
        assert_eq!(logits, before);
    }

    #[test]
    fn mamba_chunk_matches_steps() {
        let w = 5usize;
        let mut proj = vec![0f32; w * 10304];
        for t in 0..w {
            for i in 0..10304 {
                let v = (((t * 10304 + i) as f32) * 0.00037).sin() * 0.4;
                proj[t * 10304 + i] = v;
            }
        }
        let conv_w: Vec<f32> = (0..4 * CONV_DIM).map(|i| ((i as f32) * 0.00011).cos() * 0.2).collect();
        let conv_b: Vec<f32> = (0..CONV_DIM).map(|i| ((i as f32) * 0.00019).sin() * 0.05).collect();
        let dt_b: Vec<f32> = (0..MAMBA_HEADS).map(|i| -1.0 - i as f32 * 0.01).collect();
        let ssm_a: Vec<f32> = (0..MAMBA_HEADS).map(|i| -0.8 - (i % 7) as f32 * 0.1).collect();
        let ssm_d: Vec<f32> = (0..MAMBA_HEADS).map(|i| 0.9 + i as f32 * 0.001).collect();
        let norm: Vec<f32> = (0..MAMBA_INNER).map(|i| 0.9 + ((i as f32) * 0.0003).sin() * 0.1).collect();
        let p = MambaParams {
            conv_w_soa: &conv_w,
            conv_bias: &conv_b,
            dt_bias: &dt_b,
            ssm_a: &ssm_a,
            ssm_d: &ssm_d,
            ssm_norm: &norm,
        };
        let mut conv1 = vec![0f32; 3 * CONV_DIM];
        let mut ssm1 = vec![0f32; MAMBA_HEADS * MAMBA_HEAD_DIM * SSM_STATE];
        let mut conv2 = conv1.clone();
        let mut ssm2 = ssm1.clone();
        let mut out1 = vec![0u16; w * MAMBA_INNER];
        let mut out2 = vec![0u16; w * MAMBA_INNER];
        for t in 0..w {
            mamba2_step(
                &proj[t * 10304..(t + 1) * 10304],
                &mut conv1,
                &mut ssm1,
                &p,
                &mut out1[t * MAMBA_INNER..(t + 1) * MAMBA_INNER],
            );
        }
        mamba2_chunk(&proj, w, &mut conv2, &mut ssm2, &p, &mut out2);
        let mut maxd = 0f32;
        for i in 0..out1.len() {
            let a = crate::dpu::f16_to_f32(out1[i]);
            let b = crate::dpu::f16_to_f32(out2[i]);
            maxd = maxd.max((a - b).abs());
        }
        assert!(maxd < 0.02, "maxd={maxd}");
    }

    #[test]
    fn router_batch_matches_single() {
        let mut gate_f32 = vec![0f32; N_EXPERTS * HIDDEN];
        for i in 0..gate_f32.len() {
            gate_f32[i] = (((i as f32) * 0.00013).sin() * 0.05) as f32;
        }
        let mut gate = vec![0u16; gate_f32.len()];
        f32_to_f16_slice(&gate_f32, &mut gate);
        let bias: Vec<f32> = (0..N_EXPERTS).map(|i| ((i as f32) * 0.07).cos() * 0.02).collect();
        let m = 5usize;
        let mut h = vec![0f32; m * HIDDEN];
        for i in 0..h.len() {
            h[i] = ((i as f32) * 0.00071).sin() * 0.3;
        }
        let batch = moe_route_batch_f16(&gate, &bias, &h, m);
        for t in 0..m {
            let one = moe_route_f16(&gate, &bias, &h[t * HIDDEN..(t + 1) * HIDDEN]);
            assert_eq!(batch[t].idx, one.idx);
            for k in 0..TOP_K {
                assert!((batch[t].weights[k] - one.weights[k]).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn f16_roundtrip_and_norm() {
        let x: Vec<f32> = (0..4096).map(|i| ((i as f32) * 0.001).sin()).collect();
        let mut h = vec![0u16; x.len()];
        f32_to_f16_slice(&x, &mut h);
        let mut back = vec![0f32; x.len()];
        f16_to_f32_slice(&h, &mut back);
        for i in 0..x.len() {
            assert!((back[i] - x[i]).abs() < 0.002 + x[i].abs() * 0.001);
        }
        let w = vec![1.0f32; 4096];
        let mut out = vec![0u16; 4096];
        rmsnorm_f32_to_f16(&x, &w, EPS, &mut out);
        let mut of = vec![0f32; 4096];
        f16_to_f32_slice(&out, &mut of);
        let rms = (of.iter().map(|v| v * v).sum::<f32>() / 4096.0).sqrt();
        assert!((rms - 1.0).abs() < 0.01, "rms={rms}");
    }

    #[test]
    fn moe_route_simple_and_combine() {
        let h = vec![0.5f32; HIDDEN];
        let mut gate = vec![0.0f32; N_EXPERTS * HIDDEN];
        // expert 7 has largest logits, 9 second... make first 6 distinct
        for k in 0..TOP_K {
            let e = k * 3 + 1;
            for j in 0..HIDDEN {
                gate[e * HIDDEN + j] = 0.0001 * (k as f32 + 1.0);
            }
        }
        let bias = vec![0.0f32; N_EXPERTS];
        let r = moe_route(&gate, &bias, &h);
        let mut seen = [false; N_EXPERTS];
        for k in 0..TOP_K {
            assert!(!seen[r.idx[k] as usize]);
            seen[r.idx[k] as usize] = true;
            assert!(r.weights[k] > 0.0);
        }
        let wsum: f32 = r.weights.iter().sum();
        assert!((wsum - 2.5).abs() < 1e-4, "wsum={wsum}");
        // top-1 should be largest logit expert
        assert_eq!(r.idx[0], ((TOP_K - 1) * 3 + 1) as u32);
        let mut routed = vec![0u16; TOP_K * HIDDEN];
        for k in 0..TOP_K {
            let h1 = crate::dpu::f32_to_f16(1.0 + k as f32);
            for j in 0..HIDDEN {
                routed[k * HIDDEN + j] = h1;
            }
        }
        let shared = vec![crate::dpu::f32_to_f16(0.5); HIDDEN];
        let mut res = vec![0f32; HIDDEN];
        moe_combine(&routed, &shared, &r.weights, &mut res);
        let expect: f32 = 0.5 + r.weights.iter().enumerate().map(|(k, &w)| w * (1.0 + k as f32)).sum::<f32>();
        assert!((res[0] - expect).abs() < 0.02, "{} vs {}", res[0], expect);
    }

    #[test]
    fn attention_step_and_chunk_equiv() {
        // Random small values; compare decode vs 1-token chunk path.
        let max_ctx = 64;
        let qkv = vec![crate::dpu::f32_to_f16(0.1); 4608];
        let mut kv1 = KvCache::new(max_ctx);
        let mut kv2 = KvCache::new(max_ctx);
        let mut out_step = vec![0u16; 4096];
        let mut out_chunk = vec![0u16; 4096];
        // Prefill 4 tokens via repeated step and chunk; outputs should match
        // for the final token.
        let mut kv_step = KvCache::new(max_ctx);
        for pos in 0..4 {
            let mut q = qkv.clone();
            for (i, v) in q.iter_mut().enumerate() {
                *v = crate::dpu::f32_to_f16(((i + pos) as f32 * 0.0007).sin());
            }
            gqa_nope_step(&mut kv_step, 0, pos, &q, &mut out_step);
            let mut qc = vec![0u16; 4608];
            for (i, v) in qc.iter_mut().enumerate() {
                *v = crate::dpu::f32_to_f16(((i + pos) as f32 * 0.0007).sin());
            }
            gqa_nope_prefill_chunk(&mut kv2, 0, pos, &qc, 1, &mut out_chunk);
            assert_eq!(out_step, out_chunk);
        }
        gqa_nope_step(&mut kv1, 0, 0, &qkv, &mut out_step);
        gqa_nope_step(&mut kv2, 0, 0, &qkv, &mut out_chunk);
        assert_eq!(out_step, out_chunk);
    }

    #[test]
    fn attention_tiled_prefill_matches_step() {
        let max_ctx = 64;
        let m = 4usize;
        let mut kv_step = KvCache::new(max_ctx);
        let mut kv_chunk = KvCache::new(max_ctx);
        let mut out_step = vec![0u16; 4096];
        let mut out_chunk = vec![0u16; m * 4096];
        for pos in 0..m {
            let mut q = vec![0u16; 4608];
            for (i, v) in q.iter_mut().enumerate() {
                *v = crate::dpu::f32_to_f16(
                    (((i + pos * 17) as f32) * 0.0031).sin() * 0.7,
                );
            }
            gqa_nope_step(&mut kv_step, 0, pos, &q, &mut out_step);
            out_chunk[pos * 4096..(pos + 1) * 4096].copy_from_slice(&out_step);
        }
        let mut qkv = vec![0u16; m * 4608];
        for pos in 0..m {
            for i in 0..4608 {
                qkv[pos * 4608 + i] = crate::dpu::f32_to_f16(
                    (((i + pos * 17) as f32) * 0.0031).sin() * 0.7,
                );
            }
        }
        let mut out_new = vec![0u16; m * 4096];
        gqa_nope_prefill_chunk(&mut kv_chunk, 0, 0, &qkv, m, &mut out_new);
        let mut maxd = 0f32;
        for i in 0..out_new.len() {
            let a = crate::dpu::f16_to_f32(out_chunk[i]);
            let b = crate::dpu::f16_to_f32(out_new[i]);
            maxd = maxd.max((a - b).abs());
        }
        assert!(maxd < 0.03, "maxd={maxd}");
    }

    #[test]
    fn sampler_greedy_and_topk() {
        let logits = vec![0.0f32, 1.0, 2.0, 3.0];
        assert_eq!(sample_logits(&logits, 0.0, 0, 1.0, &mut 1), 3);
        let mut rng = 123u64;
        for _ in 0..32 {
            let t = sample_logits(&logits, 0.7, 2, 0.95, &mut rng);
            assert!(t == 2 || t == 3);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn packed_gqa_matches_small_direct() {
        let max_ctx = 640usize;
        let mut kv = KvCache::new(max_ctx);
        let mut qkv = vec![0u16; 4608];
        let n_tok = 600usize;
        for pos in 0..n_tok {
            for i in 0..4608 {
                let v = (((pos * 17 + i) as f32) * 0.0031).sin() * 0.6;
                qkv[i] = crate::dpu::f32_to_f16(v);
            }
            append_kv_chunk(&mut kv, 0, pos, &qkv, 1);
        }
        let mut out_direct = vec![0u16; 4096];
        let mut out_packed = vec![0u16; 4096];
        let last_pos = n_tok - 1;
        if has_avx2_fma() {
            unsafe {
                gqa_nope_small_direct(&kv, 0, last_pos, &qkv, &mut out_direct);
                gqa_nope_packed_step(&kv, 0, last_pos, &qkv, &mut out_packed);
            }
            let mut dot = 0f64;
            let mut na = 0f64;
            let mut nb = 0f64;
            let mut maxd = 0f32;
            for i in 0..4096 {
                let a = crate::dpu::f16_to_f32(out_direct[i]) as f64;
                let b = crate::dpu::f16_to_f32(out_packed[i]) as f64;
                dot += a * b;
                na += a * a;
                nb += b * b;
                maxd = maxd.max((a - b).abs() as f32);
            }
            let cos = dot / (na.sqrt() * nb.sqrt());
            assert!(cos > 0.995, "packed vs direct cos={cos:.6} maxd={maxd}");
        }
    }

    #[test]
    fn h64_dot_invariance_and_roundtrip() {
        let n = 2688usize;
        let seed = 0xA5A5_A5A5_0000_1111u64;
        let signs = h64_make_signs(seed, n);
        // deterministic pseudo-random x, w
        let mut x = vec![0f32; n];
        let mut w = vec![0f32; n];
        for j in 0..n {
            let h1 = splitmix64(seed + j as u64 * 131);
            let h2 = splitmix64(seed ^ (j as u64 * 977));
            x[j] = ((h1 % 20001) as f32 - 10000.0) / 10000.0;
            w[j] = ((h2 % 20001) as f32 - 10000.0) / 10000.0;
        }
        let mut xt = vec![0f32; n];
        let mut wt = vec![0f32; n];
        fwht64_signed_f32(&x, &signs, &mut xt);
        fwht64_signed_f32(&w, &signs, &mut wt);
        let mut dot = 0f64;
        let mut dot_t = 0f64;
        for j in 0..n {
            dot += x[j] as f64 * w[j] as f64;
            dot_t += xt[j] as f64 * wt[j] as f64;
        }
        assert!(
            (dot - dot_t).abs() < 1e-5,
            "dot {dot} vs transformed {dot_t}"
        );
        // f16 path
        let mut xh = vec![0u16; n];
        fwht64_signed_f16_inplace(&mut xh, &signs);
        // (all-zero input remains zero)
        assert!(xh.iter().all(|&v| (v & 0x7fff) == 0));
        let mut w_f16 = vec![0u16; n];
        f32_to_f16_slice(&w, &mut w_f16);
        fwht64_signed_f16_inplace(&mut w_f16, &signs);
        let mut w_back = vec![0f32; n];
        f16_to_f32_slice(&w_f16, &mut w_back);
        let expected = {
            let mut t = vec![0u16; n];
            fwht64_signed_f32_to_f16(&w, &signs, &mut t);
            f16_slice_to_f32(&t)
        };
        let maxd = w_back
            .iter()
            .zip(expected.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(maxd < 1e-3, "f16 path maxd={maxd}");
    }

    #[test]
    fn exp8_accuracy() {
        let xs: Vec<f32> = (-200..=200).map(|i| i as f32 * 0.1).collect();
        let mut max_rel = 0f32;
        for chunk in xs.chunks(8) {
            let mut arr = [0f32; 8];
            arr[..chunk.len()].copy_from_slice(chunk);
            let arr2 = if has_avx2_fma() {
                unsafe {
                    let v = _mm256_loadu_ps(arr.as_ptr());
                    let e = exp8_avx(v);
                    let mut out = [0f32; 8];
                    _mm256_storeu_ps(out.as_mut_ptr(), e);
                    out
                }
            } else {
                arr.map(|x| x.exp())
            };
            for (a, b) in chunk.iter().zip(arr2.iter()) {
                let refv = a.exp();
                if refv > 1e-30 {
                    let rel = ((*b - refv) / refv).abs();
                    if rel > max_rel {
                        max_rel = rel;
                    }
                }
            }
        }
        assert!(max_rel < 1e-5, "max_rel={max_rel}");
    }

    #[test]
    fn mamba_step_smoke() {
        let proj = vec![0.01f32; 10304];
        let mut conv = vec![0f32; 3 * CONV_DIM];
        let mut ssm = vec![0f32; MAMBA_HEADS * MAMBA_HEAD_DIM * SSM_STATE];
        let conv_w = vec![0.1f32; 4 * CONV_DIM];
        let conv_b = vec![0f32; CONV_DIM];
        let dt_b = vec![0f32; MAMBA_HEADS];
        let ssm_a = vec![-1.0f32; MAMBA_HEADS];
        let ssm_d = vec![1.0f32; MAMBA_HEADS];
        let norm = vec![1.0f32; MAMBA_INNER];
        let p = MambaParams {
            conv_w_soa: &conv_w,
            conv_bias: &conv_b,
            dt_bias: &dt_b,
            ssm_a: &ssm_a,
            ssm_d: &ssm_d,
            ssm_norm: &norm,
        };
        let mut out = vec![0u16; MAMBA_INNER];
        mamba2_step(&proj, &mut conv, &mut ssm, &p, &mut out);
        assert!(out.iter().any(|&x| x != 0));
    }
    fn synth_quest_kv(ctx: usize, needle_page: usize) -> crate::state::KvCache {
        use crate::state::KvCache;
        let mut kv = KvCache::new_lazy(ctx, ctx);
        kv.sparse_threshold = 32768;
        kv.sparse_pages = 256;
        kv.k_min.fill(-1);
        kv.k_max.fill(1);
        let np = kv.n_pages();
        for l in 0..crate::cpu_ops::N_ATTN_LAYERS {
            for kvh in 0..crate::cpu_ops::N_KV_HEADS {
                let base = (l * 2 + kvh) * np;
                for p in 0..np {
                    kv.page_scale[base + p] = 0.01 * (1.0 + (p % 97) as f32 / 97.0);
                }
                let needle = needle_page.min(np.saturating_sub(1));
                let b = (l * 2 + kvh) * np * 128 + needle * 128;
                for d in 0..128 {
                    kv.k_min[b + d] = 0;
                    kv.k_max[b + d] = 127;
                }
                kv.page_scale[(l * 2 + kvh) * np + needle] = 1.0;
            }
        }
        let pos = needle_page * crate::state::KV_PAGE_TOKENS + 10;
        let kcodes = [100i8; 128];
        let vcodes = [80i8; 128];
        for l in 0..crate::cpu_ops::N_ATTN_LAYERS {
            for kvh in 0..crate::cpu_ops::N_KV_HEADS {
                let off = pos * 128;
                kv.k_head_mut(l, kvh)[off..off + 128].copy_from_slice(&kcodes);
                kv.v_head_mut(l, kvh)[off..off + 128].copy_from_slice(&vcodes);
                kv.k_scale_head_mut(l, kvh)[pos] = 0.01;
                kv.v_scale_head_mut(l, kvh)[pos] = 0.01;
                kv.pack_v_token(l, kvh, pos, &vcodes);
            }
        }
        kv
    }

    fn quest_query() -> Vec<u16> {
        let mut qkv = vec![0u16; 4608];
        let one = crate::dpu::f32_to_f16(8.0);
        for i in 0..4096 {
            qkv[i] = one;
        }
        qkv
    }

    fn check_quest_recall(ctx: usize) {
        use crate::state::KV_PAGE_TOKENS;
        let np = (ctx + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS;
        let needle_page = np / 2;
        let mut kv = synth_quest_kv(ctx, needle_page);
        let pos = ctx - 1;
        let qkv = quest_query();
        let mut out = vec![0u16; 4096];
        // Layer 0 concrete output check.
        gqa_nope_step(&mut kv, 0, pos, &qkv, &mut out);
        let f = crate::dpu::f16_to_f32;
        let mut sum = 0f32;
        let n = 32 * 128;
        for v in out.iter() {
            sum += f(*v);
        }
        let avg = sum / n as f32;
        assert!(
            (avg - 0.8).abs() < 0.12,
            "ctx={} Quest recall output avg={} expected ~0.8",
            ctx,
            avg
        );
        // Verify the needle page is in the Quest selection for layer 0.
        let (qlo, qhi) = {
            let qlo = [0f32; 128];
            let mut qhi = [0f32; 128];
            for d in 0..128 {
                qhi[d] = 8.0;
            }
            (qlo, qhi)
        };
        let blocks = quest_select_blocks(&kv, 0, 0, &qlo, &qhi, pos + 1);
        let needle_block = (needle_page * 4) as u32;
        assert!(
            blocks.contains(&needle_block),
            "ctx={} needle page missing from Quest selection",
            ctx
        );
    }

    #[test]
    fn quest_grouped_mean_scoring_matches_per_head_mean() {
        let mut kmin = [0i8; 128];
        let mut kmax = [0i8; 128];
        for d in 0..128 {
            kmin[d] = -(((d * 13) % 60) as i8 + 1);
            kmax[d] = ((d * 7) % 60) as i8 + 1;
        }
        let mut qi8 = [0i8; 16 * 128];
        let mut qsc = [0f32; 16];
        for h in 0..16 {
            qsc[h] = 0.01 * (1 + h) as f32;
            for d in 0..128 {
                qi8[h * 128 + d] = (((h * 37 + d * 11) % 255) as i32 - 127) as i8;
            }
        }
        let (neg, pos) = quest_grouped_mean_parts_i8(&qi8, &qsc);
        let mut mean_bound = 0f32;
        for h in 0..16 {
            let mut u = 0f32;
            for d in 0..128 {
                let q = qi8[h * 128 + d] as f32 * qsc[h];
                u += if q >= 0.0 {
                    q * kmax[d] as f32
                } else {
                    q * kmin[d] as f32
                };
            }
            mean_bound += u / 16.0;
        }
        let mut agg = 0f32;
        for d in 0..128 {
            agg += pos[d] * kmax[d] as f32 + neg[d] * kmin[d] as f32;
        }
        assert!(
            (mean_bound - agg).abs() < 1e-2,
            "grouped_mean mismatch: per-head mean {} vs aggregated {}",
            mean_bound,
            agg
        );
    }

    #[test]
    fn quest_recall_131072() {
        check_quest_recall(131_072);
    }

    #[test]
    fn quest_recall_and_latency_1m() {
        let ctx = 1_048_576usize;
        check_quest_recall(ctx);
        // Benchmark Quest decode attention across all 6 layers at 1M tokens.
        let np = (ctx + 63) / 64;
        let mut kv = synth_quest_kv(ctx, np / 2);
        let pos = ctx - 1;
        let qkv = quest_query();
        let mut out = vec![0u16; 4096];
        // Warmup one pass (touch selected pages, feature detection).
        for l in 0..N_ATTN_LAYERS {
            gqa_nope_step(&mut kv, l, pos, &qkv, &mut out);
        }
        let iters = 7usize;
        let mut best_ms = f64::INFINITY;
        let mut sum_ms = 0.0f64;
        for _ in 0..iters {
            let t0 = std::time::Instant::now();
            for l in 0..N_ATTN_LAYERS {
                gqa_nope_step(&mut kv, l, pos, &qkv, &mut out);
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            best_ms = best_ms.min(ms);
            sum_ms += ms;
        }
        let avg_ms = sum_ms / iters as f64;
        let rss = crate::model::current_rss_mb();
        let swp = crate::model::swap_bytes();
        println!(
            "QUEST 1M decode attention 6 layers: best={:.2} ms/token avg={:.2} ms/token rss_mb={:.1} swap_bytes={}",
            best_ms, avg_ms, rss, swp
        );
        assert_eq!(swp, 0, "swap_bytes must be 0");
        assert!(best_ms < 25.0, "Quest 1M 6-layer decode too slow: {:.2} ms", best_ms);
    }

}
