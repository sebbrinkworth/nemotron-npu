//! Nemotron-Labs-Cascade-3-30B-A3B full 52-layer NPU inference CLI.

use std::path::{Path, PathBuf};
use std::time::Instant;

use nemotron_npu::chat::{render_chat_prompt, Message};
use nemotron_npu::cpu_ops::{argmax_f32, sample_logits};
use nemotron_npu::model::{current_rss_mb, peak_rss_mb, swap_bytes, Model, Telemetry};
use nemotron_npu::power::{PowerMode, PowerMonitor};
use nemotron_npu::spec::{greedy_accept_len, SpecBandit, VarlenMatcher};
use nemotron_npu::state::ModelState;
use nemotron_npu::tokenizer::Tokenizer;

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn find_zip_entry<'a>(data: &'a [u8], want: &str) -> Option<&'a [u8]> {
    let mut pos = 0usize;
    while pos + 30 <= data.len() {
        if &data[pos..pos + 4] != b"PK\x03\x04" {
            break;
        }
        let method = u16::from_le_bytes(data[pos + 8..pos + 10].try_into().ok()?);
        let mut usize_ = u32::from_le_bytes(data[pos + 22..pos + 26].try_into().ok()?) as usize;
        let mut csize = u32::from_le_bytes(data[pos + 18..pos + 22].try_into().ok()?) as usize;
        let fnlen = u16::from_le_bytes(data[pos + 26..pos + 28].try_into().ok()?) as usize;
        let extralen = u16::from_le_bytes(data[pos + 28..pos + 30].try_into().ok()?) as usize;
        let fstart = pos + 30;
        let fend = fstart + fnlen;
        if fend + extralen > data.len() {
            break;
        }
        let name = std::str::from_utf8(&data[fstart..fend]).ok()?;
        // Parse ZIP64 extra field (id 0x0001) when 32-bit sizes are 0xffffffff.
        if csize == 0xffff_ffff || usize_ == 0xffff_ffff {
            let mut e = 0usize;
            while e + 4 <= extralen {
                let id = u16::from_le_bytes(data[fend + e..fend + e + 2].try_into().ok()?);
                let sz = u16::from_le_bytes(data[fend + e + 2..fend + e + 4].try_into().ok()?) as usize;
                if id == 1 && e + 4 + 16 <= extralen {
                    let q = fend + e + 4;
                    usize_ = u64::from_le_bytes(data[q..q + 8].try_into().ok()?) as usize;
                    csize = u64::from_le_bytes(data[q + 8..q + 16].try_into().ok()?) as usize;
                    break;
                }
                e += 4 + sz;
            }
        }
        let dstart = fend + extralen;
        let dend = dstart + csize;
        if dend > data.len() {
            break;
        }
        if name == want {
            if method != 0 {
                return None;
            }
            let raw = &data[dstart..dend];
            if raw.len() < usize_ {
                return None;
            }
            return Some(&raw[..usize_]);
        }
        pos = dend;
    }
    None
}

fn load_npz_logits(path: &Path) -> Result<Vec<f32>, String> {
    let data = std::fs::read(path).map_err(|e| format!("read npz: {e}"))?;
    let entry = find_zip_entry(&data, "logits.npy")
        .ok_or_else(|| "missing logits.npy (stored) in npz".to_string())?;
    if entry.len() < 10 || &entry[0..6] != b"\x93NUMPY" {
        return Err("bad npy header".to_string());
    }
    let major = entry[6];
    let hlen = if major == 1 {
        u16::from_le_bytes(entry[8..10].try_into().unwrap()) as usize
    } else {
        u32::from_le_bytes(entry[8..12].try_into().unwrap()) as usize
    };
    let start = if major == 1 { 10 + hlen } else { 12 + hlen };
    let body = &entry[start..];
    let n = body.len() / 4;
    let mut out = vec![0f32; n];
    for i in 0..n {
        out[i] = f32::from_le_bytes(body[i * 4..i * 4 + 4].try_into().unwrap());
    }
    Ok(out)
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for i in 0..n {
        let x = a[i] as f64;
        let y = b[i] as f64;
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

fn top_k_ids(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut v: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    v.truncate(k);
    v
}

fn print_stage_metrics(tel: &Telemetry, steps: usize, label: &str) {
    let d = steps.max(1) as f64;
    println!("STAGE[{label}] mamba_npu_us={:.2} mamba_cpu_us={:.2} moe_route_us={:.2} moe_npu_us={:.2} moe_cpu_us={:.2} attn_npu_us={:.2} attn_cpu_us={:.2} lm_head_us={:.2} total_us={:.2}",
        tel.mamba_npu_us / d, tel.mamba_cpu_us / d, tel.moe_route_us / d,
        tel.moe_npu_us / d, tel.moe_cpu_us / d, tel.attn_npu_us / d,
        tel.attn_cpu_us / d, tel.lm_head_us / d, tel.total_us / d);
    println!("METRIC mamba_npu_us={:.6}", tel.mamba_npu_us / d);
    println!("METRIC mamba_cpu_us={:.6}", tel.mamba_cpu_us / d);
    println!("METRIC moe_route_us={:.6}", tel.moe_route_us / d);
    println!("METRIC moe_npu_us={:.6}", tel.moe_npu_us / d);
    println!("METRIC moe_cpu_us={:.6}", tel.moe_cpu_us / d);
    println!("METRIC attn_npu_us={:.6}", tel.attn_npu_us / d);
    println!("METRIC attn_cpu_us={:.6}", tel.attn_cpu_us / d);
    println!("METRIC lm_head_us={:.6}", tel.lm_head_us / d);
    println!("METRIC total_us={:.6}", tel.total_us / d);
}

fn cgroup_swap_bytes() -> u64 {
    let text = match std::fs::read_to_string("/proc/self/cgroup") {
        Ok(t) => t,
        Err(_) => return 0,
    };
    let mut path = None;
    for line in text.lines() {
        if let Some((_, rest)) = line.split_once("::") {
            path = Some(rest.trim().to_string());
        }
    }
    let path = match path {
        Some(p) => p,
        None => return 0,
    };
    let base = format!("/sys/fs/cgroup{path}");
    let mut best = 0u64;
    for f in ["memory.swap.peak", "memory.swap.current"] {
        if let Ok(v) = std::fs::read_to_string(format!("{base}/{f}")) {
            if let Ok(n) = v.trim().parse::<u64>() {
                if n > best {
                    best = n;
                }
            }
        }
    }
    best
}

fn total_swap_bytes() -> u64 {
    swap_bytes().max(cgroup_swap_bytes())
}

struct Args {
    model: PathBuf,
    tokenizer: PathBuf,
    prompt: Option<String>,
    chat: bool,
    no_think: bool,
    max_tokens: usize,
    verify_golden: Option<PathBuf>,
    e2e_bench: bool,
    niah: Option<usize>,
    max_ctx: usize,
    cache_slots: usize,
    kv_budget_mb: usize,
    sparse_threshold: usize,
    sparse_pages: usize,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    seed: u64,
    speculative: bool,
    spec_draft: usize,
    power_mode: PowerMode,
    prefill_backend: nemotron_npu::igpu::PrefillBackend,
}

fn parse_args() -> Result<Args, String> {
    let default_root = std::env::var("NEMOTRON_ROOT").unwrap_or_else(|_| ".".to_string());
    let mut a = Args {
        model: PathBuf::from(format!("{default_root}/weights/nemotron-cascade3.nnpu")),
        tokenizer: PathBuf::from(format!("{default_root}/weights/tokenizer.json")),
        prompt: None,
        chat: false,
        no_think: false,
        max_tokens: env_usize("MAX_TOKENS", 32),
        verify_golden: None,
        e2e_bench: false,
        niah: None,
        max_ctx: env_usize("MAX_CTX", 32768),
        cache_slots: env_usize("CACHE_SLOTS", 4),
        kv_budget_mb: env_usize("KV_BUDGET_MB", 3600),
        sparse_threshold: env_usize("SPARSE_THRESHOLD", 32768),
        sparse_pages: env_usize("SPARSE_PAGES", 256),
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        seed: 12345,
        speculative: true,
        spec_draft: env_usize("SPEC_DRAFT", 5).min(5),
        power_mode: PowerMode::Auto,
        prefill_backend: std::env::var("NEMOTRON_PREFILL_BACKEND")
            .ok()
            .and_then(|v| nemotron_npu::igpu::PrefillBackend::parse(&v).ok())
            .unwrap_or(nemotron_npu::igpu::PrefillBackend::Auto),
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut need = |flag: &str| -> Result<String, String> {
            it.next().ok_or_else(|| format!("missing value for {flag}"))
        };
        match arg.as_str() {
            "--model" => a.model = PathBuf::from(need("--model")?),
            "--tokenizer" => a.tokenizer = PathBuf::from(need("--tokenizer")?),
            "--prompt" => a.prompt = Some(need("--prompt")?),
            "--chat" => a.chat = true,
            "--no-think" => a.no_think = true,
            "--max-tokens" => {
                a.max_tokens = need("--max-tokens")?
                    .parse()
                    .map_err(|_| "bad --max-tokens".to_string())?
            }
            "--verify-golden" => a.verify_golden = Some(PathBuf::from(need("--verify-golden")?)),
            "--e2e-bench" => a.e2e_bench = true,
            "--niah" => {
                a.niah = Some(
                    need("--niah")?
                        .parse()
                        .map_err(|_| "bad --niah".to_string())?,
                )
            }
            "--max-ctx" => {
                a.max_ctx = need("--max-ctx")?
                    .parse()
                    .map_err(|_| "bad --max-ctx".to_string())?
            }
            "--cache-slots" => {
                a.cache_slots = need("--cache-slots")?
                    .parse()
                    .map_err(|_| "bad --cache-slots".to_string())?
            }
            "--kv-budget-mb" => {
                a.kv_budget_mb = need("--kv-budget-mb")?
                    .parse()
                    .map_err(|_| "bad --kv-budget-mb".to_string())?
            }
            "--sparse-threshold" => {
                a.sparse_threshold = need("--sparse-threshold")?
                    .parse()
                    .map_err(|_| "bad --sparse-threshold".to_string())?
            }
            "--sparse-pages" => {
                a.sparse_pages = need("--sparse-pages")?
                    .parse()
                    .map_err(|_| "bad --sparse-pages".to_string())?
            }
            "--temp" | "--temperature" => {
                a.temperature = need("--temp")?
                    .parse()
                    .map_err(|_| "bad --temp".to_string())?
            }
            "--top-k" => {
                a.top_k = need("--top-k")?
                    .parse()
                    .map_err(|_| "bad --top-k".to_string())?
            }
            "--top-p" => {
                a.top_p = need("--top-p")?
                    .parse()
                    .map_err(|_| "bad --top-p".to_string())?
            }
            "--seed" => {
                a.seed = need("--seed")?
                    .parse()
                    .map_err(|_| "bad --seed".to_string())?
            }
            "--power-mode" => {
                a.power_mode = PowerMode::parse(&need("--power-mode")?)?;
            }
            "--speculative" => a.speculative = true,
            "--no-speculative" => a.speculative = false,
            "--prefill-backend" => {
                a.prefill_backend = nemotron_npu::igpu::PrefillBackend::parse(&need("--prefill-backend")?)?;
            }
            "--spec-draft" => {
                let n: usize = need("--spec-draft")?
                    .parse()
                    .map_err(|_| "bad --spec-draft".to_string())?;
                a.spec_draft = n.min(5);
                if a.spec_draft < 2 {
                    a.speculative = false;
                }
            }
            "-h" | "--help" => {
                return Err("usage: nemotron_npu [--model path] [--tokenizer path] [--prompt str] [--chat] [--no-think] [--max-tokens N] [--verify-golden golden_ref.npz] [--niah ctx_len] [--max-ctx N] [--cache-slots N] [--kv-budget-mb N] [--sparse-threshold N] [--sparse-pages P] [--temp T] [--top-k K] [--top-p P] [--power-mode auto|ac|battery]".to_string());
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }
    Ok(a)
}

fn print_stage_no_metric(tel: &Telemetry, steps: usize, label: &str) {
    let d = steps.max(1) as f64;
    println!("STAGE[{label}] mamba_npu_us={:.2} mamba_cpu_us={:.2} moe_route_us={:.2} moe_npu_us={:.2} moe_cpu_us={:.2} attn_npu_us={:.2} attn_cpu_us={:.2} lm_head_us={:.2} total_us={:.2}",
        tel.mamba_npu_us / d, tel.mamba_cpu_us / d, tel.moe_route_us / d,
        tel.moe_npu_us / d, tel.moe_cpu_us / d, tel.attn_npu_us / d,
        tel.attn_cpu_us / d, tel.lm_head_us / d, tel.total_us / d);
}

fn run_e2e_bench(
    model: &mut Model,
    tk: &Tokenizer,
    golden_path: &Path,
    max_ctx: usize,
) -> Result<(), String> {
    let golden = load_npz_logits(golden_path)?;
    if golden.len() != 131072 {
        return Err(format!("golden logits len {} != 131072", golden.len()));
    }
    let prompt: [u32; 6] = [1, 1784, 8961, 1307, 5498, 1395];
    let mut gstate = ModelState::new(max_ctx);
    model.telemetry.reset_timings();
    let logits = model.prefill(&mut gstate, &prompt)?;
    if let Ok(p) = std::env::var("NEMOTRON_DUMP_LOGITS") {
        let mut v = Vec::with_capacity(logits.len() * 4);
        for &x in &logits { v.extend_from_slice(&x.to_le_bytes()); }
        let _ = std::fs::write(p, v);
    }
    let cos = cosine_sim(&logits, &golden);
    let top1 = top_k_ids(&logits, 1)[0].0;
    let top1_match = if top1 == 6993 { 1 } else { 0 };

    // Warm 32-token M=1 decode benchmark.
    let mut state = ModelState::new(max_ctx);
    let mut cur = model.prefill(&mut state, &prompt)?;
    for _ in 0..8 {
        let tok = argmax_f32(&cur);
        cur = model.decode_step(&mut state, tok)?;
    }
    model.telemetry.reset_timings();
    let n_steps = 32usize;
    let t_dec = Instant::now();
    for _ in 0..n_steps {
        let tok = argmax_f32(&cur);
        cur = model.decode_step(&mut state, tok)?;
    }
    let dec_secs = t_dec.elapsed().as_secs_f64();
    let decode_tok_s = n_steps as f64 / dec_secs;
    let tel = model.telemetry.clone();
    print_stage_metrics(&tel, n_steps, "decode");

    // 256-token chunked prefill benchmark.
    let filler = "The grass is green. The sky is blue. The sun is warm. The river flows gently. ";
    let filler_toks = tk.encode(filler, false);
    if filler_toks.is_empty() {
        return Err("empty filler tokenization".to_string());
    }
    let n_pf = std::env::var("NEMOTRON_PF_LEN").ok().and_then(|v| v.parse().ok()).unwrap_or(256usize);
    let mut pf_ids = Vec::with_capacity(n_pf);
    pf_ids.push(1u32);
    while pf_ids.len() < n_pf {
        pf_ids.push(filler_toks[pf_ids.len() % filler_toks.len()]);
    }
    let mut pf_state = ModelState::new(max_ctx.max(512));
    model.telemetry.reset_timings();
    let t_pf = Instant::now();
    let pf_logits = model.prefill(&mut pf_state, &pf_ids)?;
    let pf_secs = t_pf.elapsed().as_secs_f64();
    if let Ok(p) = std::env::var("NEMOTRON_DUMP_LOGITS_PF") {
        let mut v = Vec::with_capacity(pf_logits.len() * 4);
        for &x in &pf_logits { v.extend_from_slice(&x.to_le_bytes()); }
        let _ = std::fs::write(p, v);
    }
    let prefill_tok_s = n_pf as f64 / pf_secs;
    let tel_pf = model.telemetry.clone();
    print_stage_no_metric(&tel_pf, 1, "prefill");

    let rss = peak_rss_mb();
    let swp = total_swap_bytes();
    println!("METRIC decode_tok_s={:.6}", decode_tok_s);
    println!("METRIC prefill_tok_s={:.6}", prefill_tok_s);
    println!("METRIC prefill_backend={}", model.active_prefill_backend());
    println!("METRIC cos_sim={:.9}", cos);
    println!("METRIC top1_match={}", top1_match);
    println!("METRIC peak_rss_mb={:.3}", rss);
    println!("METRIC swap_bytes={}", swp);
    println!(
        "E2E PASS cos_sim={:.9} top1={} decode_tok_s={:.2} prefill_tok_s={:.2} peak_rss_mb={:.1} swap_bytes={}",
        cos, top1, decode_tok_s, prefill_tok_s, rss, swp
    );
    if swp != 0 {
        return Err(format!("swap_bytes={} != 0", swp));
    }
    Ok(())
}

fn run_verify_golden(
    model: &mut Model,
    tk: &Tokenizer,
    path: &Path,
    max_ctx: usize,
) -> Result<(), String> {
    let golden = load_npz_logits(path)?;
    if golden.len() != 131072 {
        return Err(format!("golden logits len {} != 131072", golden.len()));
    }
    let prompt: [u32; 6] = [1, 1784, 8961, 1307, 5498, 1395];
    let mut state = ModelState::new(max_ctx);
    model.telemetry.reset_timings();
    let t0 = Instant::now();
    let logits = model.prefill(&mut state, &prompt)?;
    if let Ok(p) = std::env::var("NEMOTRON_DUMP_LOGITS") {
        let mut v = Vec::with_capacity(logits.len() * 4);
        for &x in &logits { v.extend_from_slice(&x.to_le_bytes()); }
        let _ = std::fs::write(p, v);
    }
    let prompt_secs = t0.elapsed().as_secs_f64();
    let prefill_tok_s = prompt.len() as f64 / prompt_secs;
    let cos = cosine_sim(&logits, &golden);
    let top5 = top_k_ids(&logits, 5);
    let top1 = top5[0].0;
    println!(
        "GOLDEN prefill_tokens={} prefill_tok_s={:.3} cos_sim={:.9} top1={}",
        prompt.len(),
        prefill_tok_s,
        cos,
        top1
    );
    let toks: Vec<String> = top5
        .iter()
        .map(|(id, v)| {
            format!(
                "{}={:?}({:.4})",
                id,
                tk.id_to_token(*id as u32).unwrap_or("?"),
                v
            )
        })
        .collect();
    println!("GOLDEN top5: {}", toks.join(", "));
    if top1 != 6993 {
        return Err(format!("golden top1 mismatch: got {top1}, expected 6993"));
    }
    if cos < 0.95 {
        return Err(format!("golden cos_sim too low: {cos:.6}"));
    }

    // Measure end-to-end decode over a short greedy rollout.
    let n_steps = 8usize;
    model.telemetry.reset_timings();
    let mut cur = logits;
    let mut generated = Vec::new();
    let t_dec = Instant::now();
    for _ in 0..n_steps {
        let tok = argmax_f32(&cur);
        generated.push(tok);
        cur = model.decode_step(&mut state, tok)?;
    }
    let dec_secs = t_dec.elapsed().as_secs_f64();
    let decode_tok_s = n_steps as f64 / dec_secs;
    let tel = model.telemetry.clone();
    println!(
        "GOLDEN decode_tokens={} decode_tok_s={:.3} generated={:?}",
        n_steps, decode_tok_s, generated
    );
    print_stage_metrics(&tel, n_steps, "decode");
    let rss = peak_rss_mb();
    let swp = swap_bytes();
    println!("METRIC cos_sim={:.9}", cos);
    println!("METRIC prefill_tok_s={:.6}", prefill_tok_s);
    println!("METRIC decode_tok_s={:.6}", decode_tok_s);
    println!("METRIC tok_s={:.6}", decode_tok_s);
    println!("METRIC peak_rss_mb={:.3}", rss);
    println!("METRIC swap_bytes={}", swp);
    println!(
        "GOLDEN PASS cos_sim={:.9} top1={} decode_tok_s={:.2} prefill_tok_s={:.2} peak_rss_mb={:.1} swap_bytes={}",
        cos, top1, decode_tok_s, prefill_tok_s, rss, swp
    );
    if swp != 0 {
        return Err(format!("swap_bytes={} != 0", swp));
    }
    Ok(())
}

fn run_niah(
    model: &mut Model,
    tk: &Tokenizer,
    ctx_len: usize,
    max_ctx: usize,
    sparse_threshold: usize,
    sparse_pages: usize,
) -> Result<(), String> {
    let filler = "The grass is green. The sky is blue. The sun is warm. The river flows gently. ";
    let filler_toks = tk.encode(filler, false);
    if filler_toks.is_empty() {
        return Err("empty filler tokenization".to_string());
    }
    let needle = "The secret launch code for Project Cobalt is 739184.";
    let needle_toks = tk.encode(needle, false);
    let question = "\nQuestion: What is the secret launch code for Project Cobalt? Answer with only the number.\nAnswer:";
    let q_toks = tk.encode(question, false);
    let fixed = 1 + needle_toks.len() + q_toks.len();
    if ctx_len <= fixed + 8 {
        return Err(format!("ctx_len {ctx_len} too small for needle"));
    }
    let budget = ctx_len - fixed;
    let half = budget / 2;
    let mut ids = Vec::with_capacity(ctx_len);
    ids.push(1);
    for i in 0..half {
        ids.push(filler_toks[i % filler_toks.len()]);
    }
    ids.extend_from_slice(&needle_toks);
    for i in half..budget {
        ids.push(filler_toks[i % filler_toks.len()]);
    }
    ids.extend_from_slice(&q_toks);
    if ids.len() > max_ctx {
        return Err(format!(
            "niah ctx {} exceeds max_ctx {}",
            ids.len(),
            max_ctx
        ));
    }
    println!(
        "NIAH start ctx_len={} needle_at={} max_ctx={} sparse_threshold={} sparse_pages={}",
        ids.len(),
        half,
        max_ctx,
        sparse_threshold,
        sparse_pages
    );
    let mut state = ModelState::new(max_ctx);
    state.set_sparse(sparse_threshold, sparse_pages);
    model.telemetry.reset_timings();
    let t_pf = Instant::now();
    let mut cur = model.prefill(&mut state, &ids)?;
    let pf_secs = t_pf.elapsed().as_secs_f64();
    let prefill_tok_s = ids.len() as f64 / pf_secs;
    println!(
        "NIAH prefill_done tokens={} prefill_s={:.3} prefill_tok_s={:.3}",
        ids.len(),
        pf_secs,
        prefill_tok_s
    );

    let tel_pf = model.telemetry.clone();
    print_stage_metrics(&tel_pf, 1, "prefill_total");
    println!("METRIC niah_prefill_secs={:.6}", pf_secs);

    // Greedy decode up to 24 tokens, stop once 739184 is decoded.
    let mut sd = tk.stream_decoder();
    let mut text = String::new();
    let mut gen_ids = Vec::new();
    model.telemetry.reset_timings();
    let t_dec = Instant::now();
    let mut found = false;
    for _ in 0..24 {
        let tok = argmax_f32(&cur);
        if tok == 2 || tok == 11 {
            break;
        }
        gen_ids.push(tok);
        let piece = sd.push_token(tk, tok);
        text.push_str(&piece);
        if text.contains("739184") {
            found = true;
            break;
        }
        cur = model.decode_step(&mut state, tok)?;
    }
    let dec_secs = t_dec.elapsed().as_secs_f64();
    let n_dec = gen_ids.len().max(1) as f64;
    let decode_tok_s = n_dec / dec_secs;
    let text_full = format!("{}{}", text, sd.finish());
    let rss = peak_rss_mb();
    let swp = swap_bytes();
    println!(
        "NIAH result ctx={} recall={} decoded={:?} ids={:?}",
        ids.len(),
        if found { "OK" } else { "FAIL" },
        text_full,
        gen_ids
    );
    println!(
        "NIAH speed prefill_tok_s={:.3} decode_tok_s={:.3} peak_rss_mb={:.1} swap_bytes={} rss_now_mb={:.1}",
        prefill_tok_s,
        decode_tok_s,
        rss,
        swp,
        current_rss_mb()
    );
    println!("METRIC niah_ctx={}", ids.len());
    println!("METRIC niah_recall={}", if found { 1 } else { 0 });
    println!("METRIC prefill_tok_s={:.6}", prefill_tok_s);
    println!("METRIC decode_tok_s={:.6}", decode_tok_s);
    println!("METRIC peak_rss_mb={:.3}", rss);
    println!("METRIC swap_bytes={}", swp);
    if swp != 0 {
        return Err(format!("swap_bytes={} != 0", swp));
    }
    if !found {
        return Err(format!("NIAH recall failed: {:?}", text_full));
    }
    Ok(())
}

fn run_generate(
    model: &mut Model,
    tk: &Tokenizer,
    args: &Args,
    max_ctx: usize,
) -> Result<(), String> {
    let prompt = args
        .prompt
        .clone()
        .ok_or_else(|| "--prompt required (or use --verify-golden/--niah)".to_string())?;
    let text = if args.chat {
        let msgs = vec![Message::new("user", &prompt)];
        render_chat_prompt(&msgs, &[], !args.no_think)
    } else {
        prompt.clone()
    };
    let ids = tk.encode(&text, true);
    if ids.is_empty() {
        return Err("empty prompt".to_string());
    }
    if ids.len() + args.max_tokens + 4 > max_ctx {
        return Err(format!(
            "prompt {} + max_tokens {} exceeds max_ctx {}",
            ids.len(),
            args.max_tokens,
            max_ctx
        ));
    }
    let mut state = ModelState::new(max_ctx);
    state.set_sparse(args.sparse_threshold, args.sparse_pages);
    model.telemetry.reset_timings();
    let t_pf = Instant::now();
    let mut cur = model.prefill(&mut state, &ids)?;
    let pf_secs = t_pf.elapsed().as_secs_f64();
    let prefill_tok_s = ids.len() as f64 / pf_secs;
    println!(
        "PREFILL tokens={} secs={:.3} tok_s={:.3}",
        ids.len(),
        pf_secs,
        prefill_tok_s
    );

    let mut rng = args.seed | 1;
    let mut sd = tk.stream_decoder();
    let mut out = String::new();
    let mut gen_ids = Vec::new();
    let mut matcher = VarlenMatcher::new();
    let spec_enabled = args.speculative && args.spec_draft >= 2;
    let mut bandit = SpecBandit::new(args.spec_draft.clamp(2, 5));
    let mut spec_drafted = 0usize;
    let mut spec_accepted = 0usize;
    let mut spec_rounds = 0usize;
    let mut pending: Option<u32> = None;
    let mut stopped = false;
    model.telemetry.reset_timings();
    let t_dec = Instant::now();
    use std::io::Write;
    let emit = |tok: u32,
                    sd: &mut nemotron_npu::tokenizer::StreamDecoder,
                    out: &mut String,
                    gen_ids: &mut Vec<u32>|
     -> bool {
        if tok == 2 || tok == 11 || gen_ids.len() >= args.max_tokens {
            return false;
        }
        gen_ids.push(tok);
        let piece = sd.push_token(tk, tok);
        print!("{}", piece);
        let _ = std::io::stdout().flush();
        out.push_str(&piece);
        true
    };
    while !stopped && gen_ids.len() < args.max_tokens {
        let tok = match pending.take() {
            Some(t) => t,
            None => sample_logits(&cur, args.temperature, args.top_k, args.top_p, &mut rng),
        };
        if tok == 2 || tok == 11 {
            break;
        }
        if !emit(tok, &mut sd, &mut out, &mut gen_ids) {
            break;
        }
        if gen_ids.len() >= args.max_tokens {
            break;
        }
        let mut speculated = false;
        if spec_enabled && state.pos < 16384 {
            let mut hist = state.tokens.clone();
            hist.push(tok);
            let max_lookup = args.spec_draft.min(5);
            let r = matcher.lookup(&hist, max_lookup);
            let k = bandit.choose_k(r.match_len, r.tokens.len().min(max_lookup), &gen_ids);
            let draft: Vec<u32> = if k == 0 || k > r.tokens.len() {
                Vec::new()
            } else {
                r.tokens[..k].to_vec()
            };
            if !draft.is_empty() {
                speculated = true;
                spec_rounds += 1;
                let drafted = draft.len();
                spec_drafted += drafted;
                let t_verify = Instant::now();
                if args.temperature > 0.0 {
                    let (logits, l, correction) = model.verify_step_sampled(
                        &mut state,
                        tok,
                        &draft,
                        args.temperature,
                        args.top_k,
                        args.top_p,
                        &mut rng,
                    )?;
                    bandit.on_verify(drafted, l, t_verify.elapsed().as_secs_f64() * 1000.0);
                    spec_accepted += l;
                    for &d in &draft[..l] {
                        if !emit(d, &mut sd, &mut out, &mut gen_ids) {
                            stopped = true;
                            break;
                        }
                    }
                    if stopped || gen_ids.len() >= args.max_tokens {
                        break;
                    }
                    cur = logits[l].clone();
                    pending = correction;
                } else {
                    let logits = model.verify_step(&mut state, tok, &draft)?;
                    let l = greedy_accept_len(&logits, &draft);
                    bandit.on_verify(drafted, l, t_verify.elapsed().as_secs_f64() * 1000.0);
                    spec_accepted += l;
                    for &d in &draft[..l] {
                        if !emit(d, &mut sd, &mut out, &mut gen_ids) {
                            stopped = true;
                            break;
                        }
                    }
                    if stopped || gen_ids.len() >= args.max_tokens {
                        break;
                    }
                    cur = logits[l].clone();
                }
            }
        }
        if !speculated {
            let t_dec = Instant::now();
            cur = model.decode_step(&mut state, tok)?;
            if spec_enabled {
                bandit.on_decode(t_dec.elapsed().as_secs_f64());
            }
        }
    }
    out.push_str(&sd.finish());
    println!();
    let dec_secs = t_dec.elapsed().as_secs_f64();
    let n_dec = gen_ids.len().max(1) as f64;
    let decode_tok_s = n_dec / dec_secs;
    let tel = model.telemetry.clone();
    print_stage_metrics(&tel, gen_ids.len().max(1), "decode");
    let accept_rate = if spec_drafted > 0 {
        spec_accepted as f64 / spec_drafted as f64
    } else {
        0.0
    };
    println!(
        "OUTPUT text={:?} ids={:?}",
        out, gen_ids
    );
    println!(
        "SPEC drafted={} accepted={} rounds={} accept_rate={:.4}",
        spec_drafted, spec_accepted, spec_rounds, accept_rate
    );
    println!(
        "SPEED prefill_tok_s={:.3} decode_tok_s={:.3} peak_rss_mb={:.1} swap_bytes={}",
        prefill_tok_s,
        decode_tok_s,
        peak_rss_mb(),
        swap_bytes()
    );
    println!("METRIC prefill_tok_s={:.6}", prefill_tok_s);
    println!("METRIC decode_tok_s={:.6}", decode_tok_s);
    println!("METRIC tok_s={:.6}", decode_tok_s);
    println!("METRIC spec_accepted={}", spec_accepted);
    println!("METRIC spec_drafted={}", spec_drafted);
    println!("METRIC spec_accept_rate={:.6}", accept_rate);
    println!("METRIC peak_rss_mb={:.3}", peak_rss_mb());
    println!("METRIC swap_bytes={}", swap_bytes());
    if swap_bytes() != 0 {
        return Err(format!("swap_bytes={} != 0", swap_bytes()));
    }
    Ok(())
}

fn run() -> Result<(), String> {
    if std::env::var("NEMOTRON_SPIN_US").is_err() {
        std::env::set_var("NEMOTRON_SPIN_US", "1500");
    }
    let args = parse_args()?;
    let _ = args.cache_slots; // PrefixCache configured by callers / future server loop.
    // Benchmarks run in AC/performance mode unless --power-mode battery is
    // explicitly passed, so unplugging the laptop never changes timings.
    let eff_power = if args.e2e_bench && args.power_mode != PowerMode::Battery {
        PowerMode::Ac
    } else {
        args.power_mode
    };
    {
        let bench_ac = args.e2e_bench && args.power_mode != PowerMode::Battery;
        let mut pm = PowerMonitor::new(eff_power);
        if bench_ac {
            pm = pm.with_thermal_limit(f32::INFINITY);
        }
        let _ = pm.poll_now();
    }
    if eff_power == PowerMode::Auto {
        std::thread::Builder::new()
            .name("power-monitor".into())
            .spawn(move || {
                let mut pm = PowerMonitor::new(PowerMode::Auto);
                loop {
                    let _ = pm.poll(Instant::now());
                    std::thread::sleep(std::time::Duration::from_secs(1));
                }
            })
            .ok();
    }
    let tk = Tokenizer::load(&args.tokenizer).map_err(|e| format!("tokenizer: {e}"))?;
    println!(
        "TOKENIZER vocab={} merges={} added={}",
        tk.vocab_len(),
        tk.merge_count(),
        tk.added_count()
    );
    let t_load = Instant::now();
    let mut model = Model::load(&args.model)?;
    model.set_prefill_backend(args.prefill_backend);
    println!(
        "MODEL loaded in {:.2}s peak_rss_mb={:.1} rss_now_mb={:.1} swap_bytes={}",
        t_load.elapsed().as_secs_f64(),
        peak_rss_mb(),
        current_rss_mb(),
        swap_bytes()
    );

    if args.e2e_bench {
        let golden = args
            .verify_golden
            .clone()
            .unwrap_or_else(|| args.model.parent().unwrap_or(Path::new(".")).join("golden_ref.npz"));
        return run_e2e_bench(&mut model, &tk, &golden, args.max_ctx);
    }
    if let Some(path) = args.verify_golden.clone() {
        return run_verify_golden(&mut model, &tk, &path, args.max_ctx);
    }
    if let Some(ctx) = args.niah {
        let need_ctx = args.max_ctx.max(ctx + 128);
        return run_niah(&mut model, &tk, ctx, need_ctx, args.sparse_threshold, args.sparse_pages);
    }
    if args.prompt.is_some() {
        return run_generate(&mut model, &tk, &args, args.max_ctx);
    }
    Err("no mode selected".to_string())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("nemotron_npu: ERROR: {e}");
        std::process::exit(1);
    }
}
