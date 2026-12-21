//! `llm.asm`-style live terminal HUD for Nemotron-NPU (`npu-top`).
//! Pure stdout ANSI/UTF-8 rendering with zero external crates.

use std::collections::VecDeque;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::json::parse;
use crate::server::MetricsSnapshot;

const SPARK: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

pub const HUD_DEFAULT_WIDTH: usize = 104;

#[derive(Clone, Debug, Default)]
pub struct HudHistory {
    pub decode: VecDeque<f64>,
    pub prefill: VecDeque<f64>,
    pub ddr: VecDeque<f64>,
    pub rss: VecDeque<f64>,
}

impl HudHistory {
    pub fn push(&mut self, s: &MetricsSnapshot, cap: usize) {
        let cap = cap.max(8);
        let push = |q: &mut VecDeque<f64>, v: f64, cap: usize| {
            q.push_back(v);
            while q.len() > cap {
                q.pop_front();
            }
        };
        push(&mut self.decode, s.decode_tok_s, cap);
        push(&mut self.prefill, s.prefill_tok_s, cap);
        push(&mut self.ddr, s.effective_gb_s, cap);
        push(&mut self.rss, s.rss_mb / 1024.0, cap);
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn paint(s: &str, code: &str, color: bool) -> String {
    if color {
        format!("\x1b[{}m{}\x1b[0m", code, s)
    } else {
        s.to_string()
    }
}

fn truncate_chars(s: &str, max: usize) -> String {
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i >= max {
            break;
        }
        out.push(c);
    }
    out
}

fn pad_right(s: &str, width: usize) -> String {
    let n = s.chars().count();
    if n >= width {
        truncate_chars(s, width)
    } else {
        let mut out = s.to_string();
        for _ in n..width {
            out.push(' ');
        }
        out
    }
}

fn fmt_uptime(secs: f64) -> String {
    let s = secs.max(0.0) as u64;
    format!("{:02}:{:02}:{:02}", s / 3600, (s / 60) % 60, s % 60)
}

fn fmt_swap(bytes: u64) -> String {
    if bytes == 0 {
        "0 B".to_string()
    } else if bytes >= 1024 * 1024 * 1024 {
        format!("{:.2} GiB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
    } else if bytes >= 1024 * 1024 {
        format!("{:.1} MiB", bytes as f64 / (1024.0 * 1024.0))
    } else if bytes >= 1024 {
        format!("{:.1} KiB", bytes as f64 / 1024.0)
    } else {
        format!("{} B", bytes)
    }
}

fn gauge(value: f64, max: f64, width: usize) -> String {
    let w = width.max(4);
    let frac = if max > 0.0 {
        (value / max).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let filled = (frac * w as f64).round() as usize;
    let filled = filled.min(w);
    let mut s = String::new();
    for _ in 0..filled {
        s.push('█');
    }
    for _ in filled..w {
        s.push('░');
    }
    s
}

fn sparkline(vals: &[f64], width: usize) -> String {
    let w = width.max(1);
    let mut v: Vec<f64> = if vals.is_empty() { vec![0.0] } else { vals.to_vec() };
    if v.len() < w {
        // Pad left with the first value so the latest sample is right-aligned.
        let first = v[0];
        let mut padded = vec![first; w - v.len()];
        padded.extend_from_slice(&v);
        v = padded;
    } else if v.len() > w {
        v = v[v.len() - w..].to_vec();
    }
    let min = v.iter().cloned().fold(f64::INFINITY, f64::min);
    let max = v.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let span = max - min;
    let mut out = String::new();
    for &x in &v {
        let idx = if span <= 1e-9 {
            if x > 0.0 { 4 } else { 0 }
        } else {
            (((x - min) / span) * 7.0).round().clamp(0.0, 7.0) as usize
        };
        out.push(SPARK[idx]);
    }
    out
}

fn spark_single(value: f64, scale: f64) -> String {
    let v = if scale > 0.0 {
        (value / scale).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let idx = (v * 7.0).round() as usize;
    SPARK[idx.min(7)].to_string()
}

fn progress_bar(done: usize, total: usize, width: usize) -> String {
    let w = width.max(4);
    if total == 0 {
        return "░".repeat(w);
    }
    let frac = (done as f64 / total as f64).clamp(0.0, 1.0);
    let filled = (frac * w as f64).round() as usize;
    let mut s = String::new();
    for _ in 0..filled.min(w) {
        s.push('█');
    }
    for _ in filled.min(w)..w {
        s.push('░');
    }
    s
}

/// Render one complete HUD frame from a metrics snapshot.
pub fn render_hud(snapshot: &MetricsSnapshot, history: &HudHistory, width: usize, color: bool) -> String {
    let width = width.clamp(80, 110);
    let inner = width - 4; // "│ " + text + " │"
    let mut lines: Vec<(String, Option<&'static str>)> = Vec::new();

    let phase = snapshot.phase.to_ascii_lowercase();
    let phase_upper = match phase.as_str() {
        "prefill" => "PREFILL",
        "decode" => "DECODE",
        _ => "IDLE",
    };
    let swap_txt = fmt_swap(snapshot.swap_bytes);
    let swap_tag = if snapshot.swap_bytes == 0 {
        format!("{} SWAP", swap_txt)
    } else {
        format!("{} SWAP!", swap_txt)
    };
    let backend_label = match snapshot.prefill_backend.as_str() {
        "igpu" => "iGPU",
        _ => "NPU 4",
    };
    lines.push((
        format!(
            "NEMOTRON-NPU · Cascade-3-30B-A3B · Lunar Lake NPU 4 (/dev/accel/accel0) · Prefill {}",
            backend_label
        ),
        Some("1;36"),
    ));
    lines.push((
        format!(
            "Zero OpenVINO/UMD/SHAVE · {} · Uptime {} · Req {} · {}/{} cached",
            swap_tag,
            fmt_uptime(snapshot.uptime_s),
            snapshot.total_requests,
            snapshot.cache_hits,
            snapshot.cache_hits + snapshot.cache_misses
        ),
        Some("2"),
    ));

    // Phase + prefill progress.
    let pct = if snapshot.prefill_total > 0 {
        (snapshot.prefill_done as f64 / snapshot.prefill_total as f64 * 100.0)
            .clamp(0.0, 100.0)
    } else {
        0.0
    };
    let phase_line = format!(
        "Phase {:<7} · Prefill {:>3.0}% [{:>6}/{:<6}] {} · Active slot {}",
        phase_upper,
        pct,
        snapshot.prefill_done,
        snapshot.prefill_total,
        progress_bar(snapshot.prefill_done, snapshot.prefill_total, 24),
        snapshot
            .active_slot
            .map(|s| format!("#{}", s))
            .unwrap_or_else(|| "--".to_string())
    );
    lines.push((
        phase_line,
        Some(match phase.as_str() {
            "decode" => "1;32",
            "prefill" => "1;33",
            _ => "1;34",
        }),
    ));

    lines.push((
        format!(
            "Throughput   decode {:>6.2} tok/s  prefill {:>6.2} tok/s  DDR {:>5.1}/100 GB/s",
            snapshot.decode_tok_s, snapshot.prefill_tok_s, snapshot.effective_gb_s
        ),
        None,
    ));

    let dspark = if history.decode.is_empty() {
        spark_single(snapshot.decode_tok_s, 40.0).repeat(24)
    } else {
        sparkline(history.decode.iter().copied().collect::<Vec<_>>().as_slice(), 24)
    };
    let pspark = if history.prefill.is_empty() {
        spark_single(snapshot.prefill_tok_s, 100.0).repeat(24)
    } else {
        sparkline(history.prefill.iter().copied().collect::<Vec<_>>().as_slice(), 24)
    };
    let gspark = if history.ddr.is_empty() {
        spark_single(snapshot.effective_gb_s, 100.0).repeat(24)
    } else {
        sparkline(history.ddr.iter().copied().collect::<Vec<_>>().as_slice(), 24)
    };
    lines.push((
        format!(
            "  Decode  {} {} {:>5.1}",
            gauge(snapshot.decode_tok_s, 40.0, 22),
            dspark,
            snapshot.decode_tok_s
        ),
        None,
    ));
    lines.push((
        format!(
            "  Prefill {} {} {:>5.1}",
            gauge(snapshot.prefill_tok_s, 100.0, 22),
            pspark,
            snapshot.prefill_tok_s
        ),
        None,
    ));
    lines.push((
        format!(
            "  DDR GB/s {} {} {:>5.1}",
            gauge(snapshot.effective_gb_s, 100.0, 22),
            gspark,
            snapshot.effective_gb_s
        ),
        None,
    ));
    let rspark = if history.rss.is_empty() {
        spark_single(snapshot.rss_mb / 1024.0, 24.0).repeat(24)
    } else {
        sparkline(history.rss.iter().copied().collect::<Vec<_>>().as_slice(), 24)
    };
    lines.push((
        format!(
            "  RSS {:.0} MB {} {} · Swap {} (mandatory 0 B)",
            snapshot.rss_mb,
            gauge(snapshot.rss_mb / 1024.0, 24.0, 20),
            rspark,
            swap_txt
        ),
        None,
    ));
    lines.push((
        format!(
            "  Tokens   prompt {} · completion {} · requests {}",
            snapshot.total_prompt_tokens, snapshot.total_completion_tokens, snapshot.total_requests
        ),
        None,
    ));
    lines.push((
        format!(
            "  Spec     accepted {} / drafted {} ({:>5.1}%)",
            snapshot.spec_accepted,
            snapshot.spec_drafted,
            snapshot.spec_accept_rate * 100.0
        ),
        None,
    ));
    let power_state = if snapshot.power_state.is_empty() {
        "ac"
    } else {
        snapshot.power_state.as_str()
    };
    let wait_txt = if snapshot.low_cpu_wait {
        "low-CPU IRQ BO_WAIT (spin<=30us)"
    } else {
        "turbo spin"
    };
    lines.push((
        format!(
            "  Power    {} · {:.1}°C · {} · stride NVMe {}",
            power_state.to_ascii_uppercase(),
            snapshot.temp_c,
            wait_txt,
            if snapshot.low_cpu_wait { "deferred" } else { "on" }
        ),
        Some(match power_state {
            "battery" => "1;33",
            "thermal" => "1;31",
            _ => "1;32",
        }),
    ));
    lines.push((
        format!(
            "  NVMe     hits {} · saves {} · entries {} · {:.1} MB · last restore {:.1} ms",
            snapshot.disk_cache_hits,
            snapshot.disk_cache_saves,
            snapshot.disk_cache_entries,
            snapshot.disk_cache_mb,
            snapshot.last_disk_restore_ms
        ),
        None,
    ));

    // 52-layer pipeline breakdown.
    let s = &snapshot.stages_us;
    let cpu = s.mamba_cpu + s.moe_cpu + s.attn_cpu;
    let moe = s.moe_npu + s.moe_route;
    let cats: [(&str, f64, char); 5] = [
        ("Mamba NPU", s.mamba_npu, '█'),
        ("MoE NPU", moe, '▓'),
        ("LM Head", s.lm_head, '▒'),
        ("Attn NPU", s.attn_npu, '░'),
        ("CPU", cpu, '·'),
    ];
    let sum: f64 = cats.iter().map(|c| c.1).sum();
    let total = if s.total > 0.0 { s.total } else { sum };
    let bar_w = inner.min(84);
    let mut pipe_bar = String::new();
    if sum > 0.0 {
        let mut used = 0usize;
        for (ci, (_, v, ch)) in cats.iter().enumerate() {
            let w = if ci == cats.len() - 1 {
                bar_w.saturating_sub(used)
            } else {
                ((v / sum) * bar_w as f64).round() as usize
            };
            let w = w.min(bar_w.saturating_sub(used));
            for _ in 0..w {
                pipe_bar.push(*ch);
            }
            used += w;
        }
        while pipe_bar.chars().count() < bar_w {
            pipe_bar.push(' ');
        }
    } else {
        pipe_bar = "░".repeat(bar_w);
    }
    let pct_of = |v: f64| -> f64 {
        if total > 0.0 {
            v / total * 100.0
        } else {
            0.0
        }
    };
    lines.push((
        format!("52-Layer Pipeline (per token) · Total {:.2} ms", total / 1000.0),
        Some("1;36"),
    ));
    lines.push((pipe_bar, None));
    lines.push((
        format!(
            "Mamba NPU {:6.2}ms {:4.1}% │ MoE NPU {:6.2}ms {:4.1}% │ LM Head {:5.2}ms {:4.1}%",
            s.mamba_npu / 1000.0,
            pct_of(s.mamba_npu),
            moe / 1000.0,
            pct_of(moe),
            s.lm_head / 1000.0,
            pct_of(s.lm_head)
        ),
        None,
    ));
    lines.push((
        format!(
            "Attn NPU  {:6.2}ms {:4.1}% │ CPU     {:6.2}ms {:4.1}% │ Route {:.2}ms cpu {:.2}ms",
            s.attn_npu / 1000.0,
            pct_of(s.attn_npu),
            cpu / 1000.0,
            pct_of(cpu),
            s.moe_route / 1000.0,
            (s.mamba_cpu + s.moe_cpu + s.attn_cpu) / 1000.0
        ),
        None,
    ));

    // 128-expert routing heatmap.
    let max_e = snapshot.expert_counts.iter().copied().max().unwrap_or(0);
    lines.push((
        format!(
            "128-Expert Routing Activity (23 MoE layers) · peak {} hits",
            max_e
        ),
        Some("1;35"),
    ));
    let half = 64usize;
    let row = |lo: usize| -> String {
        let mut out = String::new();
        for i in lo..lo + half {
            let c = snapshot.expert_counts[i];
            if c == 0 || max_e == 0 {
                out.push('·');
            } else {
                let idx = (((c as f64 / max_e as f64) * 7.0).round() as usize).min(7);
                out.push(SPARK[idx]);
            }
        }
        out
    };
    lines.push((format!("E000-063 {}", row(0)), None));
    lines.push((format!("E064-127 {}", row(64)), None));
    let mut top: Vec<(usize, u32)> = snapshot
        .expert_counts
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, c)| *c > 0)
        .collect();
    top.sort_by(|a, b| b.1.cmp(&a.1));
    let hot = if top.is_empty() {
        "hot: --".to_string()
    } else {
        format!(
            "hot: {}",
            top.iter()
                .take(6)
                .map(|(i, c)| format!("e{}({})", i, c))
                .collect::<Vec<_>>()
                .join(" ")
        )
    };
    lines.push((hot, None));

    // Multi-slot KV + Mamba-2 prefix cache table.
    lines.push((
        "Multi-Slot KV + Mamba-2 Prefix Cache".to_string(),
        Some("1;33"),
    ));
    lines.push((
        format!(
            "{:<5} {:<9} {:>7} {:>13} {:>6} {:>6} {:>8} {:>9}  {}",
            "Slot", "State", "Tokens", "CP tok x N", "Hits", "Evict", "KV MB", "Mamba MB", "Last used"
        ),
        Some("2"),
    ));
    let now = now_ms();
    let rows = snapshot.slots.len().max(4);
    for i in 0..rows {
        let line = if let Some(sl) = snapshot.slots.iter().find(|x| x.id == i).or_else(|| snapshot.slots.get(i)) {
            let state = if sl.pinned {
                if snapshot.active_slot == Some(sl.id) {
                    "PINNED*"
                } else {
                    "PINNED"
                }
            } else if snapshot.active_slot == Some(sl.id) {
                "ACTIVE"
            } else {
                "lru"
            };
            let used = if sl.last_used_ms > 0 {
                let age_ms = now.saturating_sub(sl.last_used_ms);
                format!("{:.1}s ago", age_ms as f64 / 1000.0)
            } else {
                "--".to_string()
            };
            format!(
                "{:<5} {:<9} {:>7} {:>13} {:>6} {:>6} {:>8.1} {:>9.1}  {}",
                format!("#{}", sl.id),
                state,
                sl.tokens,
                format!("{}x{}", sl.checkpoint_tokens, sl.checkpoint_count),
                sl.hits,
                sl.evictions,
                sl.kv_mb,
                sl.mamba_mb,
                used
            )
        } else {
            format!(
                "{:<5} {:<9} {:>7} {:>13} {:>6} {:>6} {:>8} {:>9}  {}",
                format!("#{}", i),
                "empty",
                0,
                "--",
                0,
                0,
                "0.0",
                "0.0",
                "--"
            )
        };
        lines.push((line, None));
    }

    let preview = snapshot.last_preview.trim();
    if !preview.is_empty() {
        lines.push((
            format!("Preview: {}", preview),
            Some("3"),
        ));
    }

    // Frame assembly.
    let border = "─".repeat(width - 2);
    let mut out = String::new();
    out.push_str(&paint(&format!("┌{}┐", border), "36", color));
    out.push('\n');
    for (text, code) in lines.iter() {
        let body = pad_right(text, inner);
        let left = paint("│", "36", color);
        let right = paint("│", "36", color);
        let content = match code {
            Some(c) if color => paint(&body, c, true),
            _ => body,
        };
        out.push_str(&left);
        out.push(' ');
        out.push_str(&content);
        out.push(' ');
        out.push_str(&right);
        out.push('\n');
    }
    out.push_str(&paint(&format!("└{}┘", bottom_border(width - 2)), "36", color));
    if color {
        out.push_str("\x1b[0m");
    }
    out
}

fn bottom_border(n: usize) -> String {
    let mut s = String::with_capacity(n * 3);
    for _ in 0..n {
        s.push('─');
    }
    s
}

/// Offline synthetic snapshot for `npu_top --demo` and unit tests.
pub fn demo_snapshot() -> MetricsSnapshot {
    let mut s = MetricsSnapshot::new("nemotron-cascade-3-30b-a3b");
    s.phase = "decode".into();
    s.uptime_s = 1875.0;
    s.decode_tok_s = 26.15;
    s.prefill_tok_s = 83.2;
    s.effective_gb_s = 49.7;
    s.rss_mb = 612.4;
    s.swap_bytes = 0;
    s.total_requests = 7;
    s.total_prompt_tokens = 15320;
    s.total_completion_tokens = 4312;
    s.cache_hits = 5;
    s.cache_misses = 2;
    s.prefill_done = 512;
    s.prefill_total = 512;
    s.active_slot = Some(1);
    s.last_preview = "The quick brown fox inspects the NPU pipeline…".into();
    s.spec_accepted = 1234;
    s.spec_drafted = 1500;
    s.spec_accept_rate = 1234.0 / 1500.0;
    s.power_state = "ac".into();
    s.prefill_backend = "igpu".into();
    s.temp_c = 54.0;
    s.low_cpu_wait = false;
    s.stages_us = crate::server::StagesUs {
        mamba_npu: 13300.0,
        mamba_cpu: 1000.0,
        moe_route: 550.0,
        moe_npu: 16400.0,
        moe_cpu: 680.0,
        attn_npu: 2400.0,
        attn_cpu: 80.0,
        lm_head: 4000.0,
        total: 38410.0,
    };
    for (i, c) in s.expert_counts.iter_mut().enumerate() {
        *c = if i % 9 == 0 {
            0
        } else {
            ((i * 37) % 23) as u32 + (if i % 7 == 0 { 12 } else { 0 })
        };
    }
    let now = now_ms();
    s.slots = vec![
        crate::server::SlotMetrics {
            id: 0,
            tokens: 4096,
            pinned: true,
            hits: 4,
            evictions: 0,
            checkpoint_tokens: 4096,
            checkpoint_count: 2,
            kv_mb: 96.0,
            mamba_mb: 48.0,
            last_used_ms: now.saturating_sub(1200),
        },
        crate::server::SlotMetrics {
            id: 1,
            tokens: 488,
            pinned: false,
            hits: 1,
            evictions: 0,
            checkpoint_tokens: 488,
            checkpoint_count: 1,
            kv_mb: 96.0,
            mamba_mb: 48.0,
            last_used_ms: now.saturating_sub(300),
        },
        crate::server::SlotMetrics {
            id: 2,
            tokens: 64,
            pinned: false,
            hits: 0,
            evictions: 2,
            checkpoint_tokens: 64,
            checkpoint_count: 1,
            kv_mb: 96.0,
            mamba_mb: 48.0,
            last_used_ms: now.saturating_sub(5000),
        },
    ];
    s
}

/// Fetch `/metrics` from the server using a minimal HTTP/1.1 client.
pub fn fetch_metrics(url: &str) -> Result<MetricsSnapshot, String> {
    let rest = url
        .strip_prefix("http://")
        .unwrap_or(url);
    let (hostport, path) = match rest.find('/') {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, "/metrics"),
    };
    let addr = if hostport.contains(':') {
        hostport.to_string()
    } else {
        format!("{}:80", hostport)
    };
    let mut stream = TcpStream::connect(&addr).map_err(|e| format!("connect {addr}: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(3)));
    let req = format!(
        "GET {} HTTP/1.1\r\nHost: {}\r\nAccept: application/json\r\nConnection: close\r\n\r\n",
        path, hostport
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("write: {e}"))?;
    let mut resp = Vec::new();
    let mut tmp = [0u8; 8192];
    loop {
        match stream.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => {
                resp.extend_from_slice(&tmp[..n]);
                if resp.len() > 16 * 1024 * 1024 {
                    return Err("response too large".into());
                }
            }
            Err(e) => return Err(format!("read: {e}")),
        }
    }
    let pos = resp
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| "malformed HTTP response".to_string())?;
    let body = &resp[pos + 4..];
    let text = std::str::from_utf8(body).map_err(|_| "non-UTF-8 response".to_string())?;
    let v = parse(text.as_bytes()).map_err(|e| format!("json: {e}"))?;
    MetricsSnapshot::from_json(&v).ok_or_else(|| "unexpected metrics JSON".to_string())
}

struct TopArgs {
    url: String,
    interval_ms: u64,
    snapshot: bool,
    demo: bool,
    width: usize,
}

fn parse_args() -> Result<TopArgs, String> {
    let mut a = TopArgs {
        url: "http://127.0.0.1:8080/metrics".into(),
        interval_ms: 150,
        snapshot: false,
        demo: false,
        width: HUD_DEFAULT_WIDTH,
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut need = |flag: &str| -> Result<String, String> {
            it.next().ok_or_else(|| format!("missing value for {flag}"))
        };
        match arg.as_str() {
            "--url" => a.url = need("--url")?,
            "--interval-ms" => {
                a.interval_ms = need("--interval-ms")?
                    .parse()
                    .map_err(|_| "bad --interval-ms".to_string())?
            }
            "--width" => {
                a.width = need("--width")?
                    .parse()
                    .map_err(|_| "bad --width".to_string())?
            }
            "--snapshot" => a.snapshot = true,
            "--demo" => a.demo = true,
            "-h" | "--help" => {
                return Err("usage: npu_top [--url URL] [--interval-ms N] [--snapshot] [--demo] [--width N]".into());
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }
    Ok(a)
}

pub fn run_cli() -> Result<(), String> {
    let args = parse_args()?;
    let mut history = HudHistory::default();
    if args.snapshot {
        let snap = if args.demo {
            demo_snapshot()
        } else {
            fetch_metrics(&args.url)?
        };
        history.push(&snap, 24);
        println!("{}", render_hud(&snap, &history, args.width, false));
        return Ok(());
    }
    let color = unsafe { libc::isatty(1) == 1 };
    loop {
        let snap = if args.demo {
            demo_snapshot()
        } else {
            match fetch_metrics(&args.url) {
                Ok(s) => s,
                Err(e) => {
                    println!("\x1b[2J\x1b[Hnpu-top: {} ({})", e, args.url);
                    std::thread::sleep(Duration::from_millis(args.interval_ms));
                    continue;
                }
            }
        };
        history.push(&snap, 48);
        let frame = render_hud(&snap, &history, args.width, color);
        print!("\x1b[2J\x1b[H{}\n", frame);
        let _ = std::io::stdout().flush();
        std::thread::sleep(Duration::from_millis(args.interval_ms));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hud_snapshot_renders_all_sections() {
        let snap = demo_snapshot();
        let mut hist = HudHistory::default();
        hist.push(&snap, 16);
        let frame = render_hud(&snap, &hist, 104, false);
        for needle in [
            "NEMOTRON-NPU",
            "Cascade-3-30B-A3B",
            "Lunar Lake NPU 4 (/dev/accel/accel0)",
            "Prefill iGPU",
            "Zero OpenVINO/UMD/SHAVE",
            "0 B SWAP",
            "DECODE",
            "52-Layer Pipeline",
            "Mamba NPU",
            "MoE NPU",
            "LM Head",
            "Attn NPU",
            "128-Expert Routing Activity",
            "E000-063",
            "E064-127",
            "Multi-Slot KV + Mamba-2 Prefix Cache",
            "PINNED",
            "#0",
            "4096",
            "#1",
            "488",
            "Preview:",
        ] {
            assert!(frame.contains(needle), "missing {needle:?} in HUD frame\n{frame}");
        }
        assert!(frame.contains('┌') && frame.contains('┘'));
        assert!(frame.contains('▁') || frame.contains('▅') || frame.contains('█'));
        // No ANSI escapes in plain snapshot mode.
        assert!(!frame.contains('\x1b'));
        // Every row must fit inside the 104-column frame.
        for line in frame.lines() {
            assert!(
                line.chars().count() <= 104,
                "line too wide ({}): {:?}",
                line.chars().count(),
                line
            );
        }
        // Colored variant still valid and contains escapes.
        let colored = render_hud(&snap, &hist, 104, true);
        assert!(colored.contains("\x1b["));
    }

    #[test]
    fn demo_snapshot_is_valid_for_snapshot_cli() {
        let snap = demo_snapshot();
        let json = snap.to_json_string();
        let parsed = MetricsSnapshot::from_json_str(&json).expect("demo json parses");
        assert_eq!(parsed.model, snap.model);
        assert_eq!(parsed.slots.len(), 3);
        assert!(parsed.slots[0].pinned);
        assert_eq!(parsed.swap_bytes, 0);
        assert_eq!(parsed.expert_counts.len(), 128);
    }
}
