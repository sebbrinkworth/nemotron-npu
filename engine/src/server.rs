//! Non-blocking OpenAI-compatible HTTP/1.1 + SSE server for
//! Nemotron-Cascade-3-30B-A3B on the Intel NPU 4 (`/dev/accel/accel0`).
//!
//! Architecture:
//! - One thread per incoming TCP connection (`TCP_NODELAY`).
//! - Non-blocking observability endpoints (`/metrics`, `/health`, `/v1/models`)
//!   read only an `Arc<RwLock<MetricsSnapshot>>`.
//! - A single dedicated NPU inference worker thread owns `Model`, `Tokenizer`
//!   and the multi-slot `PrefixCache`; requests are fed through an `mpsc`
//!   channel and streamed back as `WorkerEvent`s.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::chat::{self, ParseEvent, StreamParser, ToolCall};
use crate::cpu_ops::{
    CONV_DIM, MAMBA_HEAD_DIM, MAMBA_HEADS, N_MAMBA_LAYERS,
    SSM_STATE,
};
use crate::json::{json_escape, parse, JsonValue};
use crate::model::{current_rss_mb, swap_bytes, Model, Telemetry};
use crate::grammar::{ToolCallGrammar, VocabIndex};
use crate::power::{PowerMode, PowerMonitor};
use crate::spec::{GlobalSuffixIndex, SpecBandit, VarlenMatcher};
use crate::state::{MambaCheckpoint, ModelState, PrefixCache, KV_BUDGET_MB_DEFAULT};
use crate::tokenizer::{Tokenizer, TOK_TOOL_CALL};

pub const DEFAULT_MODEL_ID: &str = "nemotron-cascade-3-30b-a3b";
pub const DEFAULT_CACHE_SLOTS: usize = 4;
pub const DEFAULT_MAX_CTX: usize = 32768;
pub const SERVER_MODEL_FILE: &str = "weights/nemotron-cascade3.nnpu";
pub const SERVER_TOKENIZER_FILE: &str = "weights/tokenizer.json";

// ---------------------------------------------------------------------------
// Metrics snapshot (telemetry for `npu-top` HUD)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub struct StagesUs {
    pub mamba_npu: f64,
    pub mamba_cpu: f64,
    pub moe_route: f64,
    pub moe_npu: f64,
    pub moe_cpu: f64,
    pub attn_npu: f64,
    pub attn_cpu: f64,
    pub lm_head: f64,
    pub total: f64,
}

#[derive(Clone, Debug, Default)]
pub struct SlotMetrics {
    pub id: usize,
    pub tokens: usize,
    pub pinned: bool,
    pub hits: u64,
    pub evictions: u64,
    pub checkpoint_tokens: usize,
    pub checkpoint_count: usize,
    pub kv_mb: f64,
    pub mamba_mb: f64,
    pub last_used_ms: u64,
}

#[derive(Clone, Debug)]
pub struct MetricsSnapshot {
    pub model: String,
    pub phase: String,
    pub uptime_s: f64,
    pub decode_tok_s: f64,
    pub prefill_tok_s: f64,
    pub prefill_backend: String,
    pub effective_gb_s: f64,
    pub rss_mb: f64,
    pub swap_bytes: u64,
    pub total_requests: u64,
    pub total_prompt_tokens: u64,
    pub total_completion_tokens: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub disk_cache_hits: u64,
    pub disk_cache_saves: u64,
    pub disk_cache_entries: u64,
    pub disk_cache_mb: f64,
    pub last_disk_restore_ms: f64,
    pub prefill_done: usize,
    pub prefill_total: usize,
    pub active_slot: Option<usize>,
    pub last_preview: String,
    pub stages_us: StagesUs,
    pub expert_counts: [u32; 128],
    pub slots: Vec<SlotMetrics>,
    pub spec_accepted: u64,
    pub spec_drafted: u64,
    pub spec_accept_rate: f64,
    pub power_state: String,
    pub temp_c: f64,
    pub low_cpu_wait: bool,
}

fn n(v: f64) -> JsonValue {
    JsonValue::Number(if v.is_finite() { v } else { 0.0 })
}

impl MetricsSnapshot {
    pub fn new(model_id: &str) -> Self {
        Self {
            model: model_id.to_string(),
            phase: "idle".to_string(),
            uptime_s: 0.0,
            decode_tok_s: 0.0,
            prefill_tok_s: 0.0,
            prefill_backend: "npu".to_string(),
            effective_gb_s: 0.0,
            rss_mb: current_rss_mb(),
            swap_bytes: swap_bytes(),
            total_requests: 0,
            total_prompt_tokens: 0,
            total_completion_tokens: 0,
            cache_hits: 0,
            cache_misses: 0,
            disk_cache_hits: 0,
            disk_cache_saves: 0,
            disk_cache_entries: 0,
            disk_cache_mb: 0.0,
            last_disk_restore_ms: 0.0,
            prefill_done: 0,
            prefill_total: 0,
            active_slot: None,
            last_preview: String::new(),
            stages_us: StagesUs::default(),
            expert_counts: [0u32; 128],
            slots: Vec::new(),
            spec_accepted: 0,
            spec_drafted: 0,
            spec_accept_rate: 0.0,
            power_state: "ac".to_string(),
            temp_c: 0.0,
            low_cpu_wait: false,
        }
    }

    pub fn to_json_value(&self) -> JsonValue {
        let st = &self.stages_us;
        let stages = JsonValue::Object(vec![
            ("mamba_npu".into(), n(st.mamba_npu)),
            ("mamba_cpu".into(), n(st.mamba_cpu)),
            ("moe_route".into(), n(st.moe_route)),
            ("moe_npu".into(), n(st.moe_npu)),
            ("moe_cpu".into(), n(st.moe_cpu)),
            ("attn_npu".into(), n(st.attn_npu)),
            ("attn_cpu".into(), n(st.attn_cpu)),
            ("lm_head".into(), n(st.lm_head)),
            ("total".into(), n(st.total)),
        ]);
        let experts = JsonValue::Array(
            self.expert_counts
                .iter()
                .map(|&c| JsonValue::Number(c as f64))
                .collect(),
        );
        let slots = JsonValue::Array(
            self.slots
                .iter()
                .map(|s| {
                    JsonValue::Object(vec![
                        ("id".into(), n(s.id as f64)),
                        ("tokens".into(), n(s.tokens as f64)),
                        ("pinned".into(), JsonValue::Bool(s.pinned)),
                        ("hits".into(), n(s.hits as f64)),
                        ("evictions".into(), n(s.evictions as f64)),
                        ("checkpoint_tokens".into(), n(s.checkpoint_tokens as f64)),
                        ("checkpoint_count".into(), n(s.checkpoint_count as f64)),
                        ("kv_mb".into(), n(s.kv_mb)),
                        ("mamba_mb".into(), n(s.mamba_mb)),
                        ("last_used_ms".into(), n(s.last_used_ms as f64)),
                    ])
                })
                .collect(),
        );
        JsonValue::Object(vec![
            ("model".into(), JsonValue::String(self.model.clone())),
            ("phase".into(), JsonValue::String(self.phase.clone())),
            ("uptime_s".into(), n(self.uptime_s)),
            ("decode_tok_s".into(), n(self.decode_tok_s)),
            ("prefill_tok_s".into(), n(self.prefill_tok_s)),
            (
                "prefill_backend".into(),
                JsonValue::String(self.prefill_backend.clone()),
            ),
            ("effective_gb_s".into(), n(self.effective_gb_s)),
            ("rss_mb".into(), n(self.rss_mb)),
            ("swap_bytes".into(), n(self.swap_bytes as f64)),
            (
                "total_requests".into(),
                n(self.total_requests as f64),
            ),
            (
                "total_prompt_tokens".into(),
                n(self.total_prompt_tokens as f64),
            ),
            (
                "total_completion_tokens".into(),
                n(self.total_completion_tokens as f64),
            ),
            ("cache_hits".into(), n(self.cache_hits as f64)),
            ("cache_misses".into(), n(self.cache_misses as f64)),
            ("disk_cache_hits".into(), n(self.disk_cache_hits as f64)),
            ("disk_cache_saves".into(), n(self.disk_cache_saves as f64)),
            ("disk_cache_entries".into(), n(self.disk_cache_entries as f64)),
            ("disk_cache_mb".into(), n(self.disk_cache_mb)),
            ("last_disk_restore_ms".into(), n(self.last_disk_restore_ms)),
            ("prefill_done".into(), n(self.prefill_done as f64)),
            ("prefill_total".into(), n(self.prefill_total as f64)),
            (
                "active_slot".into(),
                match self.active_slot {
                    Some(i) => n(i as f64),
                    None => JsonValue::Null,
                },
            ),
            (
                "last_preview".into(),
                JsonValue::String(self.last_preview.clone()),
            ),
            ("stages_us".into(), stages),
            ("expert_counts".into(), experts),
            ("slots".into(), slots),
            ("spec_accepted".into(), n(self.spec_accepted as f64)),
            ("spec_drafted".into(), n(self.spec_drafted as f64)),
            ("spec_accept_rate".into(), n(self.spec_accept_rate)),
            (
                "power_state".into(),
                JsonValue::String(self.power_state.clone()),
            ),
            ("temp_c".into(), n(self.temp_c)),
            ("low_cpu_wait".into(), JsonValue::Bool(self.low_cpu_wait)),
        ])
    }

    pub fn to_json_string(&self) -> String {
        self.to_json_value().to_json_string()
    }

    /// Parse a `/metrics` snapshot (used by `npu-top`).
    pub fn from_json(v: &JsonValue) -> Option<Self> {
        if !v.is_object() {
            return None;
        }
        let f = |key: &str| v.get(key).and_then(|x| x.as_f64()).unwrap_or(0.0);
        let u = |key: &str| f(key).max(0.0) as u64;
        let phase = v
            .get("phase")
            .and_then(|x| x.as_str())
            .unwrap_or("idle")
            .to_string();
        let model = v
            .get("model")
            .and_then(|x| x.as_str())
            .unwrap_or(DEFAULT_MODEL_ID)
            .to_string();
        let last_preview = v
            .get("last_preview")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_string();
        let active_slot = v
            .get("active_slot")
            .and_then(|x| x.as_f64())
            .map(|x| x.max(0.0) as usize);
        let stages = v.get("stages_us");
        let sf = |key: &str| {
            stages
                .and_then(|s| s.get(key))
                .and_then(|x| x.as_f64())
                .unwrap_or(0.0)
        };
        let stages_us = StagesUs {
            mamba_npu: sf("mamba_npu"),
            mamba_cpu: sf("mamba_cpu"),
            moe_route: sf("moe_route"),
            moe_npu: sf("moe_npu"),
            moe_cpu: sf("moe_cpu"),
            attn_npu: sf("attn_npu"),
            attn_cpu: sf("attn_cpu"),
            lm_head: sf("lm_head"),
            total: sf("total"),
        };
        let mut expert_counts = [0u32; 128];
        if let Some(arr) = v.get("expert_counts").and_then(|x| x.as_arr()) {
            for (i, e) in arr.iter().take(128).enumerate() {
                expert_counts[i] = e.as_f64().unwrap_or(0.0).max(0.0) as u32;
            }
        }
        let mut slots = Vec::new();
        if let Some(arr) = v.get("slots").and_then(|x| x.as_arr()) {
            for (i, s) in arr.iter().enumerate() {
                let g = |k: &str, d: f64| s.get(k).and_then(|x| x.as_f64()).unwrap_or(d);
                slots.push(SlotMetrics {
                    id: g("id", i as f64).max(0.0) as usize,
                    tokens: g("tokens", 0.0).max(0.0) as usize,
                    pinned: s.get("pinned").and_then(|x| x.as_bool()).unwrap_or(false),
                    hits: g("hits", 0.0).max(0.0) as u64,
                    evictions: g("evictions", 0.0).max(0.0) as u64,
                    checkpoint_tokens: g("checkpoint_tokens", 0.0).max(0.0) as usize,
                    checkpoint_count: g("checkpoint_count", 0.0).max(0.0) as usize,
                    kv_mb: g("kv_mb", 0.0),
                    mamba_mb: g("mamba_mb", 0.0),
                    last_used_ms: g("last_used_ms", 0.0).max(0.0) as u64,
                });
            }
        }
        Some(Self {
            model,
            phase,
            uptime_s: f("uptime_s"),
            decode_tok_s: f("decode_tok_s"),
            prefill_tok_s: f("prefill_tok_s"),
            prefill_backend: v
                .get("prefill_backend")
                .and_then(|x| x.as_str())
                .unwrap_or("npu")
                .to_string(),
            effective_gb_s: f("effective_gb_s"),
            rss_mb: f("rss_mb"),
            swap_bytes: u("swap_bytes"),
            total_requests: u("total_requests"),
            total_prompt_tokens: u("total_prompt_tokens"),
            total_completion_tokens: u("total_completion_tokens"),
            cache_hits: u("cache_hits"),
            cache_misses: u("cache_misses"),
            disk_cache_hits: u("disk_cache_hits"),
            disk_cache_saves: u("disk_cache_saves"),
            disk_cache_entries: u("disk_cache_entries"),
            disk_cache_mb: f("disk_cache_mb"),
            last_disk_restore_ms: f("last_disk_restore_ms"),
            prefill_done: f("prefill_done").max(0.0) as usize,
            prefill_total: f("prefill_total").max(0.0) as usize,
            active_slot,
            last_preview,
            stages_us,
            expert_counts,
            slots,
            spec_accepted: u("spec_accepted"),
            spec_drafted: u("spec_drafted"),
            spec_accept_rate: f("spec_accept_rate"),
            power_state: v
                .get("power_state")
                .and_then(|x| x.as_str())
                .unwrap_or("ac")
                .to_string(),
            temp_c: f("temp_c"),
            low_cpu_wait: v
                .get("low_cpu_wait")
                .and_then(|x| x.as_bool())
                .unwrap_or(false),
        })
    }

    pub fn from_json_str(s: &str) -> Option<Self> {
        let v = parse(s.as_bytes()).ok()?;
        Self::from_json(&v)
    }
}

fn refresh_live_fields(snap: &mut MetricsSnapshot, start: Instant) {
    snap.uptime_s = start.elapsed().as_secs_f64();
    snap.rss_mb = current_rss_mb();
    snap.swap_bytes = swap_bytes();
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn wall_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn read_snap(snap: &Arc<RwLock<MetricsSnapshot>>) -> MetricsSnapshot {
    match snap.read() {
        Ok(g) => g.clone(),
        Err(e) => e.into_inner().clone(),
    }
}

fn write_snap(snap: &Arc<RwLock<MetricsSnapshot>>, f: impl FnOnce(&mut MetricsSnapshot)) {
    match snap.write() {
        Ok(mut g) => f(&mut g),
        Err(e) => f(&mut e.into_inner()),
    }
}

// ---------------------------------------------------------------------------
// OpenAI formatting helpers (pure, unit-tested)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub cached_tokens: usize,
}

impl Usage {
    pub fn total_tokens(&self) -> usize {
        self.prompt_tokens + self.completion_tokens
    }

    pub fn to_json(&self) -> String {
        format!(
            "{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}}}}",
            self.prompt_tokens,
            self.completion_tokens,
            self.total_tokens(),
            self.cached_tokens
        )
    }
}

/// Build one OpenAI `chat.completion.chunk` JSON object.
pub fn format_sse_chunk(
    id: &str,
    model: &str,
    created: u64,
    delta_json: &str,
    finish_reason: Option<&str>,
    usage: Option<&Usage>,
) -> String {
    let mut s = String::with_capacity(256);
    s.push_str("{\"id\":");
    s.push_str(&json_escape(id));
    s.push_str(",\"object\":\"chat.completion.chunk\",\"created\":");
    s.push_str(&created.to_string());
    s.push_str(",\"model\":");
    s.push_str(&json_escape(model));
    s.push_str(",\"choices\":[{\"index\":0,\"delta\":");
    s.push_str(delta_json);
    s.push_str(",\"finish_reason\":");
    match finish_reason {
        Some(r) => s.push_str(&json_escape(r)),
        None => s.push_str("null"),
    }
    s.push_str("}]");
    if let Some(u) = usage {
        s.push_str(",\"usage\":");
        s.push_str(&u.to_json());
    }
    s.push('}');
    s
}

/// Separate trailing usage-only chunk (OpenAI `stream_options.include_usage`).
pub fn format_sse_usage_chunk(
    id: &str,
    model: &str,
    created: u64,
    usage: &Usage,
) -> String {
    format!(
        "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[],\"usage\":{}}}",
        json_escape(id),
        created,
        json_escape(model),
        usage.to_json()
    )
}

/// SSE wire framing for a JSON payload.
pub fn format_sse_event(json_line: &str) -> String {
    format!("data: {}\n\n", json_line)
}

pub fn format_reasoning_delta(text: &str) -> String {
    format!("{{\"reasoning_content\":{}}}", json_escape(text))
}

pub fn format_content_delta(text: &str) -> String {
    format!("{{\"content\":{}}}", json_escape(text))
}

pub fn format_tool_call_delta(index: usize, tc: &ToolCall) -> String {
    format!(
        "{{\"tool_calls\":[{{\"index\":{},\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}]}}",
        index,
        json_escape(&tc.id),
        json_escape(&tc.name),
        json_escape(&tc.arguments)
    )
}

/// Build the non-streaming `chat.completion` response JSON.
pub fn format_chat_completion_json(
    id: &str,
    model: &str,
    created: u64,
    reasoning_content: &str,
    content: &str,
    tool_calls: &[ToolCall],
    finish_reason: &str,
    usage: &Usage,
) -> String {
    let mut msg = String::from("{\"role\":\"assistant\"");
    if !reasoning_content.is_empty() {
        msg.push_str(",\"reasoning_content\":");
        msg.push_str(&json_escape(reasoning_content));
    }
    if tool_calls.is_empty() {
        msg.push_str(",\"content\":");
        msg.push_str(&json_escape(content));
    } else if content.is_empty() {
        msg.push_str(",\"content\":null");
    } else {
        msg.push_str(",\"content\":");
        msg.push_str(&json_escape(content));
    }
    if !tool_calls.is_empty() {
        msg.push_str(",\"tool_calls\":[");
        for (i, tc) in tool_calls.iter().enumerate() {
            if i > 0 {
                msg.push(',');
            }
            msg.push_str(&tc.to_json().to_json_string());
        }
        msg.push(']');
    }
    msg.push('}');
    format!(
        "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"message\":{},\"finish_reason\":{}}}],\"usage\":{}}}",
        json_escape(id),
        created,
        json_escape(model),
        msg,
        json_escape(finish_reason),
        usage.to_json()
    )
}

// ---------------------------------------------------------------------------
// Stop-sequence-aware text channel
// ---------------------------------------------------------------------------

struct TextChannel {
    text: String,
    emitted: usize,
}

impl TextChannel {
    fn new() -> Self {
        Self {
            text: String::new(),
            emitted: 0,
        }
    }

    fn push(
        &mut self,
        delta: &str,
        stops: &[String],
        max_stop: usize,
        out: &mut Vec<String>,
        stop_hit: &mut bool,
    ) {
        if *stop_hit || delta.is_empty() {
            return;
        }
        self.text.push_str(delta);
        if stops.is_empty() {
            if self.text.len() > self.emitted {
                out.push(self.text[self.emitted..].to_string());
                self.emitted = self.text.len();
            }
            return;
        }
        let mut earliest: Option<usize> = None;
        for st in stops {
            if let Some(p) = self.text[self.emitted..].find(st.as_str()) {
                let p = self.emitted + p;
                if earliest.map_or(true, |e| p < e) {
                    earliest = Some(p);
                }
            }
        }
        if let Some(p) = earliest {
            if p > self.emitted {
                out.push(self.text[self.emitted..p].to_string());
                self.emitted = p;
            }
            *stop_hit = true;
            return;
        }
        let len = self.text.len();
        if len > max_stop {
            let mut cut = len - max_stop;
            while cut > self.emitted && !self.text.is_char_boundary(cut) {
                cut -= 1;
            }
            if cut > self.emitted {
                out.push(self.text[self.emitted..cut].to_string());
                self.emitted = cut;
            }
        }
    }

    fn flush(&mut self, out: &mut Vec<String>, stop_hit: bool) {
        if stop_hit || self.text.len() <= self.emitted {
            return;
        }
        out.push(self.text[self.emitted..].to_string());
        self.emitted = self.text.len();
    }
}

// ---------------------------------------------------------------------------
// Server configuration / worker protocol
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub model_path: PathBuf,
    pub tokenizer_path: PathBuf,
    pub model_id: String,
    pub max_ctx: usize,
    pub cache_slots: usize,
    pub kv_budget_mb: usize,
    pub sparse_threshold: usize,
    pub sparse_pages: usize,
    pub disk_cache_dir: PathBuf,
    pub disk_cache_gb: f64,
    pub no_grammar: bool,
    pub no_think: bool,
    pub hud: bool,
    pub speculative: bool,
    pub spec_draft: usize,
    pub power_mode: PowerMode,
    pub prefill_backend: crate::igpu::PrefillBackend,
}

impl Default for ServerConfig {
    fn default() -> Self {
        let root = std::env::var("NEMOTRON_ROOT").unwrap_or_else(|_| ".".to_string());
        Self {
            host: "127.0.0.1".to_string(),
            port: 8080,
            model_path: PathBuf::from(format!("{root}/{SERVER_MODEL_FILE}")),
            tokenizer_path: PathBuf::from(format!("{root}/{SERVER_TOKENIZER_FILE}")),
            model_id: DEFAULT_MODEL_ID.to_string(),
            max_ctx: DEFAULT_MAX_CTX,
            cache_slots: DEFAULT_CACHE_SLOTS,
            kv_budget_mb: KV_BUDGET_MB_DEFAULT,
            sparse_threshold: 32768,
            sparse_pages: 256,
            disk_cache_dir: crate::nvme_cache::NvmePrefixCache::default_dir(),
            disk_cache_gb: 8.0,
            no_grammar: false,
            no_think: false,
            hud: false,
            speculative: true,
            spec_draft: 5,
            power_mode: PowerMode::Auto,
            prefill_backend: crate::igpu::PrefillBackend::Auto,
        }
    }
}

struct ChatRequest {
    model: String,
    messages: Vec<JsonValue>,
    tools: Vec<JsonValue>,
    tool_choice: Option<String>,
    enable_thinking: bool,
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    repetition_penalty: f32,
    presence_penalty: f32,
    stop: Vec<String>,
}

enum DeltaEvent {
    Reasoning(String),
    Content(String),
    ToolCall(ToolCall),
}

enum WorkerEvent {
    Delta(DeltaEvent),
    Done {
        finish_reason: String,
        prompt_tokens: usize,
        completion_tokens: usize,
        cached_tokens: usize,
    },
    Error(String),
}

struct Job {
    req: ChatRequest,
    ev_tx: Sender<WorkerEvent>,
    cancel: Arc<AtomicBool>,
}

// ---------------------------------------------------------------------------
// Inference worker
// ---------------------------------------------------------------------------

struct Worker {
    model: Model,
    tk: Tokenizer,
    cache: PrefixCache,
    cfg: ServerConfig,
    snapshot: Arc<RwLock<MetricsSnapshot>>,
    start: Instant,
    last_expert_counts: [u32; 128],
    rng: u64,
    matcher: VarlenMatcher,
    bandit: SpecBandit,
    global_index: GlobalSuffixIndex,
    power: Arc<Mutex<PowerMonitor>>,
    vocab: Arc<VocabIndex>,
}

fn slot_metrics_list(cache: &PrefixCache) -> Vec<SlotMetrics> {
    let mamba_bytes = (N_MAMBA_LAYERS * (3 * CONV_DIM + MAMBA_HEADS * MAMBA_HEAD_DIM * SSM_STATE))
        as f64
        * 4.0;
    cache
        .slots
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let kv_bytes = s.state.kv.bytes_alloc() as f64;
            SlotMetrics {
                id: i,
                tokens: s.tokens.len(),
                pinned: s.pinned,
                hits: s.hits,
                evictions: s.evictions,
                checkpoint_tokens: cache.checkpoint_tokens(i),
                checkpoint_count: cache.checkpoint_count(i),
                kv_mb: kv_bytes / (1024.0 * 1024.0),
                mamba_mb: mamba_bytes / (1024.0 * 1024.0),
                last_used_ms: s.last_used_ms,
            }
        })
        .collect()
}

impl Worker {
    fn new_state(&self) -> ModelState {
        let mut st = ModelState::new(self.cfg.max_ctx);
        st.set_sparse(self.cfg.sparse_threshold, self.cfg.sparse_pages);
        st
    }

    fn update_snap(&self, f: impl FnOnce(&mut MetricsSnapshot)) {
        write_snap(&self.snapshot, f);
    }

    fn drain_experts(&mut self) {
        let cur = self.model.telemetry().expert_counts;
        let prev = self.last_expert_counts;
        let mut delta = [0u32; 128];
        for i in 0..128 {
            delta[i] = cur[i].wrapping_sub(prev[i]);
        }
        self.last_expert_counts = cur;
        let snap = &self.snapshot;
        write_snap(snap, |s| {
            for i in 0..128 {
                let old = s.expert_counts[i];
                let decayed = old.saturating_sub(old / 8);
                s.expert_counts[i] = decayed.saturating_add(delta[i]);
            }
        });
    }

    fn update_stages(&self, base: &Telemetry, work_units: f64) {
        let cur = self.model.telemetry();
        let d = work_units.max(1.0);
        let st = StagesUs {
            mamba_npu: (cur.mamba_npu_us - base.mamba_npu_us).max(0.0) / d,
            mamba_cpu: (cur.mamba_cpu_us - base.mamba_cpu_us).max(0.0) / d,
            moe_route: (cur.moe_route_us - base.moe_route_us).max(0.0) / d,
            moe_npu: (cur.moe_npu_us - base.moe_npu_us).max(0.0) / d,
            moe_cpu: (cur.moe_cpu_us - base.moe_cpu_us).max(0.0) / d,
            attn_npu: (cur.attn_npu_us - base.attn_npu_us).max(0.0) / d,
            attn_cpu: (cur.attn_cpu_us - base.attn_cpu_us).max(0.0) / d,
            lm_head: (cur.lm_head_us - base.lm_head_us).max(0.0) / d,
            total: (cur.total_us - base.total_us).max(0.0) / d,
        };
        self.update_snap(|s| s.stages_us = st);
    }

    fn process(&mut self, job: Job) {
        let cancel = job.cancel.clone();
        let ev_tx = job.ev_tx.clone();
        if cancel.load(Ordering::Relaxed) {
            return;
        }
        let req = job.req;
        let mut tools = req.tools.clone();
        if req.tool_choice.as_deref() == Some("none") {
            tools.clear();
        }
        let tool_specs = if !self.cfg.no_grammar && !tools.is_empty() {
            let tds = chat::parse_tools(&tools);
            ToolCallGrammar::specs_from_chat_tools(&tds)
        } else {
            Vec::new()
        };
        let mut grammar = if tool_specs.is_empty() {
            None
        } else {
            Some(ToolCallGrammar::new(tool_specs, self.vocab.clone()))
        };
        let prompt_text = chat::render_chat_prompt_json(&req.messages, &tools, req.enable_thinking);
        let tokens = self.tk.encode(&prompt_text, true);
        if tokens.is_empty() {
            let _ = ev_tx.send(WorkerEvent::Error("empty prompt".into()));
            return;
        }
        let prompt_len = tokens.len();
        if prompt_len >= self.cfg.max_ctx {
            let _ = ev_tx.send(WorkerEvent::Error(format!(
                "prompt of {} tokens exceeds max context {}",
                prompt_len, self.cfg.max_ctx
            )));
            return;
        }
        let max_new = req
            .max_tokens
            .min(self.cfg.max_ctx - prompt_len)
            .max(1);
        let t_req = Instant::now();
        let tel_base = self.model.telemetry().clone();
        let now_ms = wall_ms();
        let snap = self.snapshot.clone();
        write_snap(&snap, |s| {
            s.phase = "prefill".into();
            s.prefill_total = prompt_len;
            s.prefill_done = 0;
            s.active_slot = None;
            s.last_preview.clear();
        });

        // Find a reusable prefix across all slots/checkpoints; fork from pinned
        // slot checkpoints when diverging so the pinned tail stays intact.
        let mut st;
        let mut matched = 0usize;
        let mut parent_slot: Option<usize> = None;
        let mut logits: Vec<f32> = Vec::new();
        let mut cache_hit = false;
        let acq = self.cache.acquire(&tokens);
        if acq.matched_len < prompt_len {
            st = acq.state;
            st.set_sparse(self.cfg.sparse_threshold, self.cfg.sparse_pages);
            matched = acq.matched_len;
            parent_slot = acq.slot;
            if let Some(src) = acq.source_slot {
                self.cache.record_hit(src, now_ms);
            }
            cache_hit = matched > 0;
        } else if let Some(cl) = acq.logits {
            st = acq.state;
            st.set_sparse(self.cfg.sparse_threshold, self.cfg.sparse_pages);
            matched = acq.matched_len;
            parent_slot = acq.slot;
            logits = cl;
            if let Some(src) = acq.source_slot {
                self.cache.record_hit(src, now_ms);
            }
            cache_hit = true;
        } else {
            st = self.new_state();
        }
        st.set_sparse(self.cfg.sparse_threshold, self.cfg.sparse_pages);
        let disk_hits = self.cache.disk_cache_hits;
        let disk_saves = self.cache.disk_cache_saves;
        let disk_entries = self.cache.disk_cache_entries() as u64;
        let disk_mb = self.cache.disk_cache_mb();
        let last_restore_ms = self.cache.last_disk_restore_ms;
        write_snap(&snap, |s| {
            s.active_slot = parent_slot;
            s.prefill_done = matched;
            if cache_hit {
                s.cache_hits += 1;
            } else {
                s.cache_misses += 1;
            }
            s.disk_cache_hits = disk_hits;
            s.disk_cache_saves = disk_saves;
            s.disk_cache_entries = disk_entries;
            s.disk_cache_mb = disk_mb;
            s.last_disk_restore_ms = last_restore_ms;
        });

        let pst = {
            let mut pm = self.power.lock().unwrap_or_else(|e| e.into_inner());
            pm.poll(Instant::now())
        };
        let sys_cp: Option<usize> = tokens
            .iter()
            .position(|&t| t == 11)
            .map(|i| i + 1)
            .filter(|&p| p >= 128);
        let suffix_len = prompt_len - matched;
        let mut saved_cps: Vec<MambaCheckpoint> = Vec::new();
        if suffix_len > 0 {
            let t_pf = Instant::now();
            let base_matched = matched;
            let snap_cb = self.snapshot.clone();
            let cancel_cb = cancel.clone();
            let res = self.model.prefill_with_checkpoints(
                &mut st,
                &tokens[matched..],
                |done_this, _total| {
                    if cancel_cb.load(Ordering::Relaxed) {
                        return false;
                    }
                    let done = base_matched + done_this;
                    let secs = t_pf.elapsed().as_secs_f64().max(1e-6);
                    let tok_s = done_this as f64 / secs;
                    write_snap(&snap_cb, |s| {
                        s.prefill_done = done;
                        s.prefill_tok_s = tok_s;
                        s.effective_gb_s = 1.9 * tok_s / 32.0;
                    });
                    true
                },
                |cp_pos, cp_state| {
                    saved_cps.push(MambaCheckpoint::capture(cp_state, None));
                    // On battery / thermal low-power mode skip intermediate
                    // 2048-stride NVMe writes; keep system-prompt boundary.
                    if !pst.defer_stride_disk_cache || Some(cp_pos) == sys_cp {
                        self.cache.disk_save_checkpoint(cp_state, None);
                    }
                },
            );
            match res {
                Ok(l) => {
                    logits = l;
                    let prefill_secs = t_pf.elapsed().as_secs_f64().max(1e-6);
                    let tok_s = suffix_len as f64 / prefill_secs;
                    let backend = self.model.active_prefill_backend().to_string();
                    self.update_snap(|s| {
                        s.prefill_done = prompt_len;
                        s.prefill_tok_s = tok_s;
                        s.prefill_backend = backend;
                        s.effective_gb_s = 1.9 * tok_s / 32.0;
                    });
                }
                Err(e) if e == "cancelled" => {
                    write_snap(&snap, |s| s.phase = "idle".into());
                    return;
                }
                Err(e) => {
                    write_snap(&snap, |s| s.phase = "idle".into());
                    let _ = ev_tx.send(WorkerEvent::Error(e));
                    return;
                }
            }
        } else {
            logits = match logits {
                l if !l.is_empty() => l,
                _ => self.model.decode_step(&mut st, tokens[prompt_len - 1]).unwrap_or_default(),
            };
        }
        self.drain_experts();
        self.update_stages(&tel_base, suffix_len.max(1) as f64);

        // Save prompt-boundary checkpoint (lightweight Mamba state + logits).
        let prompt_ck = MambaCheckpoint::capture(&st, Some(logits.clone()));
        if prompt_len >= 512 {
            self.cache.disk_save_checkpoint(&st, Some(&logits));
        }

        write_snap(&snap, |s| {
            s.phase = "decode".into();
            s.prefill_done = prompt_len;
        });

        let mut parser = StreamParser::new(req.enable_thinking);
        let mut sd = self.tk.stream_decoder();
        let stops: Vec<String> = req.stop.iter().filter(|s| !s.is_empty()).cloned().collect();
        let max_stop = stops.iter().map(|s| s.len()).max().unwrap_or(0);
        let mut content_ch = TextChannel::new();
        let mut reasoning_ch = TextChannel::new();
        let mut stop_hit = false;
        let mut completion_tokens = 0usize;
        let mut gen_steps = 0usize;
        let mut tool_calls_emitted = 0usize;
        let mut finish_reason = "stop";
        let mut connected = true;
        let mut preview = String::new();
        let mut dec_start: Option<Instant> = None;

        let send_delta = |ev: DeltaEvent, connected: &mut bool| -> bool {
            if ev_tx.send(WorkerEvent::Delta(ev)).is_err() {
                *connected = false;
                return false;
            }
            true
        };
        let spec_enabled = self.cfg.speculative && self.cfg.spec_draft >= 2;
        if spec_enabled {
            self.matcher.reset();
        }
        let mut queued: std::collections::VecDeque<u32> = std::collections::VecDeque::new();
        let mut correction: Option<u32> = None;
        let mut gen_tail: Vec<u32> = Vec::new();
        let mut pen_tail: Vec<u32> = Vec::with_capacity(256);

        loop {
            if cancel.load(Ordering::Relaxed) || !connected {
                break;
            }
            if completion_tokens >= max_new {
                finish_reason = "length";
                break;
            }
            let (tok, from_queue) = if let Some(q) = queued.pop_front() {
                (q, true)
            } else if let Some(c) = correction.take() {
                if let Some(g) = grammar.as_mut() {
                    if g.is_active() {
                        g.mask_logits(&mut logits);
                    }
                }
                (c, false)
            } else {
                crate::cpu_ops::apply_penalties(
                    &mut logits,
                    &pen_tail,
                    req.repetition_penalty,
                    req.presence_penalty,
                );
                if let Some(g) = grammar.as_mut() {
                    if g.is_active() {
                        g.mask_logits(&mut logits);
                    }
                }
                (
                    crate::cpu_ops::sample_logits(
                        &logits,
                        req.temperature,
                        0,
                        req.top_p,
                        &mut self.rng,
                    ),
                    false,
                )
            };
            if tok == 2 || tok == 11 {
                break;
            }
            gen_tail.push(tok);
            if gen_tail.len() > 64 {
                let drop_n = gen_tail.len() - 64;
                gen_tail.drain(..drop_n);
            }
            pen_tail.push(tok);
            if pen_tail.len() > 256 {
                let drop_n = pen_tail.len() - 256;
                pen_tail.drain(..drop_n);
            }
            if let Some(g) = grammar.as_mut() {
                let _ = g.observe(tok);
            }
            completion_tokens += 1;
            let piece = sd.push_token(&self.tk, tok);
            let mut emitted: Vec<(bool, String)> = Vec::new();
            let mut tool_out: Vec<ToolCall> = Vec::new();
            if !piece.is_empty() {
                let events = parser.feed(&piece);
                for ev in events {
                    self.handle_parse_event(
                        ev,
                        &stops,
                        max_stop,
                        &mut stop_hit,
                        &mut content_ch,
                        &mut reasoning_ch,
                        &mut emitted,
                        &mut tool_out,
                    );
                    if stop_hit {
                        break;
                    }
                }
            }
            let mut out_reason = Vec::new();
            let mut out_content = Vec::new();
            for (is_reason, s) in emitted.drain(..) {
                if is_reason {
                    out_reason.push(s);
                } else {
                    out_content.push(s);
                }
            }
            for s in out_reason {
                if !s.is_empty() {
                    if dec_start.is_none() {
                        dec_start = Some(Instant::now());
                    }
                    if !send_delta(DeltaEvent::Reasoning(s), &mut connected) {
                        break;
                    }
                }
            }
            if !connected {
                break;
            }
            for s in out_content {
                if !s.is_empty() {
                    if dec_start.is_none() {
                        dec_start = Some(Instant::now());
                    }
                    preview.push_str(&s);
                    self.update_snap(|ms| {
                        ms.last_preview = sanitize_preview(&preview);
                    });
                    if !send_delta(DeltaEvent::Content(s), &mut connected) {
                        break;
                    }
                }
            }
            if !connected {
                break;
            }
            for tc in tool_out {
                tool_calls_emitted += 1;
                if !send_delta(DeltaEvent::ToolCall(tc), &mut connected) {
                    break;
                }
            }
            if !connected {
                break;
            }
            if stop_hit {
                finish_reason = "stop";
                break;
            }
            gen_steps += 1;
            if dec_start.is_none() {
                dec_start = Some(Instant::now());
            }
            let elapsed = dec_start.unwrap().elapsed().as_secs_f64().max(1e-6);
            let tok_s = completion_tokens as f64 / elapsed;
            self.update_snap(|ms| {
                ms.decode_tok_s = tok_s;
                ms.effective_gb_s = 1.9 * tok_s;
                ms.last_preview = sanitize_preview(&preview);
            });
            self.update_stages(&tel_base, (suffix_len.max(1) + gen_steps) as f64);

            if completion_tokens >= max_new {
                finish_reason = "length";
                break;
            }
            if from_queue {
                // Token was already consumed by the previous batched verify pass.
                continue;
            }
            let mut speculated = false;
            let grammar_active = grammar.as_ref().map_or(false, |g| g.is_active());
            if spec_enabled && !grammar_active && st.pos < 16384 && tok != TOK_TOOL_CALL {
                let mut hist = st.tokens.clone();
                hist.push(tok);
                let max_lookup = self.cfg.spec_draft.min(5);
                // neuralsplice #1: current-prompt exact suffix match has
                // priority; only fall back to GlobalSuffixIndex without one.
                let local = self.matcher.lookup(&hist, max_lookup);
                let best = if local.match_len >= 3 {
                    local
                } else {
                    self.global_index.lookup(&hist, max_lookup)
                };
                let available = best.tokens.len().min(max_lookup);
                let k = self.bandit.choose_k(best.match_len, available, &gen_tail);
                let draft: Vec<u32> = if k == 0 || k > best.tokens.len() {
                    Vec::new()
                } else {
                    best.tokens[..k].to_vec()
                };
                // Keep the grammar span lossless: never let speculative tokens
                // jump into <tool_call> (token 14) outside the active DFA.
                let draft_safe = !draft.is_empty() && !draft.contains(&TOK_TOOL_CALL);
                if draft_safe {
                    speculated = true;
                    let drafted = draft.len();
                    let t_verify = Instant::now();
                    match self.model.verify_step_sampled_penalized(
                        &mut st,
                        tok,
                        &draft,
                        req.temperature,
                        0,
                        req.top_p,
                        &pen_tail,
                        req.repetition_penalty,
                        req.presence_penalty,
                        &mut self.rng,
                    ) {
                        Ok((logits_v, l, corr)) => {
                            self.bandit.on_verify(
                                drafted,
                                l,
                                t_verify.elapsed().as_secs_f64() * 1000.0,
                            );
                            self.update_snap(|ms| {
                                ms.spec_drafted += drafted as u64;
                                ms.spec_accepted += l as u64;
                                ms.spec_accept_rate = if ms.spec_drafted > 0 {
                                    ms.spec_accepted as f64 / ms.spec_drafted as f64
                                } else {
                                    0.0
                                };
                            });
                            for &d in &draft[..l] {
                                queued.push_back(d);
                            }
                            correction = if l < drafted { corr } else { None };
                            logits = logits_v[l].clone();
                        }
                        Err(e) => {
                            let _ = ev_tx.send(WorkerEvent::Error(e));
                            connected = false;
                            break;
                        }
                    }
                }
            }
            if !speculated {
                let t_dec = Instant::now();
                match self.model.decode_step(&mut st, tok) {
                    Ok(l) => {
                        logits = l;
                        if spec_enabled {
                            self.bandit.on_decode(t_dec.elapsed().as_secs_f64());
                        }
                    }
                    Err(e) => {
                        let _ = ev_tx.send(WorkerEvent::Error(e));
                        connected = false;
                        break;
                    }
                }
            }
            self.drain_experts();
            self.update_stages(&tel_base, (suffix_len.max(1) + gen_steps) as f64);
        }

        if !cancel.load(Ordering::Relaxed) && connected {
            // Flush decoder tail and parser pending text/tool calls.
            let mut emitted: Vec<(bool, String)> = Vec::new();
            let mut tool_out: Vec<ToolCall> = Vec::new();
            let tail = sd.finish();
            if !tail.is_empty() && !stop_hit {
                for ev in parser.feed(&tail) {
                    self.handle_parse_event(
                        ev,
                        &stops,
                        max_stop,
                        &mut stop_hit,
                        &mut content_ch,
                        &mut reasoning_ch,
                        &mut emitted,
                        &mut tool_out,
                    );
                    if stop_hit {
                        break;
                    }
                }
            }
            if !stop_hit {
                for ev in parser.finish() {
                    self.handle_parse_event(
                        ev,
                        &stops,
                        max_stop,
                        &mut stop_hit,
                        &mut content_ch,
                        &mut reasoning_ch,
                        &mut emitted,
                        &mut tool_out,
                    );
                    if stop_hit {
                        break;
                    }
                }
            }
            if !stop_hit {
                let mut rq = Vec::new();
                reasoning_ch.flush(&mut rq, false);
                for s in rq {
                    emitted.push((true, s));
                }
                let mut cq = Vec::new();
                content_ch.flush(&mut cq, false);
                for s in cq {
                    emitted.push((false, s));
                }
            }
            for (is_reason, s) in emitted {
                if s.is_empty() {
                    continue;
                }
                if is_reason {
                    if !send_delta(DeltaEvent::Reasoning(s), &mut connected) {
                        break;
                    }
                } else {
                    preview.push_str(&s);
                    self.update_snap(|ms| ms.last_preview = sanitize_preview(&preview));
                    if !send_delta(DeltaEvent::Content(s), &mut connected) {
                        break;
                    }
                }
            }
            if connected {
                for tc in tool_out {
                    tool_calls_emitted += 1;
                    if !send_delta(DeltaEvent::ToolCall(tc), &mut connected) {
                        break;
                    }
                }
            }
        }

        // Tool calls are counted as they are streamed.
        if finish_reason != "length" && tool_calls_emitted > 0 {
            finish_reason = "tool_calls";
        }
        let finish_reason = finish_reason.to_string();

        // Record recent request tokens in the rolling cross-request suffix
        // index so future turns can seed drafts from tool XML / code idioms.
        if st.pos > 0 {
            let tail: Vec<u32> = if st.tokens.len() > 16_384 {
                st.tokens[st.tokens.len() - 16_384..].to_vec()
            } else {
                st.tokens.clone()
            };
            self.global_index.append(&tail);
        }
        // Update prefix cache with the completed state, stride/system
        // checkpoints captured during prefill, and prompt-end checkpoint.
        if !cancel.load(Ordering::Relaxed) || st.pos >= prompt_len {
            let now_ms = wall_ms();
            let slot = if let Some(p) = parent_slot {
                self.cache.update_slot(p, st);
                self.cache.record_use(p, now_ms);
                for cp in saved_cps.drain(..) {
                    self.cache.add_checkpoint(p, cp);
                }
                self.cache.add_checkpoint(p, prompt_ck);
                p
            } else {
                let (idx, _evicted) = self.cache.insert_tracked(st);
                self.cache.record_use(idx, now_ms);
                for cp in saved_cps.drain(..) {
                    self.cache.add_checkpoint(idx, cp);
                }
                self.cache.add_checkpoint(idx, prompt_ck);
                idx
            };
            let slots = slot_metrics_list(&self.cache);
            let disk_hits = self.cache.disk_cache_hits;
            let disk_saves = self.cache.disk_cache_saves;
            let disk_entries = self.cache.disk_cache_entries() as u64;
            let disk_mb = self.cache.disk_cache_mb();
            let last_restore_ms = self.cache.last_disk_restore_ms;
            self.update_snap(|ms| {
                ms.slots = slots;
                ms.active_slot = Some(slot);
                ms.total_requests += 1;
                ms.total_prompt_tokens += prompt_len as u64;
                ms.total_completion_tokens += completion_tokens as u64;
                ms.disk_cache_hits = disk_hits;
                ms.disk_cache_saves = disk_saves;
                ms.disk_cache_entries = disk_entries;
                ms.disk_cache_mb = disk_mb;
                ms.last_disk_restore_ms = last_restore_ms;
                ms.phase = "idle".into();
                ms.uptime_s = self.start.elapsed().as_secs_f64();
                ms.rss_mb = current_rss_mb();
                ms.swap_bytes = swap_bytes();
                ms.power_state = pst.state_str().to_string();
                ms.temp_c = pst.temp_c as f64;
                ms.low_cpu_wait = pst.low_cpu_wait;
                let _ = t_req.elapsed();
            });
        } else {
            write_snap(&snap, |ms| {
                ms.phase = "idle".into();
                ms.uptime_s = self.start.elapsed().as_secs_f64();
            });
        }

        if connected {
            let _ = ev_tx.send(WorkerEvent::Done {
                finish_reason,
                prompt_tokens: prompt_len,
                completion_tokens,
                cached_tokens: matched,
            });
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn handle_parse_event(
        &self,
        ev: ParseEvent,
        stops: &[String],
        max_stop: usize,
        stop_hit: &mut bool,
        content_ch: &mut TextChannel,
        reasoning_ch: &mut TextChannel,
        out: &mut Vec<(bool, String)>,
        tool_out: &mut Vec<ToolCall>,
    ) {
        match ev {
            ParseEvent::Reasoning(s) => {
                let mut texts = Vec::new();
                reasoning_ch.push(&s, stops, max_stop, &mut texts, stop_hit);
                for t in texts {
                    out.push((true, t));
                }
            }
            ParseEvent::Content(s) => {
                let mut texts = Vec::new();
                content_ch.push(&s, stops, max_stop, &mut texts, stop_hit);
                for t in texts {
                    out.push((false, t));
                }
            }
            ParseEvent::ToolCall(tc) => {
                if !*stop_hit {
                    tool_out.push(tc);
                }
            }
        }
    }
}

fn sanitize_preview(s: &str) -> String {
    let cleaned: String = s
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    let n = cleaned.chars().count();
    if n <= 120 {
        cleaned
    } else {
        cleaned.chars().skip(n - 120).collect()
    }
}

// ---------------------------------------------------------------------------
// HTTP/1.1 request parsing
// ---------------------------------------------------------------------------

struct HttpRequest {
    method: String,
    path: String,
    body: Vec<u8>,
}

fn find_subslice(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > hay.len() {
        return None;
    }
    hay.windows(needle.len()).position(|w| w == needle)
}

fn read_more(stream: &mut TcpStream, buf: &mut Vec<u8>, tmp: &mut [u8]) -> Result<usize, String> {
    let n = stream.read(tmp).map_err(|e| e.to_string())?;
    if n > 0 {
        buf.extend_from_slice(&tmp[..n]);
    }
    Ok(n)
}

fn read_http_request(stream: &mut TcpStream) -> Result<HttpRequest, String> {
    const MAX_HEADER: usize = 1024 * 1024;
    const MAX_BODY: usize = 64 * 1024 * 1024;
    let mut buf: Vec<u8> = Vec::with_capacity(8192);
    let mut tmp = [0u8; 8192];
    let header_end = loop {
        if let Some(pos) = find_subslice(&buf, b"\r\n\r\n") {
            break pos + 4;
        }
        if buf.len() > MAX_HEADER {
            return Err("headers too large".into());
        }
        if read_more(stream, &mut buf, &mut tmp)? == 0 {
            return Err("eof before headers".into());
        }
    };
    let head = String::from_utf8_lossy(&buf[..header_end - 4]).to_string();
    let mut lines = head.lines();
    let first = lines.next().ok_or_else(|| "empty request".to_string())?;
    let mut parts = first.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("/").to_string();
    let mut content_length = 0usize;
    let mut chunked = false;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let k = k.trim().to_ascii_lowercase();
            let v = v.trim();
            if k == "content-length" {
                content_length = v.parse().unwrap_or(0);
            } else if k == "transfer-encoding" && v.to_ascii_lowercase().contains("chunked") {
                chunked = true;
            }
        }
    }
    if content_length > MAX_BODY {
        return Err("body too large".into());
    }
    let mut body = Vec::new();
    if chunked {
        let mut data = buf[header_end..].to_vec();
        let mut pos = 0usize;
        loop {
            let line_end = loop {
                if let Some(rel) = find_subslice(&data[pos..], b"\r\n") {
                    break pos + rel;
                }
                if data.len() - pos > 1024 {
                    return Err("bad chunk header".into());
                }
                if read_more(stream, &mut data, &mut tmp)? == 0 {
                    return Err("eof in chunk header".into());
                }
            };
            let line = String::from_utf8_lossy(&data[pos..line_end]);
            let size_str = line.split(';').next().unwrap_or("").trim();
            let size = usize::from_str_radix(size_str, 16)
                .map_err(|_| format!("bad chunk size {size_str:?}"))?;
            pos = line_end + 2;
            if size == 0 {
                break;
            }
            if body.len() + size > MAX_BODY {
                return Err("body too large".into());
            }
            while data.len() < pos + size + 2 {
                if read_more(stream, &mut data, &mut tmp)? == 0 {
                    return Err("eof in chunk data".into());
                }
            }
            body.extend_from_slice(&data[pos..pos + size]);
            pos += size;
            if &data[pos..pos + 2] != b"\r\n" {
                return Err("bad chunk terminator".into());
            }
            pos += 2;
        }
    } else {
        body.extend_from_slice(&buf[header_end..]);
        if body.len() > content_length {
            body.truncate(content_length);
        }
        while body.len() < content_length {
            let need = (content_length - body.len()).min(tmp.len());
            let n = stream
                .read(&mut tmp[..need])
                .map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            body.extend_from_slice(&tmp[..n]);
        }
        body.truncate(content_length);
    }
    Ok(HttpRequest { method, path, body })
}

// ---------------------------------------------------------------------------
// HTTP response helpers
// ---------------------------------------------------------------------------

const CORS: &str = "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization, X-Api-Key\r\nAccess-Control-Max-Age: 86400\r\n";

fn write_json(stream: &mut TcpStream, status: &str, body: &str) {
    let resp = format!(
        "HTTP/1.1 {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{}Connection: close\r\n\r\n{}",
        status,
        body.len(),
        CORS,
        body
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn error_json(message: &str) -> String {
    format!(
        "{{\"error\":{{\"message\":{},\"type\":\"invalid_request_error\",\"param\":null,\"code\":null}}}}",
        json_escape(message)
    )
}

fn peer_closed(stream: &TcpStream) -> bool {
    use std::os::fd::AsRawFd;
    let mut b = [0u8; 1];
    let r = unsafe {
        libc::recv(
            stream.as_raw_fd(),
            b.as_mut_ptr() as *mut libc::c_void,
            1,
            libc::MSG_PEEK | libc::MSG_DONTWAIT,
        )
    };
    if r == 0 {
        return true;
    }
    if r < 0 {
        let e = std::io::Error::last_os_error();
        return matches!(
            e.raw_os_error(),
            Some(libc::ECONNRESET) | Some(libc::ENOTCONN) | Some(libc::EBADF) | Some(libc::EPIPE)
        );
    }
    false
}

fn write_sse_line(stream: &mut TcpStream, json_line: &str) -> bool {
    let ev = format_sse_event(json_line);
    if stream.write_all(ev.as_bytes()).is_err() {
        return false;
    }
    stream.flush().is_ok()
}

fn parse_chat_request(
    body: &[u8],
    cfg: &ServerConfig,
) -> Result<(ChatRequest, bool, bool), String> {
    let req = parse(body).map_err(|e| format!("invalid JSON: {e}"))?;
    if !req.is_object() {
        return Err("request body must be a JSON object".into());
    }
    let messages = req
        .get("messages")
        .and_then(|v| v.as_arr())
        .ok_or_else(|| "missing messages".to_string())?
        .to_vec();
    if messages.is_empty() {
        return Err("messages must not be empty".into());
    }
    let tools = req
        .get("tools")
        .and_then(|v| v.as_arr())
        .map(|a| a.to_vec())
        .unwrap_or_default();
    let tool_choice = match req.get("tool_choice") {
        Some(JsonValue::String(s)) => Some(s.clone()),
        Some(JsonValue::Null) | None => None,
        Some(_) => Some("object".to_string()),
    };
    let enable_thinking = req
        .get("chat_template_kwargs")
        .and_then(|k| k.get("enable_thinking"))
        .and_then(|v| v.as_bool())
        .or_else(|| req.get("enable_thinking").and_then(|v| v.as_bool()))
        .unwrap_or(!cfg.no_think);
    let max_tokens = req
        .get("max_completion_tokens")
        .or_else(|| req.get("max_tokens"))
        .and_then(|v| v.as_f64())
        .map(|x| x.max(1.0) as usize)
        .unwrap_or(2048);
    let temperature = req
        .get("temperature")
        .and_then(|v| v.as_f64())
        .map(|x| x as f32)
        .unwrap_or(0.0);
    let top_p = req
        .get("top_p")
        .and_then(|v| v.as_f64())
        .map(|x| x as f32)
        .unwrap_or(1.0);
    let repetition_penalty = req
        .get("repetition_penalty")
        .and_then(|v| v.as_f64())
        .map(|x| x as f32)
        .unwrap_or(1.0)
        .clamp(1.0, 2.0);
    let presence_penalty = req
        .get("presence_penalty")
        .and_then(|v| v.as_f64())
        .map(|x| x as f32)
        .unwrap_or(0.0)
        .clamp(-2.0, 2.0);
    let mut stop = Vec::new();
    match req.get("stop") {
        Some(JsonValue::String(s)) if !s.is_empty() => stop.push(s.clone()),
        Some(JsonValue::Array(a)) => {
            for x in a {
                if let Some(s) = x.as_str() {
                    if !s.is_empty() {
                        stop.push(s.to_string());
                    }
                }
            }
        }
        _ => {}
    }
    let stream = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let include_usage = req
        .get("stream_options")
        .and_then(|v| v.get("include_usage"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let model = req
        .get("model")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(&cfg.model_id)
        .to_string();
    Ok((
        ChatRequest {
            model,
            messages,
            tools,
            tool_choice,
            enable_thinking,
            max_tokens,
            temperature,
            top_p,
            repetition_penalty,
            presence_penalty,
            stop,
        },
        stream,
        include_usage,
    ))
}

fn handle_chat(
    req_body: &[u8],
    stream: &mut TcpStream,
    job_tx: &Sender<Job>,
    cfg: &ServerConfig,
) {
    let (req, stream_flag, include_usage) = match parse_chat_request(req_body, cfg) {
        Ok(x) => x,
        Err(e) => {
            write_json(stream, "400 Bad Request", &error_json(&e));
            return;
        }
    };
    let model = req.model.clone();
    let (ev_tx, ev_rx): (Sender<WorkerEvent>, Receiver<WorkerEvent>) = mpsc::channel();
    let cancel = Arc::new(AtomicBool::new(false));
    if job_tx
        .send(Job {
            req,
            ev_tx,
            cancel: cancel.clone(),
        })
        .is_err()
    {
        write_json(stream, "503 Service Unavailable", &error_json("worker unavailable"));
        return;
    }
    let _ = stream.set_nodelay(true);
    let created = now_unix();
    let completion_id = format!("chatcmpl-nemotron-{:x}", now_ms_seed());

    if stream_flag {
        let headers = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\n{}X-Accel-Buffering: no\r\nConnection: close\r\n\r\n",
            CORS
        );
        if stream.write_all(headers.as_bytes()).is_err() {
            cancel.store(true, Ordering::Relaxed);
            return;
        }
        let _ = stream.flush();
        let role = format_sse_chunk(&completion_id, &model, created, "{\"role\":\"assistant\"}", None, None);
        if !write_sse_line(stream, &role) {
            cancel.store(true, Ordering::Relaxed);
            return;
        }
        let mut tool_index = 0usize;
        let mut last_ping = Instant::now();
        loop {
            match ev_rx.recv_timeout(Duration::from_millis(100)) {
                Ok(WorkerEvent::Delta(ev)) => {
                    if peer_closed(stream) {
                        cancel.store(true, Ordering::Relaxed);
                        return;
                    }
                    let delta = match ev {
                        DeltaEvent::Reasoning(s) => format_reasoning_delta(&s),
                        DeltaEvent::Content(s) => format_content_delta(&s),
                        DeltaEvent::ToolCall(tc) => {
                            let d = format_tool_call_delta(tool_index, &tc);
                            tool_index += 1;
                            d
                        }
                    };
                    let chunk = format_sse_chunk(&completion_id, &model, created, &delta, None, None);
                    if !write_sse_line(stream, &chunk) {
                        cancel.store(true, Ordering::Relaxed);
                        return;
                    }
                    last_ping = Instant::now();
                }
                Ok(WorkerEvent::Done {
                    finish_reason,
                    prompt_tokens,
                    completion_tokens,
                    cached_tokens,
                }) => {
                    let usage = Usage {
                        prompt_tokens,
                        completion_tokens,
                        cached_tokens,
                    };
                    let final_chunk = format_sse_chunk(
                        &completion_id,
                        &model,
                        created,
                        "{}",
                        Some(&finish_reason),
                        Some(&usage),
                    );
                    if !write_sse_line(stream, &final_chunk) {
                        cancel.store(true, Ordering::Relaxed);
                        return;
                    }
                    if include_usage {
                        let uc = format_sse_usage_chunk(&completion_id, &model, created, &usage);
                        if !write_sse_line(stream, &uc) {
                            cancel.store(true, Ordering::Relaxed);
                            return;
                        }
                    }
                    let _ = stream.write_all(b"data: [DONE]\n\n");
                    let _ = stream.flush();
                    return;
                }
                Ok(WorkerEvent::Error(msg)) => {
                    let err = error_json(&msg);
                    let _ = stream.write_all(format!("data: {}\n\n", err).as_bytes());
                    let _ = stream.write_all(b"data: [DONE]\n\n");
                    let _ = stream.flush();
                    return;
                }
                Err(RecvTimeoutError::Timeout) => {
                    if peer_closed(stream) {
                        cancel.store(true, Ordering::Relaxed);
                        return;
                    }
                    if last_ping.elapsed() > Duration::from_secs(3) {
                        if stream.write_all(b": keep-alive\n\n").is_err() {
                            cancel.store(true, Ordering::Relaxed);
                            return;
                        }
                        let _ = stream.flush();
                        last_ping = Instant::now();
                    }
                }
                Err(RecvTimeoutError::Disconnected) => {
                    let err = error_json("worker terminated");
                    let _ = stream.write_all(format!("data: {}\n\n", err).as_bytes());
                    let _ = stream.write_all(b"data: [DONE]\n\n");
                    let _ = stream.flush();
                    return;
                }
            }
        }
    }

    // Non-streaming: collect deltas until Done/Error.
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tool_calls: Vec<ToolCall> = Vec::new();
    loop {
        match ev_rx.recv_timeout(Duration::from_millis(200)) {
            Ok(WorkerEvent::Delta(ev)) => match ev {
                DeltaEvent::Reasoning(s) => reasoning.push_str(&s),
                DeltaEvent::Content(s) => content.push_str(&s),
                DeltaEvent::ToolCall(tc) => tool_calls.push(tc),
            },
            Ok(WorkerEvent::Done {
                finish_reason,
                prompt_tokens,
                completion_tokens,
                cached_tokens,
            }) => {
                let usage = Usage {
                    prompt_tokens,
                    completion_tokens,
                    cached_tokens,
                };
                let body = format_chat_completion_json(
                    &completion_id,
                    &model,
                    created,
                    &reasoning,
                    &content,
                    &tool_calls,
                    &finish_reason,
                    &usage,
                );
                write_json(stream, "200 OK", &body);
                return;
            }
            Ok(WorkerEvent::Error(msg)) => {
                write_json(stream, "500 Internal Server Error", &error_json(&msg));
                return;
            }
            Err(RecvTimeoutError::Timeout) => {
                if peer_closed(stream) {
                    cancel.store(true, Ordering::Relaxed);
                    return;
                }
            }
            Err(RecvTimeoutError::Disconnected) => {
                write_json(stream, "500 Internal Server Error", &error_json("worker terminated"));
                return;
            }
        }
    }
}

fn now_ms_seed() -> u64 {
    let t = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(1);
    let c = COUNTER.fetch_add(1, Ordering::Relaxed);
    t ^ (c.wrapping_mul(0x9e3779b97f4a7c15))
}

static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

// ---------------------------------------------------------------------------
// Endpoints / connection dispatch
// ---------------------------------------------------------------------------

fn health_json(snap: &MetricsSnapshot) -> String {
    format!(
        "{{\"status\":\"ok\",\"model\":{},\"state\":{},\"ready\":true,\"swap_bytes\":{},\"rss_mb\":{:.1},\"uptime_s\":{:.1}}}",
        json_escape(&snap.model),
        json_escape(&snap.phase),
        snap.swap_bytes,
        snap.rss_mb,
        snap.uptime_s
    )
}

fn models_json(cfg: &ServerConfig) -> String {
    format!(
        "{{\"object\":\"list\",\"data\":[{{\"id\":{},\"object\":\"model\",\"created\":{},\"owned_by\":\"npu-local\"}}]}}",
        json_escape(&cfg.model_id),
        now_unix()
    )
}

fn handle_connection(
    mut stream: TcpStream,
    job_tx: Sender<Job>,
    snapshot: Arc<RwLock<MetricsSnapshot>>,
    start: Instant,
    cfg: ServerConfig,
) {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(120)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(120)));
    let req = match read_http_request(&mut stream) {
        Ok(r) => r,
        Err(_) => return,
    };
    let path = req.path.split('?').next().unwrap_or("/");
    match (req.method.as_str(), path) {
        ("OPTIONS", _) => {
            let _ = stream.write_all(
                format!(
                    "HTTP/1.1 204 No Content\r\nContent-Length: 0\r\n{}\r\n",
                    CORS
                )
                .as_bytes(),
            );
            let _ = stream.flush();
        }
        ("GET", "/health") | ("GET", "/v1/health") => {
            let mut snap = read_snap(&snapshot);
            refresh_live_fields(&mut snap, start);
            write_json(&mut stream, "200 OK", &health_json(&snap));
        }
        ("GET", "/metrics") => {
            let mut snap = read_snap(&snapshot);
            refresh_live_fields(&mut snap, start);
            write_json(&mut stream, "200 OK", &snap.to_json_string());
        }
        ("GET", "/v1/models") | ("GET", "/models") => {
            write_json(&mut stream, "200 OK", &models_json(&cfg));
        }
        ("GET", "/") => {
            let body = format!(
                "{{\"status\":\"ok\",\"service\":\"nemotron-npu\",\"model\":{},\"endpoints\":[\"/health\",\"/metrics\",\"/v1/models\",\"/v1/chat/completions\"]}}",
                json_escape(&cfg.model_id)
            );
            write_json(&mut stream, "200 OK", &body);
        }
        ("POST", "/v1/chat/completions") | ("POST", "/chat/completions") => {
            handle_chat(&req.body, &mut stream, &job_tx, &cfg);
        }
        _ => {
            write_json(&mut stream, "404 Not Found", &error_json("not found"));
        }
    }
}

/// Run the server. Blocks forever (or returns a bind/load error).
pub fn serve(cfg: ServerConfig) -> Result<(), String> {
    if std::env::var("NEMOTRON_SPIN_US").is_err() {
        std::env::set_var("NEMOTRON_SPIN_US", "1500");
    }
    let t0 = Instant::now();
    let tk = Tokenizer::load(&cfg.tokenizer_path).map_err(|e| format!("tokenizer: {e}"))?;
    let t_vocab = Instant::now();
    let vocab_index = Arc::new(VocabIndex::from_tokenizer(&tk, 131_072));
    eprintln!(
        "nemotron_server: grammar vocab index built in {:.2} ms",
        t_vocab.elapsed().as_secs_f64() * 1000.0
    );
    let mut model = Model::load(&cfg.model_path)?;
    model.set_prefill_backend(cfg.prefill_backend);
    let backend_label = model.prefill_backend_name().to_string();
    eprintln!(
        "nemotron_server: model loaded in {:.2}s model_id={} prefill_backend={} rss_mb={:.1} swap_bytes={}",
        t0.elapsed().as_secs_f64(),
        cfg.model_id,
        backend_label,
        current_rss_mb(),
        swap_bytes()
    );

    let snapshot = Arc::new(RwLock::new(MetricsSnapshot::new(&cfg.model_id)));
    write_snap(&snapshot, |s| s.prefill_backend = backend_label);
    let model_fp = crate::nvme_cache::model_fingerprint_from_path(&cfg.model_path)
        .map_err(|e| format!("model fingerprint: {e}"))?;
    let disk_cache = if cfg.disk_cache_gb > 0.0 {
        let cap = (cfg.disk_cache_gb * 1024.0 * 1024.0 * 1024.0) as u64;
        match crate::nvme_cache::NvmePrefixCache::new(&cfg.disk_cache_dir, cap) {
            Ok(c) => {
                eprintln!(
                    "nemotron_server: disk cache dir={} entries={} cap={:.1} GB model_fp={:#018x}",
                    cfg.disk_cache_dir.display(),
                    c.entry_count(),
                    cfg.disk_cache_gb,
                    model_fp
                );
                Some(c)
            }
            Err(e) => {
                eprintln!("nemotron_server: disk cache disabled ({e})");
                None
            }
        }
    } else {
        eprintln!("nemotron_server: disk cache disabled (--disk-cache-gb 0)");
        None
    };
    if let Some(dc) = disk_cache.as_ref() {
        write_snap(&snapshot, |s| {
            s.disk_cache_entries = dc.entry_count() as u64;
            s.disk_cache_mb = dc.disk_usage_bytes() as f64 / (1024.0 * 1024.0);
        });
    }
    let power_mon = Arc::new(Mutex::new(PowerMonitor::new(cfg.power_mode)));
    {
        let pst = {
            let mut pm = power_mon.lock().unwrap_or_else(|e| e.into_inner());
            pm.poll_now()
        };
        write_snap(&snapshot, |s| {
            s.power_state = pst.state_str().to_string();
            s.temp_c = pst.temp_c as f64;
            s.low_cpu_wait = pst.low_cpu_wait;
        });
        eprintln!(
            "nemotron_server: power mode={} state={} temp_c={:.1} low_cpu_wait={}",
            cfg.power_mode.as_str(),
            pst.state_str(),
            pst.temp_c,
            pst.low_cpu_wait
        );
    }
    {
        let pm = power_mon.clone();
        let snap = snapshot.clone();
        std::thread::Builder::new()
            .name("power-monitor".into())
            .spawn(move || loop {
                let st = {
                    let mut p = pm.lock().unwrap_or_else(|e| e.into_inner());
                    p.poll(Instant::now())
                };
                write_snap(&snap, |s| {
                    s.power_state = st.state_str().to_string();
                    s.temp_c = st.temp_c as f64;
                    s.low_cpu_wait = st.low_cpu_wait;
                });
                std::thread::sleep(Duration::from_secs(1));
            })
            .map_err(|e| format!("spawn power monitor: {e}"))?;
    }
    let start = Instant::now();
    let (job_tx, job_rx) = mpsc::channel::<Job>();
    let seed = now_ms_seed().max(1);

    // Dedicated single NPU inference worker thread.
    let worker_cfg = cfg.clone();
    let worker_snap = snapshot.clone();
    let disk_cache_for_worker = disk_cache;
    let power_for_worker = power_mon.clone();
    std::thread::Builder::new()
        .name("npu-worker".into())
        .spawn(move || {
            let sched_max_k = worker_cfg.spec_draft.clamp(2, 5);
            let mut bandit = SpecBandit::new(sched_max_k);
            if let Some(p) = SpecBandit::default_calib_path() {
                bandit = bandit.with_calib_path(p);
                bandit.load_calibration();
            }
            let mut worker = Worker {
                model,
                tk,
                cache: {
                    let mut c = PrefixCache::new(worker_cfg.cache_slots, worker_cfg.max_ctx);
                    c.set_kv_budget_mb(worker_cfg.kv_budget_mb);
                    if let Some(dc) = disk_cache_for_worker {
                        c.set_disk_cache(dc, model_fp);
                    }
                    c
                },
                cfg: worker_cfg,
                snapshot: worker_snap,
                start,
                last_expert_counts: [0u32; 128],
                rng: seed | 1,
                matcher: VarlenMatcher::new(),
                bandit,
                global_index: GlobalSuffixIndex::new(),
                power: power_for_worker,
                vocab: vocab_index,
            };
            for job in job_rx {
                worker.process(job);
            }
        })
        .map_err(|e| format!("spawn worker: {e}"))?;

    if cfg.hud {
        let hud_snap = snapshot.clone();
        let hud_start = start;
        let cfg_id = cfg.model_id.clone();
        std::thread::Builder::new()
            .name("npu-hud".into())
            .spawn(move || loop {
                let mut snap = read_snap(&hud_snap);
                refresh_live_fields(&mut snap, hud_start);
                if snap.model.is_empty() {
                    snap.model = cfg_id.clone();
                }
                let frame = crate::hud::render_hud(
                    &snap,
                    &crate::hud::HudHistory::default(),
                    104,
                    true,
                );
                eprint!("\x1b[2J\x1b[H{}\n", frame);
                std::thread::sleep(Duration::from_millis(250));
            })
            .ok();
    }

    let addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = TcpListener::bind(&addr).map_err(|e| format!("bind {addr}: {e}"))?;
    eprintln!(
        "nemotron_server: listening on http://{} (model={}, max_ctx={}, cache_slots={}, no_think={})",
        addr, cfg.model_id, cfg.max_ctx, cfg.cache_slots, cfg.no_think
    );
    for conn in listener.incoming() {
        let stream = match conn {
            Ok(s) => s,
            Err(_) => continue,
        };
        let tx = job_tx.clone();
        let snap = snapshot.clone();
        let cfg_c = cfg.clone();
        let _ = std::thread::Builder::new()
            .name("http-conn".into())
            .spawn(move || handle_connection(stream, tx, snap, start, cfg_c));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sse_chunks_and_tool_call_format() {
        let usage = Usage {
            prompt_tokens: 12,
            completion_tokens: 5,
            cached_tokens: 8,
        };
        let tc = ToolCall {
            id: "call_abc".into(),
            name: "get_weather".into(),
            arguments: "{\"city\":\"Paris\"}".into(),
            arguments_json: JsonValue::Object(vec![(
                "city".into(),
                JsonValue::String("Paris".into()),
            )]),
        };
        let delta = format_tool_call_delta(0, &tc);
        let chunk = format_sse_chunk(
            "chatcmpl-test",
            DEFAULT_MODEL_ID,
            123,
            &delta,
            Some("tool_calls"),
            Some(&usage),
        );
        let parsed = parse(chunk.as_bytes()).expect("valid chunk JSON");
        assert_eq!(
            parsed.get("object").and_then(|v| v.as_str()),
            Some("chat.completion.chunk")
        );
        let choice = &parsed.get("choices").and_then(|v| v.as_arr()).unwrap()[0];
        assert_eq!(
            choice.get("finish_reason").and_then(|v| v.as_str()),
            Some("tool_calls")
        );
        let tcj = &choice
            .get("delta")
            .and_then(|d| d.get("tool_calls"))
            .and_then(|a| a.as_arr())
            .unwrap()[0];
        assert_eq!(tcj.get("type").and_then(|v| v.as_str()), Some("function"));
        assert_eq!(
            tcj.get("function").and_then(|f| f.get("name")).and_then(|v| v.as_str()),
            Some("get_weather")
        );
        let u = parsed.get("usage").unwrap();
        assert_eq!(u.get("total_tokens").and_then(|v| v.as_f64()), Some(17.0));
        assert_eq!(
            u.get("prompt_tokens_details")
                .and_then(|d| d.get("cached_tokens"))
                .and_then(|v| v.as_f64()),
            Some(8.0)
        );
        assert_eq!(format_sse_event(&chunk), format!("data: {}\n\n", chunk));
        assert_eq!(format_sse_usage_chunk("x", "m", 1, &usage).contains("\"choices\":[]"), true);
        // reasoning + content delta framing
        let r = format_reasoning_delta("think\n");
        let p = parse(r.as_bytes()).unwrap();
        assert_eq!(p.get("reasoning_content").and_then(|v| v.as_str()), Some("think\n"));
        let c = format_content_delta("hi \"there\"");
        let p = parse(c.as_bytes()).unwrap();
        assert_eq!(p.get("content").and_then(|v| v.as_str()), Some("hi \"there\""));
    }

    #[test]
    fn nonstream_tool_response_format() {
        let usage = Usage {
            prompt_tokens: 10,
            completion_tokens: 4,
            cached_tokens: 6,
        };
        let tc = ToolCall {
            id: "call_xyz".into(),
            name: "read_file".into(),
            arguments: "{\"path\":\"a.rs\"}".into(),
            arguments_json: JsonValue::Object(vec![("path".into(), JsonValue::String("a.rs".into()))]),
        };
        let body = format_chat_completion_json(
            "chatcmpl-1",
            DEFAULT_MODEL_ID,
            42,
            "reason",
            "",
            &[tc],
            "tool_calls",
            &usage,
        );
        let v = parse(body.as_bytes()).expect("valid completion JSON");
        let choice = &v.get("choices").and_then(|c| c.as_arr()).unwrap()[0];
        assert_eq!(choice.get("finish_reason").and_then(|x| x.as_str()), Some("tool_calls"));
        let msg = choice.get("message").unwrap();
        assert_eq!(msg.get("role").and_then(|x| x.as_str()), Some("assistant"));
        assert_eq!(msg.get("reasoning_content").and_then(|x| x.as_str()), Some("reason"));
        assert!(msg.get("content").map(|x| x.is_null()).unwrap_or(false));
        let calls = msg.get("tool_calls").and_then(|x| x.as_arr()).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(
            calls[0].get("function").and_then(|f| f.get("name")).and_then(|x| x.as_str()),
            Some("read_file")
        );
        let u = v.get("usage").unwrap();
        assert_eq!(
            u.get("prompt_tokens_details").and_then(|d| d.get("cached_tokens")).and_then(|x| x.as_f64()),
            Some(6.0)
        );
    }

    #[test]
    fn metrics_snapshot_json_roundtrip() {
        let mut s = MetricsSnapshot::new(DEFAULT_MODEL_ID);
        s.phase = "decode".into();
        s.decode_tok_s = 26.15;
        s.effective_gb_s = 49.7;
        s.swap_bytes = 0;
        s.total_requests = 3;
        s.cache_hits = 2;
        s.cache_misses = 1;
        s.prefill_done = 128;
        s.prefill_total = 512;
        s.active_slot = Some(1);
        s.last_preview = "hello".into();
        s.spec_accepted = 81;
        s.spec_drafted = 87;
        s.spec_accept_rate = 81.0 / 87.0;
        s.power_state = "battery".into();
        s.temp_c = 47.5;
        s.low_cpu_wait = true;
        s.stages_us = StagesUs {
            mamba_npu: 13000.0,
            mamba_cpu: 1000.0,
            moe_route: 500.0,
            moe_npu: 16000.0,
            moe_cpu: 700.0,
            attn_npu: 2400.0,
            attn_cpu: 100.0,
            lm_head: 4000.0,
            total: 38000.0,
        };
        s.expert_counts[7] = 42;
        s.slots.push(SlotMetrics {
            id: 0,
            tokens: 4096,
            pinned: true,
            hits: 3,
            evictions: 0,
            checkpoint_tokens: 4096,
            checkpoint_count: 2,
            kv_mb: 96.0,
            mamba_mb: 48.0,
            last_used_ms: 123456,
        });
        let js = s.to_json_string();
        let p = MetricsSnapshot::from_json_str(&js).expect("parse snapshot");
        assert_eq!(p.model, s.model);
        assert_eq!(p.phase, "decode");
        assert_eq!(p.active_slot, Some(1));
        assert_eq!(p.prefill_done, 128);
        assert_eq!(p.expert_counts[7], 42);
        assert_eq!(p.slots.len(), 1);
        assert!(p.slots[0].pinned);
        assert_eq!(p.slots[0].tokens, 4096);
        assert!((p.stages_us.moe_npu - 16000.0).abs() < 1e-9);
        assert_eq!(p.cache_hits, 2);
        assert_eq!(p.last_preview, "hello");
        assert_eq!(p.spec_accepted, 81);
        assert_eq!(p.spec_drafted, 87);
        assert!((p.spec_accept_rate - 81.0 / 87.0).abs() < 1e-9);
        assert_eq!(p.power_state, "battery");
        assert!((p.temp_c - 47.5).abs() < 1e-9);
        assert!(p.low_cpu_wait);
    }

    #[test]
    fn stop_sequence_channel_holds_back_partial_match() {
        let stops = vec!["STOP".to_string()];
        let mut ch = TextChannel::new();
        let mut stop_hit = false;
        let mut out = Vec::new();
        ch.push("hello ST", &stops, 4, &mut out, &mut stop_hit);
        assert_eq!(out.concat(), "hell");
        assert!(!stop_hit);
        ch.push("OP world", &stops, 4, &mut out, &mut stop_hit);
        assert!(stop_hit);
        assert_eq!(out.concat(), "hello ");
        ch.flush(&mut out, true);
        assert_eq!(out.concat(), "hello ");
    }
}
