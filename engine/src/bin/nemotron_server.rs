//! Non-blocking OpenAI-compatible HTTP/SSE server for Nemotron-Cascade-3-30B-A3B.

use std::path::PathBuf;

use nemotron_npu::power::PowerMode;
use nemotron_npu::server::{
    serve, ServerConfig, DEFAULT_CACHE_SLOTS, DEFAULT_MAX_CTX, SERVER_MODEL_FILE,
    SERVER_TOKENIZER_FILE,
};

fn parse_args() -> Result<ServerConfig, String> {
    let root = std::env::var("NEMOTRON_ROOT").unwrap_or_else(|_| ".".to_string());
    let mut cfg = ServerConfig::default();
    cfg.model_path = PathBuf::from(format!("{root}/{SERVER_MODEL_FILE}"));
    cfg.tokenizer_path = PathBuf::from(format!("{root}/{SERVER_TOKENIZER_FILE}"));
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut need = |flag: &str| -> Result<String, String> {
            it.next().ok_or_else(|| format!("missing value for {flag}"))
        };
        match arg.as_str() {
            "--model" => cfg.model_path = PathBuf::from(need("--model")?),
            "--tokenizer" => cfg.tokenizer_path = PathBuf::from(need("--tokenizer")?),
            "--host" => cfg.host = need("--host")?,
            "--port" => {
                cfg.port = need("--port")?
                    .parse()
                    .map_err(|_| "bad --port".to_string())?
            }
            "--cache-slots" => {
                cfg.cache_slots = need("--cache-slots")?
                    .parse()
                    .map_err(|_| "bad --cache-slots".to_string())?
            }
            "--max-ctx" => {
                cfg.max_ctx = need("--max-ctx")?
                    .parse()
                    .map_err(|_| "bad --max-ctx".to_string())?
            }
            "--kv-budget-mb" => {
                cfg.kv_budget_mb = need("--kv-budget-mb")?
                    .parse()
                    .map_err(|_| "bad --kv-budget-mb".to_string())?
            }
            "--sparse-threshold" => {
                cfg.sparse_threshold = need("--sparse-threshold")?
                    .parse()
                    .map_err(|_| "bad --sparse-threshold".to_string())?
            }
            "--sparse-pages" => {
                cfg.sparse_pages = need("--sparse-pages")?
                    .parse()
                    .map_err(|_| "bad --sparse-pages".to_string())?
            }
            "--disk-cache-dir" => {
                cfg.disk_cache_dir = PathBuf::from(need("--disk-cache-dir")?)
            }
            "--disk-cache-gb" => {
                cfg.disk_cache_gb = need("--disk-cache-gb")?
                    .parse()
                    .map_err(|_| "bad --disk-cache-gb".to_string())?;
                if cfg.disk_cache_gb < 0.0 {
                    cfg.disk_cache_gb = 0.0;
                }
            }
            "--model-id" => cfg.model_id = need("--model-id")?,
            "--no-think" => cfg.no_think = true,
            "--no-grammar" => cfg.no_grammar = true,
            "--hud" => cfg.hud = true,
            "--speculative" => cfg.speculative = true,
            "--no-speculative" => cfg.speculative = false,
            "--power-mode" => {
                cfg.power_mode = PowerMode::parse(&need("--power-mode")?)?;
            }
            "--prefill-backend" => {
                cfg.prefill_backend = nemotron_npu::igpu::PrefillBackend::parse(&need("--prefill-backend")?)?;
            }
            "--spec-draft" => {
                let n: usize = need("--spec-draft")?
                    .parse()
                    .map_err(|_| "bad --spec-draft".to_string())?;
                cfg.spec_draft = n.min(5);
                if cfg.spec_draft == 0 {
                    cfg.speculative = false;
                }
            }
            "-h" | "--help" => {
                return Err("usage: nemotron_server [--model nnpu] [--tokenizer tokenizer.json] [--host 127.0.0.1] [--port 8080] [--cache-slots 4] [--max-ctx 32768] [--kv-budget-mb 3600] [--sparse-threshold 32768] [--sparse-pages 256] [--disk-cache-dir ~/.cache/nemotron-npu/prefix_cache] [--disk-cache-gb 8.0] [--no-think] [--no-grammar] [--hud] [--spec-draft 0..5] [--power-mode auto|ac|battery] [--prefill-backend auto|igpu|npu] [--no-speculative]".into());
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }
    if cfg.cache_slots == 0 {
        cfg.cache_slots = DEFAULT_CACHE_SLOTS;
    }
    if cfg.max_ctx < 512 {
        cfg.max_ctx = DEFAULT_MAX_CTX;
    }
    Ok(cfg)
}

fn main() {
    let cfg = match parse_args() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("nemotron_server: {e}");
            std::process::exit(2);
        }
    };
    if let Err(e) = serve(cfg) {
        eprintln!("nemotron_server: ERROR: {e}");
        std::process::exit(1);
    }
}
