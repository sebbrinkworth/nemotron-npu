# nemotron-npu

[![CI](https://github.com/sebbrinkworth/nemotron-npu/actions/workflows/ci.yml/badge.svg)](https://github.com/sebbrinkworth/nemotron-npu/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Ultra-minimal, clean-room, bare-metal Rust inference engine for **`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`** running directly on **Intel Lunar Lake NPU 4 (`/dev/accel/accel0`)**.

- **Zero OpenVINO** · **Zero Intel UMD / Level Zero** · **Zero SHAVE ELFs** · **Zero proprietary firmware** · **Zero swap**
- **Single Rust crate dependency:** `libc = "0.2"` (pure Rust 2021 stdlib + stock Linux `intel_vpu` DRM ioctls)
- **Full 52-layer hybrid SSM-MoE-Attention:** 23 Mamba-2 + 23 MoE (`relu2`, 128 routed experts top-6 + 1 shared expert) + 6 NoPE GQA attention layers (`32 Q / 2 KV`, `head_dim = 128`)
- **Resident footprint:** `15.81 GiB` packed weights (`nemotron-cascade3.nnpu`), `3 KB/tok` INT8 KV cache + `47.6 MB` FP32 Mamba-2 state per slot → **32K–64K context** on a 30 GiB Lunar Lake laptop with `0 B` swap.

---

## Verified Hardware Results (Core Ultra 9 288V, Lunar Lake NPU 4000)

All measurements taken on real `/dev/accel/accel0` hardware, serialized with `flock` and bounded under `systemd-run --user --scope -p MemoryHigh=20G -p MemoryMax=23G -p MemorySwapMax=0` (`swap_bytes == 0` everywhere):

### Quantization & Engine Frontier (`nemotron-cascade3*.nnpu`)

| Pack | Active GB/tok | `M=1` Decode (e2e / 4K warm) | Lossless Spec (`M≤4` code-edit) | Prefill (256 / 4K / 16K) | 16K Decode | `cos_sim` | 4K & 16K NIAH (`739184`) |
|---|---:|---:|---:|---|---:|---:|:---:|
| Baseline `A_FP16` (`nemotron-cascade3.nnpu`) | 2.550 | 26.29 / 28.99 tok/s | — | 196.9 / 189.3 / 139.9 tok/s | 26.13 tok/s | 0.9718 | OK |
| **Pack A (`h64-shlm`)** — `H64s+MSE` on Routed/Shared/`lm_head` | 2.145 | 28.58 / 32.18 tok/s | — | 189.8 / 192.9 / 139.7 tok/s | 28.93 tok/s | **0.9752** | OK |
| **Pack B (`h64-turbo`, default)** — + middle 19 Mamba `in_proj` `H64s+MSE` | **1.882** | **32.47 / 34.72 tok/s** | **`46.71 tok/s`** (`93.1%` accept, **128/128 bit-identical**) | **198.5 / 192.3 / 142.4 tok/s** | **30.89 tok/s** | 0.9712 | **OK** |

### `pi-autoresearch` Hillclimbing Loops (5 Loops, 5 Tracks)

- **Loop #1 (NPU 4 Kernels — [`docs/loop1_auto_log.jsonl`](docs/loop1_auto_log.jsonl)):** `11.21` → **`37.20 tok/s`** synthetic (`666.6 tok/s` `M=32` prefill, `cos_sim = 0.999999974`) via fused heterogeneous MoE blobs (6 routed + 1 shared in one execute) and slice-resident bulk KG table DMAs.
- **Loop #2 (52L Real-Weight E2E — [`docs/loop2_auto_log.jsonl`](docs/loop2_auto_log.jsonl)):** `24.20` → **`26.15 tok/s`** decode, `63.01` → **`83.20 tok/s`** prefill, `20.23` → **`23.66 tok/s`** 16K decode.
- **Loop #3 (Track 1 NPU Saturation — [`docs/loop3_track1_log.jsonl`](docs/loop3_track1_log.jsonl)):** FP16 F16C MoE router (`547 → 367 µs`), active-layer-only weight BO handles, and physical roofline proof (`~55 µs` fixed firmware overhead × 107 sequential commands + `2.55 GB / 90 GB/s`).
- **Loop #4 (Track 3 Prefill Rocket — [`docs/loop4_prefill_log.jsonl`](docs/loop4_prefill_log.jsonl)):** 2D result DMA (`num_dim=1`) unlocking `M=64` dense/expert & `M=128` shared blobs + `W=256` 12-bucket variable-M MoE (`{1..64}`) + L1d-local Mamba scan + tiled Flash-GQA → **`83.2 → 198.5 tok/s`** prefill (**2.39×** faster; 16K prefill `63.1 → 142.4 tok/s`).
- **Loop #5 (Track 2 `H64s+MSE` + Track 4 Lossless Speculation + Track 5 AVX-VNNI GQA — [`docs/loop5_packb_log.jsonl`](docs/loop5_packb_log.jsonl)):** Signed Block Walsh-Hadamard `H64s` + 21-step MSE-optimal per-OC INT4 + homogeneous I4 MoE depth-3 wide chunks (`320/448`) + AVX-VNNI GQA + lossless prompt-lookup `M=2..4` verification with exact Mamba-2 rollback → **`32.47 / 34.72 tok/s` pure `M=1`**, **`30.89 tok/s` at 16K context**, and **`46.71 tok/s` bit-for-bit identical lossless speculative code editing** (`1.478×` over `M=1`).

### Wave 5A — `neuralsplice` #1 & #2

- **`SpecBandit` adaptive `tokens/ms` speculation + loop safety (`spec.rs`, server + CLI):**
  - Current-prompt exact suffix match has priority; `GlobalSuffixIndex` is consulted only when the current prompt has no `>= 3`-token match.
  - Discounted-EWMA bandit over `K ∈ 0..=5` maximizes expected `tokens_emitted / round_ms`, capped by match length (`<3 → 0`, `3 → ≤3`, `4–5 → ≤4`, `≥6 → ≤5`).
  - Exponential backoff (`1, 2, 4, 8, 16, 32` rounds, `K=0`) after 2 consecutive zero-accept verify rounds; reset immediately on any accept or strong `match_len >= 6`.
  - Repetition-loop veto (`p ∈ 1..=8`, tail `≥ 3p` repeated) forces `K=0` immediately.
  - `round_ms[0..=5]` calibration persisted to `$HOME/.cache/nemotron-npu/spec_calib.json` (plain JSON, graceful ignore on error).
  - Verified on `h64-turbo` on the 40-line Rust code-edit prompt (`max_tokens=128`, `temperature=0`): **`31.82 → 44.46 tok/s` (`1.40×`)**, **97.8% acceptance** (`89/91`), **128/128 tokens bit-for-bit identical** vs `--spec-draft 0`; creative QA prompt `32.35 → 32.28 tok/s` with **54/54 tokens bit-identical** (zero regression).
- **Laptop battery & thermal-aware mode (`power.rs`, `drm.rs`, `server.rs`, `hud.rs`):**
  - `--power-mode auto|ac|battery` (server + CLI; `NEMOTRON_POWER_MODE` in `start_nemotron_server.sh`). Polls `/sys/class/power_supply/*` and `/sys/class/thermal/thermal_zone*/temp` every 5 s.
  - On battery or thermal (`≥ 80 °C`, `NEMOTRON_THERMAL_C`): sets `drm::LOW_CPU_WAIT` to cap turbo busy-wait spin to **30 µs** before falling back to IRQ `DRM_IOCTL_IVPU_BO_WAIT`, and defers intermediate 2048-stride NVMe cache writes (keeps system-prompt boundary + prompt-end saves). Token outputs are bit-identical in every mode.
  - Exposed in `GET /metrics` (`power_state: "ac"|"battery"|"thermal"`, `temp_c`, `low_cpu_wait`) and as a `Power` badge in `npu_top` HUD.
  - `--e2e-bench` always runs in AC/performance mode unless `--power-mode battery` is passed, so benchmark numbers stay deterministic when unplugged.
  - Observed on this laptop: on battery (`BAT1 Discharging`, `ACAD online=0`), max thermal zone `60.1 °C` → `power_state="battery"`, `low_cpu_wait=true`; after AC was plugged in (`BAT1 Charging`, `ACAD online=1`) it flipped to `power_state="ac"`, `low_cpu_wait=false`. Battery-mode QA run produced 54/54 bit-identical tokens vs AC with `swap_bytes=0`.
- **`B-Imat` audit:** repacked weights match `fast_nemotron.c` nearly bit-for-bit (only `171 / 578,560` rows differ by FP32 tie rounding, max 35 rows on `output.weight`), but the NPU runtime (FP16 activations between kernels) measures `cos_sim = 0.96598` vs the CPU FP32 simulation's `0.97475` and is below `h64-turbo` (`0.971183`). `h64-turbo` therefore remains the default pack; `weights/nemotron-cascade3-h64-turbo-imat.nnpu` is retained for reference.
- **Wave 5A verification (on `/dev/accel/accel0`, `swap_bytes=0` everywhere):** `cargo test --release` **73/73 pass, 0 warnings**; `h64-turbo` `--e2e-bench` `cos_sim=0.971183`, `decode=31.99 tok/s`, `prefill=110.2 tok/s`; NIAH 16K prefill `139.0 tok/s`, decode `18.9 tok/s`, recall `"739184"` OK; NIAH 64K (`--max-ctx 1048576 --sparse-threshold 32768 --sparse-pages 256`) prefill `88.8 tok/s`, decode `3.25 tok/s`, recall `"739184"` OK, peak RSS `1108 MB`.

### Wave 6 — `xkv-bridge` (Arc 140V iGPU Vulkan 1.4 Cooperative-Matrix Prefill → NPU 4 Decode)

- **Zero extra crates:** `engine/src/igpu.rs` dynamically `dlopen`s `libvulkan.so.1` via `libc`; loads gracefully absent Vulkan by falling back to NPU 4.
- **Clean-room shaders:** original GLSL cooperative-matrix kernels in `engine/shaders/gemm_i4.comp` / `gemm_i8.comp` (`BM=64, BN=256, BK=32`, 512 threads), compiled with `glslc --target-env=vulkan1.2` into embedded `const &[u32]` arrays in `engine/src/igpu_spv.rs`.
- **Zero weight duplication / zero swap:** fixed 81 MiB reusable UMA buffer set (`32 MiB` packed-KG weights + `1 MiB` scales + `16 MiB` activations + `32 MiB` outputs, plus 8 KiB job table) staged directly from the already-resident NPU weight BO host mmap (`swap_bytes == 0`).
- **Layer-major checkpoint-segment prefill:** all dense projections (`Mamba in_proj/out_proj`, `Attn QKV/O`, shared expert up/down, batched routed MoE experts, `lm_head`) run on Arc 140V; CPU runs the exact same Mamba-2 scan, MoE router/ReLU²/H64-FWHT/combine, and tiled Flash-GQA INT8 attention, updating the same `ModelState` (multi-point checkpoint/KV/3FS O_DIRECT cache compatible). Decode/speculation `M=1..6` stays 100% NPU 4.
- **Backend control:** `--prefill-backend auto|igpu|npu` (CLI + server; `NEMOTRON_PREFILL_BACKEND` in `start_nemotron_server.sh`, default `auto` = iGPU for segments `>=32` tokens when Vulkan/Arc is available, NPU fallback otherwise). `GET /metrics` exposes `prefill_backend: "igpu"|"npu"`; `npu_top` HUD shows `Prefill iGPU|NPU 4`.
- **Unit tests:** `igpu::tests::gemm_i4_i8_parity_vs_cpu_fp32` and `gemm_chunked_table_scales_parity` verify `cos_sim = 1.000000000` vs CPU FP32 on real Arc 140V.
- **Hardware results (`h64-turbo`, swap_bytes=0):**
  - 256-token `--e2e-bench --prefill-backend igpu`: `prefill 136.7 tok/s` (`~1.87 s`), NPU 4 decode `32.7 tok/s`, `cos_sim=0.971183116` vs FP32 golden, top-1 `6993`; peak RSS `683.6 MB`. NPU-4-only reference same session: `prefill 202.7 tok/s`, `decode 32.7 tok/s`, peak `633 MB`.
  - Cross-backend parity on the same 256-token prompt: `cos_sim = 0.99741` vs NPU prefill (`0.99922` on a 32-token prompt); post-GEMM f32 scale matches NPU semantics, residual difference is f32 accumulation order + MoE routing flips.
  - 4K NIAH `--prefill-backend igpu`: recall `"739184"` **OK**, `prefill 196.4 tok/s` (`20.9 s`), NPU decode `17.95 tok/s`, peak RSS `781 MB`, `swap_bytes=0`.
  - 16K NIAH `--prefill-backend igpu`: recall `"739184"` **OK**, `prefill 128.6 tok/s` (`127.4 s`), NPU decode `15.80 tok/s`, peak RSS `841 MB`, `swap_bytes=0`. Stage breakdown shows the remaining bottleneck is CPU tiled GQA attention (`attn_cpu 41.7 s`) plus routed-expert MoE GPU/staging (`moe_npu 46.5 s`); the iGPU path is functionally complete but currently not faster than the 4K/16K NPU 4 reference.
- **Test suite:** `cargo test --release`: **75/75 pass, 0 warnings** under the locked `systemd-run` zero-swap scope.

---

## Live `npu_top` Terminal HUD

Captured live against `nemotron_server` (`http://127.0.0.1:8080/metrics`):

```text
┌──────────────────────────────────────────────────────────────────────────────────────────────────────┐
│ NEMOTRON-NPU · Cascade-3-30B-A3B · Lunar Lake NPU 4 (/dev/accel/accel0)                              │
│ Zero OpenVINO/UMD/SHAVE · 0 B SWAP · Uptime 00:00:56 · Req 5 · 2/5 cached                            │
│ Phase IDLE    · Prefill 100% [   399/399   ] ████████████████████████ · Active slot #2               │
│ Throughput   decode  27.30 tok/s  prefill  67.32 tok/s  DDR  51.9/100 GB/s                           │
│   Decode  ███████████████░░░░░░░ ▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅  27.3                                      │
│   Prefill ███████████████░░░░░░░ ▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅  67.3                                      │
│   DDR GB/s ███████████░░░░░░░░░░░ ▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅  51.9                                     │
│   RSS 1040 MB █░░░░░░░░░░░░░░░░░░░ ▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅ · Swap 0 B (mandatory 0 B)               │
│   Tokens   prompt 6595 · completion 152 · requests 5                                                 │
│ 52-Layer Pipeline (per token) · Total 18.97 ms                                                       │
│ ████████████████▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▒▒▒░░░·····                 │
│ Mamba NPU   3.60ms 19.0% │ MoE NPU  12.71ms 67.0% │ LM Head  0.74ms  3.9%                            │
│ Attn NPU    0.63ms  3.3% │ CPU       1.18ms  6.2% │ Route 0.27ms cpu 1.18ms                          │
│ 128-Expert Routing Activity (23 MoE layers) · peak 47 hits                                           │
│ E000-063 ▃▃▃▄▃▃▄▄▄▆▃▄▅▄▃▆▇▆▄▇▅▄▂▆▄▃▅▄▄▅▃▄▄▅▆▄█▆▆▅▇▆█▅▅▆▃▄▄▄▆▅▄▄▄▃▅▅▄▃▄▅▆▇                            │
│ E064-127 ▅▃█▄▆▄▃▃▄▅▄▃▄▄▅▅▄▅▆▆▄▅▄▅▃▃▄▄▅▅▅▃▃▄▄▃▅▅▅▄▇▄▃▃▅▄▃▅▄▆▅▅▃▃▄▄▅▄▆▃▃▄▇▅                            │
│ hot: e36(47) e42(44) e66(44) e16(42) e126(42) e19(38)                                                │
│ Multi-Slot KV + Mamba-2 Prefix Cache                                                                 │
│ Slot  State      Tokens  Checkpoint   Hits  Evict    KV MB  Mamba MB  Last used                      │
│ #0    PINNED       2739        2734      1      0     99.0      47.6  11.0s ago                      │
│ #1    lru           438         432      0      0     99.0      47.6  11.8s ago                      │
│ #2    ACTIVE        413         399      1      0     99.0      47.6  0.0s ago                       │
│ #3    empty           0          --      0      0      0.0       0.0  --                             │
│ Preview: The current weather in Tokyo is 19°C with sunny conditions.                                 │
└──────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## Architecture Overview

```text
engine/src/
├── uapi.rs          # Stock Linux intel_vpu DRM ioctl ABI (GET_PARAM, BO_CREATE/WAIT, CMDQ)
├── fw.rs            # NPU 4 job-cmd API 4.15 structs (VPU_CMD_INFERENCE_EXECUTE, fence)
├── drm.rs           # /dev/accel/accel0 device, BO mmap, turbo queue, BO_WAIT spin-skip
├── kg.rs            # Per-OC INT4 (WMODE_I4) & INT8 (WMODE_I8) KG table & nibble packing
├── dpu.rs           # VpuDPUInvariant (352 B) & VpuDPUVariant (224 B) MatMul generator
├── elf_writer.rs    # Self-contained ELF64 blob emitter (zero OpenVINO compiler)
├── loader.rs        # Minimal section->BO loader & relocator -> VpuMappedInference
├── stream.rs        # 4/6-tile streamed N-split, dual DDR DMA ports, DMA_OO, hetero MoE
├── op.rs            # Reusable NpuOp + 343 ns zero-copy dynamic DMA src_word patching
├── nnpu_format.rs   # Chunk-independent .nnpu v1 packed binary format (4096-B aligned)
├── cpu_ops.rs       # AVX2+FMA+F16C Mamba-2 SSM, MoE router/relu2, hybrid GQA-16 INT8 KV
├── state.rs         # 4-slot KV + Mamba-2 prefix cache with checkpointing & auto-pinning
├── spec.rs          # Prompt-lookup + SpecBandit (adaptive K, backoff, loop veto, JSON calib)
├── power.rs         # Battery/thermal sysfs monitor -> low-CPU IRQ BO_WAIT + stride NVMe defer
├── model.rs         # 52-layer Nemotron Cascade-3 orchestrator + streamed MADV_DONTNEED load
├── json.rs          # Zero-dep insertion-ordered JSON parser & serializer
├── tokenizer.rs     # Pure-Rust Tekken BPE tokenizer (131,072 vocab) + UTF-8 StreamDecoder
├── chat.rs          # Nemotron Cascade-3 chat_template.jinja + XML <tool_call> StreamParser
├── server.rs        # Non-blocking OpenAI HTTP/1.1 SSE server + /health + /metrics
├── hud.rs           # llm.asm-style ANSI/UTF-8 terminal HUD
└── bin/
    ├── repack_nemotron_npu.rs   # Multi-threaded streaming GGUF v3 -> .nnpu repacker
    ├── nemotron_npu.rs          # CLI generation, --verify-golden, --e2e-bench, --niah
    ├── nemotron_server.rs       # OpenAI :8080 SSE server (with optional inline --hud)
    ├── npu_top.rs               # Attachable live terminal HUD client
    └── npu_bench.rs             # Hardware kernel verification & microbenchmark
```

---

## Quickstart

### 1. Build

```bash
export PATH="$HOME/.cargo/bin:$PATH"
cargo build --release --manifest-path engine/Cargo.toml
cargo test --release --manifest-path engine/Cargo.toml
```

### 2. Download Weights & Repack Offline (`0 B` swap, ~58 s)

Recommended checkpoint (keeps all 118 non-routed matrices at `Q8_0` and routed experts at imatrix `IQ4_NL`):

```bash
mkdir -p weights
curl -fSL -C - -o weights/nemotron-cascade3-iq4nl-q8.gguf \
  "https://huggingface.co/PatriotOSS/Patriot-Nemotron-Cascade-3-30B-A3B-GGUF/resolve/main/Patriot-Nemotron-Cascade-3-30B-A3B-IQ4_NL.gguf"
curl -fSL -o weights/tokenizer.json \
  "https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/resolve/main/tokenizer.json"

systemd-run --user --scope -p MemoryHigh=8G -p MemoryMax=10G -p MemorySwapMax=0 -- \
  engine/target/release/repack_nemotron_npu \
    --gguf weights/nemotron-cascade3-iq4nl-q8.gguf \
    --out weights/nemotron-cascade3.nnpu \
    --verify
```

### 3. Run CLI / Needle-in-a-Haystack

```bash
systemd-run --user --scope -p MemoryHigh=20G -p MemoryMax=23G -p MemorySwapMax=0 -- \
  engine/target/release/nemotron_npu \
    --model weights/nemotron-cascade3.nnpu \
    --tokenizer weights/tokenizer.json \
    --chat --no-think \
    --prompt "Explain why Mamba-2 + MoE + 6 GQA layers fits laptop NPUs well." \
    --max-tokens 128

# 16K Needle-in-a-Haystack recall check:
systemd-run --user --scope -p MemoryHigh=20G -p MemoryMax=23G -p MemorySwapMax=0 -- \
  engine/target/release/nemotron_npu \
    --model weights/nemotron-cascade3.nnpu \
    --tokenizer weights/tokenizer.json \
    --niah 16384
```

### 4. Start OpenAI `:8080` SSE Server & `npu_top` HUD

```bash
# Terminal 1: start bounded zero-swap server on 127.0.0.1:8080
# (override with NEMOTRON_POWER_MODE=ac|battery and NEMOTRON_PREFILL_BACKEND=auto|igpu|npu)
./start_nemotron_server.sh

# Terminal 2: attach live terminal HUD
engine/target/release/npu_top --url http://127.0.0.1:8080/metrics
```

### 5. Use with `pi` (recommended for local NPU) or OpenCode

`pi` sends a much smaller Turn-1 system prompt (~1.3K–2.8K tokens vs OpenCode's ~10.5K tokens) with zero background title-generator calls. Add to `~/.pi/agent/models.json`:

```json
{
  "providers": {
    "npu-local": {
      "baseUrl": "http://127.0.0.1:8080/v1",
      "api": "openai-completions",
      "apiKey": "local",
      "models": [
        {
          "id": "nemotron-cascade-3-30b-a3b",
          "name": "Nemotron Cascade 3 30B A3B (NPU 4)",
          "contextWindow": 32768,
          "maxTokens": 4096,
          "samplingParams": {
            "temperature": 0.6,
            "top_p": 0.95,
            "repetition_penalty": 1.05,
            "presence_penalty": 0.1
          }
        }
      ]
    }
  }
}
```

Or add `nemotron-cascade-3-30b-a3b` under `provider.npu-local.models` in `~/.config/opencode/opencode.json`:

```json
{
  "provider": {
    "npu-local": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Nemotron NPU Local",
      "options": {
        "baseURL": "http://127.0.0.1:8080/v1",
        "apiKey": "local"
      },
      "models": {
        "nemotron-cascade-3-30b-a3b": {
          "id": "nemotron-cascade-3-30b-a3b",
          "name": "Nemotron Cascade 3 30B A3B (Bare-Metal NPU 4)",
          "tool_call": true,
          "reasoning": true,
          "temperature": true,
          "interleaved": "reasoning_content",
          "limit": { "context": 32768, "output": 4096 },
          "cost": { "input": 0, "output": 0, "cache_read": 0, "cache_write": 0 }
        }
      }
    }
  }
}
```

Then run:

```bash
opencode run -m npu-local/nemotron-cascade-3-30b-a3b "Summarize this repository."
```

---

## Clean-Room & Safety

This repository contains **only original MIT-licensed Rust, C, Python, and shell code** communicating with the stock in-tree Linux `intel_vpu` kernel driver via public DRM UAPI ioctls. No OpenVINO libraries, Intel UMD/Level Zero binaries, MoviTools binaries, SHAVE ELFs, or NPU firmware files are included or modified.

## License

MIT — see [`LICENSE`](LICENSE).
