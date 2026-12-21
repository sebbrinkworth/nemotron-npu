# NPU 4 Bare-Metal Architecture & Ultra-Minimal Engine Blueprint

Audit of the clean-room reference ([`inkling-npu`](https://github.com/sebbrinkworth/inkling-npu))
(36,766 LoC Rust, `libc` only) and the `pi-autoresearch` harness at
`tools/auto_exp.py`.

The reference proves inference on Lunar Lake NPU 4 (`/dev/accel/accel0`)
with **zero OpenVINO, zero Intel UMD/Level Zero, zero SHAVE kernels** in the
serving path: pure Rust over the stock in-tree `intel_vpu` DRM driver.

---

## 1. Exact minimal execution path (what actually runs)

Per reusable DPU blob, at graph-load time:

```
open /dev/accel/accel0
  DRM_IOCTL_IVPU_GET_PARAM  (device id/rev, tile config, fw api, caps)
  DRM_IOCTL_IVPU_BO_CREATE  (+ mmap) -> input BO, output BO, weight/expert pool BOs,
                                       mapped-inference/ELF section BOs
  DRM_IOCTL_IVPU_CMDQ_CREATE (turbo priority) or legacy SUBMIT path
  DRM_IOCTL_IVPU_BO_WAIT    (job completion, only when fence not already signaled)
```

The reference's `Graph` flow (`src/bin/inkling2_npu.rs:859-905`):

1. Allocate `input` / `output` CACHED_DMA internal BOs.
2. `Graph::new(Native blob)` -> `graph.initialize(&mut log, &hpi_factory)`
   (parses ELF, allocates sections/constant/shared buffers into BOs, runs
   `vpux_hpi` + `vpux_loader` relocations, builds `VpuHostParsedInference`
   and the `VpuMappedInference` BO).
3. `set_argument_property(i, ptr)` for each input/output argument.
4. `graph.parser_initialize()` -> `allocate_graph_execute_command(prof_query)`
   -> builds one `VpuInferenceExecute` command (`VPU_CMD_INFERENCE_EXECUTE`,
   32 B) referencing the mapped-inference BO + argument BO handles.
5. Reuse one `VpuJob` per `NpuOp`: `append_command(cmd)`, `close_commands()`,
   `add_external_buffer(pool BOs)`, per submit: `reset_fence_value()`,
   `update_on_submit()`, optional preemption BO, `queue.submit(job)`,
   `job.wait_for_completion(deadline)`, `job.is_success()`.

Hot-path dynamic expert patching (`src/bin/inkling2_npu.rs:907-1000`) is only
a mapped-memory write: each weight/table DMA descriptor lives in the mapped
`task.dma.0.0` / `task.dma.1.0` section BO; write `src_word` at
`desc_idx * 224 + 40` (u64, `write_volatile`). This is `<1 µs` per visit and
reuses the same 5 ELF blobs for all layers/experts.

No SHAVE invocation, no ActShave runtime, no OpenVINO IR, no UMD library,
no model compiler are needed. Elementwise math (RMSNorm, SiLU/SITU, router,
attention, sampling) is host AVX2/f32; only large matmuls go to DPU.

---

## 2. Reference tree: essential core vs. dead weight

| Reference file(s) | LoC | Verdict | Notes |
|---|---:|---|---|
| `src/uapi.rs` | 540 | **essential (trim to ~180)** | ioctl encoding + DRM/ivpu structs; keep ABI size tests. Drop metric-streamer/cmdq/userptr/prime unless needed. |
| `src/fw.rs` | 195 | **essential (trim ~100)** | `VpuCmdBufferHeader`, `VpuCmdHeader`, `VpuCmdInferenceExecute`, copy/fill/fence/barrier/timestamp. |
| `src/vpu/{driver_api,os_interface,device_factory,device,hw_info,hw/*,buffer_object,device_context,command_queue}` | ~3,500 | **essential core (rewrite ~500)** | Replace with direct `/dev/accel` open, BO RAII (create/info/mmap/close), context, turbo queue create/submit/wait. Drop tracing, null interface, 37/50/60xx hw, metrics, scratch/preemption caches unless proven needed. |
| `src/vpu/command/*` | ~3,200 | **essential subset (~400)** | Only `inference_execute`, `command_buffer` (fence/barrier/busy-wait), `job`, `event`/`barrier` if used. Drop copy/fill/query/ts/nop/trace wrappers. |
| `src/elf/*`, `src/elf_parser.rs`, `src/vpux_hpi.rs`, `src/vpux_loader.rs` | ~9,400 | **mostly dead weight** | Full 1:1 OpenVINO/UMD loader translation. Since our emitter owns the blob format, replace with a ~600 LoC section/symbol/reloc writer + ~300 LoC direct loader that allocates each `PT_LOAD`/section into BOs and applies only the reloc types we emit. Keep the HPI/MI/network-metadata field layouts. |
| `src/workload.rs` | 1,319 | **essential (~450)** | Firmware structs: `VpuMappedInference`, `VpuManagedMappedInference`, `VpuWorkItem`, `VpuTaskBarrierMap`, `VpuNNRTConfig`, `DmaDescriptor40xx` (192 B), metadata builder, ELF constants. |
| `src/workload_dpu.rs` | 1,702 | **essential subset (~250)** | `VpuDPUInvariant` (352 B), `VpuDPUVariant` (224 B), register blocks (288 B / 192 B), f16 helpers, golden constants. Drop golden conv tests/decoders. |
| `src/workload_dpu_gen.rs` | 3,564 | **essential subset (~800)** | Conv/MatMul invariant+variant field generation, CMX plan, alignment, tiling. Drop conv-only modes/padding/SE/sparsity if unused. |
| `src/workload_dpu_mm.rs` | 2,273 | **essential subset (~500)** | z=K MatMul spec, K-split (`K<=8192`), M>1 Y-axis framing, streamed N-chunk layout, KG tables. |
| `src/workload_shave_act.rs` | 7,318 | **essential subset (~1,200)** | Only `FfnConfig/FfnLayer/FfnWeightClass`, `build_ffn_blob*` multi-tile streamed DPU + `build_multi_expert_down_blob*` + `DynamicWeightPlan/DynamicDownPlan`. **Drop all SHAVE activation paths/tests (~6k LoC).** |
| `src/kg_i4.rs` | 330 | **essential (~150)** | INT4/INT8 KG pack, strides, table entry (`scale`, `bias/scale`), `SPARSITY_PTR_WHEN_NO_SPARSITY=0x00FF_FFFF`. |
| `src/workload_shave.rs` | 1,541 | **dead weight** | SHAVE golden conv chain; unused. |
| `src/inkling2_{chat,json,tokenizer,server}.rs` | 2,395 | **dead weight** | OpenAI server/tokenizer/chat template; not NPU. |
| `src/bin/inkling2_npu.rs` | 4,160 | **split** | Essential: NpuOp, patch_dense/gu/down, `build_five_blobs`, chunk config, DPU batch scheduling. Dead: Inkling model math/DSpark/server/tokenizer. |
| `src/bin/inkling2_bench.rs`, `test_real_ready.rs` | 2,236 | **optional** | Useful as a minimal correctness/bench template; keep one tiny bench bin. |
| `src/workload_shave_act.rs` SHAVE / `src/workload_shave.rs` | ~8,800 | **delete** | Explicitly excluded (zero SHAVE requirement). |

Total reference: 36.8k LoC -> ultra-minimal target **~5.5–7k LoC**.

---

## 3. Essential hardware invariants (do not lose these)

### 3.1 Platform / CMX
- Lunar Lake NPU 4000: **6 DPU tiles**, `NPU4000_CMX_PER_TILE = 1,473,536 B`
  (`0x167C00`), reserved `0x18000` (98,304 B: 2×7K SHAVE stack + 1K HW +
  81K metadata), `nn_slice_length = 1,375,232 B`.
- Emitters enforce a workspace cap of **`0x168000` (1440 KiB) minus 64 B**.
- **Profiling-overflow floor**: DPU profiling buffer is 1024 B at CMX
  `0x40218000`, 32 B per workload, writes continue past 32 entries. For `w`
  workloads the bump allocator starts at
  `max(0x18600, 0x18000 + align64(32 * w))` (fixed map head `0x18600` covers
  ≤32 workloads).
- **Local `workload_id` fix**: `workload_id = var_slot` (per-tile local
  variant index, 0-based), not a global index; combined with the floor above
  this prevents profiling writes from clobbering CMX activation/slots.
- Tile CMX bases: `0x4000_0000 + (1 << (21 + t))`, `t = 0..5`; per-tile
  offsets are relative to `VPU_WORKSPACE_BASE` (`0x40200000`).

### 3.2 MatMul DPU form
- z=K multi-line form: 1×1 spatial (`tensor_size0 = 1 | (M << 14)`), K rides
  the 16-channel z-line axis, activation dense f16 contiguous `M*K*2` bytes.
- **`K <= 8192`** (compiler/NCE dimension policy limit; register field allows
  16383). `K > 8192` splits into ≤8192 partials + eltwise add.
- `K % 16 == 0` for INT4 (16-channel kk-group packing); `N % 16 == 0`;
  `weight_num = align16(N)`; KG table has `align16(N)` entries.
- `M=1`: single-row GEMV form. `M=8/16` (batched prefill): same emitter,
  M rides Y, `M <= 512`, activation `M*K*2`, output `M*N*2` (row-major);
  emit a dedicated blob set per M (M=1 decode vs M=4/8/16 prefill) — there is
  no runtime M switch inside one ELF.
- `M>1` streamed multi-tile path supports multiple N chunks per tile; K-split
  with `M>1` is unproven in the single-cluster chain path and must be avoided.

### 3.3 KG tables (INT4 & INT8)
- Entry = **16 B**: `{u32 data_ptr (offset relative to CMX slot base), u32
  0x00FF_FFFF, f32 scale, f32 bias/scale}`. PPE applies scale after bias.
- INT4 data set stride = `align16(ceil(K/2))`; codes are two's-complement i4
  `clamp(round((w+8s)/s),0,15)-8`; 2 codes/byte per 16-channel kk-group, even
  channel LOW nibble, odd channel HIGH nibble. Per-tensor scale only (per-OC
  INT4 not supported by the legacy KG path; per-OC INT8 works via word 2).
- INT8 data set stride = `align16(K)`; one signed byte per K element;
  `clamp(round(w/s), -127, 127)`.
- Table bytes = `align16(N) * 16`.
- Per-tile resident tables: one bulk DMA per tile into permanent CMX region;
  chunked packs rewrite word 0 to `0x240 + (row % chunk) * stride` so each
  chunk streams into the same CMX slot. Dynamic expert blobs leave descriptor
  `src_word` = 0 and patch `data_base + row*stride` / `table_base + row*16`.

### 3.4 Multi-tile N-split (4 or 6 tiles)
- `plan_multitile`: N split into chunks of `c` (16-aligned, `16..=8192`),
  contiguous chunk ranges distributed across `active = min(total_chunks, tiles)`
  tiles; each tile's N slice `<= 8192`; `total_chunks >= 2`; requires
  `n >= 32`, `n % 16 == 0`.
- Per-tile CMX layout: `cursor0 + act(M*K*2) + out(M*max_slice*2) +
  depth*align64(max_chunk*kg_stride) + depth*align64(max_chunk*16) +
  align64(352*max_cnt) + (align64(224*(max_cnt-1))+224) <= 0x168000-64`.
  (`depth` default 2, ping-pong 2–4.)
- Each blob covers at most `tiles * 8192` N: 6 tiles -> 49,152 N; 4 tiles ->
  32,768 N. Larger N (e.g. lm_head) is split into multiple segments/blobs
  submitted in one batched job.
- `active_tiles` 4 vs 6 is a tunable (`IK2_TILES*` / env), 4 won for Inkling
  M=1/M=4, 6 used for bench/prefill/draft.

### 3.5 DMA
- `DmaDescriptor40xx` = 192 B struct; task-list stride **224 B** (extra 32 B
  headroom); `src_word` at offset **+40**, `dst_word` at **+48**.
- **Dual DDR DMA port split**: tile `t` uses engine `t % 2` — even tiles on
  `task.dma.0.0`, odd tiles on `task.dma.1.0`; `mmi.dma_from_ddr_used = 0b11`
  when engine 1 is populated, `task_storage_counts.dma_ddr_count =
  max(64, d00.len()+d10.len())`. This doubles DDR weight-read bandwidth.
- **`DMA_OO`**: weight-stream config word `0x0007_0000_AFFF_F000` (bit 28
  cleared vs in-order `0x0007_0000_BFFF_F000`) enables out-of-order DMA
  completion; tables use `0x000B_0000_BFFF_F000`; results/copies use
  `0x0001_0000_BFFF_F000`; tick `0x0001_0000_EFFF_F000`. Barriers use
  producer/consumer counts (`DmaBarrierCfg`), `B0_TICK` starts the chain.
- Result DMA per tile per row: `slice_n*2` bytes from CMX to
  `output[(row*n + out_start)*2]`, gated on `B_EOUT`, posts `B_FINAL`.
- Outputs are f16; input activations f16.

### 3.6 `BO_WAIT` fast-path skip
- In turbo/managed queue, `use_busy_wait()` appends a tail self-signal fence
  and sets the busy-wait flag. On completion, poll the fence word for
  `STATE_DEVICE_SIGNAL` (short spin, default 15 µs via `NEMOTRON_SPIN_US`) and
  if already signaled, skip the `DRM_IOCTL_IVPU_BO_WAIT` ioctl entirely;
  otherwise fall back to `BO_WAIT` with absolute monotonic deadline. This
  removes one ioctl round-trip per submit on short kernels.

### 3.7 ELF / metadata
- ELF64 with sections: `task.dma.0.0/1.0/0.1`, `task.dpu.invariant.*`,
  `task.dpu.variant.*`, `.text.dmaTasks`, `task.shave.*` (unused), plus
  `.rlt.mappedInference.*`, `.rlt.inputs`, `.rlt.outputs` (JIT user-arg
  relocs). Mapped inference version 11.4.10, NNRT 40xx API 11.15, ELF lib ABI
  1.4.0, firmware job-cmd API 4.15 on LNL. All command buffers 64 B aligned.

---

## 4. Nemotron Cascade-3 exact shapes & byte sizes

Given: `hidden = 2688`, `moe_inter = 1856`, mamba `in_proj/out_proj`,
GQA `Q/K/V/O`, `lm_head = 131072`.

Alignment checks: `2688 % 16 == 0`, `1856 % 16 == 0`, `131072 % 16 == 0`;
all K ≤ 8192.

Per-weight-matrix sizes (data + KG table; table = align16(N)*16):

| Matrix | K | N | Quant | KG set stride | Data bytes | Table bytes | Total |
|---|---:|---:|---|---:|---:|---:|---:|
| MoE gate+up (fused) | 2688 | 3712 | INT4 | 1344 | 4,988,928 | 59,392 | **5,048,320 B** (4.81 MiB) |
| MoE down | 1856 | 2688 | INT4 | 928 | 2,494,464 | 43,008 | **2,537,472 B** (2.42 MiB) |
| GQA / mamba / any INT8 proj | 2688 | N | INT8 | 2688 | N×2688 | align16(N)×16 | formula |
| `lm_head` | 2688 | 131072 | INT8 | 2688 | 352,321,536 | 2,097,152 | **354,418,688 B** (338 MiB) |

- Separate gate/up (1856 each) = 2×(1856×1344 + 29,696) = 5,048,320 B, same
  total as fused; fusing into N=3712 halves submits.
- `lm_head` N=131072 exceeds one 6-tile blob's 49,152 N limit: split into
  ≥3 segments (e.g. 43,680 / 43,680 / 43,712) or 6 segments (~21,856), each
  a dynamic 6-tile blob sharing the same mapped weight BO, batched in one job.
- `M=1` decode: one activation row `2688*2 = 5,376 B`; `M=8`: 43,008 B;
  `M=16`: 86,016 B. Output per row `N*2` bytes.
- CMX chunk sizing at `depth=2`, M=1, 6 tiles: INT4 K=2688 max chunk ≈ 480
  (2×480×1360 = 1,305,600 B + act/out/inv/var fits ~1.37 MB); INT8 K=2688
  max chunk ≈ 240 (2×240×2704 = 1,297,920 B). Let the emitter solve the exact
  budget formula rather than hardcoding; 4-tile vs 6-tile is an auto-exp knob.

---

## 5. Ultra-minimal standalone crate blueprint (`nemotron-npu/engine/`)

`Cargo.toml`: `edition = "2021"`, **only dependency `libc = "0.2"`**,
`[profile.release] debug=false`. No build.rs, no external crates, no C++,
no Python runtime, no OpenVINO/UMD/SHAVE.

```
engine/
  Cargo.toml
  src/
    lib.rs            (~20)   module wiring + public API
    uapi.rs           (~180)  DRM ioctl encoding, drm_ivpu structs (24/32/24/12 B ABI tests)
    fw.rs             (~110)  job-cmd API 4.15: cmd buffer header, INFERENCE_EXECUTE, fence/barrier
    drm.rs            (~350)  /dev/accel/accel0 open, GET_PARAM, BO create/info/mmap/close,
                              context, legacy submit + managed turbo queue, BO_WAIT
    elf_writer.rs     (~600)  ELF64 writer: sections, symtabs, relocs, .rlt.inputs/outputs
    loader.rs         (~350)  minimal section loader -> BOs, apply only emitted reloc types,
                              build VpuHostParsedInference/VpuMappedInference + execute cmd
    dpu.rs            (~900)  VpuDPUInvariant(352B)/Variant(224B), conv/matmul field gen,
                              CMX plan, M=1/M>1 framing, K-split (K<=8192), tiling
    kg.rs             (~150)  INT4/INT8 pack, strides, KG entry/table, per-OC INT8 scales
    stream.rs         (~1100) multi-tile N-split streamed DPU blob builder, dual DDR engine
                              split, DMA_OO, resident per-tile KG tables, ping-pong slots,
                              workload_id local + profiling-overflow floor, dynamic plan
    expert.rs         (~450)  multi-expert fused down blob + dynamic weight/down plans
                              (descriptor indices for <1us src_word patching)
    op.rs             (~350)  NpuOp: BOs, graph/cmd, reusable VpuJob, patch_src_word,
                              submit/wait fast-path, f16 I/O helpers
    runtime.rs        (~450)  chunk/tile planner for Nemotron shapes, layer/weight pools,
                              batched jobs, reusable kernels per M (M=1, M=8, M=16)
    lib tests         (~300)  ABI sizes, KG packing vectors, CMX budget, plan invariants
  src/bin/npu_bench.rs (~350) minimal correctness (cos_sim vs CPU) + METRIC/TIMING bench
```

Total **~5,600–6,500 LoC**. Key simplifications vs. reference:
- Replace `elf_parser + vpux_hpi + vpux_loader` (~9.4k LoC) with a
  self-owned blob writer/loader (~1.0k LoC) that only supports the exact
  reloc/section set we emit; no generic OpenVINO metadata graph.
- Delete all SHAVE (`~8.8k LoC`), server/tokenizer/chat (`~2.4k LoC`),
  Inkling/DSpark model code, trace/null/hw 37/50/60xx, golden fixtures.
- Keep the essential kernel invariants above: 4/6-tile N-split, resident
  per-tile KG tables (INT4 & INT8), `DMA_OO`, dual DDR engine alternation,
  dynamic expert `src_word` patch, `BO_WAIT` skip, local `workload_id` +
  CMX profiling floor, M-parameterized prefill blobs.
- Model-specific glue (mamba in/out proj, GQA Q/K/V/O, MoE gate/up/down,
  lm_head segments) is just `MatMulSpec { m, k, n, weight_class }` instances
  over shared streamed blobs; only the weight pool BO layout and host
  elementwise math are Nemotron-specific.

---

## 6. Running `auto_exp.py` safely

Harness: `tools/auto_exp.py`
(Python 3 stdlib only). Protocol files live in `.auto/` (git-excluded via
`.git/info/exclude`):
- `.auto/bench.sh` — prints `METRIC name=value` lines (last duplicate wins;
  non-numeric ignored), optional `TIMING start/end <span> <unix_ms>`.
  Must exit 0 and emit all required objective metrics; missing/invalid metric
  is a **format error** (not logged, tree untouched).
- `.auto/checks.sh` — correctness gate; nonzero exit blocks `keep`.
- `.auto/config.json` — objectives (`metricName`, `direction`, `objectives`,
  `selectionStrategy` geomean|pareto, `minDeltaPercent`, `constraints` like
  `cos_sim >= 0.999`, `peak_rss_mb <= 22000`, `swap_bytes == 0`,
  `experimentTimeoutSeconds`, `checksTimeoutSeconds`, `npuLock`,
  `containment` profile/memory caps).
- `.auto/log.jsonl` + `.auto/dashboard.html` + `.auto/attempts/run-NNN.{log,patch}`.

Init and run (from the repository root):

```sh
python3 tools/auto_exp.py init --dir . \
  --name "Nemotron NPU autoresearch" \
  --metric tok_s --unit tok/s --direction higher \
  --constraint "cos_sim >= 0.999" \
  --constraint "peak_rss_mb <= 22000" --constraint "swap_bytes == 0" \
  --ram-profile ram16g \
  --npu-lock /tmp/nemotron-npu.lock

python3 tools/auto_exp.py run --dir . -d "baseline" --ram-profile ram16g
python3 tools/auto_exp.py status --dir .
```

Every attempt is wrapped as (config defaults + `ram16g` profile):

```sh
flock /tmp/nemotron-npu.lock \
  systemd-run --user --scope --quiet \
    -p MemoryHigh=20G -p MemoryMax=23G \
    -p MemorySwapMax=0 -p IOWeight=20 \
    -- bash .auto/bench.sh
```

(`default` profile is `MemoryHigh=8G/MemoryMax=10G`; use `ram16g` for a
16 GB-resident model.) The same wrapper runs `.auto/checks.sh` after a
passing bench.

Git semantics:
- **keep**: `git add -A -- . :(exclude).auto :(exclude).auto/**`, commit with
  description + compact result JSON as `auto-exp` user; HEAD becomes the new
  baseline; optional frontier branch for pareto.
- **discard / checks_failed / crash**: staged tree saved as
  `.auto/attempts/run-NNN.patch` and a dangling commit at
  `refs/autoresearch/attempts/NNN`; then `git reset --hard HEAD` and
  `git clean -fdq -e .auto -e '.auto/**'` revert to last kept code.
- Decision: scalar `minDeltaPercent` / tie handling, or geomean/pareto over
  `objectives`; hard `constraints` must all pass.

For the minimal crate, put the bench binary invocation and `METRIC tok_s=...`
`cos_sim=...` `peak_rss_mb=...` `swap_bytes=0` output in `.auto/bench.sh`
and a correctness-only invocation (exit nonzero on `cos_sim < 0.999`) in
`.auto/checks.sh`.
