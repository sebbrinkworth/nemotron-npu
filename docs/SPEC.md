# Nemotron-Labs-Cascade-3-30B-A3B — Exact Architecture & GGUF Spec

Verified against:
- HF checkpoint `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` (`config.json`, `configuration_nemotron_h.py`, `modeling_nemotron_h.py`, `tokenizer.json`, `tokenizer_config.json`, `generation_config.json`, `chat_template.jinja`, `model.safetensors.index.json`, safetensors headers)
- `llama.cpp` master: `src/models/nemotron-h.cpp`, `src/models/nemotron-h-moe.cpp`, `src/models/mamba-base.cpp`, `src/llama-model.cpp`, `ggml/src/ggml-cpu/ops.cpp`, `conversion/nemotron.py`
- Live GGUF headers via HTTP Range from `netprojects/Nemotron-Labs-Cascade-3-30B-A3B-GGUF`

Metadata files saved in `weights/`:
`config.json`, `tokenizer.json` (full 17 MB BPE), `tokenizer_config.json`, `generation_config.json`, `chat_template.jinja`, `special_tokens_map.json`, `modeling_nemotron_h.py`, `configuration_nemotron_h.py`, `model.safetensors.index.json`.

---

## 1. Top-level model config (exact `config.json`)

| key | value |
|---|---|
| architectures | `["NemotronHForCausalLM"]` |
| model_type | `nemotron_h` |
| vocab_size | 131072 |
| hidden_size | 2688 |
| num_hidden_layers | 52 |
| tie_word_embeddings | false |
| torch_dtype | bfloat16 |
| max_position_embeddings | 1048576 |
| initializer_range | 0.02 |
| norm_eps / layer_norm_epsilon | 1e-5 |
| residual_in_fp32 | false |
| rescale_prenorm_residual | true (init only, no inference effect) |
| hybrid_override_pattern | `MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME` |
| num_attention_heads | 32 |
| num_key_value_heads | 2 |
| head_dim | 128 |
| attention_bias | false |
| attention_dropout / hidden_dropout | 0.0 |
| sliding_window | null |
| rope_theta / partial_rotary_factor | 10000 / 1.0 (both **unused**: attention is NoPE) |
| mlp_hidden_act | **`relu2`** (`relu(x)^2`) |
| mlp_bias / use_bias | false / false |
| intermediate_size | 1856 |
| n_routed_experts | 128 |
| num_experts_per_tok | 6 |
| n_shared_experts | 1 |
| moe_intermediate_size | 1856 |
| moe_shared_expert_intermediate_size | 3712 |
| routed_scaling_factor | 2.5 |
| norm_topk_prob | true |
| n_group | 1 |
| topk_group | 1 |
| mamba_num_heads | 64 |
| mamba_head_dim | 64 |
| mamba_hidden_act | `silu` |
| ssm_state_size | 128 |
| n_groups | 8 |
| expand | 2 (=> mamba inner = 4096) |
| conv_kernel | 4 |
| chunk_size | 128 |
| use_conv_bias | true |
| mamba_proj_bias | false |
| time_step_min / max / floor | 0.001 / 0.1 / 0.0001 (init / unused at inference) |
| time_step_limit | default `(0.0, +inf)` (not in config.json; modeling uses this default) |
| use_cache | true |
| num_logits_to_keep | 1 |
| bos_token_id | 1 |
| eos_token_id (config) | 11 (`<|im_end|>`) |
| pad_token_id (config) | 0 |
| generation_config eos_token_id | **[2, 11]** (`</s>`, `<|im_end|>`) |
| generation_config pad_token_id | 0 |

### 52-layer `hybrid_override_pattern`

```
idx:  0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51
ch :  M E M E M * E M E M E  M  *  E  M  E  M  E  M  *  E  M  E  M  E  M  *  E  M  E  M  E  M  *  E  M  E  M  E  M  E  M  *  E  M  E  M  E  M  E  M  E
```

- `M` = Mamba-2 (`mamba`): 23 layers
- `E` = MoE (`moe`): 23 layers
- `*` = Attention (`attention`): 6 layers at indices **5, 12, 19, 26, 33, 42**
- `-` = dense MLP: none used

Every layer is `x = x + mixer(RMSNorm(x))` with `RMSNorm` eps=1e-5, weight `[2688]`.
There is **no layer-type embedding**, no bias in any mixer projection, no QK-norm, no attention bias, and **no positional embedding at all** (attention layers are NoPE). `llama.cpp` explicitly returns `LLAMA_ROPE_TYPE_NONE` for `LLM_ARCH_NEMOTRON_H_MOE`.

HF tensor layout: `backbone.embeddings.weight`, `backbone.layers.{i}.*`, `backbone.norm_f.weight`, `lm_head.weight` (6243 HF tensors, experts separated).

---

## 2. a) Mamba-2 layer (`M`) — exact math & shapes

HF names under `backbone.layers.{i}.mixer.*`; input `h = norm(x)` `[B,T,2688]`.

### Parameters / shapes (HF row-major)
- `in_proj.weight` `[10304, 2688]`, no bias
- `conv1d.weight` `[6144, 1, 4]`, `conv1d.bias` `[6144]` (depthwise, groups=6144)
- `dt_bias` `[64]`
- `A_log` `[64]` (HF forward computes `A = -exp(A_log.float())`)
- `D` `[64]`
- `norm.weight` `[4096]` (grouped RMSNorm, 8 groups of 512)
- `out_proj.weight` `[2688, 4096]`, no bias

Derived: `mamba_intermediate = num_heads*head_dim = 64*64 = 4096`; `conv_dim = 4096 + 2*8*128 = 6144`; `in_proj_out = 4096 + 6144 + 64 = 10304`.

### Forward
1. `proj = h @ in_proj.weight.T` → split along last dim in exact order:
   - `z` (gate): 4096 (`proj[..., 0:4096]`)
   - `x`: 4096 (`proj[..., 4096:8192]`)
   - `B`: 1024 (`proj[..., 8192:9216]`), viewed `[T, 8, 128]`
   - `C`: 1024 (`proj[..., 9216:10240]`), viewed `[T, 8, 128]`
   - `dt_raw`: 64 (`proj[..., 10240:10304]`)
   (HF split is `[0, 0, 4096, 6144, 64]` for `[gate, gate_mlp, z/x, xBC, dt]`; the first two d_mlp are 0 for this model.)
2. `xBC = concat(x, B_flat[1024], C_flat[1024])` length 6144, then causal depthwise conv1d:
   - kernel=4, left pad 3 zeros, bias added, then `SiLU` on all 6144 channels.
   - Equivalently `xBC[t] = silu(bias + sum_{k=0..3} W[ch,k] * xBC_padded[t-3+k])`.
3. Split convolved `xBC` into `x` `[T,4096]` (→ `[T,64,64]`), `B` `[T,8,128]`, `C` `[T,8,128]`.
4. `dt = softplus(dt_raw + dt_bias)` shape `[T,64]`; clamp to `[0, +inf)` (no effective upper clamp; `time_step_limit` defaults to `(0, inf)`).
5. `A_head = -exp(A_log)` `[64]`, `D_head` `[64]`.
   Group mapping: 8 heads per group (`head h` → group `g = h // 8`), each head has `head_dim=64`, state size `128`.
   Per sequence, per head `h`, recurrence over tokens `t`:
   ```
   S_t[h, d, n] = exp(dt_t[h] * A_head[h]) * S_{t-1}[h, d, n]
                  + dt_t[h] * x_t[h, d] * B_t[g, n]
   y_t[h, d]    = sum_n C_t[g, n] * S_t[h, d, n] + D_head[h] * x_t[h, d]
   ```
   with `S ∈ R^{64×64×128}` (initial zeros; chunk_size=128 is only a kernel tiling detail, mathematically same recurrence).
6. Gated grouped RMSNorm (**gate BEFORE norm**, `norm_before_gate=false`):
   ```
   v = y * silu(z)                      # elementwise [4096], verified in mamba_ssm kernel and llama.cpp ggml_swiglu_split
   for g in 0..7:                       # contiguous groups of 512
       out[g*512:(g+1)*512] = v_g * rsqrt(mean(v_g^2) + 1e-5) * norm.weight_g
   ```
   `llama.cpp` implements `ggml_swiglu_split(z, y)` then grouped RMSNorm `[512,8]` with `ssm_norm.weight`.
7. `out = out @ out_proj.weight.T` `[B,T,2688]`; block output `= residual + out`.

GGUF note: `ssm_a` stores **`-exp(A_log)`** (numerically verified against HF BF16 shard: GGUF `-3.382956, -0.284275, -0.029268, ...` == `-exp(A_log)`). `ssm_d` stores `D` directly; `ssm_dt.bias` stores `dt_bias` directly. `ggml_ssm_scan` applies softplus to `dt + dt_bias` internally. `ssm_norm.weight` is stored as `[512, 8]` (ne0=512, ne1=8) vs HF `[4096]`.

---

## 3. b) MoE layer (`E`) — exact math & shapes

HF `backbone.layers.{i}.mixer`, input `h = norm(x)` `[B,T,2688]`.

### Router (`mixer.gate`)
- `gate.weight` `[128, 2688]`, **no bias**, float32 parameter; forward casts `h` to fp32 and uses fp32 matmul.
- `gate.e_score_correction_bias` `[128]` (HF `e_score_correction_bias`, float32 buffer; GGUF `exp_probs_b.bias`).
- No router logit softmax; **score activation is sigmoid**:
  ```
  logits = h_fp32 @ gate.weight.T           # [T,128]
  scores = sigmoid(logits)                   # [T,128]
  ```
- Group/selection (`n_group=1`, `topk_group=1`, `num_experts_per_tok=6`):
  ```
  biased = scores + e_score_correction_bias          # selection only
  # n_group=1 => one group over all 128; topk_group=1 => mask keeps all 128
  group_scores = topk(biased.view(-1,1,128), k=2).sum(-1)   # scalar per token
  group_mask = one_hot(argmax(group_scores), 128)           # all ones because 1 group
  topk_idx = topk(biased, k=6, sorted=False).indices
  topk_w = scores.gather(1, topk_idx)                 # raw sigmoid scores, NOT biased
  topk_w = topk_w / (topk_w.sum(-1, keepdim=True) + 1e-20)   # norm_topk_prob=true
  topk_w = topk_w * 2.5                                # routed_scaling_factor
  ```
  (Group selection is mathematically a no-op here since n_group=1/topk_group=1, but keep exact.)

### Routed experts (128)
- Each expert is `up_proj` `[1856, 2688]` + `down_proj` `[2688, 1856]`, no biases, no `gate_proj`.
- Activation: `mlp_hidden_act = "relu2"` ⇒ `relu(x)^2` (`torch.square(F.relu(x))`).
  ```
  expert_e(x) = down_proj_e( relu(up_proj_e(x))^2 )
  routed = sum_{k=1..6} topk_w[k] * expert_{topk_idx[k]}(h)
  ```
- HF casts final routed output back to hidden dtype; llama.cpp uses `LLM_FFN_RELU_SQR`, `LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID`, `expert_weights_norm=true`, `expert_weights_scale=2.5`.

### Shared expert (1)
- `shared_experts.up_proj.weight` `[3712, 2688]`, `shared_experts.down_proj.weight` `[2688, 3712]`, no bias, same `relu2` activation.
- Applied to the **same normalized** mixer input `h` (HF `residuals = hidden_states` inside `NemotronHMOE.forward`).
- `mixer_out = routed + shared(h)`; block output `= residual + mixer_out`.

GGUF fusion: `ffn_gate_inp.weight` `[ne=(2688,128)]`; `ffn_up_exps.weight` ne=(2688,1856,128); `ffn_down_exps.weight` ne=(1856,2688,128); `ffn_up_shexp.weight` ne=(2688,3712); `ffn_down_shexp.weight` ne=(3712,2688).

---

## 4. c) Attention layer (`*`) — exact math & shapes

HF `backbone.layers.{i}.mixer`, input `h = norm(x)` `[B,T,2688]`.

- `q_proj.weight` `[4096, 2688]` (32 heads × 128), no bias
- `k_proj.weight` `[256, 2688]` (2 KV heads × 128), no bias
- `v_proj.weight` `[256, 2688]` (2 KV heads × 128), no bias
- `o_proj.weight` `[2688, 4096]`, no bias
- **No RoPE / NoPE** (`modeling_nemotron_h.py` has no rotary embedding; `attention_bias=false`; no QK norm). `rope_theta=10000`/`partial_rotary_factor=1.0` in config are unused.
- Forward:
  ```
  q = h @ q_proj.T -> [B,T,32,128] -> transpose [B,32,T,128]
  k = h @ k_proj.T -> [B,T,2,128]  -> transpose [B,2,T,128]
  v = h @ v_proj.T -> [B,T,2,128]  -> transpose [B,2,T,128]
  k = repeat_kv(k, 16); v = repeat_kv(v, 16)     # GQA group size 32/2 = 16
  scores = (q @ k^T) / sqrt(128)                 # standard causal mask (lower triangular, past visible, future -inf)
  attn = softmax(scores) @ v                     # dropout=0
  out = concat_heads(attn) [B,T,4096] @ o_proj.T -> [B,T,2688]
  ```
- `sliding_window=null`, full causal attention; context limit 1,048,576.

GGUF names: `blk.i.attn_q.weight`, `attn_k.weight`, `attn_v.weight`, `attn_output.weight` (shapes ne=(2688,4096), (2688,256), (2688,256), (4096,2688)).

---

## 5. d) Embeddings, final norm, LM head

- Token embedding: `backbone.embeddings.weight` `[131072, 2688]`, lookup only, no scaling.
- Final norm: `backbone.norm_f.weight` `[2688]`, RMSNorm eps=1e-5.
- LM head: `lm_head.weight` `[131072, 2688]` linear no bias, **untied** (`tie_word_embeddings=false`).
- `num_logits_to_keep=1` (generation computes last position logits).
- Residual stream is pre-norm; `residual_in_fp32=false`; RMSNorm internally casts to fp32 (`weight` fp32 multiply) then returns input dtype.

---

## 6. Tokenizer, special tokens, and chat/tool template

Tokenizer (`tokenizer.json` full 17 MB): BPE vocab 131072, 269443 merges, GPT-2 ByteLevel decoder with `add_prefix_space=false` and pre-tokenizer Tekken-style regex:
```
[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
```
GGUF tokenizer metadata: `tokenizer.ggml.model=gpt2`, `tokenizer.ggml.pre=tekken`, `add_bos_token=true`, `add_eos_token=false`, `bos=1`, `eos=11`, `padding=11`, `unknown=0`. `tokenizer.json` post_processor prepends `<s>` (id 1) in single/pair encoding; `tokenizer_config.json` has `add_bos_token=false` (inconsistency—trust ids/GGUF and test against llama.cpp). `generation_config.json` stops on ids `[2, 11]`.

Added/special tokens:
| id | token | notes |
|---|---|---|
| 0 | `<unk>` | unk |
| 1 | `<s>` | BOS |
| 2 | `</s>` | EOS (generation_config) |
| 3 | `[INST]` | |
| 4 | `[/INST]` | |
| 5 | `[AVAILABLE_TOOLS]` | |
| 6 | `[/AVAILABLE_TOOLS]` | |
| 7 | `[TOOL_RESULTS]` | |
| 8 | `[/TOOL_RESULTS]` | |
| 9 | `[TOOL_CALLS]` | |
| 10 | `<\|im_start\|>` | chat role start |
| 11 | `<\|im_end\|>` | primary EOS / stop, GGUF pad |
| 12 | ` thinking` | added token, `special=false` |
| 13 | `</think>` | added token, `special=false` |
| 14 | `<tool_call>` | added token, `special=false` |
| 15 | `</tool_call>` | added token, `special=false` |
| 16 | `<tool_response>` | added token, `special=false` |
| 17 | `</tool_response>` | added token, `special=false` |
| 18..999 | `<SPECIAL_18>`..`<SPECIAL_999>` | placeholder specials |
| 1000..131071 | regular BPE vocab | |

`chat_template.jinja` (saved in `weights/chat_template.jinja`, embedded byte-identical in GGUF `tokenizer.chat_template`):
- Defaults: `enable_thinking=True`, `truncate_history_thinking=False`, `render_tool_as_user=False`.
- System message (first message if role `system`) is emitted as:
  ```
  <|im_start|>system
  {system_message}[ + "\n\n" + tool_block if tools]
  <|im_end|>
  ```
  If no system message, template still opens `<|im_start|>system\n` and closes `<|im_end|>\n` (empty system content unless tools).
- Tool definitions (when `tools` provided) are rendered in a `<tools>...</tools>` block appended to the system message:
  ```
  # Tools

  You have access to the following functions:

  <tools>
  <function>
  <name>NAME</name>
  <description>DESC</description>
  <parameters>
  <parameter>
  <name>P</name>
  <type>TYPE</type>
  <description>DESC</description>
  <enum>[...]</enum>   # optional
  </parameter>
  <required>[...]</required>
  </parameters>
  </function>
  </tools>

  If you choose to call a function ONLY reply in the following format with NO suffix:

  <tool_call>
  <function=example_function_name>
  <parameter=example_parameter_1>
  value_1
  </parameter>
  ...
  </function>
  </tool_call>

  <IMPORTANT>
  Reminder:
  - Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags
  - Required parameters MUST be specified
  - You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after
  - If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls
  </IMPORTANT>
  ```
  Extra unknown fields in tool/parameter objects are emitted as `\n<key>value</key>` via `render_extra_keys`.
- User / system message:
  ```
  <|im_start|>{role}
  {content}<|im_end|>
  ```
- Tool response message (`role=tool`): consecutive tool messages merge into one assistant/user-style tool turn:
  ```
  <|im_start|>tool
  <tool_response>
  {content}
  </tool_response>
  <|im_end|>
  ```
  (each consecutive tool adds another `<tool_response>...</tool_response>\n`; if `render_tool_as_user=true`, role token is `user` instead of `tool`).
- Assistant message:
  - If `reasoning_content` present: content becomes ` thinking{reasoning_content.strip()}</think>{content.strip()}`.
  - If content string lacks both ` thinking` and `</think>`: wraps as ` thinking</think>{content}`.
  - With `tool_calls`: emits
    ```
    <|im_start|>assistant
    {trimmed content or " thinking</think>"}[
    ]
    <tool_call>
    <function=NAME>
    <parameter=KEY>
    VALUE
    </parameter>
    </function>
    </tool_call>
    [repeat per tool_call]
    <|im_end|>
    ```
    Non-string argument values are `tojson`-encoded; arguments dict iterated in insertion order. When `truncate_history_thinking=true` and assistant is before last user, think segment is replaced with ` thinking</think>`.
  - Without `tool_calls`: `<|im_start|>assistant\n{content}<|im_end|>\n` (content includes think tags as normalized above).
- Generation prompt (`add_generation_prompt=true`):
  - `enable_thinking=true` (default): `<|im_start|>assistant\n` + ` thinking` (no trailing space)
  - `enable_thinking=false`: `<|im_start|>assistant\n` + ` thinking` + `` + `</think>` (empty think block)

---

## 7. GGUF facts & tensor-name mapping

GGUF architecture key: **`nemotron_h_moe`** (not `nemotron_h`; llama.cpp selects `LLM_ARCH_NEMOTRON_H_MOE` when `num_experts_per_tok` present in converted config). All live GGUFs inspected: GGUF v3, 401 tensors, 52 layers, expert weights fused. Metadata keys of note:
- `general.architecture=nemotron_h_moe`
- `general.file_type` varies by quant (e.g. 25 for netprojects IQ4_NL, 30 for mradermacher IQ4_XS)
- `nemotron_h_moe.block_count=52`
- `nemotron_h_moe.context_length=1048576`
- `nemotron_h_moe.embedding_length=2688`
- `nemotron_h_moe.feed_forward_length=[0,1856,0,1856,0,0,...]` (length 52; non-zero only on E layers)
- `nemotron_h_moe.attention.head_count=32`
- `nemotron_h_moe.attention.head_count_kv=[0,...,2 at 5,12,19,26,33,42,...]` (0 on non-attention layers)
- `nemotron_h_moe.attention.key_length=128`, `value_length=128`
- `nemotron_h_moe.attention.layer_norm_rms_epsilon=1e-5`, `layer_norm_epsilon=1e-5`
- `nemotron_h_moe.expert_count=128`, `expert_used_count=6`, `expert_group_count=1`, `expert_group_used_count=1`
- `nemotron_h_moe.expert_feed_forward_length=1856`, `expert_shared_feed_forward_length=3712`, `expert_shared_count=1`
- `nemotron_h_moe.expert_weights_norm=true`, `expert_weights_scale=2.5`
- `nemotron_h_moe.ssm.conv_kernel=4`, `ssm.state_size=128`, `ssm.group_count=8`, `ssm.inner_size=4096`, `ssm.time_step_rank=64`
- `nemotron_h_moe.rope.freq_base=10000.0`, `rope.dimension_count=84` (converter artifact, **unused**: NoPE via `LLAMA_ROPE_TYPE_NONE`)
- `tokenizer.ggml.add_bos_token=true`, `add_eos_token=false`, `bos=1`, `eos=11`, `padding=11`, `unknown=0`

### GGUF → HF tensor map (GGUF shape = ggml `ne` order; HF dims are reversed)

| GGUF tensor | GGUF shape (ne) | HF tensor | HF shape |
|---|---|---|---|
| `token_embd.weight` | `(2688, 131072)` | `backbone.embeddings.weight` | `[131072, 2688]` |
| `output_norm.weight` | `(2688)` | `backbone.norm_f.weight` | `[2688]` |
| `output.weight` | `(2688, 131072)` | `lm_head.weight` | `[131072, 2688]` |
| `blk.i.attn_norm.weight` | `(2688)` | `backbone.layers.i.norm.weight` | `[2688]` |
| `blk.i.ssm_in.weight` (M) | `(2688, 10304)` | `...mixer.in_proj.weight` | `[10304, 2688]` |
| `blk.i.ssm_conv1d.weight` (M) | `(4, 6144)` | `...mixer.conv1d.weight` | `[6144, 1, 4]` |
| `blk.i.ssm_conv1d.bias` (M) | `(6144)` | `...mixer.conv1d.bias` | `[6144]` |
| `blk.i.ssm_dt.bias` (M) | `(64)` | `...mixer.dt_bias` | `[64]` |
| `blk.i.ssm_a` (M, no `.weight`) | `(1, 64)` | `...mixer.A_log` | `[64]`, **value = `-exp(A_log)`** |
| `blk.i.ssm_d` (M, no `.weight`) | `(1, 64)` | `...mixer.D` | `[64]`, direct |
| `blk.i.ssm_norm.weight` (M) | `(512, 8)` | `...mixer.norm.weight` | `[4096]` (8 groups × 512) |
| `blk.i.ssm_out.weight` (M) | `(4096, 2688)` | `...mixer.out_proj.weight` | `[2688, 4096]` |
| `blk.i.ffn_gate_inp.weight` (E) | `(2688, 128)` | `...mixer.gate.weight` | `[128, 2688]` |
| `blk.i.exp_probs_b.bias` (E) | `(128)` | `...mixer.gate.e_score_correction_bias` | `[128]` |
| `blk.i.ffn_up_exps.weight` (E) | `(2688, 1856, 128)` | stacked `...mixer.experts.{e}.up_proj.weight` e=0..127 | `[128, 1856, 2688]` (3D) |
| `blk.i.ffn_down_exps.weight` (E) | `(1856, 2688, 128)` | stacked `...mixer.experts.{e}.down_proj.weight` | `[128, 2688, 1856]` |
| `blk.i.ffn_up_shexp.weight` (E) | `(2688, 3712)` | `...mixer.shared_experts.up_proj.weight` | `[3712, 2688]` |
| `blk.i.ffn_down_shexp.weight` (E) | `(3712, 2688)` | `...mixer.shared_experts.down_proj.weight` | `[2688, 3712]` |
| `blk.i.attn_q.weight` (*) | `(2688, 4096)` | `...mixer.q_proj.weight` | `[4096, 2688]` |
| `blk.i.attn_k.weight` (*) | `(2688, 256)` | `...mixer.k_proj.weight` | `[256, 2688]` |
| `blk.i.attn_v.weight` (*) | `(2688, 256)` | `...mixer.v_proj.weight` | `[256, 2688]` |
| `blk.i.attn_output.weight` (*) | `(4096, 2688)` | `...mixer.o_proj.weight` | `[2688, 4096]` |

No biases exist for any of these linear projections. `ssm_a` is the only transformed tensor; everything else is transpose/reshape/dequantize. `token_embd` is **not** tied to `output.weight`.

---

## 8. Available GGUF checkpoints (verified via HF API + HTTP Range headers)

All Cascade-3 30B-A3B GGUFs found on HF (Dec 2026). Sizes are bytes / decimal GB / GiB.

| Rank | Repo / file | Size (GB / GiB) | Quant recipe (401 tensors) | Notes |
|---|---|---|---|---|
| **1 (recommended ≤19 GB)** | `netprojects/Nemotron-Labs-Cascade-3-30B-A3B-GGUF` — `Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL.gguf` | 17,977,126,016 B = 17.98 GB / 16.74 GiB | 163× IQ4_NL (all large matrices: `token_embd`, all 24 attn q/k/v/o, all 46 Mamba `ssm_in`/`ssm_out`, all 92 MoE expert up/down + shared up/down), 1× Q8_0 (`output.weight`), 237× F32 (all norms, conv1d weight+bias, `ssm_a`, `ssm_d`, `ssm_dt.bias`, `ssm_norm`, router `ffn_gate_inp`, `exp_probs_b.bias`) | **Imatrix** (`quantize.imatrix.file=imatrix.gguf`, dataset `calib-train.txt`); 10.3k downloads; exact standard `nemotron_h_moe` conversion; best balance of proven quality + imatrix + size |
| **2 (higher mixed precision)** | `0xref/Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-GGUF` — `Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-IQ4_NL.gguf` | 18,525,105,184 B = 18.53 GB / 17.25 GiB | 45× IQ4_NL (routed `down_exps` 23 + `up_exps` 22), 86× Q5_0, 33× Q8_0 (`token_embd`, all attn K/V, lm_head, etc.), 237× F32 | Larger/selective mix keeps embeddings+attention K/V at Q8_0, most attn/Mamba/shared at Q5_0/Q8_0, routed experts at IQ4_NL; **no embedded imatrix metadata**; FiskQ custom recipe |
| 3 | `mradermacher/Nemotron-Labs-Cascade-3-30B-A3B-GGUF` — `Nemotron-Labs-Cascade-3-30B-A3B.IQ4_XS.gguf` | 18,210,358,752 B = 18.21 GB / 16.96 GiB | 130× IQ4_NL, 29× IQ4_XS (`ssm_out` 23 + `attn_output` 6), 4× Q5_1 (`ffn_down_exps` 2 layers + `ffn_down_shexp` 2), 1× Q8_0 (lm_head), 237× F32 | Standard mradermacher recipe; mostly IQ4_NL with IQ4_XS only on outputs and a couple of Q5_1 downgrades; 1.45k downloads |
| 4 | `PatriotOSS/Patriot-Nemotron-Cascade-3-30B-A3B-GGUF` — `Patriot-Nemotron-Cascade-3-30B-A3B-IQ4_NL.gguf` | 18,898,099,456 B = 18.90 GB / 17.60 GiB | 118× Q8_0 (all attn 24, all Mamba `ssm_in`/`ssm_out` 46, all shared exps 46, `token_embd`, lm_head), 46× IQ4_NL (routed expert up/down), 237× F32 | Imatrix (`cascade3_imatrix.gguf`); keeps everything except routed experts at Q8_0; 4.5k downloads |
| 5 | `Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF` — `cascade-3-Q4_0-experts-Q8_0.gguf` | 18,898,091,424 B = 18.90 GB / 17.60 GiB | 118× Q8_0 (same non-expert set as Patriot), 46× Q4_0 (routed expert up/down), 237× F32 | No imatrix; Q4_0 on experts is below IQ4_NL quality; 18.7k downloads (largest due to popularity/hub ranking) |
| 6 | `Me-Daniel/Nemotron-Labs-Cascade-3-30B-A3B-GGUF` — `Nemotron-Labs-Cascade-3-30B-A3B-18.8G-IQ4_NL.gguf` | 18,788,120,672 B = 18.79 GB / 17.50 GiB | 68× Q8_0, 51× Q5_0, 45× IQ4_NL, 237× F32 | Mixed custom recipe |
| 7 | `zephel01/Nemotron-Labs-Cascade-3-30B-A3B-GGUF` — `Cascade-3-30B-A3B-E_IQ4_NL-R_Q8_0-18.9G.gguf` (also `E_Q4_0-R_Q8_0-18.9G.gguf`) | 18,898,099,424 B = 18.90 GB / 17.60 GiB | 118× Q8_0, 46× IQ4_NL, 237× F32 (IQ4_NL variant) | Same split as Patriot (experts E: IQ4_NL / rest R: Q8_0), no downloads yet |
| 8 | `Cha0tikdxv/Nemotron-Labs-Cascade-3-30B-A3B-GGUF` — `Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL-mix.gguf` | 18,898,099,296 B = 18.90 GB / 17.60 GiB | 118× Q8_0, 46× IQ4_NL, 237× F32 | Same split as Patriot/zephel01 |
| 9 | `prithivMLmods/NVIDIA-Nemotron-Labs-Cascade-3-30B-A3B-GGUF` — `nvidia-Nemotron-Labs-Cascade-3-30B-A3B.Q4_0.gguf` | 17,977,125,888 B = 17.98 GB / 16.74 GiB | 163× Q4_0 (all matrices), 1× Q8_0 (lm_head), 237× F32 | Uniform legacy Q4_0, no imatrix metadata; worse than IQ4_NL at same size |
| 10 | `mudler/Nemotron-Labs-Cascade-3-30B-A3B-APEX-GGUF` — `Nemotron-Cascade-3-30B-A3B-APEX-Mini.gguf` | 18,002,715,584 B = 18.00 GB / 16.77 GiB | 60× Q4_0, 36× Q5_0, 10× Q5_1, 28× IQ4_NL, 26× Q3_K, 3× Q4_K, 1× Q8_0, 237× F32 | Non-standard layer-adaptive APEX mix (Q3_K on many `ssm_out`, Q4_0/IQ4_NL split on routed experts); risky |
| above cap | `netprojects/Nemotron-Labs-Cascade-3-30B-A3B-GGUF` — `Nemotron-Labs-Cascade-3-30B-A3B-Q4_K_XL.gguf` | 22,833,954,944 B = 22.83 GB / 21.27 GiB | 24× Q8_0, 86× Q5_0, 18× Q4_K, 10× Q6_K, 25× Q5_1, 1× Q5_K, 237× F32 | Imatrix; best quality if ~23 GB is acceptable; same size `LayerFit-Q4_K_XL.gguf` |
| above cap | `mradermacher/Nemotron-Labs-Cascade-3-30B-A3B-GGUF` — `.Q4_K_M.gguf` (also prithiv, Cha0tikdxv Q4_K_M-GGUF, Jpluethe Q4_K_M; netprojects has Q4_K_XL not Q4_K_M) | 24,515,138,016 B = 24.52 GB / 22.83 GiB | standard Q4_K_M mix | Classic Q4_K_M exceeds 19 GB target (~24.5 GB); Q4_K_S is 21.92 GB |
| tiny | `0xref/...FiskQ-MXFP4.gguf` 17.12 GB; `Patriot...MXFP4_MOE.gguf` 17.98 GB; `netprojects...Q5_K_M.gguf` 26.04 GB; `Q8_0` 33.59 GB; `LayerFit-Q2_0` 9.72 GB / `Q2_0_M` 13.85 GB | | | not Q4 class |

Other reps: `Jpluethe/...Q4_K_M.gguf` 24.52 GB, `Cha0tikdxv/...Q4_K_M.gguf` 24.52 GB, `mradermacher/...Q4_K_M.gguf` 24.52 GB, `mradermacher/...Q4_K_S.gguf` 21.92 GB, `netprojects/...Q4_K_XL.gguf` 22.83 GB, `netprojects/...Q5_K_M.gguf` 26.04 GB, `netprojects/...Q8_0.gguf` 33.59 GB. Various derivative repos (APEX, FiskQ, Heretic, Abliterated, MLX) exist but are not needed.

### Exact download URL (recommended #1)
```
https://huggingface.co/netprojects/Nemotron-Labs-Cascade-3-30B-A3B-GGUF/resolve/main/Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL.gguf
```
17,977,126,016 bytes (16.74 GiB), `nemotron_h_moe`, 401 tensors, 52 layers, 163 IQ4_NL + 1 Q8_0 (`output.weight`) + 237 F32, embedded imatrix quant, embedded `chat_template` identical to `weights/chat_template.jinja`.

### Alternative if ≥23 GB accepted (best quality/size tradeoff)
```
https://huggingface.co/netprojects/Nemotron-Labs-Cascade-3-30B-A3B-GGUF/resolve/main/Nemotron-Labs-Cascade-3-30B-A3B-Q4_K_XL.gguf
```
22,833,954,944 bytes (21.27 GiB), same imatrix recipe with Q5_0/Q5_1/Q4_K/Q6_K mix. Note Q4_K_M at 24.52 GB is larger than Q4_K_XL and outside the requested 15–19 GB band.

### Verification script (header parsing)
The GGUF header metadata is ~7.9 MB due to embedded 131k-token vocabulary (`tokenizer.ggml.tokens` array); request first ~16 MB via Range if re-parsing metadata, though tensor data offsets extend across the file. All 401 tensor infos verify architecture `nemotron_h_moe`, layer arrays of length 52 with `head_count_kv=2` only at indices 5,12,19,26,33,42, `expert_count=128`, `expert_used_count=6`, `expert_shared_count=1`, `ssm.group_count=8`, `ssm.inner_size=4096`, `ssm.state_size=128`, `ssm.time_step_rank=64`, `expert_weights_scale=2.5`.
