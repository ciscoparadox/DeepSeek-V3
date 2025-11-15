# DeepSeek-V3 Inference/Runtime Autopsy

**Analysis Date:** 2025-11-15
**Repository:** DeepSeek-V3
**Focus:** Inference/Serving Architecture (NOT training)

---

## Executive Summary

DeepSeek-V3 provides a **lightweight, self-contained inference implementation** in the `/inference` directory. The design prioritizes:

- **Simplicity:** ~250 lines for generation, ~800 lines for full model architecture
- **Efficiency:** Native FP8 quantization with custom Triton kernels
- **Scalability:** Tensor parallelism for multi-GPU/multi-node deployment
- **Modularity:** Clean separation between model, serving, and utilities

The architecture follows a **6-stage pipeline** from raw text input to final response, with clear boundaries between text processing, numerical computation, and output formatting.

---

## Part A – Key Inference Components

### Directory Structure

```
inference/
├── generate.py              # Main entrypoint (CLI, interactive, batch)
├── model.py                 # Full model architecture (Transformer, MLA, MoE)
├── kernel.py                # Custom Triton kernels (FP8 quantization, GEMM)
├── convert.py               # HF → Demo format weight conversion
├── fp8_cast_bf16.py         # FP8 ↔ BF16 weight conversion
├── requirements.txt         # Dependencies (torch, triton, transformers, safetensors)
└── configs/
    ├── config_671B.json     # DeepSeek-V3 (671B params, 256 experts)
    ├── config_236B.json     # DeepSeek-V2
    └── config_16B.json      # Smaller variant
```

### Key Components

#### 1. `generate.py` - Main Entrypoint (186 lines)

**Responsibilities:**
- CLI argument parsing and distributed initialization
- Model + tokenizer loading
- Interactive REPL or batch processing
- Autoregressive generation loop with sampling

**Key Functions:**
- `main()`: Initialize distributed context, load model/tokenizer, run inference loop
- `generate()`: Autoregressive generation with KV caching and temperature sampling
- `sample()`: Gumbel-max trick for numerically stable sampling

**Usage:**
```bash
torchrun --nnodes 2 --nproc-per-node 8 generate.py \
  --ckpt-path /path/to/weights \
  --config configs/config_671B.json \
  --interactive \
  --temperature 0.7 \
  --max-new-tokens 200
```

**Two Modes:**
1. **Interactive:** REPL chat with conversation history (`/clear`, `/exit` commands)
2. **Batch:** Process prompts from file, output completions

---

#### 2. `model.py` - Model Architecture (800 lines)

**Core Classes:**

**`Transformer`** (Lines 738-798)
- Main model class
- Embedding → N layers → Norm → LM head
- Precomputed RoPE frequencies
- Handles vocabulary all-gather for multi-GPU

**`Block`** (Lines 696-735)
- Single transformer layer: Attention + FFN
- Residual connections with RMSNorm
- First 3 layers: Dense MLP, rest: MoE

**`MLA` - Multi-head Latent Attention (Lines 396-497)
- DeepSeek's efficient attention mechanism
- Low-rank projections for Q/KV (LoRA-style)
- Separate RoPE for queries and keys
- **Two implementations:**
  - `naive`: Store full K/V cache
  - `absorb`: Store compressed KV + positional embeddings (memory efficient)
- KV cache updated in-place each forward pass

**`MoE` - Mixture of Experts (Lines 636-693)
- Routed experts (256 for V3) + shared experts (1 for V3)
- `Gate`: Sigmoid/softmax scoring with top-k selection (k=8)
- Group-limited routing (4 of 8 expert groups)
- Expert parallelism: Sharded across GPUs, all-reduce after computation

**`MLP`** (Lines 500-532)
- SwiGLU activation: `w2(silu(w1(x)) * w3(x))`
- Used in dense layers and as expert networks

**Parallel Layers:**
- `ParallelEmbedding`: Vocabulary sharded across ranks
- `ColumnParallelLinear`: Split output dimension
- `RowParallelLinear`: Split input dimension, all-reduce after
- `Linear`: Base class with FP8 quantization support

**Position Encoding:**
- `precompute_freqs_cis()`: Rotary embeddings with YaRN extension
- `apply_rotary_emb()`: Complex-valued rotation

---

#### 3. `kernel.py` - Custom Triton Kernels (197 lines)

**Performance-Critical Operations:**

**`act_quant` / `act_quant_kernel`** (Lines 9-57)
- Dynamic activation quantization (BF16 → FP8)
- Block-wise scaling (default 128 elements/block)
- `amax / 448` scaling with optional `ue8m0` format (power-of-2 scales)

**`weight_dequant` / `weight_dequant_kernel`** (Lines 60-110)
- Weight dequantization (FP8 → BF16)
- 2D block-wise (128x128)
- Used when `gemm_impl="bf16"`

**`fp8_gemm` / `fp8_gemm_kernel`** (Lines 113-196)
- FP8 matrix multiplication with scaling
- Auto-tuned configs (block sizes, pipeline stages)
- Fused scaling in accumulation: `dot(A, B) * scale_A * scale_B`
- Used when `gemm_impl="fp8"` (faster, lower memory)

**Design Philosophy:**
- Triton kernels for GPU-specific optimizations
- Block-wise quantization balances accuracy vs. overhead
- Dual paths (BF16 vs. FP8 GEMM) for compatibility vs. performance

---

#### 4. `convert.py` - Weight Conversion (97 lines)

**Purpose:** Convert HuggingFace checkpoint → Demo format with tensor parallelism

**Process:**
1. Load all `.safetensors` files from HF directory
2. Rename layers (HF naming → internal naming via `mapping` dict)
3. Shard tensors across `model_parallel` ranks:
   - Vocabulary: Split embedding/LM head
   - Attention: Split heads dimension
   - FFN: Split intermediate dimension
   - Experts: Distribute across ranks (256 experts / 16 GPUs = 16/rank)
4. Save per-rank files: `model{rank}-mp{world_size}.safetensors`
5. Copy tokenizer files

**Note:** Skips layer 61 (MTP module) - only loads main model weights

---

#### 5. `fp8_cast_bf16.py` - Precision Conversion (113 lines)

**Purpose:** Convert FP8 weights ↔ BF16 for frameworks without FP8 support

**Process:**
1. Load FP8 weight files with `weight_scale_inv` tensors
2. Dequantize: `weight_dequant(fp8_weight, scale_inv)` per block
3. Save BF16 weights (drop `_scale_inv` tensors)
4. Update `model.safetensors.index.json` to remove scale references

**Memory Management:**
- Caches 2 most recent files to minimize reloading
- Processes files sequentially with `torch.cuda.empty_cache()`

---

#### 6. Config Files - Model Specifications

**`config_671B.json` - DeepSeek-V3:**
```json
{
  "vocab_size": 129280,
  "dim": 7168,
  "n_layers": 61,
  "n_heads": 128,
  "n_routed_experts": 256,
  "n_activated_experts": 8,
  "n_expert_groups": 8,
  "n_limited_groups": 4,
  "q_lora_rank": 1536,
  "kv_lora_rank": 512,
  "dtype": "fp8"
}
```

**Key Parameters:**
- **MoE:** 256 routed experts, 1 shared expert, top-8 routing
- **MLA:** Low-rank Q (1536) and KV (512) projections
- **Precision:** Native FP8 (converted from training)
- **Context:** 128K max sequence length (via YaRN RoPE extension)

---

## Part B – End-to-End Inference Pipeline

### Step 1: Initialization & Model Loading

**File:** `generate.py:81-120`

**Input:** CLI arguments (checkpoint path, config, hyperparams)

**Process:**
1. Initialize PyTorch distributed (NCCL backend)
2. Set device (CUDA), dtype (bfloat16), seed
3. Load config JSON → `ModelArgs` dataclass
4. Instantiate `Transformer(args)` on GPU
5. Load HuggingFace tokenizer
6. Load sharded weights: `model{rank}-mp{world_size}.safetensors`
7. Warmup: Generate 2 tokens from dummy prompt

**Output:** Initialized model, tokenizer, distributed context

**Multi-GPU:**
- Each rank loads only its shard (vocabulary, heads, experts)
- Vocabulary split: Each rank has `vocab_size // world_size` embeddings
- Expert split: Each rank has `n_experts // world_size` experts

---

### Step 2: Request Normalization

**File:** `generate.py:139-140, 149`

**Input:** Raw user prompt (string)

**Process:**
1. Build/update message list: `[{"role": "user", "content": prompt}]`
2. Apply chat template: `tokenizer.apply_chat_template(messages, add_generation_prompt=True)`
3. Tokenize to integer IDs

**Output:** `List[int]` - prompt token IDs

**Design:**
- Uses HuggingFace's template system (model-specific formatting)
- Maintains conversation history as list of dicts
- Stateful (interactive) vs. stateless (batch)

---

### Step 3: Input Preparation & Batching

**File:** `generate.py:51-59`

**Input:** Batch of tokenized prompts `List[List[int]]`

**Process:**
1. Validate prompt lengths ≤ `max_seq_len`
2. Calculate total length: `min(max_seq_len, max_new_tokens + max_prompt_len)`
3. Create padded tensor: `torch.full((batch_size, total_len), -1)`
4. Fill prompt tokens, create `prompt_mask`

**Output:** Padded token tensor on CUDA, position indices

**Batching Strategy:**
- Static batching (all sequences padded to same length)
- Right-padding (pad value = -1, out-of-vocab)
- Mask distinguishes prompt (don't sample) from generation (sample)

---

### Step 4: Model Forward Pass

**File:** `model.py:773-798`, `generate.py:60-71`

**Input (per iteration):** Tokens from `prev_pos` to `cur_pos`

**Process:**

**4a. Embedding** (Line 785)
```python
h = self.embed(tokens)  # [batch, seq_len] → [batch, seq_len, 7168]
```
- Vocabulary sharded: Each rank embeds its partition
- All-reduce to gather full embeddings

**4b. Position Encoding** (Line 786)
```python
freqs_cis = self.freqs_cis[start_pos:start_pos+seqlen]
```
- Precomputed RoPE frequencies (complex exponentials)
- YaRN extension for 128K context (vs. 4K base)

**4c. Causal Mask** (Lines 788-789)
```python
if seqlen > 1:
    mask = torch.full((seqlen, seqlen), float("-inf")).triu_(1)
```
- Upper triangular mask prevents attending to future tokens
- Only needed during prefill; decode (seqlen=1) has no mask

**4d. Transformer Layers** (Lines 790-791)
```python
for layer in self.layers:
    h = layer(h, start_pos, freqs_cis, mask)
```

Each `Block.forward()` does:
1. **Attention:** `x + MLA(attn_norm(x))`
   - Query projection: `wq_a → q_norm → wq_b` (low-rank) or direct `wq`
   - KV projection: `wkv_a → kv_norm → wkv_b` (low-rank, shared across heads)
   - Split Q into nope (no position) + pe (positional)
   - Apply RoPE to Q/K positional components
   - **Cache update:** `kv_cache[:batch, start_pos:end_pos] = kv`
   - Attention: `softmax(Q @ K^T / √d) @ V`
   - Two implementations:
     - `naive`: Standard attention with full K/V cache
     - `absorb`: Fuse KV projection into attention (memory efficient)
   - Output projection: `wo`

2. **Feed-Forward:**
   - **Dense layers (0-2):** `MLP`: `w2(silu(w1(x)) * w3(x))`
   - **MoE layers (3-60):**
     - **Gating:** `Gate` computes routing scores
       - Linear projection + sigmoid/softmax
       - Top-k selection (k=8), group-limited routing
     - **Expert computation:**
       - Scatter inputs to selected experts (sharded across GPUs)
       - Each expert: SwiGLU MLP
       - Weighted sum by routing weights
     - **Shared experts:** Always active (broadcast to all tokens)
     - All-reduce to gather expert outputs

**4e. Output** (Lines 792-797)
```python
h = self.norm(h)[:, -1]         # Take last token
logits = self.head(h)            # [batch, vocab_size]
# All-gather logits across ranks
```

**Output:** Logits `[batch, vocab_size]` for next token

**Performance Notes:**
- Tensor parallelism: Heads/FFN split across GPUs
- Expert parallelism: 256 experts / world_size per GPU
- KV cache: Stored locally (only covers local heads)
- All-reduce after RowParallel layers, all-gather for logits

---

### Step 5: Sampling & Decoding

**File:** `generate.py:14-27, 62-70`

**Input:** Logits from model forward

**Process:**
1. **Temperature scaling:** `logits /= max(temperature, 1e-5)`
2. **Sampling:**
   - `temperature > 0`: Gumbel-max trick `probs.div_(exponential).argmax()`
   - `temperature = 0`: Greedy `argmax`
3. **Prompt masking:** Use actual prompt tokens (don't sample)
4. **EOS check:** `finished |= (next_token == eos_id) & ~prompt_mask`
5. **Update position:** `prev_pos = cur_pos`
6. **Early stop:** Break if all sequences finished

**Output:** Next token ID appended to `tokens`

**Loop continues** until `max_new_tokens` or all finished

**Design:**
- Gumbel-max more stable than `torch.multinomial` on GPU
- Per-sequence tracking of finished states
- Prompt masking prevents corruption of user input

---

### Step 6: Postprocessing & Response Formatting

**File:** `generate.py:72-78, 142, 151`

**Input:** Generated token IDs (per sequence)

**Process:**
1. Slice completions: `tokens[prompt_len : prompt_len + max_new_tokens]`
2. Trim at EOS if present
3. Decode: `tokenizer.decode(tokens, skip_special_tokens=True)`
4. **Interactive mode:** Append to conversation history
5. **Batch mode:** Print prompt-completion pairs

**Output:** Plain text string (final response)

**Design:**
- Per-sequence trimming for batched outputs
- Idempotent (same tokens → same text)
- Stateful history management (interactive)
- No structured outputs (JSON, tool calls) - pure text

---

## Part C – Reusable Inference Design Template

### Overview

DeepSeek-V3's inference architecture is optimized for:
1. **Large-scale models** (671B params, MoE)
2. **Multi-GPU parallelism** (tensor + expert parallelism)
3. **Quantization** (native FP8 with dynamic activations)
4. **Stateful generation** (KV caching)

**Key principle:** Clean separation of concerns with well-defined interfaces between stages.

---

### Stage 1: `initialize_model`

**Purpose:** Bootstrap inference environment (one-time server startup)

**Inputs:**
- Model config (architecture hyperparameters)
- Checkpoint path (sharded weight files)
- Device config (GPU IDs, world size, rank)
- Precision (FP8, BF16, etc.)

**Outputs:**
- Initialized model with loaded weights
- Tokenizer instance
- Distributed communication context
- Cached resources (RoPE frequencies, empty KV buffers)

**Why This Design:**

1. **Config-driven architecture:**
   - Same code handles 16B, 236B, 671B models
   - Easy to A/B test architecture changes
   - No hardcoded dimensions

2. **Pre-allocated buffers:**
   - KV cache allocated once at startup (based on `max_batch_size`, `max_seq_len`)
   - Avoids dynamic allocation during inference (reduces latency)
   - Trade memory for speed

3. **Parallel initialization:**
   - Each rank loads only its shard (reduces memory, faster loading)
   - Vocabulary split across ranks
   - Expert distribution across ranks

4. **Precomputed embeddings:**
   - RoPE frequencies computed once (complex exponentials expensive)
   - Cached for all subsequent requests

**Adaptation Notes:**
- This is expensive (100s of GB weights) → do once at startup
- For serverless: Consider model caching, lazy loading, or smaller models
- For edge: Use quantized formats (INT4), pruned models

---

### Stage 2: `normalize_request`

**Purpose:** Transform raw input into standardized format

**Inputs:**
- Raw request (string, message array, structured data)
- Optional conversation history
- Generation params (temperature, max_tokens, stop sequences)

**Outputs:**
- Normalized messages (e.g., `[{role, content}]`)
- Validated parameters (clamped to safe ranges)
- Request metadata (ID, timestamp, context)

**Why This Design:**

1. **Chat template abstraction:**
   - Separates prompt formatting from tokenization
   - Model-specific templates (different models need different formats)
   - Easy to add new models without changing core logic

2. **Conversation state as data:**
   - Simple list of dicts (easy to serialize, extend, truncate)
   - No complex state machines
   - Stateless (history passed explicitly) or stateful (stored server-side)

3. **Parameter validation:**
   - Prevent OOM (`max_tokens > max_seq_len`)
   - Clamp temperature to safe range
   - Validate stop sequences

**Adaptation Notes:**
- Keep in high-level language (Python, JS) - string processing
- Use template engines (Jinja2, Handlebars)
- Consider: Multi-modal inputs (images, audio), system prompts, few-shot examples

---

### Stage 3: `build_model_inputs`

**Purpose:** Convert text → numerical tensors

**Inputs:**
- Normalized messages
- Tokenizer
- Batching config (batch size, padding strategy)

**Outputs:**
- Token ID tensor `[batch, seq_len]`
- Attention mask (marks padding vs. real tokens)
- Position IDs (if needed)
- Batch metadata (prompt lengths, boundaries)

**Why This Design:**

1. **Deferred tokenization:**
   - Text-level ops (Stage 2) separate from token-level (Stage 3)
   - Easier to swap tokenizers
   - Better error handling (catch tokenization errors before model forward)

2. **Dynamic batching:**
   - Can batch multiple requests for throughput
   - Simple strategy: Pack prompts, pad to max length
   - Advanced: Continuous batching (vLLM)

3. **Prompt masking:**
   - Binary mask: Prompt tokens (don't sample) vs. generation (sample)
   - Critical for correct autoregressive generation
   - Prevents sampling during prefill

4. **Padding strategy:**
   - Right-padding (model processes variable-length prompts correctly)
   - Pad value = -1 (out-of-vocab, catches bugs)
   - Left-padding can cause subtle errors

**Adaptation Notes:**
- **Batching strategies:**
  - Static: Fixed batch, pad to max (simple, lower utilization)
  - Dynamic: Variable batch sizes (better utilization)
  - Continuous: Add/remove sequences as they finish (vLLM, TGI)
  - Packing: Concatenate sequences with separators (no padding)
- **Tokenization:**
  - Python: HuggingFace `transformers`
  - Rust: `tokenizers` library (faster)
  - JS: `@xenova/transformers` (WebAssembly)

---

### Stage 4: `run_model`

**Purpose:** Execute neural network forward pass (heavy computation)

**Inputs:**
- Token IDs
- Current position (for KV cache)
- Cached K/V (from previous steps)
- Attention mask

**Outputs:**
- Logits `[batch, vocab_size]`
- Updated KV cache
- Optional: Intermediate activations

**Why This Design:**

**4a. Modular Layer Stack:**
- Each layer self-contained (`Block` = Attention + FFN)
- Composed via loop (not hardcoded)
- Easy to swap layers, add custom layers
- Enables architecture search

**4b. KV Cache Management:**
- **Mutable state** updated in-place
- Indexed by `start_pos:end_pos`
- Handles prefill (process all prompt tokens) and decode (one token)
- **Two implementations:**
  - `naive`: Store full K/V (simple, higher memory)
  - `absorb`: Store compressed latent + separate PE (lower memory, slight compute overhead)
- **Why cache?** Avoids recomputing attention for past tokens (O(n²) → O(n))

**4c. Parallelism Strategy:**

**Tensor Parallelism:**
- Split weight matrices across GPUs
- `ColumnParallel`: Split output dim (no sync until next layer)
- `RowParallel`: Split input dim (all-reduce after)
- Low latency (no pipeline bubbles)

**Expert Parallelism:**
- Each rank owns subset of experts (256 / world_size)
- Routing global, computation local
- All-reduce to gather results
- Load balancing via gating

**Why not Pipeline Parallelism?**
- Higher latency (bubble time)
- Better for training (amortize bubbles over many micro-batches)
- Tensor parallelism better for interactive inference

**4d. Quantization Integration:**

**FP8 Workflow:**
1. Weights stored as FP8 with per-block (128x128) scales
2. Activations quantized dynamically during forward (`act_quant`)
3. Two paths:
   - `gemm_impl="bf16"`: Dequantize weights → standard GEMM (easier)
   - `gemm_impl="fp8"`: FP8 GEMM with fused scaling (faster, less memory)

**Why block-wise scaling?**
- Better accuracy than per-tensor (captures local variation)
- Lower overhead than per-channel (fewer scale factors)
- 128x128 balances accuracy vs. memory

**Adaptation Notes:**

**Framework choices:**
- **Python:**
  - vLLM (PagedAttention, continuous batching)
  - TensorRT-LLM (NVIDIA optimized)
  - DeepSpeed-Inference (Microsoft, ZeRO inference)
  - SGLang (RadixAttention, fast MoE)
- **Node.js:**
  - Call Python subprocess (inefficient)
  - ONNX Runtime (limited model support)
- **Rust:**
  - Candle (HuggingFace, pure Rust)
  - burn (generic tensor framework)
- **C++:**
  - llama.cpp (CPU/GPU, GGUF format)
  - TensorRT (NVIDIA production)

**Deployment:**
- **Cloud:** Triton Inference Server, TorchServe, Ray Serve
- **Edge:** llama.cpp, MLC-LLM, ExecuTorch
- **Serverless:** Modal, Replicate, Banana

---

### Stage 5: `decode_outputs`

**Purpose:** Convert logits → discrete token IDs (sampling)

**Inputs:**
- Logits `[batch, vocab_size]`
- Sampling params (temperature, top-k, top-p)
- Generation state (token count, finished flags)
- Stop sequences, EOS token

**Outputs:**
- Next token ID (per sequence)
- Updated finished flags
- Optional: Token probabilities

**Why This Design:**

**5a. Temperature Scaling:**
- `logits /= temperature`
- `< 1`: Sharper (deterministic)
- `> 1`: Flatter (random)
- `= 0`: Greedy (argmax)

**5b. Sampling Algorithm:**
- **Gumbel-max trick:** `probs.div_(exponential_noise).argmax()`
- Equivalent to multinomial but more stable
- Avoids `torch.multinomial` (can be slow on GPU)

**5c. Prompt Masking:**
- Don't sample during prefill (use actual prompt tokens)
- Prevents corruption of user input
- Critical for correct generation

**5d. Early Stopping:**
- Track finished flags per sequence (EOS generated)
- Break loop if all finished (saves compute)
- Trim outputs at EOS during postprocessing

**Adaptation Notes:**

**Advanced sampling:**
- **Top-k:** Zero out all but top k logits
- **Top-p (nucleus):** Zero out tokens with cumulative prob > p
- **Min-p:** Zero out tokens with prob < p * max_prob
- **Repetition penalty:** Penalize recently generated tokens

**Constrained decoding:**
- **JSON schema:** Mask invalid tokens (e.g., `outlines` library)
- **Grammar-based:** CFG/regex constraints (`llama.cpp` grammars)
- **Logit processors:** Custom functions to modify logits

**Beam search:**
- Track multiple hypotheses (beam width k)
- Expand top-k at each step
- Prune low-probability beams
- Useful for translation, not chat

---

### Stage 6: `postprocess_and_structure_response`

**Purpose:** Transform token IDs → human-readable text

**Inputs:**
- Generated token IDs
- Tokenizer
- Original prompt metadata
- Formatting options

**Outputs:**
- Final text string
- Structured response (text, metadata, usage stats)
- Updated conversation history (if stateful)

**Why This Design:**

**6a. Token Trimming:**
- Slice: `tokens[prompt_len : prompt_len + max_new_tokens]`
- Trim at first EOS (don't return post-stop text)
- Per-sequence (handle batched outputs)

**6b. Detokenization:**
- Delegate to tokenizer (`decode()`)
- `skip_special_tokens=True`: Remove `<bos>`, `<eos>`, `<pad>`
- Handle byte-level encodings (non-ASCII text)

**6c. State Management:**
- **Interactive:** Append to conversation history (list of dicts)
- **Batch:** Stateless (just return text)
- History can be persisted, truncated, reset

**6d. Output Formatting:**
- Demo: Plain text
- Production: Wrap in JSON
```json
{
  "id": "req-123",
  "text": "Generated response",
  "usage": {
    "prompt_tokens": 50,
    "completion_tokens": 100,
    "total_tokens": 150
  },
  "finish_reason": "stop"
}
```

**Adaptation Notes:**

**Response formats:**
- **Plain text:** Simple, human-readable
- **JSON:** Structured, machine-readable
- **Streaming:** Server-sent events (SSE), WebSocket
- **Multi-turn:** Include conversation ID, turn index

**Metadata:**
- Token counts (billing, rate limiting)
- Latency breakdown (TTFT, inter-token latency)
- Model version, timestamp
- Safety scores (if using content filters)

**Conversation persistence:**
- In-memory (simple, loses on restart)
- Redis (fast, distributed)
- Database (PostgreSQL, MongoDB)
- Object storage (S3) for long-term

**Idempotency:**
- Same token IDs → same text (important for retries)
- Deterministic detokenization
- No side effects in this stage

---

## Cross-Cutting Design Patterns

### Pattern 1: Configuration-Driven Architecture

**What:**
- All hyperparameters in JSON config (not hardcoded)
- Same codebase handles different model sizes
- Config loaded at runtime

**Benefits:**
- Easy model swapping (just change config file)
- A/B testing (compare different architectures)
- No recompilation for architecture changes

**Example:**
```python
args = ModelArgs(**json.load(config_file))
model = Transformer(args)  # Works for 16B, 236B, 671B
```

---

### Pattern 2: Separation of Model from Serving

**What:**
- Model code (`model.py`) has zero HTTP/networking logic
- `generate.py` is thin CLI wrapper
- Real serving would be separate (FastAPI, Flask, etc.)

**Benefits:**
- Swap serving frameworks without touching model
- Test model independently
- Deploy same model via HTTP, gRPC, CLI, etc.

**Example Architecture:**
```
┌─────────────┐
│ FastAPI App │ ← HTTP requests
└──────┬──────┘
       │
       ▼
┌─────────────┐
│ generate()  │ ← Call from any framework
└──────┬──────┘
       │
       ▼
┌─────────────┐
│ Transformer │ ← Pure model code
└─────────────┘
```

---

### Pattern 3: Tensor Parallelism as First-Class Abstraction

**What:**
- `ParallelEmbedding`, `ColumnParallelLinear`, `RowParallelLinear` encapsulate sharding
- Higher-level code (attention, FFN) doesn't know about distribution
- All-reduce/all-gather hidden in layer implementations

**Benefits:**
- Scaling to more GPUs = change `world_size` in config
- Easy to test single-GPU (no code changes)
- Clean abstraction (model code unaware of parallelism)

**Example:**
```python
# This line is the same for 1 GPU or 16 GPUs
self.wo = RowParallelLinear(n_heads * v_head_dim, dim)
# RowParallelLinear handles:
# - Sharding input dimension
# - All-reduce after computation
# - Bias addition (only on rank 0)
```

---

### Pattern 4: Quantization via Dual Code Paths

**What:**
- Single `linear()` function dispatches based on weight dtype
- `if weight.element_size() == 1:` detects FP8
- Automatically uses quantized or non-quantized GEMM

**Benefits:**
- Mix precisions in same model (FP8 weights, BF16 activations)
- Easy conversion between formats
- No code duplication

**Example:**
```python
def linear(x, weight, bias):
    if weight.element_size() == 1:  # FP8
        x, scale = act_quant(x)
        return fp8_gemm(x, scale, weight, weight.scale)
    else:  # BF16
        return F.linear(x, weight, bias)
```

---

### Pattern 5: Autoregressive Generation as Simple Loop

**What:**
- Generation is `for` loop over positions
- Each iteration: Forward → Sample → Update cache
- No complex state machines

**Benefits:**
- Easy to debug, profile, modify
- Swap sampling strategies (greedy, beam, etc.)
- Clear control flow

**Example:**
```python
for cur_pos in range(start, total_len):
    logits = model.forward(tokens[:, prev_pos:cur_pos], prev_pos)
    next_token = sample(logits, temperature)
    tokens[:, cur_pos] = next_token
    if all_finished(): break
    prev_pos = cur_pos
```

---

## Adaptation Guidance

### When Porting to Another Stack

**1. Choose Your Serving Strategy:**

| Strategy | Latency | Throughput | Complexity | Use Case |
|----------|---------|------------|------------|----------|
| Stateful KV cache | Low | Medium | High | Interactive chat |
| Stateless (regenerate) | High | Low | Low | One-off queries |
| Continuous batching | Low | High | Very High | Production serving |
| Static batching | Medium | Medium | Low | Batch processing |

**DeepSeek's choice:** Stateful + static batching (optimized for interactive use)

---

**2. Select Parallelism:**

| Type | Latency | Throughput | Memory | Best For |
|------|---------|------------|--------|----------|
| Tensor Parallelism | Low | Medium | High | Interactive (low latency) |
| Pipeline Parallelism | Medium | High | Low | Batch (high throughput) |
| Expert Parallelism | Low | High | Medium | MoE models |
| Data Parallelism | Medium | Very High | Medium | Independent requests |

**DeepSeek's choice:** Tensor + Expert (low latency for large model)

---

**3. Pick Quantization:**

| Format | Quality | Speed | Memory | Hardware |
|--------|---------|-------|--------|----------|
| BF16 | Best | Baseline | Baseline | Any GPU |
| FP8 | Excellent | 2x | 2x | H100, H200 |
| INT8 | Good | 2-3x | 4x | Most GPUs |
| INT4 | Fair | 4x | 8x | CPU, mobile |

**DeepSeek's choice:** FP8 (native training format, H100 optimized)

---

**4. Stage-Specific Recommendations:**

**Stage 1 (init):**
- Python: `torch.load()`, `safetensors`
- Rust: `safetensors`, `candle`
- Focus: Lazy loading, mmap, parallel shard loading

**Stage 2 (normalize):**
- Keep in high-level language (Python, JS)
- Use template libraries
- Consider: Input validation, sanitization, abuse detection

**Stage 3 (build_inputs):**
- Python: HuggingFace `transformers`
- Rust: `tokenizers` library
- JS: `@xenova/transformers`
- Consider: Batching strategy (static, dynamic, continuous)

**Stage 4 (run_model):**
- Python: vLLM, TensorRT-LLM, SGLang, DeepSpeed
- Rust: Candle, burn
- C++: llama.cpp, TensorRT
- Consider: Framework vs. custom (flexibility vs. performance)

**Stage 5 (decode):**
- Any language (not performance-critical)
- Use libraries: `outlines` (constrained), `guidance` (grammars)
- Consider: Sampling diversity, constrained decoding

**Stage 6 (postprocess):**
- High-level language
- Focus: Response formatting, logging, monitoring
- Consider: Streaming (SSE), caching, rate limiting

---

### Key Decisions to Make

**1. Stateful vs. Stateless:**
- **Stateful:** Store KV cache server-side (lower latency, sticky routing)
- **Stateless:** Regenerate each turn (simpler, scales horizontally)

**2. Batching:**
- **Static:** Fixed batch, pad to max (simple, DeepSeek's approach)
- **Dynamic:** Variable batch sizes (better utilization)
- **Continuous:** Add/remove sequences as they finish (vLLM, highest throughput)

**3. Distribution:**
- **Single GPU:** Simplest (fits model? Or quantize?)
- **Multi-GPU:** Tensor parallelism (low latency)
- **Multi-node:** Pipeline or tensor+pipeline (very large models)

**4. Precision:**
- **FP8:** Cutting-edge (H100+ only, best quality/speed)
- **INT8:** Widely supported (most GPUs, good quality)
- **INT4:** Extreme compression (CPU, edge, lower quality)

**5. Framework:**
- **Use existing:** Faster deployment (vLLM, TGI, TensorRT-LLM)
- **Build custom:** More control (flexibility, optimizations)

---

## Summary: What Makes This Design Portable

**1. Clear Stage Boundaries:**
- Each stage has well-defined inputs/outputs
- Easy to replace individual stages
- Example: Swap Stage 4 (PyTorch → ONNX) without touching others

**2. Separation of Concerns:**
- Model code doesn't know about HTTP
- Serving code doesn't know about attention
- Tokenization separate from model
- Configuration separate from code

**3. Minimal Dependencies:**
- Core model: Just PyTorch, Triton
- Serving: Just CLI (add FastAPI/Flask separately)
- No vendor lock-in

**4. Configuration-Driven:**
- Change model size: Edit JSON
- Change parallelism: Change `world_size`
- Change precision: Set `dtype` field

**5. Stateless-Friendly:**
- Conversation history is data (list of dicts)
- Can be serialized, stored externally
- Or regenerate (stateless mode)

**6. Observable:**
- Each stage logs inputs/outputs
- Easy to add metrics (latency, throughput)
- Simple control flow (for loop, not async/callback hell)

---

## References

**Source Files:**
- `inference/generate.py` - Main entrypoint
- `inference/model.py` - Model architecture
- `inference/kernel.py` - Custom kernels
- `inference/convert.py` - Weight conversion
- `inference/fp8_cast_bf16.py` - Precision conversion
- `inference/configs/config_671B.json` - Model config

**External Systems Mentioned:**
- vLLM - High-throughput serving
- TensorRT-LLM - NVIDIA optimized
- SGLang - Fast MoE/MLA
- llama.cpp - CPU/edge deployment

**Key Concepts:**
- MLA (Multi-head Latent Attention) - DeepSeek's efficient attention
- MoE (Mixture of Experts) - Sparse model architecture
- KV Cache - Autoregressive generation optimization
- RoPE (Rotary Position Embedding) - Positional encoding
- YaRN - Extended context via interpolation
- FP8 - 8-bit floating point quantization

---

**End of Autopsy**
