# DeepSeek-V3 Agent Backend Analysis

**For**: Single-dev Node/Express backend calling DeepSeek API
**Focus**: Stealable patterns for agentic design (NOT local 8-GPU inference)
**Date**: 2025-11-15

---

## Part A: Repo Structure & Inference Code Map

### Directory Layout

```
DeepSeek-V3/
├── inference/              # ⭐ Core inference logic
│   ├── generate.py        # Main generation entry point
│   ├── model.py           # Architecture (Transformer, MLA, MoE)
│   ├── kernel.py          # FP8 quantization kernels
│   ├── fp8_cast_bf16.py   # Weight conversion utility
│   ├── convert.py         # HF → Demo format converter
│   └── configs/           # ⭐ JSON config files
│       ├── config_671B.json   # Full 671B model
│       ├── config_236B.json   # Mid-size MoE
│       └── config_16B.json    # Small MoE
├── README.md              # Overview, benchmarks, serving options
└── README_WEIGHTS.md      # Weight format details
```

### Key Inference Files

| File | Purpose | Key Functions/Classes |
|------|---------|----------------------|
| `inference/generate.py` | CLI generation loop | `generate()`, `sample()`, `main()` |
| `inference/model.py` | Model architecture | `Transformer`, `MLA`, `MoE`, `Gate`, `Block` |
| `inference/configs/*.json` | Model configs | N/A (JSON data) |
| `inference/kernel.py` | FP8 ops | `act_quant`, `weight_dequant`, `fp8_gemm` |

### Inference Pipeline (6-Stage Mapping)

The `generate.py` file demonstrates a clean separation:

```python
# Stage 1: Initialize Model
# Lines 112-116 in generate.py
with open(config) as f:
    args = ModelArgs(**json.load(f))  # Load JSON config
with torch.device("cuda"):
    model = Transformer(args)          # Instantiate from config

# Stage 2: Normalize Request
# Lines 140, 149 in generate.py
prompt_tokens = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True
)

# Stage 3: Build Model Inputs
# Lines 51-59 in generate.py (inside generate())
tokens = torch.full((batch_size, total_len), -1, ...)
# Fill prompt tokens into tensor

# Stage 4: Run Model (Forward Pass)
# Lines 61 in generate.py
logits = model.forward(tokens[:, prev_pos:cur_pos], prev_pos)

# Stage 5: Decode Outputs (Sampling)
# Lines 62-65 in generate.py
if temperature > 0:
    next_token = sample(logits, temperature)
else:
    next_token = logits.argmax(dim=-1)

# Stage 6: Postprocess & Structure Response
# Lines 72-78 in generate.py
completion_tokens = [
    toks[prompt_len:prompt_len+max_new_tokens]
    for toks in tokens.tolist()
]
# Then decode with tokenizer (line 142)
```

**Key Insight**: DeepSeek separates concerns at function boundaries, making each stage independently testable.

---

## Part B: DeepSeek-Specific Stealable Patterns

### Pattern 1: Config-Driven Model Selection

**Problem it solves:**
How to support multiple model sizes (16B, 236B, 671B) with the *same codebase* without hardcoding architecture details.

**How DeepSeek implements it:**
- Single `ModelArgs` dataclass (`inference/model.py:20-86`)
- JSON configs for each model variant (`inference/configs/*.json`)
- All architectural decisions driven by config:
  - MoE params: `n_routed_experts`, `n_activated_experts`, `n_expert_groups`
  - MLA params: `q_lora_rank`, `kv_lora_rank`, `qk_nope_head_dim`
  - Precision: `dtype` ("bf16" or "fp8")
  - Scaling: `route_scale`, `mscale`

**Example config diff (16B vs 671B):**
```json
// 16B: Small model
{
  "n_layers": 27,
  "n_routed_experts": 64,
  "n_activated_experts": 6,
  "q_lora_rank": 0,          // No LoRA compression
  "route_scale": 1.0,
  "dtype": "bf16"
}

// 671B: Full model
{
  "n_layers": 61,
  "n_routed_experts": 256,
  "n_activated_experts": 8,
  "q_lora_rank": 1536,       // LoRA for Q projection
  "route_scale": 2.5,
  "score_func": "sigmoid",   // vs "softmax" in 16B
  "dtype": "fp8"             // Native FP8!
}
```

**Why worth copying:**
- Your Node backend can use the SAME `llmClient.chat()` method for `deepseek-chat` vs `deepseek-reasoner` by swapping model names.
- Config-driven design lets you A/B test parameters (temperature, top_p) without code changes.
- Maps perfectly to environment variables or database configs in Express.

**Concrete takeaway for your backend:**
Store model configs in `server/config/llmProviders.json` instead of hardcoding:
```javascript
{
  "deepseek": {
    "models": {
      "chat": { "id": "deepseek-chat", "context": 64000, "cost_per_1m_in": 0.27 },
      "reasoner": { "id": "deepseek-reasoner", "context": 64000, "cost_per_1m_in": 0.55 }
    }
  }
}
```

---

### Pattern 2: Six-Stage Inference Pipeline with Clear Boundaries

**Problem it solves:**
Complex generation logic becomes unmaintainable if everything is in one function. Need clean separation for testing, logging, and error handling.

**How DeepSeek implements it:**
Each stage is a separate function with clear inputs/outputs:

```python
# inference/generate.py structure
main()                                    # Stage 1: Init
  ↓
tokenizer.apply_chat_template()          # Stage 2: Normalize
  ↓
generate(model, prompt_tokens, ...)      # Stages 3-6
  ↓ (inside generate)
  ├─ build token tensor                  # Stage 3: Build inputs
  ├─ model.forward()                     # Stage 4: Run model
  ├─ sample() or argmax()                # Stage 5: Decode
  └─ truncate to completion_tokens       # Stage 6: Postprocess
```

**Function signatures:**
```python
def generate(
    model: Transformer,
    prompt_tokens: List[List[int]],   # Already tokenized
    max_new_tokens: int,
    eos_id: int,
    temperature: float = 1.0
) -> List[List[int]]:                 # Returns raw token IDs
    # ...
```

**Why worth copying:**
- You can intercept between stages for logging, caching, or streaming.
- Error handling per stage (e.g., retry Stage 4 on timeout, cache Stage 2).
- Easy to add tool-calling hooks between Stage 5 and Stage 6.

**Concrete takeaway for your backend:**
Structure your `agentService.js` like this:
```javascript
class AgentOrchestrator {
  async processRequest(userInput) {
    const model = await this.initializeModel();           // Stage 1
    const normalized = this.normalizeRequest(userInput);  // Stage 2
    const modelInputs = this.buildModelInputs(normalized);// Stage 3
    const rawOutput = await this.runModel(modelInputs);   // Stage 4
    const decoded = this.decodeOutputs(rawOutput);        // Stage 5
    return this.postprocess(decoded);                     // Stage 6
  }
}
```

Each stage returns a value that the next stage consumes. No side effects.

---

### Pattern 3: MoE Efficiency Through Sparse Activation

**Problem it solves:**
671B total params would be too slow/expensive if you ran ALL experts. How to get high capacity without high cost?

**How DeepSeek implements it:**
- **Routed experts**: 256 experts total, but only **8 activated per token**
- **Shared experts**: 1-2 experts that ALWAYS run (baseline knowledge)
- **Expert groups + limited groups**: Hierarchical routing to reduce search space
  - `n_expert_groups: 8` → Divide 256 experts into 8 groups
  - `n_limited_groups: 4` → Only search top 4 groups
  - Reduces routing from 256 to ~128 effective experts

**Gate mechanism (`inference/model.py:535-599`):**
```python
class Gate(nn.Module):
    def forward(self, x):
        scores = linear(x, self.weight)  # Score all experts
        if self.score_func == "sigmoid":
            scores = scores.sigmoid()
        # Group-based filtering
        scores = scores.view(batch, n_groups, experts_per_group)
        top_groups = scores.topk(topk_groups)  # Pick top 4 of 8 groups
        # Mask out low-scoring groups
        scores.masked_fill_(mask, float("-inf"))
        # Final top-K within remaining experts
        indices = scores.topk(n_activated_experts)  # Pick 8
        weights = scores.gather(indices) * route_scale
        return weights, indices
```

**MoE forward (`inference/model.py:669-693`):**
```python
class MoE(nn.Module):
    def forward(self, x):
        weights, indices = self.gate(x)  # Get routing decisions
        y = torch.zeros_like(x)
        for i in range(n_routed_experts):
            idx, top = torch.where(indices == i)  # Which tokens use expert i?
            if idx.numel() == 0:
                continue
            y[idx] += self.experts[i](x[idx]) * weights[idx, top]
        z = self.shared_experts(x)  # Always run shared
        return y + z
```

**Why worth copying:**
- Your backend doesn't run MoE locally, BUT the design principle applies:
  - Don't call ALL tools/agents for every request
  - Route to top-K tools based on intent classification
  - Have a "shared expert" = always-available base tools (search, calculator)

**Concrete takeaway for your backend:**
```javascript
// agentService.js - Tool routing
async selectTools(userIntent) {
  const allTools = this.registry.getAllTools();  // 50 tools
  const scores = await this.scoreTools(userIntent, allTools);

  // Hierarchical routing (like expert groups)
  const toolGroups = ['search', 'data', 'code', 'api'];
  const topGroups = this.selectTopGroups(scores, topK=2);

  // Final top-K within groups
  const activatedTools = this.selectFromGroups(topGroups, topK=3);

  // Shared tools always active
  const sharedTools = ['basic_search', 'calculator'];

  return [...activatedTools, ...sharedTools];
}
```

Sparse activation = lower latency + lower cost.

---

### Pattern 4: Multi-Head Latent Attention (MLA) for KV Cache Efficiency

**Problem it solves:**
Standard attention caches K and V for every head (e.g., 128 heads × 128 dim = 16K dims). DeepSeek needs to cache 128K context at 128 heads = huge memory.

**How DeepSeek implements it:**
- Instead of caching full K/V per head, cache a **shared latent representation**
- `kv_lora_rank: 512` → Compress KV into 512-dim latent space
- At inference, project latent back to per-head K/V on the fly

**MLA architecture (`inference/model.py:396-497`):**
```python
class MLA(nn.Module):
    def __init__(self, args):
        # Query: optional LoRA compression
        if args.q_lora_rank > 0:
            self.wq_a = Linear(dim, q_lora_rank)
            self.wq_b = Linear(q_lora_rank, n_heads * qk_head_dim)

        # KV: always compressed
        self.wkv_a = Linear(dim, kv_lora_rank + qk_rope_head_dim)
        self.wkv_b = Linear(kv_lora_rank, n_heads * (qk_nope_head_dim + v_head_dim))

        # Cache the COMPRESSED representation
        self.kv_cache = zeros(batch, seq_len, kv_lora_rank)  # Only 512 dims!
        self.pe_cache = zeros(batch, seq_len, qk_rope_head_dim)

    def forward(self, x, start_pos, freqs_cis, mask):
        # Compute compressed KV
        kv = self.wkv_a(x)  # → kv_lora_rank dims
        # Cache it
        self.kv_cache[:, start_pos:end_pos] = self.kv_norm(kv)

        # At attention time, expand back to per-head
        q_nope = einsum("bshd,hdc->bshc", q_nope, wkv_b[:, :qk_nope_dim])
        scores = einsum("bshc,btc->bsht", q_nope, self.kv_cache)  # Absorb projection!
        ...
```

**Cache size comparison:**
- **Standard attention**: `batch × seq_len × n_heads × head_dim` = `1 × 128K × 128 × 128` = **2.1GB**
- **MLA**: `batch × seq_len × kv_lora_rank` = `1 × 128K × 512` = **66MB** (32× smaller!)

**Why worth copying:**
- Your Node backend doesn't manage KV cache, BUT the principle of **latent compression** applies:
  - Don't store full conversation history in memory
  - Compress old messages into embeddings/summaries
  - Expand on retrieval when needed

**Concrete takeaway for your backend:**
```javascript
// conversationManager.js
class ConversationCache {
  constructor() {
    this.fullHistory = [];      // Last N messages in full
    this.compressedHistory = []; // Older messages as embeddings
  }

  async addMessage(msg) {
    this.fullHistory.push(msg);
    if (this.fullHistory.length > 10) {
      // Compress oldest message
      const old = this.fullHistory.shift();
      const embedding = await this.embedMessage(old);  // Like kv_lora_rank
      this.compressedHistory.push({ id: old.id, embedding, summary: old.text.slice(0, 100) });
    }
  }

  async getContext(query) {
    // Always use full recent history
    const recent = this.fullHistory;

    // Retrieve relevant compressed history via similarity
    const relevantOld = await this.searchCompressed(query, topK=5);

    return [...relevantOld, ...recent];  // Expand compressed when needed
  }
}
```

Latent compression = lower memory + faster retrieval.

---

### Pattern 5: Auxiliary-Loss-Free Load Balancing

**Problem it solves:**
Traditional MoE uses auxiliary losses (like load balancing loss) to prevent expert collapse. This hurts model quality. How to balance experts without degrading performance?

**How DeepSeek implements it:**
- **No auxiliary loss during training** (mentioned in README)
- Instead, uses architectural choices:
  1. **Sigmoid scoring** (instead of softmax) → Experts can all be active
     ```python
     if self.score_func == "sigmoid":
         scores = scores.sigmoid()  # Not competitive!
     ```
  2. **Route scaling** → Amplify expert contributions
     ```python
     weights *= self.route_scale  # 2.5 for 671B, 16.0 for 236B
     ```
  3. **Expert groups + limited groups** → Force diversity by limiting group choices

**Gate with bias (`inference/model.py:582-583`):**
```python
if self.bias is not None:  # Only for 671B model
    scores = scores + self.bias  # Learnable per-expert bias
```

**Why worth copying:**
- Don't artificially penalize your routing logic with constraints
- Instead, design incentives into the architecture:
  - Use independent scoring (not competitive softmax)
  - Scale contributions to encourage participation
  - Add learnable biases to balance usage

**Concrete takeaway for your backend:**
```javascript
// toolRouter.js
class ToolRouter {
  async routeToTools(intent, allTools) {
    // Sigmoid-style scoring (NOT softmax)
    const scores = await Promise.all(
      allTools.map(tool => this.scoreToolIndependently(intent, tool))
    );

    // Apply learned biases (from usage stats)
    const biases = this.loadToolBiases();  // Boost underused tools
    const adjustedScores = scores.map((s, i) => s + biases[i]);

    // Top-K selection
    const topK = this.selectTopK(adjustedScores, k=5);

    // Route scaling (amplify confidence)
    const routeScale = 1.5;
    return topK.map(({ tool, score }) => ({
      tool,
      weight: score * routeScale
    }));
  }

  updateBiases() {
    // Penalize over-used tools, boost under-used
    const usage = this.getUsageStats();
    this.biases = usage.map(u => -Math.log(u.count + 1));
  }
}
```

Self-balancing through design, not losses.

---

## Part C: Direct Mapping to Node/Express Backend

### 1. DeepSeek Agent Profile

**TL;DR: How to configure DeepSeek in your app**

- **For deep reasoning** (math, code, planning):
  - Model: `deepseek-reasoner`
  - Temperature: `0.6` (DeepSeek recommendation)
  - Top-P: `0.95`
  - Max tokens: 32K (allow space for `<think>` reasoning)
  - Special handling: Response has `<think>...</think>` section + final answer
  - Use case: Complex agent tasks, multi-step planning

- **For fast chat** (simple Q&A, tool use):
  - Model: `deepseek-chat`
  - Temperature: `0.2-0.7` (lower = more deterministic)
  - Top-P: `0.95`
  - Max tokens: 8K (sufficient for most responses)
  - Use case: Quick responses, tool-heavy workflows

- **For tool usage / function calling**:
  - Model: `deepseek-chat` (V3.1+ has improved tool use)
  - Temperature: `0.2` (want reliable tool calls)
  - Enable: OpenAI-compatible `tools` parameter
  - Note: DeepSeek-V3.1 (Aug 2025) > V3 for agentic workflows

- **DeepSeek-specific quirks**:
  - `deepseek-reasoner` outputs reasoning tokens in `<think>` tags → Don't count toward final answer
  - Avoid greedy decoding (`temperature=0`) for reasoning model → Hurts diversity
  - Context: 128K training, but API supports up to 64K effective
  - Pricing: `deepseek-chat` ~$0.27/1M input, `deepseek-reasoner` ~$0.55/1M (2x for reasoning)

- **When to choose DeepSeek over others**:
  - ✅ Math/code reasoning (beats GPT-4 on AIME, Codeforces)
  - ✅ Long context understanding (LongBench v2: 48.7 vs GPT-4o 48.1)
  - ✅ Cost-conscious inference (cheapest frontier model)
  - ❌ Creative writing (Claude still better)
  - ❌ Strict safety constraints (DeepSeek more permissive)

---

### 2. Provider Config Snippet for `llmClient`

Drop this into your `server/agent/llmClient.js`:

```javascript
// server/config/llmProviders.js
const PROVIDER_CONFIGS = {
  deepseek: {
    // API Configuration
    baseURL: 'https://api.deepseek.com',
    authHeader: 'Authorization',
    authPrefix: 'Bearer',
    apiKeyEnv: 'DEEPSEEK_API_KEY',  // process.env.DEEPSEEK_API_KEY

    // Model Definitions
    models: {
      // Fast chat model (DeepSeek-V3)
      chat: {
        id: 'deepseek-chat',
        displayName: 'DeepSeek Chat (V3)',
        contextWindow: 64000,
        maxOutputTokens: 8192,
        pricing: {
          input: 0.27,   // per 1M tokens
          output: 1.10,  // per 1M tokens
          cached: 0.014  // cached input (if supported)
        },
        capabilities: ['chat', 'tools', 'streaming'],
        recommended: {
          temperature: 0.5,
          top_p: 0.95,
          frequency_penalty: 0,
          presence_penalty: 0
        }
      },

      // Reasoning model (DeepSeek-R1)
      reasoner: {
        id: 'deepseek-reasoner',
        displayName: 'DeepSeek Reasoner (R1)',
        contextWindow: 64000,
        maxOutputTokens: 32000,  // Needs space for <think> reasoning
        pricing: {
          input: 0.55,   // 2x more expensive (reasoning overhead)
          output: 2.19,
          cached: 0.014
        },
        capabilities: ['chat', 'reasoning', 'streaming'],
        recommended: {
          temperature: 0.6,  // DeepSeek's recommendation
          top_p: 0.95,
          frequency_penalty: 0,
          presence_penalty: 0
        },
        quirks: {
          hasReasoningTokens: true,
          reasoningTag: 'think',  // Outputs <think>...</think>
          // Extract final answer by removing reasoning
          parseResponse: (content) => {
            const thinkMatch = content.match(/<think>[\s\S]*?<\/think>/);
            if (thinkMatch) {
              return {
                reasoning: thinkMatch[0].replace(/<\/?think>/g, '').trim(),
                answer: content.replace(/<think>[\s\S]*?<\/think>/, '').trim()
              };
            }
            return { reasoning: null, answer: content };
          }
        }
      }
    },

    // Request Formatting (OpenAI-compatible)
    formatRequest: (messages, options) => {
      return {
        model: options.model || 'deepseek-chat',
        messages: messages,
        temperature: options.temperature ?? 0.5,
        top_p: options.top_p ?? 0.95,
        max_tokens: options.max_tokens,
        stream: options.stream ?? false,
        // DeepSeek supports OpenAI tools format
        tools: options.tools,
        tool_choice: options.tool_choice
      };
    },

    // Response Parsing
    parseResponse: (response, modelId) => {
      const choice = response.choices[0];
      const config = PROVIDER_CONFIGS.deepseek.models[modelId];

      // Handle reasoning model quirks
      if (config?.quirks?.hasReasoningTokens) {
        const parsed = config.quirks.parseResponse(choice.message.content);
        return {
          content: parsed.answer,
          reasoning: parsed.reasoning,  // Expose reasoning separately
          toolCalls: choice.message.tool_calls,
          finishReason: choice.finish_reason,
          usage: response.usage
        };
      }

      // Standard response
      return {
        content: choice.message.content,
        toolCalls: choice.message.tool_calls,
        finishReason: choice.finish_reason,
        usage: response.usage
      };
    },

    // Retry & Error Handling
    retryConfig: {
      maxRetries: 3,
      backoffMs: [1000, 2000, 4000],
      retryableStatuses: [429, 500, 502, 503, 504],
      retryableErrors: ['ECONNRESET', 'ETIMEDOUT']
    }
  },

  // Other providers...
  qwen: { /* ... */ },
  kimi: { /* ... */ },
  openai: { /* ... */ }
};

module.exports = { PROVIDER_CONFIGS };
```

---

### 3. Usage Example in `agentService.js`

```javascript
// server/agent/agentService.js
const { PROVIDER_CONFIGS } = require('../config/llmProviders');

class AgentService {
  constructor() {
    this.llmClient = new LLMClient(PROVIDER_CONFIGS);
  }

  async processAgentRequest(userInput, options = {}) {
    // Stage 1: Initialize (select model based on task complexity)
    const taskComplexity = this.analyzeComplexity(userInput);
    const provider = 'deepseek';
    const modelKey = taskComplexity > 0.7 ? 'reasoner' : 'chat';

    // Stage 2: Normalize request
    const messages = this.normalizeMessages(userInput);

    // Stage 3: Build model inputs
    const modelConfig = PROVIDER_CONFIGS[provider].models[modelKey];
    const requestOptions = {
      model: modelConfig.id,
      temperature: modelConfig.recommended.temperature,
      top_p: modelConfig.recommended.top_p,
      max_tokens: options.maxTokens || modelConfig.maxOutputTokens,
      tools: this.getAvailableTools()  // DeepSeek supports OpenAI tools
    };

    // Stage 4: Run model
    const response = await this.llmClient.chat(provider, messages, requestOptions);

    // Stage 5: Decode outputs
    const parsed = PROVIDER_CONFIGS[provider].parseResponse(response, modelKey);

    // Stage 6: Postprocess
    if (parsed.toolCalls) {
      // Execute tools and continue conversation
      return this.handleToolCalls(parsed.toolCalls, messages);
    }

    return {
      answer: parsed.content,
      reasoning: parsed.reasoning,  // Only present for reasoner model
      usage: parsed.usage,
      model: modelConfig.displayName
    };
  }

  analyzeComplexity(input) {
    // Simple heuristic: math/code/multi-step = high complexity
    const complexKeywords = ['calculate', 'prove', 'implement', 'analyze', 'plan'];
    const hasComplexKeyword = complexKeywords.some(kw => input.toLowerCase().includes(kw));
    return hasComplexKeyword ? 0.8 : 0.3;
  }
}
```

---

### 4. Advanced: Reasoning Token Handling

For `deepseek-reasoner`, handle reasoning tokens separately:

```javascript
// server/agent/reasoningHandler.js
class ReasoningHandler {
  async processWithReasoning(messages, options = {}) {
    const response = await this.llmClient.chat('deepseek', messages, {
      model: 'deepseek-reasoner',
      temperature: 0.6,
      max_tokens: 32000,  // Allow space for reasoning
      stream: options.stream || false
    });

    const parsed = this.parseReasoningResponse(response);

    // Log reasoning for debugging
    if (parsed.reasoning) {
      console.log('[DeepSeek Reasoning]:', parsed.reasoning);

      // Optionally store reasoning trace
      await this.storeReasoningTrace({
        query: messages[messages.length - 1].content,
        reasoning: parsed.reasoning,
        answer: parsed.answer,
        timestamp: Date.now()
      });
    }

    return parsed;
  }

  parseReasoningResponse(response) {
    const content = response.choices[0].message.content;

    // Extract <think>...</think>
    const thinkRegex = /<think>([\s\S]*?)<\/think>/;
    const match = content.match(thinkRegex);

    if (match) {
      return {
        reasoning: match[1].trim(),
        answer: content.replace(thinkRegex, '').trim(),
        fullResponse: content
      };
    }

    // No reasoning found (shouldn't happen with reasoner model)
    return {
      reasoning: null,
      answer: content,
      fullResponse: content
    };
  }
}
```

---

### 5. Cost Optimization Strategy

DeepSeek is cheap, but you can optimize further:

```javascript
// server/agent/costOptimizer.js
class CostOptimizer {
  selectModel(userQuery, conversationHistory) {
    // Use cheaper chat model for simple queries
    const isSimple = this.isSimpleQuery(userQuery);
    if (isSimple) {
      return { provider: 'deepseek', model: 'chat' };  // $0.27/1M
    }

    // Use reasoner for complex tasks
    const needsReasoning = this.needsDeepReasoning(userQuery);
    if (needsReasoning) {
      return { provider: 'deepseek', model: 'reasoner' };  // $0.55/1M
    }

    // Default to chat
    return { provider: 'deepseek', model: 'chat' };
  }

  isSimpleQuery(query) {
    // Heuristics: short, no code/math, factual
    return query.length < 100 &&
           !query.match(/```|math|calculate|proof|algorithm/i);
  }

  needsDeepReasoning(query) {
    // Keywords that benefit from reasoning model
    const reasoningKeywords = [
      'prove', 'explain why', 'step by step', 'analyze',
      'compare and contrast', 'what if', 'plan'
    ];
    return reasoningKeywords.some(kw =>
      query.toLowerCase().includes(kw)
    );
  }
}
```

---

## Summary: What to Steal

| DeepSeek Pattern | Your Node Backend Equivalent |
|------------------|------------------------------|
| **Config-driven model selection** | JSON configs for provider settings, env-based switching |
| **6-stage pipeline** | Separate functions: init → normalize → build → run → decode → postprocess |
| **MoE sparse routing** | Route to top-K tools, not all tools; have "shared" always-on tools |
| **MLA KV cache compression** | Compress old conversation history into embeddings |
| **Auxiliary-loss-free balancing** | Self-balancing tool router via biases, not penalties |
| **Native FP8 quantization** | Not applicable (API-first) |
| **Multi-token prediction** | Not applicable (API doesn't expose MTP yet) |
| **Reasoning tokens in `<think>`** | Parse and log reasoning separately from final answer |

**Your immediate action items:**
1. ✅ Copy the `PROVIDER_CONFIGS` snippet above into your codebase
2. ✅ Implement 6-stage pipeline in `agentService.js`
3. ✅ Add reasoning token parsing for `deepseek-reasoner`
4. ✅ Build tool routing inspired by MoE gating
5. ✅ Use config-driven model selection (cheap vs expensive)

**DeepSeek's superpower**: Efficient scaling through sparsity. Apply this to your agent's tool usage, not just LLM calls.
