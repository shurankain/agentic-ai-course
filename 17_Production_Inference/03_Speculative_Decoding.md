# Speculative Decoding: Accelerating Generation

## Idea

Autoregressive generation has a fundamental limitation: each token requires a full pass through the model. The next token depends on the previous one: parallelism is impossible.

Speculative decoding: generate multiple tokens in a single pass of the large model.

**Principle:**
1. A small fast model generates K candidate tokens
2. The large model verifies all K tokens in a single pass
3. Tokens approved by the large model are accepted
4. The rest are rejected, generation continues from the rejection point

With good prediction, K tokens are generated in the time of one pass of the large model plus K passes of the small one.

**Mathematical Correctness:**
Output distribution is identical to pure autoregressive sampling with the large model. This is an exact algorithm, not an approximation. Achieved through rejection sampling.

## How It Works

**Draft generation:**
The small model generates K tokens sequentially. It saves the tokens and the probabilities for acceptance/rejection.

**Target verification:**
The large model receives the prompt + all K draft tokens and performs a single pass. Thanks to causal attention, it computes probabilities for all K positions simultaneously. Instead of K separate passes. One batched pass.

**Acceptance/Rejection:**
For each draft token, probabilities are compared. If the target probability >= draft, the token is accepted. If lower, rejection sampling is triggered: a random number is generated, and the token is accepted with probability target/draft. Upon the first rejection, all subsequent tokens are discarded.

**Bonus token:**
After acceptance/rejection, an additional token is generated. If all K are accepted: from the target distribution. If rejected: from an adjusted distribution that compensates for the rejected probability mass.

## Acceptance Rate and Speedup

**Typical values:**
- Good draft model (same family): 70-90%
- Poor draft model: 30-50%
- EAGLE (feature-level): 85-95%

**Speedup depends on:**
- Acceptance rate
- Speed ratio between models
- Speculation length K

Calculation example: draft generates 4 tokens at 5ms each, target verification takes 50ms. With 80% acceptance, ~3-4 tokens are accepted plus bonus, totaling ~5 tokens in 70ms. Without speculation: 5 x 50ms = 250ms. Speedup 3.5x.

Optimal K is usually 3-8 tokens. Too large a K reduces acceptance (error accumulation). Too small a K underutilizes parallelism.

## Draft Model Selection

**Smaller models from the same family:**
LLaMA-70B + LLaMA-7B. Identical tokenizer (mandatory), similar training, architectural similarity. High acceptance 70-90%, speedup 1.5-2.5x. Trade-off: draft requires GPU memory.

**EAGLE and EAGLE-2:**
Draft operates at the feature level, not the token level. Target generates hidden states, a lightweight network predicts subsequent states, and tokens are extracted.

EAGLE (Li et al., ICML 2024): a 2.7x-3.5x latency speedup and doubled throughput on LLaMA2-Chat 70B in the authors' evaluation. Requires training a small autoregression head for each target model, which adds some memory.

EAGLE-2 (2024): Introduces **context-aware dynamic draft trees**. Instead of a fixed tree structure, EAGLE-2 builds the draft tree adaptively based on the confidence of each draft token. High-confidence tokens branch further; low-confidence tokens are pruned early. Results: speedup ratios of 3.05x to 4.26x across three model families and six tasks, 20% to 40% faster than EAGLE-1 (Li et al., EMNLP 2024).

**Medusa:**
Multiple prediction heads in the target model. Head 1: next token, Head 2: one token ahead, and so on. All heads are simple MLPs, running in parallel. Tree-based verification checks combinations. Minimal memory overhead (~2-5%), but requires fine-tuning. Acceptance 60-75%.

**Draftless Speculative Decoding (2024):**
Methods that avoid a separate draft model entirely:

**Jacobi decoding:** Initialize all positions with random tokens, then iteratively refine all positions in parallel using the target model. Each iteration is a single forward pass. When tokens converge (stop changing), generation is complete. No draft model needed, no additional memory. Speedup 1.5-2x for predictable outputs.

**Lookahead decoding (2024):** Combines Jacobi decoding with n-gram caching. During generation, observed n-grams are cached. When the model generates a token matching the start of a cached n-gram, the cached continuation is verified in parallel. Effectively "free" speculation from patterns already seen in the output.

**Token recycling (2024):** Reuses rejected tokens from previous speculation rounds as draft candidates for subsequent rounds. Rejected tokens are not discarded but stored in a pool. When generating the next draft, the pool is consulted first: tokens already computed by the target model are "recycled" as high-quality draft candidates. This is effectively free since the target model's logits for these positions were already computed during verification. Speedup improvement: +10-20% on top of base speculative decoding.

## When to Use

**Ideal:**
- Single-user or small-batch (1-4 requests)
- Long-form generation (100+ tokens)
- Significant size difference between models (at least 5-10x)
- Predictable outputs (code, factual QA, structured data)

**Do NOT use:**
- High-throughput batch serving (batch > 8-16)
- Memory-constrained environments
- Very short outputs (<20 tokens)
- Mismatched vocabularies (different tokenizers)

**Real-world speedups:**
- Code generation: 2-3x
- Chat/conversational: 1.5-2.5x
- Creative writing: 1.3-1.8x
- Structured data extraction: 2.5-3.5x

## Why Batching Cancels Speculation

The rule "do not use above batch 8 to 16" is the most surprising line in this lesson, and the reason behind it explains the whole technique.

Speculative decoding is free because decode is memory-bound. Generating one token at batch size 1 reads the entire KV-cache and performs almost no arithmetic, so the GPU's compute units sit idle waiting on memory. Verifying four draft tokens in that same pass costs almost nothing extra: the memory read already happened, and the extra matrix work fits in capacity that was going to waste. You are spending idle compute to buy latency.

Batching spends that same idle compute. Each additional concurrent request amortizes the weight read across more tokens, which is exactly what raises arithmetic intensity. Somewhere around batch 8 to 16 the workload crosses from memory-bound to compute-bound, and at that point the spare capacity speculation was living on is gone. Verification now competes with real requests for the same units, rejected tokens become pure waste, and aggregate throughput falls.

So the two techniques draw on one budget. A service optimizing per-token latency for a handful of interactive users should speculate. A service maximizing tokens per dollar across a full queue should batch. Running both hard is a configuration that looks thorough and performs worse than either alone.

Two consequences for capacity planning. The acceptance rate is the number to watch, not the speedup: below about 70% the rejected work outweighs the saving, and a draft model that was fine on English prose can fall below that on code or on another language without anything else changing. And speculation raises cost per token even when it lowers latency, because rejected tokens were computed and thrown away. On self-hosted hardware that shows up as reduced concurrency rather than as a line on an invoice, which makes it easy to miss.

## Trade-offs

**Memory vs Speed:**
Draft adds 10-30% to memory usage. In tight constraints, quantizing the target may be more beneficial.

**Latency vs Throughput:**
Optimizes per-request latency, may reduce aggregate throughput in batch serving.

**Quality guarantees:**
Mathematically preserves output distribution: identical quality is guaranteed.

**System constraints:**
Tokenizer compatibility (a shared vocabulary, or a configured vocabulary intersection), hardware requirements (additional memory), implementation complexity.

## Configuring and Measuring Speculation in a Serving Engine

Serving engines expose speculative decoding as server configuration, and the settings match across engines even where their names differ:

- **The method.** A separate draft model; a draft head trained on the target's hidden states, such as the EAGLE family, or the multi-token prediction heads some models ship with; or a draftless method that proposes tokens by matching the prompt and the text generated so far, as n-gram and suffix decoding do.
- **The draft model or head**, which must share the target's tokenizer unless the engine can map between vocabularies.
- **The number of speculative tokens per step**, often between 3 and 5 and found by testing on the workload. More tokens raise the possible gain and the waste when the draft is wrong.
- **The draft's parallelism**, usually a single GPU even when the target is split across several.

The names of these settings change between releases. vLLM, for example, moved every speculative setting into one JSON configuration object in version 0.8.2 (March 2025) and removed the separate flags, `--speculative-model` and `--num-speculative-tokens` among them, in version 0.8.3 two weeks later, so commands copied from older guides stopped working. Take the syntax from the documentation of the version you run.

Measure three numbers on your own traffic, with speculation off and on. The draft acceptance rate is the accepted draft tokens divided by the proposed ones; engines export both counts, and the ratio is the number to alert on. The mean acceptance length, the tokens emitted per verification step, says how much each step saves. Latency per output token at your real batch sizes shows whether the gain survives load, since it shrinks and can reverse as the batch grows, for the reason given in the section on batching above.

## Key Takeaways

Mathematical precision: output is identical to the target model, not an approximation.

Draft model selection is critical: acceptance rate determines speedup. EAGLE-2's context-aware dynamic trees topped Spec-Bench in 2024 at about 3-4x on coding tasks; newer head-based methods followed, so measure acceptance on your own workload.

Draftless methods (Jacobi, lookahead decoding) eliminate the draft model entirely. Token recycling reuses rejected tokens as free draft candidates.

Optimal for specific workloads: single-user, long-form. Large batch does not benefit, and the reason is that speculation and batching spend the same resource. Speculation is cheap only while decode is memory-bound and compute sits idle; batching raises arithmetic intensity until that idle compute is gone, somewhere around batch 8 to 16. Running both hard performs worse than either alone.

Watch the acceptance rate rather than the advertised speedup. Below about 70% the rejected work outweighs the saving, and a draft model that holds up on English prose can fall under that on code or another language with nothing else changed.

Speculation raises cost per token even while lowering latency, since rejected tokens were computed and discarded. On self-hosted hardware that surfaces as reduced concurrency rather than as an invoice line, which is why it goes unnoticed.

Trade-off: memory for latency: 10-30% memory overhead for 1.5-3x latency reduction.

Serving engines turn speculation on through configuration and export the counts behind the acceptance rate. Take the setting names from the documentation of the version you run, because they change between releases.
