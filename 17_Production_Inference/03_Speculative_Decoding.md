# Speculative Decoding: Accelerating Generation

Speculative decoding speeds up generation by letting a cheap drafter propose several tokens that the large model verifies in a single pass, and rejection sampling keeps the output distribution exactly that of the large model. The speedup depends on how many drafted tokens are accepted and shrinks as batches grow, so the decisions here are which drafter to use, when speculation pays at all, and how to measure it on your own traffic.

## Idea

Autoregressive generation has a hard limit: each token requires a full pass through the model, and the next token depends on the previous one, so the passes cannot run in parallel.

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

**Rough planning ranges** for the share of draft tokens accepted, without a single study behind them; the acceptance rate is the number to measure on your own traffic:
- Good draft model (same family): 70-90%
- Poor draft model: 30-50%
- EAGLE (feature-level): 85-95%

**Speedup depends on:**
- Acceptance rate
- Speed ratio between models
- Speculation length K

Calculation example (illustrative): draft generates 4 tokens at 5ms each, target verification takes 50ms, so a step takes 70ms. If each draft token is accepted with probability 0.8, independently of the others, a step yields on average (1 - 0.8^5) / (1 - 0.8), about 3.4 tokens, counting the one token the target contributes each step, a correction after a rejection or a bonus after full acceptance (Leviathan, Kalman, Matias, "Fast Inference from Transformers via Speculative Decoding", ICML 2023, arXiv 2211.17192). Without speculation those 3.4 tokens take about 170ms, so the speedup is about 2.4x. Only a step that accepts all four drafts yields 5 tokens in 70ms against 250ms, about 3.6x.

Optimal K is usually 3-8 tokens. Too large a K reduces acceptance (error accumulation). Too small a K underutilizes parallelism.

## Draft Model Selection

**Smaller models from the same family:**
LLaMA-70B + LLaMA-7B. A shared tokenizer (required unless the engine maps between vocabularies), similar training, architectural similarity. As a rough planning range without a single study behind it, such pairs accept 70-90% of draft tokens and speed decoding up by 1.5-2.5x, so measure on your own workload. Trade-off: the draft requires GPU memory.

**EAGLE and EAGLE-2:**
Draft operates at the feature level, not the token level. Target generates hidden states, a lightweight network predicts subsequent states, and tokens are extracted.

EAGLE (Li et al., ICML 2024): a 2.7x-3.5x latency speedup and doubled throughput on LLaMA2-Chat 70B in the authors' evaluation. Requires training a small autoregression head for each target model, which adds some memory.

EAGLE-2 (2024): Introduces **context-aware dynamic draft trees**. Instead of a fixed tree structure, EAGLE-2 builds the draft tree adaptively based on the confidence of each draft token. High-confidence tokens branch further; low-confidence tokens are pruned early. Results: speedup ratios of 3.05x to 4.26x across three model families and six tasks, 20% to 40% faster than EAGLE-1 (Li et al., EMNLP 2024).

**Medusa:**
Multiple prediction heads in the target model. The model's own head predicts the next token, Medusa head 1 the token after it, head 2 the one after that, and so on (Cai et al., arXiv 2401.10774). All heads are simple MLPs, running in parallel. Tree-based verification checks combinations. Minimal memory overhead (~2-5%), but requires fine-tuning. Acceptance 60-75%.

**Draftless Speculative Decoding (2024):**
Methods that avoid a separate draft model entirely:

**Jacobi decoding:** Initialize all positions with random tokens, then iteratively refine all positions in parallel using the target model. Each iteration is a single forward pass. When tokens converge (stop changing), generation is complete. No draft model needed, no additional memory. On its own it gains little over autoregressive decoding, because an iteration seldom fixes more than one token correctly (Kou et al., "CLLMs: Consistency Large Language Models", arXiv 2403.00835, 2024), so the practical gains come from lookahead decoding below and from models trained for consistency.

**Lookahead decoding (2024):** Combines Jacobi decoding with n-gram caching. During generation, observed n-grams are cached. When the model generates a token matching the start of a cached n-gram, the cached continuation is verified in parallel. Effectively "free" speculation from patterns already seen in the output.

**Token recycling (2024):** Keeps the candidate tokens that decoding would discard in an adjacency matrix and builds each draft tree from it with a breadth-first search. The tree is verified with tree attention, and every step's new candidates update the matrix. It needs no draft model and no training, uses under 2 MB of extra storage, and its authors report about 2x over autoregressive decoding across model sizes, about 30% ahead of other train-free methods (Luo et al., "Turning Trash into Treasure", ACL 2025, arXiv 2408.08696).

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
- Mismatched vocabularies (different tokenizers), unless the engine maps between them

**Illustrative speedups by task** (rough ranges without a single study behind them; measure on your own workload):
- Code generation: 2-3x
- Chat/conversational: 1.5-2.5x
- Creative writing: 1.3-1.8x
- Structured data extraction: 2.5-3.5x

## Why Batching Cancels Speculation

The rule "do not use above batch 8 to 16" is the most surprising line in this lesson, and the reason behind it explains the whole technique.

Speculative decoding is free because decode is memory-bound. Generating one token at batch size 1 reads every weight of the model and the whole KV-cache while performing almost no arithmetic per byte, so the GPU's compute units sit idle waiting on memory. Verifying four draft tokens in that same pass costs almost nothing extra: the memory read already happened, and the extra matrix work fits in capacity that was going to waste. You are spending idle compute to buy latency.

Batching spends that same idle compute. Each additional concurrent request amortizes the weight read across more tokens, which is exactly what raises arithmetic intensity, and each draft token adds work to every step. The weight multiplications alone stay memory-bound for a long way: in FP16 they reach the example GPU's balance point of about 330 operations per byte (1000 TFLOPS over 3 TB/s, Module 17, Inference Architecture) only near 330 tokens per step, about 65 sequences with four draft tokens each. The spare capacity usually runs out sooner through the other costs: every sequence still reads its own KV-cache, verification competes with real requests for the same units, rejected tokens become pure waste, and aggregate throughput falls. Where that happens depends on the model, the context length, and the hardware, so treat the batch 8 to 16 rule as a starting point to measure against.

So the two techniques draw on one budget. A service optimizing per-token latency for a handful of interactive users should speculate. A service maximizing tokens per dollar across a full queue should batch. Running both hard is a configuration that looks thorough and performs worse than either alone.

Two consequences for capacity planning. The acceptance rate is the number to watch, and its break-even follows from the draft's cost and K. With the costs in the calculation example above, each draft token at a tenth of a target pass and four draft tokens per step, speculation at batch 1 pays once per-token acceptance passes about 30%, and a cheaper draft or a smaller K lowers that line. A draft model that was fine on English prose can lose much of its acceptance on code or on another language without anything else changing. And speculation raises cost per token even when it lowers latency, because rejected tokens were computed and thrown away. On self-hosted hardware that shows up as reduced concurrency rather than as a line on an invoice, which makes it easy to miss.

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

Draft model selection is critical: acceptance rate determines speedup. EAGLE-2's context-aware dynamic trees reached about 4x to 5x on HumanEval code generation for 7B and 13B models in its authors' 2024 evaluation; newer head-based methods followed, so measure acceptance on your own workload.

Draftless methods (Jacobi, lookahead decoding) eliminate the draft model entirely. Token recycling reuses the candidate tokens that decoding would discard as free draft candidates.

Optimal for specific workloads: single-user, long-form. Large batch does not benefit, and the reason is that speculation and batching spend the same resource. Speculation is cheap only while compute sits idle. Batching spends that idle compute, and per-sequence cache reads, verification work, and rejected tokens use up the rest at a batch size that depends on model, context length, and hardware. Batch 8 to 16 is the rule of thumb to measure against. Running both hard performs worse than either alone.

Watch the acceptance rate rather than the advertised speedup. Its break-even follows from the draft's cost and K, about 30% per token in this lesson's example at batch 1, and a draft model that holds up on English prose can lose much of its acceptance on code or another language with nothing else changed.

Speculation raises cost per token even while lowering latency, since rejected tokens were computed and discarded. On self-hosted hardware that surfaces as reduced concurrency rather than as an invoice line, which is why it goes unnoticed.

Trade-off: memory for latency, in a rough planning range without a single study behind it: 10-30% memory overhead for a 1.5-3x latency reduction.

Serving engines turn speculation on through configuration and export the counts behind the acceptance rate. Take the setting names from the documentation of the version you run, because they change between releases.
