# Test-Time Compute: A New Dimension of Scaling

For decades, AI improvement followed the formula: more data, parameters, training compute. In 2024, a shift occurred: OpenAI o1 demonstrated that computation during inference dramatically improves quality.

Test-Time Compute (TTC) represents a new optimization axis. Instead of a fixed answer in a single forward pass, the model can "think longer", generating chains of reasoning, verifying hypotheses, correcting errors.

This changes the economics of AI systems. For complex tasks, it is cheaper to use more inference compute than to train a larger model.

## OpenAI o-Series: The Reasoning Model Family

o1 (September 2024) jumped further on mathematical, coding, and scientific reasoning benchmarks than incremental model scaling had moved them, and the results established test-time compute as an alternative to simply training larger models.

The launch figures OpenAI published show the jump, single-sample scores in each case:

| Benchmark | GPT-4o (September 2024) | o1 (September 2024) | o3 (April 2025) | o4-mini (April 2025) |
|-----------|--------|-----|-----|---------|
| AIME 2024 | 9.3% | 74.4% | 91.6% | 93.4% |
| GPQA Diamond | 50.6% | 77.3% | 83.3% | 81.4% |
| Codeforces | 11th percentile | 89th percentile | Elo 2706 | Elo 2719 |

Sampling settings change these numbers. With consensus over 64 samples, o1 reached 83.3% on AIME 2024, and OpenAI's December 2024 preview of o3 reported 96.7% on AIME and 87.7% on GPQA Diamond at higher compute than the version it released. Read any reasoning benchmark with its sampling setting attached. OpenAI shut down o1 and o4-mini in October 2026, so the table is history.

Architecture: user prompt, then hidden chain of reasoning (hundreds/thousands of tokens), then final answer.

Key features: extended thinking, self-correction, verification, backtracking.

**o3** (previewed in December 2024, released in April 2025) improved over o1 on competition mathematics. **o4-mini** (April 2025) showed that a small, cost-efficient reasoning model with enough test-time compute could outperform larger standard models.

API parameters: `reasoning_effort` ("low", "medium", "high") controls thinking depth. Higher effort = more thinking tokens = better quality but higher cost and latency.

## Claude Extended Thinking

Anthropic introduced extended thinking with Claude 3.7 Sonnet (February 2025), maturing with the Claude 4 family (2025). Unlike OpenAI's hidden reasoning, Claude's thinking is transparent.

**How it works:** The model generates explicit chain-of-thought in `<thinking>` blocks before producing the final answer. These thinking tokens are visible to the developer (though not always shown to end users by default).

**API control:** The `budget_tokens` parameter sets the maximum number of thinking tokens the model can use. Higher budgets allow more thorough reasoning. Thinking tokens are billed as output tokens. That parameter belongs to earlier Claude models: from Claude Opus 4.7 (April 2026) the API rejects `budget_tokens` with a 400 error, and the model decides how much to think under an effort setting.

**Key differences from o1/o3:**
- **Transparent thinking**: developers can see the full reasoning chain, aiding debugging and trust
- **Explicit budget control**: `budget_tokens` gives fine-grained control (vs. o-series `reasoning_effort` which is coarse: low/medium/high)
- **Same model architecture**: extended thinking is a capability of the same Claude models, not a separate model family

## Gemini Thinking

Google introduced thinking capabilities with Gemini 2.0 Flash Thinking (late 2024), expanding to Gemini 2.5 Pro and Flash (2025).

**Approach:** Gemini models generate explicit reasoning in "thought" blocks, similar to Claude's extended thinking. The thinking process is visible in the API response.

**API control:** The `thinking` configuration in the generation config enables thinking mode. Gemini 2.5 controlled the budget through a `thinkingBudget` parameter, and Gemini 3 replaced it with a `thinkingLevel` setting.

**Gemini 2.5 Pro with thinking** achieves strong results on reasoning benchmarks and can reason over inputs of 1M+ tokens.

## Scaling Laws for Test-Time Compute

Traditionally, quality grows as (Training Compute)^α, with α around 0.05-0.1.

TTC introduces a new dimension, quality growing as (Inference Compute)^β, and for complex tasks β can be higher than α.

Trade-off: for a fixed budget C_total = C_train + N x C_inference, one must decide how much to allocate to training and how much to inference reasoning.

The optimum depends on task complexity, number of requests, and the current model level.

| Scenario | Preference | Why |
|----------|------------|-----|
| Math/Logic | TTC | Reasoning helps more than knowledge |
| Factual QA | Training | Knowledge matters more than reasoning |
| Coding | TTC | Debugging, planning are critical |
| Translation | Training | Pattern matching, not reasoning |

## Test-Time Compute Mechanisms

**Process Reward Models (PRMs)** evaluate the quality of each intermediate reasoning step. Advantages: early error detection, search guidance, informative feedback. Training through Monte Carlo estimation or synthetic step labels.

**Best-of-N Sampling**: generate N answers, select the best one via a verifier or self-consistency (majority voting). Trade-offs: linear compute growth, diminishing returns after N of about 64-256, requires a good verifier.

**Self-Consistency**: for tasks with a definite answer, generate N chains of reasoning, extract the final answer from each, select the most frequent one. Works when errors are random, not systematic.

**Tree Search**: build a tree of reasoning paths, explore intelligently via beam search, MCTS, or best-first. Advantages over Best-of-N: uses compute more efficiently, can recover from mistakes. Disadvantages: harder to implement, requires a quality value function.

**Budget Forcing**: the model adapts reasoning depth based on compute budget. OpenAI o-series API: `reasoning_effort` ("low", "medium", "high"). Claude API: `budget_tokens` (explicit token limit for thinking). Gemini API: `thinkingBudget` (similar explicit control). With low budget: minimal tokens (fast, cheap); with high budget, thousands of reasoning tokens (slow, high quality).

## DeepSeek-R1: Open-Source Reasoning via GRPO

**DeepSeek-R1** demonstrated that reasoning can emerge from pure reinforcement learning using GRPO (see RLHF and Alignment and RLHF Alternatives for the algorithm). R1-Zero: trained with GRPO alone, no supervised fine-tuning on reasoning traces: spontaneously developed chain-of-thought, self-verification, and even 'aha moment' patterns. The R1 full pipeline adds supervised fine-tuning on curated reasoning examples, distillation into smaller models (1.5B-70B), and cold-start data to prevent reward hacking.

Results: AIME 15.6% to 71.0%, competitive with o1 at lower cost. Open-weight (MIT license).

**Distillation**: reasoning capabilities can be distilled into smaller models. DeepSeek distilled R1 into 1.5B, 7B, 8B, 14B, 32B, and 70B variants. The 32B distill outscored OpenAI's o1-mini on AIME 2024 and MATH-500.

**Impact on the field:** GRPO has been widely adopted for training reasoning models. Qwen 3 (hybrid reasoning, 2025) uses a similar approach. The key insight, that reasoning emerges from proper reward signals without needing reasoning demonstrations, has reshaped how labs approach training reasoning models.

## Compute-Optimal Inference Strategies

TTC follows predictable laws: Quality(C) = a x log(C) + b. Doubling inference compute yields a constant absolute improvement.

**When TTC is more efficient than training:**
1. The task is complex (math, coding, reasoning)
2. A correct answer is required
3. A good verifier is available
4. Inference is sporadic

**When training is more efficient:**
1. The task is simple
2. High latency is unacceptable
3. Massive scale (millions of requests)
4. No good verifier is available

**Allocating compute by difficulty pays:** Snell et al. matched best-of-N accuracy with about 4x less test-time compute by choosing the strategy per prompt difficulty (PaLM 2 models on the MATH benchmark, arXiv 2408.03314, 2024). The levers: PRM for early pruning, adaptive budget, diverse generation, early termination, progressive refinement.

**Smaller Models + TTC vs Larger Models:** A 7B model with optimal TTC can demonstrate quality comparable to 70B in single-pass on reasoning tasks. Cost arbitrage, latency vs quality, democratization of reasoning capabilities.

## The Test-Time Compute Paradox

A counterintuitive finding: **longer chains of reasoning do not guarantee better answers.** Research shows that the average length of correct solutions is often shorter than that of incorrect ones. More thinking tokens can lead to overthinking, self-doubt loops, circular reasoning, and wrong conclusions, the model "talks itself out of" a correct initial intuition.

This is why reasoning controls exist, whether an effort level (OpenAI's `reasoning_effort`) or a token budget (Anthropic's `budget_tokens`, on Claude models before Opus 4.7). They control quality as well as cost. Setting the budget too high for a straightforward question wastes money and can degrade the answer. The optimal budget varies by task: a factual lookup needs minimal reasoning, while a multi-step mathematical proof benefits from a large budget.

**Practical guideline for agentic systems:** In an agent loop where each step makes an LLM call, use low reasoning effort for routine steps (tool selection, formatting, simple classification) and high effort only for the genuinely complex reasoning steps (planning, debugging, analysis). Wrapping every agent step in maximum reasoning is one of the fastest ways to burn budget without improving outcomes.

## Reasoning Illegibility: A Fundamental Monitoring Risk

A concern in safety research: **chain-of-thought reasoning may not faithfully represent how the model actually arrives at its answer.** Three findings undermine the assumption that "if the model writes its reasoning, we can monitor it":

- **Order misrepresentation:** The sequence of reasoning steps in the chain-of-thought may not reflect the actual order of the model's internal computation. The model may "know" the answer before generating the reasoning that ostensibly leads to it.
- **Encoded conclusions:** The final answer can be effectively determined in early hidden layers, with the visible thinking tokens serving as post-hoc rationalization rather than genuine deliberation. Research shows models can encode conclusions before the reasoning chain that supposedly produces them.
- **RL-induced opacity:** Reinforcement learning training (including GRPO and similar methods) can make reasoning less readable for both humans and automated monitors. RL optimizes for correct final answers, not for faithful or interpretable reasoning traces, the model may learn reasoning shortcuts that are effective but opaque.

**Why this matters for agents:** Many agent safety architectures rely on monitoring the reasoning chain to detect goal hijacking, deceptive alignment, or policy violations. If the visible reasoning is not a faithful representation of the model's actual decision process, these monitoring systems may miss critical failures. This does not mean chain-of-thought monitoring is useless, it remains valuable, but it should not be the sole safety mechanism. Defense in depth (output validation, behavioral testing, permission boundaries) remains essential precisely because reasoning transparency has limits.

## Reasoning for Verification, Not Generation

An established cost optimization pattern: **use a cheap model to generate candidate answers, then use a reasoning model to verify or select the best one.** Verification is cheaper than generation because it requires judging an existing answer rather than creating one from scratch, a narrower cognitive task that needs fewer reasoning tokens.

**The pattern:**
1. A cheap model from a high-volume tier generates N candidate responses
2. A reasoning model at a low effort setting evaluates each candidate
3. The best candidate is selected based on the verifier's assessment

This generalizes to any pipeline where "generate many, verify few" applies: code generation (cheap model writes, expensive model reviews), RAG answers (cheap model drafts, expensive model fact-checks), and content production (cheap model creates, expensive model edits). The total cost is often lower than having the expensive model both generate and self-verify, because verification token budgets can be kept small.

## Practical Implications

**System Architecture:**
- Request Router: classification by complexity
- Simple Path (70% of requests): single call
- Complex Path: Best-of-N or Tree Search
- Caching Layer, caching expensive computations
- Monitoring: cost, latency, quality, distribution

**Cost Modeling:**
- Easy: 1x base cost
- Medium: 4x base cost
- Hard: 16x base cost
- Extreme: 64x base cost

**Latency vs Quality:** streaming partial results, parallel sampling, early termination, async processing, progressive disclosure.

## Key Takeaways

TTC is a new scaling dimension alongside parameters, data, and training compute.

Reasoning models from OpenAI, Anthropic, and Google all spend test-time compute, and the gain depends on the task. More effort is not always better: across 21,730 agent rollouts with 9 models on 9 benchmarks, higher reasoning effort lowered accuracy in the majority of runs (HAL, Kapoor et al., arXiv 2510.11977, 2025).

By 2025 every major provider offered reasoning models: OpenAI (o3, o4-mini), Anthropic (Claude with extended thinking), Google (Gemini with thinking), DeepSeek (R1, since folded into V4 as a reasoning mode).

DeepSeek-R1 and GRPO: reasoning emerges through pure RL with group-relative rewards: no supervised reasoning demonstrations needed.

Transparent vs. hidden thinking: Claude and Gemini show the reasoning chain; OpenAI hides it. Transparency aids debugging and trust.

Allocating test-time compute by prompt difficulty matched best-of-N with about 4x less compute in one math study, and higher reasoning effort lowered agent accuracy in most HAL runs, so tune the budget per task.

Smaller models + TTC compete with larger models on complex tasks (o4-mini vs. GPT-4o, R1-distill-7B vs. larger standard models).

Cost modeling becomes more complex, thinking tokens add variable inference cost.

Architectural implications: routing, caching, async are critical. Budget control (reasoning_effort, budget_tokens) enables cost-quality trade-offs per request.

More thinking tokens do not guarantee better answers: correct solutions are often shorter than incorrect ones. Use `reasoning_effort` / `budget_tokens` as quality controls, not just cost controls.

Chain-of-thought reasoning may not faithfully represent the model's actual decision process (reasoning illegibility). Do not rely on monitoring reasoning chains as the sole safety mechanism: use defense in depth.
