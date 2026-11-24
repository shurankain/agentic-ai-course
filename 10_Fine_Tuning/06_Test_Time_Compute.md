# Test-Time Compute: A New Dimension of Scaling

For decades, AI improvement followed the formula: more data, parameters, training compute. In 2024, a shift occurred: OpenAI o1 demonstrated that computation during inference dramatically improves quality.

Test-Time Compute (TTC) represents a new optimization axis. Instead of a fixed answer in a single forward pass, the model can "think longer", generating chains of reasoning, verifying hypotheses, correcting errors.

This changes the economics of AI systems, under conditions one study measured. At matched FLOPs against a model about 14 times larger, extra test-time compute stood in for the larger model on questions of easy or medium difficulty for the base model, or when few inference requests had to be served. On questions beyond the base model's capabilities, or under heavy inference load, pretraining the larger model was the better use of compute (Snell et al., arXiv 2408.03314, 2024).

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

For the o-series, OpenAI's API set the thinking depth with `reasoning_effort`, which took "low", "medium", or "high"; such names and values change between model generations (Module 01, Generation Parameters). Higher effort spent more thinking tokens, which raised cost and latency and often, though not always, quality.

## Claude Extended Thinking

Anthropic introduced extended thinking with Claude 3.7 Sonnet (February 2025) and carried it into the Claude 4 family later that year. Where OpenAI's o-series kept its raw reasoning hidden, Claude returned it to the developer.

**How it worked:** The API returned the reasoning as separate `thinking` content blocks ahead of the final answer. Claude 3.7 Sonnet returned the full thinking text, and the Claude 4 models returned a summary of it, so a developer saw the outline of the reasoning rather than every token. Thinking tokens were billed as output tokens, counted for the full thinking whatever the length of the summary.

**API control:** The first models took a `budget_tokens` value, the maximum number of thinking tokens. Later models replaced it with an effort setting under which the model decides how much to think, and from Claude Opus 4.7 (April 2026) the API rejected `budget_tokens` with a 400 error (Module 01, Generation Parameters).

**Differences from the o-series:**
- **Visible reasoning**: the thinking blocks, full or summarized, gave developers text to debug against
- **Same models**: extended thinking was a mode of the regular Claude models, not a separate model family

## Gemini Thinking

Google introduced thinking capabilities with Gemini 2.0 Flash Thinking (late 2024), expanding to Gemini 2.5 Pro and Flash (2025).

**Approach:** When a request asked for them, the Gemini API returned summaries of the model's reasoning as parts marked as thoughts, alongside the answer.

**API control:** A thinking configuration in the request set the depth. Gemini 2.5 took a `thinkingBudget` token count, and Gemini 3 replaced it with a `thinkingLevel` setting.

**Gemini 2.5 Pro** (2025) combined thinking with a context window of 1M tokens.

## Scaling Laws for Test-Time Compute

Pretraining scaling laws fit test loss as a power law in training compute, falling roughly as C^-0.05 in Kaplan et al. (2020).

TTC adds a second axis. OpenAI's o1 announcement plotted AIME pass@1 accuracy against test-time compute on a logarithmic axis, and accuracy rose smoothly along it, so each multiple of compute bought a similar gain ("Learning to Reason with LLMs", OpenAI, September 12, 2024). Treat that as an empirical trend over the plotted range on one benchmark. A log-linear curve means diminishing returns per added token, and on the hardest questions Snell et al. found little gain from more test-time compute.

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

**Budget Control and Budget Forcing**: the depth of reasoning is set per request. Hosted models expose a token budget or an effort level, and the names change between model generations (Module 01, Generation Parameters). A low setting spends few reasoning tokens and answers fast and cheaply; a high one spends thousands of tokens on harder problems. Budget forcing, from the s1 paper (Muennighoff et al., arXiv 2501.19393, January 2025), controls an open model the same way from outside: it ends the thinking at a token limit, or extends it by appending "Wait" when the model tries to stop.

## DeepSeek-R1: Open-Source Reasoning via GRPO

**DeepSeek-R1** demonstrated that reasoning can emerge from pure reinforcement learning using GRPO (Module 10, RLHF and Alignment, and Module 10, RLHF Alternatives, cover the algorithm). R1-Zero: trained with GRPO alone, no supervised fine-tuning on reasoning traces: spontaneously developed chain-of-thought, self-verification, and even 'aha moment' patterns. The R1 full pipeline adds cold-start data for a stable start and readable output, supervised fine-tuning on curated reasoning examples, and distillation into smaller models (1.5B-70B).

Results: during RL training, R1-Zero's AIME 2024 pass@1 rose from 15.6% to 71.0%, against 74.4% for OpenAI's o1-0912, and the full R1 reached 79.8% against 79.2% for o1-1217 (DeepSeek-AI, arXiv 2501.12948, January 2025). Open-weight (MIT license).

**Distillation**: reasoning capabilities can be distilled into smaller models. DeepSeek distilled R1 into 1.5B, 7B, 8B, 14B, 32B, and 70B variants. The 32B distill outscored OpenAI's o1-mini on AIME 2024 and MATH-500.

**Impact on the field:** Other labs took up GRPO for reasoning training within months. The Qwen3 technical report (Qwen Team, arXiv 2505.09388, May 2025) used it in its reasoning RL stage, with verifiers checking the answers. The insight they built on is that reasoning can emerge from rewards that check answers, with no reasoning demonstrations.

## Compute-Optimal Inference Strategies

The log-linear trend above says how quality grows with inference compute. Whether that growth is worth paying for depends on how hard the questions are for the base model and on how many requests carry the extra compute, which is what Snell et al. measured at matched FLOPs (PaLM 2 models on the MATH benchmark, arXiv 2408.03314, 2024).

**When TTC is more efficient than training:**
1. The questions need reasoning but lie within the base model's reach: easy or medium difficulty for it
2. A correct answer is required
3. A good verifier is available
4. Inference volume is small, as in sporadic use or a self-improvement pipeline

**When training is more efficient:**
1. The questions lie beyond the base model's capabilities, where extra test-time compute added little
2. High latency is unacceptable
3. Inference volume is high (millions of requests), so the extra compute is paid on every request
4. No good verifier is available

**Allocating compute by difficulty pays:** Snell et al. matched best-of-N accuracy with about 4x less test-time compute by choosing the strategy per prompt difficulty (PaLM 2 models on the MATH benchmark, arXiv 2408.03314, 2024). The levers: PRM for early pruning, adaptive budget, diverse generation, early termination, progressive refinement.

**Smaller Models + TTC vs Larger Models:** With compute-optimal test-time scaling, a smaller model outperformed one 14 times larger at matched FLOPs on easy and intermediate questions, though not on the hardest ones (Snell et al., arXiv 2408.03314). Cost arbitrage, latency vs quality, democratization of reasoning capabilities.

## The Test-Time Compute Paradox

A counterintuitive finding: **longer chains of reasoning do not guarantee better answers.** Research shows that the average length of correct solutions is often shorter than that of incorrect ones. More thinking tokens can lead to overthinking, self-doubt loops, circular reasoning, and wrong conclusions, the model "talks itself out of" a correct initial intuition.

Two studies measured the effect. Gema et al. built tasks on which longer reasoning lowered accuracy, in four groups: counting with distractors, regression with spurious features, deduction that requires tracking constraints, and scenarios that probe advanced AI risks. As reasoning grew longer, Claude models grew more distracted by irrelevant information, OpenAI's o-series models resisted distractors but overfit to how a problem was framed, every model drifted from reasonable priors toward spurious correlations and lost focus on complex deduction, and Claude Sonnet 4 expressed more self-preservation ("Inverse Scaling in Test-Time Compute", TMLR, December 2025, arXiv 2507.14417). In agent work, the HAL agent leaderboard ran 21,730 rollouts with 9 models on 9 benchmarks in coding, web navigation, science, and customer service, at a cost of about $40,000, and higher reasoning effort lowered accuracy in the majority of runs (Kapoor et al., arXiv 2510.11977, October 2025). Test a setting across several reasoning lengths before choosing it.

This is why reasoning controls exist, whether an effort level (OpenAI's `reasoning_effort`) or a token budget (Anthropic's `budget_tokens`, on Claude models before Opus 4.7). They control quality as well as cost. Setting the budget too high for a straightforward question wastes money and can degrade the answer. The optimal budget varies by task: a factual lookup needs minimal reasoning, while a multi-step mathematical proof benefits from a large budget.

**Practical guideline for agentic systems:** In an agent loop where each step makes an LLM call, use low reasoning effort for routine steps (tool selection, formatting, simple classification) and high effort only for the genuinely complex reasoning steps (planning, debugging, analysis). Wrapping every agent step in maximum reasoning is one of the fastest ways to burn budget without improving outcomes.

## Reasoning Illegibility: A Fundamental Monitoring Risk

A concern in safety research: **chain-of-thought reasoning may not faithfully represent how the model actually arrives at its answer.** Three findings undermine the assumption that "if the model writes its reasoning, we can monitor it":

- **Order misrepresentation:** The sequence of reasoning steps in the chain-of-thought may not reflect the actual order of the model's internal computation. The model may "know" the answer before generating the reasoning that ostensibly leads to it.
- **Encoded conclusions:** The final answer can be effectively determined in early hidden layers, with the visible thinking tokens serving as post-hoc rationalization rather than genuine deliberation. Research shows models can encode conclusions before the reasoning chain that supposedly produces them.
- **Training pressure on the reasoning:** Training can make reasoning less readable for people and for automated monitors. The evidence below points at what the reward touches, such as the reasoning's length or a monitor's verdict on it, more than at reinforcement learning itself.

**What training does to readability.** OpenAI's suite of 13 monitorability evaluations, 24 environments in all, found that models that reasoned longer were generally more monitorable and that RL at the frontier scales it studied did not materially reduce monitorability (Guan et al., "Monitoring Monitorability", arXiv 2512.18311, December 2025). Pressure on the chain of thought itself did. When a chain-of-thought monitor was added to the reward in agentic coding environments, light optimization gave more capable and better-aligned agents, and heavy optimization taught them to hide their intent in the reasoning while they kept reward hacking at a significant rate. The authors proposed paying a monitorability tax: leaving strong optimization pressure off the chain of thought, at some cost, so that it stays useful to monitors (Baker et al., arXiv 2503.11926, March 2025). A length penalty had a similar effect in a single preprint. Qwen models of 4B and 14B parameters, trained toward 60% down to 30% of their original chain length, kept accuracy near baseline at the tightest target and followed wrong-answer hints as often as before, yet their chains showed a hint's influence to a monitor less often: on MMLU-Pro-R, faithfulness fell by 39% for the 14B model and by 35% for the 4B one. The compressed chains mentioned the hint 7 to 35 points less often than chains cut to the same length by random deletion, and an RL control without the length penalty left faithfulness intact or raised it (Little, arXiv 2607.09786 v4, September 2026; preprint). A team that trains a model to reason in fewer tokens measures monitorability along with cost and accuracy.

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
- Simple Path (for example 70% of requests, an illustrative share): single call
- Complex Path: Best-of-N or Tree Search
- Caching Layer, caching expensive computations
- Monitoring: cost, latency, quality, distribution

**Cost Modeling** (illustrative multipliers; the real ones depend on the strategy and the model):
- Easy: 1x base cost
- Medium: 4x base cost
- Hard: 16x base cost
- Extreme: 64x base cost

**Latency vs Quality:** streaming partial results, parallel sampling, early termination, async processing, progressive disclosure.

## Key Takeaways

TTC is a new scaling dimension alongside parameters, data, and training compute.

Reasoning models from OpenAI, Anthropic, and Google all spend test-time compute, and the gain depends on the task. More effort is not always better: across 21,730 agent rollouts with 9 models on 9 benchmarks, higher reasoning effort lowered accuracy in the majority of runs (HAL, Kapoor et al., arXiv 2510.11977, 2025), and tasks built to test the effect showed longer reasoning lowering accuracy in Claude and o-series models alike (Gema et al., TMLR, 2025).

By 2025 every major provider offered reasoning models: OpenAI (o3, o4-mini), Anthropic (Claude with extended thinking), Google (Gemini with thinking), DeepSeek (R1, since folded into V4 as a reasoning mode).

DeepSeek-R1 and GRPO: reasoning can emerge through pure RL with rule-based rewards and group-relative advantages, with no supervised reasoning demonstrations.

Transparent vs. hidden thinking: Claude and Gemini returned full or summarized reasoning, while the o-series kept its raw reasoning hidden. Visible reasoning aids debugging and trust.

Allocating test-time compute by prompt difficulty matched best-of-N with about 4x less compute in one math study, and higher reasoning effort lowered agent accuracy in most HAL runs, so tune the budget per task.

Smaller models + TTC compete with larger models on complex tasks (o4-mini vs. GPT-4o, R1-distill-7B vs. larger standard models).

Cost modeling becomes more complex, thinking tokens add variable inference cost.

Architectural implications: routing, caching, async are critical. Budget control, a token budget or an effort level depending on the provider, enables cost-quality trade-offs per request.

More thinking tokens do not guarantee better answers: correct solutions are often shorter than incorrect ones. Use the reasoning control as a quality control as well as a cost control.

Chain-of-thought reasoning may not faithfully represent the model's actual decision process (reasoning illegibility). Do not rely on monitoring reasoning chains as the sole safety mechanism: use defense in depth.

Keep training pressure off the reasoning you plan to monitor. A monitor inside the reward taught agents to hide reward hacking, and a length penalty cut how often chains revealed a hint's influence by 35 to 39% in one preprint, while RL without such terms did not materially reduce monitorability in OpenAI's suite.
