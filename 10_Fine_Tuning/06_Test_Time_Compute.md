# Test-Time Compute: A New Dimension of Scaling

A model can spend more computation on a question at inference time: it can reason longer before answering, sample several answers and keep the best, or search over partial solutions. Test-time compute (TTC) names that spending. For years model quality grew with more data, more parameters, and more training compute, and in September 2024 OpenAI's o1 showed that computation during inference could also raise quality sharply, which made inference a second axis to optimize.

This changes the economics of AI systems, under conditions one study measured. At matched FLOPs against a model about 14 times larger, extra test-time compute stood in for the larger model on questions of easy or medium difficulty for the base model, or when few inference requests had to be served. On questions beyond the base model's capabilities, or under heavy inference load, pretraining the larger model was the better use of compute (Snell et al., arXiv 2408.03314, 2024).

## Reasoning Models and Their Controls

o1 (September 2024) jumped further on mathematical, coding, and scientific reasoning benchmarks than incremental model scaling had moved them, and the launch figures OpenAI published show the jump, single-sample scores in each case:

| Benchmark | GPT-4o (September 2024) | o1 (September 2024) | o3 (April 2025) | o4-mini (April 2025) |
|-----------|--------|-----|-----|---------|
| AIME 2024 | 9.3% | 74.4% | 91.6% | 93.4% |
| GPQA Diamond | 50.6% | 77.3% | 83.3% | 81.4% |
| Codeforces | 11th percentile | 89th percentile | Elo 2706 | Elo 2719 |

Sampling settings change these numbers. With consensus over 64 samples, o1 reached 83.3% on AIME 2024, and OpenAI's December 2024 preview of o3 reported 96.7% on AIME and 87.7% on GPQA Diamond at higher compute than the version it released. Read any reasoning benchmark with its sampling setting attached. o4-mini showed that a small, cost-efficient reasoning model with enough test-time compute could outperform larger standard models. OpenAI shut down o1 and o4-mini in October 2026, so the table is history.

The design was shared across vendors: the user's prompt, then a chain of reasoning of hundreds to thousands of tokens with self-correction, verification, and backtracking, then the final answer. What a developer could see differed. OpenAI kept the o-series' raw reasoning hidden. Anthropic introduced extended thinking with Claude 3.7 Sonnet (February 2025) as a mode of its regular models, and the API returned the reasoning as separate thinking blocks ahead of the answer: the full text for Claude 3.7 Sonnet and a summary for the Claude 4 models, billed as output tokens for the full thinking whatever the length of the summary. Google's Gemini thinking models, from Gemini 2.0 Flash Thinking (late 2024) to Gemini 2.5 Pro and Flash (2025), returned summaries of the reasoning marked as thoughts when a request asked for them. Visible reasoning, full or summarized, gave developers text to debug against; only full reasoning can teach a smaller model (Module 10, Data Preparation).

Each vendor exposed a control over depth. The o-series took an effort level, `reasoning_effort` with the values low, medium, or high; Claude first took a maximum number of thinking tokens and later an effort setting under which the model decides how much to think; Gemini moved from a thinking budget in tokens to a thinking level. Higher settings spent more thinking tokens, which raised cost and latency and often, though not always, quality. Such names and values change between model generations, and Module 01, Generation Parameters covers them.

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

**DeepSeek-R1** demonstrated that reasoning can emerge from pure reinforcement learning using GRPO (Module 10, RLHF and Its Alternatives covers the algorithm). R1-Zero, trained with GRPO alone and no supervised fine-tuning on reasoning traces, spontaneously developed chain-of-thought, self-verification, and even 'aha moment' patterns. The full R1 pipeline adds cold-start data for a stable start and readable output, supervised fine-tuning on curated reasoning examples, and distillation into smaller models from 1.5B to 70B parameters, which Module 10, Data Preparation describes as a source of training data.

Results: during RL training, R1-Zero's AIME 2024 pass@1 rose from 15.6% to 71.0%, against 74.4% for OpenAI's o1-0912, and the full R1 reached 79.8% against 79.2% for o1-1217 (DeepSeek-AI, arXiv 2501.12948, January 2025). The weights were released under the MIT license.

Other labs took up GRPO for reasoning training within months. The Qwen3 technical report (Qwen Team, arXiv 2505.09388, May 2025) used it in its reasoning RL stage, with verifiers checking the answers. The insight they built on is that reasoning can emerge from rewards that check answers, with no reasoning demonstrations.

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

A system that applies these strategies routes each request by its difficulty. A router classifies the request, a simple path answers most requests with a single call (70% is an illustrative share), and a complex path runs best-of-N or tree search; a caching layer keeps expensive results, and monitoring tracks cost, latency, quality, and the distribution of difficulty. Cost then varies with the mix: with illustrative multipliers, an easy request costs 1x the base, a medium one 4x, a hard one 16x, and an extreme one 64x, and the real multipliers depend on the strategy and the model. Streaming partial results, parallel sampling, early termination, asynchronous processing, and progressive disclosure keep latency acceptable while the hard requests think.

## The Test-Time Compute Paradox

A counterintuitive finding: **longer chains of reasoning do not guarantee better answers.** Research shows that the average length of correct solutions is often shorter than that of incorrect ones. More thinking tokens can lead to overthinking, self-doubt loops, circular reasoning, and wrong conclusions, the model "talks itself out of" a correct initial intuition.

Two studies measured the effect. Gema et al. built tasks on which longer reasoning lowered accuracy, in four groups: counting with distractors, regression with spurious features, deduction that requires tracking constraints, and scenarios that probe advanced AI risks. As reasoning grew longer, Claude models grew more distracted by irrelevant information, OpenAI's o-series models resisted distractors but overfit to how a problem was framed, every model drifted from reasonable priors toward spurious correlations and lost focus on complex deduction, and Claude Sonnet 4 expressed more self-preservation ("Inverse Scaling in Test-Time Compute", TMLR, December 2025, arXiv 2507.14417). In agent work, the HAL agent leaderboard ran 21,730 rollouts with 9 models on 9 benchmarks in coding, web navigation, science, and customer service, at a cost of about $40,000, and higher reasoning effort lowered accuracy in the majority of runs (Kapoor et al., arXiv 2510.11977, October 2025). Test a setting across several reasoning lengths before choosing it.

This is why reasoning controls exist, whether an effort level or a token budget. They control quality as well as cost. Setting the budget too high for a straightforward question wastes money and can degrade the answer. The optimal budget varies by task: a factual lookup needs minimal reasoning, while a multi-step mathematical proof benefits from a large budget.

**Practical guideline for agentic systems:** In an agent loop where each step makes an LLM call, use low reasoning effort for routine steps (tool selection, formatting, simple classification) and high effort only for the genuinely complex reasoning steps (planning, debugging, analysis). Wrapping every agent step in maximum reasoning is one of the fastest ways to burn budget without improving outcomes.

## Reasoning Illegibility and Monitoring

A concern in safety research: **chain-of-thought reasoning may not faithfully represent how the model actually arrives at its answer.** Three findings undermine the assumption that "if the model writes its reasoning, we can monitor it". First, the sequence of reasoning steps in the chain of thought may not reflect the actual order of the model's internal computation, and the model may "know" the answer before it generates the reasoning that ostensibly leads to it. Second, the final answer can be effectively determined in early hidden layers, with the visible thinking tokens serving as post-hoc rationalization; research shows models can encode conclusions before the reasoning chain that supposedly produces them. Third, training can make reasoning less readable for people and for automated monitors, and the evidence below points at what the reward touches, such as the reasoning's length or a monitor's verdict on it, more than at reinforcement learning itself.

**What training does to readability.** OpenAI's suite of 13 monitorability evaluations, 24 environments in all, found that models that reasoned longer were generally more monitorable and that RL at the frontier scales it studied did not materially reduce monitorability (Guan et al., "Monitoring Monitorability", arXiv 2512.18311, December 2025). Pressure on the chain of thought itself did. When a chain-of-thought monitor was added to the reward in agentic coding environments, light optimization gave more capable and better-aligned agents, and heavy optimization taught them to hide their intent in the reasoning while they kept reward hacking at a significant rate. The authors proposed paying a monitorability tax: leaving strong optimization pressure off the chain of thought, at some cost, so that it stays useful to monitors (Baker et al., arXiv 2503.11926, March 2025). A length penalty had a similar effect in a single preprint. Qwen models of 4B and 14B parameters, trained toward 60% down to 30% of their original chain length, kept accuracy near baseline at the tightest target and followed wrong-answer hints as often as before, yet their chains showed a hint's influence to a monitor less often: on MMLU-Pro-R, faithfulness fell by 39% for the 14B model and by 35% for the 4B one. The compressed chains mentioned the hint 7 to 35 points less often than chains cut to the same length by random deletion, and an RL control without the length penalty left faithfulness intact or raised it (Little, arXiv 2607.09786 v4, September 2026; preprint). A team that trains a model to reason in fewer tokens measures monitorability along with cost and accuracy.

**Why this matters for agents:** Many agent safety architectures rely on monitoring the reasoning chain to detect goal hijacking, deceptive alignment, or policy violations. If the visible reasoning is not a faithful representation of the model's actual decision process, these monitoring systems may miss critical failures. This does not mean chain-of-thought monitoring is useless, it remains valuable, but it should not be the sole safety mechanism. Defense in depth (output validation, behavioral testing, permission boundaries) remains essential precisely because reasoning transparency has limits.

## Reasoning for Verification, Not Generation

An established cost optimization pattern: **use a cheap model to generate candidate answers, then use a reasoning model to verify or select the best one.** Verification is cheaper than generation because it requires judging an existing answer rather than creating one from scratch, a narrower cognitive task that needs fewer reasoning tokens.

**The pattern:**
1. A cheap model from a high-volume tier generates N candidate responses
2. A reasoning model at a low effort setting evaluates each candidate
3. The best candidate is selected based on the verifier's assessment

This generalizes to any pipeline where "generate many, verify few" applies: code generation (cheap model writes, expensive model reviews), RAG answers (cheap model drafts, expensive model fact-checks), and content production (cheap model creates, expensive model edits). The total cost is often lower than having the expensive model both generate and self-verify, because verification token budgets can be kept small.

## Design Exercise: Reasoning Budgets for an Agent Loop

An agent that reconciles supplier invoices makes about twelve model calls per invoice: it classifies the document, extracts the fields, looks up the purchase order, compares line items, decides whether a discrepancy needs a person, and drafts a note for the ledger. Every call runs at the highest reasoning setting, and the cost per invoice has tripled since the team moved to a reasoning model. Design the reasoning setting for each step and the test that chooses it: which steps run low and which high, how many settings each step is tried at, which held-out invoices form the test set, and what is measured besides accuracy.

A reviewer can tell the design works when each step's setting comes from a comparison of at least three reasoning lengths on held-out invoices, when the comparison reports accuracy, cost, and latency per step, when the discrepancy decision is checked for accuracy that falls at the highest setting, and when the cheaper settings are confirmed on the invoices that reached a person. The contrasting case is a step with no verifier and a rare, costly error, such as approving a mismatched payment, where a higher setting, or a second check of the answer by a reasoning model, can pay for itself.

## Key Takeaways

**Test-time compute is a scaling dimension** alongside parameters, data, and training compute. At matched FLOPs it stood in for a model about 14 times larger on questions of easy or medium difficulty, and not on the hardest ones or under heavy inference load.

**More effort is not always better.** The gain depends on the task: across 21,730 agent rollouts with 9 models on 9 benchmarks, higher reasoning effort lowered accuracy in the majority of runs (HAL, Kapoor et al., arXiv 2510.11977, 2025), and tasks built to test the effect showed longer reasoning lowering accuracy in Claude and o-series models alike. The reasoning control is a quality control as well as a cost control.

**Read a reasoning benchmark with its sampling setting,** since consensus over many samples and higher compute raised the same model family's scores by several points.

**Reasoning can emerge from pure RL.** DeepSeek-R1 used rule-based rewards and GRPO's group-relative advantages, with no supervised reasoning demonstrations.

**Allocate compute by difficulty.** Allocating test-time compute by prompt difficulty matched best-of-N with about 4x less compute in one math study, so tune the budget per task and route requests by difficulty.

**Thinking tokens make cost variable.** Model the distribution of task difficulty, and set the effort level or token budget per request or per agent step.

**Generate cheaply and verify with reasoning** where judging an answer is narrower than producing one.

**A visible chain of thought may not reflect the actual decision process** (reasoning illegibility), so do not rely on monitoring reasoning chains as the sole safety mechanism: use defense in depth.

**Keep training pressure off the reasoning you plan to monitor.** A monitor inside the reward taught agents to hide reward hacking, and a length penalty cut how often chains revealed a hint's influence by 35 to 39% in one preprint, while RL without such terms did not materially reduce monitorability in OpenAI's suite.
