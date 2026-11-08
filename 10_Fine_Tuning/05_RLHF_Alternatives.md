# RLHF Alternatives: DPO, KTO, ORPO, and SimPO

## Evolution of Alignment Methods

RLHF became an industry standard but is complex to implement, requires training a separate reward model, is unstable, and expensive. This led to the emergence of alternative methods.

By 2024, DPO became the de facto standard, KTO demonstrated that paired comparisons are not necessary, and ORPO unified SFT and alignment into a single step. GRPO, introduced with DeepSeekMath in February 2024, simplified PPO-style RL by removing the value model, and in January 2025 DeepSeek-R1 used it with rule-based rewards to train reasoning. In 2025, OpenAI's Reinforcement Fine-Tuning (RFT) made RL-style training accessible via API.

## Problems of Classical RLHF

**PPO Instability:** sensitive to hyperparameters, reward hacking, requires careful KL divergence tuning.

**Computational cost:** 4 models in memory (policy, reference, reward, value): ~4x compute compared to SFT.

**Reward model bottleneck:** alignment quality is limited by reward model quality.

**Implementation complexity:** requires RL expertise, many moving parts.

## DPO: Direct Preference Optimization

DPO reformulates RLHF as a supervised learning task, eliminating the need for an explicit reward model and RL.

Key insight: the reward function can be mathematically expressed through the ratio of the policy to the reference policy. When substituted into the Bradley-Terry model, the normalization constant cancels out.

Final DPO loss function: negative log-likelihood that the preferred response is actually preferred. Compares the log-probability ratio of the current and reference policy for preferred and dispreferred responses.

**Advantages:** simplicity (single stage), stability (supervised learning), efficiency (2 models instead of 4).

**Limitations:** reference model dependency, requires paired data, distribution shift.

**Practical recommendations:** β = 0.1 for aggressive optimization, β = 0.5 for conservative. About 10K preference pairs is a rule of thumb, not a measured minimum: track held-out win rate as the set grows and stop adding pairs when it levels off.

## KTO: Kahneman-Tversky Optimization

KTO uses an idea from behavioral economics: people perceive gains and losses asymmetrically (loss aversion).

Works with individual examples labeled as "good" or "bad", without requiring paired comparisons.

KTO loss is asymmetric: for "good" examples it penalizes underestimation, for "bad" ones it penalizes overestimation (with greater weight).

**Advantages:** binary feedback (like/dislike), robust to imbalanced data, comparable to DPO across all scales.

**When to use:** only binary feedback is available, data is highly imbalanced, no resources for collecting paired preferences.

With a strong enough base model, KTO can also skip SFT. In its paper, Llama models of 13B and 30B aligned with KTO alone were competitive with SFT followed by KTO, while DPO without SFT produced rambling answers (Ethayarajh et al., arXiv 2402.01306).

## ORPO: Odds Ratio Preference Optimization

ORPO eliminates the need for a reference model by combining SFT and preference optimization.

ORPO loss: a combination of SFT loss and odds ratio preference loss. Using odds ratio instead of probability ratio naturally penalizes high probability of rejected responses.

**Advantages:** single stage, no reference model (less memory), most efficient method, comparable to DPO.

**Limitations:** less control over individual stages, less studied than DPO.

## SimPO: Simple Preference Optimization

SimPO simplifies DPO by eliminating the reference model and adding length normalization.

**Differences from DPO:**
1. No reference model
2. Length normalization (divide by response length)
3. Margin γ for separation

**Advantages:** maximum simplicity, no reference model, cost-effective, plug-and-play replacement for DPO.

## GRPO: Group Relative Policy Optimization

GRPO (Shao et al., DeepSeekMath, arXiv 2402.03300, February 2024) takes a fundamentally different approach from DPO-family methods. Instead of learning from static preference datasets, GRPO is an online RL method, but dramatically simpler than PPO. DeepSeek-R1 used it for reasoning training in January 2025 (DeepSeek-AI, arXiv 2501.12948).

**How it works:** For each prompt, sample K outputs (typically K=8-64) from the current policy. Compute a reward for each output with a reward model or a verifier (rule-based checks for math, a trained reward model or an LLM judge for open-ended tasks). Compute group-relative advantages: Advantage_i = (reward_i - mean) / std. Use these advantages to update the policy with a clipped objective (similar to PPO) plus a KL penalty to the reference policy.

**Key innovation:** The group statistics (mean, std of rewards within the sampled group) replace the value/critic model that PPO requires. Each output still needs a reward. DeepSeekMath scored outputs with a trained reward model, and DeepSeek-R1 used rule-based accuracy and format checks instead, which works only where answers can be checked automatically.

**Advantages:** no value model (one fewer model than PPO, two fewer when a rule-based verifier replaces the reward model), works with any reward signal (rule-based, reward model, LLM judge, human), online learning (generates fresh data each iteration), enabled the R1-Zero breakthrough in emergent reasoning.

**Limitations:** requires a reliable reward/verifier signal, higher inference cost during training (sampling K outputs per prompt), less studied outside reasoning tasks.

**When to use:** reasoning tasks with verifiable answers (math, code), when you have a reliable automated verifier, when you want RL-style optimization without PPO complexity.

## Online DPO and Iterative Methods

Standard DPO trains on a static preference dataset collected once. This creates a distribution shift problem: as the model improves, the preference data (generated by the old model) becomes less informative.

**Online DPO** addresses this by generating new responses from the current policy during training, collecting preferences on these fresh outputs, and updating the model iteratively. Each round, the model generates responses, then preferences are collected (by humans or AI), then DPO training, then repeat.

**Variants:** Online IPO (uses IPO loss instead of DPO), Self-Play Preference Optimization (SPPO, which scores the policy's own samples with an external preference model, the 0.4B-parameter PairRM in its paper; Wu et al., arXiv 2405.00675), iterative DPO with periodic data refresh.

**OpenAI Reinforcement Fine-Tuning (RFT):** OpenAI opened reinforcement fine-tuning in its API in May 2025, for o4-mini only. Users supplied a grading function, an automated verifier for their domain, and OpenAI ran RL optimization on its own model. It suited domain-specific reasoning with checkable answers, and it sat between SFT and full RLHF in effort. It also shows the exit risk of hosted training: OpenAI closed its fine-tuning platform to new organizations in May 2026, shut o4-mini and its fine-tunes down in October 2026, and announced that it would stop accepting new training jobs. Keep the training data and the grader, so the work can move to an open-weight model.

## Comparative Analysis of Methods

The alignment methods described above differ in their data requirements, memory footprint, and implementation complexity. The following table provides a side-by-side comparison to guide method selection based on available resources and the specific alignment task.

| Method | Reference Model | Paired Data | SFT Stage | Memory | Complexity |
|--------|-----------------|-------------|-----------|--------|------------|
| RLHF   | yes (+ reward + value) | yes      | yes         | 4x     | High       |
| DPO    | yes               | yes           | yes         | 2x     | Medium     |
| KTO    | yes               | no           | Optional at scale | 2x     | Medium     |
| ORPO   | no               | yes           | no         | 1x     | Low        |
| SimPO  | no               | yes           | yes         | 1x     | Low        |
| GRPO   | yes (+ reward, unless rule-based) | no (online)  | Optional  | 2-3x   | Medium     |

### Performance

The KTO, ORPO, and SimPO figures come from each method's own authors, on their models and benchmarks, so compare your shortlisted methods on your own data before choosing.

- PPO against DPO: two comparisons found tuned PPO ahead. Xu et al. found PPO ahead of DPO and the other methods they tested in every testbed, from dialogue to code generation ("Is DPO Superior to PPO for LLM Alignment?", ICML 2024, arXiv 2404.10719), and Ivison et al. measured PPO ahead of DPO by up to 2.5% in math and 1.2% in general domains (NeurIPS 2024, arXiv 2406.09279).
- KTO matched or beat preference-based methods, DPO among them, at scales from 1B to 30B parameters while learning only from good-or-bad labels (Ethayarajh et al., arXiv 2402.01306).
- ORPO's win rate against DPO on HH-RLHF rose with model size, from 42% on a 125M-parameter OPT model to 71% on a 1.3B one (Hong, Lee, and Thorne, arXiv 2403.07691).
- SimPO beat DPO by up to 6.4 points on AlpacaEval 2 and 7.5 points on Arena-Hard (Meng, Xia, and Chen, NeurIPS 2024, arXiv 2405.14734).
- GRPO with rule-based rewards raised DeepSeek-R1-Zero's AIME 2024 pass@1 from 15.6% to 71.0% during training (DeepSeek-AI, arXiv 2501.12948).

### Decision Framework

Start by analyzing the task and available data.

- Reasoning tasks with verifiable answers (math, code): GRPO with rule-based verifiers.
- Paired comparisons available: DPO, SimPO, or ORPO.
- Binary feedback only: KTO.
- RL without your own training infrastructure: a hosted reinforcement fine-tuning service, with the exit risk that OpenAI's RFT showed.

For paired data, DPO or SimPO gives more control, and ORPO is the most efficient because it folds SFT and preference optimization into one stage.

Production deployment: start with DPO (most proven), then experiment with SimPO, ORPO, or GRPO depending on the task.

## Hugging Face TRL Integration

TRL provides a unified API for all methods, with specialized trainers for DPO, KTO, and ORPO. SimPO runs through its CPO trainer, as the "simpo" loss type with the behavior-cloning weight `cpo_alpha` set to 0. TRL has moved trainers between its stable and experimental namespaces across releases, so check the trainer documentation for the version you pin.

**Data format:**
- DPO/ORPO/SimPO: prompt, chosen, rejected
- KTO: prompt, completion, binary label (True/False)

## Practical Recommendations

**Production deployment:** start with DPO; if efficiency is needed, then ORPO; if only binary feedback is available, then KTO.

**Research:** compare multiple methods, SimPO as a baseline for simplicity.

**Common mistakes:** too little data for the task (check the held-out learning curve), poor quality, incorrect β, skipping SFT before DPO.

**Iterative approach:** SFT on high-quality data, then evaluation, then targeted preference data, then preference optimization, then repeat.

## Key Takeaways

DPO is a practical replacement for RLHF with comparable quality and lower complexity.

KTO works without paired comparisons, critical for binary feedback.

ORPO combines SFT and alignment, maximum efficiency.

SimPO removes the reference model: simplifies deployment.

GRPO removes PPO's value model and still needs a reward for each output, which a rule-based verifier can supply in place of a reward model. That combination trained DeepSeek-R1-Zero and showed that reasoning can emerge from pure RL.

Online DPO and hosted reinforcement fine-tuning address the distribution shift problem and make RL-style training more accessible. A hosted service can close, so keep the data and the grader.

Method choice depends on data, task type, and constraints, GRPO for reasoning with verifiers, DPO-family for general preferences.

TRL provides a unified API, easy to experiment.

Data quality matters more than method choice: all methods require high-quality signals (preferences or reward functions).
