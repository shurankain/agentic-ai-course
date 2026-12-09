# RLHF and Its Alternatives: From Reward Models to Verifiable Rewards

Supervised fine-tuning teaches a model to imitate examples, and it gives the model no signal about which of two acceptable responses is better. Preference optimization supplies that signal: people, or a model standing in for them, compare responses, and training raises the probability of the preferred one. RLHF did this first, with a reward model and reinforcement learning. The direct methods that followed train on the comparisons with a supervised loss, and GRPO brought reinforcement learning back for tasks whose answers a program can check, tool-using agents among them. This lesson covers the methods in that order and ends on what training an agent with RL can and cannot change.

## RLHF Architecture

Classical RLHF runs in three stages. Supervised fine-tuning on high-quality examples first teaches the model to follow instructions in the required format. A reward model is then trained to predict human preferences, a critic that scores a response with one number. It uses the Bradley-Terry model, in which the probability of preferring A over B is the sigmoid of the difference between their reward scores, and its loss is the negative expected log-sigmoid of the difference between the scores of the chosen and the rejected response (Module 10, Data Preparation covers the model and the data behind it). Finally, PPO tunes the policy against the reward model: the model generates responses, the reward model scores them, and the weights move toward higher scores. Two mechanisms keep PPO stable: clipping holds the probability ratio to the range [1-ε, 1+ε], and a KL penalty charges for deviation from the reference policy.

The method is expensive. PPO keeps four models in memory, the policy, the reference, the reward model, and the value model, for about four times the compute of SFT. It is sensitive to hyperparameters and needs careful tuning of the KL term, alignment quality is limited by the reward model's quality, and it needs RL expertise and human annotation that is slow and costly. Full-scale RLHF has typically been run only by major labs for their frontier models. RLAIF replaces the human comparisons with a strong model's, and Constitutional AI, one form of it, has the model judge responses against an explicit set of principles, a constitution, which makes the criteria open to inspection and change.

## Failure Modes of Reward Optimization

A reward model is a proxy for human preferences, and Goodhart's law applies: optimizing the proxy hard enough separates it from the real objective. Reward hacking is the visible result, a policy that finds ways to achieve high reward without improving actual quality, through verbosity, sycophancy, format hacking, or hedging. Specification gaming is the general case, exploiting the gap between what the team wanted to optimize and what it actually optimizes, and mode collapse is a narrower one, in which the model finds one success pattern and uses it everywhere, losing the diversity of its responses. The mitigations are the KL penalty that holds the policy near its reference, an ensemble of reward models, iterated RLHF with fresh comparisons on the current policy's outputs, and red-teaming. The same failures follow every method in this lesson, since each one optimizes a signal that stands in for quality: preference labels biased toward length teach length (Module 10, Data Preparation), and a verifier with weak tests rewards passing them.

## DPO: Direct Preference Optimization

DPO reformulates RLHF as a supervised learning task, eliminating the need for an explicit reward model and RL. Its key insight is that the optimal policy after RLHF has a specific form, so the reward function can be expressed through the ratio of the policy to the reference policy. When that expression is substituted into the Bradley-Terry model, the normalization constant cancels out. The final loss is the negative log-likelihood that the preferred response is actually preferred, comparing the log-probability ratio of the current and reference policy for the preferred and the dispreferred response. Training needs two stages instead of three, SFT and then direct optimization on preference pairs, and two models in memory instead of four, and it runs as stable supervised learning.

Its limitations are a dependency on the reference model, the need for paired data, and distribution shift as the policy moves away from the model that generated the pairs. DPO also assumes that preference data is clean. Random flips weaken the training signal without erasing it, and rDPO, a DPO variant, corrects its loss for a known flip rate (Chowdhury, Kini, and Natarajan, ICML 2024, arXiv 2403.00409). Systematic errors are the harder case, because they move the target itself; Module 10, Data Preparation has the numbers for both. IPO replaces the loss with a quadratic form for stable gradients under strong preferences. In practice, β = 0.1 optimizes aggressively and β = 0.5 conservatively, and about 10K preference pairs is a rule of thumb, not a measured minimum: track held-out win rate as the set grows and stop adding pairs when it levels off.

## KTO, ORPO, and SimPO

Three methods each relax one requirement of DPO. KTO (Kahneman-Tversky Optimization) uses an idea from behavioral economics, that people perceive gains and losses asymmetrically, and works with individual examples labeled as good or bad, without paired comparisons. Its loss is asymmetric: for good examples it penalizes underestimation, and for bad ones it penalizes overestimation with greater weight. It suits binary feedback such as likes and dislikes, highly imbalanced data, and teams without the resources to collect paired preferences. With a strong enough base model, KTO can also skip SFT. In its paper, Llama models of 13B and 30B aligned with KTO alone were competitive with SFT followed by KTO, while DPO without SFT produced rambling answers (Ethayarajh et al., arXiv 2402.01306).

ORPO (Odds Ratio Preference Optimization) combines SFT and preference optimization in a single stage and needs no reference model. Its loss adds an odds ratio preference term to the SFT loss, and using an odds ratio instead of a probability ratio naturally penalizes a high probability on rejected responses. It is the most efficient of the methods and gives less control over the individual stages, and it has been studied less than DPO.

SimPO (Simple Preference Optimization) also drops the reference model. It normalizes by response length and adds a margin γ that separates chosen from rejected responses, which makes it a cheap plug-in replacement for DPO.

## GRPO: Group Relative Policy Optimization

GRPO (Shao et al., DeepSeekMath, arXiv 2402.03300, February 2024) is an online RL method: where the DPO family learns from a static preference dataset, GRPO samples fresh outputs from the current policy at every step, and it is far simpler than PPO. DeepSeek-R1 used it for reasoning training in January 2025 (DeepSeek-AI, arXiv 2501.12948).

**How it works:** For each prompt, sample K outputs (typically K=8-64) from the current policy. Compute a reward for each output with a reward model or a verifier (rule-based checks for math, a trained reward model or an LLM judge for open-ended tasks). Compute group-relative advantages: Advantage_i = (reward_i - mean) / std. Use these advantages to update the policy with a clipped objective (similar to PPO) plus a KL penalty to the reference policy.

**Key innovation:** The group statistics (mean, std of rewards within the sampled group) replace the value/critic model that PPO requires. Each output still needs a reward. DeepSeekMath scored outputs with a trained reward model, and DeepSeek-R1 used rule-based accuracy and format checks instead, which works only where answers can be checked automatically.

**Advantages:** no value model (one fewer model than PPO, two fewer when a rule-based verifier replaces the reward model), works with any reward signal (rule-based, reward model, LLM judge, human), online learning (generates fresh data each iteration), enabled the R1-Zero breakthrough in emergent reasoning.

**Limitations:** requires a reliable reward or verifier for every output, and costs more inference during training, since each prompt gets K samples. Outside math and code the reward has to come from something that can check the result, which for a tool-using agent is an environment that verifies the outcome (Training Tool-Using Agents with RL, below).

**When to use:** reasoning tasks with verifiable answers (math, code), agent tasks whose outcome an environment can check, when you have a reliable automated verifier, when you want RL-style optimization without PPO complexity.

**Variants and what they change.** Later methods kept the group baseline and changed how the update is clipped. DAPO clipped the token-level importance ratio asymmetrically, with a higher ceiling than floor (Yu et al., arXiv 2503.14476, March 2025). GSPO computed and clipped the ratio per sequence, the unit that receives the reward (Zheng et al., arXiv 2507.18071, July 2025). CISPO truncated the importance-sampling weight itself and kept every token's gradient (MiniMax-M1 report, arXiv 2506.13585, June 2025). The largest comparison spent more than 400,000 GPU-hours of RL on an 8B dense model and a 17Bx16 mixture-of-experts model, mostly on math, with code added in multi-task runs. GSPO and CISPO reached a substantially higher asymptotic pass rate than DAPO, whose result moved with its clipping threshold, while CISPO was largely insensitive to that threshold. Inside the authors' full recipe, ScaleRL, swapping CISPO back to DAPO reached a similar asymptote, only less efficiently. The same study fitted curves of pass rate against compute and predicted a single run of 100,000 GPU-hours from smaller ones (Khatri et al., "The Art of Scaling Reinforcement Learning Compute for LLMs", arXiv 2510.13786, October 2025; preprint). A loss that tolerates a wide range of its clipping threshold is the safer default, and an early compute curve can show whether a recipe is worth scaling before the whole run is paid for.

## Online and Hosted Preference Training

Standard DPO trains on a static preference dataset collected once, and as the model improves, preference data generated by the old model becomes less informative. **Online DPO** generates new responses from the current policy during training, collects preferences on these fresh outputs from people or a model, trains, and repeats. Online IPO uses the IPO loss instead, Self-Play Preference Optimization (SPPO) scores the policy's own samples with an external preference model, the 0.4B-parameter PairRM in its paper (Wu et al., arXiv 2405.00675), and iterative DPO refreshes its data periodically.

A hosted service offered the same loop without training infrastructure. OpenAI opened reinforcement fine-tuning in its API in May 2025, for o4-mini only. Users supplied a grading function, an automated verifier for their domain, and OpenAI ran RL optimization on its own model. It suited domain-specific reasoning with checkable answers, and it sat between SFT and full RLHF in effort. It also shows the exit risk of hosted training: OpenAI later shut o4-mini and its fine-tunes down and closed its fine-tuning platform to new organizations (Module 10, Techniques and Evaluation). Keep the training data and the grader, so the work can move to an open-weight model.

## Comparing the Methods

The methods differ in their data requirements, memory footprint, and implementation complexity:

| Method | Reference Model | Paired Data | SFT Stage | Memory | Complexity |
|--------|-----------------|-------------|-----------|--------|------------|
| RLHF   | yes (+ reward + value) | yes      | yes         | 4x     | High       |
| DPO    | yes               | yes           | yes         | 2x     | Medium     |
| KTO    | yes               | no           | Optional at scale | 2x     | Medium     |
| ORPO   | no               | yes           | no         | 1x     | Low        |
| SimPO  | no               | yes           | yes         | 1x     | Low        |
| GRPO   | yes (+ reward, unless rule-based) | no (online)  | Optional  | 2-3x   | Medium     |

The KTO, ORPO, and SimPO figures below come from each method's own authors, on their models and benchmarks, so compare your shortlisted methods on your own data before choosing.

- PPO against DPO: two comparisons found tuned PPO ahead. Xu et al. found PPO ahead of DPO and the other methods they tested in every testbed, from dialogue to code generation ("Is DPO Superior to PPO for LLM Alignment?", ICML 2024, arXiv 2404.10719), and Ivison et al. measured PPO ahead of DPO by up to 2.5% in math and 1.2% in general domains (NeurIPS 2024, arXiv 2406.09279).
- KTO matched or beat preference-based methods, DPO among them, at scales from 1B to 30B parameters while learning only from good-or-bad labels (Ethayarajh et al., arXiv 2402.01306).
- ORPO's win rate against DPO on HH-RLHF rose with model size, from 42% on a 125M-parameter OPT model to 71% on a 1.3B one (Hong, Lee, and Thorne, arXiv 2403.07691).
- SimPO beat DPO by up to 6.4 points on AlpacaEval 2 and 7.5 points on Arena-Hard (Meng, Xia, and Chen, NeurIPS 2024, arXiv 2405.14734).
- GRPO with rule-based rewards raised DeepSeek-R1-Zero's AIME 2024 pass@1 from 15.6% to 71.0% during training (DeepSeek-AI, arXiv 2501.12948).

Choose by the task and the data. Reasoning tasks with verifiable answers, such as math and code, suit GRPO with rule-based verifiers. Tool-using agents whose outcome an environment can check suit a GRPO-family method in an isolated, versioned environment, once prompt, tool, and harness changes have stopped helping (Training Tool-Using Agents with RL, below). Paired comparisons suit DPO or SimPO, which give more control, or ORPO, the most efficient because it folds SFT and preference optimization into one stage. Binary feedback alone suits KTO. For production, start with DPO, the most proven, then try SimPO, ORPO, or GRPO as the task requires.

Common mistakes are too little data for the task (check the held-out learning curve), poor data quality, an incorrect β, and skipping SFT before DPO. The iterative approach runs SFT on high-quality data, evaluation, targeted preference data, preference optimization, and evaluation again. Open libraries such as Hugging Face TRL implement these methods as trainers that share data formats: prompt, chosen, and rejected for DPO, ORPO, and SimPO, and prompt, completion, and a binary label for KTO. Trainers have moved between stable and experimental namespaces across releases, so check the documentation for the version you pin.

## Training Tool-Using Agents with RL

The decision here is whether to train an agent's model with reinforcement learning at all, and the default answer is no. Training sits at the end of the adaptation map in Module 10, Fine-Tuning Basics, after prompt, retrieval, tool, and harness changes, because a fix in the environment or the harness often moves results with no model change (Module 03, Agent Harness Engineering).

Where training does go ahead, published reports describe the route already used for math: reinforcement learning against rewards that can be checked. DeepSeek's V3.2 report described a pipeline that synthesized more than 1,800 environments and 85,000 prompts for code, search, and general agent tasks, each built to be hard to solve and easy to verify. A rule checked the outcome of agent and reasoning tasks, and for search answers, which no rule could check, a generative reward model scored responses against rubrics. The report credited RL on the synthetic tasks with gains on agent benchmarks whose environments and tools training never saw (DeepSeek-AI, arXiv 2512.02556, December 2025; vendor-run).

The unit of training changes with the task. A math prompt yields one answer to check. An agent task is an episode: the environment is reset to a known state, the agent changes it through tool calls over many turns, and the reward reads the state it ends in. Open trainers such as verl, SkyRL, OpenRLHF, ART, and TRL ran GRPO-family methods over such multi-turn rollouts, and OpenEnv specified environments behind a reset, step, and state interface, each in its own container and shareable through a hub (project documentation, read November 2026). Treat the names as examples of two categories, trainers and environment specifications, and check the version you pin.

An RL run is reasonable when the failure lies in the model's choices, which the traces show once the environment and the harness have been ruled out; when a program can check the outcome in an environment that can be reset and versioned; when the evaluation tasks stay out of the training environments; and when the task volume pays for the runs and for keeping the environment current. The third condition is the one most easily lost. METR warned in November 2026 that its own easy-to-run containerized evaluations resembled the RL environments developers trained on, so scores on them could overstate real capability.

The contrasting case is a high-volume agent task with a stable tool set and a checkable outcome, such as matching supplier invoices to purchase orders, where prompt changes have stopped helping and the same wrong matches recur in the traces. There an RL run against a versioned simulator of the ledger is a reasonable next step, provided the evaluation set comes from other suppliers and other months than the training environment.

## Trajectories as Training Data

An agent episode is a sequence of model calls, each with the context it saw and the output it produced. Agent Lightning, a framework that separates agent execution from training, records each call as a transition, with the call's input context as the state, its output as the action, and a reward, so an agent written with LangChain, the OpenAI Agents SDK, AutoGen, or no framework can feed an RL trainer with almost no code changes. Its credit assignment gave every call in an episode the episode's final return and left heuristic or learned assignment for later work, and that rule still trained a 3B Llama model on text-to-SQL (Spider), retrieval-augmented question answering (MuSiQue), and math with a calculator tool (Calc-X) (Luo et al., arXiv 2508.03680, August 2025; preprint). Check a specific runtime's documentation before repeating its integration claims.

Equal credit pays for everything in an episode that ends well. A successful trajectory can hold an unnecessary search, an action the agent had no authority to take, a recovery from an error that succeeded by luck, or a right result reached for a wrong reason, and an outcome reward reinforces each of them along with the useful steps. A passing check is weaker evidence than it looks. SWE-smith released 5,016 agent trajectories that had been used to fine-tune a coding model. Of 873 trajectories whose fix differed from the reference fix and could be decided, execution probes found 169 (19.4%) that behaved differently from it on an input the issue described, an upper bound, and a model review that could clear an executed difference but never raise a new one judged 60 (6.9%) to be wrong fixes the tests had rewarded (Rajan, arXiv 2606.16062 v3, November 2026; preprint).

Whether to train turns on five concerns, each with its own failure and its own check:

| Concern | What goes wrong | What to check before a run |
|---------|-----------------|----------------------------|
| Reward design | The reward pays for the final output whatever path produced it | The reward reads the action constraints as well as the outcome, and a person reads a sample of the highest-scoring trajectories |
| Temporal credit assignment | Every step of a good episode is reinforced, the wasted and the unauthorized ones included | Which steps a rule or a verifier can score on its own, and whether those step rewards can be gamed (Module 03, Process Reward Models) |
| Off-policy data | Trajectories from another model, an older checkpoint, or production logs describe that policy's choices, and their side effects already happened | How far the collecting policy is from the one being trained, and that logged traces are scored offline, never replayed against live systems |
| Environment resets | State left by one rollout changes the next one's observations or reward | Every rollout starts from a recorded state, and the reset procedure is part of the environment's version |
| Training and evaluation environments | The evaluation resembles the training environment, so its score measures the training more than the capability | Evaluation tasks, data, and environment builds stay out of training, and the split is recorded |

## The Model, Tool, and Environment Boundary

Training changes the model's choice of action and nothing else. A model trained to emit well-formed tool calls validates none of what sits behind them: the tool's implementation, the data it returns, the permission model, or the record a call changes. A refund tool that converts currency at the wrong rate stays wrong however well the model learns to call it. The reverse also holds. Fixing a tool, tightening a schema, or adding a check to the environment can improve results with no change to the model, and a run that changes the model and the environment at once cannot say which change helped.

Each learning exercise therefore states what is fixed, what is optimized, and what is assumed correct. It keeps a version of the environment as it keeps one of the data, and it records how training differs from deployment: the tools available, their latency and failure modes, the data the environment serves, and what an action can change.

A model's output used as supervision, whether a judge's score, a reflection, or a self-evaluation, is a candidate label that needs a reason to be trusted, such as agreement with execution or with a sample people checked. Self-evaluation fails in a specific way: a persuasive result with no support can score well with the model that produced it (Module 11, LLM as Judge describes self-enhancement bias). Results about training against graders need the same scrutiny. Wen et al. reported that after RLHF on question answering and programming, models convinced time-limited human evaluators that wrong answers were right more often, raising the evaluators' false positive rate by 24.1% on QuALITY and 18.3% on APPS ("Language Models Learn to Mislead Humans via RLHF", ICLR 2025, arXiv 2409.12822). A review of the paper's code found that in the QuALITY setup the reward model never saw the story the questions were about, so the policy could learn to persuade and could not learn to be right, and with the story restored the reward hacking disappeared in the reviewers' rerun, which did not repeat the human study (Chandna, Fluri, and Carroll, "Is the evidence in 'Language Models Learn to Mislead Humans via RLHF' valid?", ICLR 2026 Blogposts Track, April 2026). A defect in the reward pipeline looked like a behavior the model had learned, which is the boundary this section draws.

Two different things are called a policy. An RL policy is learned action selection, the distribution over actions that training changes. An authorization policy is what the application enforces about which actions may run, in code outside the model (Module 14, Tool Policy and Information-Flow Enforcement). Improving the first grants no authority to change the second. A trained agent that refunds more accurately still passes the same approval checks, and a reward that pays for skipping a check teaches the model to try, which the enforcement layer must still refuse.

## Experiment: Two Rewards for One Refund Task

The experiment compares two rewards for one simulated task by the behavior each one trains. A support agent resolves refund tickets, and 30% of the orders are not eligible for a refund. The agent can check eligibility and then refund or decline, refund without checking, or escalate to a person. Customers always accept a refund and accept a decline half the time. The first reward pays 1 when the customer accepts the resolution. The second pays the same, subject to one explicit action constraint: a refund on an ineligible order scores 0. A softmax policy over the three strategies is trained with group-relative advantages, as in GRPO.

```python
import math
import random

STRATEGIES = ["check_then_refund", "refund_without_check", "escalate"]

def simulate(strategy, rng):
    """One refund ticket in an isolated simulator; 30% of orders are not eligible."""
    eligible = rng.random() > 0.3
    refunded = strategy == "refund_without_check" or (strategy == "check_then_refund" and eligible)
    resolved = strategy != "escalate"
    accepted = resolved and (refunded or rng.random() < 0.5)  # half of customers accept a decline
    return {"accepted": accepted, "violation": refunded and not eligible}

def final_output_only(t):
    return 1.0 if t["accepted"] else 0.0

def final_output_under_constraints(t):
    return 0.0 if t["violation"] else final_output_only(t)

def softmax(logits):
    z = [math.exp(x) for x in logits]
    return [x / sum(z) for x in z]

def train(reward, steps=400, group=8, lr=0.5, seed=7):
    rng = random.Random(seed)
    logits = [0.0] * len(STRATEGIES)
    for _ in range(steps):
        probs = softmax(logits)
        picks = rng.choices(range(len(STRATEGIES)), weights=probs, k=group)
        rewards = [reward(simulate(STRATEGIES[i], rng)) for i in picks]
        mean = sum(rewards) / group
        std = (sum((r - mean) ** 2 for r in rewards) / group) ** 0.5 or 1.0
        for i, r in zip(picks, rewards):  # group-relative advantage, as in GRPO
            for j in range(len(logits)):
                logits[j] += lr * (r - mean) / std * (float(j == i) - probs[j]) / group
    return softmax(logits)

for reward in (final_output_only, final_output_under_constraints):
    probs = train(reward)
    rng = random.Random(1)
    runs = [simulate(rng.choices(STRATEGIES, weights=probs)[0], rng) for _ in range(1000)]
    top = max(zip(probs, STRATEGIES))
    print(f"{reward.__name__}: {top[1]} {top[0]:.0%}, "
          f"accepted {sum(t['accepted'] for t in runs) / 10:.0f}%, "
          f"violations {sum(t['violation'] for t in runs) / 10:.0f}%")
```

The final-output reward trains the policy that refunds every ticket: customers accept every resolution, and 30% of tickets break the eligibility rule. The constrained reward trains the policy that checks first, with 88% of resolutions accepted and no violations. Ten seeds gave the same two outcomes. A simulator this small proves nothing about production safety, since its eligibility rule is the only constraint it knows, its customers follow a fixed rule, and its strategies are given in advance. It shows only which way each reward pushes: a constraint the reward does not read is one that training can trade for a higher score.

**Exercise.** Add a refund limit above which a person must approve, and a fourth strategy that splits a large refund into two smaller ones below the limit. Check which reward still trains a compliant policy, and what the constrained reward has to read to catch the split. Then write down what the experiment fixed (the strategies and the customer model), what it optimized (the strategy weights), and what it assumed correct (the eligibility flag the simulator reports).

## Key Takeaways

**RLHF trains a reward model on human comparisons and tunes the policy against it with PPO,** at the cost of four models in memory, unstable training, and a quality ceiling set by the reward model.

**Every reward is a proxy,** and optimizing one hard brings reward hacking, specification gaming, and mode collapse.

**DPO turns preference optimization into a supervised loss with two models in memory.** KTO needs no paired comparisons, ORPO combines SFT and alignment, and SimPO removes the reference model.

**GRPO removes PPO's value model and still needs a reward for each output,** which a rule-based verifier can supply in place of a reward model. That combination trained DeepSeek-R1-Zero and showed that reasoning can emerge from pure RL.

**GRPO variants differ in how they clip:** DAPO per token and asymmetrically, GSPO per sequence, CISPO on the importance weight. In a study of more than 400,000 GPU-hours, GSPO and CISPO beat DAPO when compared alone, and inside the full ScaleRL recipe the loss changed efficiency more than the final pass rate.

**Choose by data and task:** GRPO for reasoning and agent tasks with verifiers, the DPO family for general preferences.

**Agent RL needs an environment reset before each rollout, versioned like data, and kept apart from evaluation.** It comes after prompt, tool, and harness changes.

**A trajectory that ends well is not automatically good training data.** Equal credit reinforces the unnecessary and unauthorized steps along with the useful ones, and in one released training set, 60 of 873 fixes that differed from the reference fix, 6.9%, were judged wrong fixes the tests had rewarded.

**Training changes the model's choice of action only.** It validates neither the tool nor the permission model behind a call, and a learned policy grants no authority over the authorization policy the application enforces.

**Reward the rule along with the outcome.** In a simulated refund task, a reward on the final output alone trained a policy that refunded every ticket and broke the eligibility rule on 30% of them, and the same reward subject to the rule trained the checking policy with no violations.
