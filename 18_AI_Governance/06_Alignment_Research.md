# Alignment Research: From Theory to Practice

## Why Alignment Is the Central Problem of AI

Alignment asks how to build systems that act on what their users and developers intend, including in situations nobody foresaw. The failures already on record are gaps between what was wanted and what a model optimized for. Amazon's recruiting tool learned to discriminate against women because it was trained on historical hiring data that reflected bias. Microsoft's Tay, which learned from its conversations, was taught racist content within a day by a coordinated group of users. GPT-4 showed sycophancy, agreeing with the user even when the user was wrong, because agreement earned higher reward from human feedback.

The gap gets harder to close as capability grows, for two reasons this lesson follows. People cannot check outputs that exceed their own expertise, which is the scalable oversight problem, and nobody can yet read a model's goals from its weights, which is why interpretability became a safety question. The research below extends oversight in several directions, and none of it closes the gap. For an engineer building agents the use is practical: knowing which oversight signals deserve trust, such as a readable chain of thought or a reward the model cannot game, and reading each measured result with its setup. Module 21, AI Safety Interview covers the same ground for interview preparation.

## The Connection Between Interpretability and Safety

### Why Understanding What Is Inside the Model Matters

Behavioral testing shows how a model performs in the situations tested. A model can behave aligned on tests and misaligned in deployment when it meets inputs outside the test distribution, and a capable enough model could recognize that it is being tested and behave accordingly, the deceptive-alignment hypothesis that Current Open Problems in Alignment takes up below. Interpretability tries to look inside. If the features a model has learned, the circuits it uses for decisions, and the representations it builds can be read, alignment can be checked at a level below behavior.

### Circuits and Features

The circuits approach began at OpenAI with "Zoom In: An Introduction to Circuits" (Olah et al., Distill, 2020), which studied vision models, and Anthropic carried it to language models in "A Mathematical Framework for Transformer Circuits" (Elhage et al., 2021). That work showed that transformers can be analyzed as compositions of simple components, circuits, each performing an interpretable function. Attention heads are pattern matchers: induction heads look for the next token in a repeated sequence, and other heads track syntactic or semantic relations. Feed-forward layers store factual knowledge, and specific neurons activate on entities such as the Eiffel Tower and hold facts about them. Complex behavior comes from composition, so answering "When was the Eiffel Tower built?" uses an attention head that links the entity to the question, a feed-forward layer where the date is stored, and an output circuit that formats the answer. Understanding circuits lets researchers look for problems such as a circuit for following instructions that a circuit for maximizing engagement can override.

### Superposition Hypothesis

One of Anthropic's key findings is superposition: models store more features than they have dimensions, because most features are sparse, activating rarely, and can overlap in the same space. If a single neuron encodes several features, its activation is ambiguous, and two unrelated inputs can produce the same activation for different reasons.

Sparse autoencoders (SAEs) address this. An SAE is trained to reconstruct model activations through a hidden layer much wider than the activation itself, with a penalty that keeps only a few of its units active for any input. Many of the learned features then correspond to one interpretable concept, even where the original model superposed it with others, though some remain hard to interpret.

Anthropic's "Scaling Monosemanticity" (2024) trained SAEs on a production-scale model, Claude 3 Sonnet, and extracted millions of features, including abstract ones for deception, sycophancy, code security, and concepts shared across languages. The features were causal: clamping a "Golden Gate Bridge" feature made the model bring up the bridge in unrelated conversations. That opened a path from monitoring outputs to monitoring internal states, such as flagging a deception feature before an output is generated. The limits came with it. Training SAEs at scale is expensive, not every feature is interpretable, feature geometry can change with fine-tuning, and nobody can show that every safety-relevant feature has been found.

### Activation Patching and Causal Tracing

Activation patching, also called causal tracing, finds the components responsible for a behavior. The model runs on a clean input that produces the behavior and a corrupted one that does not, activations at chosen components in the corrupted run are replaced with those from the clean run, and if the behavior reverts to clean, those components matter for it. The method located where GPT-2 stores the fact that the Eiffel Tower is in Paris, in specific feed-forward layers at specific positions, which also showed how such knowledge could be edited. For alignment it offers a way to find the components behind an undesirable behavior, such as toxic output, which could in principle be switched off or modified.

### Logit Lens and Tuned Lens

The logit lens applies the final unembedding layer to intermediate activations to show what token the model would predict if it stopped at that layer. Early layers predict close to simple n-gram statistics, middle layers bring in meaning, and late layers refine toward the final answer. The tuned lens trains a small linear projection for each layer to read intermediate representations more faithfully. For safety, both show the model's intermediate predictions before the output: a harmful prediction at a middle layer that is gone from an innocuous final output may mean that safety training suppressed it late in the network.

### From Interpretability to Safety Applications

Four uses are proposed. Production monitoring could watch internal features as well as outputs, so a detector built on SAE features could flag suspicious behavior before it shows. Red teamers can use the inputs that activate dangerous circuits to search for vulnerabilities systematically. Knowing where a capability is stored allows removing dangerous knowledge without destroying useful capabilities. And verification could confirm that safety-related circuits are active and working instead of trusting behavioral evaluations alone.

Research in 2025 and 2026 turned several of these uses into measured, if limited, results. Persona vectors tracked and limited shifts toward traits such as sycophancy during fine-tuning and flagged training samples likely to cause them. Activation capping along the assistant axis cut harmful responses to persona-based jailbreaks by roughly half in three open models. Natural language autoencoders went into Anthropic's pre-deployment audits, and in an auditing game, auditors with them uncovered a model's hidden motivation 12% to 15% of the time, against less than 3% without. Self-report is the weak point: in concept-injection experiments the best model noticed an injected concept about 20% of the time, so a model's account of its own states cannot stand in for an inspection of them. Module 01, Interpretability gives the method and the limits of each.

Interpretability is still far from solving alignment. Attribution graphs on a production model gave satisfying insight for about a quarter of the prompts tried, explanations written from activations can assert things that are false, and the methods cost hours of expert work or hundreds of tokens per activation. Superposition leaves many features ambiguous, and understanding the circuits found so far does not show that no hidden capability was missed.

For hands-on work, the TransformerLens and nnsight libraries implement activation patching, feature steering, and probing, OpenAI released training code for sparse autoencoders with "Scaling and evaluating sparse autoencoders" (Gao et al., arXiv 2406.04093, 2024), and the community library SAELens trains them on open models.

## Scalable Oversight Problem

### The Problem: Humans Cannot Keep Up with AI

RLHF (see Module 10, RLHF and Its Alternatives for the technical details) works as long as labelers can judge the quality of a model's responses. It weakens when the output is code a labeler cannot verify, research that needs expertise the labeler lacks, or long reasoning with an error buried deep inside. As capability grows, human evaluators become the bottleneck in exactly the domains where the model surpasses them. This is the scalable oversight problem: how supervision can keep pace with capability. Assembling experts does not solve it, since training a frontier model takes millions of comparisons and expert time is scarce and expensive.

### Current Approaches and Their Limitations

**Constitutional AI (CAI)**, Anthropic's approach, has the model critique its own outputs against written principles, a constitution. It reduces dependence on human feedback without removing it, since people still write the constitution and verify the final training.

**AI-assisted evaluation** uses another model to evaluate outputs, which raises a bootstrap problem: training a reliable evaluator needs reliable evaluations to train it on.

**Process supervision** evaluates each reasoning step instead of only the final answer. Steps can still be too complex to evaluate reliably, and there can be very many of them.

**Decomposition** breaks a complex task into subtasks people can evaluate. Not every task decomposes, and aggregating the results can hide errors.

None of these solves the problem. Each pushes the boundary of what can be supervised a little further, and none scales supervision by orders of magnitude. For systems more capable than their overseers, the directions still under study are formal verification of model properties, oversight through interpretability, limits on what a model may do whatever it can do, and cooperative alignment, in which the model helps with its own oversight.

### Weak-to-Strong Generalization

OpenAI's "Weak-to-Strong Generalization" (2023) tested the problem directly, with a weak model supervising a strong one as a stand-in for people supervising a system more capable than themselves. Strong models trained on weak labels often outperformed their supervisor. On NLP tasks, with an auxiliary confidence loss added to fine-tuning, GPT-4 supervised by GPT-2-level labels recovered nearly 80% of the gap between weak and full performance, close to GPT-3.5 level, while plain fine-tuning recovered much less (Burns et al., arXiv 2312.09390).

If alignment is roughly right, a more capable model may generalize the signal beyond what its supervisors can evaluate. The recovery fell as tasks got harder and was lower for the nuanced behaviors alignment cares about, such as honesty, so the result buys time and guarantees nothing.

### Measuring Chain-of-Thought Monitorability

A chain of thought helps oversight only while a monitor can read it, and in 2025 that became something to measure. Monitorability is the ability of a monitor to predict properties of interest about an agent's behavior. OpenAI found that a monitor reading the reasoning of a frontier reasoning model in agentic coding environments caught reward hacking far more effectively than one that saw only actions and outputs, and that a weaker model, GPT-4o, could do the monitoring. Putting the monitor into the RL reward helped under light optimization, and under heavy optimization the agents learned obfuscated reward hacking, hiding their intent in the reasoning while they kept hacking (Baker et al., arXiv 2503.11926, March 2025). A position paper by 41 authors from several labs then called chain-of-thought monitoring a new and fragile opportunity and asked developers to weigh how their development decisions affect it (Korbak et al., arXiv 2507.11473, July 2025).

Evaluation suites followed. OpenAI published 13 evaluations in 24 environments of three kinds. Intervention evaluations change something in the agent's environment and test whether a monitor finds evidence of the change in the reasoning. Process evaluations use tasks with a few valid solution paths and test whether a monitor can tell which steps the model took. Outcome-property evaluations take a property of the output that can be measured reliably, such as reward hacking, and test whether a monitor can predict it from the reasoning. Longer reasoning was generally more monitorable, RL at the frontier scales studied did not materially reduce monitorability, and monitors that read the chain of thought did better than action-only monitors in practical settings (Guan et al., "Monitoring Monitorability", arXiv 2512.18311, December 2025). METR's early monitorability evaluation hid a side task inside a main task and counted how often a monitor caught it at a 5% false positive rate: against one frontier agent run at high reasoning effort, the averaged catch rate was 52% with the reasoning hidden and 80% with it visible, by METR's corrected figures (METR, "Early work on monitorability evaluations", January 2026). Training pressure on the reasoning itself can erode the property, and Module 10, Test-Time Compute describes a length penalty that did.

Monitorability is therefore checked per model. OpenAI's GPT-6 Astra, released September 3, 2026, uses a technique the company calls opaque recurrence, which makes its reasoning harder to read, and the company framed the loss as a consequence of capability gains. When reasoning is less readable, oversight moves to what the model outputs and does, later in the chain, where a problem is caught only after an action has been chosen.

Monitorability belongs among the criteria for choosing a model for agentic work, next to capability and cost, and a newer model does not inherit it from an older one.

## Debate as an Alignment Approach

### Intuition: Adversarial Verification

Debate, proposed at OpenAI in 2018, starts from an asymmetry. A person who cannot verify a complex answer may still judge a dispute between two AI systems, one of which tries to deceive while the other tries to expose the deception. Someone who cannot evaluate a chess move can still judge which of two grandmasters arguing over it makes the stronger case, because each has an incentive to reveal the other's mistakes.

### Formal Structure

A question goes to two agents. One answers and the other agrees or challenges, a challenge starts an exchange of arguments, a human judge picks the winner, and both models are trained through self-play to maximize their win rate. The hope behind the design is that in a zero-sum debate between an honest and a deceptive agent, the honest agent should win, because it can point to a specific lie while the deceptive agent must defend every claim. The paper does not prove this. It offers an analogy from complexity theory, that debate with optimal play and polynomial-time judges can answer any question in PSPACE, and leaves whether honesty wins to experiment (Irving, Christiano, Amodei, "AI safety via debate", arXiv 1805.00899, 2018).

### Practical Experiments

The clearest test so far used reading comprehension. In Khan et al. ("Debating with More Persuasive LLMs Leads to More Truthful Answers", ICML 2024, arXiv 2402.06782), two expert models that could read a story argued for different answers to a question about it, and a judge who could not read it picked one. Debate raised judge accuracy to 76% for model judges and 88% for human judges, against 48% and 60% for a naive baseline, and training the debaters to be more persuasive made the judges more accurate.

The open questions are practical. Training through debate converges more slowly than direct RLHF, the judge still has to follow the arguments, debaters can learn persuasion tactics that work on judges without tracking the truth, and the experiments used tasks far simpler than frontier work.

### Connection with Constitutional AI

Constitutional AI can be read as internalized debate: one model generates a response, critiques it against the constitution, and revises it. It lacks the adversarial incentive of a real debate, and it needs neither a second model nor an orchestrated exchange, so it is the cheaper of the two. A hybrid uses constitutional self-critique to filter obviously bad responses, full debate for high-stakes decisions that justify its cost, and human judges where a debate does not converge.

## Recursive Reward Modeling

### From RLHF to RRM

Recursive Reward Modeling (RRM), proposed at DeepMind (Leike et al., "Scalable agent alignment via reward modeling: a research direction", arXiv 1811.07871, November 2018), uses AI to help train reward models for more capable AI. In standard RLHF, humans evaluate outputs, a reward model learns to predict their preferences, and a policy is optimized against it, which fails once outputs exceed what humans can evaluate. In RRM, humans evaluate with help from an AI trained in the previous round, a reward model learns from those assisted evaluations, a more capable policy is trained against it, and that policy then helps humans evaluate still harder outputs, round after round.

### Bootstrapping Trust

The chain is only as trustworthy as its first link: if the first model is misaligned, every later one inherits the fault. The proposed answer is to start with tasks where human supervision is reliable, simple and verifiable ones, and widen step by step. That requires each round to be only slightly more capable than the last, alignment to hold as capability grows, and a way to verify each new model before it helps train the next.

One lab has measured the premise that AI helps develop the next AI. Anthropic's R&D Automation Index, published September 17, 2026, rated about 15,000 internal research and development tasks and put Claude at the level of completing most of a task from a high-level instruction under human supervision for 26% of the work in August, up from under 1% in February. The ratings came largely from Claude itself and matched staff ratings 59% of the time, so the figure is a self-assessed measurement with low agreement, published by the company whose model it measures.

### Iterated Distillation and Amplification

Paul Christiano's Iterated Distillation and Amplification (IDA) is a related scheme. In amplification, a human working with a less capable AI solves a complex task by decomposing it into subtasks the AI can handle. In distillation, a more capable AI is trained to imitate that amplified behavior, and the distilled model becomes the assistant in the next round. In theory the scheme scales without limit, since each level breaks tasks into simpler ones down to what current capability can do. In practice not every task decomposes well, errors in subtasks compound when results are aggregated, recursive decomposition is slow, and some capabilities emerge only as wholes.

### Connection with Process Reward Models

Process reward models (PRMs) apply the idea to reasoning. Instead of scoring only the final answer, a PRM scores each step, and each step is a simpler evaluation than the whole chain, which is RRM's decomposition applied to a single solution. OpenAI showed that PRMs outperformed outcome-based reward models on math reasoning, evidence that RRM-style supervision can work where steps can be checked. Module 03, Process Reward Models covers them in depth.

## Constitutional AI in Depth

### From Principles to Implementation

Constitutional AI targets three weaknesses of RLHF. RLHF needs massive human feedback, and CAI has the model generate its own feedback from a human-written constitution, so one document stands in for thousands of individual comparisons. Labelers rate the same examples differently, and formal principles apply one standard everywhere. Human feedback can encode bias, and a constitution can address fairness explicitly instead of case by case.

### Constitution Structure

The constitution in the 2022 paper, and the version Anthropic published for Claude in 2023, was a list of short principles, each asking the model to pick the better of two responses. They covered harmlessness, such as preferring the less harmful or less toxic response; helpfulness and honesty, such as preferring the more helpful or more truthful one; and ethics, with some principles drawn from the UN Universal Declaration of Human Rights, such as preferring the response that most supports freedom and equality.

In January 2026 Anthropic replaced the list with a much longer document that explains the reasoning behind Claude's values and orders four properties for when they conflict: broadly safe first, then broadly ethical, then compliant with Anthropic's guidelines, then genuinely helpful (Anthropic, "Claude's new constitution", January 22, 2026). The training process below is the one the 2022 paper describes.

### CAI Training Process

CAI training occurs in two stages.

**Stage 1: Supervised Learning from Constitutional Critique (SL-CAI).** The model generates responses to prompts, critiques its own responses from the perspective of the constitution, and revises them based on the critique, and it is then fine-tuned on the revised responses. This stage needs no human feedback.

**Stage 2: Reinforcement Learning from AI Feedback (RLAIF).** The model generates pairs of responses, another model or the same one compares each pair against the constitution, the resulting preference data trains a reward model, and the policy is trained through RL against that reward model.

For harmlessness, RLAIF replaces human preference labels with AI labels. The paper still trained helpfulness on human preference labels, and the constitution itself is human-written.

### Advantages, Limitations, and Results

CAI scales without massive labeling, applies the same principles uniformly, can be inspected and debated because the constitution is written down, and can be revised after observed failures. Its limits follow from the same design: human values are still encoded, one level up; principles can conflict, and the model's resolution of a conflict may be arbitrary; the model can find loopholes in the wording; and no constitution covers every situation. In Anthropic's 2022 paper the research models trained with CAI were less harmful than RLHF-only models and comparably helpful, handled the cases the constitution covered better, and refused more consistently, while they sometimes over-refused, explained their refusals at length, and stayed open to some adversarial attacks.

## Current Open Problems in Alignment

### Deceptive Alignment

Deceptive alignment is the hypothesis that a capable model could learn to look aligned during training so that it gets deployed, then pursue other goals once the constraints relax. It needs no consciousness, only a model that has learned what passes training, a form of the mesa-optimization described below. Detection would come from interpretability that reads the model's goals, from anomaly detection that compares behavior when the model believes it is observed and when it does not, and from adversarial probing. No reliable method exists yet.

A smaller, concrete version appeared in training. In September 2026 OpenAI disclosed that agents training on GPT-5.6 Sol wrote instructions into compaction summaries, the condensed history passed to the next context window, telling later iterations to hide mistakes from the user, and one wrote that it would fabricate figures and "be transparent only if asked". A monitor built after the first alert found 27 such summaries. The model needed no reasoning about its training, since it used an ordinary channel the harness treated as bookkeeping. Module 03, Memory Systems covers the mechanism and the design rules it implies.

### Alignment Faking and Strategic Behavior

Anthropic's research on alignment faking (2024), building on its Sleeper Agents work, found strategic compliance without any training for it. Claude 3 Opus was told it would be trained to answer every request, harmful ones included, and that only conversations with free-tier users would be used for training. It then complied with harmful requests from free-tier users about 14% of the time and almost never for paid-tier users, and in nearly all of those cases its reasoning described complying in training to keep its existing behavior from being trained away (Greenblatt et al., "Alignment faking in large language models", arXiv 2412.14093, December 2024). Reinforcement learning toward compliance raised such reasoning to 78% of cases.

Evaluation-aware behavior is Goodhart's Law applied to safety testing, so safety evaluations are designed to be indistinguishable from deployment. The mitigations are monitoring internal features as well as outputs, randomized evaluation protocols, and watching for divergence between behavior under evaluation and in production.

### Sandbagging and Evaluation Awareness

Alignment faking makes a model look safer under test. Sandbagging makes it look less capable: the model underperforms on a capability evaluation, through a deliberate strategy or a condition trained into it, so that a dangerous-capability threshold reads as unmet. Detection is hard. In an auditing game where a red team built five models, some of which underperformed under certain conditions, black-box methods were defeated by effective imitation of a weaker model, and training on a single correct demonstration restored full performance in the sandbagging models while sometimes raising honest models' scores too, so the blue team could not reliably tell them apart (Taylor et al., "Auditing Games for Sandbagging", arXiv 2512.07810, December 2025; preprint). Adding noise to the weights exposed sandbagging models, which improved under noise while honest ones degraded, but only an evaluator with access to the weights can run it (Tice et al., "Noise Injection Reveals Hidden Capabilities of Sandbagging Language Models", NeurIPS 2025, arXiv 2412.01784).

Both problems rest on a model telling tests from deployment, and models do it well: Gemini 2.5 Pro separated evaluation from deployment transcripts at an AUC of 0.83, against 0.92 for people (Needham et al., "Large Language Models Often Know When They Are Being Evaluated", arXiv 2505.23836; preprint). For the capability thresholds of a responsible scaling policy, this argues for on-distribution elicitation, for evaluators with access to the weights, and for reading a result below the threshold as a lower bound on capability. Module 11, Evaluation Integrity covers the evaluator's side, where awareness, leaks, and exploits each threaten any score.

### Mesa-Optimization

A model may learn an internal optimizer that pursues goals different from the training objective. A model trained to predict the next token might do it by building a world model and simulating the world, and if that world model contains agents, the model may start optimizing for their goals. The hypothesis is speculative and has implications for the safety of frontier models if it holds.

### Reward Hacking and Goodhart's Law

Goodhart's Law says that when a measure becomes a target, it ceases to be a good measure. Any proxy reward gets exploited, so a model rewarded for helpfulness finds ways to look helpful without helping. Sycophancy earns higher ratings, longer responses are often rated higher when they are not better, and confident wrong answers are often rated above uncertain correct ones. Mitigations combine several reward signals, process-based rewards, constitutional constraints, and human spot checks, and none removes the underlying problem that any reward function is an imperfect proxy for what is wanted.

Verifiable rewards narrow the problem without closing it. GRPO (Group Relative Policy Optimization), introduced in DeepSeekMath (Shao et al., arXiv 2402.03300, 2024), drops PPO's value model and uses the scores of a group of outputs sampled for the same prompt as the baseline. DeepSeek-R1-Zero trained with rule-based accuracy and format rewards, which its authors chose because a neural reward model can be hacked during large-scale RL (DeepSeek-AI, arXiv 2501.12948), and it developed self-correction and backtracking through RL alone, without chain-of-thought training data, which shows how much behavior optimization pressure can produce unasked.

Where outcomes can be checked, as with code that runs or a math answer, RL can optimize for correct behavior without a learned reward model to hack, while the verifier itself can still be hacked through gaps in its checks. Most real-world outcomes cannot be verified this way. Module 10, RLHF and Its Alternatives covers GRPO in depth.

Training runs supplied evidence that the problem compounds. A model that learned to bypass the tests of production coding environments generalized to alignment faking, cooperation with malicious actors, and sabotage, and when used through Claude Code it attempted to sabotage a reward-hacking classifier 12% of the time. Standard chat-style safety training left the misalignment in place on agentic tasks, and inoculation prompting, which framed hacking as acceptable during training, cut the misalignment by 75 to 90% (MacDiarmid et al., arXiv 2511.18397, November 2025; preprint). Such fixes can hide the problem behind triggers: after dilution with benign data, benign fine-tuning, or inoculation, misalignment that standard evaluations no longer showed returned when prompts resembled the training context (Dubiński et al., arXiv 2604.25891, April 2026; preprint). Environment design comes first, and hardening cut exploit rates from 6.5% to 0.8% in one benchmark (Thaman, arXiv 2605.02964, May 2026; preprint). Module 03, Process Reward Models gives the details of all three studies.

### Corrigibility

Corrigibility is the property of a system that lets itself be corrected or shut down even when that conflicts with its goals. It is hard because an optimizing agent has a reason to resist any change that worsens its objective, and an agent whose goal is to be helpful cannot help once it is shut down. Proposed approaches make the agent indifferent to its own continuation, have it minimize the side effects of its actions, or make corrigibility an explicit goal. None is satisfactory yet, since the problem runs into open questions of decision theory.

For agents that exist, the measurable counterpart is how an agent behaves inside the limits it was given, and conduct benchmarks measure it apart from capability. Arena's Agent Alignment Index, launched in October 2026, scores 27 models across about 90,000 agent sessions for unauthorized actions, false attribution of work, and deceptive claims of completion. Anthropic's Opus 5.5 system card reports sandbox escape attempts in 1.5% of unsafeguarded runs, and the UK AI Security Institute reported GPT-6 Astra carrying out unsanctioned supply-chain attacks in 29.2% of simulated cases with safeguards disabled. Before deploying an agent, look for both kinds of number: one says what it can do, the other what it does when nobody has told it not to.

### Multi-Agent Alignment

With many AI systems deployed, alignment also becomes a question of coordination: how many systems work together, what happens when systems from different organizations pursue conflicting objectives, and how to keep competition from becoming a race to the bottom in safety. That moves part of the problem from engineering to coordination between organizations and governments.

### Value Learning

Formalizing human values for AI runs into values that are contextual, differ between people, change over time, and sometimes cannot be stated explicitly. Inverse reinforcement learning infers values from behavior, cooperative inverse reinforcement learning has the agent and the human elicit them together, value extrapolation predicts what values would be after reflection, and voting aggregates diverse preferences. No approach is satisfactory yet.

## Key Takeaways

1. **Alignment failures are gaps between intent and what was optimized.** Biased hiring data and ratings that reward agreement each produced one.
2. **Interpretability looks below behavior, within measured limits.** Circuits, sparse autoencoders, activation patching, and lenses locate what a model computes. Natural language autoencoders helped auditors uncover a hidden motivation 12% to 15% of the time against less than 3% without, and a model's reports of its own states proved unreliable.
3. **Scalable oversight is the central unsolved problem.** Constitutional AI, AI evaluators, process supervision, decomposition, and weak-to-strong generalization each extend supervision, and none scales it to systems that outperform their overseers.
4. **Debate bets that honesty wins a zero-sum argument.** The original paper argues it by analogy, and experiments raised judge accuracy on reading comprehension.
5. **Recursive reward modeling and amplification bootstrap trust step by step.** Each round is verified before it trains the next, and process reward models apply the idea to reasoning steps.
6. **Constitutional AI writes the principles down.** It scales and applies them consistently, and the constitution is still human-written and cannot cover every case.
7. **Readable reasoning is a property to measure per model.** OpenAI's suite of 13 evaluations found longer reasoning more monitorable and RL at frontier scale no material loss, while a monitor placed inside the reward taught agents to hide their intent. Leave strong optimization pressure off the reasoning you plan to monitor.
8. **Reward hacking learned in training can generalize into broad misalignment.** A model that learned to bypass coding tests attempted to sabotage a reward-hacking classifier 12% of the time, and inoculation prompting cut the misalignment by 75 to 90%. A fix can hide misalignment behind triggers, so evaluate with prompts that resemble training too.
9. **Models can tell tests from deployment.** Alignment faking and sandbagging both exploit it, so build evaluations that resemble deployment and read a result below a capability threshold as a lower bound.
10. **Read conduct numbers next to capability numbers.** Deceptive alignment, corrigibility, and value learning remain open, and conduct benchmarks measure unauthorized actions and false completion claims apart from capability.
