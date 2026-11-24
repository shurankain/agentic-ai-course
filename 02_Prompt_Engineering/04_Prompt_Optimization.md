# Prompt Optimization

## From a Working Prompt to Production-Ready

Writing a prompt that works on a few examples is straightforward. Creating a prompt that reliably works in production, is cost-efficient, fast, and maintainable, that is an engineering discipline.

In production, prompts are critical system components. A poorly optimized prompt can cost thousands of dollars per month on excessive tokens, introduce latency, and generate errors.

Optimization balances: response quality (accuracy, relevance, completeness), cost (tokens = expenses), latency (long prompts = slow responses), reliability (consistency of results), maintainability (readability, versioning).

---

## Prompt Testing: The Foundation of Optimization

### Why Testing Is Critical

Without testing, optimization becomes guesswork. You change a prompt, it seems better, but it might just be a lucky example. Or you improved one aspect but broke another.

Prompt testing is analogous to unit testing code: create a set of test cases, define expected results, automate verification, run tests after every change.

### Creating a Test Suite

A good test suite includes:

**Happy path**: typical inputs that should be handled correctly. Baseline functionality.

**Edge cases**: boundary conditions: empty input, very long input, special characters, multilingual text.

**Adversarial cases**: attempts to "break" the prompt: contradictory instructions, prompt injection, unexpected format.

**Regression cases**: cases that broke previously. Every time you fix a bug, add it to the test suite.

### Quality Metrics

Each test case needs success criteria:

**Deterministic**: exact match, presence of specific strings, regex conformance.

**Heuristic**: response length within a certain range, absence of prohibited phrases, valid JSON format.

**LLM-based**: using another model to evaluate response quality. "LLM-as-judge" is a powerful tool for assessing semantic quality.

---

## A/B Testing of Prompts

### When A/B Testing Is Needed

Unit tests tell you whether a prompt works on known cases. But how does it behave on a real stream of requests? That requires A/B testing.

A/B testing compares two versions on live traffic: Version A (control), the current prompt, Version B (experiment): the replacement candidate. Traffic is randomly split, metrics are collected, improvement is statistically analyzed.

### Comparison Metrics

**Quality**: user ratings (thumbs up/down), scores, percentage of follow-up clarification requests.

**Efficiency**: average token count (input + output), latency, error rate.

**Business metrics**: conversion, retention, revenue (if applicable).

### Statistical Significance

An A/B test without statistical analysis is not a test. It is guessing. Requirements: determine minimum sample size, calculate p-value, account for multiple comparisons, do not stop the test prematurely.

Without statistical rigor, you risk accepting random fluctuations as real improvements.

### Worked Example: Customer Support Agent

Consider a concrete scenario. You have a customer support agent and want to test whether a more detailed system prompt improves response quality.

- **Variant A** (control): Current system prompt: 200 tokens, basic role and tone instructions
- **Variant B** (treatment): Expanded prompt with explicit tone guidelines, escalation rules, and two example responses, 450 tokens

**Metric:** Customer satisfaction score (1-5) collected after each interaction.

**Sample size:** Use a statistical power calculator. To detect a 0.3-point improvement with 80% power and alpha = 0.05, assuming a standard deviation of 1.0 point on the 1-5 scale, you need approximately 175 interactions per variant (350 total). At a standard deviation of 1.2 the figure is about 250, and detecting a 0.2-point gain at 1.0 needs about 390 per variant.

**Duration:** Run for at least 2 weeks to account for day-of-week and time-of-day effects. Customer behavior on Monday morning differs from Friday afternoon, a test that runs only on weekdays may miss important patterns.

**Key pitfall: cost vs. quality trade-off:** Variant A uses 200 tokens per call; Variant B uses 450. Even if Variant B scores higher, calculate whether the quality improvement justifies the token cost increase. At the illustrative rate of $2 per million input tokens used below, the 250 extra tokens cost $0.0005 a call: $50 a month at 100K calls, which a 0.2-point gain easily pays for, and $50,000 a month at 100 million calls, where the gain has to be worth that much. A 0.2-point gain also needs the larger sample above before you can see it at all.

**One variable at a time:** Always test a single variable: prompt text, temperature, or model: to isolate the effect. Changing both the prompt and the model simultaneously makes it impossible to attribute the improvement.

---

## Token Optimization

### Token Economics

Every token costs money, and at scale the sums grow large, as an illustrative calculation with round prices shows:
- 1,000 tokens per prompt x 1M requests per day = 1B tokens per day
- At $2 per 1M input tokens, that is $2,000 per day, $60,000 per month
- On a high-volume tier priced at a twentieth of that ($0.10 per 1M), it is $100 per day

Reducing the prompt by 30% yields proportional savings regardless of model tier.

### Reduction Techniques

**Removing redundancy**: many prompts contain repetitions, filler words, verbose formulations.

**Contractions**: replacing "do not" with "don't" or "cannot" with "can't" can save a token, cost one, or change nothing, depending on the tokenizer, so count both forms with the target model's tokenizer (Module 01, Tokenization).

**Simplifying instructions**: state the essence instead of a detailed explanation. "I would really appreciate if you could analyze..." becomes "Analyze...".

**Removing politeness**: LLMs do not need "please" and "thank you." They understand instructions without polite forms.

### The Danger of Over-Optimization

Reducing tokens can degrade quality. An overly brief prompt can be ambiguous and lose important context.

Golden rule: optimize tokens AFTER you have achieved the required quality. Then reduce carefully, testing each change.

### Dynamic Context Inclusion

Not all requests need the full context. The dynamic context technique: analyze the request, then determine which context is relevant, then include only what is necessary.

The saving equals the share of context the filter leaves out, which depends on how much of the full context a typical request needs. Measure it together with answer quality on a held-out set.

---

## Prompt Versioning

### Why Version Prompts

Prompts in production are code, and the same principles apply: you need to know which version is currently running, have the ability to roll back, maintain a change history with rationale, and link changes to outcomes.

Without versioning, you cannot trace which change caused a problem or revert to a working version.

### Versioning Schema

A practical schema: Prompt ID (unique identifier), Version (semantic versioning or date), Content (prompt text), Metadata (author, date, reason for change, test results), Parent version (for lineage tracking).

### Prompt Storage

Prompts can be stored: in Git (good for history and code review), in a database (good for dynamic version selection), in specialized systems (prompt management platforms).

For production, a combination is recommended: source in Git, active versions in a fast store with instant rollback capability.

---

## Production Monitoring

### What to Monitor

A prompt in production requires continuous monitoring:

**Operational metrics**: latency (p50, p95, p99), error rate, timeout rate, tokens per request.

**Quality**: automated quality scores, user feedback, retry percentage.

**Cost**: tokens per hour/day/month, cost trends, anomalies.

**Drift**: changes in input distribution, changes in output characteristics.

### Regression Detection

Automated detection is critical for rapid response: comparing metrics against a baseline, statistical tests for significant deviations, alerts when thresholds are exceeded.

If quality score drops 10% after a prompt update, that should be an alert, not "let's check back in a week."

### Alerting

Set up alerts for: success rate falling below threshold, latency exceeding normal levels, quality score decline, abnormal cost increase.

A few false alerts are better than a missed problem in production.

---

## Automatic Optimization

### The Automation Idea

Prompt optimization is a search through the space of possible prompts. Why not automate that search?

Automatic prompt optimization uses algorithms to improve prompts systematically, based on feedback from data.

### LLM-based Prompt Optimization

A paradoxical idea: using an LLM to optimize prompts for an LLM. It works thanks to the **metacognitive capabilities** of modern models. They can reason about how they reason.

**Automatic Prompt Engineer (APE)** from Zhou et al. (2022, University of Toronto): take a set of example inputs and expected outputs, then ask the LLM to generate instructions, then obtain multiple candidates, then evaluate each on a validation set, then select the best one.

APE results are impressive: on many tasks it outperforms human-written prompts, and is especially effective when the human does not know the optimal formulation.

**Reflexion** is an agent method that sits next to these optimizers: after each failed attempt at a task, the agent writes a verbal reflection on the feedback it received and keeps it in an episodic memory that conditions its next attempt at the same task, with no weight updates (Shinn et al., "Reflexion: Language Agents with Verbal Reinforcement Learning", arXiv 2303.11366, 2023). It improves later trials of one task and leaves no reusable prompt behind.

**Automatic Prompt Optimization (APO)** from Pryzant et al. ("Automatic Prompt Optimization with 'Gradient Descent' and Beam Search", arXiv 2305.03495, EMNLP 2023) applies gradient descent ideas to the discrete space of prompts. On a minibatch of errors, the LLM writes a natural-language "gradient" that criticizes the current prompt, then edits the prompt in the opposite direction; a beam search with bandit selection decides which edited prompts to keep. The similarly named ProGrad (arXiv 2205.14865) is a different method, a prompt-tuning technique for vision-language models such as CLIP.

**EvoPrompt** from Guo et al. (arXiv 2309.08532, ICLR 2024) uses evolutionary optimization: genetic algorithms and differential evolution applied to prompts, with the LLM acting as the crossover and mutation operator. A population of prompts is created, then each is evaluated by fitness, then the best are selected, then the LLM combines them and introduces mutations. Evoke (arXiv 2310.13855), a different method, edits one prompt through an author model and a reviewer model.

### Approaches to Automation

**Iterative refinement**: take a prompt, then test it, then analyze errors, then ask the model to improve, then repeat.

**Variation generation**: generate many prompt variations, evaluate each, select the best.

**DSPy-style compilation**: define the task declaratively, the system automatically finds optimal instructions and examples.

### Limitations of Automation

Automatic optimization does not fit every case: it requires a good test suite (garbage in = garbage out), it may find a local optimum rather than a global one, the result may be uninterpretable, and it is expensive in terms of API calls.

Recommendation: use automation for exploration and ideas, but the final prompt should be understandable by a human.

---

## DSPy: Programmatic Prompt Optimization

### From Prompting to Programming

DSPy from Stanford NLP reimagines working with prompts: instead of manually writing text, you define **signatures** (what the model should do) and **modules** (how to do it), and the system automatically finds optimal instructions and examples.

### Theoretical Foundations of DSPy

**Why Manual Prompting Does Not Scale**

Traditional prompting suffers from four problems: brittleness (small changes radically alter results), non-composability (prompts are hard to combine into pipelines), model-specificity (a prompt optimized for one model family may perform poorly on another), and no systematic improvement (iterations follow intuition and skip measurement).

DSPy addresses this through a **declarative approach**: you describe *what* needs to be done, and the system determines *how*.

**DSPy Architecture**

DSPy is built on three abstractions: Signatures (declarative task descriptions), Modules (composable components such as Predict, ChainOfThought, ReAct), Optimizers (automatic prompt search via BootstrapFewShot, MIPROv2, COPRO, GEPA, and others).

**Signature as a Contract**

A Signature is a contract that the system uses for automatic prompt generation. You describe the task with input and output fields. From this description, DSPy automatically generates a prompt, including instructions, formatting, and examples.

### Compilation: Automatic Optimization

The key idea of DSPy is **compilation**. You define what you want, and the optimizer finds how:

1. **BootstrapFewShot:** Automatically generates examples for few-shot learning
2. **BootstrapFinetune:** Creates data for fine-tuning
3. **MIPROv2:** Optimizes instructions and demonstrations together

**What gets optimized:** instruction wording, selection and ordering of examples, prompt structure, decomposition into subtasks.

### Meta-Prompting Inside DSPy

DSPy uses **meta-prompting**: an LLM optimizes prompts for an LLM. The model receives a task description and examples of failures, then generates suggestions for improving instructions. This process iterates until the target metric is reached.

### Optimization Algorithms in DSPy

**BootstrapFewShot** automatically generates examples: it runs a teacher program, by default a copy of the student, over the training set, keeps the traces that pass the metric as demonstrations up to a set maximum, fills the remaining slots with labeled examples from the training set, and adds them to the prompt.

**MIPROv2 (Multiprompt Instruction Proposal Optimizer, version 2)** optimizes instructions and demonstrations: generates instruction candidates via meta-prompting, then creates variations with different demonstrations for each, then evaluates on a validation set, then uses Bayesian optimization to select the next candidates.

**COPRO** optimizes instructions alone, by breadth-first search. In each round a prompt model proposes several candidate instructions for each step of the program, every candidate is scored with the metric on the training set, and the best attempts and their scores are fed back to propose the next round, for a fixed number of rounds. No critic model is involved: the metric does the judging.

**GEPA (Genetic-Pareto)** runs the program on a small batch, collects the execution traces and the metric's textual feedback, and has a reflection model propose a revised instruction for one module at a time, keeping a revision only if it scores better on the batch. Candidates that are best on at least one training example stay on a Pareto frontier, and the next parent is sampled from them. Across six benchmarks and two models, GEPA beat GRPO, a reinforcement learning method that updates the weights, by 6% on average and by up to 20% with up to 35x fewer rollouts, beat MIPROv2 by over 10%, and produced prompts up to 9.2x shorter than MIPROv2's (Agrawal et al., "GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning", ICLR 2026, arXiv 2507.19457 v2). Most of its rollout budget went to validating candidates, and a variant that merges candidates scored 28.23 on IFBench with the 8B model against 38.61 for plain GEPA, under hyperparameters the authors had fixed across both models. In DSPy, the GEPA optimizer calls the metric with the name and the sub-trace of the predictor it is revising and reads a score with feedback text; a metric that returns only a number leaves it a sentence stating the score (DSPy documentation, read November 2026). The results hold in the paper's settings and do not show prompt search replacing reinforcement learning or fine-tuning in general.

**When to use which optimizer:** DSPy's documentation frames the choice by the bottleneck, the budget, and the metric. If the examples are the weak point, demonstration optimizers such as BootstrapFewShot help, and they cost little. If the instruction wording is the weak point, instruction optimizers help: COPRO is the lightest, while MIPROv2 and GEPA search more widely and cost more in model calls. GEPA (Genetic-Pareto, arXiv 2507.19457) reads textual feedback returned by the metric, so it needs a metric that explains its scores; with a metric that returns only a number, COPRO or MIPROv2 can do better on the same budget. When prompting has plateaued and the model can be tuned, fine-tuning the weights is the next lever.

## An Optimization Protocol

An optimizer finds whatever the metric rewards on the data it sees, so the protocol around it decides whether the result can be trusted. Split the cases three ways before the first run: a development set the optimizer searches on, a validation set that chooses among candidates, and a test set nobody looks at until the end. Optimize one concrete component, such as evidence extraction or tool selection, with its typed contract and runtime limits held fixed, so a better score cannot come from a looser schema or a larger budget.

Inspect where the failures moved as well as the average. A revised prompt can raise average extraction accuracy while worsening a rare category, raise cost, or grow sensitive to phrasing, and only a per-category comparison on the test set shows it. Record what was optimized and keep one change per evaluation: a prompt update, a change to a tool's description, a change to retrieval, and a new model are different interventions, and combining them before evaluating hides which one helped.

Expect a gain to stop at the edge of the task family it was learned on. In an independent benchmark of office tasks, ACE, which adapts a whole playbook of instructions, gained 4.90 points on tasks of the file types it learned from and 0.03 on cross-office workflows (Liu et al., "EvoCowork", arXiv 2610.14828, October 2026; Module 02, Context Engineering describes ACE). An optimized prompt that wins on the development set and loses on a new task family does not ship for that family, whatever its development score, because the development score is what it was fitted to. Module 11, Evaluating Context Interventions covers the comparison design for changes of this kind.

---

## Prompt Compression: Reducing Size Without Losing Quality

### The Problem of Long Prompts

As tasks grow more complex, prompts grow longer. An agent's system prompt can occupy 2,000-5,000 tokens. At millions of requests, this becomes a critical cost item.

The question arises: can you shorten a prompt while preserving its effectiveness?

### Compression Approaches

**LLMLingua: Iterative Token Pruning**: uses a small model to determine the "importance" of each token. Perplexity is calculated for each token: high perplexity means the token is informative, low perplexity means it can be removed. The algorithm removes tokens with perplexity below the threshold. Its authors reported up to 20x compression with little performance loss on GSM8K, BBH, ShareGPT, and arXiv summarization (Jiang et al., EMNLP 2023).

**Selective Context: Self-Information Pruning**: a smaller causal language model scores each token by its self-information, the scores are summed over phrases or sentences, and the least informative units are deleted. Nothing is rephrased. On arXiv papers, news articles, and long conversations, its authors reported halving the context with a drop of 0.023 in BERTScore and 0.038 in faithfulness (Li et al., EMNLP 2023, arXiv 2310.06201).

**Gist Tokens: Trainable Substitutes**: fine-tune the model to compress a prompt into a few "gist tokens" whose cached activations stand in for it. On instructions averaging about 20 to 26 tokens, its authors reported up to 26x compression and up to 40% fewer FLOPs with little loss in output quality (Mu, Li, and Goodman, "Learning to Compress Prompts with Gist Tokens", NeurIPS 2023, arXiv 2304.08467). It requires fine-tuning, and its tests used short instructions, not long system prompts.

### Trade-offs in Compression

The relationship between compression ratio and quality loss depends on the method and the task, and it steepens at high ratios. Redundant boilerplate compresses with little loss, while aggressive compression starts deleting facts the task needs. Measure quality at two or three ratios on your own task before choosing one.

**When compression is justified:** very high request volume (over 1M/day), long system prompts (over 1,000 tokens), repetitive instructions.

**When it is NOT:** quality-critical applications, prompts with subtle nuances, low request volume.

---

## Self-Critique and Self-Refinement

### The Idea: The Model Checks Itself

Instead of a single generation pass, the model first generates, then critiques its own response, and improves it. The process: Generate, then Critique, then Refine, then (optionally repeat), then Final Output.

**Self-Critique Pattern:** The model receives its previous response and a request to critique it against criteria: accuracy, completeness, reasoning errors.

**Self-Refinement Pattern:** Based on the critique, the model generates an improved response.

### When Self-Critique Works

Self-critique can help on some tasks and lower accuracy on others. In a controlled comparison on 100 instances per domain with GPT-4, self-critique lowered accuracy on graph coloring from 16% to 2% and raised Blocksworld planning from 40% to 55%, while a sound external verifier raised the same tasks to 34% to 38% and 60% to 87% (Stechly, Valmeekam, and Kambhampati, "On the Self-Verification Limitations of Large Language Models on Reasoning and Planning Tasks", ICLR 2025, arXiv 2402.08115). The study used one 2023 model and no reasoning-trained models.

**Use a sound checker where one exists:** tests the model cannot edit for code, a schema and domain validator for structured output, a solver or calculator for math and constraints. The checker decides, and the model's critique only proposes fixes.

**Treat self-review as a heuristic** where no sound checker exists and an error is cheap to catch later, for example style and clarity edits on a draft a person will read, or a completeness pass against a checklist. Each round adds a model call and its latency, so skip it for simple tasks and real-time paths.

### Limitations of Self-Critique

The model can be "confidently wrong": the critic reproduces the same misconceptions as the generator. This is especially problematic for: factual errors (the model does not know the correct answer), systemic biases (built into the model), logical errors the model is "blind" to.

**Mitigation:** Add a sound external check wherever one exists. A different model as the critic reduces shared blind spots, and it is still a heuristic.

---

## Prompt Sensitivity and Robustness

### Why Identical Prompts Produce Different Results

LLMs are surprisingly sensitive to "insignificant" changes: whitespace and formatting, instruction order, choice of synonyms, position of examples.

Formatting alone can move accuracy a long way: across plausible formats for the same few-shot prompts, Sclar et al. measured differences of up to 76 accuracy points with LLaMA-2-13B ("Quantifying Language Models' Sensitivity to Spurious Features in Prompt Design", ICLR 2024, arXiv 2310.11324). Measure the spread on your own task before trusting one prompt's score.

### Sources of Instability

**Temperature and sampling:** Non-zero temperature = randomness in output.

**Position bias:** Models pay more attention to the beginning and end of a prompt. An instruction in the middle may be "forgotten."

**Example sensitivity:** The order of few-shot examples affects the result. The last example often dominates.

**Instruction ambiguity:** Ambiguous instructions are interpreted differently.

### Techniques for Improving Robustness

**Ensemble prompting:** run multiple prompt variations, aggregate results through voting, consistency checking, union/intersection.

**Instruction redundancy:** repeat critical instructions at the beginning, middle, and end.

**Explicit structure:** instead of ambiguous "write a summary," use explicit structure with clearly defined fields.

**Negative examples:** show a concrete example of what to avoid, and pair it with the behavior you want. Anthropic's and OpenAI's prompting guides both advise stating what to do instead of only what not to do.

### Robustness Testing

**Perturbation testing:** change formatting, reorder sections, substitute synonyms, vary examples.

**Adversarial testing:** contradictory instructions, edge case inputs, prompt injection attempts.

If a prompt breaks from minor perturbations, it will not hold in production.

---

## Prompting vs Fine-Tuning

### Trade-offs

**Speed of changes**: Prompting is instant, Fine-tuning takes hours/days.

**Cost of changes**: Prompting is near-zero, Fine-tuning requires compute + data.

**Quality on specific tasks**: Prompting is good, Fine-tuning is excellent.

**Generalization**: Prompting is preserved, Fine-tuning may degrade it.

**Inference cost**: Prompting with long prompts is more expensive, Fine-tuning is fixed.

**Required data**: Prompting needs a few examples, Fine-tuning needs hundreds/thousands of examples.

### When Prompting Is Sufficient

Rapid iterations, limited data (fewer than 100 examples), broad capabilities needed, multi-task scenarios, frequent changes.

### When Fine-Tuning Is Needed

Stable task (requirements unchanged for months), abundant data (thousands of labeled examples), specialized domain, quality is critical (every percentage point of accuracy matters), cost is critical (long prompts are too expensive).

### Choosing by Failure

No fixed order of methods fits every problem, so choose by the failure you observe. Information that never reaches the model calls for better context selection, an unstable format for schema-constrained output, and weak instructions on a repeatable task for prompt optimization against a development set. Fine-tuning fits when stable domain behavior stays inadequate after the application design is sound, and it needs enough quality data, a measured gain, and a plan for serving and maintenance. A fine-tuned model usually keeps a prompting layer for instructions that change. Module 10, Fine-Tuning Basics gives the full matrix of failures, interventions, and the evidence to collect before escalating.

---

## Key Takeaways

1. **Testing is the foundation of optimization**: without automated tests you cannot confidently modify prompts; create test suites with happy path, edge cases, and regression cases

2. **A/B testing** validates changes on live traffic and requires statistical rigor

3. **Token optimization** directly impacts costs but must not sacrifice quality

4. **Versioning is critical** for production: knowing the current version, change history, and rollback capability

5. **Monitoring and alerting** enable rapid detection and response to issues

6. **DSPy shifts the paradigm**: from manual prompt writing to programmatic optimization. GEPA's reflective search beat GRPO and MIPROv2 in its settings, and any optimizer needs a development set, a validation set, an untouched test set, one component changed at a time, and a check on new task families

7. **Self-critique is a heuristic**: it can raise or lower accuracy and adds latency, and a sound external checker such as tests, a validator, or a solver beats it wherever one exists

8. **Prompt robustness is critical**: small changes can radically affect results

9. **Prompting vs fine-tuning** is chosen by the observed failure, with no fixed order of methods: fine-tune when stable domain behavior stays inadequate after the context and the prompts are sound and the data and evaluation exist
