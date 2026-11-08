# Fine-Tuning Basics

## What Is Fine-Tuning

Fine-tuning is the process of additionally training a pre-trained language model on a specific dataset. Instead of training from scratch, it uses a model that already possesses general knowledge of language and the ability to follow instructions.

### Transfer Learning Theory

Low-level features (tokenization, syntax) are universal and transfer with almost no changes. Middle layers (semantics, concepts) partially adapt. Upper layers change to match task specifics.

**Catastrophic Forgetting** is the main risk during fine-tuning. The model may "forget" general knowledge while concentrating on the new task. Mitigation: add replay data, early stopping, low learning rate with warmup.

During fine-tuning, model weights are adjusted based on examples of desired behavior. The model does not learn to "think" but rather channels its expertise in the required direction.

## Fine-Tuning's Place in the Methods Ecosystem

**Prompt engineering** is the simplest approach. Formulating instructions and context directly in the query, without modifying the model.

**Few-shot learning** extends the prompt with examples. The model picks up the pattern and applies it to the new query. Limited by context window size.

**RAG** loads relevant context from an external knowledge base. The model remains unchanged but receives up-to-date information.

**Fine-tuning** modifies the model itself. Appropriate when the change you need is in behavior: style, format, reasoning sequence, domain terminology.

**RAG + fine-tuning** provides maximum flexibility for complex enterprise applications.

## Choosing an Intervention from the Observed Failure

No fixed order of methods fits every problem. A team that always tries prompting, then few-shot examples, then retrieval, then fine-tuning will sometimes fine-tune a model to cover a data pipeline that drops documents, or rewrite prompts to cover a permission bug. Start from the failure you observed, investigate the intervention that matches it, and escalate only when the evidence in the last column exists.

| Observed failure | Intervention to investigate first | Evidence needed before escalating |
|---|---|---|
| Required information never reaches the model | Repair context selection or ingestion | A trace shows the relevant evidence missing or damaged |
| The evidence is present, but the output format is unstable | Schema-constrained output and validation | Format failures are separated from factual or domain failures |
| An action is repeated after a timeout | Repair execution and reconciliation | Action records show the uncertain or duplicated effect |
| A repeatable task has poor instructions or examples | Prompt or program optimization (Module 02, Prompt Optimization covers DSPy and GEPA) | A representative development set and a protected holdout exist |
| Stable domain behavior stays inadequate despite a sound application design | Supervised fine-tuning or distillation | Enough quality data, a measured gain, and a plan for serving and maintenance |
| The task has a trustworthy executable reward and environment | Controlled experiments with verifier-based optimization or agent training | Reward quality, exploration limits, contamination risk, and out-of-distribution tests are addressed |
| Facts change often | Retrieval or a trusted data service | Update latency and source correctness meet the task's needs |
| The workflow itself is needlessly complicated | Process redesign or deterministic automation | The revised workflow removes work without losing required control |

The matrix guards against one familiar error: trying to fix an orchestration, permission, or data problem by changing the model.

A second view helps when the failure is clear but its location is not. The matrix above asks what to try first, and the map below asks where a change lands. Each adaptation target changes something different and needs its own independent check.

| Adaptation target | What changes | What must be checked independently |
|---|---|---|
| Project context | Facts and constraints visible for the current task | Relevance, authority, freshness, and interference |
| Reusable procedure | Instructions and supporting resources for a class of tasks | Transfer to held-out cases and correct activation |
| Persistent memory | Retained observations, preferences, or strategies | Scope, conflicts, deletion, permissions, and harmful recall |
| Prompt or program | The language-model component or its composition | Regressions, cost, leakage, and stability under varied inputs |
| Retrieval and index | How evidence is represented and selected | Recall, authority, freshness, and access control |
| Tools and environment | The affordances and feedback available to the model | Contract correctness, isolation, and the consequences of actions |
| Model weights | The learned policy or behavior | Data quality, reward validity, generalization, serving, and maintenance |
| Human workflow | Which work is performed and who verifies it | Outcome value, accountability, review effort, and failure handling |

Two terms collide here. An RL policy is learned action-selection behavior inside the model, while an authorization policy is the set of permissions and constraints the application enforces. Training improves the first and never grants authority to change the second.

## When Fine-Tuning Is Justified

**Specific output format**: a particular JSON structure, specific markdown template, formalized report that is difficult to describe via prompt.

**Corporate voice and style**: tone of voice: formal/informal, technical/accessible, restrained/emotional.

**Domain terminology**: legal language, medical terminology, internal industry jargon.

**Prompt reduction**: a long system prompt is "embedded" into the model, saving tokens.

**Improved reliability**: increased accuracy or consistency on specific tasks.

## When Fine-Tuning Is Not Suitable

**Maintaining facts that change**: use retrieval or a trusted data service. Fine-tuning does change factual behavior, though not reliably: in a controlled closed-book study, examples carrying facts the model did not know were learned slowly and, once learned, raised its tendency to hallucinate (Gekhman et al., EMNLP 2024). Every update also needs a new training run and evaluation, and the weights give no source to cite.

**Frequently changing information**: data is updated regularly, fine-tuning cannot keep up.

**Rarely used features**: training costs are not justified by the scale of usage.

**Tasks without clear examples**: impossible to create a dataset with correct answers.

**Complex reasoning**: fine-tuning may degrade chain-of-thought reasoning.

## Data Requirements

**Quantity:** as rules of thumb rather than measured thresholds, 50-100 examples show an effect, 500-1000 are a common target, and past 10K the gains rarely keep pace with the data. Train on growing subsets of your own data to see where the curve flattens.

**Quality matters more than quantity:** 200 carefully prepared examples are better than 2000 of dubious quality.

**Diversity:** examples should cover the full spectrum of expected scenarios.

**Format consistency:** uniform structuring of all examples.

**Absence of contradictions:** internal consistency of the dataset is critical.

## Cost and Resources

**Direct training costs:** hosted fine-tuning is billed per training token, so the bill is examples x tokens per example x epochs x the rate. At an illustrative rate of $0.003 per 1,000 tokens, 1,000 examples of about 1,000 tokens each over three epochs, 3 million training tokens, cost about $9, and the bill grows linearly with example length and epoch count. Take the rate from the provider's current rate card, because fine-tuning prices move with inference prices.

**Indirect costs:** collecting, labeling, and validating the dataset can take weeks.

**Infrastructure costs:** LoRA on a 7B model requires a GPU with 16GB VRAM.

## Risks and Limitations

**Catastrophic forgetting**: loss of general capabilities when training on specific examples.

**Overfitting**: memorizing examples instead of extracting general patterns.

**Drift from the base model**: base model updates are not applied automatically.

**Amplification of biases**: biases in the data are amplified.

**Lock-in**: vendor lock-in.

## Key Takeaways

Fine-tuning changes model behavior, including factual behavior, and it is a poor way to keep facts current: new facts are learned slowly, can raise hallucination, and need retraining at every change.

Choose the intervention from the observed failure with the matrix in this lesson. A fixed order of methods sends data, permission, and orchestration problems to the model.

Data quality determines result quality.

A combination of methods is often optimal: RAG for knowledge, fine-tuning for style.

Evaluate ROI honestly: cost includes compute and data preparation time.
