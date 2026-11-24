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

## The Adaptation-Target Map in Practice

A diagnosis ties a symptom to the target where the fix belongs, and each target brings its own check. The rows below are illustrative, one per target.

| Target | Symptom | Diagnosis | Change, and the check that belongs to it |
|---|---|---|---|
| Project context | The agent proposes a library the team banned last month | The ban lives in a meeting note the agent never sees | Add the constraint, with its date and owner, to the project's context file; check that the proposal stops and that unrelated tasks do not change |
| Reusable procedure | Every release note the agent writes misses the migration steps | No procedure exists for release notes | Write the procedure as a skill; check it on releases it was not written from, and that it activates for release notes only |
| Persistent memory | A formatting preference from one project appears in another | The preference was stored without its scope | Store preferences with their project scope and provenance; check scoped recall and count harmful recall |
| Prompt or program | Extraction misses dates on one form type | The extraction module's instruction covers the common layout only | Optimize that module against a development set; check the test set per form type for regressions |
| Retrieval and index | Answers cite superseded versions of a policy | The index ranks every revision alike | Index revision metadata and keep only the current version eligible; check recall of current versions and the access rules |
| Tools and environment | A refund is issued twice after a timeout | The tool has no idempotency key or status lookup | Add both to the tool's contract; check with fault injection around the write |
| Model weights | A ticket classifier stays inconsistent on stable categories despite sound prompts, examples, and retrieval | The behavior itself is inadequate | Fine-tune or distill on reviewed labels; check generalization on later tickets, serving cost, and the plan for retraining |
| Human workflow | Reviewers approve agent drafts that contain planted errors | Review sits where reviewers cannot judge in the time they have | Change the operating model of review; check the catch rate on planted errors and the review burden |

Several rows have lessons of their own: Module 02, Prompt Optimization for the protocol around an optimizer, Module 03, Memory Systems for scoped memory and the kinds of write, Module 06, Knowledge Ingestion and Lifecycle for revisions in an index, Module 03, Durable Execution and Side Effects for writes that time out, and Module 09, Agent Task Interfaces for review. Only one row changes the weights, and it is reached after the other targets have been ruled out by evidence.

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

## Design Exercise: One Failure Class, Several Interventions

A support assistant handles refund requests for partially shipped orders as full refunds in about one case in six. Attack this one failure class with five interventions, each evaluated alone on the same held-out cases with the failure class labeled: better source processing, so the order data the assistant sees lists shipped and unshipped items separately; a task-specific procedure for partial refunds; prompt optimization of the module that classifies the request; a change of model; and weight adaptation, attempted only if labeled data, an environment, and a reward exist to support it. Before any of these, run the supervised baseline the team already has, a classifier trained on past tickets, and find that it scores well because a field filled in after resolution leaks the outcome and because only escalated tickets carry expert labels; Module 11, Data Validity and Uncertainty works through that repair.

A correct design repairs the leaky baseline first, then measures each intervention alone against the same held-out set, records exactly what changed, reports the cost per accepted task beside accuracy on the failure class and on the other classes, and ships the cheapest intervention that fixes the class without regressions elsewhere. A reviewer can tell the design works when the comparison has one row per intervention with its cost, its effect on the failure class, and its effect on the rest, and when a choice of weight adaptation, if made, names the data, the environment, and the reward that justify it.

## Key Takeaways

Fine-tuning changes model behavior, including factual behavior, and it is a poor way to keep facts current: new facts are learned slowly, can raise hallucination, and need retraining at every change.

Choose the intervention from the observed failure with the matrix in this lesson. A fixed order of methods sends data, permission, and orchestration problems to the model.

Diagnose where a change lands before making it. Each adaptation target, from project context and procedures to memory, prompts, indexes, tools, weights, and the human workflow, has its own check, and weights change only after evidence rules the other targets out.

Data quality determines result quality.

A combination of methods is often optimal: RAG for knowledge, fine-tuning for style.

Evaluate ROI honestly: cost includes compute and data preparation time.
