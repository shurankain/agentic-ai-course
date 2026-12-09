# Fine-Tuning Basics: When and How Deep to Change the Weights

Fine-tuning continues the training of a pretrained model on a narrower dataset, so that a behavior moves from the prompt into the weights. The model keeps the language and general knowledge it learned in pretraining, and the new examples redirect it toward a format, a style, a vocabulary, or a way of working through a task. Two decisions come before any training run. The first is whether the weights are the right place for the fix at all, which this lesson answers from the observed failure. The second is how deep the change has to go: supervised fine-tuning on a few thousand examples changes behavior, while continued pretraining on a domain corpus of hundreds of millions of tokens changes what the model knows about a field's language.

## What Fine-Tuning Changes

Pretraining builds a model from scratch on a general corpus with one objective, predicting the next token. Every later stage reuses that model and differs in its data, its objective, and the depth of the change it makes.

| Method | Objective | Data | Depth of change |
|--------|-----------|------|-----------------|
| Pretraining | Next token | General web corpus | Builds the model |
| Continued pretraining (CPT) | Next token | Domain corpus | Deep adaptation to a domain's language |
| Supervised fine-tuning (SFT) | Next token on the responses | Instructions with responses | Behavior: format, style, procedure |
| Preference optimization (RLHF, DPO) | Reward or preference | Comparisons of responses | Which of several acceptable responses the model prefers |

Transfer learning explains why a small dataset can move a large model. Low-level features such as tokenization and syntax are close to universal and transfer with almost no change, middle layers that carry semantics and concepts adapt partly, and upper layers change to match the task. During fine-tuning the weights are adjusted on examples of the desired behavior, which channels abilities the model already has toward that behavior.

The methods around fine-tuning change something else. Prompt engineering states instructions and context in the query and leaves the model alone. Few-shot examples extend the prompt with a pattern for the model to follow, within the limit of the context window. Retrieval loads relevant context from an external knowledge base at query time, so the model stays unchanged and sees current information. Fine-tuning changes the model itself, which suits a change of behavior: style, format, a sequence of reasoning steps, domain terminology. Retrieval for knowledge and fine-tuning for behavior combine well in complex enterprise applications.

Every stage after pretraining carries one main risk, catastrophic forgetting: the model loses general abilities while it concentrates on the new data. The section on catastrophic forgetting below covers its symptoms and mitigations, since the risk grows with the depth and length of the run.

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

The word policy has two meanings in this map: the learned behavior that training changes, and the permissions the application enforces, which training never grants authority over. Module 10, RLHF and Its Alternatives keeps the two apart.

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

Fine-tuning earns its cost when the change you need is a stable behavior that a prompt describes poorly. Five cases recur: a specific output format, such as a JSON structure or a report template that is hard to specify in instructions; a corporate voice, formal or informal, technical or plain; domain terminology, such as legal, medical, or internal industry language; a long system prompt that the model can absorb, so every call saves its tokens; and higher accuracy or consistency on a narrow, repeated task.

Three conditions decide whether a case is real. The first is data. As rules of thumb rather than measured thresholds, 50-100 examples show an effect, 500-1000 are a common target, and past 10K the gains rarely keep pace with the data. Train on growing subsets of your own data to see where the curve flattens. Quality matters more than quantity: 200 carefully prepared examples are better than 2000 of dubious quality, and the examples need to cover the expected scenarios, share one format, and not contradict each other (Module 10, Data Preparation).

The second is cost. Hosted fine-tuning is billed per training token, so the bill is examples x tokens per example x epochs x the rate. At an illustrative rate of $0.003 per 1,000 tokens, 1,000 examples of about 1,000 tokens each over three epochs, 3 million training tokens, cost about $9, and the bill grows linearly with example length and epoch count. Take the rate from the provider's current rate card, because fine-tuning prices move with inference prices. The training bill is usually the smaller part: collecting, labeling, and validating the dataset can take weeks, and self-hosted LoRA on a 7B model needs a GPU with 16GB of memory.

The third is upkeep. Updates to the base model do not reach a model tuned from it, so each new base model means another training run and another evaluation, and the volume of use has to repay them.

## When Fine-Tuning Is Not Suitable

**Maintaining facts that change**: use retrieval or a trusted data service. Fine-tuning does change factual behavior, though not reliably: in a controlled closed-book study, examples carrying facts the model did not know were learned slowly and, once learned, raised its tendency to hallucinate (Gekhman et al., EMNLP 2024). Every update also needs a new training run and evaluation, and the weights give no source to cite.

Four more cases point away from training. Information that is updated regularly outruns any training schedule. A rarely used feature does not repay the training cost. A task without clear examples of correct answers gives nothing to build a dataset from. And complex reasoning can suffer, since fine-tuning may degrade chain-of-thought reasoning.

Five risks follow every run that does go ahead. Catastrophic forgetting costs general capabilities. Overfitting memorizes the examples instead of extracting the general pattern. The tuned model drifts from its base, whose later improvements it does not receive. Biases in the data are amplified. And a model tuned through one provider's service is locked to that provider, which matters when the service ends (Module 10, Techniques and Evaluation describes one that did).

## Continued Pretraining for a Domain

Continued pretraining (CPT) keeps the pretraining objective, next-token prediction, and switches the corpus to the target domain. Predicting the next token of domain text forces the model to learn the domain's language statistics, its semantic relationships, its reasoning patterns, and its facts, a deeper change than supervised examples of one task make.

CPT is necessary when the domain differs from the pretraining data, its terminology is specialized, the task requires deep understanding, and a large volume of domain text exists: about 100M tokens or more, by the rules of thumb below. It is excessive when prompting solves the task, when data is scarce (hundreds of examples), when only format or style must change, or when the domain is close to the pretraining distribution.

The mechanics are rules of thumb, not measured thresholds; check them against a held-out domain evaluation. The learning rate is the critical hyperparameter: 1e-5 to 5e-5, lower than the ~1e-4 of pretraining, with warmup over 1-5% of total steps and cosine or linear decay to about 10% of the peak. A minimum viable run covers about 100M tokens in one epoch, a good one 1-10B tokens, and a serious domain shift 10-100B+ tokens, typically over one to three epochs.

Domain-adaptive pretraining (DAPT) trains on all of a domain's data for broad coverage, and task-adaptive pretraining (TAPT) on data close to one task, narrow but deep. Combining DAPT and TAPT often yields the best results, and even a few gigabytes of domain text can improve performance. BioBERT and PubMedBERT for biomedicine, LegalBERT for legal texts, and SciBERT for scientific papers are the classic encoder examples. BioMistral, Meditron, and SaulLM applied CPT to decoder-only LLMs rather than BERT-class encoders and achieved stronger downstream performance. For a language with low representation in pretraining, CPT on a corpus in that language improves quality through vocabulary extension, language modeling, and the learning of culturally specific concepts, and mixing in English data helps preserve multilingual capabilities.

## Catastrophic Forgetting

Catastrophic forgetting is the loss of previously learned knowledge during training on new data: the model loses general capabilities as it immerses itself in the domain. Its symptoms are degradation on general benchmarks, a lost ability to communicate on general topics, and forgotten rare knowledge. Five mitigations exist:

1. **Data mixing**: train on a share α of domain data and 1 - α of general data, typically with α = 0.7-0.9.
2. **Replay**: periodically return examples from the pretraining data.
3. **Elastic Weight Consolidation (EWC)**: penalize changes to weights that Fisher information marks as important.
4. **Layer-wise learning rates**: a low rate for early layers, which hold general features, and a higher one for deep layers, which hold specific features.
5. **Checkpoint averaging**: average the weights from before and after the run.

Monitoring shows forgetting while there is still time to stop. Track domain perplexity, which should decrease, general perplexity, which should not increase, and downstream task performance, and stop early when general perplexity starts to rise. Supervised fine-tuning needs the same watch at a smaller scale, a regression set of general tasks run before and after (Module 10, Techniques and Evaluation). The data matters as much as the schedule: favor quality over quantity, deduplicate and filter, balance sources, and prefer long documents and a variety of styles. A 7B model is often enough for a domain-specific task; prefer a recent open-weight base model from a family with active tooling and a license that fits the use.

## Choosing the Depth: CPT, SFT, or Both

A three-step decision uses the volumes from the rules of thumb above:

1. Do you have more than 100 million tokens of domain text? If not, use SFT or few-shot prompting.
2. Is deep understanding needed, or only format and style? Format and style alone call for SFT.
3. How much does the domain differ? If little, skip CPT, which is excessive when the domain is close to the pretraining data, and use SFT. If clearly, run CPT on 100M to 10B tokens, starting near the low end. A serious shift, such as a new language or a specialist notation, needs 10-100B+ tokens.

When both are needed, the typical pipeline runs CPT on the domain corpus, then SFT on instruction-following data, then optionally preference optimization with DPO or RLHF (Module 10, RLHF and Its Alternatives). Each stage adds one thing: CPT the domain knowledge and understanding, SFT the response format and style, and preference optimization the choice among acceptable responses. The contrasting case is a format change in a familiar domain, where CPT would spend billions of tokens on a change that SFT on a few hundred examples makes.

## Design Exercise: One Failure Class, Several Interventions

A support assistant handles refund requests for partially shipped orders as full refunds in about one case in six. Attack this one failure class with five interventions, each evaluated alone on the same held-out cases with the failure class labeled: better source processing, so the order data the assistant sees lists shipped and unshipped items separately; a task-specific procedure for partial refunds; prompt optimization of the module that classifies the request; a change of model; and weight adaptation, attempted only if labeled data, an environment, and a reward exist to support it. Before any of these, run the supervised baseline the team already has, a classifier trained on past tickets, and find that it scores well because a field filled in after resolution leaks the outcome and because only escalated tickets carry expert labels; Module 11, Data Validity and Uncertainty works through that repair.

A correct design repairs the leaky baseline first, then measures each intervention alone against the same held-out set, records exactly what changed, reports the cost per accepted task beside accuracy on the failure class and on the other classes, and ships the cheapest intervention that fixes the class without regressions elsewhere. A reviewer can tell the design works when the comparison has one row per intervention with its cost, its effect on the failure class, and its effect on the rest, and when a choice of weight adaptation, if made, names the data, the environment, and the reward that justify it.

## Key Takeaways

Fine-tuning changes model behavior, including factual behavior, and it is a poor way to keep facts current: new facts are learned slowly, can raise hallucination, and need retraining at every change.

Choose the intervention from the observed failure with the matrix in this lesson. A fixed order of methods sends data, permission, and orchestration problems to the model.

Diagnose where a change lands before making it. Each adaptation target, from project context and procedures to memory, prompts, indexes, tools, weights, and the human workflow, has its own check, and weights change only after evidence rules the other targets out.

Fine-tuning pays for a stable behavior that a prompt describes poorly, such as a format, a voice, or terminology, when the data exists, the volume of use repays the cost, and someone owns retraining when the base model changes.

Data quality determines result quality, and the dataset usually costs more than the training run.

Retrieval carries knowledge and fine-tuning carries behavior, and the combination often serves best.

Continued pretraining keeps the next-token objective on a domain corpus and pays off only with a large volume of domain text, about 100M tokens or more by rule of thumb, and a real domain shift.

Catastrophic forgetting is the main risk of deep adaptation. Mix general data into training, replay old examples, keep the learning rate low, and stop when general perplexity rises.

For a distant domain the usual pipeline is CPT, then SFT, then optional preference optimization, each stage adding knowledge, format, or preference.
