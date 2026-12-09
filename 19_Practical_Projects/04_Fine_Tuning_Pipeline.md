# Project: End-to-End Fine-Tuning Pipeline

This dossier designs a pipeline that tunes an open-weight model for customer support: it should use the product's terminology, answer in the brand's voice, know the typical problems and their solutions, and hand complex cases to people. The pipeline runs from data collection through training and evaluation to deployment, and it is reproducible end to end. Before any of it is built, the dossier asks whether the failure is one that training fixes, since Module 10, Fine-Tuning Basics shows how often a prompt, retrieval, or a tool fixes it for less. It ends with a failure drill on a policy that changes after training.

## Requirements

The business requirements are the four behaviors above, and the hardest to keep is escalation: a tuned model that answers more fluently can also stop handing cases to people. The technical requirements are a reproducible data pipeline, curation for quality, LoRA fine-tuning, an evaluation suite, and a deployment with a registry, monitoring, and rollback. Personal data never enters the training set, the base model's license permits commercial use, and the first training runs fit on a single GPU with 24 GB of memory.

Facts that change, such as prices, refund windows, and plan limits, stay out of the weights. Module 10, Fine-Tuning Basics shows that new facts are learned slowly through fine-tuning and can raise hallucination, so the tuned model reads them through retrieval at answer time, and the training data teaches it how to use retrieved policy, never the policy itself.

## Baseline: Prompting and Retrieval Before Training

The baseline is the base model with a system prompt that describes the brand voice, a few examples of good answers, and retrieval over the knowledge base. It runs on a held-out set of real tickets, labeled by failure class, before any data is collected for training. Training goes ahead only if the baseline fails in a way that is behavioral and stable, such as the wrong tone, misused terminology, or answers in the wrong format, and only if enough good examples of the desired behavior exist (Module 10, Fine-Tuning Basics).

If it does go ahead, the pipeline has five phases. Data collection draws on support tickets, knowledge base articles, and synthetic examples. Data processing formats and cleans them, filters by quality, and splits them. Training adapts the base model with LoRA under monitoring. Evaluation combines automatic metrics, a judge model, people, and an A/B test against the current system. Deployment versions the model in a registry, serves it, and monitors latency, throughput, and quality drift.

## Data Decisions

Each source brings a strength and a risk. Historical tickets carry authentic language and real problems, along with noise, personal data, and uneven quality. Knowledge base articles are accurate and structured, and their formal tone may not match a conversation. Synthetic examples are controllable and scale, at the risk of model collapse and lost authenticity, so they are added beside the human data and never replace it (Module 10, Data Preparation).

Quality control runs in three levels. Basic filtering removes examples under 50 characters, detects the language, deduplicates exact and near duplicates, and removes personal data. Quality scoring rates resolution success, customer satisfaction, the coherence of the response as judged by a model, and factual accuracy checked against the knowledge base. Diversity sampling then balances product areas, difficulty from easy to complex, and sentiment from positive to negative. An illustrative funnel keeps 70% of the raw data after the basic filters, 40% after scoring, and 25% after sampling. Filtering helps when it removes duplicates, off-task examples, and systematic errors. It cannot find labels flipped at random, and filtering too hard loses more data than it cleans (Module 10, Data Preparation has the evidence).

Every example is a complete dialogue in the conversation format, a JSON array of messages with system, user, and assistant roles, and every one includes the system prompt. Processing normalizes whitespace and special characters, standardizes product names and URLs, and removes internal notes. Personal data is found with regular expressions and a named-entity model for names, emails, phone numbers, and addresses, and replaced with placeholders such as [EMAIL] and [NAME], which keeps the sentence usable for training. The split is 80% training, 10% validation, and 10% test, stratified by topic, and made by customer, so that no customer's tickets appear on both sides.

## Training Decisions

Pick the base model on four criteria, because the specific models turn over every few months while the criteria do not: parameter count you can afford to train and then serve, license terms that permit your use, quality on your language and domain, and whether common fine-tuning tools have been tested with LoRA on that architecture. The last one is underrated and costs the most time when it fails.

**Around 7B to 8B** is the workhorse tier for a first fine-tune. It trains on a single 24 GB card with QLoRA, serves cheaply, and is where the tooling is most reliable. Llama, Qwen, and Mistral have each released instruction-tuned models at this size.

**Around 70B** buys quality at the cost of multi-GPU training or aggressive quantization, and it changes the serving bill more than the training bill. Worth it when the 8B tier demonstrably fails your evaluation rather than as a starting point.

**Around 2B to 3B** is for edge and mobile, where the model has to fit on the device. It fine-tunes fast and gives up real capability, so validate against your task before committing to the form factor.

Check the open-weight releases and their licenses on each publisher's model card before choosing, since the leading releases change every few months and some carry custom licenses instead of MIT or Apache 2.0 (Module 01, LLM Providers and APIs lists the criteria). A model that cannot be used commercially is not a candidate however it benchmarks.

LoRA goes on every layer, the attention projections and the feed-forward layers alike, a choice that mattered more than a higher rank in the experiments Module 10, Techniques and Evaluation describes. Rank 16 is the starting point, with 8 for minimal adaptation and 32 or more when the task needs more capacity and the data can support it, `lora_alpha` at 32, and dropout at 0.05. The starting hyperparameters are a batch of 4 per device with gradient accumulation of 4, for an effective batch of 16, a learning rate of 2e-4 checked against the LoRA rule in that lesson, 3 epochs, warmup over the first 3% of steps, a cosine schedule, BF16, and a checkpoint and an evaluation every 100 steps. Training is watched through the loss, the validation loss, whose rise signals overfitting, the learning rate, and the gradient norm, whose spikes signal instability, with early stopping when the validation loss stops improving.

## Alignment and the Training Stack

| Decision | Alternatives | Choice for this project | Revisit when |
|----------|--------------|-------------------------|--------------|
| Preference tuning | SFT alone, SFT then DPO, ORPO in one stage (Module 10, RLHF and Its Alternatives) | SFT alone for the first model | Reviewers prefer one of two acceptable answers consistently, and pairs can be collected |
| Preference data | Human comparisons, a judge model, both | A judge model checked against a human sample | The judge and the human sample disagree on tone |
| Memory | LoRA in 16-bit, QLoRA on a 4-bit base | QLoRA on the 24 GB card | A larger card is available and training time matters more |
| Training library | Standard PEFT tooling, an optimized library such as Unsloth | Standard tooling for the first run | A measured run on your own data shows the speedup |
| Serving | Base model with the adapter loaded, adapter merged into the weights | Adapter loaded, so one base serves several versions | Latency targets need the merged model |

DPO trains on pairs of chosen and rejected answers without a separate reward model, typically after SFT on a set of 5K-20K pairs as a rule of thumb, and ORPO folds SFT and preference optimization into one stage with fewer hyperparameters. The optimized library is a claim to measure: in November 2026 the Unsloth README advertised about 2x faster fine-tuning with about 70% less VRAM, with per-model figures from 1.5x to 2x faster, and these were the vendor's own benchmarks, from custom kernels for attention, MLP, and LoRA operations, mixed precision, and memory-efficient gradient checkpointing. QLoRA's memory saving and its training-time cost are covered in Module 10, Techniques and Evaluation.

## Evaluation and Deployment

Evaluation runs on the held-out test set and compares the tuned model with the baseline from the start of this dossier. Perplexity shows the model's confidence and needs a baseline to mean anything. ROUGE and BLEU measure overlap with a reference, which helps check consistency and misses meaning, and BERTScore measures semantic similarity, which suits open-ended answers better. A judge model scores each answer from 1 to 5 on helpfulness, accuracy, tone, and completeness, with a short justification, once its scores have been checked against people (Module 11, LLM as Judge). Experts annotate a sample of 100 answers, with inter-annotator agreement measured. An A/B test then sends 10% of traffic to the tuned model and compares resolution rate, customer satisfaction, escalation rate, and response time, with significance tested before a gradual rollout.

Each version in the model registry holds its adapter configuration, its weights, its training arguments, its evaluation results, and metadata with a timestamp, the git commit, and a description, which makes any version reproducible and any rollback a configuration change. A serving engine such as vLLM or SGLang exposes an OpenAI-compatible API and loads the adapter on the base model, or serves a merged model. Monitoring covers latency at P50, P95, and P99, throughput, failed generations, quality drift measured by periodic judge scoring, and cost per request, with alerts on anomalies.

## Failure Modes

| Failure | How it shows | Guard in this design |
|---------|--------------|----------------------|
| A fact trained into the weights changes | Confident answers with the old value | Changeable facts come from retrieval, and training data teaches the use of retrieved policy |
| The tuned model stops escalating | Fewer handoffs and more wrong answers on hard cases | Escalation cases in the test set, and escalation rate in the A/B test |
| Leakage between training and test | Test scores well above live results | Split by customer, and deduplication across the split |
| Personal data in the training set | Names or emails in generated answers | Detection and placeholders, and an audited sample before every run |
| Synthetic data crowds out human data | Answers grow uniform and lose rare cases | Synthetic examples added beside human data, with the share tuned on held-out human tickets |
| Overfitting or forgetting | Validation loss rises, general answers degrade | Early stopping, and a regression set of general support questions |
| The judge favors length | Scores rise while human ratings do not | The judge checked against the human sample each release |

## Acceptance Criteria

- **Better than the baseline.** On held-out tickets, the tuned model beats the prompted baseline with retrieval on the failure class that justified training, with no regression on the other classes.
- **Escalation kept.** The tuned model escalates at least as many of the labeled escalation cases as the baseline.
- **Voice.** Tone scores from the judge agree with the human sample, and both rate the tuned model above the baseline.
- **Clean data.** An audited sample of the training set holds no personal data, and no customer appears on both sides of the split.
- **Reproducible.** The registry entry rebuilds the same model from its data version, configuration, and commit.
- **Live check.** The A/B test shows no drop in resolution rate or customer satisfaction, and a rollback to the previous version completes within the recorded time.

## Design Exercise: Failure Drill, a Policy Change After Training

Two weeks after the tuned model ships, the refund window shrinks from 30 days to 14, and the knowledge base is updated the same day. In the same week a pipeline bug doubles one product area's tickets in the next training batch. Before running anything, write down which component will answer "how long do I have to return this?", what monitoring will show, and what the next training run will learn. Then ask the question in staging with and without the updated article retrieved, and run the next batch through the data pipeline.

A reviewer can tell the design passed when the answer follows the retrieved article in both cases, which shows the window was never trained into the weights, when the duplicate batch was caught by deduplication or by the topic balance check before training, and when each mismatch between prediction and result became a fix or a new acceptance check. The contrasting case is a style-only tuning on a product whose policies never appear in answers, where the drill reduces to the data pipeline.

## Key Takeaways

Run the baseline first, a prompt with examples and retrieval, and train only when it fails in a stable, behavioral way and good examples exist.

Keep facts that change in retrieval. Training data teaches the model to use retrieved policy, and the weights never hold the policy itself.

Data quality matters more than quantity: filter in levels, from basic checks to quality scoring to diversity sampling, and know that filtering cannot find labels flipped at random.

Remove personal data before training, and split by customer so the test set measures what live traffic will.

Choose the base model on cost to train and serve, license, quality on your domain, and tested tooling, and check the license on the model card.

Apply LoRA to every layer, start at rank 16, and treat every hyperparameter as a starting value to check.

Add DPO or ORPO only when reviewers consistently prefer one acceptable answer over another, and measure any optimized training library on your own data.

Evaluate against the baseline with automatic metrics, a validated judge, people, and an A/B test, and keep escalation in the test set.

Version the adapter, its data, its configuration, and its results together, so any model can be rebuilt and any rollback is a configuration change.
