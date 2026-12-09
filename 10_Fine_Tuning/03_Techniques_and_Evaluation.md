# Fine-Tuning Techniques and Model Evaluation

Updating every weight of a model with billions of parameters takes hardware that few teams have, so parameter-efficient methods train a small set of added parameters and leave the rest frozen. This lesson covers LoRA, the parameter-efficient method that the variants build on, the settings under which it matched full fine-tuning, its quantized form QLoRA, the choice between a hosted service and training of your own, and the evaluation that decides whether a run helped. Module 10, DoRA and Advanced PEFT Methods covers the variants and compares them.

## LoRA: Low-Rank Adaptation

Historically, fine-tuning meant updating all model weights. **Parameter-Efficient Fine-Tuning (PEFT)** updates only a small fraction of the parameters, typically less than 1%, and freezes the rest, which dramatically reduces memory requirements and speeds up training. Despite updating only a fraction of a percent of parameters, PEFT achieves quality very close to full fine-tuning on most tasks.

LoRA (Hu et al., ICLR 2022, arXiv 2106.09685) is the method that QLoRA, DoRA, and the other variants in this module build on. Instead of directly updating the weight matrix W of size 4096x4096, LoRA adds the product of two small matrices: ΔW = A x B, where A has size 4096xr, and B has size rx4096. The rank parameter r is typically chosen to be small: 8, 16, 32, or 64. At rank 16 the number of trained parameters for that matrix falls from 16 million to 131 thousand, 128 times fewer. In practice, fine-tuning a 7B model, which requires 100+ GB of GPU memory for full training, becomes feasible on a GPU with 16GB.

The adapter stays separate from the base weights until someone merges it. Merged, it adds no inference cost; kept separate, it costs a little at inference and lets one base model serve many adapters, one per task, swapped as requests arrive.

## Choosing LoRA Hyperparameters

**Rank (r)** is the key parameter. A higher rank means greater capacity for adaptation. For simple tasks, r=8-16 is sufficient. For complex tasks, r=32-64 may be needed. Reinforcement learning needs far less: in Thinking Machines Lab's experiments, LoRA matched full fine-tuning under policy-gradient training even at rank 1, because an RL episode passes on about one number, its advantage, where a supervised example passes on information in proportion to its tokens ("LoRA Without Regret", Schulman and Thinking Machines Lab, September 29, 2025; vendor-run).

**Alpha** is a scaling factor. It is typically set equal to the rank or twice the rank.

**Target modules** determine which layers to adapt. Apply LoRA to all layers, the MLP or mixture-of-experts layers included. In the same experiments, attention-only LoRA did worse than MLP-only LoRA even with matched trainable parameters: on an 8B Llama model, attention-only at rank 256 trailed MLP-only at rank 128, at about 0.25B and 0.24B parameters, and adding attention to the MLP layers brought no further gain. The original LoRA paper adapted only attention weights, in most experiments the query and value projections, and early recipes often copied that choice.

**Learning rate** does not carry over from full fine-tuning. The optimal LoRA learning rate was consistently about 10 times the full fine-tuning rate, with a fitted multiplier of 9.8, and about 15 times for runs shorter than about 100 steps, so a rate copied from a full fine-tuning recipe is likely too low for the adapter.

**Limits** showed up in two places. LoRA fell behind full fine-tuning once a dataset exceeded its capacity, and it tolerated large batch sizes less well, a penalty that a higher rank did not remove. On small and medium instruction and reasoning datasets it matched full fine-tuning.

**Dropout** helps against overfitting (0.05-0.1).

## QLoRA: Quantized Adaptation

QLoRA goes further in reducing memory requirements. The base model is stored in a quantized 4-bit format, while the LoRA adapters remain in full precision. 4-bit quantization reduces the memory for storing the model by approximately 4-8x, and **NF4**, the format QLoRA uses, is optimized for normally distributed neural network weights.

In its paper, QLoRA fine-tuned a 65B model on a single 48GB GPU (Dettmers et al., NeurIPS 2023, arXiv 2305.14314). For a 7B model the 4-bit weights alone take about 4GB, and activations, adapters, and optimizer state come on top, so the total depends on sequence length and batch size. The memory saving costs training time: in Raschka's LoRA experiments, QLoRA used 14.18GB against 21.33GB for LoRA and took 2.79 hours against 1.85 ("Practical Tips for Finetuning LLMs Using LoRA", Ahead of AI, November 19, 2023). QLoRA is the choice when memory is the binding constraint, and plain LoRA when it is not.

Three variants change other parts of the method. DoRA changes how the update is parameterized, GaLore trains every weight with low-rank optimizer states, and QA-LoRA keeps the model quantized after the adapter is merged. Their gains are measured against LoRA, so they are worth trying only after a LoRA run configured as above has fallen short.

## Hosted Fine-Tuning APIs

For production scenarios, managed services offer the simplest path: customers tune a provider's hosted model without running any infrastructure of their own. The process is a fixed sequence: prepare the data in JSONL, upload the file through the API, create a fine-tuning job, monitor it, and receive a model ID. The service exposes a few hyperparameters, typically the number of epochs (often 2-4), the batch size, and a learning rate multiplier, and the bill has two parts, training and then inference on the tuned model.

Which models can be tuned changes with each model generation, and the service itself can end. OpenAI closed its fine-tuning platform to new organizations in May 2026, shut o4-mini and its fine-tunes down in October 2026, and announced that it would stop accepting new training jobs. Keep the training data, the evaluation set, and the recipe, so the work can move to another provider or to an open-weight model. Self-hosted training with LoRA or QLoRA on an open-weight model gives that control from the start and requires the expertise to run it: the hyperparameters in this lesson, the hardware, and the serving of the result. A hosted service suits a team without training infrastructure whose task the provider's models cover; self-hosting suits a team whose weights, data, or schedule must stay under its own control.

## Model Quality Evaluation

Without thorough evaluation, it is impossible to determine whether fine-tuning helped. Four rules make the evaluation sound. Compare against the base model on the same tasks, so the gain is measured from a baseline. Score a held-out test set of data the model has never seen. Report several metrics, accuracy, format compliance, semantic similarity, latency, and cost, since a run can raise one and break another. And run regression tests on other tasks before and after, which shows whether the model has degraded on them.

The metrics depend on the output. Exact match accuracy counts fully correct answers and fits classification and extraction. Semantic similarity compares the meaning of answers with an embedding model when wording may vary. Format compliance checks valid JSON, required sections, and structure. BLEU and ROUGE count n-gram overlap in generated text. Human evaluation remains the gold standard, and an LLM judge, a stronger model that grades the answers, scales it once it has been checked against human labels (Module 11, LLM as Judge).

## Iteration, Monitoring, and Versioning

Fine-tuning rarely produces a production-quality result on the first attempt; plan for three to five iterations. The first establishes a baseline and reveals obvious problems. Error analysis then asks where the model makes mistakes and whether they form patterns. The fixes come from the data, adding examples for problematic scenarios, removing contradictions, and balancing categories, and from hyperparameter experiments, such as more epochs, another learning rate, or other target modules. A gradual rollout under an A/B test confirms the gain on live traffic.

In production, assess quality regularly on samples of real traffic, watch for drift in the input queries, track cost, since fine-tuning can change inference costs, collect user feedback, and keep the ability to revert quickly to the previous version. A model registry stores every version with its metadata, experiment tracking records each run's parameters and results, the training data is versioned with the model, and the three together make any version reproducible.

## Design Exercise: A Second LoRA Run

A team fine-tuned an 8B open-weight model with LoRA to label clause types in supplier contracts. The first run applied LoRA to the query and value projections only, at rank 16, with the learning rate from an older full fine-tuning recipe, and on the held-out set it scored no better than the base model with a careful prompt. The team proposes full fine-tuning next. Design the second LoRA run and its evaluation before anyone pays for full fine-tuning: which settings change, how the effect of each change is isolated, what the test set and the regression set contain, and which result would justify full fine-tuning or another variant.

A reviewer can tell the design works when the run applies LoRA to every layer, the MLP included, at a learning rate about ten times the full fine-tuning rate, when the comparison holds the data fixed, when the regression set shows what the run costs on other tasks, and when the evidence for full fine-tuning is written down in advance: a dataset larger than the adapter's capacity, or a batch size that LoRA tolerates poorly. The contrasting case is a run whose errors trace to contradictory labels in the training data, which no change of method fixes.

## Key Takeaways

LoRA and QLoRA make fine-tuning accessible. LoRA learns each update as the product of two rank-r matrices, so a 7B model that needs 100+ GB for full training fits on a 16GB GPU.

Configure LoRA before judging it: every layer including the MLP, a learning rate about 10 times the full fine-tuning rate, and moderate batch sizes. Set up that way, it matched full fine-tuning on small and medium datasets and, even at rank 1, under reinforcement learning, in one lab's experiments.

LoRA fell behind full fine-tuning when a dataset exceeded its capacity, and a higher rank did not remove its penalty at large batch sizes.

QLoRA stores the frozen base in 4 bits and trades memory for training time.

A hosted fine-tuning API is simple but limited, and its provider decides which models it tunes and how long the service runs. Keep the data, the evaluation set, and the recipe so the work can move.

Evaluate against the base model on a held-out test set, with several metrics and a regression set. Without them, it is impossible to determine whether fine-tuning works.

Plan for three to five iterations driven by error analysis, and keep monitoring quality, drift, and cost after deployment, with a rollback ready.

Version the model, its data, and its experiments together, so any version can be reproduced.
