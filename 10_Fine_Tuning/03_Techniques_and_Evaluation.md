# Fine-Tuning Techniques and Model Evaluation

## Full Fine-Tuning vs Parameter-Efficient Methods

Historically, fine-tuning meant updating all model weights. For a model with billions of parameters, this required enormous computational resources.

**Parameter-Efficient Fine-Tuning (PEFT)** changed the situation. Instead of updating all weights, PEFT methods update only a small fraction of parameters: typically less than 1%. The remaining weights are "frozen." This dramatically reduces memory requirements and speeds up training.

A surprising fact: despite updating only a fraction of a percent of parameters, PEFT achieves quality very close to full fine-tuning on most tasks.

## LoRA: Low-Rank Adaptation

LoRA (Hu et al., ICLR 2022, arXiv 2106.09685) is the method that QLoRA, DoRA, and the other variants in this module build on. Its idea is mathematically elegant and practically effective.

Instead of directly updating the weight matrix W of size 4096x4096, LoRA adds the product of two small matrices: ΔW = A x B, where A has size 4096xr, and B has size rx4096. The rank parameter r is typically chosen to be small: 8, 16, 32, or 64.

The number of parameters at rank 16 decreases from 16 million to 131 thousand, 128 times fewer.

In practice: fine-tuning a 7B model, which requires 100+ GB VRAM for full training, becomes feasible on a GPU with 16GB of memory.

## Choosing LoRA Hyperparameters

**Rank (r)** is the key parameter. A higher rank means greater capacity for adaptation. For simple tasks, r=8-16 is sufficient. For complex tasks, r=32-64 may be needed. Reinforcement learning needs far less: in Thinking Machines Lab's experiments, LoRA matched full fine-tuning under policy-gradient training even at rank 1, because an RL episode passes on about one number, its advantage, where a supervised example passes on information in proportion to its tokens ("LoRA Without Regret", Schulman and Thinking Machines Lab, September 29, 2025; vendor-run).

**Alpha** is a scaling factor. It is typically set equal to the rank or twice the rank.

**Target modules** determine which layers to adapt. Apply LoRA to all layers, the MLP or mixture-of-experts layers included. In the same experiments, attention-only LoRA did worse than MLP-only LoRA even with matched trainable parameters: on an 8B Llama model, attention-only at rank 256 trailed MLP-only at rank 128, at about 0.25B and 0.24B parameters, and adding attention to the MLP layers brought no further gain. The original LoRA paper adapted only attention weights, in most experiments the query and value projections, and early recipes often copied that choice.

**Learning rate** does not carry over from full fine-tuning. The optimal LoRA learning rate was consistently about 10 times the full fine-tuning rate, with a fitted multiplier of 9.8, and about 15 times for runs shorter than about 100 steps, so a rate copied from a full fine-tuning recipe is likely too low for the adapter.

**Limits** showed up in two places. LoRA fell behind full fine-tuning once a dataset exceeded its capacity, and it tolerated large batch sizes less well, a penalty that a higher rank did not remove. On small and medium instruction and reasoning datasets it matched full fine-tuning.

**Dropout** helps against overfitting (0.05-0.1).

## QLoRA: Quantized Adaptation

QLoRA goes further in reducing memory requirements. The base model is stored in quantized format (4-bit), while LoRA adapters remain in full precision.

4-bit quantization reduces memory requirements for model storage by approximately 4-8x.

**NF4** is a specialized quantization format optimized for normally distributed neural network weights.

In its paper, QLoRA fine-tuned a 65B model on a single 48GB GPU (Dettmers et al., NeurIPS 2023, arXiv 2305.14314). For a 7B model the 4-bit weights alone take about 4GB, and activations, adapters, and optimizer state come on top, so the total depends on sequence length and batch size.

## DoRA and GaLore

**DoRA** decomposes weights into magnitude and direction, applying LoRA only to the directional component. In its paper, DoRA beat LoRA at the same rank on commonsense reasoning by 1.0 to 4.4 points of average accuracy across four LLaMA models (Liu et al., ICML 2024).

**GaLore** projects gradients into a low-rank subspace instead of weights. It trains all parameters while keeping the optimizer states low-rank, and at the same rank its memory comes out close to LoRA's. Fine-tuning LLaMA2-7B on one 24GB GPU, the two stayed within about 2GB of each other at ranks 32 to 256, and GaLore took about six times as long, with its periodic SVD accounting for more than 80% of the run time (GaLore+ preprint, Liao et al., arXiv 2412.19820, December 2024). QLoRA, which stores the frozen base in 4 bits, needs less memory than either.

### PEFT Comparison Table

Choosing a PEFT method trades memory, quality, and training speed. The figures below are rough planning ranges, as fractions of full fine-tuning's memory and quality, and they shift with model size, rank, and task; treat them as illustrative. Two measurements anchor the speed column. In Raschka's LoRA experiments, QLoRA used 14.18GB against 21.33GB for LoRA and took 2.79 hours against 1.85 ("Practical Tips for Finetuning LLMs Using LoRA", Ahead of AI, November 19, 2023), and GaLore's timing is in the paragraph above.

| Method | Memory | Quality | Training Speed | Best For |
|-------|--------|---------|----------------|----------|
| Full FT | 100% | Baseline | Slow | Maximum quality |
| LoRA | 5-15% | 95-98% | Fast | General PEFT |
| QLoRA | 3-8% | 93-97% | Medium | Memory constrained |
| DoRA | 5-15% | 97-99% | Medium | Low-rank quality boost |
| GaLore | Near LoRA's at equal rank | 98-100% | Slow | Full FT alternative |

## Hosted Fine-Tuning APIs

For production scenarios, managed services offer the simplest path: customers tune a provider's hosted model without running any infrastructure of their own. Which models can be tuned changes with each model generation, and the service itself can end. OpenAI closed its fine-tuning platform to new organizations in May 2026 and announced that it would stop accepting new training jobs. Keep the training data, the evaluation set, and the recipe, so the work can move to another provider or to an open-weight model.

Process: prepare data in JSONL, then upload file via API, then create fine-tuning job, then monitor, then obtain model ID.

**Hyperparameters:** number of epochs (typically 2-4), batch size, learning rate multiplier.

**Cost:** training cost + inference cost.

## Model Quality Evaluation

Without thorough evaluation, it is impossible to determine whether fine-tuning helped.

**Baseline comparison**: comparing against the base model on the same tasks.

**Held-out test set**: data the model has never seen.

**Multiple metrics**: accuracy, format compliance, semantic similarity, latency, cost.

**Regression testing**: verifying that the model has not degraded on other tasks.

## Types of Metrics

**Exact match accuracy**: the proportion of fully correct answers.

**Semantic similarity**: embedding models for comparing the meaning of answers.

**Format compliance**: valid JSON, required sections, structure.

**BLEU, ROUGE**: n-gram metrics for generation.

**Human evaluation**: the gold standard.

**LLM-as-judge**: using a stronger model to evaluate answers (Module 11, LLM as Judge).

## Iterative Improvement Process

Fine-tuning rarely produces a perfect result on the first attempt.

**First iteration** establishes a baseline and reveals obvious problems.

**Error analysis**: where does the model make mistakes? Are there patterns?

**Data improvement**: adding examples for problematic scenarios, removing contradictions, balancing.

**Hyperparameter experiments**: more epochs, different learning rate, different target modules.

**A/B testing**: gradual rollout with monitoring.

## Production Monitoring

**Quality metrics tracking**: regular quality assessment on samples of production traffic.

**Drift detection**: have the input queries changed?

**Cost monitoring**: fine-tuning can change inference costs.

**Feedback collection**: gathering user feedback.

**Rollback capability**: the ability to quickly revert to a previous version.

## Model Versioning and Management

**Model registry**: centralized storage of all versions with metadata.

**Experiment tracking**: recording all experiments with parameters and results.

**Data versioning**: versioning of training data.

**Reproducibility**: the ability to reproduce any model version.

## Key Takeaways

LoRA and QLoRA make fine-tuning accessible. Instead of specialized hardware, a consumer GPU is sufficient.

Configure LoRA before judging it: every layer including the MLP, a learning rate about 10 times the full fine-tuning rate, and moderate batch sizes. Set up that way, it matched full fine-tuning on small and medium datasets and, even at rank 1, under reinforcement learning, in one lab's experiments.

The choice between managed and self-hosted depends on requirements. A hosted fine-tuning API is simple but limited, and its provider decides which models it tunes and how long the service runs. Self-hosted provides control but requires expertise.

Evaluation is critical. Without metrics and a test set, it is impossible to determine whether fine-tuning works.

Iterations are inevitable. Plan for 3-5 iterations to achieve production quality.

Monitoring does not end at deployment. A model in production requires constant attention.

Versioning and reproducibility are a necessity, not a luxury.
