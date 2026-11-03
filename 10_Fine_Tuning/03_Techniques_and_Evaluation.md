# Fine-Tuning Techniques and Model Evaluation

## Full Fine-Tuning vs Parameter-Efficient Methods

Historically, fine-tuning meant updating all model weights. For a model with billions of parameters, this required enormous computational resources.

**Parameter-Efficient Fine-Tuning (PEFT)** changed the situation. Instead of updating all weights, PEFT methods update only a small fraction of parameters: typically less than 1%. The remaining weights are "frozen." This dramatically reduces memory requirements and speeds up training.

A surprising fact: despite updating only a fraction of a percent of parameters, PEFT achieves quality very close to full fine-tuning on most tasks.

## LoRA: Low-Rank Adaptation

LoRA is the most popular PEFT method. Its idea is mathematically elegant and practically effective.

Instead of directly updating the weight matrix W of size 4096x4096, LoRA adds the product of two small matrices: ΔW = A x B, where A has size 4096xr, and B has size rx4096. The rank parameter r is typically chosen to be small: 8, 16, 32, or 64.

The number of parameters at rank 16 decreases from 16 million to 131 thousand, 128 times fewer.

In practice: fine-tuning a 7B model, which requires 100+ GB VRAM for full training, becomes feasible on a GPU with 16GB of memory.

## Choosing LoRA Hyperparameters

**Rank (r)** is the key parameter. A higher rank means greater capacity for adaptation. For simple tasks, r=8-16 is sufficient. For complex tasks, r=32-64 may be needed.

**Alpha** is a scaling factor. It is typically set equal to the rank or twice the rank.

**Target modules** determine which layers to adapt. Minimum: attention layers (query and value projections). Full adaptation: all attention and feed-forward layers.

**Dropout** helps against overfitting (0.05-0.1).

## QLoRA: Quantized Adaptation

QLoRA goes further in reducing memory requirements. The base model is stored in quantized format (4-bit), while LoRA adapters remain in full precision.

4-bit quantization reduces memory requirements for model storage by approximately 4-8x.

**NF4** is a specialized quantization format optimized for normally distributed neural network weights.

QLoRA enables fine-tuning 7B models on GPUs with 4-8GB of memory, and 65-70B models on a single 48GB GPU.

## DoRA and GaLore

**DoRA** decomposes weights into magnitude and direction, applying LoRA only to the directional component. In its paper, DoRA beat LoRA at the same rank on commonsense reasoning by 1.0 to 4.4 points of average accuracy across four LLaMA models (Liu et al., ICML 2024).

**GaLore** projects gradients into a low-rank subspace instead of weights. Enables training all parameters while cutting optimizer memory to near LoRA levels. Total memory stays above LoRA's and well below full fine-tuning.

### PEFT Comparison Table

Choosing a PEFT method trades memory, quality, and training speed. The figures below are rough planning ranges, as fractions of full fine-tuning's memory and quality, and they shift with model size, rank, and task.

| Method | Memory | Quality | Training Speed | Best For |
|-------|--------|---------|----------------|----------|
| Full FT | 100% | Baseline | Slow | Maximum quality |
| LoRA | 5-15% | 95-98% | Fast | General PEFT |
| QLoRA | 3-8% | 93-97% | Fast | Memory constrained |
| DoRA | 5-15% | 97-99% | Medium | Low-rank quality boost |
| GaLore | 20-40% | 98-100% | Medium | Full FT alternative |

## Hosted Fine-Tuning APIs

For production scenarios, managed services offer the simplest path: model providers have tuned their own hosted models without any infrastructure on the customer's side. Which models can be tuned changes with each model generation, and the service itself can end. OpenAI closed its fine-tuning platform to new organizations in May 2026 and set January 6, 2027 as the last day for new jobs. Keep the training data, the evaluation set, and the recipe, so the work can move to another provider or to an open-weight model.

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

The choice between managed and self-hosted depends on requirements. The OpenAI API is simple but limited. Self-hosted provides control but requires expertise.

Evaluation is critical. Without metrics and a test set, it is impossible to determine whether fine-tuning works.

Iterations are inevitable. Plan for 3-5 iterations to achieve production quality.

Monitoring does not end at deployment. A model in production requires constant attention.

Versioning and reproducibility are a necessity, not a luxury.
