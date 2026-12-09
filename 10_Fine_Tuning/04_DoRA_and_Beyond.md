# DoRA and Advanced PEFT Methods

LoRA is the default parameter-efficient method, and four later methods each changed one part of it. DoRA splits the weight update into magnitude and direction, and in its paper scored 3.7 points above LoRA on LLaMA-7B commonsense reasoning. GaLore trains every weight at a memory cost close to LoRA's by making the gradient low-rank in place of the update. QA-LoRA keeps a model quantized after its adapter is merged, and LongLoRA makes fine-tuning for long context affordable. Each is worth its extra cost only against a well-configured LoRA baseline, which Module 10, Techniques and Evaluation describes, and this lesson ends on how to choose among them.

## DoRA: Weight-Decomposed Low-Rank Adaptation

LoRA trains a low-rank update, W' = W + BA, which changes the magnitude and the direction of the weights together. The DoRA authors found that full fine-tuning changes direction more than magnitude, and LoRA does not separate the two. DoRA decomposes the weight matrix into a magnitude m and a directional component V / ||V||, and trains a magnitude update, m' = m + Δm, alongside a low-rank directional update, V' = V + BA. The final weights are W' = m' * (V + BA) / ||V + BA||. With the same number of parameters, DoRA can approximate full fine-tuning more closely.

Paper-reported results on the original LLaMA-7B show DoRA's advantage over standard LoRA at the same parameter budget. On the average of eight commonsense reasoning benchmarks, DoRA at rank 32 scored 3.7 points above LoRA at rank 32, and DoRA at rank 16, with half the trainable parameters, still scored 2.8 points above it (Liu et al., ICML 2024, arXiv 2402.09353, Table 1).

| Model | Method | Trainable parameters | Commonsense average |
|-------|--------|----------------------|---------------------|
| LLaMA-7B | LoRA (r=32) | 0.83% | 74.7 |
| LLaMA-7B | DoRA (r=16) | 0.43% | 77.5 |
| LLaMA-7B | DoRA (r=32) | 0.84% | 78.4 |

The table reports no full fine-tuning row for this model. Across four LLaMA models, DoRA's gain over LoRA at the same rank ran from 1.0 to 4.4 points of average accuracy, and absolute numbers on later model families will differ. DoRA fits when a configured LoRA leaves headroom, the task requires precise fine-tuning, and a slight increase in training compute is acceptable. Like LoRA, it merges into the base weights and adds no inference cost once merged.

## GaLore: Gradient Low-Rank Projection

LoRA constrains the weight update to low rank, and GaLore constrains the gradient instead while it trains all weights. Periodically, for example every 200 steps, it computes an SVD of the gradient and keeps the top-k singular vectors as a projection matrix; at each step it projects the gradient onto those principal directions and applies the low-rank result to every weight. The optimizer states live in the low-rank space, so memory comes out close to LoRA's at the same rank, and no added matrices remain after training, so there is nothing to merge and no inference overhead.

In the GaLore paper, fine-tuning RoBERTa-base on GLUE, GaLore came within 0.4 points of full fine-tuning with about a third of its memory, and matched LoRA's memory at the same rank (Zhao et al., ICML 2024, arXiv 2403.03507). An independent measurement on LLaMA2-7B found the same memory picture and a time cost: at rank 32 on GSM8k, GaLore used 15.42GB and took 3.48 hours, against 15.65GB and 0.53 hours for LoRA (GaLore+ preprint, Liao et al., arXiv 2412.19820, December 2024). On one 24GB GPU the two stayed within about 2GB of each other at ranks 32 to 256, and GaLore's periodic SVD accounted for more than 80% of its run time. QLoRA, which stores the frozen base in 4 bits, needs less memory than either.

| Method (RoBERTa-base, GLUE) | Memory | GLUE average |
|--------|--------|--------------|
| Full fine-tuning | 747MB | 86.28 |
| LoRA (rank 4) | 257MB | 85.61 |
| GaLore (rank 4) | 253MB | 85.89 |

The choice between LoRA and GaLore turns on deployment and training time:

| Criterion | LoRA | GaLore |
|-----------|------|--------|
| Inference | None once the adapter is merged; a small cost when served unmerged | No adapter to serve |
| Quality | Good | Slightly better |
| Simplicity | Simpler | More complex |
| Multi-task | Easy (swap adapters) | Separate models |
| Training time | Shorter | About 6.6 times LoRA's in the GaLore+ measurement above |

## QA-LoRA: Quantization-Aware LoRA

Merging a LoRA or QLoRA adapter returns the weights to 16-bit precision, and quantizing the merged model again loses accuracy, especially at low bit widths. QA-LoRA quantizes the base model group-wise into INT4, or into 3 or 2 bits, during fine-tuning, and constrains the adapter so that it merges into the quantized weights. The adapter's input is averaged within each quantization group, so its learned update folds into each group's zero factor and the merged model stays quantized (Xu et al., arXiv 2309.14717, 2023). In the paper, QA-LoRA beat QLoRA followed by post-training quantization and matched QLoRA left in 16-bit, which runs inference more slowly.

QA-LoRA therefore fits a deployment that must serve a quantized model with the adapter merged into it. Where the merged model can run in 16-bit, QLoRA is enough, and where adapters are served unmerged, the question does not arise.

## LongLoRA: Efficient Long Context

**Problem:** fine-tuning for long context (32K+) requires O(L^2) attention compute: at 8,192 tokens, self-attention costs 16 times what it costs at 2,048 (Chen et al., arXiv 2309.12307).

**Shift Short Attention (S2-Attn):**
1. The sequence is split into groups (of 2048 tokens each)
2. Half of the heads are applied to standard groups
3. The other half of the heads are applied to shifted groups (offset by group_size/2)
4. Attention is computed only within each group

Reduces complexity from O(L^2) to approximately O(L).

The Shift Short Attention technique enables fine-tuning on context lengths that would cause out-of-memory errors with full attention. In the paper, LongLoRA extended Llama 2 7B from a 4K to a 100K context, and Llama 2 70B to 32K, on a single machine with eight A100 GPUs (Chen et al., ICLR 2024, arXiv 2309.12307). Later model families shipped with longer native contexts, and S2-Attn still applies when a context has to go beyond the length a model was trained on.

## Comparing the Methods

Selecting a method means weighing memory savings, quality, training speed, and inference overhead. The figures below are rough planning ranges, as fractions of full fine-tuning's memory and quality, and they shift with model size, rank, and task; treat them as illustrative. Two measurements anchor the speed column: in Raschka's LoRA experiments QLoRA took 2.79 hours against LoRA's 1.85, and in the GaLore+ measurement GaLore took 3.48 hours against LoRA's 0.53.

| Method | Memory | Quality | Training speed | Inference | Best for | Published |
|--------|--------|---------|----------------|-----------|----------|-----------|
| Full FT | 100% | Baseline | Slow | No adapter | Maximum quality | |
| LoRA | 5-15% | 95-98% | Fast | None once merged | General PEFT, many adapters | 2021 |
| QLoRA | 3-8% | 93-97% | Medium | Dequantization cost on the 4-bit base | Memory constrained | 2023 |
| DoRA | 5-15% | 97-99% | Medium | None once merged | Low-rank quality boost | 2024 |
| GaLore | Near LoRA's at equal rank | 98-100% | Slow | No adapter | Updates to every weight | 2024 |
| LongLoRA | Medium | Good | Medium | None once merged | Context beyond the trained length | 2023 |

## Decision Framework

**Start with LoRA**: production-proven, broad support, straightforward hyperparameters. Configure it before comparing it with anything: apply it to every layer, the MLP included, and use a learning rate about 10 times the full fine-tuning rate, the settings under which it matched full fine-tuning in the study described in Module 10, Techniques and Evaluation. A gain reported over LoRA is only as strong as the LoRA it was measured against, so check that baseline's target modules and learning rate before trusting the gain.

**Upgrade to DoRA** if LoRA does not deliver the required quality. The paper's gains over LoRA were 1.0 to 4.4 points on commonsense reasoning, so measure the gain on your own task.

**GaLore** when updates to every weight matter more than training time: on GLUE it came within 0.4 points of full fine-tuning at LoRA's memory, and in the GaLore+ measurement it trained several times slower than LoRA.

**Combine methods** where the constraints combine: QLoRA with DoRA-style magnitude, LongLoRA with Flash Attention, or adaptive rank selection. Two 2023 papers show the rank and memory directions that research pursued. AdaLoRA spread its parameter budget across weight matrices by importance, pruning the singular values of less useful updates (Zhang et al., ICLR 2023, arXiv 2303.10512), and LoRA-FA froze the A matrix and trained only B, which cut activation memory (Zhang et al., arXiv 2308.03303, August 2023). Other directions of 2023 and 2024 were arithmetic for merging adapters, sparse adapters with even fewer parameters, and transfer of adapters between similar models.

## Design Exercise: One Base Model, Three Deployments

A platform team fine-tunes one 7B base model for three products. A support product serves 40 task-specific adapters from one pool of GPUs. An on-device summarizer must run in 4-bit on hardware with no room for a 16-bit copy. A contract reviewer must read documents of 60K tokens, far beyond the context length the base model was trained on. Choose a method for each product, name the configured LoRA baseline each choice must beat and the measurement that compares them, and state which result would change the choice.

A reviewer can tell the design works when the support product keeps unmerged LoRA or DoRA adapters, so they can be swapped per request, when the summarizer uses QA-LoRA or a measured alternative because its adapter must merge into quantized weights, when the reviewer's context extension uses LongLoRA's shifted attention and is tested at the full document length, and when every comparison runs against LoRA on every layer at the higher learning rate. The contrasting case is GaLore for the support product: it trains every weight and leaves no adapter to swap, so forty tasks would mean forty full models.

## Key Takeaways

DoRA separates weight updates into magnitude and direction, and scored 3.7 points above LoRA at the same rank on LLaMA-7B commonsense reasoning.

GaLore projects gradients into a low-rank subspace, full training of all parameters with memory efficiency comparable to LoRA, at several times LoRA's training time.

QA-LoRA fine-tunes against a group-wise INT4 base so that the merged model stays quantized, where a merged QLoRA model returns to 16-bit and loses accuracy when quantized again.

LongLoRA uses Shift Short Attention, efficient fine-tuning on long context (up to 100K tokens for Llama 2 7B in the paper).

A method's gain over LoRA is only as strong as the LoRA baseline. Applied to every layer with a learning rate about 10 times full fine-tuning's, LoRA matched full fine-tuning in one lab's experiments, so check the baseline's target modules and learning rate first.

Method selection is driven by trade-offs: multi-adapter serving (LoRA/DoRA), updates to every weight (GaLore), limited memory (QLoRA), a quantized merged model (QA-LoRA), long context (LongLoRA).
