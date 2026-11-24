# DoRA and Advanced PEFT Methods

LoRA reshaped fine-tuning, and methods published in 2023 and 2024 each changed one part of it:

- **DoRA:** +3.7 points over LoRA on LLaMA-7B commonsense reasoning (ICML 2024, paper-reported results)
- **GaLore:** full-parameter training with LoRA-level memory efficiency
- **QA-LoRA:** quantization-aware LoRA
- **LongLoRA:** efficient fine-tuning for long context

## DoRA: Weight-Decomposed Low-Rank Adaptation

### The Problem with LoRA

LoRA trains a low-rank update: W' = W + BA. It modifies magnitude and direction of weights simultaneously, which can be suboptimal.

The authors discovered that full fine-tuning changes direction, while magnitude changes less. LoRA does not separate these aspects.

### The Idea Behind DoRA

Decomposes the weight matrix into magnitude (m) and directional component (V / ||V||).

DoRA trains:
1. magnitude update: m' = m + Δm
2. directional update: V' = V + BA

Final weights: W' = m' * (V + BA) / ||V + BA||.

DoRA can better approximate full fine-tuning with the same number of parameters.

### Results

Paper-reported results on the original LLaMA-7B show DoRA's advantage over standard LoRA at the same parameter budget. On the average of eight commonsense reasoning benchmarks, DoRA at rank 32 scored 3.7 points above LoRA at rank 32, and DoRA at rank 16, with half the trainable parameters, still scored 2.8 points above it (Liu et al., ICML 2024, arXiv 2402.09353, Table 1).

| Model | Method | Trainable parameters | Commonsense average |
|-------|--------|----------------------|---------------------|
| LLaMA-7B | LoRA (r=32) | 0.83% | 74.7 |
| LLaMA-7B | DoRA (r=16) | 0.43% | 77.5 |
| LLaMA-7B | DoRA (r=32) | 0.84% | 78.4 |

The table reports no full fine-tuning row for this model. These results show the method's advantage; absolute numbers on later model families will differ.

**When to use:** there is headroom over LoRA, the task requires precise fine-tuning, you are willing to accept a slight increase in compute.

## GaLore: Gradient Low-Rank Projection

**Different approach:** LoRA constrains the weight update to low-rank, GaLore constrains the gradient to low-rank, but trains all weights.

**Algorithm:**
1. Periodically (every 200 steps) compute SVD decomposition of the gradient
2. Extract top-k singular vectors as the projection matrix
3. At each step, project the gradient onto principal directions
4. Apply the projected low-rank gradient to all weights

### Advantages of GaLore

1. Full-parameter training: all weights are updated
2. Memory: close to LoRA's at the same rank, because the optimizer states are low-rank
3. No inference overhead: no additional matrices

In the GaLore paper, fine-tuning RoBERTa-base on GLUE, GaLore came within 0.4 points of full fine-tuning with about a third of its memory, and matched LoRA's memory at the same rank (Zhao et al., ICML 2024, arXiv 2403.03507). An independent measurement on LLaMA2-7B found the same memory picture and a time cost: at rank 32 on GSM8k, GaLore used 15.42GB and took 3.48 hours, against 15.65GB and 0.53 hours for LoRA (GaLore+ preprint, Liao et al., arXiv 2412.19820, December 2024).

| Method (RoBERTa-base, GLUE) | Memory | GLUE average |
|--------|--------|--------------|
| Full fine-tuning | 747MB | 86.28 |
| LoRA (rank 4) | 257MB | 85.61 |
| GaLore (rank 4) | 253MB | 85.89 |

### When to Choose

The practical decision between LoRA and GaLore depends on deployment requirements and training time. The table below highlights the key trade-offs that drive this choice in production settings.

| Criterion | LoRA | GaLore |
|-----------|------|--------|
| Inference | None once the adapter is merged; a small cost when served unmerged | No adapter to serve |
| Quality | Good | Slightly better |
| Simplicity | Simpler | More complex |
| Multi-task | Easy (swap adapters) | Separate models |
| Training time | Shorter | About 6.6 times LoRA's in the GaLore+ measurement above |

## QA-LoRA: Quantization-Aware LoRA

**Problem:** merging a LoRA or QLoRA adapter returns the weights to 16-bit precision, and quantizing the merged model again loses accuracy, especially at low bit widths.

**Solution:** quantize the base model group-wise into INT4, or into 3 or 2 bits, during fine-tuning, and constrain the adapter so that it merges into the quantized weights. The adapter's input is averaged within each quantization group, so its learned update folds into each group's zero factor and the merged model stays quantized (Xu et al., arXiv 2309.14717, 2023). In the paper, QA-LoRA beat QLoRA followed by post-training quantization and matched QLoRA left in 16-bit, which runs inference more slowly.

## LongLoRA: Efficient Long Context

**Problem:** fine-tuning for long context (32K+) requires O(L^2) attention compute: at 8,192 tokens, self-attention costs 16 times what it costs at 2,048 (Chen et al., arXiv 2309.12307).

**Shift Short Attention (S2-Attn):**
1. The sequence is split into groups (of 2048 tokens each)
2. Half of the heads are applied to standard groups
3. The other half of the heads are applied to shifted groups (offset by group_size/2)
4. Attention is computed only within each group

Reduces complexity from O(L^2) to approximately O(L).

The Shift Short Attention technique enables fine-tuning on context lengths that would cause out-of-memory errors with full attention. In the paper, LongLoRA extended Llama 2 7B from a 4K to a 100K context, and Llama 2 70B to 32K, on a single machine with eight A100 GPUs (Chen et al., ICLR 2024, arXiv 2309.12307). Later model families shipped with longer native contexts, and S2-Attn still applies when a context has to go beyond the length a model was trained on.

## Comparison Table

With many PEFT methods available, selecting one means weighing memory savings, inference overhead, and how long a method has been in use. The table below consolidates these trade-offs across the methods in this lesson as a quick reference for architecture decisions.

| Method | Memory | Quality | Inference | Complexity | Published |
|--------|--------|---------|-----------|------------|----------|
| LoRA | Low | Good | None once merged | Simple | 2021 |
| DoRA | Low | Better | None once merged | Medium | 2024 |
| GaLore | Low | Close to LoRA | No adapter | Complex | 2024 |
| QLoRA | Very Low | Good | Dequantization cost on the 4-bit base | Medium | 2023 |
| LongLoRA | Medium | Good | None once merged | Medium | 2023 |

## Decision Framework

**Start with LoRA**: production-proven, broad support, straightforward hyperparameters. Configure it before comparing it with anything: apply it to every layer, the MLP included, and use a learning rate about 10 times the full fine-tuning rate, the settings under which it matched full fine-tuning in the study described in Module 10, Techniques and Evaluation. A gain reported over LoRA is only as strong as the LoRA it was measured against, so check that baseline's target modules and learning rate before trusting the gain.

**Upgrade to DoRA** if LoRA does not deliver the required quality. The paper's gains over LoRA were 1.0 to 4.4 points on commonsense reasoning, so measure the gain on your own task.

**GaLore** when updates to every weight matter more than training time: on GLUE it came within 0.4 points of full fine-tuning at LoRA's memory, and in the GaLore+ measurement it trained several times slower than LoRA.

**Combine methods:** QLoRA with DoRA-style magnitude, LongLoRA with Flash Attention, Adaptive rank selection.

## What Comes Next

**Directions research pursued in 2023 and 2024:**
- Merging adapters: arithmetic for combining LoRAs
- Sparse adapters: even fewer parameters
- Automatic rank selection: adaptive rank during training
- Cross-model transfer: LoRA adapters between similar models

Two 2023 papers show the rank and memory directions. AdaLoRA spread its parameter budget across weight matrices by importance, pruning the singular values of less useful updates (Zhang et al., ICLR 2023, arXiv 2303.10512), and LoRA-FA froze the A matrix and trained only B, which cut activation memory (Zhang et al., arXiv 2308.03303, August 2023).

## Key Takeaways

DoRA separates weight updates into magnitude and direction, and scored 3.7 points above LoRA at the same rank on LLaMA-7B commonsense reasoning.

GaLore projects gradients into a low-rank subspace, full training of all parameters with memory efficiency comparable to LoRA.

QA-LoRA fine-tunes against a group-wise INT4 base so that the merged model stays quantized, where a merged QLoRA model returns to 16-bit and loses accuracy when quantized again.

LongLoRA uses Shift Short Attention, efficient fine-tuning on long context (up to 100K tokens for Llama 2 7B in the paper).

LoRA is the usual starting point; DoRA for improved quality; GaLore for updates to every weight at LoRA's memory and a longer training time.

A method's gain over LoRA is only as strong as the LoRA baseline. Applied to every layer with a learning rate about 10 times full fine-tuning's, LoRA matched full fine-tuning in one lab's experiments, so check the baseline's target modules and learning rate first.

Method selection is driven by trade-offs: multi-adapter serving (LoRA/DoRA), updates to every weight (GaLore), limited memory (QLoRA), long context (LongLoRA).
