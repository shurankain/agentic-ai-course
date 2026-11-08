# Implementing Key Components from Scratch

In interviews at OpenAI, Anthropic, and DeepMind, you may be asked to implement key components from scratch: attention, tokenizer, embeddings. This tests conceptual understanding and the ability to translate theory into working code.

---

## Self-Attention: Concept and Math

### Scaled Dot-Product Attention Formula

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

Each token in the sequence receives three vectors:

**Query (Q)**: "what am I looking for?" Describes what information the given token wants to obtain from others.

**Key (K)**: "what can I offer?" Describes what information the token can provide to others.

**Value (V)**: "what information do I transmit?" The actual content to be transferred.

### Why Divide by √d_k?

Without scaling, at large dimensionality d_k, the dot products Q·K become very large. This causes softmax to "saturate": nearly all probability concentrates on a single token, and gradients approach zero. Dividing by √d_k normalizes the variance.

### Multi-Head Attention

Instead of a single large attention, we run multiple parallel "heads." Each head operates in its own subspace and can focus on different aspects: syntactic relationships, semantics, positional relations. The results are concatenated and projected back.

Formula: MultiHead(Q, K, V) = Concat(head₁,..., headₕ)Wᴼ

### Causal Mask for Decoder

Autoregressive models (GPT) must not "peek" at future tokens during generation. The causal mask is a lower-triangular matrix where position i can only see positions ≤ i. It is implemented by masking attention scores with -∞ before softmax.

### Computing Attention Step by Step

An implementation runs four steps. It computes the scores as Q times the transpose of K, divided by the square root of d_k. Where a mask applies, it sets the masked scores to a large negative number, such as -1e9, so that softmax gives them zero weight. It subtracts each row's maximum before exponentiating, which leaves softmax unchanged and prevents overflow. Then it multiplies the weights by V. Multi-head attention runs these steps once per head with that head's W_q, W_k, and W_v, concatenates the results, and applies W_o. Module 21, Coding Exercises has a NumPy version to check your own against.

---

## Positional Encoding

A Transformer without positional encoding cannot distinguish token order, "the cat ate the mouse" and "the mouse ate the cat" look identical.

### Sinusoidal Encoding (Original Transformer)

```text
PE(pos, 2i)   = sin(pos / 10000^(2i/d))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d))
```

Advantages: fixed, requires no training, can theoretically extrapolate to lengths beyond those seen during training.

### Rotary Position Embedding (RoPE)

A modern approach used in LLaMA and GPT-NeoX. Instead of adding position to embeddings, RoPE "rotates" Q and K vectors in complex space. This encodes relative positions directly into attention scores and works well with KV-cache.

---

## Tokenizer: Byte Pair Encoding

BPE is the foundation of tokenizers in GPT, LLaMA, and Claude.

### Training Algorithm

1. Start with a vocabulary of individual characters
2. Count the frequency of all adjacent token pairs in the corpus
3. Merge the most frequent pair into a new token
4. Repeat until the desired vocabulary size is reached

### Tokenization Algorithm

For new text, apply the learned merges in the order they were learned. This guarantees determinism: the same text is always tokenized identically.

### Details

- The end-of-word marker (</w>) distinguishes "the" in the middle versus end of a word
- Rare words are split into subwords
- Vocab size is a hyperparameter (32K in Llama 2, about 128K in Llama 3, 262K in Gemma 3)

---

## Layer Normalization

### LayerNorm vs BatchNorm

BatchNorm normalizes along the batch dimension. During training it depends on batch statistics, which are noisy with small batches and mix in padded positions of variable-length sequences. At inference it uses running averages collected in training, so it works at batch size 1 (Ioffe and Szegedy, arXiv 1502.03167, 2015). LayerNorm normalizes along the feature dimension. It works with batch_size=1 and is more stable for sequence data.

### RMSNorm

A simplified version of LayerNorm, used in LLaMA. It removes mean subtraction, retaining only division by RMS (root mean square). Zhang and Sennrich reported comparable quality with 7% to 64% lower running time than LayerNorm, depending on the model (NeurIPS 2019).

---

## Feed-Forward Network

The FFN processes each position independently. It is the model's "memory": factual knowledge is stored in the FFN weights.

### Architecture

Standard: FFN(x) = GELU(xW₁)W₂

The intermediate layer size is typically 4x d_model. For a model with d_model=4096, that is 16384 neurons.

### SwiGLU

A modern alternative used in LLaMA and PaLM: SwiGLU(x) = (Swish(xW₁) ⊙ xW₃)W₂, where Swish(z) is z times σ(z), also called SiLU (Shazeer, "GLU Variants Improve Transformer", arXiv 2002.05202, 2020). Gating with a plain sigmoid, σ(xW₁) ⊙ xW₃, is the original GLU.

Uses three matrices instead of two, but yields better quality.

---

## Transformer Block

The full block combines all components with residual connections.

### Pre-LN vs Post-LN

**Post-LN (original)**: x, then Attention, then Add, then Norm, then FFN, then Add, then Norm

**Pre-LN (GPT-2+)**: x, then Norm, then Attention, then Add, then Norm, then FFN, then Add

Pre-LN is more stable when training deep networks and does not require learning rate warmup.

### Residual Connections

Allow gradients to flow directly through layers; critical for training deep networks. Each layer adds to the input rather than replacing it.

---

## Gradient Checkpointing

When training deep networks, activations of each layer are stored in memory for the backward pass. This requires O(n x d x L) memory, where L is the number of layers. For a 70B model, this amounts to terabytes.

### Checkpointing Concept

Instead of storing all activations, a selective saving strategy is used. Only every k-th layer's activations are saved (checkpoints), and intermediate activations are recomputed on the fly during the backward pass. This is a classic trade-off: less memory in exchange for more computation.

### Trade-off Math

Without checkpointing, O(L) memory is used for activations, and 1x forward + 1x backward pass is performed (about 3x forward in computation, since the backward pass costs about twice the forward).

With checkpointing every √L layers, memory is reduced to O(√L) for checkpoints plus O(√L) for recomputation. Compute increases by about one extra forward pass, because each segment between checkpoints is recomputed once during the backward pass. With the backward pass costing about twice the forward, that is roughly +33% of total training compute.

### Practical Strategies

The table below compares four gradient checkpointing strategies along the memory-compute trade-off spectrum. In practice, the "every sqrt(L) layers" option offers the best balance for most training scenarios, while selective checkpointing (targeting only attention layers) provides a fine-grained alternative.

| Strategy | Memory | Compute overhead | When to use |
|-----------|--------|------------------|-------------------|
| No checkpoint | O(L) | 0% | Memory is sufficient |
| Every layer | O(L) layer inputs, no intermediate activations | about +33% | Simplest to implement |
| Every √L layers | O(√L) | +33% | Balance |
| Selective | Variable | Variable | Checkpoint only attention |

In PyTorch, this is implemented via torch.utils.checkpoint.checkpoint(module, x), which automatically recomputes activations as needed.

---

## Mixed Precision Training

Using lower-precision formats (FP16/BF16) for speedup and memory savings.

### Number Formats

Several formats exist with different bit distributions among sign, exponent, and mantissa:

**FP32 (float32)**: standard precision: 1 sign bit, 8 exponent bits, 23 mantissa bits. Range ±3.4x10³⁸, precision 7 significant digits.

**FP16 (float16)**: half precision: 1 sign bit, 5 exponent bits, 10 mantissa bits. Limited range ±65504, precision 3-4 digits. Supported by Tensor Cores.

**BF16 (bfloat16)**: brain float: 1 sign bit, 8 exponent bits (same as FP32!), 7 mantissa bits. Range same as FP32 (±3.4x10³⁸), but lower precision at 2-3 digits. Available on A100+ and TPU.

**TF32 (tensor float)**: 1 sign bit, 8 exponent bits, 10 mantissa bits. Ampere and later GPUs can use it to accelerate float32 matmuls, and framework defaults differ: PyTorch has left it off for matmuls by default since version 1.12 while still using it for cuDNN convolutions.

### Why BF16 > FP16 for LLM

FP16 has limited dynamic range (maximum around 65K). During LLM training, gradients can be very small (underflow) while activations can be large (overflow). BF16 solves this: same range as FP32, just less precision. This is ideal for deep learning, where a wide range of values matters more than absolute precision.

### Loss Scaling for FP16

When working with FP16, small gradients can underflow. The solution is to scale the loss before the backward pass by multiplying it by a coefficient (e.g., 1024 or 2048), then dividing the gradients back before the optimizer step. Mixed-precision libraries, PyTorch's among them, provide a gradient scaler that manages this process automatically: it scales the loss, checks gradients for inf/nan, and dynamically adjusts the scaling coefficient.

### Where to Keep Which Precision

The optimal strategy: model weights are stored in FP32 (master copy) and converted to BF16 for computation. Activations are kept in BF16 for the forward and backward pass. Gradients are computed in BF16 but accumulated in FP32 for accuracy. Optimizer states (AdamW momentum and variance) are usually kept in FP32 for stable convergence, though DeepSeek-V3 tracked both moments in BF16 without observable degradation (DeepSeek-AI, arXiv 2412.19437, 2024).

---

## Flash Attention and IO-Awareness

Flash Attention (Dao et al., 2022) is an optimization that changes the attention implementation to minimize memory bandwidth.

### The Problem with Standard Implementation

The naive attention implementation makes three passes over slow HBM (High Bandwidth Memory): first writing the attention score matrix S = Q @ K.T of size O(n²), then reading S and writing probabilities P = softmax(S), and finally reading P to compute the output O = P @ V (Algorithm 0 in Dao et al., arXiv 2205.14135). That is four O(n²) transfers, writing and reading S and P, and they become the bottleneck.

### Flash Attention: Tiling Approach

The key idea is to avoid materializing the entire nxn attention score matrix in slow memory. Instead, we work with blocks (tiles) that fit in fast on-chip GPU SRAM. Q, K, V data is stored in slow HBM, but for computation we load only small blocks Q_block, K_block, V_block into SRAM, compute attention locally, and write the result back. This drastically reduces memory transfers.

### Online Softmax Math

The key mathematical trick is computing softmax incrementally without the full matrix. The algorithm maintains running statistics: m (current maximum) and l (sum of exponents). When processing each new block, m is updated, previous sums are corrected via exp(old_m - new_m), and new contributions are accumulated. This allows processing the matrix in parts while producing exactly the same result as full softmax.

The algorithm splits Q, K, V into blocks (typically 64-128 tokens). For each query block, it iterates over all key/value blocks, computes local attention scores, updates the running max and sum, and accumulates the weighted output. At the end, it normalizes by the accumulated sum.

### Practical Impact

The following table quantifies the concrete gains from Flash Attention over the standard implementation. The reduction from quadratic to linear memory is the headline improvement, and the 2-4x speedup the FlashAttention authors measured against optimized baselines on A100 GPUs is what made long-context training practical.

| Metric | Standard | Flash Attention |
|---------|----------|-----------------|
| Memory | O(n²) | O(n) |
| Speed (A100, authors' benchmarks) | baseline | 2-4x faster |
| GPT-2 small, longer context | Megatron-LM at 1K context | 4K context, trained faster, 0.7 lower perplexity |
| Path-X (16K) and Path-256 (64K) | No Transformer above chance | First above-chance results, 61.4% and 63.1% |

Flash Attention reduces memory usage from quadratic to linear. The authors measured 2-4x speedups on A100, including 3x for GPT-2 training at sequence length 1K (Dao et al., NeurIPS 2022). Longer context became affordable as a result: GPT-2 small trained at 4K context faster than Megatron-LM trained it at 1K, and Transformers scored above chance on the 16K- and 64K-token path-finding tasks for the first time.

### Flash Attention 2 and 3

**FA2**: further optimization of thread parallelism and register usage, about 2x faster than FA1 and reaching 50-73% of the A100's theoretical peak in the author's benchmarks (Dao, ICLR 2024).

**FA3**: adds asynchronous operations, FP8 support, and improved work distribution across warps. On H100 in FP16 it ran 1.5-2.0x faster than FA2, up to 740 TFLOPs/s or 75% of peak (Shah et al., NeurIPS 2024).

---

## Text Generation

### Autoregressive Generation

The model generates one token per step. At each step:
1. Feed all previous tokens
2. Obtain logits for the next token
3. Sample from the distribution
4. Append to the sequence

### Temperature

Divides logits before softmax. T=1: original distribution. T<1: more deterministic. T>1: more random.

### Top-p (Nucleus) Sampling

Select the smallest set of tokens whose cumulative probability is at least p, then sample only from them. This adaptively cuts off unlikely tokens. In practice, divide the logits by the temperature, apply softmax, sort the probabilities in descending order, keep tokens until the running sum reaches p, renormalize the kept probabilities, and sample. Generation repeats until the model emits an end-of-sequence token or reaches the token limit.

---

## Interview Tips

### Typical Questions

1. **"Implement attention from scratch"**
   - Start with the formula QK^T/√d_k
   - Explain each step (scaling, softmax, weighted sum)
   - Mention numerical stability (subtracting max before softmax)

2. **"What is the complexity of attention?"**
   - O(n² · d) time: n² scores, each a dot product of length d
   - O(n²) memory for the score matrix when it is stored in full; Flash Attention computes it in tiles and needs only O(n)
   - Where n is the sequence length, d is the dimensionality
   - This is the bottleneck for long contexts

3. **"How does multi-head attention work?"**
   - Parallel attention heads in different subspaces
   - Allows the model to focus on different aspects
   - Concat + linear projection at the end

4. **"Explain positional encoding"**
   - LLMs have no notion of position by default
   - Sinusoidal: fixed; hoped to extrapolate, extrapolates poorly in practice
   - RoPE: relative positions, works with KV-cache

### Red Flags in Interviews

- Not understanding why √d_k scaling is needed
- Ignoring numerical stability
- Confusing encoder and decoder attention
- Inability to explain complexity

---

## Key Takeaways

1. **Attention is weighted aggregation** via Q, K, V projections. Scaling by √d_k prevents softmax saturation.

2. **Multi-head** allows the model to examine data from multiple perspectives in parallel.

3. **Causal mask** ensures the autoregressive property, each token sees only preceding ones.

4. **Positional encoding** adds order information. RoPE is the modern standard.

5. **BPE tokenizer** balances between character-level and word-level approaches and is trained on data.

6. **RMSNorm** is simpler and faster than LayerNorm, used in modern models.

7. **Pre-LN architecture** is more stable than Post-LN for deep networks.

8. **Residual connections** are critical, without them, deep networks fail to train.
