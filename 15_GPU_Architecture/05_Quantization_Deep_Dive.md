# Quantization: Model Compression Without Quality Loss

## Why Quantization Is Critical

LLMs are large. A 70B model needs 140 GB of memory for its weights in FP16 alone, open models have reached hundreds of billions of parameters (DeepSeek-V3 has 671B in total), and closed labs stopped publishing parameter counts when OpenAI's GPT-4 technical report withheld its size in 2023. Running such models on commodity hardware would seem impossible, if not for quantization.

Quantization is a technique for reducing the precision of number representation: instead of 16 or 32 bits per parameter, we use 8, 4, or even 2 bits. Mathematically, this means information loss. In practice: with the right approach, the model preserves quality while its weights take 2-8x less memory, by bit width, and it often runs faster.

The paradox of quantization is that neural networks are redundant. Most weights do not need high precision, only relative proportions and general patterns matter. Quantization exploits this redundancy, preserving the essence of the model while discarding precision noise.

---

## Fundamental Concepts

### What Is Quantization

Quantization maps a continuous set of values (floating point) to a discrete one (fixed point with a limited number of levels).

For K-bit quantization, we have 2^K possible values. At K=8, that is 256 levels; at K=4, only 16 levels; at K=2, just 4 levels.

The simplest linear quantization: x_q = clamp(round(x / s) + z, q_min, q_max), where x is the original value in FP32/FP16, x_q is the quantized integer value, s (scale) is the scaling factor, z (zero point) is the integer that the real value 0 maps to, and q_min and q_max bound the K-bit integer range.

Dequantization: x_dq = s * (x_q - z), the affine scheme of Jacob et al. ("Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference", arXiv 1712.05877, 2017)

Scale and zero point are chosen to minimize the quantization error on calibration data.

### Symmetric vs Asymmetric

**Symmetric quantization** (z = 0):
- Range is symmetric around zero: [-α, α]
- Scale: s = α / (2^(K-1) - 1)
- Simpler to implement, faster at inference
- Inefficient for asymmetric distributions (e.g., ReLU outputs)

**Asymmetric quantization** (z != 0):
- Range [β_min, β_max]
- Scale: s = (β_max - β_min) / (2^K - 1)
- Zero point: z = round(-β_min / s)
- Better coverage of the actual data range
- Additional computation due to zero point

For LLM weights, symmetric is typically used (distribution is close to symmetric); for activations, asymmetric.

### Per-tensor vs Per-channel vs Per-group

**Per-tensor quantization**: one scale/zero point for the entire tensor
- Minimal overhead
- Coarse approximation, worse quality

**Per-channel quantization**: separate scale for each output channel
- For weight matrix [out_features, in_features]: one scale per row
- Better quality, moderate overhead
- Standard for CNNs

**Per-group quantization**: divide the tensor into groups, one scale per group
- Group is typically 64-128 elements
- Balance between per-tensor and per-element
- Foundation of modern LLM-optimized methods

The finer the granularity, the better the quality, but the greater the overhead for storing scales.

---

## Weight Quantization vs Activation Quantization

### Weight-only quantization (W8A16, W4A16)

In weight-only quantization, weights are stored at low precision but dequantized to FP16/FP32 before computation. Activations remain at full precision.

Advantages:
- Memory savings: weights account for the bulk of model size
- Simplicity: no activation calibration needed
- Quality: activations do not lose precision

Disadvantages:
- Dequantization overhead: every forward pass requires unpacking weights
- Limited speedup: computation is still in FP16

Weight-only quantization is the standard for LLM deployment, where memory bandwidth is the bottleneck.

### Full quantization (W8A8, W4A4)

Both weights AND activations are quantized. Computation occurs in integer arithmetic (INT8 matmul).

Advantages:
- Maximum speedup: INT8 compute is faster than FP16
- Less bandwidth: both weights and activations at low precision

Challenges:
- Activation calibration: representative data is needed
- Outliers in activations: individual large values corrupt the scale
- Quality degradation: activations are more sensitive to quantization

For LLMs, full quantization is harder due to outliers in activations (SmoothQuant addresses this problem).

---

## GPTQ: Intelligent Weight Quantization

### The Optimal Quantization Problem

Naive quantization (rounding each weight independently) yields poor results at low bitwidth. Errors accumulate, degrading quality.

Key insight: quantization errors can be compensated by adjusting weights that have not yet been quantized.

### Optimal Brain Quantization (OBQ)

OBQ: the predecessor to GPTQ: quantizes weights sequentially, compensating for error:

1. Quantize weight w_i
2. Quantization error: δ = w_i - Q(w_i)
3. Distribute the error to remaining weights: w_j -= δ * (H^(-1))_{ij} / (H^(-1))_{ii}
4. Repeat for the next weight

Where H is the Hessian of the loss function. Intuition: adjust weights to minimize the increase in loss from quantization.

Problem with OBQ: O(n^3) complexity, impractical for large layers.

### GPTQ Algorithm

GPTQ makes OBQ practical for LLMs:
- Block processing: quantize 128 columns at a time rather than one weight at a time
- Lazy batch updates: accumulate updates, apply efficiently
- Cholesky decomposition: efficient update of H^(-1)

GPTQ algorithm: for each block of columns B and each column i in B, quantize the weight, compute the error, distribute the error to remaining columns using the Hessian inverse, apply lazy updates to remaining columns. Output: quantized weights Q, scales, zero points.

GPTQ quantized OPT-175B and BLOOM-176B to 3 or 4 bits in about four GPU-hours on a single A100, with negligible accuracy loss against the 16-bit baseline (Frantar et al., ICLR 2023, arXiv 2210.17323).

### Hessian Computation

For a linear layer y = Wx, the error L = ||y - y_q||^2

Hessian: H = 2X^T X, where X is the matrix of input activations.

In practice: collect activations on a small calibration dataset (typically 128-512 samples), compute X^T X.

---

## AWQ: Activation-aware Weight Quantization

### The Idea: Not All Weights Are Equal

AWQ observation: a small fraction of weights (0.1% to 1% in the AWQ paper's experiments) is critical for model quality. These "salient" weights correspond to channels with large activations.

Instead of uniform quantization, AWQ:
1. Identifies salient channels by activation magnitude
2. Applies per-channel scaling, increasing precision for salient channels
3. Quantizes with scaling taken into account

### AWQ Mathematics

For weight matrix W and input X:
- Find the importance of each input channel: importance_i = ||X[:, i]||
- Compute scaling factors: s_i = importance_i^α, with α found per layer by a grid search over [0, 1] (20 points in the AWQ paper)
- Scale: W' = W * diag(s), X' = X * diag(1/s)
- Quantize W' (now salient weights have larger magnitude)

After quantization: Q(W') * X' is approximately W * X, because diag(s) and diag(1/s) cancel. The 1/s factor is usually fused into the preceding operator, so it adds no inference cost (Lin et al., "AWQ", MLSys 2024, arXiv 2306.00978).

Scaling does not change the result (mathematically), but improves quantization quality by protecting important weights.

### AWQ vs GPTQ

Comparison aspects:
- Approach: GPTQ: optimal error compensation, AWQ: protection of important weights
- Calibration: GPTQ requires the Hessian, AWQ requires only activation statistics
- Quantization speed: GPTQ: slower (minutes at 7B, hours at 175B), AWQ: faster (minutes)
- Quality @ 4-bit: roughly equal
- Inference speed: similar, set by the kernels the serving engine provides for each format

The practical choice is often determined by tooling: which formats your serving engine loads, and whether the quantization tool is still maintained. The AutoGPTQ and AutoAWQ projects were archived in April and May 2025, so check a tool's maintenance status before building on it. Both methods deliver comparable quality.

---

## Quantized Model Formats

### GGUF (formerly GGML)

GGUF is the model format of llama.cpp, which runs on CPUs, Apple silicon, and discrete GPUs, and can split a model between CPU and GPU when it exceeds GPU memory:

**Features:**
- Mixed quantization: different layers with different bitwidths
- Support for Q2, Q3, Q4, Q5, Q6, Q8 (and their variants _K, _0, _1)
- Metadata in the file (model architecture, tokenizer)
- Efficient loading and memory-mapping

**Naming convention:**
- Q4_0: 4-bit, one scale per block of 32 weights
- Q4_K_M: 4-bit k-quant, which groups blocks of 32 weights into super-blocks of 256 with their own quantized scales. M, the medium mix, keeps some sensitive tensors at 6 bits
- Q4_K_S: the small mix of the same k-quant, which raises fewer tensors above 4 bits, so it is smaller and slightly lower in quality
- Q8_0: 8-bit, one scale per block of 32 weights, close to the 16-bit original

The K names the k-quant scheme, which Iwan Kawrakow added to llama.cpp in June 2023 (pull request 1684), along with the S, M, and L mixes.

Q4_K_M is typically the optimal balance for most use cases.

### GPTQ format

GPTQ models are stored as:
- Quantized weights (typically INT4)
- Scale factors (FP16)
- Zero points (optional)
- Group size configuration

The format is optimized for GPU inference in exllama-family runtimes and in the GPTQ kernels of serving engines.

### AWQ format

Similar to GPTQ, but includes:
- Pre-computed scaling factors
- AWQ-specific metadata
- Loaded by the AWQ kernels of GPU serving engines

---

## Quantization-Aware Training (QAT)

### Post-Training vs Training-time

**Post-Training Quantization (PTQ)**: quantization after training
- Fast, does not require retraining
- Quality loss under aggressive quantization

**Quantization-Aware Training (QAT)**: the model is trained to "know" about quantization
- Fake quantization during training: forward pass simulates quantization
- Gradients pass through STE (Straight-Through Estimator)
- The model adapts to quantization noise
- Better quality at low bitwidth

### Straight-Through Estimator

Problem: quantize() is a step function with zero gradient almost everywhere.

STE solution: during the backward pass, pretend that quantize() is an identity function, with a derivative of about 1

This is a rough approximation, but it works in practice. The model learns to keep weights in "good" ranges for quantization.

### QAT for LLMs

QAT for LLMs costs an extra training phase, so it is done mostly by model developers who publish quantized checkpoints: Meta's quantized Llama 3.2 1B and 3B used QAT with LoRA adaptors (October 2024), and Google released QAT versions of Gemma 3 (April 2025). Alternatives for everyone else:
- QLoRA: fine-tune in 4-bit with LoRA adapters
- QLoRA + GPTQ: quantize, then fine-tune adapters
- Partial QAT: QAT only for sensitive layers

---

## Calibration: The Key to Quality

### Why Calibration Is Needed

Scale and zero point depend on the value range. For weights, the range is known immediately. For activations: the model must be run on representative data.

Poor calibration = poor quantization:
- Too narrow a range: saturation, loss of large values
- Too wide a range: low resolution, everything rounds to ~0

### Calibration Strategies

**Min-Max calibration**:
- Range = [min(x), max(x)] over calibration data
- Simplest method
- Sensitive to outliers

**Percentile calibration**:
- Range = [percentile(x, p), percentile(x, 100-p)]
- p is typically 0.01-1%
- Robust to outliers

**MSE calibration**:
- Select the scale that minimizes MSE between original and dequantized values
- Grid search or gradient-based optimization
- Best quality, more computationally expensive

**Entropy calibration (KL divergence)**:
- Minimize KL(original || dequantized)
- Preserves the distribution shape
- Used in TensorRT

### Amount of Calibration Data

Empirically:
- 128-512 samples is usually sufficient for LLMs
- More data rarely improves results
- Data must be representative (not edge cases)

For GPTQ/AWQ: the same calibration data is used for computing the Hessian/importance.

---

## Trade-offs: Quality vs Speed vs Memory

### Bitwidth spectrum

Format comparison:
- FP16: 2x vs FP32 memory reduction, no quality loss, training and high-quality inference
- INT8: 4x vs FP32 reduction, minimal quality loss, production inference
- INT4: 8x vs FP32 reduction, noticeable quality loss, resource-constrained inference
- INT2-3: 10-16x vs FP32 reduction, significant quality loss, extreme edge cases

### Quality degradation patterns

**Perplexity increase vs bitwidth** (rough orders of magnitude that vary with model, method, and dataset, so measure your own):
- 8-bit: close to zero, and LLM.int8() showed no degradation at up to 175B parameters (Dettmers et al., NeurIPS 2022, arXiv 2208.07339)
- 4-bit GPTQ/AWQ: +0.1-0.3 PPL for Llama-2 models from 7B to 70B (AWQ paper, Table 4), and about 1 to 3 points for OPT models from 125M to 1.3B (GPTQ paper)
- 3-bit: +2-5 PPL
- 2-bit: +5-20 PPL (often unusable)

**Task-specific sensitivity**:
- Summarization: robust down to 4-bit
- Code generation: sensitive to quantization
- Math reasoning: highly sensitive
- Translation: moderately robust

### Inference Speed

Weight-only quantization in 4-bit on GPU:
- In memory-bound decode, the speedup approaches the 4x cut in bytes read only with optimized kernels: Marlin reached about 3.7x over FP16 at batch size 1 on A100, and the gain narrows as batches grow (Module 17, Model Quantization)
- Speedup comes from lower memory bandwidth
- Compute is still in FP16

Full INT8 quantization:
- Up to about 2x in compute-bound work, because INT8 tensor-core peak is twice the FP16 peak on A100 and H100 datasheets
- Uses INT8 Tensor Cores
- Requires careful quality management

---

## Relationship to Inference Serving

Quantization is critical for production serving:

**Memory savings, larger batches**:
A 4-bit model uses 4x less memory for weights than FP16, which leaves room for more concurrent requests and higher throughput.

**Faster decode**:
Weight loading is the bottleneck of the decode phase, which is memory-bound. Smaller weights = faster decode; prefill, being compute-bound, gains less.

**KV cache competition**:
Memory freed by model quantization = more room for KV cache = support for longer contexts.

**Deployment flexibility**:
A 70B model in 4-bit (~35GB) fits on a single GPU, eliminating tensor parallelism overhead.

---

## Lower-Precision Formats and Methods

### FP4 Formats: MXFP4 and NVFP4

FP4 stores each value in four bits as E2M1 (2 exponent bits, 1 mantissa bit), which leaves only 8 magnitudes per sign. That is far too coarse on its own, so both FP4 formats in use attach a shared scale to each small block of values:

- MXFP4, from the Open Compute Project's microscaling (MX) specification, scales blocks of 32 values with an 8-bit power-of-two scale (E8M0), about 4.25 bits per value in all.
- NVFP4, NVIDIA's format, scales blocks of 16 values with an FP8 (E4M3) scale and adds one FP32 scale per tensor. The smaller block and the finer scale fit each block's range more tightly, at about 4.5 bits per value.

**FP4 vs INT4:**
- INT4: uniform quantization levels, optimal for symmetric distributions
- FP4: non-uniform levels (denser near zero), better for the naturally bell-curved weight distributions of LLMs
- On GPUs with FP4 Tensor Cores (NVIDIA Blackwell, AMD MI350), FP4 math runs at twice the FP8 rate, while weight-only INT4 methods dequantize to 16 bits before the multiplication

**FP4 in production.** FP4 moved from a hardware feature to production in 2025 and 2026. OpenAI released its gpt-oss open-weight models in August 2025 with the mixture-of-experts weights, over 90% of the parameters, in MXFP4, which let the 120B model fit on one 80 GB GPU (gpt-oss model card, August 5, 2025). Serving engines added FP4 KV caches for Blackwell GPUs. And NVIDIA trained a 12B model on 10 trillion tokens in NVFP4, reaching 62.58% on MMLU-Pro against 62.62% for the same model trained in FP8; the recipe needed random Hadamard transforms, stochastic rounding, and some layers kept at higher precision (NVIDIA, "Pretraining Large Language Models with NVFP4", arXiv 2509.25149, September 2025). On hardware without FP4 support, weight-only INT4 methods such as GPTQ and AWQ remain the route.

### KV-Cache Quantization

KV-cache grows with sequence length and batch size, often consuming more memory than model weights in production serving. Quantizing the KV-cache is a high-impact optimization.

**KV-cache memory:** For a 70B model with 8 key-value heads, as in Llama 2 70B, serving 32 concurrent requests with 4K context each, the KV-cache consumes ~40 GB in FP16. At 32K context: ~320 GB.

**Approaches:**
- **KV-cache INT8:** 2x compression, with a quality loss that is usually small. Check it on long contexts. Supported in vLLM and TensorRT-LLM. Per-token or per-head quantization.
- **KV-cache FP8:** Preferred on H100+ hardware. Native compute support means no dequantization penalty. vLLM supports this out of the box.
- **KV-cache INT4:** 4x compression, slight quality degradation on long contexts. Research active; KIVI (2024) demonstrates effective 2-bit KV-cache via per-channel quantization with residual compensation.

**Impact:** When KV-cache memory is the binding limit, quantizing it from FP16 to INT8 doubles the number of concurrent users a single GPU can serve, or doubles the supported context length: a direct production cost saving.

### BitNet: 1-bit LLMs

**BitNet b1.58** (Microsoft, 2024) trains models with ternary weights: {-1, 0, +1}. Each weight requires only 1.58 bits.

**Key insight:** BitNet does not quantize a trained model: it trains from scratch with ternary weights. The model learns to represent knowledge within the ternary constraint.

**Results:** In the paper, BitNet b1.58 at 3B parameters matched FP16 LLaMA-3B in perplexity and end tasks while running 2.71 times faster and using 3.55 times less GPU memory (Ma et al., arXiv 2402.17764). Compute: matrix multiplication becomes addition/subtraction (no actual multiplications needed). Energy: the authors' energy model estimated 71.4 times less arithmetic-operation energy for matrix multiplication on 7 nm chips.

**Limitations:** BitNet requires training from scratch, since existing models cannot be converted, and smaller models show more degradation. The tooling came from Microsoft itself: bitnet.cpp, its inference framework for ternary models (October 2024), and BitNet b1.58 2B4T (April 2025), an open 2B-parameter model trained on 4 trillion tokens as a reference. General-purpose inference engines lacked native ternary kernels at the time, which kept BitNet a research direction more than a production default.

### AQLM: Additive Quantization

**AQLM** (Additive Quantization for Language Models, 2024) applies multi-codebook quantization to LLM weights.

**Approach:** Instead of scalar quantization (one scale per group), AQLM represents each weight vector as a sum of entries from multiple codebooks. This is vector quantization, a richer representation space at the same bit budget.

**Results at 2-bit:** AQLM at 2 bits per weight outperforms GPTQ and AWQ at the same bitwidth. For LLaMA-2-70B at 2-bit, AQLM achieves perplexity within 0.5 of the 4-bit GPTQ result, remarkable for halving the storage.

**Trade-off:** Codebook lookup adds latency compared to simple dequantization. Best suited for memory-constrained deployment where the 2-bit regime is necessary.

### QuIP#: Incoherence Processing

**QuIP#** (Quantization with Incoherence Processing, 2024) reported the best 2-bit quantization results at its publication, through incoherent weight processing.

**Key idea:** Before quantization, apply random orthogonal transformations (Hadamard rotations) to weight matrices. This spreads outlier values across all dimensions. This makes the weight distribution more uniform and easier to quantize. After quantization, the inverse transformation is applied during inference.

**Results:** QuIP# at 2-bit matches GPTQ at 3-bit and approaches GPTQ at 4-bit for large models (70B+). Combined with lattice codebooks (E8 lattice), it achieves optimal packing of quantization levels.

**Relationship to FA3:** The "incoherent processing" technique in Flash Attention 3's FP8 mode is directly inspired by QuIP#'s approach. Both use random rotations to improve quantization quality.

## Choosing a Quantization Method

### What Each Toolchain Costs You

Three settings dominate, whichever tool you use: bit width, group size, and how much calibration data you feed it. Group size 128 is the usual default and the usual right answer, since smaller groups mean more scales to store and larger groups mean one outlier ruins a wider span. Calibration wants 128 to 512 texts from your own domain, and the domain part is not optional: calibrating a medical model on WikiText produces a model quantized for the wrong distribution.

**GPTQ** spends most of its time on the Hessian-based updates and returns a 4-bit model that occupies about a quarter of the 16-bit memory. In the GPTQ paper a single A100 quantized BLOOM-7.1B in 10 minutes and OPT-175B in about 4 hours (Frantar et al., ICLR 2023, arXiv 2210.17323). Larger calibration sets and extra options take longer, so time a run on your own hardware.

**AWQ** skips the Hessian, identifying important channels and protecting them with scaling instead, so a run needs only activation statistics and the per-layer search over α described above. Some AWQ implementations ship separate kernels for batched inference (GEMM) and for batch size 1 (GEMV). Getting that choice wrong costs throughput, not quality.

**llama.cpp and GGUF** run on CPUs as well as GPUs, including Apple silicon, and offload part of a model to the GPU when the whole does not fit. Q4_K_M is the balance point for most uses, Q5_K_M buys quality for size, Q8_0 loses almost nothing, and Q3_K_M is for when the model has to fit at any cost. Memory mapping makes loading fast, and a model larger than RAM can still run from disk, at disk speed.

### Evaluating Quality After Quantization

The primary metric for evaluation is perplexity on a test dataset (typically WikiText-2). The procedure: load the original model in FP16 and the quantized version, run both through the same set of texts, compute cross-entropy loss for each token, average and exponentiate. This is the perplexity. Lower is better. Typical results for 4-bit GPTQ: a perplexity increase of 0.1-0.3 points on 70B-class models (3-9% relative to Llama-2-70B's 16-bit WikiText-2 perplexity of 3.32 in the AWQ paper), rising to about 1 to 3 points on OPT models from 125M to 1.3B in the GPTQ paper, where it starts to show. It is also important to test on downstream tasks: for summarization and translation, quantization usually causes little harm; for code generation and math reasoning, losses are more noticeable.

An additional check is qualitative evaluation: generate responses to prompts characteristic of your use case with both models and compare. Sometimes perplexity does not correlate with user-perceived quality: the model may preserve quality on simple tasks but degrade on complex reasoning tasks.

### The Mechanics Underneath

Symmetric per-group quantization is four steps: split the tensor into groups of 128, take the maximum absolute value in each group, set the scale to that maximum divided by `2^(bits-1) - 1`, then divide, round, and clamp. Dequantization multiplies back by the group's scale. On a random 1024x1024 tensor, 4-bit reconstruction lands around 0.001 to 0.01 mean squared error at an eightfold size reduction with efficient INT4 packing.

Knowing this matters for one reason: the scale is per group, so a single large outlier inside a group stretches the scale and coarsens every other value sharing it. That is the whole reason outlier handling exists as a research area, and it is why AWQ's channel protection and SmoothQuant's redistribution both attack the same failure. Production libraries add fused kernels, mixed-precision compute, and byte-level INT4 packing on top of these four steps.

### Practical Recommendations for Method Selection

**For production GPU inference**: use GPTQ or AWQ with 4-bit precision. The choice between them is usually determined by compatibility with the inference engine (vLLM and SGLang support both, and exllama-family runtimes are built around GPTQ-style weights). Quality is comparable. Calibration data is critical: use 256-512 examples from your actual data distribution, not generic Wikipedia texts.

**For CPU/edge inference**: GGUF format via llama.cpp. Start with Q4_K_M; if quality is insufficient, move to Q5_K_M. The advantage: memory mapping allows running large models on limited RAM systems.

**For fine-tuning**: QLoRA (4-bit base model + LoRA adapters in FP16). This allows fine-tuning a 70B model on a single 80GB GPU. The base model is quantized to 4-bit via bitsandbytes (nf4 format), adapters are trained at full precision.

**For maximum quality**: stay at 8-bit (W8A8 or W8A16). Quality loss is nearly imperceptible, memory savings are 2x, and all modern frameworks are well optimized for INT8.

**Do not use quantization for**: training (except QAT), critical tasks where the slightest degradation is unacceptable (medical, legal). Quantize models smaller than 7B with care: they are the main on-device case, as with Meta's quantized Llama 3.2 1B and 3B, but they lose more quality per bit, so measure them after quantizing.

For deployment-oriented guidance: hardware decision frameworks, serving framework integration (vLLM, TensorRT-LLM), FP8 format details, and production benchmarks, see Module 17, Model Quantization.

---

## Key Takeaways

1. **Quantization exploits neural network redundancy**. Most weights do not require high precision, patterns matter, not exact values.

2. **Weight-only quantization is the standard for LLMs**. W4A16 (4-bit weights, 16-bit activations) makes weights 4x smaller than FP16, with a quality loss that is small for most models and still worth measuring.

3. **GPTQ and AWQ are the standard methods**. GPTQ compensates errors through the Hessian, AWQ protects important weights through scaling. Both deliver comparable quality.

4. **Calibration is critical**. 128-512 representative samples is usually sufficient, but data must reflect real-world usage.

5. **The trade-off is nonlinear**. Going from 8-bit to 4-bit yields 2x compression with moderate quality loss. Going from 4-bit to 2-bit yields another 2x compression, but quality degradation is disproportionately larger: though AQLM and QuIP# are narrowing this gap.

6. **QAT is better than PTQ at low bitwidth**. For LLMs, QAT costs a training phase, so mostly model developers run it to ship quantized checkpoints, and everyone else uses advanced PTQ methods. BitNet b1.58 shows that training-time ternary weights can match FP16 quality.

7. **Format matters for deployment**. GGUF for llama.cpp on CPUs, Apple silicon, and mixed CPU-GPU setups, GPTQ/AWQ for GPU serving engines (exllama, vLLM). Format choice is determined by the inference runtime.

8. **KV-cache quantization is a high-impact production optimization**. INT8/FP8 KV-cache doubles concurrent users or context length with minimal quality loss.

9. **FP4 reached production in 2025 and 2026**. Block-scaled FP4 formats (MXFP4 with 32-value blocks, NVFP4 with 16) shipped in open-weight checkpoints and serving engines, and an NVFP4 pretraining run came within 0.04 MMLU-Pro points of its FP8 twin. On hardware without FP4 support, GPTQ and AWQ remain the standard.

10. **Quantization enables democratization**. Thanks to 4-bit quantization, 70B models are accessible for running on consumer GPUs.

---
