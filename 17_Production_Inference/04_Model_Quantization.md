# Quantization: Memory vs Quality

## Why Quantize

LLaMA-70B in FP16 takes 140 GB: more than any consumer GPU and even a datacenter A100-80GB. Inference requires an expensive multi-GPU setup.

Quantization: representing weights with lower precision. FP16, then INT8 cuts size in half. FP16, then INT4: by four times. LLaMA-70B in INT4 takes ~35 GB: fits on a single A100 or a 48GB workstation GPU.

Trade-off: lower precision means potential quality loss. The art of quantization is balancing compression ratio and quality.

Modern methods (GPTQ, AWQ) allow quantizing down to 4 bits with minimal loss. FP8 is widely used on H100 and Blackwell-class GPUs. Its tensor-core peak is twice FP16's, so compute-bound work such as large-batch prefill can approach 2x, while small-batch decode, which is memory-bound, gains mainly from reading half the bytes. The quality impact is usually small and worth checking.

## Types of Quantization

**Post-Training Quantization (PTQ):**
Applied to a trained model without additional training. Fast (minutes to hours), does not require training infrastructure. Potentially more degradation, requires calibration data.

Process: load the model, run a calibration dataset (128-1024 samples), collect activation statistics, determine optimal parameters (scales, zero-points), convert to target precision.

**Quantization-Aware Training (QAT):**
Incorporates quantization into training. The model adapts to quantization noise. Better quality, but requires training (expensive, time-consuming).

**Static vs Dynamic:**
Static: parameters are fixed after calibration, faster inference. Dynamic: activation ranges are computed dynamically, slower but more accurate. For LLMs, static is typical.

## Formats

**INT8:**
8-bit integer. Symmetric quantization (range [-127, 127]) or asymmetric ([0, 255] or [-128, 127]). 2x size reduction, minimal loss (<1%), hardware acceleration on all modern GPUs.

**INT4:**
4-bit: aggressive compression. Only 16 values, typically [-8, 7] or [0, 15]. 4x size reduction. With GPTQ or AWQ, perplexity rises about 2-3% in the profile below. Requires specialized CUDA kernels.

**FP8:**
8-bit floating point. E4M3 (4 bits exponent, 3 mantissa) or E5M2 (5 exponent, 2 mantissa). Native hardware support on H100 and later, floating point semantics, up to 2x on compute-bound work, usually small degradation.

**GPTQ:**
Hessian-based error compensation for INT4/INT3. The perplexity cost grows as bits drop from 4 to 3 and as models get smaller; the profile below shows about 2.6% for a 70B model at 4 bits. Widely available on HuggingFace.

**AWQ:**
Activation-aware Weight Quantization. Identifies and protects "salient" weights via per-channel scaling. Comparable to or better than GPTQ, faster quantization.

**GGUF:**
Format for CPU and hybrid inference (llama.cpp). Supports mixed precision and efficient memory mapping. Q4_K_M (4-bit) is a common choice for local deployment.

For mathematical foundations and algorithm internals of these methods, see Module 15, Quantization Deep Dive.

## Trade-offs

**Illustrative profile for LLaMA-2-70B** (the source and setup of these figures are not recorded, so read them as orders of magnitude and measure perplexity and latency on your own model and hardware):
- FP16: 140 GB, perplexity 3.12, latency 1.0x
- INT8: 70 GB, perplexity 3.14, latency 0.6x
- FP8: 70 GB, perplexity 3.13, latency 0.5x (H100)
- INT4 AWQ: 35 GB, perplexity 3.18, latency 0.4x
- INT4 GPTQ: 35 GB, perplexity 3.20, latency 0.4x

In this profile, perplexity rises about 2-3% from FP16 to INT4. Measure the accuracy drop on your own tasks, since it varies by model and task.

**Task-dependent sensitivity:**
Low: text generation, classification, simple Q&A. Medium: summarization, translation, complex reasoning. High: mathematical reasoning, code generation, precise factual recall. For high-sensitivity tasks, INT8/FP8 is recommended over INT4.

**Hardware considerations:**
Consumer GPUs (RTX): INT4 lets a 32B model fit on a 24GB card at roughly 30-40 tok/s; a 70B INT4 model (35 GB) needs two cards or a 48GB workstation GPU. Datacenter (A100/H100): FP8 on H100 offers the best balance, INT8 on A100 is mature and stable. Blackwell-generation GPUs (B200, GB200): native FP4 Tensor Cores run 4-bit math at twice their own FP8 rate (see FP4 below).

## Practical Selection

**Decision framework:**

Quality-critical (research, enterprise): FP16 or FP8. Production API: INT8 or FP8. Personal use, INT4.

Multi-GPU: FP16/INT8. Single datacenter GPU: INT8/FP8. Consumer 24GB: INT4 for larger models. 12GB: INT4 + smaller model.

H100: FP8 via TensorRT-LLM/vLLM is optimal. A100: INT8 via vLLM. Consumer RTX: INT4 via AWQ/GPTQ.

**Recommendations:**

Production API with quality focus: H100 FP8 or A100 INT8.

Cost-optimized: INT4-AWQ via vLLM maximizes requests per GPU.

Local/Edge: GGUF Q4_K_M via llama.cpp for CPU/consumer hardware.

## vLLM and TensorRT-LLM

**vLLM:**
The quantization parameter at load time: "awq", "gptq", "fp8" (H100+). Automatically uses optimized kernels. Loads pre-quantized checkpoints from Hugging Face. FP8 is applied dynamically to FP16 models.

**TensorRT-LLM:**
NVIDIA's engine for its own GPUs, with quantized formats from weight-only INT4 and INT8 through FP8 and FP4, quantized KV caches, and SmoothQuant. The workflow changed under it: TensorRT-LLM made a PyTorch-based backend its default in release 1.0 (September 2025), and release 1.2 (March 2026) removed the older path that compiled a separate TensorRT engine with trtllm-build, so Hugging Face checkpoints now load directly (TensorRT-LLM release notes and migration guide).

## FP4 in Deployment

**FP4 on Blackwell (B200/GB200):** NVIDIA Blackwell added native FP4 Tensor Cores: 4-bit floating point (E2M1) with a shared scale per small block of values, at twice the FP8 rate and four times FP16. Two block formats are in use, MXFP4 (32-value blocks, power-of-two scales) and NVFP4 (16-value blocks, FP8 scales); Module 15, Quantization Deep Dive defines both.

**FP4 vs INT4:** FP4 uses non-uniform quantization levels (denser near zero), better matching LLM weight distributions. When weights and activations are both in FP4, the multiplication itself runs in 4 bits on FP4 Tensor Cores; weight-only schemes, INT4 or FP4, dequantize to 16 bits first.

**From feature to production.** By 2026 FP4 was in production use: OpenAI shipped its gpt-oss open-weight models in August 2025 with their mixture-of-experts weights in MXFP4, serving engines offered FP4 KV caches on Blackwell, and NVIDIA's NVFP4 recipe trained a 12B model on 10 trillion tokens to within 0.04 MMLU-Pro points of an FP8 run (arXiv 2509.25149). On GPUs without FP4 support, GPTQ and AWQ remain the route to 4 bits.

## KV-Cache Quantization

KV-cache memory scales with batch_size x sequence_length x num_layers x hidden_dim. For production serving with many concurrent users and long contexts, the KV-cache often exceeds model weight memory.

**INT8 KV-cache:** 2x compression with negligible quality impact. Serving engines offer it as a KV-cache data type, with per-token quantization and per-head scales.

**FP8 KV-cache:** Preferred on H100+. Native hardware support means no dequantization penalty during attention computation. vLLM supports this via `--kv-cache-dtype fp8`.

**Production impact:** Quantizing KV-cache from FP16 to INT8 doubles the number of concurrent users a single GPU can serve (or doubles the maximum context length). This is one of the highest-ROI optimizations for production serving.

**Weights and cache are two separate decisions, and they pay off at different points.** Quantizing weights buys memory once, and every byte it frees becomes cache. Quantizing the cache buys memory per concurrent request, so its value scales with how many users you serve. Below a handful of concurrent sessions the weights dominate the memory budget and weight quantization is the lever. Once the model comfortably fits and the card is full of cache, further weight compression buys almost nothing while cache compression keeps paying.

Work it through on the example from Inference Architecture. A 70B model at FP16 needs about 140 GB and does not fit on an 80 GB card at all. At INT4 the weights drop to roughly 35 GB, leaving about 38 GB usable after reserving for activations, which at 4K context and FP16 cache holds around 29 concurrent conversations. Quantizing the cache to FP8 halves the per-request cost and takes the same card to about 58. Quantizing the weights further, to INT3, would free perhaps 9 GB more and add roughly 7 conversations, at a quality cost far worse than the FP8 cache change.

The quality profiles differ too, which is why the order matters. Weight quantization to INT4 costs 2% to 3% perplexity and is well characterized. KV-cache quantization to INT8 is close to free in practice with the per-token and per-head scales described above. Keys need that care more than values: a few fixed key channels carry very large magnitudes, which is why the 2-bit KIVI scheme quantizes keys per channel and values per token (Liu et al., arXiv 2402.02750, 2024). FP8 on H100 and later avoids the dequantization step entirely. So the ordinary sequence is: quantize the cache first because it is nearly free, quantize weights to the coarsest level your task tolerates, and check the task-sensitivity table above before assuming INT4 is safe for code or mathematical reasoning.

## GGUF Importance Quantization (IQ)

GGUF IQ (Importance Quantization) methods in llama.cpp go beyond standard k-quants:

**IQ1, IQ2, IQ3, IQ4:** Use non-uniform quantization with codebooks fitted to LLM weight distributions. IQ2_XXS achieves usable quality at 2.06 bits per weight: previously considered impossible for practical use.

**How IQ works:** Weights are vector-quantized using codebooks derived from lattice structures (E8 lattice for IQ2). The codebook entries are optimized for the actual weight distribution rather than being uniformly spaced. An importance matrix, computed from activations on calibration text, weights each weight's quantization error during quantization, so the weights that move the outputs most stay closest to their original values (llama.cpp pull request 4861, 2024).

**Practical impact:** IQ methods bring a 70B model to about 18-20 GB (IQ2_XXS, about 2.06 bits per weight). This makes frontier models accessible on consumer hardware. Quality degrades gracefully: IQ4_XS gives about Q4_K_M quality at slightly smaller size, IQ3_XXS enables running models that otherwise wouldn't fit.

## Marlin Kernels

**Marlin** (2024) is a specialized CUDA kernel for mixed-precision inference: INT4 weights x FP16 activations.

**Why Marlin matters:** Standard dequantization-based INT4 inference leaves performance on the table. Marlin fuses dequantization into the matrix multiplication kernel, achieving near-ideal (4x) speedup over FP16 inference.

**Technical approach:** Marlin uses an asynchronous global-to-shared memory pipeline, perfectly overlapping data loading with computation. It exploits the Tensor Core pipeline structure to perform INT4-to-FP16 dequantization "for free" within the existing data movement.

**Benchmarks:** On A100, Marlin achieves ~3.7x speedup over FP16 for batch_size=1 (near the theoretical 4x). At larger batches, the speedup narrows as inference becomes compute-bound rather than memory-bound.

**Integration:** Marlin kernels are integrated into vLLM and GPTQ inference pipelines. When serving AWQ or GPTQ models in vLLM, Marlin kernels are used automatically when available.

## Key Takeaways

INT4 makes weights 4x smaller than FP16, so a 70B model's weights take about 35 GB and fit on a single 48 GB GPU, though not on a 24 GB consumer card.

FP8 is the standard on H100 with native support and minimal quality loss. Block-scaled FP4 on Blackwell runs at twice the FP8 rate and reached production in 2025 and 2026, in open-weight checkpoints, KV caches, and pretraining.

KV-cache quantization (INT8/FP8) doubles concurrent users or context length, one of the highest-ROI production optimizations.

Method matters: GPTQ, AWQ are better than naive quantization. Marlin kernels extract near-ideal speedup from INT4 weights.

GGUF IQ methods push the frontier to 2-bit quantization for consumer hardware. IQ2 brings 70B models to about 20 GB of memory.

Test on your task: sensitivity varies, benchmark on your use cases.

Tools are mature: vLLM, SGLang, and TensorRT-LLM load quantized checkpoints directly.
