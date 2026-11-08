# Flash Attention: A Revolution in Efficiency

## The Quadratic Complexity Problem of Attention

The attention mechanism in Transformer requires computing interactions between every pair of positions, N^2 values. At N = 512, that is 262 thousand values. At N = 4096: 16 million. At N = 32768: over a billion. At N = 128000: 16 billion.

Quadratic complexity created a dual problem: computation time grew quadratically, and memory for storing the attention matrix also grew quadratically. For a 32K token sequence, the attention matrix occupied gigabytes of memory for each layer, for each head.

Researchers proposed sparse attention, linear attention, Longformer, BigBird. Each approach had trade-offs: it lost the ability to model certain dependencies or required architectural changes.

Tri Dao and colleagues (2022) discovered that the main bottleneck was not computation, but memory.

## The Key Insight: IO-Awareness

### Where the Bottleneck Actually Is

The standard attention implementation performs the following steps:
1. Computes the matrix Q x K^T (N x N values)
2. Stores it in HBM
3. Applies softmax to each row
4. Stores the result in HBM again
5. Multiplies the result by V
6. Writes the final result to HBM

Each step requires reading from and writing to HBM: O(N^2) memory accesses. With HBM bandwidth of ~2-3 TB/s and matrix sizes in the gigabytes, these transfers determine execution time.

A GPU with teraflops of performance sits idle, waiting for data.

The solution: rewrite the algorithm to minimize HBM accesses, even at the cost of additional computation.

### The Math Stays the Same, IO Changes

The central observation: softmax can be computed incrementally. Instead of obtaining all N^2 values, data can be processed in blocks, updating the intermediate result.

Softmax admits decomposition. Online softmax, published by Milakov and Gimelshein of NVIDIA ("Online normalizer calculation for softmax", arXiv 1805.02867, 2018) and cited by the FlashAttention paper, recalculates softmax as new data arrives by correcting the running sum with the difference between the old and new maxima.

Flash Attention uses online softmax to process small blocks that fit in SRAM. In the loop order of FlashAttention-2:
1. Loads a block of Q into SRAM
2. Iteratively loads blocks of K, V
3. Computes partial attention in SRAM
4. Updates running statistics for online softmax
5. Writes only the final result to HBM

The N x N matrix never exists in full: only small blocks in fast SRAM. HBM traffic stays quadratic in N: O(N^2 d^2 / M) for head dimension d and SRAM size M, against O(Nd + N^2) for standard attention. Because d^2 is many times smaller than M, the traffic still falls several-fold. What becomes linear in N is the extra memory beyond the inputs and the output (Dao et al., NeurIPS 2022, arXiv 2205.14135).

## How Flash Attention Works

### Tiling: Partitioning into Blocks

Flash Attention partitions the attention matrix into small tiles, processes each in fast memory, and assembles the result.

Block size is chosen so that blocks of Q, K, V and intermediate computations fit in the SRAM of a single SM. Typical sizes are 64x64 or 128x128 elements.

The outer loop iterates over blocks of Q. For each Q block, the inner loop traverses all blocks of K and V. Each Q element "sees" all K elements: full attention is preserved. The original FlashAttention ran these loops the other way round, with K and V blocks outside and Q blocks inside, and rewrote each partial output in HBM on every outer step. FlashAttention-2 swapped them (Dao, "FlashAttention-2", ICLR 2024).

### Online Softmax: The Key Innovation

Softmax is a nonlinear operation that requires all values in a row simultaneously. Online softmax circumvents this limitation.

The algorithm maintains two running statistics for each row:
- m: the maximum value
- l: the sum of exponentials for normalization

When processing a new block:
1. Compute the local maximum of the new block
2. Update the global maximum: m_new = max(m_old, m_local)
3. Recalculate previous sums accounting for the new maximum
4. Add the contribution of the new block

**Online Softmax Mathematics:**

The algorithm processes blocks B_1, B_2,..., B_k sequentially. The maximum m is initialized to negative infinity, the sum l to zero, and the output O to zero.

For each block j, three steps are performed:
1. Maximum update: the new maximum m^(j) is computed as the maximum between the previous value and the maximum element of the current scores S_j
2. Sum correction: the sum l^(j) is corrected by multiplying by the exponential of the difference between old and new maxima, then the contribution of the current block is added
3. Output update: the output vector O^(j) is recalculated accounting for the change in maximum and new data

The final result O^(k) is mathematically equivalent to the full computation of softmax(QK^T) x V, but obtained without materializing the entire N x N matrix.

The key insight: the exponential multiplier of the maximum difference corrects all previous computations when a new maximum appears.

### Recomputation Instead of Storage

For the backward pass, standard attention stores the softmax matrix, O(N^2) memory for each layer.

Flash Attention uses a radical approach: instead of storing this matrix, it recomputes it during the backward pass. This adds FLOPs: in the FlashAttention paper's GPT-2 medium benchmark on an A100, forward and backward took 75.2 GFLOPs against 66.6 for standard attention, about 13% more, while HBM traffic fell from 40.3 GB to 4.4 GB (Dao et al., NeurIPS 2022, arXiv 2205.14135). Computation is cheap, and memory is expensive.

For long sequences, memory savings far outweigh the additional computation. Even with recomputation, Flash Attention is often faster than the standard implementation, so great is the gain from reducing IO.

## Practical Results

### Memory: Linear Instead of Quadratic

For a 2048-token sequence, standard attention consumes ~16 MB per matrix (one head, FP32). Flash Attention requires only O(N) memory.

At sequence length 4096:
- Standard attention: ~64 MB per head for the attention matrix in HBM
- Flash Attention: no N x N matrix at all, only per-row softmax statistics, tens of KB per head, while the blocks stay in on-chip SRAM

Setting those two figures side by side overstates the end-to-end gain, because Q, K, V, and the output take memory either way. The FlashAttention paper measured up to 20x less memory than exact attention baselines (Dao et al., NeurIPS 2022), and the project's README gives 10x at 2K tokens and 20x at 4K. This enables:
- Increasing batch size
- Using longer contexts
- Training larger models on fewer GPUs

Verify in a profile that you actually got it, because a silent fallback to the math backend looks like a slow model rather than a misconfiguration. Four things should hold: the Flash kernel accounts for more than 90% of attention time, peak memory scales as O(N) rather than O(N squared) when you double the sequence length, GPU utilization stays above 80% on long sequences, and the saving at 4096 tokens reaches 90% or more against a naive implementation. If memory still curves quadratically, the kernel is not running whatever the configuration says.

### Speed: Faster as Sequences Grow

Flash Attention not only saves memory. It is faster, and the speedup grows with sequence length, because the memory traffic it avoids grows with the attention matrix. The original paper measured 3x on GPT-2 training at sequence length 1K (Dao et al., NeurIPS 2022), and FlashAttention-2 ran about 2x faster than the first version on A100. Measure the gain at your own sequence lengths, head dimensions, and GPU.

Counterintuitively: an algorithm that performs more computation (recomputation) runs faster. On an A100, the FlashAttention paper estimated on-chip SRAM bandwidth at about 19 TB/s against 1.5-2.0 TB/s for HBM. Reducing IO outweighs the additional computation.

### Accuracy: Exact up to Rounding

Flash Attention computes exact attention, with no approximation: the online softmax is algebraically equal to the standard one.

The floating-point operations run in a different order, so outputs differ from a standard implementation by rounding error. A test should compare the two within a tolerance, never bit for bit.

## Flash Attention 2: Evolution of the Idea

### Parallelism Optimization

Flash Attention 2 (2023) focuses on better GPU utilization. The first version was memory-efficient but did not fully use computational resources.

**Parallelism across sequence length.** FA1 parallelized only across batch and heads. FA2 adds parallelism across sequence blocks, critical for long contexts with small batch sizes.

**Reducing non-matmul operations.** FA2 optimizes softmax scaling, causal masking, and other operations that do not use Tensor Cores.

**Optimizing work partitioning.** Blocks are distributed across SMs more efficiently, reducing load imbalance.

Result: in the FlashAttention-2 paper, about 2x faster than FA1 and 50-73% of the A100's theoretical peak (Dao, ICLR 2024).

### New Capabilities

Flash Attention 2 adds native support for:
- Causal masking for autoregressive models without overhead
- Grouped-query attention (GQA) and Multi-query attention (MQA)
- Variable sequence lengths in a single batch
- ALiBi and Rotary Position Embeddings

These optimizations are critical for production LLMs.

## Flash Attention 3: The Next Level

Flash Attention 3 (2024) uses the capabilities of the Hopper architecture (H100):

**Asynchronous execution via warp specialization.** FA3 divides warps into producers (data loading via TMA: Tensor Memory Accelerator) and consumers (computation on Tensor Cores). Producers asynchronously prefetch the next block while consumers process the current one. This hides memory latency almost completely.

**FP8 support with incoherent processing.** Native FP8 (E4M3) support using the H100 Transformer Engine. The "incoherent processing" technique applies random orthogonal transformations to Q/K before FP8 quantization, reducing quantization error. Result: FP8 attention with 2.6x lower numerical error than a baseline FP8 attention (Shah et al., "FlashAttention-3", arXiv 2407.08608).

**Hardware-specific optimizations:**
- WGMMA (Warp Group Matrix Multiply-Accumulate) instructions for maximum Tensor Core throughput
- Ping-pong scheduling between warp groups to minimize pipeline stalls
- Block quantization for FP8 with per-block scaling factors

**FA3 Benchmarks (H100 SXM):**

The table below compares FA3's peak throughput with FA2's in both precisions. In FP8, FA3 passes 1 PFLOPS on a single GPU.

| Measure | FA2 | FA3 FP16 | FA3 FP8 |
|----------------|-------------|-------------------|------------------|
| Peak forward throughput, long sequences | ~350 TFLOPS | ~740 TFLOPS | ~1.2 PFLOPS |
| Share of H100 dense peak | ~35% of 989 | ~75% of 989 | ~60% of 1,979 |
| Speedup over FA2 | 1x | 1.5-2.0x | up to ~3x |

Figures are the peaks reported in the FlashAttention-3 paper (2024); short sequences and small head dimensions land well below them.

### FlashDecoding: Optimizing the Decode Phase

Standard Flash Attention is optimized for the prefill phase (long Q sequence). During autoregressive decode, Q has only 1 token: the parallelism strategy must change.

**FlashDecoding** (Meta, 2023) parallelizes across the KV sequence length instead of the batch/head dimensions:

1. Split the KV cache into blocks across SMs
2. Each SM computes partial attention for its KV block (partial softmax + partial output)
3. A reduction kernel combines partial results using the online softmax correction

**Why this matters:** During decode, the KV cache can be very long (thousands of tokens) while Q is just 1 token. FlashDecoding exploits this asymmetry by distributing KV across SMs, achieving much higher GPU utilization than FA2's batch/head parallelism alone.

**FlashDecoding++ (2024)** further optimizes the reduction step with a unified maximum for partial softmax, eliminating synchronization overhead.

### FlashAttention-4 and Blackwell

Each GPU generation has needed its own rewrite of the attention kernel, because the hardware does not scale evenly. From H100 to B200, dense BF16 Tensor Core throughput rose from about 1 to 2.25 petaflops, while the units that compute exponentials and the shared-memory bandwidth stayed about the same. The softmax and the data movement that FA3 hid behind the matrix multiplications became the bottleneck.

FlashAttention-4, presented by Tri Dao at Hot Chips in August 2025 and published in March 2026 (Zadouri et al., "FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling", arXiv 2603.05451), answered with four changes: a cheaper approximation of the exponential, a softmax that rescales only when the running maximum grows enough to threaten numerical stability, deeper pipelining across Blackwell's asynchronous matrix instructions, and a tile scheduler that evens out the load from causal masks and variable sequence lengths. The paper reports up to 1.3x the speed of NVIDIA's cuDNN 9.13 attention on B200 in BF16, about 71% of peak, with the largest gains at sequence lengths of 4K and above.

The pattern outlasts the kernel. When one unit's throughput grows faster than the others, the bottleneck moves, and the algorithm gets redesigned around the new one, which is why FlashAttention-3 and FlashAttention-4 are each tied to a hardware generation. FlashAttention-2 reworked the partitioning on the same A100 the first version targeted.

---

## Tensor Cores: The Heart of Modern GPU Computing

### What Are Tensor Cores

Tensor Cores are specialized compute units in NVIDIA GPUs, starting from Volta (2017). They perform matrix multiplications faster than CUDA cores.

A standard CUDA core performs one FMA (fused multiply-add) operation per cycle. A Tensor Core performs an entire matrix operation D = A x B + C in a few cycles, where the matrices are 16x16. That is 4096 FMA operations in ~8 cycles, orders of magnitude more efficient.

### WMMA Instructions

WMMA (Warp Matrix Multiply Accumulate) are PTX instructions for programming Tensor Cores. Each warp collaboratively performs a matrix multiplication.

Basic WMMA operations:
- wmma.load: loads a matrix fragment from memory into warp registers
- wmma.mma: performs matrix multiply-accumulate on the Tensor Core
- wmma.store: stores the result from registers back to memory

Supported sizes: 16 x 16 x 16 (primary), 8 x 32 x 16 and 32 x 8 x 16 (alternative).

CUDA provides a C++ API through the nvcuda::wmma namespace. The programmer describes matrix fragments, then invokes synchronous operations for loading, multiplication, and storage. Each thread in the warp automatically receives the required portion of data.

Flash Attention issues lower-level Tensor Core instructions for QxK and ScoresxV instead of the WMMA API, through CUTLASS building blocks on Ampere and the WGMMA instructions described above on Hopper. FlashAttention-2 reached 50-73% of the A100's peak and FlashAttention-3 about 75% of the H100's, short of full Tensor Core performance.

### Evolution of Tensor Cores

- Volta (V100) 2017: 125 FP16 TFLOPS, FP16 to FP32
- Turing (T4) 2018: 65 TFLOPS, FP16, INT8, INT4
- Ampere (A100) 2020: 312 TFLOPS, FP16, BF16, TF32, INT8
- Hopper (H100) 2022: 989 TFLOPS, FP8, FP16, BF16, TF32, INT8
- Blackwell (B200) 2024: about 2,250 dense FP16 TFLOPS, adds FP4 at twice the FP8 rate

Each generation expanded format support and increased performance. The H100 reaches 1,979 dense TFLOPS in FP8, about two petaflops on a single GPU. Blackwell's FP4 support enables 4-bit inference at near-FP8 quality with proper calibration.

---

## Mixed-Precision Training: Balancing Speed and Accuracy

### Why Mixed-Precision Is Needed

Neural network training historically used FP32. This provides high accuracy but requires 4 bytes per parameter, is slower on Tensor Cores, and consumes more memory.

Mixed-precision uses a combination of formats:
- Computation: FP16/BF16 on Tensor Cores (fast)
- Accumulation: FP32 to preserve accuracy (stable)
- Master weights: FP32 copy of weights for correct updates

Result: against FP32 on tensor-core GPUs, matmul-heavy training often runs about 2x faster with roughly half the activation memory, and training quality is preserved. The gain is smaller against TF32 tensor-core math, which some frameworks enable for FP32 matmuls.

### Formats: FP16, BF16, TF32, FP8

**FP16 (Half Precision):**
- 1 sign bit, 5 exponent bits, 10 mantissa bits
- Range: ~6x10⁻⁵ to 65504
- Problem: narrow dynamic range, risk of overflow/underflow

**BF16 (Brain Float):**
- 1 sign bit, 8 exponent bits, 7 mantissa bits
- Range: same as FP32
- Advantage: rarely requires loss scaling
- Disadvantage: lower precision than FP16

**TF32 (TensorFloat-32):**
- Internal format of Ampere+ Tensor Cores
- 8 exponent bits (like BF16), 10 mantissa bits (like FP16)
- Runs FP32 matrix math on Tensor Cores when the framework allows it, which PyTorch made opt-in for matmuls in version 1.12

**FP8 (8-bit Float):**
- Two variants: E4M3 (4 exponent bits) and E5M2 (5 bits)
- E4M3 for forward pass (more precision), E5M2 for backward (more range)
- Requires careful scaling

### Loss Scaling

With FP16, gradients can round to zero (underflow). Loss scaling solves this:

1. Multiply the loss by a large number (scale factor, e.g. 1024)
2. The backward pass computes scaled-up gradients
3. Before updating weights, divide gradients by the scale factor

Dynamic loss scaling automatically selects the scale: if inf/nan is detected, decrease the scale; if several iterations pass stably, increase the scale.

PyTorch AMP (Automatic Mixed Precision) implements this automatically through GradScaler. In the training loop, the autocast() context manager is used for automatic precision selection of operations, then the scaler scales the loss before the backward pass.

### Numerical Stability in Attention

Attention is particularly sensitive to numerical stability. Softmax with large values can produce overflow: in FP16, exp(x) overflows to infinity once x exceeds about 11 (the FP32 limit is about 88).

The solution: numerically stable softmax: softmax(x_i) = exp(x_i - max(x)) / sum(exp(x_j - max(x)))

Flash Attention implements stable softmax in its online algorithm, tracking the running maximum.

Additional considerations:
- Scaling QxK: divide by sqrt(d_k) before softmax to control magnitude
- Accumulated values: accumulator in FP32 even when operands are in FP16
- Residual connections: FP32 to preserve information during addition

### Practical Recommendations

**For training:**
- Start with BF16 if hardware supports it, simpler, does not require loss scaling
- FP16 + dynamic loss scaling for older hardware
- TF32 as a "free" speedup for existing FP32 code

**For inference:**
- FP16 is usually sufficient and widely supported
- BF16 if the model was trained in BF16
- FP8 for maximum throughput (requires calibration)

**When to be cautious:**
- Layer normalization and softmax: critical for precision
- Embedding layers: can accumulate errors
- Final layers: affect output quality

---

## Integration into the Ecosystem

### PyTorch Native Support

Starting with PyTorch 2.0, Flash Attention is integrated into torch.nn.functional.scaled_dot_product_attention. PyTorch automatically selects the optimal implementation: Flash Attention for long sequences, Memory-efficient attention as a fallback, Math attention for debugging.

Simply use F.scaled_dot_product_attention instead of a manual implementation: PyTorch will choose the best backend.

### Hugging Face Transformers

The Transformers library uses PyTorch's scaled dot product attention by default. A FlashAttention backend is selected explicitly when the model is loaded, and the library's documentation lists the current option names.

### vLLM and Inference Engines

Serving engines such as vLLM, SGLang, and TensorRT-LLM use Flash Attention or kernels built on the same tiling idea by default. This is critical for production: memory savings allow serving more concurrent requests, and speedup reduces latency.

## When Flash Attention Does Not Help

**Short sequences:** At sequence length < 256, the overhead from tiling and online softmax can exceed the gain from reduced IO. In practice, this is rarely a problem for LLM tasks.

**Cross-attention with small KV:** In encoder-decoder models, cross-attention accesses fixed-size encodings. If the encoder output size is small (256 tokens), the benefits are minimal.

**Specific architectures:** Some attention variants (e.g., with certain sparse patterns) are not directly supported.

**Hardware limitations:** Flash Attention requires a GPU with sufficient shared memory and Tensor Core support. FlashAttention-2 requires an Ampere-generation GPU or newer, with a separate reduced port for Turing (project README), and older GPUs fall back to other attention kernels.

## Key Takeaways

1. **IO-awareness matters more than compute efficiency.** On modern GPUs, the bottleneck is data transfer. An algorithm that minimizes IO can be faster even with additional computation.

2. **Recomputation is a legitimate strategy.** Recomputing can be cheaper than storing and reading.

3. **Kernel fusion is critical.** Combining operations into a single kernel avoids intermediate writes to HBM. Flash Attention is an extreme example.

4. **Tensor Cores are the key to performance.** WMMA instructions execute 16x16x16 matrix operations in a few cycles.

5. **Mixed precision often roughly doubles matmul-heavy throughput against FP32 on tensor-core GPUs**, less against TF32. BF16 is simpler, FP16 requires attention to gradient underflow, FP8 is the future of high-throughput inference.

6. **Numerical stability is non-trivial.** Attention requires stable softmax, proper scaling, and FP32 accumulation.

7. **Hardware-aware design.** An efficient algorithm accounts for specific hardware characteristics: SRAM size, bandwidth at each memory level, Tensor Core features.

8. **Practical impact.** Flash Attention enabled long contexts in modern LLMs. Without this optimization, contexts of 100K tokens and more would be impractical.
