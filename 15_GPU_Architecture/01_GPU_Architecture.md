# GPU Architecture and Memory Hierarchy

## Why GPUs Dominate AI

Graphics processors turned out to be ideal for neural network computations thanks to massive parallelism.

CPU is a general-purpose processor with powerful cores (8-64), optimized for complex sequential tasks. GPU follows the "strength in numbers" philosophy: NVIDIA H100 contains thousands of smaller cores operating in parallel.

Neural networks consist of matrix operations: matrix multiplications, convolutions, normalization. Each operation decomposes into thousands of independent computations. When multiplying 4096x4096 matrices, over 68 billion operations are performed. On CPU this happens sequentially; GPU executes thousands of operations in parallel.

## Architecture of Modern NVIDIA GPUs

### Evolution from Gaming to AI

The history begins with Kepler (2012), followed by Maxwell, Pascal, Volta. Volta (2017) became a turning point with the introduction of Tensor Cores: specialized modules for machine learning.

**NVIDIA A100** (2020): the industry workhorse of the first LLM wave. 80 GB HBM2e at about 2 TB/s. Third-generation Tensor Cores added TF32 and BFloat16, accelerating training without sacrificing accuracy.

**NVIDIA H100** (Hopper architecture, announced 2022) raised the bar further. Fourth-generation Tensor Cores added FP8, which doubles peak math throughput over FP16. Transformer Engine selects the precision for each layer. Fourth-generation NVLink provides 900 GB/s between GPUs.

**NVIDIA Grace Hopper (GH200)**: a CPU-GPU superchip combining the Grace ARM CPU with the H100 GPU via NVLink-C2C (900 GB/s CPU-GPU bandwidth). Up to 624 GB of fast memory in its HBM3e version (144 GB HBM3e plus 480 GB LPDDR5X), with coherent memory access: the GPU can directly access CPU memory and vice versa without explicit copies. Designed for workloads that exceed GPU memory: very large models, large KV caches, data preprocessing pipelines. The unified memory model simplifies programming for memory-intensive AI workloads.

**NVIDIA Blackwell B200/GB200** (announced 2024):
- Fifth-generation Tensor Cores with FP4 support, at twice the peak rate of FP8 on the same chip: 9 against 4.5 dense petaflops per B200, by NVIDIA's specification
- Two dies, one GPU: a 10 TB/s chip-to-chip link joins two dies that software sees as a single GPU, with 192 GB of HBM3e at about 8 TB/s (against H100's 80 GB at 3.35 TB/s)
- Second-generation Transformer Engine: per-layer precision selection now includes FP4
- Fifth-generation NVLink: 1.8 TB/s per GPU
- GB200 NVL72: a rack of 72 Blackwell GPUs and 36 Grace CPUs in one NVLink domain, so a single tensor-parallel group can span the whole rack instead of one server
- DeepSeek V3 was trained in FP8 on Hopper GPUs, and by 2025 FP4 training recipes followed on Blackwell (Module 15, Quantization Deep Dive)

The Blackwell Ultra variant (GB300), announced in 2025, raised memory to 288 GB of HBM3e per GPU.

**AMD Instinct MI300X** (launched December 2023): AMD's competitive entry into AI accelerators:
- 192 GB HBM3 memory, more than twice H100's 80 GB
- 5.3 TB/s memory bandwidth
- CDNA 3 architecture with dedicated matrix cores
- ROCm software stack (open-source alternative to CUDA)
- Adopted by several cloud providers and AI labs for inference, where the large memory lets a model run on fewer GPUs
- Its advantage: memory capacity per GPU and per dollar, which matters most for memory-bound inference
- Its limitation: ROCm has fewer optimized libraries and less community support than CUDA, and some kernels (attention variants, custom kernels) arrive later

AMD has kept a yearly cadence since: the MI325X (2024) with 256 GB of HBM3e, the MI350 series (2025) with 288 GB and FP4 support, and an MI400 generation announced with 432 GB of HBM4.

**Google TPUs** are the main accelerator line outside GPUs. Ironwood, the seventh generation, was announced in April 2025 as Google's first TPU designed for inference. In October 2025 Anthropic announced plans to use up to one million TPUs, as part of compute it described as spread over three platforms: Google TPUs, Amazon Trainium, and NVIDIA GPUs (Anthropic announcement, October 23, 2025).

**China's accelerators.** For labs in China under US export controls, Huawei's Ascend line is the main domestic option at scale. Its software stack has the same gap as ROCm, fewer optimized libraries and a smaller developer community than CUDA, and Huawei publishes no shipment figures, so treat its roadmap as announced intent.

**Local inference.** Unified memory changes what a single machine can run. Apple Silicon shares one memory pool between CPU and GPU, so a laptop or desktop with enough memory holds models in the tens of billions of parameters, and Apple's MLX framework targets that memory model directly. The same idea reached PC hardware with ARM-based systems that pair a GPU with large unified memory.

**Reading a new generation.** Each generation so far has added a lower-precision format that doubles peak math (FP16, then FP8, then FP4), grown memory capacity and bandwidth, and widened the NVLink domain from a server toward a rack. Vendor peak figures usually quote the lowest precision and often structured sparsity, so compare dense figures at the precision you will actually run. For inference, memory capacity and bandwidth per dollar decide more than peak FLOPS, because decode is memory-bound (Module 17, Inference Architecture). Size hardware from the vendor's current dense specifications, and treat an announced product as unavailable until it ships in volume.

### Anatomy of a Streaming Multiprocessor

The Streaming Multiprocessor (SM) is the heart of an NVIDIA GPU. Each SM contains several types of execution units.

**CUDA Cores**: basic computational units for floating-point and integer operations. H100 contains 132 SM x 128 CUDA cores = over 16,000 cores.

**Tensor Cores**: specialized modules for matrix operations. They perform a matrix multiply-accumulate operation on 4x4 or 8x8 matrices in a single cycle. A single Tensor Core performs hundreds of operations per cycle.

**Special Function Units (SFU)** handle transcendental functions: sines, cosines, exponentials, logarithms for activation functions.

**Shared Memory**: a fast cache at the SM level, accessible to all threads. Shared memory has roughly ten times the bandwidth of global memory and a latency of about 30 cycles against 400 (see the comparison below).

## Memory Hierarchy: The Key to Performance

### Why Memory Matters More Than Compute

The paradox of modern AI: most operations are limited not by computational power, but by memory bandwidth.

H100 performs ~1000 teraflops in FP16. HBM3 memory provides ~3.35 TB/s. Multiplying two numbers requires 3 memory accesses per 1 compute operation, so feeding 1000 teraflops straight from HBM at 2 bytes per FP16 value would take about 6 petabytes per second, roughly 1,800 times what HBM supplies. At this ratio, memory becomes the bottleneck unless each value is reused many times from on-chip memory.

### Memory Hierarchy Levels

**High Bandwidth Memory (HBM)**: the main GPU memory. HBM3 in H100 provides ~3.35 TB/s with 80 GB capacity.

**L2 Cache**: an intermediate level between HBM and compute units. H100 has 50 MB of L2. Data in L2 is accessible faster than in HBM.

**Shared Memory / L1 Cache**: the fastest memory at the SM level. H100: 256 KB of combined shared/L1 memory per SM, with about 33 TB/s across the GPU by Hazy Research's estimate ("GPUs Go Brrr", May 2024), roughly ten times HBM. The often-quoted 19 TB/s is the FlashAttention paper's estimate for the A100.

**Registers**: the fastest level with zero latency. Approximately 255 registers per thread.

**H100 Level Comparison:**
- Registers: 256KB/SM, the highest bandwidth of any level, 0 cycles latency
- Shared/L1: 256KB/SM, ~33 TB/s, ~30 cycles
- L2 Cache: 50MB total, ~10 TB/s, ~200 cycles
- HBM3: 80GB, 3.35 TB/s, ~400 cycles
- PCIe/NVLink: Host RAM, 64-900 GB/s, ~10000 cycles

**Rule of thumb:** Bandwidth falls at each level, roughly in the ratio 10x : 3x : 1x for shared memory, L2, and HBM, with registers above all three. Moving data from HBM to Shared provides approximately a 10x bandwidth gain.

### Arithmetic Intensity and Roofline Model

Arithmetic intensity is the ratio of the number of compute operations to the number of bytes read from memory.

Element-wise vector addition has low intensity: 1 operation / 8 bytes = 0.125 FLOP/byte. Such operations are always memory-bound.

Matrix multiplication has high intensity. For NxNxN matrices, the number of operations scales as N^3, while data scales as N^2. Intensity grows with size.

**Attention in Transformers** is an example of a memory-bound operation. The standard implementation requires materializing a (sequence_length x sequence_length) matrix, creating a massive volume of reads and writes.

The number that turns this into a decision is the ridge point, where the roofline bends from bandwidth-limited to compute-limited. On an H100 it sits near 300 FLOP per byte in dense FP16 (989 TFLOPS over 3.35 TB/s), and roughly twice that in FP8. Compute the intensity of your kernel, compare it to that band, and you know which side you are on before profiling anything: below it, faster arithmetic buys nothing and only fewer memory trips help, and above it the reverse. Most attention kernels land far below, which is why Flash Attention attacks memory traffic rather than the multiply count.

## CUDA Programming Model

### Thread Hierarchy

CUDA organizes computations hierarchically: threads, then blocks, then grid.

**Thread**: the minimal unit of execution. Threads within a warp (a group of 32) execute synchronously.

**Block**: a group of threads on a single SM. Threads within a block can synchronize and exchange data through shared memory.

**Grid**: the collection of all blocks in a kernel. Blocks execute on different SMs in parallel and independently.

### Memory Coalescing

When threads of a single warp access sequential memory addresses, the hardware merges these accesses into a minimum number of transactions. 32 threads reading 32 sequential 4-byte values create a single 128-byte transaction. Coalesced access can be an order of magnitude more efficient than scattered access.

### Occupancy and Latency Hiding

GPUs hide memory latency through massive parallelism. While some threads await data, others perform computations.

Occupancy is the ratio of active warps to the maximum possible. High occupancy (75%+) ensures good latency hiding. However, a kernel with low occupancy but efficient use of shared memory can outperform a kernel with high occupancy.

Resources limiting occupancy: registers per thread, shared memory per block, block size.

## Tensor Cores: Specialized Accelerators for AI

### How Tensor Cores Work

Tensor Cores perform the operation D = A x B + C, where A, B, C, D are small matrices (4x4 to 16x16).

The key advantage is that the entire matrix operation completes in a single cycle, whereas CUDA cores would require many cycles. Peak figures show the gap: on an A100, FP16 tensor-core math peaks at 312 TFLOPS and TF32 at 156, against 19.5 TFLOPS for FP32 on CUDA cores, 16 and 8 times more (NVIDIA A100 datasheet).

Constraints: matrix dimensions must be multiples of 8 or 16, data must be in specific formats (FP16, BF16, TF32, FP8, INT8), and proper memory alignment is required.

### Data Formats for Tensor Cores

**FP32**: standard 32-bit precision. Tensor Cores use TF32: a format with FP32 range but precision close to FP16. PyTorch made TF32 opt-in for matrix multiplications in version 1.12 (2022) and kept it on by default for cuDNN convolutions (PyTorch documentation, CUDA semantics), so FP32 matmuls reach Tensor Cores only when the code allows TF32.

**FP16 and BFloat16**: 16-bit formats. FP16 has more mantissa bits (10 vs 7), BFloat16 has a larger range. BFloat16 is better for training due to its range matching FP32.

**FP8**: introduced in H100, proven at scale by DeepSeek V3, which ran most matrix multiplications in FP8 and kept embeddings, the output head, MoE gating, normalization, and attention in BF16 or FP32 (DeepSeek-V3 Technical Report, arXiv 2412.19437). Doubles performance compared to FP16. Transformer Engine automates calibration.

**FP4**: new in Blackwell. Doubles performance over FP8 for inference. Requires careful calibration but enables 4-bit inference at near-FP8 quality. DeepSeek V3 demonstrated that aggressive low-precision training is practical; FP4 extends this further.

**INT8**: for inference with quantization. Maximum performance with acceptable quality loss.

The gap between these formats is larger than most people expect. On an A100, dense matrix math peaks at 19.5 TFLOPS in FP32 on CUDA cores and 312 TFLOPS in FP16 or BF16 on Tensor Cores, a sixteen-fold difference for a one-line change in dtype (NVIDIA A100 datasheet). TF32 gets half that ratio with no change to the model. Allowing TF32 for FP32 matrix multiplications, through PyTorch's float32 matmul precision setting, routes them through Tensor Cores at a peak of 156 TFLOPS while keeping FP32 range. If a training job is compute-bound and still running plain FP32, that setting is the cheapest speedup on the list.

## Relationship Between GPU Architecture and Model Design

### Why Transformers Map Well onto GPUs

The Transformer architecture aligns perfectly with GPU strengths. Core operations: matrix multiplication (attention and FFN), softmax, normalization: all parallelize well.

The attention mechanism consists of matrix multiplications efficiently accelerated by Tensor Cores. Feed-forward layers are a sequence of matrix multiplications with nonlinearities. LayerNorm parallelizes well.

Researchers design architectures with hardware constraints in mind. Mixture of Experts keeps compute per token at the size of the active experts, while memory still has to hold all of them. State Space Models are optimized for sequential processing while retaining the ability for parallel training.

### Model Sizes and GPU Memory

Rule of thumb: each billion parameters requires ~2 GB of memory in FP16 (or 4 GB in FP32). Training requires gradients and optimizer states. Mixed-precision AdamW needs about 16 bytes per parameter, eight times the FP16 weights alone.

A 70B parameter model requires ~140 GB for weights alone in FP16. Model parallelism is necessary, distributing the model across multiple GPUs.

KV-cache for inference grows linearly with sequence length and batch size. For long contexts (100K+ tokens), KV-cache can consume more memory than the model itself.

### Batching and GPU Utilization

GPUs achieve peak performance with sufficient parallelism. A small batch size underutilizes resources. A large batch size may not fit in memory.

For training, the optimal batch size balances memory utilization, training dynamics, and throughput. For inference, continuous batching dynamically forms batches from requests, maximizing utilization.

Gradient accumulation allows emulating a large batch size: gradients are accumulated over several forward passes before updating weights.

## The Frontier Labs Started Building Their Own Silicon

Through 2025 the accelerator question was which NVIDIA part to buy, with AMD as the alternative. During 2026 the largest AI companies moved toward designing their own, as Google had done with TPUs years earlier, and the pattern is consistent enough to plan around.

OpenAI revealed **Jalapeño** with Broadcom on June 24, 2026, an inference-only accelerator designed end to end in roughly nine months with help from OpenAI's own models. AMD acquired **Taalas** on August 6, 2026, a company that designs inference silicon around a model's dataflow rather than as a general-purpose array.

Notice what all of these target: **inference, not training**. Training remains general-purpose work where flexibility matters and the hardware must survive whatever architecture comes next. Inference at scale is the opposite: a stable, repeated workload against a known model family, which is exactly the condition under which specialized silicon beats general silicon.

By October 2026 the pattern had moved from announcements to deployment plans. Microsoft said its third-generation **Maia 300** would become the primary inference system across its products, claiming 40% more tokens per megawatt than leading GPU systems, and OpenAI claimed in late August that its first inference chip beat Blackwell on performance per watt. Both figures were the vendors' own and untested. At the largest buyers the split had become explicit: train on general-purpose GPUs, serve on silicon built for inference.

The procurement consequence is a trade rather than a win. Purpose-built inference hardware buys latency and energy efficiency, and costs you lock-in, re-certification when the weights change, and a slower path to adopting a new model. If your model changes quarterly, the specialization has nothing to amortize against.

### Memory became the constraint

During 2026 the scarce resource shifted from compute to memory. As Samsung, SK Hynix, and Micron moved wafers toward high-bandwidth memory for accelerators, contract prices for conventional DRAM rose **about 93-98% in the first quarter of 2026 alone** (TrendForce, June 1, 2026), and the cost passed through to finished systems: in August 2026 Nvidia told its largest customers that AI server prices would rise more than 15%, citing memory.

Two consequences for anyone sizing infrastructure. Memory-bound decisions that looked marginal at 2025 prices now dominate: the quantization and KV-cache techniques in this module buy real money rather than headroom. And a build-versus-rent calculation done before 2026 is stale, because the hardware line item moved while the API prices in Module 01 fell.

## Key Takeaways

**Memory hierarchy dominates performance.** Most ML operations are limited by memory bandwidth. Optimization means minimizing accesses to slow levels and maximizing the use of shared memory.

**Coalesced access patterns are essential.** Warp threads must access sequential addresses. Scattered access degrades performance by an order of magnitude.

**Tensor Cores require proper data formats.** On an A100, the TF32 tensor-core peak runs 8x and the FP16 or BF16 peak 16x above the FP32 CUDA-core peak. FP8, which arrived with the H100, doubles the FP16 rate again. Real kernels approach those ratios only when matrix shapes are aligned and the work is compute-bound.

**Model architecture affects hardware efficiency.** Transformers map well onto GPUs. Architectural decisions directly impact hardware utilization. MoE models benefit from large memory (B200's 192 GB, MI300X's 192 GB) for hosting all experts.

**Accelerators are no longer NVIDIA-only.** AMD's MI300X line competes on memory capacity and bandwidth, Google's TPUs on scale, and the largest buyers now design inference chips of their own. Grace Hopper's unified memory simplifies large-model workloads, and Blackwell's rack-scale NVLink domain moves the multi-GPU boundary from the server to the rack. Choose hardware by workload: training favors NVIDIA's CUDA maturity, and memory-bound inference rewards memory capacity per dollar wherever it comes from.

**Energy is a constraint as well as a cost.** Rack-scale systems such as the GB200 NVL72 draw enough power that supply and cooling limit where a deployment can go, and performance per watt is an accelerator selection criterion alongside raw throughput. Treat a vendor's per-watt claim for a new generation as the vendor's until it is measured on your workload.
