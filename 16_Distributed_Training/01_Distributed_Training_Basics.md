# Distributed Training Basics

## Why a Single GPU Is Not Enough

Models grow exponentially. GPT-3 with 175 billion parameters needs about 2.8 TB for training at 16 bytes per parameter (weights, gradients, Adam optimizer states), before activations. H100 has 80 GB.

Training time on a single GPU is unacceptable. GPT-3 would require 355 years on a V100. Distribution across thousands of GPUs reduces this to weeks.

Fast training on many GPUs is more cost-effective than slow training on one.

## Types of Parallelism

### Data Parallelism

Each GPU receives a full copy of the model and different data. After backward, gradient synchronization via AllReduce, then simultaneous weight update.

**Advantages:** simplicity, linear throughput scaling, minimal code changes.

**Limitations:** the model must fit on a single GPU, overhead from gradient synchronization.

**Use case:** models whose weights, gradients, and optimizer states fit on one GPU with room for activations, fast interconnect available. At 16 bytes per parameter for mixed-precision AdamW that means under 5B parameters on an 80 GB GPU, so a 7B model already needs sharding or an 8-bit optimizer (see Decision Framework below).

**Ring AllReduce** organizes GPUs in a ring. In two phases (Scatter-Reduce, AllGather) each GPU receives aggregated gradients. Approximately 2x the data size is transferred regardless of the number of GPUs: bandwidth optimal. NCCL also implements a tree algorithm, double binary trees across nodes with the GPUs inside each node linked in a chain, and chooses between ring and tree for each operation: ring does best on large messages, tree on smaller ones, where latency dominates (Hu et al., "Demystifying NCCL", arXiv 2507.04786, 2025).

### Model Parallelism (Tensor Parallelism)

Splitting individual operations across GPUs. A Linear layer with a 4096x16384 matrix is split into 4 parts, each GPU stores 4096x4096. Forward: broadcast input, multiply locally, AllGather to assemble.

For Transformers, this splits naturally: attention by heads, FFN by hidden dimension.

**Requirements:** tight NVLink coupling at 600-1800 GB/s (NVLink 3.0: 600, 4.0: 900, 5.0: 1800 GB/s). Communication on every layer.

**Use case:** model does not fit even with checkpointing, NVLink intra-node available, TP=2-8 within a node.

### Pipeline Parallelism

Splitting the model by layers. GPU 0 layers 1-10, GPU 1 layers 11-20. The naive approach is inefficient, GPUs idle while a batch passes through the pipeline.

**Micro-batching** solves the problem: the batch is split into small micro-batches that are pushed through the pipeline.

**Pipeline bubble**: idle time at the beginning and end. Bubble fraction: ~(N-1)/micro-batches. With 4 stages and 16 micro-batches: 19% overhead.

**1F1B schedule** alternates forward and backward, reducing memory footprint.

**Use case:** model is too large for tensor parallelism, slow interconnect, large batch with many micro-batches.

### Expert Parallelism

For Mixture of Experts architectures. The router determines which K experts to activate for each token. Experts are placed on different GPUs, tokens are routed via AllToAll.

**Load balancing** is critical. Auxiliary loss, capacity constraints, and expert choice routing prevent token concentration on a single expert.

**Sparse communication:** unlike dense parallelism, only activated tokens are transferred.

**Use case:** trillions of parameters with limited compute, constant compute per token for inference.

### Sequence Parallelism

For sequences of 100K+ tokens. Activations of a single layer exceed GPU memory. Splitting along the sequence dimension.

**Ring Attention** computes attention in blocks via ring communication. Query attends to local Key/Value, then Key/Value are passed along the ring.

**Combination with Tensor Parallelism:** two-dimensional splitting: sequence by length, heads by count.

### Context Parallelism

Context Parallelism (CP) evolved from Sequence Parallelism and became a common approach for long-context LLM training in 2024 and 2025.

**DeepSpeed Ulysses (Jacobs et al., arXiv 2309.14509, 2023):** Partitions the sequence across GPUs along the sequence dimension. Each GPU holds a portion of Q, K, V. Before attention computation, AllToAll communication redistributes data so each GPU has full Q, K, V for a subset of attention heads. After attention, another AllToAll restores the sequence partition.

**Compared with Ring Attention:** Ulysses uses AllToAll instead of point-to-point ring communication, which tends to win on fast interconnects such as NVLink. Its degree of parallelism cannot exceed the number of attention heads, while Ring Attention scales further and overlaps communication with computation. Which is faster depends on the topology, the head count, and the sequence length, and unified designs combine the two (Fang and Zhao, "USP", arXiv 2405.07719).

**What long context costs in training.** Advertised context and trained context differ. Meta pre-trained and post-trained Llama 4 Scout at a 256K context and reached its advertised 10M-token window through mid-training on long sequences and length generalization, with interleaved attention layers that use no positional embeddings (April 2025). It published no parallelism configuration. Training directly on very long sequences is where CP becomes necessary, because the activations of one sequence outgrow a GPU even with FlashAttention, and a CP degree of 16 across nodes with tensor parallelism of 8 inside each node is the shape Meta described for serving Llama 3 405B at long context (arXiv 2411.01783).

**When to use CP:**
- Sequences > 64K tokens during training
- When activation memory exceeds GPU capacity even with gradient checkpointing
- NVLink or high-bandwidth interconnect available (CP is communication-intensive)
- Combine with TP: TP handles model dimensions, CP handles sequence dimensions

## Communication Primitives

**AllReduce**: each has a tensor, after the operation each has the reduction of all. Gradient synchronization in DDP.

**AllGather**: each has a part, after the operation each has everything. Output assembly in tensor parallelism.

**ReduceScatter**: reduces and distributes in parts. FSDP uses this instead of AllReduce.

**Broadcast**: one has it, all receive it. Distribution of initial weights.

**AllToAll**: all-to-all exchange. Expert parallelism for token routing.

### Ring AllReduce Efficiency

Naive AllReduce: each GPU transfers (N-1)xD data. For 8 GPUs and 10GB: 70GB per GPU.

Ring AllReduce: GPUs in a ring, two phases over 2(N-1) steps. Each GPU transfers ~2D data regardless of N. For 8 GPUs and 10GB: 20GB per GPU: 3.5x improvement.

### Gradient Compression

- FP32 to FP16: 2x compression, minimal quality loss.
- FP32 to INT8: 4x compression, requires scaling.
- Top-K sparsification: transfer K% of gradients with maximum magnitude, error feedback accumulates the rest.
- PowerSGD: low-rank approximation (Vogels, Karimireddy, Jaggi, NeurIPS 2019). A rank-r approximation of an m x n gradient sends r(m + n) numbers instead of mn, so the compression ratio depends on the rank and the matrix shape.

### Communication-Computation Overlap

**Bucketed Gradient AllReduce:** DDP groups gradients into buckets (~25MB). As soon as a bucket is ready, asynchronous AllReduce runs while backward continues. Overlap hides 50-90% of communication.

**Prefetching in Pipeline:** loading weights for the next micro-batch in parallel with current computations.

Without overlap: 1200ms (1000ms compute + 200ms comm). With overlap: 1000ms. Speedup 20%.

## Bandwidth and Latency

### Connectivity Hierarchy

The performance of distributed training is fundamentally constrained by the bandwidth available between GPUs. The table below ranks interconnect technologies from fastest (on-chip memory) to slowest (inter-node networking), and the parallelism strategy has to match that physical topology.

| Interconnect | Bandwidth | Generation | Notes |
|-------------|-----------|------------|-------|
| HBM3e | 8 TB/s | Blackwell B200 | Baseline for on-chip |
| HBM3 | 5.3 TB/s | AMD MI300X | 192 GB across eight stacks |
| HBM3 | 3.35 TB/s | H100 | Previous gen |
| NVLink 5.0 | 1.8 TB/s | Blackwell B200 | 2x over NVLink 4.0 |
| NVLink 4.0 | 900 GB/s | H100/H200 | Per GPU, bidirectional |
| NVLink-C2C | 900 GB/s | Grace Hopper GH200 | CPU-GPU coherent link |
| InfiniBand NDR | 50 GB/s | H100-era clusters | 400 Gbps per port |
| RoCE/Ethernet | 12-50 GB/s | Cloud standard | Cheaper, higher latency |

**NVLink 5.0 (Blackwell, 2025):** Doubles bandwidth to 1.8 TB/s per GPU. The GB200 NVL72 rack connects 72 Blackwell GPUs via NVLink 5.0 into a single domain with 130 TB/s of NVLink bandwidth in total, 1.8 TB/s for each of the 72 GPUs. This enables tensor parallelism across the entire rack, not just within a single node, fundamentally changing the TP/PP/DP decomposition strategy.

**Strategy:** Tensor parallelism on NVLink intra-node (or intra-rack on NVL72). Pipeline and Data parallelism on InfiniBand/Ethernet inter-node.

### Communication-to-Computation Ratio

70B model, gradients 140GB FP16. InfiniBand 50 GB/s: communication ~5.6 seconds. If forward+backward is 10 seconds: overhead 36%, efficiency 64%. If 3 seconds: overhead 65%, efficiency 35%.

**Improvement:** increase batch, overlap, gradient compression, accumulation, faster interconnect, FSDP instead of DDP.

**Rule:** for >80% efficiency, communication must take <20% of time.

### Gradient Accumulation

Accumulating gradients across N micro-batches, then a single synchronization. Communication reduced Nx.

Effective batch = micro_batch x accumulation x num_gpus. Equivalent to a large batch. Scale LR accordingly.

## Strategy Selection

### Decision Framework

**Model size vs memory:**
- 7B parameters: ~112GB of weights, gradients, and AdamW states at 16 bytes per parameter, before activations. That exceeds one 80GB GPU, so plain DDP needs an 8-bit optimizer or ZeRO-1/2 sharding; FSDP fits it comfortably on 8 GPUs.
- 70B parameters: ~1.1TB. Sharding across many GPUs required (FSDP/Tensor/Pipeline).

**Topology:**
- Single node 8 GPU NVLink: TP=8 or TP=2-4 + DP.
- Multiple nodes InfiniBand: TP intra-node, DP/PP inter-node. TP=8 x DP=16 = 128 GPUs.
- Cloud Ethernet: FSDP or Pipeline.

**Batch size:**
- Training: large batches, aggressive accumulation, pipeline bubble 10-20% acceptable.
- Inference: latency is critical, Tensor Parallelism preferred over Pipeline.

**Architecture:**
- Transformer: suitable for Tensor and Pipeline.
- MoE: Expert Parallelism + TP/PP for dense layers.
- Long sequences: Sequence or Context Parallelism, once one sequence's activations outgrow a single GPU.

### Typical Configurations

**Under 5B parameters:** Pure DDP on 8-64 GPUs, as long as the full training state and the activations fit on one GPU.

**5-10B parameters:** FSDP, or DDP with ZeRO-1/2 sharding or an 8-bit optimizer, as the 7B case above shows.

**10-70B parameters:** FSDP (ZeRO-3) or TP=4-8 intra-node + DP inter-node. Example: TP=8 x DP=64 = 512 GPUs.

**100B-1T parameters:** 3D Parallelism. TP=8 x PP=8-16 x DP=16+. Example: TP=8 x PP=16 x DP=16 = 2048 GPUs for a 500B model.

**MoE trillions of parameters:** Expert Parallelism + TP for dense. 64 experts on 64 GPUs + TP=4 = 256 GPUs.

**Long context 64K-1M tokens:** SP=4 x TP=8 x DP=8 = 256 GPUs.

### Anti-patterns

**Tensor Parallelism over slow interconnect:** TP=8 across different nodes via Ethernet. AllGather/AllReduce on every layer, latency dominates, GPUs wait 80% of the time.

**Small batch with large DP:** Global batch 64 on 128 GPUs = 0.5 samples/GPU. Communication overhead dominates, efficiency <20%.

**Incorrect topology groups:** TP group contains GPUs from different nodes. Communication over slow inter-node instead of NVLink.

**Pipeline with few micro-batches:** 16 stages, 4 micro-batches. Bubble = 15/4 = 375% overhead.

**Gradient accumulation when batch fits:** Adds overhead without benefit. Use maximum batch without accumulation.

## Key Takeaways

Distributed training is a necessity for modern AI.

**Data Parallelism: always start here.** DDP is simple and efficient while the full training state fits on one GPU, under 5B parameters on an 80 GB card with AdamW. 80-95% efficiency with good interconnect.

**Model Parallelism only when necessary.** Tensor intra-node on NVLink, Pipeline inter-node, FSDP, middle ground.

**Communication is the bottleneck.** Minimize volume and hide latency behind computation.

**Topology determines strategy.** Match parallelism to physical topology. Tensor on Ethernet: anti-pattern.

**Context Parallelism for long sequences.** DeepSpeed Ulysses and Ring Attention split one sequence across GPUs when its activations outgrow a single GPU. Ulysses' AllToAll tends to win on fast interconnects, but its degree cannot exceed the head count, Ring Attention scales further, and which is faster depends on topology, head count, and sequence length. Advertised context can exceed trained context: Llama 4 Scout trained at 256K and reached its 10M window through length generalization.

**NVLink 5.0 changes the topology calculus.** With 1.8 TB/s per GPU and NVL72 rack-level NVLink domains, tensor parallelism extends beyond single nodes.

**Start simple, scale complexity.** DDP, then FSDP, then Tensor, then Pipeline, then 3D, then +CP. Each step adds complexity.

**Measure, don't guess.** Profile communication overhead, scaling efficiency, GPU utilization.
