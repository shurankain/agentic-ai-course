# PyTorch FSDP2: The Modern Standard

## Evolution from DDP to FSDP

DDP replicates the full model on each GPU. For a 10 GB model on 8 GPUs, 80 GB is required, even though 10 GB total would suffice.

FSDP eliminates redundancy through sharding. Each GPU stores only a portion of the parameters. For a 70B model on 8 GPUs: instead of 560B parameters total, we store 70B, approximately 9B per GPU.

FSDP2 (2024): a redesigned version built on DTensor with per-parameter sharding. Its measured gains over FSDP1 are modest (see Performance below). The often-quoted 28.54% memory reduction and 68.67% throughput gain belong to SimpleFSDP, a compiler-based variant, measured against eager FSDP2 (arXiv 2411.00284).

## How FSDP Works

### Sharding: Divide and Conquer

For a model with N parameters on W workers: each stores N/W parameters.

**Forward pass:**
1. AllGather collects all shards of a layer's parameters
2. Each worker performs forward on its data
3. Collected parameters are freed immediately after computation

**Backward pass:**
1. AllGather of parameters for gradient computation
2. Gradients computed locally
3. ReduceScatter of gradients: each worker receives aggregated gradients only for its portion
4. Temporary parameters are freed

**Pattern:** gather, then compute, then free for each layer. At peak memory: one layer's parameters in full + sharded remainder. A transformer block in a 70B model holds under 1B parameters, about 0.86B in Llama 2 70B (80 blocks of hidden size 8192 in Meta's released configuration), so on 8 GPUs the peak is about 9.6B parameters instead of 70B, or about 10.5B while the next block is prefetched.

### Three Levels of Sharding

These are FSDP1's strategy names. FSDP2's fully_shard has no strategy setting: resharding parameters after forward behaves like FULL_SHARD, keeping them unsharded until backward behaves like SHARD_GRAD_OP, a two-dimensional device mesh gives hybrid sharding, and an unsharded replica is plain DDP.

**FULL_SHARD (ZeRO-3):** Sharding of parameters, gradients, optimizer states. A 70B model carries about 1.1TB of parameters, gradients, and AdamW states. FULL_SHARD splits that to ~140GB per GPU on 8 GPUs (still too much for 80GB cards) and ~17.5GB per GPU on 64. Requires AllGather on each forward/backward.

**SHARD_GRAD_OP (ZeRO-2-like):** Gradients and optimizer states sharded. Parameters are gathered for the forward pass and stay unsharded through the backward pass, so backward needs no second AllGather. Peak memory is ~260GB per GPU for the 70B model on 8 GPUs (140 GB of full BF16 weights plus an eighth of the gradients and optimizer states). Balance of memory and speed.

**NO_SHARD:** Equivalent to DDP. For debugging and comparison.

**Recommendation:** FULL_SHARD for LLMs on NVLink/InfiniBand: memory savings are critical for increasing batch size.

### Unit of sharding

FSDP splits the model into "units", groups of parameters that are sharded and gathered together.

- Units too large: few AllGather calls, but peak memory approaches the full model.
- Units too small: many AllGather operations with small volumes, overhead from launching operations.

**Best practice for Transformers:** one unit = one transformer block. Sufficient size for efficient AllGather (about 0.2B parameters per block in Llama 2 7B and 0.86B in Llama 2 70B), logical grouping, predictable memory footprint.

## FSDP2: Improvements

**Simplified API:** Composable approach via the fully_shard function applied to submodules. Explicit control, composability with torch.compile, simplified debugging, less boilerplate code.

**DTensor integration:** Built on DTensor for consistent semantics, integration with tensor parallelism, inspection and debugging.

**Performance:** Optimized AllGather, aggressive prefetching of next layer's parameters, reduced CPU overhead, aggressive buffer deallocation. On Llama 2 7B the TorchTitan authors measured about 7% lower GPU memory and 1.5% higher throughput than FSDP1 (Liang et al., arXiv 2410.06511). The larger gains are composability and more predictable memory.

## Mixed Precision Training

Mixed precision scheme:
- FP32 weights (master weights)
- Forward/backward FP16/BF16
- Gradient accumulation and optimizer updates FP32

**Advantages:** activations take half the memory, matmuls run on tensor cores, often about twice as fast end to end as FP32 training and less against TF32, and FP32 updates preserve precision.

**BFloat16 vs FP16:**
- FP16: 5-bit exponent, overflow/underflow, requires gradient scaling.
- BFloat16: 8-bit exponent (same as FP32), resistant to overflow, no scaling required.

BFloat16 is the de facto standard for LLMs.

## Activation Checkpointing

Activations for deep models consume more memory than parameters. An LLM with 32 layers, batch 32, sequence 2048, hidden 4096: ~50 GB activations vs about 14 GB of parameters, gradients, and optimizer state per GPU (a model of this shape is about 7B, sharded with FSDP on 8 GPUs).

**Checkpointing strategy:** Save only the inputs of checkpointed layers, recompute activations during backward from the last checkpoint.

Typical strategy: checkpoint every transformer layer. For example, a model whose full activations take about 50 GB at a given batch and sequence length might store about 1.5 GB of layer inputs instead.

**Trade-off:** about a third more compute (the forward pass runs twice), and the freed memory allows a larger batch, by a factor that depends on how much of memory the activations took. Often the difference between "fits" and "OOM".

## Memory Estimation

Formula for FSDP FULL_SHARD:

Memory per GPU ~ (Params/N_GPUs) x bytes x multiplier + activations + buffers

- Params/N_GPUs: even distribution
- bytes: 2 for BF16
- multiplier: 8 (BF16 parameters and gradients plus FP32 master weights and two Adam moments, 16 bytes per parameter in total)
- activations: depend on batch and checkpointing
- buffers: ~5-10% of parameters

**Example 70B on 8xA100-80GB:**
- Parameters and states: 70B/8 x 2 x 8 = 140 GB
- Activations (batch 16, seq 2048, checkpoint): ~20 GB
- Buffers: ~5 GB
- Total: ~165 GB: does not fit

Solution: shard across more GPUs (16 GPUs bring the states to 70 GB, 32 to 35 GB), or add CPU offload or an 8-bit optimizer. Smaller batches alone cannot close a gap that is mostly optimizer state.

## Debugging FSDP

**Verify sharding:** ensure modules are sharded correctly.

**Monitor memory:** torch.cuda.max_memory_allocated() after warm-up, compare with theoretical calculation.

**Common issues:**
- OOM: reduce batch, enable checkpointing, verify sharding
- Slow training: NCCL backend, interconnect speed, ensure sufficient batch size
- Numerical instability: mixed precision config, gradient reduction in FP32, gradient clipping

## Key Takeaways

FSDP2 is the modern standard for large models in PyTorch.

**Sharding eliminates redundancy.** Distributed storage with temporary gathering.

**Trade-off: memory vs communication.** FULL_SHARD saves memory, requires more AllGather.

**Mixed precision essential.** BF16 for compute, FP32 for critical operations.

**Checkpointing enables larger batches.** Recomputation is cheaper than OOM.

**Proper wrapping matters.** One unit per transformer layer is a good starting point.
