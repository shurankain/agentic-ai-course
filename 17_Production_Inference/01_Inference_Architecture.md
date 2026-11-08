# Production Inference Architecture

## LLM Inference Characteristics

LLMs generate text token by token. Each new token requires a full forward pass through the model. A 500-token response requires 500 sequential forward passes.

Key challenges:
- **Sequential dependency:** tokens cannot be generated in parallel
- **Variable output length:** response length is unknown in advance
- **KV-cache explosion:** intermediate states grow with each token
- **Bottleneck: memory bandwidth:** memory reads dominate over computations

## Prefill and Decode Phases

**Prefill (prompt processing):**
All input tokens are processed in parallel. A compute-intensive phase with a large number of matrix multiplications. Generates the initial KV-cache.

**Decode (token generation):**
Each token is processed sequentially. A memory-intensive phase: attention requires reading the entire KV-cache. Low arithmetic intensity makes the GPU memory-bound.

Decode is critically slow: for a single token at context length N, the entire KV-cache of size N x hidden_size x 2 elements must be read, performing only 2 x N x hidden_size operations. In FP16 that is about 0.5 operations per byte read, while a GPU with 3 TB/s memory bandwidth and 1000 TFLOPS needs about 330 to keep its compute busy, so it uses well under 1% of its potential.

## KV-Cache

**Why it is needed:**
Without caching, each new token would require recomputing attention for all previous tokens: quadratic complexity. KV-cache stores the Key and Value vectors of already processed tokens for reuse.

**Size:**
Formula: 2 x num_layers x num_heads x head_dim x seq_len x batch_size x bytes_per_element

For LLaMA-70B with MHA (80 layers, 64 KV heads, head_dim=128, FP16), worst case without GQA:
- 1 token = 2.62 MB
- 4K context = 10.7 GB
- 128K context = 343 GB (larger than the model itself ~140 GB!)

*Note:* In practice, LLaMA-2-70B and later models use GQA (8 KV heads instead of 64), reducing these numbers by ~8x, see below.

**Grouped-Query Attention (GQA):**
Heads are grouped, with each group having its own K,V. LLaMA-2 70B uses 8 KV heads with 64 query heads: an eightfold cache reduction. Modern models use GQA as a standard.

## Throughput vs Latency

**Metrics:**
- **TTFT:** time to first token (prefill)
- **ITL:** inter-token latency (decode)
- **Throughput:** tokens/second or requests/second

**Trade-off:**
Larger batch size increases throughput but degrades latency and requires more memory. The choice depends on the scenario:
- Real-time chat: small batch, low latency
- Batch processing: large batch, high throughput
- API service: dynamic batching

**Latency as a product tier.** Providers began selling this trade-off directly rather than leaving it to the deployer. OpenAI previewed **Ultrafast** on August 13, 2026: GPT-5.6 Sol served on Cerebras hardware at a claimed 14x standard speed and up to 750 output tokens per second, with no public SLA, pricing, or capacity guarantee at announcement.

The mechanism is less interesting than the packaging. One quality class can be sold as three tiers, batch, interactive, and ultra-low-latency, at different prices, and that maps onto how differently workloads value a second. An incident-response copilot, a live coding assistant, and a voice loop are latency-bound in a way a nightly summarization job is not, and paying frontier latency prices for the batch job is pure waste.

If you route across models (Module 03, Resource Optimization), latency tiers belong in the routing decision alongside quality and cost, together with the burst capacity you can actually get and the fallback you are willing to accept when the fast tier is unavailable.

**Continuous batching:**
Requests are added to and removed from the batch dynamically. A completed request frees up space immediately. Maximum GPU utilization. All modern inference engines use continuous batching.

## Request Scheduling

**FCFS (First-Come-First-Served):**
Simple, but a long request blocks shorter ones (head-of-line blocking).

**Shortest Job First:**
Optimizes average latency, but response length is unknown in advance: heuristics are needed.

**Priority-based:**
Different priority levels for different clients or request types.

**Preemption:**
Interrupting a current request to process a higher-priority one. vLLM supports this via swapping KV-cache to CPU or recomputation.

## Inference Architecture Taxonomy

Not all inference workloads are the same. The right architecture depends on volume, latency requirements, data sensitivity, and budget. Seven deployment patterns follow, from a hosted API to disaggregated serving.

**Cloud API (OpenAI, Anthropic, Google, DeepSeek):** No infrastructure to manage. Pay per token. Fastest time-to-production. Best for: prototyping, low-to-medium volume, when frontier model quality is needed, when operational simplicity matters. Limitations: data leaves your infrastructure, cost unpredictable at high volume, provider outages affect you directly, rate limits constrain burst capacity.

**Self-hosted single-GPU:** One GPU, one model, one process: a serving engine such as vLLM or SGLang running a small or mid-size model, often quantized to INT4. Suitable for low traffic, development, and privacy-sensitive workloads. A single 80 GB card holds a 70B model at INT4 with about 45 GB left, enough KV cache for about 30 conversations at 4K tokens and for none at 128K (see How Many Users Fit on One GPU below). Cost is a fixed rental or amortized purchase, predictable regardless of traffic.

**Self-hosted multi-GPU (tensor parallelism):** The model is distributed across GPUs via tensor parallelism. Each layer is split across devices. Required for models that do not fit in a single GPU's memory (70B+ in FP16). Minimal per-request latency, but throughput does not scale linearly: NVLink communication adds overhead. Cost is fixed and grows with the GPU count.

**Serverless inference (SageMaker Endpoints, Vertex AI, Replicate):** Managed infrastructure with auto-scaling, including scale-to-zero. You deploy a model, the platform handles scaling, load balancing, and GPU management. Best for: variable-load workloads where maintaining always-on GPUs is wasteful, when operational overhead must be minimized. Limitations: cold start latency (30-120 seconds for GPU initialization), limited model customization, vendor lock-in.

**Edge inference (on-device):** Models running on user devices, laptops (Apple Silicon with MLX), phones, IoT devices. Ollama or MLX on a laptop with large unified memory. Best for: privacy-critical applications where data cannot leave the device, offline scenarios, ultra-low latency (no network round-trip). Limitations: model size constrained by device memory, no access to frontier-quality models, inference speed limited by consumer hardware.

**Multiple replicas (data parallelism):** Independent model copies behind a load balancer. High throughput, fault tolerance, linear scaling. The production standard for self-hosted inference at scale.

**Disaggregated serving:** Prefill and decode on separate GPU pools. Prefill is compute-intensive and decode is memory-bandwidth-intensive, and on one GPU they interfere: a long prefill stalls every decode step in the batch. Splitting them lets each pool be sized and configured for its phase, at the cost of moving the KV cache between pools over a fast interconnect. The research results set the expectation. DistServe (Zhong et al., OSDI 2024, arXiv 2401.09670) served up to 7.4x more requests within both time-to-first-token and per-token latency targets than colocated systems, and Splitwise (Patel et al., ISCA 2024, arXiv 2311.18677) reported 1.4x the throughput at 20% lower cost. The gain comes from strict latency targets and long prompts at scale; a small deployment with short prompts gains little and pays for the transfer. By 2026 the major open-source engines and NVIDIA's Dynamo framework, introduced in March 2025, supported disaggregation, and in March 2026 AWS and Cerebras announced a system that splits the phases across vendors, with Trainium chips for prefill and Cerebras wafer-scale engines for decode. Module 17, SGLang and Alternatives covers the engine side.

| Pattern | Latency | Cost | Ops Complexity | Data Privacy | Best For |
|---------|---------|------|---------------|-------------|----------|
| Cloud API | Low | Per-token | Minimal | Low (data leaves) | Prototyping, medium volume |
| Single GPU | Low | Fixed | Low | High | Dev, small models, privacy |
| Multi-GPU TP | Lowest | Fixed (high) | Medium | High | Large models, low-latency |
| Serverless | Variable (cold start) | Per-use | Low | Medium | Variable load |
| Edge | Lowest (no network) | Device cost | Low | Highest | Offline, on-device |
| Multi-replica DP | Low | Fixed (scales) | Medium | High | High throughput |
| Disaggregated | Low | Optimized | High | High | High volume, cost-critical |

## The Request Lifecycle

Understanding what happens between "user sends a prompt" and "user receives a response" is essential for identifying optimization opportunities. Each stage contributes latency, and the slowest stage determines the user experience.

**1. Input processing.** The user's text is received via HTTP/WebSocket. The prompt is assembled: system prompt + conversation history + user message + tool descriptions. Token count is estimated for routing decisions (does this fit the context window? which model tier?).

**2. Tokenization.** The assembled prompt is converted from text to token IDs using the model's tokenizer (BPE). This is CPU-bound and fast (<10ms for most prompts). Token count determines cost and whether the prompt fits the model's context window.

**3. Prefill (prompt processing).** All input tokens are processed in a single forward pass through the model. Compute-intensive: matrix multiplications across all layers. Generates the initial KV-cache: the key and value vectors for every input token at every layer. Latency grows roughly linearly with input length, a little faster at the top of the range, and in proportion to model size: prefill costs about 2 x parameters x input tokens floating-point operations before the attention term. A 4K-token prompt is about 57 TFLOP on a 7B model, at least 0.18 seconds at an A100's 312 TFLOPS BF16 peak, and about 570 TFLOP on a 70B model, which needs more than one such GPU to hold its weights. This is the phase where prompt caching saves time: if the prefix matches a cached KV-cache, only the new tokens need prefill.

**4. Decode (token generation).** Tokens are generated one at a time, autoregressively. Each token requires reading the entire KV-cache (memory-bound) and performing a small amount of computation. Inter-token latency (ITL) is typically 20-50ms per token on modern hardware. For a 500-token response: 10-25 seconds of decode time. This is where speculative decoding helps: a smaller draft model generates candidate tokens in bulk, and the main model verifies them in parallel.

**5. Detokenization and delivery.** Token IDs are converted back to text. For streaming responses, each token is sent to the client as it is generated (via SSE or WebSocket). For non-streaming, the complete response is assembled and returned. Post-processing may include: content filtering, structured output validation, tool call extraction.

**Optimization opportunities by stage:** Tokenization (negligible). Prefill (prompt caching, whose saving depends on how often a prefix is reused, as worked out in Module 01, LLM Providers and APIs). Decode (speculative decoding: faster at small batch sizes, little or no gain at large ones; KV-cache quantization: more concurrent requests). Delivery (streaming: perceived latency reduction).

## How Many Users Fit on One GPU

The KV-cache formula above is not trivia. It is the capacity model, and it answers the question every deployment eventually asks: how many concurrent users does this box hold before requests start queueing?

Work it in three steps. **Subtract the weights first.** An 80 GB A100 serving a 70B model in FP16 gives up about 140 GB, so the model does not fit at all and you are already in multi-GPU territory. Serve the same model at INT4 and the weights drop to roughly 35 GB, leaving about 45 GB on the card. **Reserve for activations and fragmentation**, conventionally 10% to 15%, which leaves around 38 GB of usable cache.

**Then divide by the per-request cache.** With GQA at 8 KV heads, 80 layers, head dimension 128, and FP16, one token costs about 328 KB. A 4K-token conversation therefore holds about 1.3 GB of cache, and 38 GB divided by 1.3 GB is roughly 29 concurrent conversations. Push the same users to 32K context and each one costs about 10.5 GB, so the card holds three. The context length in your product specification is a capacity decision wearing different clothes.

Three consequences follow, and they are the reason to do this arithmetic before choosing hardware rather than after.

Concurrency is set by the cache, not by compute. The GPU in the example above is idle most of the time in decode, and adding a faster GPU with the same memory changes nothing about how many users fit.

Quantizing the KV-cache buys concurrency at a fixed quality cost, and it buys more than quantizing the weights does once the weights already fit. FP8 cache halves the per-request figure, taking the 4K example from 29 concurrent conversations to about 58.

And a long-context feature is a capacity cut. On the hardware above, one 128K conversation needs about 43 GB of FP16 cache against 38 GB free, so it does not fit at all, and an FP8 cache gets it to one user per GPU. That is a pricing decision, and it belongs in the conversation before the feature ships. Module 17, Long Context Inference covers what to do when you need it anyway.

## Setting the Numbers That Matter

TTFT, ITL, and throughput are the three metrics, and a deployment that has not decided which one it optimizes will optimize none of them. Three rough targets, worth adjusting to your own product rather than adopting as law.

Under about 200 ms, time to first token feels immediate, and up to about a second it feels responsive. Beyond two seconds users start checking whether the page is broken, which is why streaming exists: it converts a five-second wait into a 500 ms wait followed by visible progress.

Inter-token latency matters against reading speed. A person reads at roughly 5 to 10 tokens per second, so anything under about 100 ms per token already outruns the reader and further gains are invisible in a chat product. In a coding assistant that emits a whole file the user does not read line by line, the same improvement is worth real money.

Throughput is the one to optimize when nobody is watching in real time. Batch classification, nightly summarization, and evaluation runs should use the largest batch that fits, accept the latency, and buy back the cost.

## Key Takeaways

1. **Decode is memory-bound, and that governs everything downstream.** Reading the whole KV-cache to produce one token puts arithmetic intensity near the floor, so a GPU rated at 1000 TFLOPS delivers well under 1% of it. Faster arithmetic does not help; fewer or smaller memory trips do.

2. **Prefill and decode are different workloads sharing a device.** Prefill is compute-bound and parallel, decode is memory-bound and sequential. Disaggregated serving gives each its own pool; in the DistServe study that served up to 7.4x more requests within latency targets, a gain that belongs to large deployments with strict targets and long prompts.

3. **KV-cache size is the capacity model.** Subtract weights, reserve 10% to 15%, divide by per-request cache. That gives concurrent users directly, and it shows why a 128K context option can cut a card from 29 concurrent conversations to none in FP16, or one with an FP8 cache.

4. **Continuous batching is not optional.** Static batching holds the whole batch until the slowest request finishes; continuous batching frees each slot on completion. Every serious engine does this, and the gap against static batching is large enough that nothing else you tune will close it.

5. **Pick one of TTFT, ITL, and throughput per workload.** Interactive work optimizes the first two and pays in throughput; batch work does the reverse. Latency tiers sold as products are this same trade-off priced by the provider, so route to them by workload rather than buying the fast tier for everything.

6. **Choose the architecture from volume, sensitivity, and budget, in that order.** Cloud API until volume makes cost unpredictable, self-hosted when data cannot leave or the bill justifies the operations burden, edge when the network round-trip is the problem.
