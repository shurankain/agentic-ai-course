# Inference Cost Optimization: Strategies for LLM Serving

## LLM Inference Economics

Inference is a large recurring expense. A single long-context request to a mid-tier hosted model can cost several cents, and one to a frontier model can cost dollars. At millions of requests per day, costs reach hundreds of thousands of dollars per month.

**Cost Structure:**

GPU compute is the primary expense. Rental prices rank by generation and memory: newer GPUs with more memory rent for more per hour, older generations get cheaper as successors arrive, and hyperscalers charge more than dedicated GPU clouds for the same card. Read current hourly rates from the providers' price pages when you build a model, and compare GPUs by cost per token on your own workload, since a faster card can cost more per hour and less per token.

The conversion from an hourly price to a per-token cost is simple arithmetic. Divide the hourly price by the tokens the GPU produces in an hour at your batch size. At an illustrative $4 per GPU-hour and 1,000 tokens per second of aggregate throughput, a GPU produces 3.6M tokens an hour, about $0.0011 per 1,000 tokens; at 100M tokens per day that is roughly $3,300 a month of compute.

Memory limits model size and batch size. Networking in multi-GPU adds 10-20%. Storage negligible.

**Treat hourly rates as the least stable line in your model.** During 2026 memory became the binding cost: contract prices for conventional DRAM rose about 93-98% in the first quarter of 2026 alone (TrendForce, June 1, 2026), as memory makers moved wafers toward high-bandwidth memory for AI accelerators. Accelerator rental prices lag that move rather than escaping it. Two practical consequences. A twelve-month cost projection built on today's rates needs a sensitivity band rather than a point estimate, and any optimization that cuts memory footprint, meaning quantization, KV-cache compression, and paged attention, now buys more than it did when memory was cheap. Module 15, GPU Architecture covers the shift to memory as the scarce input.

**Metrics:**

Cost per token (separate input/output). Cost per request (look at p50, p90, p99, not just average). GPU utilization (target >70%). Throughput per dollar (tokens/second/$).

### Write Cost Models in Ratios

Every absolute price in this lesson has a shelf life measured in months. Every ratio in it has held across several rounds of cuts. That difference should shape how you write a cost model, and it is a rule worth applying beyond this course.

Use a ratio wherever the question is relative. How much more does the frontier tier cost than the high-volume tier, what fraction of the bill is output tokens, how much cheaper is a self-hosted GPU-hour than the equivalent API call, where does a self-assembled stack overtake a managed one. Those answers survive a price cut, and a model built from them still works after the rate card changes.

Use absolute numbers only where the reader has to size something: a monthly budget, a hardware purchase, a break-even point. When you do, date the figure in the text and name the tier it came from, so the next reader can tell at a glance whether it is still worth trusting. An undated dollar figure in a cost model reads as current forever.

The practical test: if a provider halved its prices tomorrow, would this sentence become wrong? If yes, it needs a date. If no, it is a ratio and it is doing its job.

## Spot Instances: Discounts with Interruption Risk

**What they are:**
Unused compute capacity at a discount that varies by provider, region, GPU type, and month. Providers advertise discounts of up to about 90% against on-demand. For GPUs in high demand the discount and the availability are much lower, so check current prices and interruption rates for the instance type you need.

An illustrative calculation: at $4 an hour on-demand and $1 an hour spot, an instance running around the clock saves about $26K a year, before the cost of interruptions.

Catch: instances can be reclaimed with as little as 30 seconds' notice on some providers and two minutes on AWS.

**When suitable:**
Batch processing (progress checkpointing), development/testing, async workloads, mixed architectures (spot for burst on top of on-demand baseline).

**NOT suitable:**
Real-time API with strict SLA, stateful long-running connections, mission-critical inference.

**Strategies:**

Checkpointing for batch, saving every N batches, resuming from checkpoint. The overhead is the time spent writing checkpoints plus the work lost since the last one at each interruption, and the saving is the spot discount net of that overhead.

Mixed fleet: 2-3 on-demand baseline + 5-10 spot burst. On spot preemption, on-demand absorbs load.

Multi-region/multi-zone deployment: diversification reduces risk.

Fallback on spot loss, switching to smaller model or queue.

## Cascading Models

**Concept:**
Not all requests require a large model. Simple questions: small model (fractions of a cent). Complex ones: large model.

Router directs by complexity:
- Tier 1 (7B): simple factual questions
- Tier 2 (13-30B): general-purpose, moderate complexity
- Tier 3 (70B+): complex reasoning, code generation

**Routing strategies:**

Rule-based: heuristics by length, keywords, patterns. Zero latency, deterministic, but not always accurate.

Model-based: lightweight classifier predicts complexity. More accurate than rules when trained on labeled traffic, at the cost of one classifier call per request. Compare both on a labeled sample.

Confidence-based: attempt small model, fallback to large if confidence is low (via logprobs). Adaptive, but two inference calls for some.

**Cost savings, an illustrative calculation:**

Traffic: 60% simple (7B), 30% medium (13B), 10% complex (70B).

Without cascading: 100K requests/day x $0.01 = $1000/day = $30K/month.

With cascading: 60K x $0.001 + 30K x $0.003 + 10K x $0.01 = $250/day = $7.5K/month.

Savings: 75%.

Trade-offs: complexity, potential quality degradation, and the latency of the classifier or of a fallback call.

**Optimization:**
Monitor routing accuracy (if >20% negative feedback, router is too aggressive). A/B testing quality. Dynamic thresholds based on load.

**Two costs a naive router misses.** The first is cache invalidation: switching models mid-session can drop the prompt cache, and on a long agentic session that loss can exceed the per-token saving that motivated the switch. Count it in the cost function. The second is retries. A cheaper model that needs two extra attempts is not cheaper, so the unit to optimize is **cost per accepted result**, not cost per token or per call.

That second point generalizes past routing. Every economy in this chapter should be measured against accepted results, because quantization, a smaller model, and a shorter context all buy their savings with some probability of a rerun. A comparison denominated in tokens hides exactly the failure mode that makes the cheap option expensive.

Cursor's account of its production router, published in August 2026, reports 41% to 68% cost reductions at equal or better satisfaction. Module 03, Resource Optimization covers its design, its training label, and the reasons to treat its percentages as specific to a coding product.

## Right-Sizing Infrastructure

**GPU selection:**

Do not overpay. Match GPU to workload.

Llama 7B: a T4 or an L4 is adequate, and an A100 is overkill. Single-user decode is bound by memory bandwidth, and the two cards are close on it (320 GB/s for the T4, 300 GB/s for the L4, per NVIDIA's specifications), so a 7B model in FP16, about 14 GB of weights, tops out near 21-23 tok/s on either, and INT8 or INT4 weights raise that ceiling in proportion.

Llama 70B: an A100-40GB will not fit. One A100-80GB (8-12 tok/s) works with quantization, and one H100 (15-20 tok/s) is faster; whether it is cheaper per token depends on the rental gap between the two at the time you buy.

Anti-patterns: 7B on H100 (10x overpaying), A100-80GB instead of A100-40GB for models <40GB, multi-GPU without tensor parallelism.

**Instance right-sizing:**

CPU bottlenecks, preprocessing can be limiting. If GPU utilization <60% at full load, the problem is CPU. More vCPUs or optimize preprocessing.

Memory requirements: insufficient RAM leads to swapping. Rule of thumb: RAM at least the model size plus headroom. For Llama 70B FP16: 140GB model + 50GB overhead = 190GB+ RAM, an illustrative figure to check against peak host memory during a cold start.

Network bandwidth: multi-GPU requires high bandwidth. Monitor utilization, if >80% network-bound.

Monitoring: GPU utilization target >70%. CPU 50-70%. Memory <80%.

**Batch size optimization:**

Larger batch to higher throughput, but higher latency. The trade-off depends on the use case.

Llama 13B on A100, an illustrative profile with per-step latency derived from throughput (batch / tokens per second): batch 1 (50 tok/s, 20ms), batch 4 (180 tok/s, about 22ms), batch 16 (500 tok/s, about 32ms), batch 64 (800 tok/s, 80ms). From batch 1 to 64 each user's tokens arrive four times more slowly while aggregate throughput grows sixteen times.

Typical starting points: real-time chat at batch 1-4, document processing at 16-64, async API at 8-16.

Dynamic batching: collect up to max_batch_size or timeout (50ms). Low traffic: smaller batches (low latency), high traffic: larger (high throughput).

Cost impact: in memory-bound decode, a larger batch spreads each weight read over more tokens, so cost per token falls steeply with batch size until compute becomes the limit. Measure the curve for your model and GPU.

## Autoscaling

**Metrics-based (reactive):**

GPU utilization: scale up >80% for 3-5 min, scale down <40% for 10-15 min. Asymmetric timings: fast up, slow down.

Queue depth: if estimated wait time > target latency, scale up. More direct link to user experience.

Custom metrics: requests/sec, latency, error rate via Kubernetes HPA + Prometheus.

**Predictive (proactive):**

Traffic patterns are predictable (daily/weekly cycles). Train time-series model (ARIMA, Prophet, ML) on historical data. Predict load 15-30 min ahead, scale in advance. Zero latency spike.

Challenges: prediction errors. Combine predictive + reactive: predictive for baseline, reactive for spikes.

**Scale-to-zero:**

For irregular usage, complete shutdown when no traffic. The saving equals the share of hours with no traffic: a staging environment used 8 hours a day saves about two-thirds, an internal tool used one hour a day more than 95%.

Trade-off: cold start latency 30-90 sec. Mitigation: keep-warm requests, gradual scale-down, pre-warming.

Best for dev/staging/internal tools. Not for production APIs with SLA.

## Monitoring and Budgeting

**Key metrics:**

Cost: per 1K tokens (input vs output), per request (p50/p90/p99), daily/weekly/monthly spend, by customer/feature. The figure that decides whether a workload pays is the cost per accepted task, which Module 03, Resource Optimization defines: every cost of the workload divided by the tasks that met their acceptance criteria.

Efficiency: GPU utilization (>70%), throughput per GPU, cost vs baseline, cache hit rate (>50% good, <20% not worthwhile).

**Alerting:**

Cost anomalies: daily spend >120% of 7-day average, cost per request >150% baseline, customer spend >$X threshold.

Performance: GPU utilization <50% for 30+ min, latency >2x normal, error rate >5%.

Budget: 70% daily budget warning, 90% critical, 100% rate limiting or fallback.

**Budget controls:**

Hard limits: max requests per period, max tokens per request, spend caps per customer, total budget cap.

Soft limits: warning at 70%, degraded service at 85%, queue prioritization.

Graceful degradation: Normal, then 70% warnings, then 85% aggressive cascading, then 95% queue/rate limiting, then 100% free tier disabled.

## Serving MoE Models

Mixture-of-Experts (MoE) models like DeepSeek V3 (671B total, 37B active), Mixtral 8x22B, and Llama 4 Maverick require specialized serving strategies because their total parameter count far exceeds what's needed per inference.

**Memory vs. compute tradeoff:** An MoE model's full weights must fit in memory (DeepSeek V3: ~670GB in INT8), but only a fraction activates per token (37B for DeepSeek V3). This means high memory requirements but lower per-token compute than a dense model of the same total size.

**Serving strategies:**

**Tensor parallelism across GPUs:** Distribute the full model across multiple GPUs. For DeepSeek V3 in INT8 (about 671 GB of weights): a single 8x H200 node (1.1 TB), or two 8x A100 80GB nodes once KV-cache is counted. Expert layers are distributed so each GPU holds a subset of experts, with all-to-all communication during expert routing.

**Expert offloading:** Keep inactive experts on CPU/NVMe and load them on demand. Cuts GPU memory sharply, by an amount set by how many experts stay resident, but adds latency per token. Viable for batch or latency-tolerant workloads. llama.cpp, for example, can keep a model's expert weights in CPU memory while the rest of the model runs on the GPU.

**Quantization is highly effective for MoE:** Since most parameters are expert weights that activate sparsely, aggressive quantization (INT4, even INT2 for inactive experts) has less impact on quality than for dense models. DeepSeek V3 in INT4 (about 335 GB) fits on one 8x A100 80GB node with room left for KV-cache, at minimal quality loss.

**KV-cache considerations:** MoE models with MLA (Multi-head Latent Attention, used by DeepSeek V3) compress the KV-cache: DeepSeek-V2's report equates its cache to grouped-query attention with 2.25 groups, which in that configuration is about 57 times smaller than standard multi-head attention. This partially offsets the high parameter memory. For MoE models without MLA (Mixtral), KV-cache follows standard sizing.

**vLLM and SGLang support:** Both support MoE model serving with tensor parallelism. vLLM's V1 engine added optimized MoE routing kernels. SGLang supports expert parallelism (EP) for distributing experts across GPUs independently of tensor parallelism.

**Practical guidance:** For models <100B total params (Mixtral 8x7B): standard serving, 1-2 GPUs. For 100B-700B total (Mixtral 8x22B, DeepSeek V3): multi-GPU tensor parallelism + quantization. For cost optimization: expert offloading trades latency for GPU memory.

## Prompt Caching Economics

For API-based inference (as opposed to self-hosted), **prompt caching** is one of the highest-impact cost optimizations, and it requires no code changes beyond structuring prompts correctly.

**How it works:** LLM providers cache the KV-cache for the prefix (identical initial portion) of your prompt. If the same prefix appears in the next request, the cached KV-cache is reused, and the provider charges a discounted rate for the cached tokens.

**Provider economics.** Four parameters decide whether caching pays on a session: the discount on cached input, the minimum prefix length that can be cached, how long an unused prefix stays cached, and whether writing a prefix into the cache costs extra. Providers set each one differently and change them between model releases, so read the current values from each provider's pricing page and prompt-caching documentation, then run the arithmetic below on your own session shape.

The arithmetic is short. Let cached input bill at a fraction r of the normal input price, and let writing a prefix into the cache cost an extra fraction w of it. Over n calls that reuse a prefix, the prefix costs (1 + w) + (n - 1) x r units against n without caching. The minimum prefix decides whether a short system prompt qualifies at all, and the lifetime decides whether a gap between two calls, a user's pause or a slow tool call, drops the prefix and forces a fresh write.

**The write premium is the part that gets missed.** Some providers charge a premium for the write and some do not. Where it exists it inverts the arithmetic on short sessions. With an illustrative w of 0.25 and r of 0.1, a two-call task pays 1.25 + 0.1 against 2.0 for the prefix, still a saving of about a third, and a one-call task strictly loses. The saving grows with every further call, which is why caching matters most in agent loops that resend the same prefix dozens of times.

**The pattern for agents:** Structure every LLM call as: `[system prompt] + [tool descriptions] + [static context]` -> `[dynamic context] + [conversation] + [current message]`. The first block is identical across all calls in a session: fully cacheable. The second block varies per call: never cached.

**Why this matters for multi-turn agents:** An agent making 15 calls per task with a 3K-token system prompt and 5K tokens of tool descriptions carries 8K cacheable tokens, reused across 14 subsequent calls, so 112K tokens hit the cache. At an illustrative frontier-tier price of $5 per million input tokens those 112K would cost about $0.56 undiscounted, so a 90% discount saves roughly $0.50 per task net of the write premium. On a high-volume tier at $0.20 per million the same structure saves about two cents, which is the point: caching matters in proportion to the price of the model you are caching against.

**Batch APIs** offer a complementary optimization: providers price deferred requests below interactive ones in exchange for a completion window of hours rather than seconds. Read the current discount and window from the provider's pricing page. Suitable for evaluation runs, document processing, and any workload that does not require real-time response. Combine prompt caching (for real-time) with batching (for async) for maximum savings.

See Module 02, Context Engineering for the broader context management framework, including KV-cache management patterns for agent identity stability.

## Queueing Theory for Capacity Planning

**Little's Law: the fundamental law:**

The formula `L = lambda * W` connects three key metrics:
- `L`: average number of requests in the system (queue + processing)
- `λ`: request arrival rate (requests/sec)
- `W`: average time in the system (queue time + processing time)

**Application example:**

If you have 10 requests per second and each takes 3 seconds to process, then L = 10 x 3 = 30 requests are simultaneously in the system. This means you need at least 30 concurrent connections. But this is the average case. To handle peaks (P99 latency = 15s), you need peak = 10 x 15 = 150 connections. Therefore, capacity planning should target percentile latency, not the average.

**M/M/c Model for Capacity Planning:**

The classic queueing model helps determine system utilization using the formula `Utilization (ρ) = λ / (c x μ)`, where μ is the service rate (requests per second per worker), and c is the number of workers.

**Utilization rules:**
- ρ > 1: the queue grows without bound (system is overloaded)
- ρ > 0.8: latency rises sharply (danger zone)
- ρ = 0.6-0.7: optimal load

**Practical capacity planning:**

Suppose you need to handle 100 requests per second, and the LLM latency is 3 seconds on average. Service rate per worker = 1/3 = 0.33 requests per second. Minimum workers: 100 / 0.33 = 300. But accounting for a target utilization of ρ = 0.7 for headroom: 300 / 0.7, or about 430, concurrent connections. In practice, plan for ~450 connections to account for burst load.

**Why this matters for LLMs:**
- LLM latency is high (seconds) and variable, unlike microsecond REST APIs
- Cost of waiting is high, users leave after a few seconds of waiting
- API rate limits create an artificial ceiling that cannot be overcome simply by adding workers
- Load spikes require buffer capacity, otherwise the queue overflows

---

## Key Takeaways

Spot instances: a discount for interruptible workloads that varies by provider, region, GPU type, and month, net of the work lost to interruptions. Combine with on-demand for resilience.

Cascading architecture: often the biggest reducer. In the illustrative example, sending 60% of requests to a tier at a tenth of the price and 30% to one at three-tenths cut daily cost by 75%. Your saving follows from your traffic mix and the price gaps.

Right-size aggressively. Don't run 7B on H100. Monitor utilization, target >70% GPU, 50-70% CPU.

Autoscaling essential for variable traffic. Reactive + predictive for best results.

Monitor everything relentlessly. Track cost per token, utilization, throughput per dollar. Set alerts.

Implement budget controls. Hard limits prevent surprises. Soft limits balance cost and quality.

Think about trade-offs: spot (cost vs availability), cascading (cost vs quality), large batches (cost vs latency), quantization (cost vs accuracy).

Prompt caching pays in proportion to how often a prefix is reused. Structure prompts with a static prefix, then check the provider's cached-input discount, minimum prefix, cache lifetime, and write premium against your session shape: with a write premium, a one-call task costs more cached than uncached.

**Two measurements that pull in opposite directions.** The price of a fixed capability falls fast: Epoch AI found the cost per task of reaching a given benchmark score falling about 47% per quarter since 2023, measured across five benchmarks (Epoch AI, "The plunging price of thought", September 22, 2026). The hardware does not follow: a tracker of 39 providers put the median on-demand H100 rental at $3.83 per GPU-hour in the week of October 26, 2026, up 28% in twelve months (GetDeploying GPU price trends), and indexes built from other provider sets or from completed trades put the level lower. Both can be true at once: the per-task figure improves with every cheaper model that reaches a given score, while the price of a given chip follows its supply. For a self-hosted plan, budget the GPU-hour as a cost that can rise, and the cost per task as one that falls only if you keep moving to cheaper models and better serving software.

The Jevons paradox applies: as per-unit costs fall, usage grows, and total spending often stays flat or rises.
