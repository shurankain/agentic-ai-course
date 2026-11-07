# SGLang and vLLM Alternatives

vLLM is a common starting point among open-source serving engines, but not the only option, and the engines borrow each other's best ideas quickly enough that a feature list ages within months. Choose an engine by the features your workload needs and check each candidate against them. The engines named in this lesson are examples of design choices, and the field consolidates: two of the engines this course once recommended changed course during 2025 and 2026, as the section on consolidation below records.

## Features That Decide

Two features are universal: every major engine keeps the KV cache in fixed-size blocks (paged attention) and adds and removes requests at every step (continuous batching). The rest separate the engines.

| Feature | What it does | When it decides the choice |
|---------|--------------|----------------------------|
| Prefix caching | Reuses the KV cache of a shared prefix across requests; vLLM matches whole KV blocks by hash, SGLang matches at token granularity in a radix tree | Shared system prompts, multi-turn chat, agents that resend their history |
| Constrained decoding | Masks every token that would break a grammar or JSON schema | Structured output at volume; it guarantees syntax, and the values can still be wrong |
| Speculative decoding | A cheap draft proposes tokens that the target model verifies in one pass | Latency-bound work at low batch sizes (Module 17, Speculative Decoding) |
| Quantized formats | FP8 and FP4 weights and KV caches, INT4 weight-only schemes | Memory-bound serving; check which formats your hardware runs natively |
| Disaggregated prefill and decode | Separate GPU pools per phase, with the KV cache transferred between them | Large deployments with strict latency targets and long prompts |
| Hardware support | NVIDIA, AMD, TPU, CPU, Apple Silicon | First, whenever you cannot choose the hardware |

## SGLang

**Philosophy:**
Focus on RadixAttention (KV-cache caching on a prefix tree) and Constrained Decoding (efficient structured output generation).

**RadixAttention:**

Problem: chatbots and multi-turn applications share common prefixes (system prompt, conversation history, few-shot examples). vLLM's automatic prefix caching hashes each full KV block together with everything before it, so it reuses a shared prefix in whole blocks.

SGLang organizes cached prefixes in a radix tree (prefix tree). The root is the system prompt, branches are conversations, and from each, turns. On a new request, the system finds the longest matching prefix in O(L), reusing its entire KV-cache. Stale branches are evicted via LRU.

Advantage: efficient handling of many users with a shared system prompt or parallel conversation branches. The SGLang paper reports up to 6.4x the throughput of the systems it compared against, on workloads such as agent control, few-shot benchmarks, JSON decoding, retrieval pipelines, and multi-turn chat, where requests share prefixes or follow structured programs (Zheng et al., "SGLang: Efficient Execution of Structured Language Model Programs", NeurIPS 2024, arXiv 2312.07104). Workloads without shared prefixes gain far less.

**Constrained Decoding:**

Structured output generation (JSON, XML, code) from a schema. You describe the structure in code: "generate a name until newline", "age as digits only via regex", "category from a list A/B/C". SGLang translates this into a finite state machine with logit masking on GPU. Batch processing without significant overhead.

Practice: useful for production systems that need valid format every time: data extraction, valid JSON for APIs, code with specific syntax. The output parses on the first attempt without a retry, while the values inside it still need validation.

**Comparison with vLLM:**
- Prefix caching: vLLM by hashed blocks, SGLang by radix tree at token granularity (better for chatbots and agents with branching histories)
- Constrained decoding: both support JSON schemas, regular expressions, and grammars; compare their speed on your own schemas
- Throughput: depends on prefix sharing; the gap is largest for multi-turn and structured workloads and small for one-off batch jobs
- Maturity: both are widely deployed in production

**When to choose:**
Ideal: chatbots with long history, applications with frequent similar prefixes, structured output (JSON, code), multi-turn agents. Less suitable: one-off batch jobs and very short prompts, where there is little to reuse.

## TensorRT-LLM

**Philosophy:**
Maximum performance on NVIDIA GPUs through custom CUDA kernels and hardware-specific optimizations.

**Architecture:**
Until 2025 a model was compiled ahead of time into a TensorRT engine file for specific NVIDIA hardware, with quantization and kernel fusion applied during the build. Release 1.0 (September 2025) made a PyTorch-based backend the default, and release 1.2 (March 2026) removed the TensorRT engine path and its separate build step, so Hugging Face checkpoints now load directly (TensorRT-LLM release notes and migration guide).

**Optimizations:**

Inflight Batching: analogous to continuous batching with low-level GPU resource control.

FP8 and FP4 on Hopper and Blackwell: native Tensor Core support for low-precision formats, with FP8 doubling peak throughput over FP16 and FP4 doubling it again on Blackwell.

Custom Attention Kernels: specialized CUDA kernels for fused multi-head attention: Flash Attention + paged KV-cache. Optimized at the GPU register level.

**Triton Inference Server:**
Production-grade serving platform from NVIDIA. Accepts requests, routes them to backends such as TensorRT-LLM, and adds dynamic batching, model versioning, ensemble pipelines, and monitoring. In March 2025 NVIDIA introduced Dynamo, which it described as Triton's successor for distributed LLM serving (below); Triton remains in use for other model types.

**Comparison with vLLM:**
- Peak performance on NVIDIA hardware: often ahead in vendor benchmarks; the gap depends on model, precision, and batch size, so measure it
- Setup: more configuration than vLLM, though the removal of the engine-build step narrowed the difference
- Flexibility: vLLM covers more model architectures and more hardware vendors
- Hardware: TensorRT-LLM runs on NVIDIA GPUs only

**When to choose:**
Ideal: a stable model on NVIDIA GPUs (especially Hopper and later), where peak throughput and cost at scale justify the extra engineering. Less suitable: rapid prototyping, frequent model changes, mixed hardware, limited DevOps resources.

## Consolidation, 2025-2026

The engine field narrowed and converged during 2025 and 2026, and three changes show the pattern:

- Hugging Face put Text Generation Inference (TGI) into maintenance mode in December 2025, pointing users to vLLM, SGLang, llama.cpp, and MLX, and later archived the repository (TGI repository README).
- TensorRT-LLM moved from compiled engines to a PyTorch backend and removed the engine path in March 2026.
- NVIDIA introduced Dynamo in March 2025 as the successor to Triton for distributed LLM serving.

Some operators also built their own engines for control. Cloudflare described Infire, an inference engine written in Rust, in August 2025: it built its own because existing engines were not efficient enough across its distributed network, and it reported GPU utilization above 80% with lower CPU overhead than vLLM (Cloudflare blog, "How we built the most efficient inference engine for Cloudflare's network", August 27, 2025). For most teams the maintained open-source engines remain the practical choice.

The habit that keeps an engine choice reversible: talk to the engine through the OpenAI-compatible HTTP API that vLLM, SGLang, TensorRT-LLM, and llama.cpp all expose, and keep prompts, chat templates, and cache-friendly prompt layout in your own code.

## Decision Framework

**Step 1:** Start from the hardware you can get and the model you must serve. An engine that does not support both is out.

**Step 2:** Multi-turn chat or agents that resend long shared prefixes? Favor fine-grained prefix caching, as in SGLang.

**Step 3:** Heavy structured output? Compare constrained-decoding speed on your own schemas.

**Step 4:** A stable model on NVIDIA hardware where peak throughput pays for engineering time? Benchmark TensorRT-LLM against your current engine.

**Step 5:** Otherwise, vLLM is a reasonable default with wide model and hardware coverage.

Local and edge deployments decide by platform first: llama.cpp for CPUs and consumer GPUs, MLX on Apple Silicon.

## Migration Between Frameworks

**vLLM to SGLang:**
Most deployments talk to either engine through its OpenAI-compatible server, so a switch is mostly configuration: model path, parallelism, cache and quantization settings. The SGLang frontend language (functions decorated with `@sgl.function`, generation through `sgl.gen()`) matters only for programs written in it.

**Pitfalls:**
1. Model compatibility: check the compatibility table
2. Quantization: different methods, requantization may be needed
3. Memory footprint: different overheads, test on target hardware
4. API differences, streaming, batching, timeout, edge cases differ

## Benchmarking

**What to measure:**
1. Throughput (tokens/sec at batch sizes)
2. Latency (TTFT, ITL)
3. Memory (peak GPU usage)
4. Quality (output identical or equivalent)

**Approach:**
Production-like mode, standard benchmark_serving scripts, identical load parameters. Vary batch size, prompt length, measure sustained throughput.

Published engine comparisons age within months, since each release moves the numbers, and vendor benchmarks pick favorable settings. Treat them as evidence about one configuration. One dated example shows what such a report should carry: in May 2025 the SGLang team served DeepSeek V3 on 96 H100 GPUs with prefill-decode disaggregation and large-scale expert parallelism, reaching 52.3K input and 22.3K output tokens per second per node for 2,000-token inputs, and reported up to 5x the output throughput of plain tensor parallelism (LMSYS blog, May 5, 2025). The hardware, model, input length, and baseline are all stated, and each of them moves the result.

### Reading MLPerf Results

MLPerf, run by the MLCommons consortium, is the standard cross-vendor benchmark for training and inference hardware, and its results are easy to misread without its rules.

**What the inference scenarios measure.** Single Stream sends one query at a time and reports 90th-percentile latency. Multi Stream sends batches of queries and reports 99th-percentile latency. Server sends queries at random (Poisson) intervals and reports the highest throughput that keeps latency within a bound. Offline sends all samples at once and reports raw throughput. For LLM benchmarks the Server bound is a pair of 99th-percentile limits on time to first token and time per output token, and an Interactive scenario with tighter limits was added in April 2025 (MLPerf Inference v5.0). For Llama 2 70B, for example, the limits were 2,000 ms to first token and 200 ms per output token in Server, and 450 ms and 40 ms in Interactive. A chat product lives in Server or Interactive, and a batch pipeline in Offline, so compare the scenario that matches your workload.

**What a result is allowed to change.** In the Closed division every submitter runs the same reference model to the same accuracy target, which makes hardware and software stacks comparable. The Open division allows a different model or retraining, so its numbers compare ideas more than systems. Each result is also labeled Available (purchasable now), Preview (must be submitted as Available in the next round), or Research, Development, or Internal.

**Who checks it.** Vendors run and submit their own results, and each submitter must review at least one other submission before publication. That is peer review among competitors, weaker than independent measurement, so read a vendor's MLPerf claim together with the division, scenario, availability category, and system size, and check whether competitors submitted the same benchmark at all. MLPerf Training reports a different metric, the wall-clock time to train a model on a fixed dataset to a target quality.

## Disaggregated Serving Frameworks

**NVIDIA Dynamo**, introduced in March 2025, is a framework for distributed serving that separates prefill and decode onto different GPU pools. It adds a KV-cache-aware router, a library for moving KV caches between GPUs, and a planner that shifts GPUs between the pools as load changes, and it runs vLLM, SGLang, or TensorRT-LLM as the engine underneath.

Cold starts are the other cost such frameworks attack. Checkpoint and restore of a warmed-up inference process saves the GPU and CPU state and restores it on the same or another node instead of loading weights and compiling kernels from scratch. NVIDIA added this to Dynamo as a preview in June 2026 and reported a 21x faster start for one large model, a vendor figure for one setup.

**When to disaggregate.** Split prefill and decode when strict time-to-first-token and per-token latency targets meet long prompts at scale, the conditions under which the published studies found large gains (Module 17, Inference Architecture). A deployment of a few GPUs serving short prompts gains little, and it pays for the KV-cache transfer and a second pool to operate.

## Test-Time Compute: Quality vs Cost

Longer chain-of-thought does **not** guarantee better answers. In a study of reasoning models, shorter chains sampled for the same question were more likely to be correct than longer ones, up to 34.5% more accurate than the longest chain sampled (Hassid et al., "Don't Overthink it. Preferring Shorter Thinking Chains for Improved LLM Reasoning", arXiv 2505.17813, 2025). One reading is that a model spends more tokens when it is uncertain or going down a wrong path. Harder questions still drew longer chains on average.

This has direct implications for agent loops: use the provider's reasoning-effort or thinking-budget setting as a quality control as well as a cost control. Low reasoning effort on routine steps (tool call formatting, simple decisions), high reasoning only on complex decisions (architectural choices, ambiguous requirements).

**Reasoning for verification, not generation:** A cost-effective pattern: use a cheap, fast model to generate candidate responses, then use a reasoning model to **verify** the best one. Verification is cheaper than generation because the reasoning model works with a concrete answer rather than an open-ended problem. It reverses the roles of the Architect/Editor pattern from coding agents (see Module 03, Code Generation Agents), where a reasoning model plans the change and a cheaper model writes the edits.

## Production Considerations

**Monitoring:**
Prometheus endpoints with request/token counters, latency histograms, queue depths. Monitor queue depth: growth signals the need to scale.

**Scaling:**
Kubernetes HorizontalPodAutoscaler with custom metrics (llm_queue_depth). Queue depth >10: add pods. Account for cold start (minutes): aggressive scale-up, conservative scale-down.

**Admission control:**
Cap the queue by request count and by queued tokens, so an overloaded server refuses new work at the door instead of raising latency for everyone already waiting. vLLM added such limits in October 2026; any engine can be fronted by a gateway that enforces them.

**Fallback:**
Primary service (SGLang) with a short timeout (5s), then fallback to backup (vLLM) with increased timeout, then last resort external API (OpenAI, Anthropic). High availability at reasonable cost.

**Security of the serving stack:**
The engine is rarely the only component, and the add-ons carry their own risk. In October 2026 JFrog disclosed CVE-2026-105192, an unauthenticated remote-code-execution flaw rated CVSS 9.8 in the multiprocess mode of LMCache, a KV-cache layer commonly paired with vLLM, with no fixed version at disclosure. Three habits limit the damage of the next one: inventory every component in the serving path, including the add-ons around the engine; keep cache and control endpoints off any network a client can reach; and pin and track each component's version the same way the engine is pinned, since the add-ons release as fast as the engines do.

With production infrastructure understood: from GPU architecture to inference serving: Module 18 addresses the governance, regulatory, and organizational constraints that shape how these systems are deployed in enterprises.

## Key Takeaways

1. **Choose an engine by the features your workload needs.** Paged KV cache and continuous batching are universal; prefix-cache granularity, constrained decoding, quantized formats, disaggregation, and hardware support separate the engines.

2. **SGLang's RadixAttention** matches cached prefixes at token granularity in a radix tree. Its paper reports up to 6.4x the throughput of the systems it compared against on workloads with shared prefixes and structured output, and much less without them.

3. **TensorRT-LLM targets peak performance on NVIDIA GPUs.** Since 2025 it runs on a PyTorch backend and loads checkpoints directly. Benchmark it against your current engine on your own model, since published gaps depend on model, precision, and batch size.

4. **The field consolidates.** TGI entered maintenance mode in December 2025 and TensorRT-LLM dropped its engine-build path in March 2026. Reach the engine through its OpenAI-compatible API so a switch stays a configuration change.

5. **Disaggregate prefill and decode when strict latency targets and long prompts meet scale.** A small deployment with short prompts gains little and pays for the KV-cache transfer.

6. **Production infrastructure requires monitoring, autoscaling on queue depth, admission control, a fallback chain, and an inventory of every component in the serving path.** A primary-backup-API fallback chain (SGLang with 5s timeout, vLLM backup, external API last resort) provides high availability at reasonable cost.
