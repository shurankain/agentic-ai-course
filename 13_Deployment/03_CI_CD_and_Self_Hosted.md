# CI/CD and Self-Hosted Models

## Continuous Integration for LLM Applications

Continuous Integration for LLM projects introduces additional challenges. Beyond standard tests, it is necessary to test interactions with LLM APIs, prompt quality, and behavior under model responses. These tests are more expensive in the literal sense. Each call costs money.

The strategy balances coverage and cost. Unit tests with mocked LLM responses are fast and free but do not catch changes in real model behavior. Integration tests with real APIs are more accurate but expensive and slower. A sensible approach: extensive unit tests with mocks for processing logic, a limited set of integration tests for critical paths.

Prompt versioning deserves special attention. A prompt is an artifact like code and should be versioned accordingly. Changing a prompt radically alters system behavior; this change must be trackable, reviewable, and reversible.

## CI Pipeline Structure

**First stage**: standard build and static analysis: compilation, linting, formatting checks, dependency security scanning.

**Second stage**: unit tests. Executed with mocked LLM clients, no API keys required. Tests cover request and response processing logic, prompt construction, result parsing, and error handling. High coverage is critically important.

**Third stage**: integration tests with real APIs. A small set of smoke tests verifies basic integration functionality. API keys are provided through CI system secrets. To save costs, run them on a provider's high-volume tier instead of the frontier model.

**Fourth stage**: building and publishing the Docker image. Tagged with commit SHA for unique identification. The latest tag is updated only for the main branch. Parallel execution of independent stages accelerates the pipeline. Integration tests wait for unit test success.

**Typical workflow structure:** The build job compiles the code, runs static analysis and a dependency vulnerability scan, and stores the build artifacts. Unit tests run with mocks and report coverage. Integration tests start only after the unit tests pass, bring up their dependencies (PostgreSQL, Redis) in containers, read real API keys from the CI system's secret store, and tear the dependencies down even when a test fails. The image build uses a multi-stage Dockerfile and a layer cache, and tags each image with the commit SHA and the branch, adding latest only on main. Deployment runs per environment, staging from develop and production from main, each with its own secrets and protection rules: it updates the Deployment's image, waits for the rollout to finish, and runs the smoke tests.

## Continuous Deployment and Release Strategies

Continuous Deployment automates rollout after checks pass. For LLM applications, it requires safeguards due to the potential impact of prompt changes.

**Canary deployment** is the gold standard. The new version receives 1-5% of traffic. Metrics are compared against the stable version: latency, error rate, cost, and quality. On anomalies, the canary is rolled back. Practical implementation requires two Deployments: llm-agent-canary and llm-agent (stable). A plain Kubernetes Service in front of both splits traffic by their replica counts and has no weights, so a weighted split needs an ingress controller's canary rules, a service mesh, or Gateway API route weights. Route by a hash of the user identifier, so one conversation stays on one version (Module 13, Deployment Strategies). Prometheus collects metrics from both, labeling them deployment=canary or deployment=stable. A validation script periodically queries the Prometheus API, comparing metrics over a 5-minute window.

Critical metrics: error rate (percentage of 5xx), P95/P99 latency, LLM call cost, and throughput. If the canary shows an error rate above 5%, latency exceeds the threshold, or cost is anomalously high: rollback. These signals need an observation window of 10 to 15 minutes. A quality regression takes hours to show in the continuous evaluation pipeline, so the canary keeps its small share of traffic for that longer window before promotion (Module 13, Deployment Strategies).

**Blue-green deployment** provides instant switchover. Both versions run in parallel, and traffic switches atomically. Rollback is an instant switch back. The downside is doubled resource usage.

**Feature flags** separate code deployment from feature activation. A new prompt or model is deployed in a disabled state, then gradually enabled for users or traffic percentages. Useful for testing new models: metrics on quality can be collected before rollout.

Implementation requires a flag management system (LaunchDarkly, Unleash, or custom-built). A flag defines the prompt, model, and parameters. Flags are stored in a distributed cache (Redis) for fast access. Changing a flag takes effect immediately without redeployment.

**Rolling update** is the simplest approach; pods are updated gradually. This is the Kubernetes default. Suitable for non-critical changes but does not provide fast rollback when quality issues arise.

## Smoke Tests and Quality Gates

Smoke tests verify basic functionality: the endpoint responds, the LLM provider is accessible, basic generation works, and formatting is correct. They execute predefined requests and check expected results. For example, "Translate 'hello' to French" should contain "bonjour". Checks include HTTP status code (200), required fields in the response, reasonable response time (< 30 seconds), and absence of error messages.

Quality gates define criteria for a successful deployment. Quantitative gates: error rate < 1%, P95 latency < 10s, cost per request within budget. Qualitative gates: automatic quality evaluation requires deterministic checks or LLM-as-Judge.

Deterministic checks use test cases with precisely known answers. Math problems, JSON formatting, information extraction: verified programmatically. The regression suite accumulates over time; each bug becomes a test case.

LLM-as-Judge uses a stronger model to evaluate responses by criteria: relevance, coherence, correctness, helpfulness. Scoring is 1-5, aggregated across dozens of cases. If the average score < 4.0, the deployment fails.

**Policy gates for generated infrastructure.** When a model scaffolds the backend, the access policy is part of what it wrote, and it needs the same gate as the code. UpGuard found 16,326 Supabase databases with publicly readable tables in September 2026, concentrated in AI-built apps whose row-level security nobody had reviewed. The platform was not at fault; the pipeline had no step that looked. Add one: fail the build when a table lacks a row-level security policy, when a storage bucket is public, or when a service key appears in client code. These checks are deterministic, cheap, and catch the class of mistake a generated scaffold makes most often.

Rollback criteria are defined in advance. Automatic rollback on critical errors. Rollback on quality degradation requires fast evaluation: pre-prepared test cases with reference answers.

## Prompt Versioning and Registry

A prompt change can alter system behavior as drastically as a code change, yet most teams version prompts less rigorously than code. In production agent systems, every prompt is a versioned artifact with its own lifecycle.

**Git-based prompt management.** Store prompts in a dedicated directory (e.g., `prompts/`) alongside code, with the same branch/PR/review workflow. Each prompt file includes: the prompt text, metadata (model target, temperature, expected behavior), and a changelog. A prompt change goes through code review just like a code change: because it has the same production impact.

**Prompt registry pattern.** For systems with many prompts (dozens of agents, each with system prompts, tool descriptions, and few-shot examples), a prompt registry provides centralized management. The registry stores prompt versions with semantic versioning (1.0.0 to 1.1.0 for compatible changes, 2.0.0 for breaking changes), links each version to evaluation results (what quality score did this prompt achieve?), and supports instant rollback (switch to previous version without redeployment). Managed services such as LangSmith's prompt hub have offered this pattern. Humanloop offered one until it shut its platform down on September 8, 2025, after its team joined Anthropic, which is the exit-cost case for prompts kept only in a vendor's registry: export them to your own repository on a schedule.

**A/B testing prompt variants.** Deploy two prompt versions simultaneously, route traffic 50/50, compare quality metrics. The winning prompt becomes the new default. This is the prompt equivalent of canary deployment, and it is more important for prompts than for code, because prompt quality is harder to predict from review alone.

Post-deployment monitoring watches error rate, latency, and throughput for 30 to 60 minutes after deployment and quality for hours, since the evaluation pipeline needs that long to show a regression. The deployment counts as successful when both stay clean. Grafana dashboards show metrics in real time with deployment event annotations for correlation. Alerts are configured for critical deviations: spikes in error rate, increased latency, throughput drops. PagerDuty notifies the on-call engineer.

## Self-Hosted Models: Why and When

A self-hosted LLM means running models on your own infrastructure instead of cloud APIs. It introduces significant complexity but is justified in certain scenarios.

**Privacy and compliance** are the main drivers. Some data cannot be sent to external providers: medical records, financial information, military secrets. A self-hosted model processes data within the organization's perimeter. Regulations in healthcare (HIPAA), finance (PCI DSS, SOX), and the public sector require strict control. A model self-hosted on premises or in a private cloud satisfies the most stringent requirements.

**Latency and throughput** for high-load systems. At very high volumes, self-hosted is more economical than cloud APIs. Network latency to the provider is eliminated.

**Economics:** The break-even volume for self-hosting moves every time API prices change, and in 2026 a provider's high-volume tier could halve within a quarter, so compute it instead of remembering it. An illustration with round prices: a million requests a day at 500 tokens each is 500M tokens, which costs $1,000 a day at $2 per million tokens and $50 a day at $0.10. A self-hosted 70B model on a dedicated GPU server at $1,500 to $3,000 a month breaks even against the $2 tier at roughly 25 to 50 million tokens a day, and against the $0.10 tier only at 500 million to 1 billion, before counting the engineers who run it. It also assumes one server can carry that volume: 500 million tokens a day is about 5,800 tokens per second around the clock, and the capacity plan later in this lesson needs several 80 GB GPUs for one 70B deployment at 500 requests a minute. Above one server's throughput, self-hosted cost grows with volume too, so compare cost per token at the utilization you can sustain.

**Customization and fine-tuning.** Self-hosted infrastructure allows running custom fine-tuned models that are better than base models for specific tasks. A fine-tuned model for medical diagnostics, legal analysis, or technical support can outperform frontier models on domain-specific tasks at a smaller size. Hosted fine-tuning APIs tune a provider's models with limited control over the process, while open-weight models can be fully fine-tuned with complete control over hyperparameters, data, and training.

**Control over availability.** Dependence on an external provider is a risk. An OpenAI outage means an outage of your service. Historical examples: an OpenAI outage in November 2023 lasting several hours, Anthropic rate limiting during peak loads. For critical systems (emergency response, financial trading, production control), such dependence is unacceptable. A self-hosted model with proper redundancy guarantees availability under your control.

## vLLM: High-Performance Inference

vLLM is an open-source inference engine built on PagedAttention: a memory management technique that increases throughput. Traditional implementations allocate memory for the maximum context length per request, even if the actual length is shorter. PagedAttention allocates memory dynamically, similar to how an OS manages memory pages. This allows serving more concurrent requests on the same GPU.

The mechanism: the KV-cache is split into fixed-size blocks (typically 16 tokens). Blocks are allocated as needed. When a request completes, blocks are freed and reused. This eliminates fragmentation and enables near-optimal memory utilization.

vLLM provides an OpenAI-compatible API, simplifying migration. If your application uses the openai-python client, it is sufficient to change the base_url to the vLLM server address. The rest of the code remains unchanged. Streaming, function calling, and response format are supported. This allows A/B testing self-hosted vs. cloud without code changes.

Continuous batching combines requests for efficient GPU utilization. Unlike static batching, where a batch is formed in advance and waits to fill, continuous batching adds new requests as previous ones complete. Static batching waits for 32 requests, then processes them together. If only 10 arrive: it either waits for a timeout (increasing latency) or processes an incomplete batch (losing throughput). Continuous batching processes 10 immediately, adding the 11th as soon as it arrives. It dynamically optimizes the latency-throughput trade-off.

Tensor Parallelism distributes a single model across multiple GPUs. For models that do not fit in a single GPU's memory (70B+ parameters), this is necessary. Configured via the --tensor-parallel-size parameter. It slices each layer along the dimension, placing parts on different GPUs. The forward pass requires all-reduce communication over NVLink or PCIe. This introduces overhead but allows running otherwise impossible models. Llama-70B requires ~140GB in FP16 and does not fit in an A100-80GB. With tensor-parallel-size=2, each GPU stores half, ~70GB, which leaves almost no room for activations and KV cache on an 80GB card, so a 70B model at 16-bit usually runs on four GPUs, or on two with 8-bit weights (see the capacity plan below).

## Infrastructure for GPU Workloads

GPU inference requires specialized infrastructure, and GPU memory decides what fits. At 16-bit precision the weights alone take about 2 bytes per parameter: about 14 GB for a 7B model, which fits a 16 GB card only with a short context, and about 140 GB for a 70B model, which needs two 80 GB GPUs or quantization to 8 or 4 bits (Module 17, Model Quantization). The KV cache comes on top and grows with context and batch size. Accelerator generations turn over every year or two, so size hardware from this arithmetic and the vendor's current specifications.

Estimating requirements: a model in FP16 requires 2 bytes per parameter. 7B parameters = 14GB, plus KV-cache and activations: round up to 20GB. Quantized INT8, 1 byte per parameter, 7B = 7GB. INT4 (GPTQ/AWQ): 0.5 bytes, 7B = 3.5GB. This allows selecting GPUs to match the budget: an RTX 4090 24GB can run Llama-13B in INT4, an A100 80GB, Llama-70B in INT8.

In Kubernetes, GPU nodes require the NVIDIA device plugin and node labels. Tolerations and node selectors direct pods to GPU nodes. Resource requests for nvidia.com/gpu reserve a GPU for the pod.

The NVIDIA Device Plugin is installed as a DaemonSet and exports GPUs as a Kubernetes resource. The pod spec includes resources.requests and resources.limits with nvidia.com/gpu: 1, reserving one GPU exclusively. The node selector nvidia.com/gpu.product can require a specific model (A100, H100). Tolerations allow placement on GPU nodes with a NoSchedule taint.

Shared memory (shm) is critical for inference. PyTorch and vLLM use shared memory for inter-process communication. The standard /dev/shm size in Docker (64MB) is insufficient. A volume of type emptyDir with medium: Memory is required.

PyTorch DataLoader with num_workers > 0 uses shared memory. vLLM needs it for the traffic between its own processes, above all the worker processes of tensor-parallel inference, one per GPU (vLLM documentation, "Using Docker"). Exhausting shm leads to "OSError: No space left on device." The solution: an emptyDir volume with sizeLimit 16Gi, mounted to /dev/shm.

Model caching saves startup time. Models are downloaded from HuggingFace Hub on first launch, which takes minutes. A PersistentVolume for cache allows reusing weights between restarts. Llama-70B weighs ~140GB; downloading over the network takes 10-20 minutes. On every restart or rolling update, this is downtime. A PersistentVolumeClaim on fast SSD (100-200GB) mounted to ~/.cache/huggingface means the model is downloaded once, and subsequent starts use cache, pod ready in 2-3 minutes instead of 20.

Memory use in vLLM is capped by --gpu-memory-utilization, the fraction of the GPU's memory that one vLLM instance may use for weights, activations, and KV cache together (vLLM documentation, "Engine Arguments"). At startup vLLM loads the weights, sets aside memory for the activations of the largest batch it accepts, and turns the rest of that budget into KV-cache blocks. At 0.9 on an 80 GB GPU the instance stays within 72 GB, and a 7B model in FP16 takes about 14 GB of it for weights, so most of the remaining 58 GB becomes KV cache once the activation memory is set aside. The last 8 GB of the GPU stays outside vLLM's budget. Set the fraction too high and memory that vLLM does not plan for, such as another process on the same GPU, can push it out of memory. Set it too low and the KV cache shrinks, which caps how many sequences run at once and how long they can be. On a GPU that runs only vLLM, raise it until the KV cache holds the concurrency you need, and on a shared GPU split it, as the documentation's example of two instances at 0.5 each does.

## Inference Optimization

Quantization reduces model size and memory requirements at the cost of a small quality decrease. INT8 quantization halves the size. INT4 (GPTQ, AWQ) reduces it by a factor of four. For many tasks, the quality loss is negligible while the resource savings are substantial.

INT8 converts FP16/FP32 weights to 8-bit integers, applying per-channel scaling factors, and is often close to lossless on benchmarks. INT4 is more aggressive, grouping weights and applying shared scales, and its losses vary more by model, method, and task. Measure both on your own evaluation set before shipping.

GPTQ and AWQ are two popular INT4 methods. GPTQ minimizes quantization error through optimal brain quantization, which makes quantizing slower. AWQ (Activation-aware Weight Quantization) protects the weights that matter most for the activations and quantizes faster. The AWQ paper reported WikiText-2 perplexity slightly lower than GPTQ's for Llama 2 7B, 13B, and 70B at INT4 (Lin et al., MLSys 2024, arXiv 2306.00978), and in practice the two land close enough that your own evaluation set should decide.

KV-cache management is the key to high throughput. vLLM automatically optimizes through PagedAttention. The KV-cache grows linearly with context length and the number of concurrent requests. A model with an 8K context window processing 20 concurrent requests requires cache for 160K tokens. In FP16, this amounts to gigabytes. PagedAttention optimizes through sharing and reuse, but fundamental limits remain.

Speculative decoding accelerates generation using a draft model. A small model quickly generates several tokens, and the large model verifies them in a single forward pass. With a high acceptance rate, this yields a real speedup. The small model (draft) is typically from the same family at a smaller size: Llama-7B as draft, Llama-70B as target. The draft generates 4-8 tokens speculatively, and the target verifies in parallel. If all are correct: accept and continue. If there is an error, reject from that point and continue with the target. With a high acceptance rate and small batches, decoding can run two to three times faster. The gain shrinks or reverses at large batch sizes, where the GPU is already busy (Module 17, Speculative Decoding).

Dynamic batching parameters affect the latency-throughput trade-off. A small batch means low latency but low throughput. A large batch means high throughput but potentially high latency. vLLM manages this automatically through continuous batching, but the max-num-seqs and max-num-batched-tokens parameters influence behavior. For latency-sensitive workloads, reduce both; for throughput-oriented workloads, increase them.

## Hybrid Approach: Self-Hosted + Cloud

The optimal architecture often combines self-hosted and cloud models. Self-hosted for high-frequency operations and privacy-critical data. Cloud APIs for complex tasks requiring frontier models.

A router determines where to direct a request. Criteria include: task complexity, data sensitivity, required model, and current load. Simple classifications go to the local open-weight model, and complex reasoning goes to a frontier model behind an API.

**Router logic:** A privacy flag in the metadata immediately routes to self-hosted. Complexity estimation is based on heuristics: prompt length, required capabilities (code generation, complex reasoning), and expected output length. Scoring system: prompt > 4000 chars (+2), code generation (+2), reasoning (+3), output > 2000 tokens (+1). Score 0-1 = simple (self-hosted), 2-3 = medium (self-hosted if available), 4+ = complex (cloud).

A circuit breaker monitors self-hosted health. When the error rate or latency is high, the circuit opens and all requests go to the cloud. Resilience4j provides a circuit breaker: failure rate > 50% over a 1-minute sliding window opens the circuit for 30 seconds, then a half-open state tries a few requests.

Fallback between local and cloud models improves availability. API unification is achieved through OpenAI-compatible endpoints: vLLM exports the OpenAI API, and the client works identically. Differences in capabilities are handled through a capability registry: before sending, it checks whether the target model supports the required features; otherwise, fallback or error.

Cost optimization through the hybrid approach, as an illustrative calculation: 80% of requests are simple tasks (classification, extraction, simple QA), served by a self-hosted 8B model at $0.0001 per request (amortized GPU cost). 15% are medium tasks on a high-volume hosted tier at $0.0005. 5% are complex tasks on a frontier tier at $0.01. The blended average cost drops from $0.01 (every request on the frontier tier) to about $0.00066, a saving of about 93%, and the $0.0001 self-hosted figure holds only at high GPU utilization.

## Monitoring Inference Servers

GPU-specific metrics: utilization, memory usage, temperature, and power consumption. NVIDIA DCGM (Data Center GPU Manager) exports metrics to Prometheus. Grafana visualizes the GPU cluster state.

DCGM is installed on GPU nodes as a DaemonSet and exports via the DCGM exporter. Key metrics: DCGM_FI_DEV_GPU_UTIL (0-100%), DCGM_FI_DEV_FB_USED and FB_FREE (memory in MB), DCGM_FI_DEV_GPU_TEMP (°C), DCGM_FI_DEV_POWER_USAGE (Watts). The Grafana dashboard shows a utilization heatmap, memory usage timeline, and alerts on high temperature (> 85°C) or memory exhaustion.

Inference-specific metrics: tokens per second, time to first token, batch size distribution, and queue depth. vLLM exports via the /metrics endpoint. Key metrics: vllm:num_requests_running, vllm:num_requests_waiting, vllm:time_to_first_token_seconds (histogram), vllm:time_per_output_token_seconds, vllm:e2e_request_latency_seconds. Token throughput is calculated as rate(vllm:request_success_total) * average tokens per request. The dashboard shows trends, percentiles (P50/P95/P99), and correlations between queue depth and latency.

Alerting: GPU temperature > 85°C for more than 5 minutes (warning), > 90°C (critical). GPU memory utilization > 95% for more than 2 minutes. Throughput drop > 50% over 5 minutes. Queue depth > 100 requests. P95 latency increase > 2x baseline. Each alert is sent to PagerDuty with severity and a runbook link.

Capacity planning is based on historical data. Analysis: average 100 requests/minute, peak 500 requests/minute. Average processing time is 5 seconds, so peak load requires handling 500 * 5/60 = ~42 concurrent requests. Each request uses 2GB of KV-cache. 42 * 2GB = 84GB of KV-cache, and 50% headroom for bursts and failover brings it to about 126GB. The weights come on top: a 70B model in FP8 adds 70GB, for about 196GB in total, which three A100-80GB GPUs (240GB) cover by memory alone. With tensor parallelism, vLLM also requires the GPU count to divide the model's attention heads, 64 query and 8 key-value heads in Llama 3 70B (Meta, "The Llama 3 Herd of Models", arXiv 2407.21783), so the tensor-parallel minimum is four GPUs, and three work only with pipeline parallelism.

## Disaster Recovery for AI Systems

Traditional disaster recovery focuses on database backups and application state. AI systems add unique recovery challenges: model weights (140GB+ per model), vector store indexes (potentially terabytes of embeddings), conversation history and agent state, and prompt/configuration artifacts.

**What to back up and how often.** Model weights: back up once after each deployment (they do not change between deployments). Use object storage (S3, GCS) with versioning. For self-hosted models, the HuggingFace cache directory is the backup target. Vector stores: continuous replication for production (pgvector replication, Qdrant snapshots, Pinecone managed backups). RPO target: <1 hour: a stale knowledge base gives wrong answers, not errors. Conversation history and agent state: continuous replication (PostgreSQL streaming replication, Redis persistence). RPO target: <5 minutes for active sessions. Prompts and configuration: version-controlled in git: recovery is a git checkout.

**RTO/RPO targets for AI-dependent services.** The blast radius of a model provider outage depends on your failover architecture. With multi-provider failover (Anthropic, then OpenAI, then self-hosted): RTO < 30 seconds (automatic circuit breaker switch), RPO = 0 (stateless failover, no data loss). Without failover: RTO = provider's recovery time (potentially hours), RPO = lost sessions. The lesson: multi-provider architecture doubles as a disaster recovery strategy. See Deployment Strategies for multi-provider failover architecture.

**Provider outage scenario.** On the evening of Friday, June 12, 2026, a US export control directive barred foreign nationals from Claude Fable 5 and Mythos 5, and Anthropic, unable to check nationality in real time, removed both models for every customer. Fable 5 returned worldwide on July 1. A system hard-coded to those models went down with no warning, while one with a model-agnostic abstraction and a tested fallback could switch providers. It is the clearest case for multi-provider failover in production AI systems (Module 18, Regulatory Landscape).

## Key Takeaways

The CI pipeline for LLM applications balances coverage and cost. Extensive unit tests with mocks and limited integration tests with real APIs for critical paths. Canary deployment is the preferred strategy. Comparing the new version's metrics against the stable version allows detecting degradation before full rollout. Feature flags separate code deployment from feature activation. New prompts or models are tested on limited traffic.

Self-hosted models are justified for: privacy/compliance requirements, high-load systems, specialized fine-tuned models, and eliminating provider dependencies. vLLM with PagedAttention provides high-performance inference. The OpenAI-compatible API simplifies migration. GPU infrastructure requires: device plugins, adequate shared memory, model caching, and correct resource limits.

The hybrid approach combines the advantages of self-hosted (cost, privacy) and cloud (capability, simplicity) models. A router directs requests based on their characteristics. Quantization (INT8, INT4) reduces GPU memory requirements and enables running larger models on smaller GPUs, at a quality cost that INT8 usually keeps small and INT4 makes model-dependent, so measure it on your own evaluation set.
