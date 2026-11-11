# Serving and infrastructure

Load this profile when a project chooses, sizes, or debugs how models are served: inference engines, batching, caching, quantization, GPUs, autoscaling, and deployment. Throughput, latency, and cost trade against each other here, and every figure belongs to one hardware and workload setup.

Cards:

- [A timeout after a write is an unknown outcome](../cards/Timeout_After_a_Write_Is_an_Unknown_Outcome.md), for retry logic in the request path when a call writes

Lesson sections:

- [Module 17, Inference Architecture: Prefill and Decode Phases](../../17_Production_Inference/01_Inference_Architecture.md#prefill-and-decode-phases), [Throughput vs. Latency](../../17_Production_Inference/01_Inference_Architecture.md#throughput-vs-latency), and [How Many Users Fit on One GPU](../../17_Production_Inference/01_Inference_Architecture.md#how-many-users-fit-on-one-gpu)
- [Module 17, vLLM Internals: PagedAttention](../../17_Production_Inference/02_vLLM_internals.md#pagedattention) and [Continuous Batching](../../17_Production_Inference/02_vLLM_internals.md#continuous-batching)
- [Module 17, Speculative Decoding: Why Batching Cancels Speculation](../../17_Production_Inference/03_Speculative_Decoding.md#why-batching-cancels-speculation)
- [Module 17, Model Quantization: Trade-offs](../../17_Production_Inference/04_Model_Quantization.md#trade-offs)
- [Module 17, Inference Cost Optimization: Cascading Models](../../17_Production_Inference/05_Inference_Cost_Optimization.md#cascading-models), [Prompt Caching Economics](../../17_Production_Inference/05_Inference_Cost_Optimization.md#prompt-caching-economics), and [Queueing Theory for Capacity Planning](../../17_Production_Inference/05_Inference_Cost_Optimization.md#queueing-theory-for-capacity-planning)
- [Module 17, Long Context Inference: The Cost of Long Context](../../17_Production_Inference/06_Long_Context_Inference.md#the-cost-of-long-context)
- [Module 15, GPU Architecture: Memory Hierarchy](../../15_GPU_Architecture/01_GPU_Architecture.md#memory-hierarchy-the-key-to-performance)
- [Module 13, Containerization and Kubernetes: Deploying an Agent Is Not Deploying a Service](../../13_Deployment/02_Containerization_and_Kubernetes.md#deploying-an-agent-is-not-deploying-a-service)
- [Module 13, Deployment Strategies: Load Testing Methodology for AI Agents](../../13_Deployment/01_Deployment_Strategies.md#load-testing-methodology-for-ai-agents)
- [Module 13, Reliability Engineering for Agents: Service Level Objectives on Agent Behavior](../../13_Deployment/04_Reliability_Engineering_for_Agents.md#service-level-objectives-on-agent-behavior) and [Incidents: Reproducibility Bundles, Owners, and Runbooks](../../13_Deployment/04_Reliability_Engineering_for_Agents.md#incidents-reproducibility-bundles-owners-and-runbooks)
- [Module 12, Metrics and Dashboards: Latency](../../12_Observability/02_Metrics_and_Dashboards.md#latency)

Leave the prompting, agent-design, and governance modules unloaded for serving work.
