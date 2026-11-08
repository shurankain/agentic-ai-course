# Containerization and Kubernetes for LLM Applications

## Containerization as the Foundation of Deployment

Docker ensures environment reproducibility: the application runs identically on a developer's machine, in CI, and in production. This is critical for LLM applications due to complex dependencies: provider client libraries, ML libraries, vector store clients. Containerization solves the "works on my machine" problem, but LLM systems have specifics: large images due to ML dependencies, less predictable memory consumption, increased cold start time.

**Docker Layer Theory.** An image consists of layers from bottom to top. Lower layers (base OS, runtime) are fixed. Middle layers (system packages, dependencies) change rarely. Upper layers (source code) change frequently. Typical structure: Base OS debian-slim 70MB, Java runtime 150MB, System packages 50MB, Dependencies 200MB, Application code 4MB.

**Caching Principle.** Each Dockerfile instruction creates an immutable layer with a SHA256 hash. During a rebuild, an unchanged instruction reuses its cached layer, and a changed one is rebuilt along with every layer after it. Critical rule: put rarely changing instructions first in the Dockerfile and frequently changing ones last, where they form the upper layers.

**Anti-pattern:** copying all code at once followed by building. Changing a single file invalidates the cache, forcing re-download of hundreds of megabytes of dependencies. **Correct approach:** first copy only the dependency file (pom.xml, requirements.txt), install dependencies, then copy the code. The dependency layer remains in cache. Rebuild takes seconds instead of minutes.

## Image Optimization

Instruction order determines cache usage. Base image, then system dependencies, then application dependencies, then source code, then build. Base image choice affects size and security. Alpine images are minimal but have compatibility issues with musl instead of glibc. Distroless are even smaller but harder to debug. For production, start with slim variants and transition to distroless as the application stabilizes.

**Multi-stage build** separates builder and runtime environments. Builder contains compilers, build tools, dev dependencies. Runtime contains only JRE/Python runtime and the compiled application. Reduces image size by 2-5x, lowers the attack surface.

**Java:** Spring Boot can extract an executable JAR into layers: dependencies, spring-boot-loader, snapshot-dependencies, application. The extraction command changed in Spring Boot 3.3, which deprecated the layertools jar mode, so take it from the reference documentation of the version you build with. When only your code changes, only the last layer is rebuilt. Use a non-root user: create a dedicated user, assign permissions, switch before ENTRYPOINT.

**Python:** use pip install --no-cache-dir, install dependencies into a virtual environment, copy only it to runtime. Compile files to bytecode via python -m compileall, speeds up first startup by 5-15 seconds.

## JVM in Containers

Java applications require special configuration. JVM historically worked poorly with cgroups: it detected the entire host memory and created too many threads. Modern versions (11+) resolve this but require flags.

The UseContainerSupport flag (enabled by default in Java 11+) forces JVM to respect limits. MaxRAMPercentage=75.0 sets the maximum heap as a percentage of available memory. Leaving 25% for non-heap (metaspace, native memory, stacks) prevents OOMKilled. G1GC balances throughput and pause times. ZGC provides sub-millisecond pauses but requires more CPU. For LLM applications where the primary latency is in API calls, G1GC is sufficient. HeapDumpOnOutOfMemoryError saves the heap state for analysis.

## Health Checks

Liveness probe answers "is the application still running?". Failure leads to restart. For LLM applications, it checks basic functionality: the application responds, main threads are not blocked. Checking external LLM API availability in liveness is dangerous: temporary provider issues will cause infinite restarts.

Readiness probe determines readiness to accept traffic. Failure removes the pod from load balancing without restart. It checks database connections, vector stores, caches. Keep LLM provider availability out of it: every pod calls the same provider, so an outage would mark all pods unready at once and leave none to return a fallback answer or an error message.

Graceful shutdown: upon SIGTERM, the application stops accepting new requests, waits for current ones to complete, then exits. For agent operations lasting minutes, terminationGracePeriodSeconds should be 180-300 seconds.

## Docker Compose for Development

Compose organizes the local environment: application, database, vector store, observability. Ensures consistency between developers. Typical stack: Redis for caching and rate limiting, PostgreSQL for conversations and state, vector database for RAG, optionally Prometheus and Grafana.

Environment variables manage configuration. API keys via environment, never hardcoded. The.env file is excluded from git. Health checks ensure proper startup order: the application starts after the database is ready. Depends_on with condition: service_healthy replaces sleep scripts. Volumes: bind mounts for editing code without rebuilding, named volumes for database persistence.

**Compose file organization:** docker-compose.yml contains the base configuration. docker-compose.override.yml (applied automatically) adds development settings: bind mounts, extended logging, debug ports. docker-compose.prod.yml for production: different images, fewer ports, stricter security. Networks isolate service groups. Profiles enable services optionally: the observability stack is activated with --profile monitoring.

## Kubernetes Basics

Kubernetes orchestrates containers: manages deployments, service discovery, scaling, self-healing. For LLM, high availability and elastic scaling under variable loads are critical.

Deployment defines the desired state: replica count, image, resources. Rolling update upgrades pods gradually. This ensures zero-downtime. Resource requests and limits define guaranteed and maximum resources. Too small requests: eviction under resource pressure. Too large: inefficient cluster utilization. Pod Anti-Affinity distributes replicas across different nodes, improving availability. Annotations for Prometheus enable automatic metrics collection.

**Rolling update:** MaxSurge defines additional pods during the update. A value of 1 with 3 replicas allows a maximum of 4 pods. MaxUnavailable defines unavailable pods. A value of 0 guarantees the new pod is ready before removing the old one. TerminationGracePeriodSeconds for LLM agents should be 180-300 seconds.

**Probes:** Startup probe solves the slow start problem. Liveness and readiness are disabled until startup succeeds. Critical for LLM applications with long initialization. Liveness with failureThreshold and periodSeconds prevents restart loops. Readiness for LLM should check critical dependencies: if the vector store is unavailable and RAG is a key feature: fail. If there is a fallback source, ignore.

## Service and Ingress

Service abstracts pods behind a stable DNS name and IP. Clients connect to the service, Kubernetes balances requests. ClusterIP for internal services, LoadBalancer or Ingress for external access.

Ingress provides HTTP(S) access from outside the cluster through a controller that configures the reverse proxy, such as Traefik, Istio, or an NGINX-based one, and the Gateway API is the newer Kubernetes interface for the same job. Controllers can be retired: Kubernetes SIG Network announced in November 2025 that the community ingress-nginx controller would stop receiving releases and security fixes in March 2026, and pointed users to the Gateway API. For LLM traffic, timeout settings are critical: a common 60-second default is too short for long generations. TLS termination at Ingress simplifies certificate management. Cert-manager automatically obtains certificates from Let's Encrypt.

Timeout and buffering settings are controller-specific. Set the read and send timeouts above the longest generation you serve, and disable response buffering for streaming. Without this, SSE and WebSocket work incorrectly.

**Session affinity:** for stateful interactions, sessionAffinity: ClientIP may be required, requests from the same IP go to the same pod. For production, external session storage (Redis) is preferable. This allows any pod to handle any request. Rate limiting on Ingress protects against abuse: most controllers can cap requests per second per client IP. CORS settings allow cross-origin requests: specific origins instead of wildcard for production.

## Horizontal Pod Autoscaler

HPA scales the number of pods based on metrics. CPU is not always the best metric for LLM, as most time is spent waiting for the API. Custom Metrics API allows scaling by application-specific metrics: active request count, queue size, latency. Prometheus Adapter or KEDA integrates custom metrics with HPA.

**KEDA** extends HPA with event-driven triggers. Unlike HPA, it supports scale to zero, event-driven scaling, and native queue integration. Scales by request queue depth, P95 response time, external metrics from Prometheus, messages in Kafka/RabbitMQ. For LLM services: scaling by queue depth (pending requests exceeding 10), by P95 latency (response time exceeding 5 seconds), by custom business metrics (active agent sessions, token volume per minute).

KEDA is useful for batch processing and asynchronous tasks. Tasks in a queue (Redis, RabbitMQ, Kafka): KEDA scales workers to zero when there is no work and spins them up when work appears. Saves resources for irregular workloads.

**KEDA vs HPA comparison:** Scale to zero is KEDA's key advantage. HPA requires a minimum of 1 replica. KEDA's event-driven triggers react to events, not only metrics. External metrics in KEDA are declarative via ScaledObject. HPA requires metrics server and adapter setup. Queue-based scaling is native in KEDA for RabbitMQ, Kafka, SQS, Redis.

The behavior section of HPA controls scaling speed. Scale-up is aggressive during sudden growth. Scale-down is conservative: premature pod removal during temporary dips creates problems. Stabilization window prevents flapping: frequent changes during metric fluctuations. Minimum replicas ensure baseline capacity: 2-3 replicas for production, distributed across nodes.

## Resource Management

Requests define guaranteed resources for the scheduler. Limits restrict maximum consumption. For LLM, memory is critical: context, prompts, caches. Insufficient memory limits: OOMKilled. Excessive requests waste capacity, because pods are scheduled by their requests and the node reserves that amount whether or not it is used, while limits far above requests let pods overcommit a node and risk eviction under memory pressure. Rule: requests = typical consumption, limits = peak + buffer.

CPU limits are less critical: most time is spent on network I/O to the LLM API. Throttling is less painful than OOMKilled. Some practices do not set CPU limits, only requests.

QoS classes: Guaranteed (requests = limits for both CPU and memory): highest priority. Burstable (requests < limits): medium. BestEffort (no requests or limits), lowest, first to be evicted.

**Recommendations:** Typical LLM API: memory requests 512Mi-1Gi, limits 1.5-2Gi. CPU requests 250-500m, limits 1-2 CPU or no limit. Agent systems: memory 2-4Gi requests, 4-8Gi limits. ResourceQuotas per namespace restrict total consumption. LimitRanges set default and maximum values.

## ConfigMaps and Secrets

ConfigMaps store configuration: prompts, model settings, feature flags. Secrets store sensitive data: API keys, database credentials, TLS certificates. Secrets are base64-encoded but not encrypted by default. For production, enable encryption at rest and integrate with external secret management (Vault, AWS Secrets Manager).

Mounting as a volume is safer for complex configurations and secrets. Environment variables are simpler but visible in describe pod and can leak into logs.

**Automatic updates:** to restart pods when a ConfigMap changes, use a checksum annotation. Compute the ConfigMap hash and add it to the pod template's annotations (`spec.template.metadata.annotations`): Kubernetes starts a rolling update only when the pod template changes, so the hash on the Deployment's own metadata would do nothing. For reload without a restart, watch the mounted file, which the kubelet updates in place when the ConfigMap changes (not for subPath mounts or environment variables), or, in a Spring application, call Spring Cloud's refresh endpoint to rebuild refresh-scoped beans.

**Secrets security:** enable encryption at rest in etcd via EncryptionConfiguration. By default, base64-encoded Secrets are NOT encrypted. External Secrets Operator syncs from Vault, AWS Secrets Manager, Azure Key Vault, GCP Secret Manager. Pods receive secrets on the fly, rotation is automated. RBAC restricts access: a ServiceAccount should only have access to its own secrets.

## Multi-Region Deployment for AI

AI workloads have unique multi-region considerations beyond traditional application deployments: data residency requirements for AI training/inference data, model proximity to users (latency), and the physical location of GPU capacity.

**Data residency and GDPR.** GDPR has no rule that personal data must stay in the EU. Its Chapter V governs transfers to third countries and allows them on an adequacy decision (Article 45), with appropriate safeguards such as the Commission's standard contractual clauses (Article 46), or under the narrow derogations of Article 49. In July 2023 the Commission adopted an adequacy decision for US companies certified under the EU-US Data Privacy Framework. The Court of Justice had struck down its two predecessors, Safe Harbour in 2015 and Privacy Shield in 2020, so before a transfer relies on adequacy, check that the decision still stands and that the provider is certified. A prompt with personal data can go to a US inference endpoint on any of these grounds, and the rest of GDPR still applies to the processing. Many deployments keep EU users' data in EU regions anyway, because a customer contract or a national or sector rule requires it, or to avoid a transfer altogether. That design needs an EU deployment region for EU users, separate vector stores per region (embeddings computed from personal data can be personal data too), and prompt and response logging in the user's region. The practical architecture: a global load balancer routes users to the nearest region, each region runs its own inference stack and vector store, and cross-region replication is limited to anonymized aggregated metrics.

**Model proximity and latency.** For real-time agent interactions, every 100ms of added latency degrades user experience. A user in Frankfurt connecting to an inference endpoint in Virginia adds ~100ms network round-trip. In a streamed response that distance delays the first token by at least one round trip, and later tokens follow on the same connection without paying it again. Self-hosted models in the user's region remove the delay. For cloud API providers, choose the region closest to your users where the provider offers a choice.

**Cross-region failover.** When a region goes down (provider outage, infrastructure failure), traffic must fail over to another region. For AI systems, this means: model weights cached in multiple regions (avoid re-downloading 140GB on failover), vector store replicas in the failover region (stale by replication lag but functional), and session state accessible cross-region (Redis Cluster or DynamoDB Global Tables). The failover target: RTO < 5 minutes for the inference layer, RPO < 1 hour for the knowledge base.

## GPU Node Management on Kubernetes

GPU nodes are expensive and scarce. Efficient management directly impacts cost.

**Spot/preemptible instances for inference.** GPU spot instances are discounted against on-demand by an amount that varies by provider, region, GPU type, and month, and the provider can reclaim them at short notice. For inference workloads that can tolerate brief interruptions (batch processing, async agents), they cut cost once the retries that reclamation causes are counted. The pattern: a baseline of on-demand GPU nodes for latency-sensitive real-time inference, plus spot GPU nodes for batch processing and async agent workloads. When a spot node is reclaimed, in-flight requests are retried on another node (agent checkpointing makes this automatic).

**Node pools for different GPU types.** Not all workloads need the same GPU. A small classification model runs fine on an L4-class GPU, while a 70B model's weights take about 140 GB at 16-bit precision, more than one 80 GB GPU of the A100 or H100 class holds, at a much higher hourly price. Plan for at least two such GPUs, more once the KV cache is counted, or quantize: at 8 bits the weights fit on one with little room left for the KV cache, and at 4 bits with room to spare (Module 17, Model Quantization). Create separate node pools: a "small-gpu" pool with L4/T4 for lightweight models, a "large-gpu" pool with A100/H100 for large open-weight models. Use node selectors and tolerations to direct workloads to the appropriate pool. This keeps a cheap classification task from occupying an expensive large GPU.

**Bin-packing for GPU utilization.** A single A100-80GB can serve multiple small models simultaneously (if total VRAM fits). A vLLM instance serves one base model, plus LoRA adapters of that model, so different models on one GPU need one instance per model. Give each instance its own MIG partition, or run them on a time-sliced GPU with each held to its share of memory by `--gpu-memory-utilization`, as in the vLLM documentation's example of two instances at 0.5 each (both sharing methods are described below). Model multiplexing, which loads models into a pool of replicas on demand and evicts the least recently used one, belongs to serving layers such as Ray Serve. The scheduler should pack small models onto shared GPUs before allocating dedicated GPUs. Target: >70% GPU memory utilization across the cluster. Monitor with NVIDIA DCGM: if average utilization is below 50%, you are overpaying.

### NVIDIA GPU Operator

Setting up GPU nodes manually requires installing NVIDIA drivers on each node, configuring the NVIDIA Container Toolkit, deploying the device plugin, and managing driver version compatibility across the cluster. The NVIDIA GPU Operator automates all of this through a single Helm chart. It deploys the driver container (compiles the driver for the node's kernel), the container toolkit (nvidia-container-runtime), the device plugin (exposes GPUs as Kubernetes resources), DCGM exporter (GPU metrics for Prometheus), and the GPU Feature Discovery daemon (labels nodes with GPU model, driver version, and capabilities). The result: adding a GPU node to the cluster requires zero manual configuration, the Operator detects the GPU hardware and provisions everything automatically. This makes GPU nodes as operationally simple as CPU nodes.

### Multi-Instance GPU (MIG)

NVIDIA A100 and H100 GPUs support Multi-Instance GPU: hardware-level partitioning of a single physical GPU into up to 7 isolated instances, each with dedicated compute units, memory, and memory bandwidth. Unlike software-based sharing, MIG provides full isolation: a workload in one MIG instance cannot access the memory or affect the performance of another instance. For inference workloads, MIG enables running multiple small models on a single expensive GPU. A single H100 (80GB) can be split into 7 instances of approximately 10GB each, serving 7 independent inference endpoints. Kubernetes supports MIG through extended resource types: instead of requesting `nvidia.com/gpu: 1` (a full GPU), a pod requests `nvidia.com/mig-1g.10gb: 1` (one MIG instance with 1 compute slice and 10GB memory). The GPU Operator's MIG manager handles partition creation and lifecycle.

### Time-Slicing vs MIG

Time-slicing shares a GPU across multiple pods by alternating access: similar to how a CPU time-shares across processes. It is simpler to configure (a single ConfigMap sets the replica count) and works on any NVIDIA GPU, not just A100+. However, time-slicing provides no memory isolation: all pods sharing the GPU see the full GPU memory, and a pod that allocates too much VRAM can cause out-of-memory errors that crash other pods on the same GPU. Performance is also unpredictable: pods contend for compute cycles.

MIG provides full hardware isolation but requires supported hardware (A100, H100, and newer) and reduces flexibility because partition sizes are fixed to predefined profiles (1g.10gb, 2g.20gb, 3g.40gb, etc.). Changing partitions requires draining workloads from the GPU.

The practical rule: use time-slicing for development and testing environments where isolation is not critical and cost savings from GPU sharing outweigh stability risks. Use MIG for production inference where workload isolation and predictable performance are requirements.

### Practical GPU Scheduling

In pod specifications, request GPU resources through `resources.limits` with `nvidia.com/gpu: 1` for a full GPU or `nvidia.com/mig-1g.10gb: 1` for a MIG partition. GPU resources in Kubernetes are limit-only. There is no concept of GPU "requests" separate from "limits," so every GPU resource specified is guaranteed exclusively to the pod. Always pair GPU allocation with explicit memory limits on the container (`resources.limits.memory`) to prevent the application from consuming node memory beyond what the GPU workload requires. For clusters with mixed GPU types, use node selectors (`nvidia.com/gpu.product: NVIDIA-H100-80GB-HBM3`) or node affinity rules to direct workloads to the correct hardware, preventing a lightweight inference task from being scheduled on a premium GPU node.

## Deploying an Agent Is Not Deploying a Service

Everything above assumes the unit of deployment is a service: a long-lived process, a stable image, a request that arrives and completes. An agent breaks two of those assumptions, and the deployment shape has to change with them.

**An agent's work is not uniform, so one container per agent is the wrong granularity.** Reading a file, editing a string, and running `git status` do not need a Linux userspace, while `npm install` and native binaries do. Cloudflare's `@cloudflare/computer`, released in August 2026, split the difference at runtime: a lightweight isolate for file and data work, a container when the command genuinely needs one, both over a shared SQLite-backed filesystem exposed to the container by FUSE mount. Its stated target was that containers cover under 10% of an agent's operations (Module 03, Agent Architectures). The generalizable point is that a single isolation level for a session either over-isolates the cheap work or under-isolates the risky work, and you get to pick which mistake.

**Agent environments hold state that ordinary pods do not.** Two products of 2026 showed it: Cursor's Builds prepared environments in advance and forked warm machines, and xAI's Grok Bot kept a persistent cloud computer running on a schedule. Anything persistent accumulates files, cookies, credentials, running processes, half-finished task state, and occasionally a stale error that outlives its task. Treat that environment as a stateful resource with a lifecycle: TTL, snapshot and rollback, base-image patching, secret scanning, permission revocation, and guaranteed destruction. A pod you forget about is idle cost. An agent environment you forget about is idle cost holding live credentials.

**Cold start belongs in the SLA.** Browser startup, repository clone, and dependency install land inside the latency a user experiences. Optimizing token throughput while an agent waits 40 seconds for `npm install` is measuring the wrong half of the request.

**When to ignore all of this.** A run that finishes in minutes, holds no state, and calls two read-only APIs is a container job. Use one. The machinery above earns its complexity on multi-step work where environment preparation, recovery, and audit already appear in the cost of a result.

## Key Takeaways

Docker images for LLM require optimization of size and build time. Multi-stage builds, proper layer ordering, and base image selection impact efficiency. JVM in containers requires UseContainerSupport, MaxRAMPercentage, and GC selection. Health checks distinguish between liveness (application is running) and readiness (ready to accept traffic). Readiness can account for caches and connections but not external LLM API availability.

Kubernetes Deployment with proper resources, probes, and affinity ensures stability. Pod Anti-Affinity is critical for high availability. HPA with custom metrics reflects load better than CPU-based scaling. Behavior configuration prevents flapping. Ingress requires timeout adjustments for long-running operations. The standard 60 seconds is insufficient. Secrets management requires encryption at rest, external secret management, and rotation procedures.
