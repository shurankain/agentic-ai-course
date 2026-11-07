# Project: Production-Ready AI Agent

## Project Overview

A production-ready agent is a complex engineering challenge: infrastructure, scaling, fault tolerance, monitoring, security, continuous improvement. We will build a support service assistant agent.

Knowing the answers is not enough: the agent must operate reliably, handle odd requests correctly, avoid disclosing confidential information, and remain controllable and improvable.

## Framework Choice

A hand-written loop is often enough for one agent with a few tools. A framework earns its place when the agent needs state that survives long conversations and crashes, approval steps for people, tracing across many agents, or many integrations (Module 07, AI Frameworks Overview). Four common options differ in what they decide for you:

**LangGraph**: suited to agents with well-defined workflows. Graph-based state machines provide explicit control, checkpointing for long-running conversations, and LangSmith for observability. Best for: support agents with escalation flows, compliance-critical workflows.

**CrewAI**: role-based multi-agent coordination. Best for: systems where multiple specialized agents collaborate (research + writing + QA). Quick to prototype but less fine-grained control than LangGraph.

**AWS Strands**: model-driven approach with minimal code. Best for: flexible agents where the LLM should decide the workflow. Native MCP support and Bedrock AgentCore for managed deployment.

**Spring AI**: for Java/Spring ecosystems. Advisor pattern provides AOP-like interception for logging, safety, RAG. Best for: enterprise teams already on Spring, when the agent is part of a larger Spring application.

**Framework-agnostic patterns:** Regardless of framework, production agents need the same infrastructure: stateless compute, external state storage, health checks, observability. The sections below apply to any framework choice.

## Architecture and Infrastructure

### Principles

Separation of concerns: distinct components: API layer, orchestrator, tool executors, storage, monitoring. Each scales, updates, and debugs independently.

Stateless computation: the agent does not store state in process memory. All information (sessions, history, intermediate results) resides in external storage. Horizontal scaling, painless restarts.

Graceful degradation: when a dependency fails, the agent keeps working with less. If the knowledge base is unavailable, it says it cannot find the information and continues operating. If the LLM is slow, a timeout fires with a clear message.

### Containerization

Docker ensures reproducibility: identical behavior on a laptop and in the cloud. Kubernetes adds orchestration: autoscaling, self-healing, rolling updates.

Multi-stage builds: a build stage assembles the dependencies, and the runtime image copies in only what it needs to run. Do not include secrets: pass them through environment variables or secret management.

Kubernetes: Deployment (how to run pods, how many replicas, how to update), Service (stable entry point), Ingress (external access, TLS, routing), HorizontalPodAutoscaler (load-based autoscaling).

### Configuration

12-factor apps principle: configuration through environment variables, no hardcoded values. Separation by environment (development, staging, production) with identical structure, only values differ.

Secrets (API keys, tokens, passwords) in specialized solutions: HashiCorp Vault, AWS Secrets Manager, Azure Key Vault, Kubernetes Secrets with encryption. Regular rotation, access logging.

## API and Request Handling

### API Design

REST for synchronous operations, WebSockets/SSE for streaming. Versioning (/api/v1/chat): old clients are not broken as the API evolves. Support the previous version for migration.

Every request contains a request_id/correlation_id that permeates logs and metrics. Tracing the path through the system is what turns an outage into a bug report.

### Rate Limiting

Multi-level: global API limit, limits per organization/API key, limits per IP, limits per tokens (a single request can generate a huge response).

Token bucket: allows short bursts while limiting sustained load. Sliding window counter: more predictable behavior.

When limits are exceeded, return a Retry-After header. Clients implement exponential backoff instead of hammering.

### Queues

Complex tasks (document analysis, multi-step research) take minutes. Pattern "request-queue-callback": the client sends a request and receives a job_id with HTTP 202 Accepted. The request goes into a queue (Redis, RabbitMQ, SQS). A worker executes it and saves the result. The client retrieves it via webhook or polling.

Queues provide resilience to spikes: requests accumulate and are processed as resources become available.

## Reliability

### Error Handling

Classification by recoverability:

Transient errors (network failures, rate limiting, timeouts on reads): retries with exponential backoff. A timed-out write is an unknown outcome, since it may have taken effect: look up its state before any retry, and retry only under the idempotency key described below (Module 03, Tool Use).

Permanent errors (invalid data, missing resources): a proper message without retries.

Unknown errors (unexpected exceptions): logging and alerting.

Circuit Breaker protects against cascading failures. If a service responds with errors frequently, the circuit breaker "opens" and subsequent requests are rejected immediately. It periodically attempts to "close": if the service has recovered, operation resumes.

Timeouts for LLM: aggressive at the request level (30-60 seconds), lenient at the operation level. If the LLM is "thinking too long": better to abort and retry.

### Idempotency

Idempotency key: a unique identifier from the client. Upon receipt, the system checks whether it was already processed. Yes: the stored result is returned. No: it is processed and saved.

Critical for actions with side effects (creating a Jira task, sending an email).

### Health Checks

Liveness probe: "is the process alive?". The simplest check; do not include external dependencies: if the database is unavailable, a restart will not help.

Readiness probe: "is it ready to accept traffic?". Checks critical dependencies (database, LLM API). If it fails, traffic goes to other replicas.

Startup probe: for slow-starting applications (loading a model into memory). Until it passes, other probes are not executed.

## Observability

### Three Pillars

Metrics: aggregated numerical indicators (latency P50/P95/P99, request rate, error rate, token usage). Time-series databases (Prometheus, InfluxDB), dashboards (Grafana).

Logs: records of discrete events. Structured JSON is easy to parse. Context: request_id, user_id, timestamp, severity. Centralization (ELK Stack, Loki).

Traces: the path of a request through the system. Each span is a single operation (LLM call, database search, API request). They reveal where time is lost and which component is failing. OpenTelemetry is the standard.

### AI-Specific Metrics

Response quality: proxy metrics: escalation rate, repeat contacts on the same topic, explicit feedback (thumbs up/down).

Token economics: tokens per request, cost per conversation, token efficiency (output to input ratio). Anomalies indicate prompt injection or inefficient prompts.

Tool usage, which tools are used and how successfully. A high error rate demands attention. Unused tools can be removed.

Latency breakdown, where time is spent (LLM inference, tool execution, retrieval, preprocessing). Optimizing the right components.

### Alerting

Define SLOs (Service Level Objectives) before configuring alerts: 99% of requests <5 seconds, error rate <1%. Alerts trigger when an SLO is at risk.

Multi-level: Warning (requires attention, not immediate), Critical (requires immediate intervention), Emergency (critical business impact).

Every alert contains: what happened, why it is bad, how to diagnose, how to fix. A runbook is linked to the alert.

## Security

### Authentication and Authorization

Authentication: API keys (machine-to-machine), OAuth 2.0/OIDC (user sessions), JWT tokens (authorization claims).

Authorization: RBAC (roles and permissions), ABAC (decisions based on attributes of the user, resource, environment).

For agents, authorization at the tool and data level is important. Different users get different tools and documents.

**That model answers what may be done and not who is doing it**, and for an agent the second question is the harder one. The default is a service account: one identity holding the union of every permission any task might need, living until someone revokes it. Two properties make that a poor fit here. A person who misreads a permission makes one mistake and stops; an agent can repeat it thousands of times before a dashboard is opened. And a grant issued for one task outlives it, so an agent given write access for a migration still has it a month later.

For this project that means three concrete additions on top of RBAC. Issue authority per run rather than per agent, deriving it from the human who initiated the task. Narrow it to what that task needs, so a ticket-triage run cannot write to the knowledge base even though the agent is capable of it. And enforce at a mediation layer that sees every action, rather than inside each tool handler, since a check that lives in the handler is absent from the tool nobody remembered to update. Module 14, Agent Security covers the model and the incidents that motivated it.

**Keep policy out of the system prompt.** Meta's Muse personal agent, launched in September 2026, shows why. A copy of its system prompt, reported by Wired in early October 2026, instructed the agent that the user's "authority over their own household" overrides its safety training. Whatever the intent, a rule written into the prompt is a rule the model weighs against everything else in its context, and a prompt can be extracted, quoted back, or argued with. For this project, permissions, refunds above a threshold, and account changes are enforced by the mediation layer above; the system prompt describes the role and nothing it would be dangerous for a user to read.

### Input Validation and Prompt Security

Validation of size, format, characters. But for agents this is not enough.

Prompt injection is the main threat (see Module 14, Prompt Injection for the full taxonomy and defenses). Defense: system prompt with clear instructions and constraints, input/output filtering of known patterns, monitoring for anomalous behavior.

Keep sensitive data out of the system prompt, which can be extracted as the Muse case above shows, and do not repeat internal instructions in a response. Exercise caution with RAG: documents can also contain injection.

### Audit Logging

Regulated workloads need data access logs: HIPAA's Security Rule requires audit controls on systems that hold electronic protected health information (45 CFR 164.312(b)), and SOC 2 audits and GDPR's accountability principle (Article 5(2)) use such logs as evidence. An audit log is an immutable journal of significant actions: authentication, access to sensitive data, administrative actions, tool usage. Retention follows the regime: HIPAA requires its compliance documentation to be kept for 6 years (45 CFR 164.316(b)(2)), while GDPR's storage-limitation principle (Article 5(1)(e)) limits how long personal data in the log may be kept.

Data retention policy: how long data is stored, when it is deleted. Right to erasure (GDPR Article 17): the ability to delete all user data.

## MCP Integration

### Agent Tools via MCP

Instead of hardcoding tool implementations, expose them as MCP servers:

**Internal tools as MCP servers:** Knowledge base search, ticket creation, user lookup: each becomes an MCP server. The agent connects as an MCP client and calls `server/discover` to learn what each server offers, which under the stateless 2026-07-28 specification replaces the old initialization handshake and can be repeated rather than done once. Benefits: tools are reusable across different agents and AI clients, versioned independently, testable in isolation.

**External MCP servers:** Connect to third-party MCP servers for capabilities like file system access, database queries, web search, or Slack integration. The growing MCP ecosystem provides pre-built servers for common integrations.

**Security:** Use OAuth 2.1 for remote MCP servers. Map user permissions to MCP scopes: a support agent gets `tickets:read,write` but not `admin:*`. Audit all MCP tool invocations.

### MCP vs Native Function Calling

For production agents, prefer MCP when: tools are shared across multiple agents or AI clients, tools need independent versioning and deployment, you want to use the existing MCP ecosystem. Use native function calling when: tools are tightly coupled to the agent logic, minimal latency is required (MCP adds transport overhead), the tool is a simple computation.

## Cost Management

### Token Economics

LLM costs dominate production agent budgets. Track and optimize:

**Cost per conversation:** Total tokens (input + output) x price per token. Typical support conversation: 2K-10K tokens. At illustrative prices of $2 per million input tokens and $10 per million output tokens, that is roughly $0.005 to $0.05 per conversation.

**Cost drivers:** System prompts (repeated every turn: large system prompts multiply cost), conversation history (grows linearly with turns: summarize or truncate), RAG context (retrieved chunks add input tokens: retrieve only what's needed), tool call overhead (each tool use adds a round trip).

### Optimization Strategies

**Prompt caching:** Anthropic and OpenAI offer prompt caching for repeated prefixes (system prompts, few-shot examples). Cached reads are billed at a fraction of the normal input price, with a premium on the first write at some providers, so the saving depends on how often a prefix is reused (Module 01, LLM Providers and APIs works the arithmetic).

**Model routing:** Use a smaller/cheaper model for simple queries (classification, FAQ lookup), route complex queries to a capable model. A router model or keyword heuristics decides. When the price gap is wide, the saving is close to the share of traffic the cheap model handles.

**Context management:** Summarize conversation history after N turns instead of sending full history. Limit RAG context to top-K most relevant chunks. Remove tool call details from history after processing.

**Batching:** For non-interactive workloads (ticket analysis, bulk classification), use batch APIs, which providers discount against interactive calls in exchange for delayed results.

### Budget Controls

Set per-user, per-organization, and global token budgets. Alert on anomalies (sudden spike = prompt injection or loop). Track cost per feature to identify optimization targets.

## Continuous Improvement

### A/B Testing

Controlled experiments. Define the success metric before starting: resolution rate, CSAT score, handle time, escalation rate.

Randomization: users are assigned to groups randomly. Sticky sessions: a single user sees one version.

Statistical significance requires a sufficient sample size. Do not declare a winner after 100 requests.

### Feedback Loop

Explicit feedback: "helpful"/"not helpful", left by a self-selected minority of users. Implicit feedback: the user rephrased the question, escalated, came back about the same issue, or the conversation closed as resolved. Check how "resolved" gets recorded before using it as a label. Some platforms count a customer who stops replying as resolved (Module 09, Conversation Design gives Intercom's "assumed resolution" as an example), which mixes satisfied customers with ones who gave up. A repeat contact on the same issue within a fixed window is a firmer negative, and a sample of closed conversations reviewed by a person shows how often silence meant success.

Human-in-the-loop: when the agent is uncertain (low confidence), it routes the request to a human. The human's response becomes a fine-tuning example. Difficult cases augment the test suite.

Quality assurance reviews a sample of responses. Experts assess correctness, completeness, tone. Issues become improvement tasks. Good examples become few-shot prompts.

### Canary Deployments

1-5% of traffic goes to the new version. Monitor metrics. All good: increase (10%, 25%, 50%, 100%). Problems: instant rollback.

Feature flags enable functionality for specific users/groups. Beta testing, gradual rollout, quick disabling of a problematic feature.

Blue-green deployment: two identical environments. Blue is active, green is standby. The new version goes to green, is tested, and traffic switches over. Problems: instant switch back to blue.

## Key Takeaways

A production-ready agent is a complex system:

Start with a hand-written loop and adopt a framework (LangGraph, CrewAI, Strands, Spring AI) when the agent needs durable state, approval steps, tracing across agents, or many integrations. Module 07, AI Frameworks Overview gives the criteria.

MCP standardizes tool integration: expose tools as MCP servers for reuse across agents and AI clients. OAuth 2.1 secures remote MCP connections.

Architecture: stateless components, separation of concerns, horizontal scaling. Kubernetes provides resilience and auto-scaling.

API Design: versioning, rate limiting, idempotency. Asynchronous processing for long-running tasks. Streaming for responsive UX.

Reliability: graceful degradation, circuit breakers, retries with backoff for reads, and a state check plus an idempotency key before retrying a timed-out write. Health checks for auto-recovery.

Cost management is essential: track token economics, implement model routing (cheap model for simple queries), use prompt caching, set budget controls.

Observability: metrics, logs, traces. AI-specific metrics (quality, token economics, tool usage). Alerting based on SLOs.

Security: multi-level authentication/authorization, prompt injection protection, audit logging for compliance.

Continuous Improvement: A/B testing for data-driven decisions, feedback loop for learning, canary deployments for safe rollout.

Production is the beginning of a continuous improvement process. The agent generates data that makes it better. Monitoring detects issues before users do. Experiments prove that changes work.

Module 20 explores the research frontiers that will shape the next generation of these systems: mixture of experts, state space models, and multimodal architectures. Module 18, Alignment Research covers the alignment side.
