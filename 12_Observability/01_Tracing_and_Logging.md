# Tracing and Logging for LLM Applications

## Unique Observability Challenges of LLM Systems

Observability of LLM applications differs from traditional systems. Non-determinism means that identical inputs produce different outputs. Understanding a problem requires knowing exactly what happened in a specific request: prompt, context, parameters, response.

Multi-step nature of agents creates complex operation chains. An agent may make ten LLM calls, invoke five tools, and query RAG. Without tracing, localizing the problem is virtually impossible. External dependencies add unreliability: latency, errors, rate limiting. High cost requires tracking every token.

## Three Pillars of Observability

Logs: discrete events with timestamps and context. They provide detailed information about specific events but are difficult to aggregate.

Metrics: aggregated numerical data. They allow seeing trends and anomalies at scale but lack details of specific incidents.

Traces: linked sequences of operations. They reveal the structure of complex operations and time distribution across components.

## Anatomy of an LLM Application Trace

Unlike traditional distributed systems, LLM traces have specific nesting patterns. The root span covers the entire user request, containing a preprocessing span, then the main agent loop span with nested operations: LLM calls for reasoning, tool invocations, final response synthesis. It concludes with a postprocessing span.

**Span Design Principles:**

**Semantic Boundaries**: each span represents a semantically cohesive operation.

**Measurability**: each span has measurable attributes: duration, token count, result size.

**Debuggability**: spans provide sufficient information for debugging, balancing detail and volume.

**Cardinality Control**: avoid high-cardinality attributes in labels. Use them as metadata instead.

**Trace Components:**

**Trace** contains a unique trace_id, timestamps, context metadata, and overall status.

**Span**: an individual operation with a span_id and a reference to parent_span_id. Spans form a tree structure.

**LLM Span**: a specialized span for model invocation. Contains: model name and provider, the prompt (full text or a hash, depending on privacy policy), response, token count, generation parameters, latency.

**Tool Span** captures tool name, parameters, result, execution time, status.

**Retrieval Span** stores the search query, retrieved documents with IDs, similarity scores, execution time.

**Agent Step Span**: a single agent step in the ReAct loop with think and act phases.

## What to Include in a Trace

Required information: identifiers, timestamps, operation type, status, basic metrics.

Model information: provider, name, version, parameters.

Request context: user_id, session_id, environment, service version.

Inputs and outputs, with caution due to data volume, privacy, and security. Trade-offs: logging only for errors, sampling, PII masking, separate secure storage.

For incident work, a trace also needs the versions that let someone rebuild the run: the pinned model snapshot, the prompt and tool schema versions, the version of the policy that authorized each action, and the application version. Module 13, Reliability Engineering for Agents lists the full reproducibility bundle and the owners an incident needs.

## Structured Logging

Structured logs in JSON format are easy to parse and aggregate. Each log entry contains a trace_id for linking to traces, timestamp, event type, and relevant metadata.

Event types: llm_call_started, llm_call_completed, llm_call_failed, tool_executed, agent_step, retrieval_completed.

Levels: ERROR for failures, WARN for abnormal situations, INFO for normal events, DEBUG for detailed information.

MDC allows automatically adding trace_id and user_id to all logs within a request scope.

## OpenTelemetry for LLM

OpenTelemetry is the vendor-neutral standard for distributed tracing, and it needs adaptation for LLM use cases.

**Semantic conventions for GenAI.** OpenTelemetry defines semantic conventions for generative AI under the `gen_ai.*` namespace: the provider, the operation, the model requested and the model that served the request, token usage, finish reasons, and, from 2025, spans for creating and invoking agents and for executing tools. Following them is what makes cross-provider dashboards possible, because one panel can show token consumption and latency across hosted and self-hosted models when every instrumentation writes the same attributes.

The conventions were still in Development status in late 2026, and their names changed along the way. In August 2025 the attribute that names the provider was renamed, and in June 2026 the GenAI conventions moved out of the core semantic-conventions repository into one of their own. Instrumentations keep emitting an older version by default and switch to the latest experimental names when `OTEL_SEMCONV_STABILITY_OPT_IN` is set to `gen_ai_latest_experimental`. Pin the convention version your dashboards expect, read the changelog before upgrading instrumentation, and keep attribute names in one place in your queries, so a rename costs one edit.

**Trace context across an MCP boundary.** The MCP 2026-07-28 specification documents OpenTelemetry trace context propagation in the `_meta` field, using the standard `traceparent`, `tracestate`, and `baggage` keys. This is the first standardized way to carry a trace across the client-server boundary, and it closes a specific gap: before it, a span ended at the tool call and resumed as an unrelated trace inside the MCP server, so a slow tool looked like unexplained latency in the agent. Propagating `traceparent` through `_meta` puts the server's work in the same trace as the agent turn that caused it, which is what makes "the agent took 40 seconds" resolvable into which tool, which query, and which downstream call.

**Trace context across the execution plane.** The MCP boundary is not the only one an agent trace crosses. Where the agent's commands actually run has become a separate layer from where its decisions are made, see Module 03, Agent Architectures, and by 2026 platforms picked the runtime per operation: a lightweight isolate for a file edit, a full container only when a native binary or a package install demands one. That is good for latency and for isolation, and it fragments the trace, because a single agent turn can touch two or three runtimes with different lifetimes.

Instrument it the same way as the MCP boundary, by propagating `traceparent` into whatever the runtime receives. Two attributes are worth setting on the span beyond the standard set: which runtime class served the operation, and whether it was a cold start. Without the first, a latency distribution has two modes and no explanation. Without the second, container startup shows up as slow tool execution, and the obvious response is to optimize a tool that was never slow.

There is a subtler reason to record the runtime. The model plane and the execution plane release on different schedules, which is the point of separating them, and it means a behavior change can originate in either. A trace that captures the model version but not the runtime leaves you unable to answer which one moved.

**Span structure for agent traces.** A typical agent trace has a hierarchical span structure: root span (the full user request) contains an agent loop span, which in turn contains LLM call spans and tool call spans. Each LLM call span captures: model name, prompt hash (not the full prompt text, to preserve privacy and reduce storage), token usage (input and output), latency, and finish reason. Tool call spans capture: tool name, input parameters (with PII masking applied), execution duration, and success or failure status. For multi-step agents, each iteration of the agent loop is a child span. This makes it straightforward to identify which iteration caused a failure or consumed excessive tokens.

**Practical integration.** Most LLM frameworks can emit OpenTelemetry spans, natively or through instrumentation packages, and Spring AI does so through Micrometer's OTLP bridge. For custom agents, wrap each LLM call and tool call in a span, set the `gen_ai.*` attributes of the convention version you pinned, and export to any OTLP-compatible backend. The derived metric to track is **tokens per successful task completion**. This efficiency metric combines cost and quality into a single number. A rising tokens-per-task trend signals prompt degradation, unnecessary tool calls, or agent loops growing longer over time.

## Specialized LLM Observability Platforms

Platforms specialized in LLM observability add what a general tracing backend lacks: an understanding of prompts, completions, and token costs, built-in visualizations, integration with evaluation, and a playground for experiments. They come in three kinds. Ownership and licensing in this market changed often in 2025 and 2026, so check both before committing, and prefer a platform that ingests OpenTelemetry so the instrumentation outlives the platform choice.

**Framework-native platforms** such as LangChain's LangSmith integrate most deeply with their own framework: chain visualization, prompt versioning, datasets built from production traces, user feedback linked to runs, and built-in evaluation. LangSmith offered self-hosting only as an add-on to its Enterprise plan.

**Open-source platforms you can self-host**, such as Langfuse and Arize Phoenix, suit data-residency and budget constraints. Langfuse moved its remaining product features to the MIT license in June 2025 while keeping enterprise security features under a commercial license, and ClickHouse acquired it in January 2026 with no announced licensing change. Phoenix started with embedding and drift analysis, including UMAP views of query clusters, and removed those views along with its model-inference features in February 2026 (Arize Phoenix migration notes, version 13). Its tracing, LLM-based evaluators, and experiments remained.

**Proxy-based gateways** such as Helicone sit between the application and the provider and log every call without instrumentation code. Helicone is open source and self-hostable, and its history shows the ownership risk: Mintlify acquired it in March 2026 and put it into maintenance mode.

## Production Checklist

**Minimum set:**
- Tracing of all LLM calls with complete information
- Structured logging with trace_id correlation
- Error tracking with alerting
- Cost monitoring with budget alerts
- Retention policy defined

**Advanced set:**
- User feedback collection (feedback collection pipeline)
- Evaluation on golden datasets (weekly)
- Drift detection on embeddings
- A/B testing prompts with metrics
- PII masking in logs
- Compliance audit trail

## PII Masking in Traces

LLM traces contain sensitive data by nature: user inputs often include names, emails, phone numbers, addresses, medical information, and financial data. Storing this unmasked creates legal liability under GDPR (EU), CCPA (California), HIPAA (healthcare), and other privacy frameworks. PII masking is not optional for production systems.

**What to mask:** Personally identifiable information varies by jurisdiction but generally includes: email addresses, phone numbers, government IDs (SSN, passport), credit card numbers, physical addresses, full names (when combined with other identifiers), medical records, financial account numbers. The challenge: aggressive masking can destroy debugging value, while insufficient masking creates compliance risk.

**Masking approaches, from simple to sophisticated:**

**Regex-based masking**: pattern matching for structured PII (emails, phone numbers, credit cards, SSNs). Fast and deterministic. Handles well-formatted data but misses unstructured mentions ("my social is nine four three..."). Typical implementation: a pre-processing pipeline that runs regex patterns before trace storage. Measure its recall on a labeled sample of your own traces before trusting it.

**NER-based masking**: Named Entity Recognition models identify PERSON, LOCATION, ORGANIZATION entities in free text. Microsoft Presidio is a widely used open-source library for this. Higher recall than regex (catches names, addresses in narrative text) but slower and can produce false positives (masking product names that resemble person names). On its own it misses structured identifiers such as card and account numbers, which is why it is paired with regex.

**Hybrid approach**: regex for structured patterns (fast, cheap, high precision) + NER for unstructured text (higher recall). Run regex first, NER second, and take the union of the results, as regulated deployments commonly do. For LLM traces specifically, apply masking to: user inputs, model outputs, tool call arguments, and tool results. Leave trace metadata (trace_id, timestamps, model name, token counts) unmasked. These are needed for debugging and contain no PII.

**GDPR/CCPA implications for trace storage:** Under GDPR, LLM traces containing personal data are "processing" that requires a legal basis. Article 17 (right to erasure) means you must be able to delete all traces associated with a specific user. This requires indexing traces by user_id, which many observability platforms do not support natively. Retention policies must account for both debugging value (short) and compliance requirements (varies by regulation). A common starting point: 7 days of full traces with masked PII, 90 days of aggregated metrics without PII, and compliance audit trails with pseudonymous identifiers, kept for as long as the obligation behind them requires. Pseudonymized records are still personal data under GDPR (Recital 26), so they need a retention limit like any other.

## Multi-Tenant Tracing

When a single observability platform serves multiple customers or business units, tenant isolation in traces becomes critical. Leaking one tenant's trace data to another is a security incident.

**Namespace isolation:** Each tenant's traces are stored in a separate namespace (project in LangSmith, organization in Langfuse), and every query is scoped to the authenticated tenant's namespace. That is the simplest model, and it rests on the platform's authorization checks over shared storage. Where a single flaw in those checks would be unacceptable, give each tenant its own instance or database, which costs more to run and makes cross-tenant queries impossible by construction.

**Per-tenant retention policies:** Different tenants may have different compliance requirements. A healthcare tenant may have to keep some records for years, under state medical-record laws or HIPAA's six-year rule for its compliance documentation, while a marketing tenant may prefer 30-day retention to minimize data liability. The observability platform must support per-namespace retention configuration.

**Tenant-aware cost attribution:** In multi-tenant deployments, each tenant should see only their own token consumption, cost, and performance metrics. This enables chargeback (billing tenants for their AI usage) and prevents cross-tenant information leakage through side channels (e.g., inferring a competitor's usage volume from aggregate metrics).

## Compliance Audit Trails

For regulated industries, observability is a legal requirement. Auditors will ask: what data did the AI system process? What decisions did it make? Who approved those decisions? Can you prove the system behaved correctly at a specific point in time?

**What auditors actually ask for:** In healthcare (HIPAA): who accessed patient data, when, for what purpose, and what the AI recommended. In finance (SOX): evidence that internal controls over financial reporting work, which for an AI step that feeds the books means a trace of its inputs, outputs, and approvals that an auditor can test. In any EU deployment (AI Act): evidence of human oversight for high-risk AI decisions, conformity assessment documentation.

**Immutable audit logs:** Audit trails belong in tamper-evident, append-only storage where entries cannot be modified or deleted outside a documented process. That process has to exist, because an erasure request under GDPR needs no court order and reaches audit records unless a legal obligation requires keeping them (Article 17(3)(b)). Options: append-only ledger databases (immudb; Amazon QLDB filled this role until AWS retired it in July 2025), cryptographic chaining (each log entry includes a hash of the previous entry), write-once storage (S3 Object Lock, Azure Immutable Blob Storage). Immutable storage costs more, and in regulated deployments it is the usual way to show that records were not altered. The laws themselves name no storage technology: HIPAA requires audit controls and protection against improper alteration (45 CFR 164.312(b) and (c)), and the AI Act requires providers of high-risk systems to keep automatically generated logs for at least six months (Articles 12 and 19).

**Practical architecture:** LLM observability traces, then PII masking pipeline, then two output streams: (1) debugging traces with masked PII to the observability platform (Langfuse, LangSmith) with short retention, and (2) compliance audit records to immutable storage with long retention and full metadata (but PII replaced with pseudonymous identifiers).

## Storage and Retention

LLM observability data is voluminous. Tiered storage: hot data in fast storage, cold data in archival storage. Sampling: 1% random + 100% errors + 100% slow requests. Retention policies: 7 days with full prompts (masked PII), 90 days of aggregated metrics, and pseudonymized compliance audit trails for as long as their legal obligation requires. Set each period from the obligation that covers that kind of record, and read the rule before quoting its number. HIPAA's six years apply to the compliance documentation its rules require, such as the Security Rule's policies, procedures, and records of required actions and assessments (45 CFR 164.316(b)(2)), and reach a trace only where the trace is itself one of those records. HIPAA sets no retention period for medical records, which state law governs (HHS, HIPAA FAQ 580). The seven years usually attributed to SOX bind the auditor, who keeps audit workpapers for seven years after the audit (SEC Rule 2-06 of Regulation S-X, 17 CFR 210.2-06, adopted under section 802 of the Sarbanes-Oxley Act). GDPR requires erasure on request unless a legal obligation requires keeping the record.

## Practical Tracing Implementation

A minimal tracer needs three records. A trace holds its identifier, the user, timestamps, and its spans. A span holds its own identifier, its parent's identifier, an operation type, timestamps, and a status, and a model-call span adds the model and the input and output token counts.

Start the trace where the request enters, keep the current trace and span in request-scoped context so nested calls find their parent without passing it along, and copy the trace identifier into the logging context so every structured log line, success or error, carries it. When the request ends, save the trace and clear the context, because a pooled thread would otherwise carry the old trace into the next request. Asynchronous code has to pass the context to each task explicitly, since thread-local storage stays on the thread that set it.

## Key Takeaways

- **LLM observability rests on three pillars (logs, metrics, and traces) but LLM-specific span types are essential.** Standard distributed tracing must be extended with LLM spans (tokens, prompts, parameters), tool spans, retrieval spans, and agent step spans.

- **PII masking is required for production traces.** Combine regex for structured patterns with NER for free text, measure recall on a labeled sample of your own traces, and mask before storage, in user inputs and model outputs alike.

- **Multi-tenant tracing requires tenant isolation.** A namespace scoped by the platform's authorization is the simplest form and a separate instance per tenant the strongest, and per-tenant retention policies and cost attribution prevent information leakage.

- **Compliance audit trails serve legal requirements as well as debugging.** Append-only logs on tamper-evident storage, such as write-once object storage or a ledger database, are the usual way to meet the audit and integrity duties of HIPAA, SOX, and the EU AI Act, none of which names a storage technology.

- **Follow the GenAI semantic conventions, and pin their version.** They were still in development in 2026 and renamed attributes along the way, so a dashboard depends on a convention version as much as on a schema.

- **Choose a platform by kind, and check its ownership and license.** Framework-native platforms suit teams inside that framework, self-hostable open-source platforms suit data-residency and budget limits, and proxy gateways suit a quick start. Instrument with OpenTelemetry so the platform can change without re-instrumenting.

- **Tiered retention balances debugging value and compliance cost.** 7 days of full traces with masked PII, 90 days of aggregated metrics, and pseudonymized audit trails kept as long as their legal obligation requires is a common starting pattern.
