# ML System Design for Interviews

ML System Design is one of the most challenging stages of interviews for Senior/Staff+ positions. It combines understanding of distributed systems with deep knowledge of ML/AI specifics.

For Staff+ positions at frontier AI companies, interviewers evaluate the ability to structure an ambiguous problem, make well-reasoned trade-off decisions, think about production concerns from day one, and communicate complex ideas simply.

---

## Framework for ML System Design

### RESHAPE Framework

**Before R, frame the problem.** Name the output the system must produce and the baseline it has to beat, because many prompts that ask for an LLM system describe a prediction, search, optimization, or data question (Module 03, Problem Framing and Baselines). One case: asked to design an LLM system that flags invoices likely to be paid late, a strong answer reframes it as tabular prediction, proposes a gradient-boosted baseline validated on later months than it was trained on, uses a language model only to extract fields from scanned invoices, and names the decision the score feeds, such as which accounts get an early reminder.

**R - Requirements:** Clarify functional (data types, features, integrations) and non-functional requirements (latency, throughput, availability, reliability).

**E - Estimation:** Perform calculations to understand scale: data volumes, required storage, network bandwidth, required number of GPUs/CPUs. This justifies architectural decisions.

**S - Service Architecture:** Design a high-level architecture with component separation, define service boundaries, communication protocols, integration points.

**H - How ML Works:** Deep dive into ML specifics, model selection and justification, feature engineering, training pipeline, online versus offline inference.

**A - API Design:** Design clear interfaces between components, define contracts, data formats, API versioning.

**P - Production Concerns:** Address monitoring of quality and performance metrics, A/B testing, rollback strategies, observability.

**E - Edge Cases:** Analyze failure modes, adversarial inputs, degradation upon component failure.

### Timing (45-60 minutes)

Requirements five to seven minutes (scope clarification, constraints), Estimation three to five minutes (back-of-envelope calculations), High-Level Design ten to twelve minutes (components and data flow), ML Deep Dive twelve to fifteen minutes (models, features, training), API & Storage five to seven minutes (interfaces, data schemas), Production five to seven minutes (monitoring, deployment), Q&A five minutes (answering follow-ups). The ranges add up to 45 to 58 minutes.

---

## Case Study 1: Enterprise RAG System

For background on RAG architectures and techniques referenced in this case study, see Module 06, Advanced RAG.

### Problem Statement

Design a RAG system for a large enterprise with 10M documents, supporting 1000 QPS with a sub-second time to first token.

### Requirements Clarification

Functional: what document types (PDF, Word, HTML, Confluence, Slack), is multi-turn conversation needed, is attribution required (links to sources), multi-language support.

Non-functional: time to first token P50 less than 500 milliseconds and P99 less than 2 seconds, with the rest of the answer streamed (a 500-token answer cannot finish in 500 ms at ordinary per-stream decode speeds), throughput 1000 QPS, availability 99.9%, freshness new documents available within 1 hour.

Constraints: data cannot leave the region (GDPR), some documents are confidential: access control is needed.

### Estimation

With 10 million documents at an average size of 10 kilobytes after text extraction, we get 100 gigabytes of text data. Assuming chunks of 500 tokens on average, we get approximately 5 chunks per document, totaling 50 million chunks.

Using a model with dimensionality of 1536 (e.g., text-embedding-3-small), each embedding occupies 6 kilobytes when stored in float32 format. The total embedding volume will be 300 gigabytes for all chunks.

At 1000 QPS, with about 3,000 input tokens per query (the top 5 retrieved chunks of about 500 tokens each, plus the instructions and the question) and 500 output tokens, the system processes about 3M prompt tokens and generates about 500K output tokens every second. Every input here is an assumption to confirm, and the two kinds of token cost differently: prompt tokens are processed in parallel during prefill, while each output token is a sequential decode step. Size the fleet from measured prefill and decode throughput at the latency objective you must meet, time to first token and time per output token. One blended tokens-per-second figure hides the difference (Module 17, Inference Architecture). For a rough bound, an assumed 12-16K output tokens per second per H100 on an 8B model would put decode alone at 30 to 40 GPUs before prefill, peak headroom, and redundancy, and a 70B model needs a multiple of that.

### High-Level Architecture

The architecture is built on a multi-layer principle:

Input Layer: Load Balancer distributes load across API Gateway instances, which handles authentication, rate limiting, and request routing.

Request Processing Layer: multiple Query Service instances process user requests in parallel. This enables horizontal scaling.

Orchestration Layer: coordinates the entire request processing pipeline: from query understanding through relevant information retrieval to response generation. This layer manages the interaction logic between components.

Specialized Services: Vector Store (e.g., Pinecone) for semantic search over embeddings, Reranking Service with a cross-encoder model for improving result relevance, LLM Gateway (vLLM or API providers) for generating final responses.

### ML Components Deep Dive

#### 1. Document Processing Pipeline

The document processing pipeline consists of sequential stages:

Extraction: Apache Tika or similar tools are used to extract text from formats (PDF, Word, HTML). Preserving the structural information of the document is important.

Chunking: semantic chunking is applied with awareness of document structure. Chunk size and overlap are parameters to measure on the corpus: start from a few hundred tokens with a small overlap, such as 500 and 50, and compare retrieval quality across two or three settings on your own queries. For long documents, hierarchical chunking creates both fine and coarse chunks for multi-level retrieval.

Embedding: each chunk is converted into a vector representation using an embedding model (e.g., text-embedding-3-small with dimensionality of 1536). These vectors represent the semantic meaning of the text.

Indexing: vectors are stored in a vector database with enriched metadata (title, section, date, author, access control labels). This allows filtering results based on metadata and access permissions.

#### 2. Retrieval Pipeline

Multi-stage process for extracting relevant information:

Query Understanding: the first step rewrites and expands the query. HyDE (Hypothetical Document Embeddings) generates a hypothetical answer and uses it for search. Multi-query generates several query variations for broader coverage.

Initial Retrieval: parallel search is performed using two methods: semantic search through the vector store over embeddings (top-50 results) and keyword search through BM25 for exact term matching (also top-50). It is critically important to apply access control filters at this stage, verifying user permissions on documents.

Fusion: reciprocal rank fusion is applied to combine results from semantic and keyword search. This algorithm effectively combines rankings from different sources, giving advantage to documents ranked highly in both lists.

Reranking: the top-20 candidates after fusion pass through a cross-encoder model, which evaluates the relevance of a (query, document) pair more accurately than a bi-encoder. Finally, the top-5 most relevant chunks are returned.

Trade-offs, with illustrative numbers to replace with your own measurements: hybrid search might add 15% to relevance for 20 milliseconds of latency over pure semantic search, cross-encoder reranking 25% for 100 milliseconds, and HyDE query expansion 10% on vague queries for 150 milliseconds. In an interview, say how you would measure each.

#### 3. Generation Pipeline

The final response generation process includes:

Prompt Construction: retrieved chunks are formatted into context while preserving metadata (source, date, author). Context window management is critically important: relevant chunks must fit within the model's limited context, prioritizing the most relevant ones and avoiding overflow.

LLM Generation: the model receives a system prompt, context, and the user's question. The prompt instructs the model to answer strictly based on the provided context, avoiding hallucinations, and to include citations in the format [1], [2] for source traceability.

Post-processing: extracting citation references from the model's response and matching them with original documents. Adding source metadata for display to the user. Validating that the response is indeed based on the provided context.

A typical enterprise RAG prompt includes clear instructions: "You are an enterprise assistant. Answer based ONLY on the provided context. If the answer is not in the context, say 'I don't have enough information.'" This is followed by a Context section with chunks_with_metadata, then Question with user_query, and a final directive: "Provide a clear concise answer with citations."

### Production Concerns

Monitoring: retrieval quality (MRR, NDCG on labeled queries), generation quality (faithfulness score via LLM-as-judge), latency (P50, P95, P99 per component), cost (tokens consumed per query).

Caching: semantic cache for similar queries, KV-cache for prefix caching, embedding cache for frequently accessed documents.

Access Control: document-level ACL stored in metadata, query-time filtering in vector store, audit logging of all requests.

### Follow-up Questions

"How do you update the index when documents change?" Incremental indexing with change detection. For critical documents, sync update; for the rest, batch processing every 15 minutes.

"How do you handle very long documents?" Hierarchical retrieval: first find relevant sections (coarse), then chunks within sections (fine).

"How do you combat hallucinations?" Multi-layer approach: chain-of-thought prompting, citation verification, confidence scoring, human review for low-confidence.

---

## Case Study 2: LLM Serving Infrastructure

### Problem Statement

Design a multi-tenant LLM serving infrastructure supporting multiple models, 10K QPS, with cost optimization.

### Requirements

Multi-model: hosted frontier models from more than one provider, open-weight models, and custom fine-tunes. Multi-tenant: 100+ enterprise customers. Latency: streaming TTFT less than 500 milliseconds. Cost: minimize while meeting SLOs. Isolation: tenant data isolation.

### High-Level Architecture

Multi-layer architecture for multi-tenant LLM serving:

API Gateway (Kong or similar): the entry point provides tenant authentication, rate limiting by pricing tiers, request routing, and consumption metering for billing.

Router/Orchestrator: an intelligent layer that makes model selection decisions based on task type, tenant SLA, and current availability. Manages fallback chains when providers are unavailable and load balancing across instances.

Backend Provider Layer: External OpenAI Gateway (access to GPT models via API), External Anthropic Gateway (access to Claude models), Self-hosted vLLM Cluster (own GPUs for open-source models and fine-tuned versions), Self-hosted SGLang (alternative inference engine for optimizing specific use cases).

### Intelligent Router

Logic for intelligent request routing:

Tenant Preferences: the first level checks tenant configuration. If a client has a preferred model (e.g., due to compliance requirements or completed validation), the request is routed directly to it.

Task Classification: prompt analysis to determine the task type: simple Q&A, coding, complex reasoning, summarization, and so on. A lightweight classifier or rule-based approach based on keywords and query structure is used.

Cost-Quality Optimization: based on the task type, the optimal model is selected. For simple_qa a provider's high-volume tier is enough. For coding, pick the model with the best results on your own coding tasks, and for complex reasoning the frontier tier, despite the cost.

Fallback Chain: if the primary model is unavailable or returns an error, the request is automatically rerouted to a fallback model. This ensures high service availability.

### Where the Keyword Router Falls Down

The design above is the answer most candidates give, and it is a reasonable first pass. Expect the interviewer to push on it, because production routers have moved past it and the gaps are specific.

**Complexity and task type are separate questions.** A keyword classifier answers "what kind of task is this" and then infers difficulty from the category, which fails on the easy instance of a hard category and the hard instance of an easy one. Production designs split the decision: predict complexity first, keep the easy majority on a cheap path regardless of category, and route only the remainder by task type. Cursor's router, as Cursor described it in August 2026, did exactly this, scoring each turn for predicted user satisfaction before any category was considered.

**Where do the labels come from?** This is the question that separates a designed router from a described one, and a candidate who has not thought about it will stall. Human labeling does not scale and gets stale, so the scalable starting point is behavioral: derive the signal from what the user did next, counting moving on to a new task as positive and immediately correcting or retrying as negative. Labels then arrive with every turn, which is what lets the router track model changes instead of decaying against them. A candidate who stops there has described a proxy and called it ground truth. Moving on can mean the answer worked. It can also mean the user gave up, fixed the output by hand without saying so, solved the problem in another tool, or accepted a wrong answer without checking it. The strong answer says how the proxy gets checked:

1. Write down what the proxy is supposed to mean and what else could produce it.
2. Audit a random sample against explicit judgments or delayed outcomes: a revert within a fixed number of days, a reopened ticket, a bug traced to the change, the user returning to the same task.
3. Report agreement between the proxy and the audit by task type, and recheck it whenever a model or the interface changes.
4. Keep a holdout with explicit labels, so the router can be checked against something it did not optimize.
5. Never optimize a short-term approval signal alone. Pair it with a quality or stability counter-metric.

Collection is free and validation is not, so the audit is the annotation cost of this design and belongs in the estimate. Two further points mark a senior answer. The logs hold an outcome only for the model the router chose, so comparing models on the same kind of request needs a small share of traffic routed at random with the choice probabilities logged. And each label should record which signal it rests on (the user continued, a reviewer accepted, an independent check passed, or nothing was observed), so that delayed and missing feedback stay states of their own and never count as silent positives. Module 11, Data Validity and Uncertainty, treats these points in full.

**Switching models has a cost the routing table does not show.** Changing model mid-session drops the prompt cache, so a router that switches to save a fraction of a cent on one turn can pay for a full prefill on the next. Routing decisions belong at session or task granularity rather than per turn, and the cache state belongs in the decision.

**Build the taxonomy from your own traffic.** A generic easy-medium-hard scale is not a taxonomy. The useful one enumerates what your tenants actually send, and it is the artefact that makes per-task model specialization possible. Module 03, Resource Optimization has the full treatment.

### Cost Optimization Strategies

Cascading Models: start with a cheap model; if confidence is low, use a more powerful model. The saving depends on the share of requests the cheap model settles and on the cost of the fallback calls.

Caching: an exact-match hit avoids a model call, but the hit rate is a measurement of the workload, and the cache still costs storage, invalidation, and a permission check on every hit. A hit is valid only when its key and lifetime preserve the answer's meaning: the same question, the same user scope, the same data version. A semantic cache (embeddings plus a similarity threshold) widens the hits and raises the risk of a wrong match. KV-cache sharing covers common prefixes.

Batching: continuous batching for self-hosted, request coalescing for API providers.

Spot/Preemptible GPUs: a discount for self-hosted serving that varies by provider, region, GPU type, and month, with graceful degradation upon preemption.

Production Concerns: rate limiting (per-tenant, per-model, global), quota management (token budgets, alerts), fallback (automatic failover between providers), observability (cost attribution, quality metrics per tenant).

---

## Case Study 3: Real-time Content Moderation

### Problem Statement

Design a content moderation system for a social platform with 100M daily posts, sub-100ms latency.

### Architecture

Multi-layer content moderation system:

Pre-filter: the first level uses regex patterns and blocklists for fast rejection of obvious violations. The cheapest stage with latency under 1 millisecond, filtering out approximately 10-15% of content.

ML Pipeline: content passing the pre-filter is processed by a multi-model ensemble: a combination of specialized classifiers for different violation types (hate speech, violence, sexual content, spam).

Policy Engine: combines ML model results with business rules and determines the final action: approve, reject, or escalate to human review.

Action: executing the decision, publishing content, blocking, or sending to a moderator for manual review.

### ML Pipeline

Fast Path (P99 less than 50 milliseconds): lightweight classifier (DistilBERT), 95% of traffic, catches obvious violations.

Slow Path (P99 less than 500 milliseconds): LLM-based analysis for edge cases, multi-aspect evaluation (hate, violence, sexual, spam).

Human Review: appeals, low-confidence decisions, new violation patterns.

Key Considerations: false positive cost (blocking legitimate content leads to user churn), false negative cost (missing violations leads to legal/reputation risk), latency versus quality (cascading with fallback to human review), adversarial robustness (obfuscation, Unicode tricks).

---

## Case Study 4: Recommendation System with LLM Reranking

### Problem Statement

Design a recommendation system for an e-commerce platform that uses LLMs for personalized reranking.

### Two-Tower + LLM Reranking Architecture

Three-stage funnel for recommendations:

Candidate Generation: the first stage uses efficient methods such as Two-Tower architecture or Collaborative Filtering to quickly select 100 relevant items from millions. This is a fast stage with 10-20 millisecond latency, operating on user and item embeddings.

ML Ranking: the second stage applies a gradient boosting model (XGBoost) with features (user demographics, item features, contextual signals, interaction history) for precise ranking of the top-100 candidates. The top-20 with the highest predicted engagement are selected.

LLM Reranking: the final stage uses an LLM for personalized reranking of the top-20, taking into account subtle nuances of the user's context. The LLM receives a User Profile (recent purchases, browsing history, inferred intent), a list of Candidate Items with features, and an instruction to maximize user satisfaction considering relevance, diversity, novelty. The model returns the final top-10 with justification.

Trade-offs, with illustrative numbers to replace with your own measurements: LLM reranking might add 200-500 milliseconds of latency and $0.001-0.01 per rerank. Measure the CTR gain in an A/B test before keeping it, and use it on high-value pages (homepage, checkout).

---

## Common Mistakes and Red Flags

### What NOT to Do

Jumping straight to a solution without clarifying requirements. Ignoring scale: a solution for 1000 QPS is not the same as a solution for 1 million QPS. Forgetting about costs especially for LLM-heavy systems. Over-engineering: start simple, add complexity as needed. Ignoring failure modes: what if the LLM is unavailable?

### What to Do

Think out loud: the interviewer wants to understand your thought process. Draw diagrams: visualization helps structure ideas. Quantify trade-offs: "this adds 100 milliseconds but improves quality by 20%". Ask clarifying questions: this demonstrates maturity. Consider alternatives: "we could do X but Y is better because..."

---

## Pre-Interview Checklist

- Know the core ML system design patterns
- Can perform back-of-envelope calculations
- Understand trade-offs: latency/throughput/cost/quality
- Know production concerns: monitoring, caching, fallbacks
- Can draw clear architecture diagrams
- Practiced 3-5 case studies end-to-end

## ML Debugging Checklist

ML debugging can come up as an interview round of its own, so prepare for it separately.

Main bug categories: Shape Mismatches (broadcasting hides dimension mismatches), Gradient Issues (detach breaks gradient flow, missing residual connections lead to explosion/vanishing), Data Processing (incorrect shuffle, tokenization mismatch, data leakage in data pipeline), Optimizer (creation before setting requires_grad, weight decay on bias/LayerNorm).

Debugging strategy: Reproduce, then Hypothesize, then Test, then Fix.

Interview checklist: check tensor shapes first, verify gradient flow, Cross-entropy expects logits not probs, create Optimizer after requires_grad, effects of eval vs train mode.

## Key Takeaways

1. **The RESHAPE framework gives you a repeatable structure for any ML system design question.** Frame the problem first, naming the output and the baseline, and then Requirements, Estimation, Service Architecture, How ML Works, API Design, Production Concerns, and Edge Cases cover every dimension the interviewer expects.

2. **Always start with requirements clarification.** Jumping straight to a solution is the most common red flag; spending five to seven minutes scoping functional and non-functional requirements demonstrates engineering maturity.

3. **Back-of-envelope estimation justifies every architectural decision.** Calculating data volumes, embedding sizes, GPU counts, and token throughput turns hand-waving into concrete, defensible numbers.

4. **Trade-off analysis separates Senior from Staff+ candidates.** Quantify costs explicitly, with measured or clearly assumed numbers ("reranking added 100 ms and raised relevance by 25% on our evaluation set"), rather than stating preferences without evidence.

5. **Production concerns must surface early, not as an afterthought.** Monitoring, caching, access control, fallback strategies, and cost attribution are what distinguish a whiteboard design from a shippable system.

6. **Common mistakes are predictable and avoidable.** Ignoring scale differences, forgetting LLM cost modeling, over-engineering before validating with an MVP, and omitting failure modes are the patterns interviewers watch for.

7. **Practice end-to-end case studies under time pressure.** Working through three to five full cases (RAG, LLM serving, content moderation, recommendations) with the 45-60 minute timing builds the muscle memory needed on interview day.

8. **Treat a behavioral label as a hypothesis until it is audited.** What the user did next is the scalable source of training labels for a router or a ranker. The strong answer adds a random-sample audit against explicit judgments or delayed outcomes, agreement reported by task type, a holdout with explicit labels, and randomized exploration for comparing routes, and it counts the audit as the annotation cost of the design.
