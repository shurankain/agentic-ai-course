# Project: Production-Ready RAG Chatbot

## Project Overview

This project designs a RAG chatbot for enterprise documentation, from document ingestion to production deployment. The walkthrough covers the decisions at each stage and ends with the acceptance criteria that show the system works. The system processes thousands of documents, supports multiple users, and operates reliably in production.

### Functionality

- Document ingestion (PDF, DOCX, Markdown, HTML)
- Semantic search with hybrid retrieval (dense + sparse)
- Conversational interface with dialog memory
- Source citation
- Streaming responses

### Production Characteristics

- Structured logging and tracing
- Performance metrics
- Graceful error handling
- Rate limiting
- Health checks

## Architecture

The Document Ingestion Pipeline loads PDF, DOCX, Markdown, and HTML documents and normalizes them. The Chunking and Embedding module splits text into semantically meaningful fragments of 512 tokens with an overlap of 64 tokens, and an embedding model, chosen as described under Embeddings below, turns each fragment into a vector.

The Vector Store (Qdrant) provides fast similarity search. The Retrieval Service performs hybrid search (dense + sparse) with reranking. LLM Generation (Claude) produces answers based on retrieved context. Response Formatting adds source citations. Conversation Memory provides context for multi-turn dialogs.

## Document Ingestion

### Problem Statement

Answer quality depends on indexing quality. Poor chunking loses context. Incorrect embeddings yield irrelevant retrieval. Lost metadata makes citation impossible.

The pipeline must: extract text while preserving structure, split into optimally sized chunks with semantic awareness, enrich metadata for filtering and attribution, generate high-quality embeddings, index into the vector store with error handling.

### Document Loaders

The unified DocumentLoader interface abstracts format differences. PDF requires proper linearization of multi-column layouts. DOCX has rich formatting. Markdown includes code blocks requiring special handling.

A document contains: text content, file source, title, format, creation date, page number (PDF), section (structured documents). Metadata is critical for citation and filtering.

### Chunking Strategy

Recursive character splitter with semantic awareness: target size 512 tokens, overlap 64 tokens (12.5%), split boundaries paragraph, then sentence, then word, preserve code blocks in their entirety.

Overlap limits what a boundary loses: if a boundary cuts a sentence shorter than the 64-token overlap, the whole sentence still appears in the next fragment. Splitting at paragraph and sentence boundaries first means a longer sentence is cut only when it does not fit in one chunk on its own.

### Embeddings

Choose the embedding model by measurement, since the models on offer change every few months. Compare two or three candidates, at least one hosted and one open-weight, on recall of the chunks that hold known answers in your own documents, and weigh price per token, language coverage, and vector size, which sets the memory the index needs. A model that emits dense and sparse vectors together, as BGE-M3 was designed to do (Chen et al., arXiv 2402.03216, 2024), can serve both halves of hybrid retrieval. Store the model name and version with every vector, because a switch of model means re-embedding the corpus. Best practices: batch processing (grouping chunks), rate limiting (respecting API limits), retry logic (handling transient failures), caching (avoiding redundant generation).

## Vector Store and Retrieval

### Qdrant

Open-source vector database with: hybrid search (dense + sparse), metadata filtering, collection management, snapshot and backup, Docker deployment.

Alternatives: Pinecone (managed service), Weaviate (rich query language), Milvus (high scalability), pgvector (if PostgreSQL is already in use).

### Retrieval Strategy

Multi-strategy retrieval outperforms basic semantic search:

1. Dense retrieval: semantic similarity via embeddings
2. Sparse retrieval: BM25 for exact keyword match
3. Hybrid fusion: Reciprocal Rank Fusion combines results

Enhancements: Query expansion (LLM generates alternative phrasings), HyDE (generating a hypothetical answer for search), Reranking (cross-encoder re-ranks top candidates).

### Conversation Context

Query rewriting reformulates the query using conversation history. The context window includes recent history in the prompt. Conversation summarization compresses long dialogs.

## Generation and Response

### Prompt Engineering

The system prompt defines the role and rules: answer only based on the provided context, acknowledge missing information ("I don't have information about that"), cite sources [Source: document_name], be concise yet thorough.

The context section contains retrieved chunks with metadata. Conversation history includes recent messages for coherence. The user query is the current question, possibly reformulated.

### Streaming

Server-Sent Events or WebSocket for responsive UX. The user sees progress immediately rather than waiting 10 seconds.

### Citation

Inline citations: "OAuth2 tokens expire after 24 hours [Source: auth-guide.md, Section 3.2]". Critical for trust (information verification), compliance (audit trail), debugging (source of incorrect answers).

## Production Hardening

### Error Handling

Graceful handling: LLM API failures (timeout, rate limit, unavailable), vector store issues (connection errors, slow queries), invalid input (malformed queries, injection), resource exhaustion.

Strategies: retry with exponential backoff (transient errors), circuit breaker (cascading failure prevention), fallback responses (when the primary path fails), input validation and sanitization.

### Observability

Logging: structured JSON logs, correlation IDs for tracing, log levels (DEBUG/INFO), sensitive data masking.

Metrics: request latency (P50, P95, P99), token usage (input, output, cost), retrieval quality (chunks returned, relevance scores), error rates by type.

Tracing: end-to-end request traces, span for each stage, integration with Jaeger/Datadog.

### Rate Limiting

Token bucket algorithm with: per-user limits, global limits, burst allowance for legitimate spikes. Protection against abuse, cost control, resource protection.

## Evaluation (RAGAS and Beyond)

RAG systems require specialized evaluation that measures both retrieval and generation quality.

### RAGAS Framework

RAGAS (Retrieval Augmented Generation Assessment) provides metrics specifically designed for RAG:

**Faithfulness**: does the answer use only information from the retrieved context? Measures hallucination risk. Example target: above 0.9.

**Answer Relevancy**: does the answer address the actual question? Penalizes off-topic responses. Example target: above 0.85.

**Context Precision**: are the retrieved documents relevant to the question? Measures retrieval quality. Example target: above 0.8.

**Context Recall**: does the retrieved context contain all the information needed to answer? Measures retrieval completeness. Example target: above 0.8.

### Evaluation Pipeline

Automated evaluation: create a test set of 50-100 question-answer-context triples. Run RAGAS metrics on every deployment candidate. Set quality gates: block deployment if faithfulness drops below threshold.

LLM-as-Judge: for nuanced quality assessment, use a strong model from a different family than the one being judged to evaluate response quality on dimensions like helpfulness, accuracy, and completeness.

Human evaluation: sample 50-100 responses weekly. Domain experts rate correctness and usefulness. Track trends over time.

### Continuous Monitoring

In production, track proxy metrics: thumbs up/down, follow-up question rate, escalation rate, retrieval score distribution. Thumbs come from a self-selected minority of users, and the follow-up rate needs reading by type before it means anything. Kim et al. built a taxonomy of 18 follow-up patterns from Naver's conversational search engine and, applying it to 2,061 logged exchanges, found clarifying queries and excluding or substituting a condition among the patterns associated with dissatisfaction (LLM4Eval workshop at SIGIR 2024, arXiv 2407.13166). The same taxonomy has follow-ups that extend a conversation, such as asking for a subjective opinion, so a raw follow-up rate mixes dissatisfaction with engagement. Check each proxy against the weekly human evaluation sample above, and alert on quality degradation before users notice.

## Acceptance Criteria

The project is done when it passes checks a reviewer can run. The team sets each threshold from its own baseline and records it before the first evaluation run, so a result cannot move the bar.

- **Grounding.** On a held-out set of questions with known answers, every factual statement in an answer cites a retrieved chunk, and a sample checked by people agrees with the faithfulness score the pipeline reports.
- **Refusal when the answer is missing.** Questions whose answer is not in the corpus get the "I don't have information about that" path instead of an invented answer.
- **Retrieval.** Recall of the chunks that hold each answer is measured at the number of chunks the prompt includes, with hybrid retrieval compared against dense-only retrieval on the same set.
- **Multi-turn context.** Follow-up questions that depend on an earlier turn, such as "and for the enterprise plan?", are rewritten correctly and retrieve the right chunks.
- **Degraded operation.** With the vector store or the model API down, the service returns a clear error or a fallback within its timeout and recovers without a restart.
- **Limits and latency.** Rate limits reject excess requests per user, and the 95th-percentile time to the first streamed token stays within the target set for the product.
- **Regression gate.** The deployment pipeline runs the evaluation set on every candidate and blocks a release whose scores fall below the recorded thresholds.

## Key Takeaways

Production RAG requires attention to every layer. Document processing is underestimated: chunking strategy, metadata extraction, and embedding quality affect results more than LLM selection.

Hybrid retrieval (dense + sparse + reranking) outperforms naive semantic search. Query expansion and HyDE further improve quality.

This project builds a static pipeline on purpose, because it is the right thing to get working first and most questions do not need more. Know where the ceiling is: on multi-hop questions that require synthesizing across sources, a single retrieve-then-generate pass often misses evidence that a second, refined search would find. Module 06, Advanced RAG describes the five components of an agentic loop that searches again when the retrieved context is insufficient. How much that loop gains depends on your question mix. Build this version, evaluate it on your own multi-hop questions, and add the loop only if those questions are the ones failing.

Evaluation is essential: RAGAS provides RAG-specific metrics (faithfulness, relevancy, precision, recall). Automate evaluation as a quality gate in the deployment pipeline.

Conversation context is critical for multi-turn dialogs. Query rewriting handles anaphora resolution.

Production hardening is not an afterthought. Error handling, observability, and rate limiting are designed from the start.

Streaming responses improve perceived latency. The user sees progress and does not leave.
