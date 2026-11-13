# Advanced RAG Techniques

## Beyond Basic RAG

Basic RAG works well for simple scenarios, but production applications demand advanced techniques: handling complex questions that require synthesis from multiple sources, adapting to data changes, and continuously improving quality.

Advanced RAG includes techniques for all pipeline stages: data preparation, retrieval, generation, and quality evaluation. This section focuses on architectural decisions and the applicability of different approaches.

## Taxonomy of RAG Architectures

Before diving into details, it is useful to understand the landscape of RAG approaches. Each architecture addresses specific problems of the basic "retrieve-read" pattern:

| Architecture | Key Idea | When to Use |
|-------------|---------------|-------------------|
| **Naive RAG** | Simple retrieve to generate | Prototypes, simple use cases |
| **Retrieve-and-Rerank** | Two-stage retrieval with reranker | When high precision is needed |
| **Hybrid RAG** | Dense (embeddings) + Sparse (BM25) | Terminology, exact matches matter |
| **Graph RAG** | Knowledge graph + vector search | Multi-hop reasoning, entity relationships |
| **Multimodal RAG** | Text + images/tables | Documents with visual content |
| **Agentic RAG (Router)** | LLM selects data source | Multiple heterogeneous sources |
| **Agentic RAG (Multi-Agent)** | Multiple agents for retrieval | Complex research tasks |

This taxonomy is not exhaustive: in practice architectures are combined. For example, Agentic RAG can use Graph RAG internally, and Hybrid Search is applicable almost everywhere.

**Evolution of complexity:**

RAG architectures evolve from the simplest (Naive RAG) toward more complex and autonomous systems. Each evolutionary stage adds new capabilities: Hybrid RAG improves search accuracy, Reranking improves result quality, Graph and Multimodal add understanding of structure and different modalities, Agentic approaches give the system autonomy in planning and decision-making.

Choosing an architecture is a trade-off between complexity and capability. Start simple (Naive + Hybrid), add complexity only when the basic approach falls short.

## Agentic RAG

### Agentic RAG for Complex Queries

Agentic RAG is aimed at **complex queries**. On multi-hop questions that need information synthesized from several sources, a single retrieve-then-generate pass often misses evidence that a refined second search would find, and agentic RAG closes that gap by letting the model plan, retrieve again, and check what it has gathered. The gain depends on the question mix, the corpus, and the evaluation set, so measure it on your own multi-hop questions before paying for the extra model calls.

Traditional RAG is passive: receive a query, find documents, generate an answer. Agentic RAG transforms the system into an active researcher capable of planning, iterating, and adapting. The agent analyzes the question and determines a search strategy. It decomposes complex questions into parts. When information is insufficient, it refines the query and searches again. When data is contradictory, it seeks additional sources for resolution.

Agentic RAG uses the LLM for answer generation and for managing the search process. The model decides which tools to use, what queries to formulate, and when to stop.

### Five Components of Agentic RAG

What distinguishes a true agentic RAG system from a pipeline with a few extra steps is the presence of five interacting components:

1. **Orchestrator**: a ReAct or CoT-based agent that decides the retrieval strategy for each query. It determines whether to search, which sources to query, and in what order.
2. **Specialized retriever agents**: different sources require different retrieval strategies. A vector search agent for the knowledge base, a SQL agent for structured data, a web search agent for current information. The orchestrator delegates to the right specialist.
3. **Short-term memory**: the current workflow state: what has been retrieved so far, which queries have been tried, what gaps remain. This prevents redundant searches and enables the agent to build on previous results.
4. **Long-term memory**: historical knowledge: what queries have been seen before, what retrieval strategies worked, user preferences. See Module 03, Memory Systems.
5. **Evaluation and refinement loop**: the agent assesses whether retrieved context is sufficient and relevant before generating an answer. If not, it iterates. This fifth component is what lets the system recover from a failed retrieval: it does not assume that retrieval always works.

A router built from components 1-2 alone handles simple single-hop queries well. Adding components 3-5 is what makes the system genuinely agentic, and it is where the gains on complex, multi-hop queries come from.

### Planning and Reasoning

The agent can apply reasoning techniques before searching. Chain-of-thought analysis of the question identifies the required information. The agent forms a plan: "First I will find information about X, then clarify Y, after which I can answer Z."

This plan can be adjusted during execution. If the first search does not yield the needed information, the agent revises its strategy. Unlike a static RAG pipeline, an agentic system adapts to context and intermediate results.

### Tools and Integrations

Agentic RAG goes beyond simple vector search. The agent can have access to multiple tools: search across different indexes, SQL queries to databases, API calls to external services, a calculator for computations.

Tool selection is determined by the nature of the question. A statistics question may require an SQL query. A question about current events: a news search. A question about internal documentation: vector search in the knowledge base.

**Examples of tools in Agentic RAG:**
- Vector search over the corporate knowledge base
- BM25 search for exact term matching
- SQL queries to analytics databases
- Web search for up-to-date information
- Calculator for mathematical computations
- Code interpreter for data analysis

The agent selects tools dynamically based on query analysis. For example, the question "How many customers bought product X last quarter?" requires SQL, while "What is known about company Y?" requires vector search and possibly web search.

## Corrective RAG (CRAG)

### Self-Correction and Verification

CRAG adds a layer of critical evaluation of retrieved documents. Instead of blindly using search results, the system evaluates their relevance and reliability.

If documents are irrelevant, CRAG can: reformulate the query and try again, turn to alternative sources (e.g., web search), or honestly acknowledge that the information was not found.

### Knowledge Refinement

After obtaining candidates, CRAG filters and refines the information. Irrelevant parts of documents are trimmed. Contradictory information is flagged. High-quality fragments receive priority.

This refinement process can use a separate critic model or the same LLM with a different prompt.

### Fallback Strategies

CRAG defines fallback scenarios for situations:
- Documents are partially relevant: use with caveats
- Documents are irrelevant: try a different approach
- No information available: honestly inform the user
- Contradictory data: present all viewpoints

**CRAG Process in Detail:**

1. **Retrieve**: obtain candidates from the vector store
2. **Evaluate**: a lightweight retrieval evaluator scores each document's relevance to the query
3. **Decide**: make a decision based on scores:
   - At least one score above the upper threshold: refine the retrieved documents and use them
   - All scores below the lower threshold: discard them and search the web with a rewritten query
   - Anything in between: combine the refined documents with web search results
4. **Refine**: split each relevant document into short strips, score every strip, and keep only the relevant ones
5. **Generate**: generate an answer factoring in source quality assessment

The critical difference from basic RAG: the system does not assume that retrieval always works. It verifies the assumption and adjusts strategy when necessary.

The CRAG paper (Yan et al., arXiv 2401.15884) names the three paths **Correct** (refine the retrieved documents and use them), **Incorrect** (discard them and search the web with a rewritten query), and **Ambiguous** (combine the refined documents with the web results). This explicit branching is what distinguishes CRAG from naive pipelines that always use whatever was retrieved. In the paper's experiments on four datasets, CRAG's gain over standard RAG ranged from 2.8 to 36.6 points of accuracy or FactScore, depending on the dataset and the generator model, so measure it on your own questions.

## Self-RAG

### Adaptive Retrieval

Self-RAG dynamically decides whether retrieval is needed for a specific question. Simple factual questions within the model's knowledge may not require search. Complex specific questions do.

The model is trained to generate special tokens signaling the need for retrieval, the relevance of retrieved documents, and whether the answer is supported by sources.

### Self-Reflection

Self-RAG includes a self-assessment mechanism. The model generates an answer and evaluates its quality. If the evaluation is low, the system can try a different approach.

**Formal Decision Model of Self-RAG:**

Self-RAG operates on a multi-step decision model. In the first stage, the model analyzes the incoming query Q and decides whether retrieval is needed, generating a special token [Retrieve] or [No Retrieve]. If retrieval is needed, the system obtains a set of documents D.

Next, each document d undergoes a relevance check: the model generates an ISREL score, classifying the document as relevant or irrelevant. For each relevant document, an answer is generated and then checked for source support via the ISSUP token (full, partial, or no support).

In the final stage, each generated answer receives a usefulness score ISUSE on a scale from 1 to 5. The best answer is selected based on the combined score of all these evaluations.

**When retrieval is needed vs. not:**

Self-RAG's decision whether to retrieve depends on the nature of the question and the model's internal knowledge boundaries. Questions within the model's training distribution can be answered directly, while questions about specific, time-sensitive, or private information require external retrieval. The table below illustrates the decision logic across common question types.

| Question Type | Retrieve? | Reason |
|-------------|-----------|---------|
| General knowledge ("What is Python?") | No | LLM knows |
| Specific facts ("Version of library X?") | Yes | May be outdated |
| Reasoning ("Why does 2+2=4?") | No | Logic, not facts |
| Current events | Yes | LLM does not know |
| Internal documentation | Yes | Private data |

Reflection tokens:
- ISREL: is the document relevant to the query?
- ISSUP: is the answer supported by the document?
- ISUSE: is the answer useful to the user?

### Critical Generation

During generation, Self-RAG can create multiple answer variants and select the best one based on internal evaluation. This is similar to best-of-n sampling, but with semantically meaningful criteria.

**Key innovation of Self-RAG:** The model is trained to generate special reflection tokens that are invisible to the user but control the process. For example, the [Retrieve] token signals the need for search, [IsRel] evaluates relevance, [IsSup] checks whether a claim is supported by sources.

This allows the model to "think aloud" about the quality of its work and correct it in real time. Unlike post-hoc evaluation, reflection is embedded in the generation process.

## Graph RAG

### Limitations of a Flat Index

Traditional RAG treats documents as independent units. But real knowledge has structure: entities are connected by relationships, concepts form hierarchies, events form chains.

A flat index loses this structure. A question about relationships between entities requires multiple documents that may not be found by a single query.

### Knowledge Graph Integration

Graph RAG builds a knowledge graph on top of documents. Entities (people, companies, concepts) become nodes. Relationships between them become edges. Documents are linked to the entities they mention.

Search in Graph RAG combines vector similarity with graph traversal. After finding a relevant node, the system can explore its neighbors: related entities and facts about them.

### Advantages of the Graph Approach

Multi-hop reasoning becomes natural. The question "Which companies compete with those that X invested in?" requires: find X, then find their investments, then find competitors of those companies. On a graph, this is a chain of relationships.

Information aggregation is simplified. The graph knows all mentions of an entity across different documents and can assemble a complete picture.

### Graph Construction

Graph construction involves several processing stages:

1. **Entity extraction (NER)**: identifying people, organizations, locations, products in text
2. **Relation extraction**: determining relationships between entities (works_at, founded, acquired)
3. **Coreference resolution**: understanding that "John Smith", "J. Smith", and "he" refer to the same entity
4. **Entity Linking**: linking to external knowledge bases (Wikidata, corporate directories)

**Relation extraction methods:**

Extracting relationships between entities is the step that transforms raw text into a navigable knowledge graph. The choice of extraction method involves a trade-off between precision, cost, and the availability of labeled training data. Simpler rule-based approaches work for predictable patterns, while LLM-based extraction handles diverse and complex relationships at higher cost.

| Method | Description | When to Use |
|-------|----------|-------------------|
| **Rule-based** | Patterns like "X CEO of Y" | Simple, predictable relationships |
| **Supervised ML** | Trained classification model | Labeled data available |
| **Distant Supervision** | Automatic alignment with KB | No labeled data |
| **LLM-based** | Prompt "Extract relations from..." | Flexibility over speed |

Modern systems often use LLMs for graph extraction: the model is shown the entire document and asked to extract entities and relationships in a structured format (JSON). This is expensive, but quality is high and does not require training specialized models.

**Entity Disambiguation** is a critical step. The word "Apple" can mean the company, the fruit, or the record label. The system analyzes context ("announced new iPhone") and selects the correct interpretation. This allows linking the mention to a node in the knowledge graph.

### Microsoft GraphRAG (2024)

Microsoft Research introduced GraphRAG in April 2024 (Edge et al., arXiv 2404.16130) and released it as open source.

**Components:**

Microsoft GraphRAG introduced four architectural components that together enable both entity-level precision and corpus-level summarization. Hierarchical clustering with the Leiden algorithm sets it apart, because it lets the system answer questions at multiple levels of abstraction.

| Component | Description |
|-----------|----------|
| **Entity Extraction** | LLM extracts entities and relationships from chunks |
| **Hierarchical Clustering** | Leiden algorithm for community detection |
| **Community Summaries** | LLM generates a summary for each community |
| **Global vs Local Search** | Two retrieval modes |

**Indexing architecture:**

1. **Chunking**: splitting documents into chunks
2. **Entity & Relationship Extraction**: LLM extracts a graph from each chunk
3. **Graph Construction**: merging into a unified graph
4. **Community Detection**: Leiden clustering creates a hierarchy of communities
5. **Summary Generation**: LLM summarizes each community
6. **Indexing**: chunks + entities + communities + summaries to index

**Global vs Local Search:**

GraphRAG provides two fundamentally different retrieval modes, each optimized for a different class of questions. Local search starts from specific entities and traverses their graph neighborhoods, while global search operates over precomputed community summaries using a map-reduce pattern. Choosing the right mode depends on whether the question targets specific entities or asks about corpus-wide themes.

| Mode | Description | Use Case |
|-------|----------|----------|
| **Local Search** | Entity-centric, graph traversal from found entities | Specific questions about entities |
| **Global Search** | Community summaries + map-reduce | High-level questions about the entire corpus |

**Global Search pipeline:**
1. Query to all community summaries (parallel)
2. Each summary + query to partial answer (map)
3. Partial answers to final answer (reduce)

**When to use:**
- Questions like "What are the main themes in this corpus?"
- Trend and pattern analysis
- When an overview is needed rather than a specific fact

**Microsoft's results:** On two corpora of about a million tokens each, podcast transcripts and news articles, an LLM judge preferred GraphRAG's global answers to naive RAG's in 72% to 83% of comparisons for comprehensiveness and 62% to 82% for diversity, with 125 questions per comparison. The questions asked about themes across the whole corpus, which is where community summaries help, and the price is expensive indexing with many LLM calls.

## RAPTOR: Recursive Abstractive Processing (2024)

### The Long Document Problem

Traditional RAG indexes chunks at a single level of detail. The question "What is the main idea of the book?" requires high-level understanding absent from individual chunks. The question "What code is on page 47?" requires a detailed chunk.

**RAPTOR solves this through hierarchical indexing:**

RAPTOR creates a multi-level abstraction structure of the document. The base level (Level 0) contains the original document. The first level (Level 1) contains individual chunks: the result of splitting the document into fragments.

The system then clusters semantically similar chunks and summarizes each cluster, creating the second level (Level 2) of summaries. This process repeats recursively: Level 2 summaries are again clustered and summarized, forming the third level (Level 3), an overall summary of the entire document.

All levels are indexed into a single vector store. This allows retrieval to find both detailed chunks for specific questions and high-level summaries for overview queries.

### RAPTOR Algorithm

1. **Chunking**: splitting the document into base chunks (Level 1)
2. **Embedding**: obtaining embeddings for each chunk
3. **Clustering**: clustering similar chunks (GMM or k-means)
4. **Summarization**: LLM summarizes each cluster
5. **Recursion**: repeat steps 2-4 for summaries, creating the next level
6. **Indexing**: index ALL levels into a single vector store

### Advantages of RAPTOR

RAPTOR's multi-level index enables the retrieval system to match the granularity of the answer to the granularity of the question. Detailed technical questions retrieve specific chunks, while high-level conceptual questions retrieve summaries that would never exist in a flat index. The table below illustrates how different question types map to RAPTOR's abstraction levels.

| Question Type | Level | Example |
|-------------|---------|--------|
| Detailed | Level 1 | "What is the config file format?" |
| Medium | Level 2 | "How does the authorization module work?" |
| High-level | Level 3 | "What is the philosophy of this framework?" |

**Retrieval in RAPTOR:**
- Search across ALL levels simultaneously
- Results can include chunks from different levels
- High-level summaries provide context
- Detailed chunks provide specifics

RAPTOR is especially effective for:
- Long documents (books, specifications)
- Questions at different levels of abstraction
- When both overview and details matter

## Multimodal RAG

### Beyond Text

Documents contain more than text: images, diagrams, tables, charts. Basic RAG ignores this information or processes it superficially.

Multimodal RAG integrates different modalities. Images receive descriptions or are directly used by multimodal models. Tables are converted to structured data. Charts are described in text or analyzed visually.

### Processing Strategies

For images:
- Generating descriptions (captioning) and indexing the text
- Direct use of vision models when answering
- Indexing images in a specialized CLIP-like space

For tables:
- Conversion to text descriptions
- SQL-like queries to structured data
- Indexing individual rows/cells with context

For diagrams:
- OCR + structure recognition
- Description generation by a multimodal model

Each of these paths can misread a value, and the error reaches answers intact, so extraction is scored on annotated pages of each document type before indexing (Module 06, Knowledge Ingestion and Lifecycle).

### Multimodal Embeddings

Models like CLIP create a shared space for text and images. A text query can find a relevant image, and vice versa.

This enables search by description: "sales growth chart" will find a visualization without a text caption. How it works: an image encoder and a text encoder are trained so that semantically related images and text have close embeddings.

**Practical applications:**
- Searching for diagrams and charts by text description
- Answering questions about image content
- Cross-modal search: text-to-image and image-to-text
- Indexing presentation slides, infographics, schematics

### ColPali: Vision-Language Retrieval Without OCR

ColPali (2024-2025) eliminates OCR from document retrieval entirely. Instead of converting documents to text, it treats each page as an image and uses a vision encoder (PaliGemma-3B) for both retrieval and understanding. The model generates multi-vector representations for each page, scored against queries using MaxSim (the same late interaction mechanism as ColBERT: see Late Interaction Retrieval for the full architecture).

**Key result:** On the ViDoRe benchmark, ColPali averaged 81.3 nDCG@5 against 65.5 to 67.0 for OCR-based text pipelines (Faysse et al., ICLR 2025), and it handles complex layouts (multi-column, merged cells, mixed text/diagram content) that break traditional OCR.

**When to use:** Documents with complex visual layouts, scanned/photographed documents, forms, tables. **When text extraction suffices:** Born-digital documents (Word, HTML) where text is already available programmatically. See Late Interaction Retrieval for ColPali's full architecture, ColQwen variants, and production integration patterns.

## Temporal RAG

### Temporal Dynamics of Data

Information has a temporal dimension. A document about the "current situation" becomes outdated. Historical data is important for context but not for the current state. Temporal RAG accounts for this dynamic.

**Key strategies:**

**Time filtering:** A question about "current rules" should find only up-to-date documents. A question about "development history" should find historical ones. The system analyzes temporal indicators in the query ("now", "in 2020", "historically") and applies corresponding filters.

**Temporal weighting:** More recent documents receive a relevance bonus if the question is not explicitly historical. For example, a decay function: score x (1 / (1 + age_days)) boosts the rank of fresh documents.

**Versioning:** For changing documents (policies, API documentation), versions are stored. The system can return the version that was current at a specific point in time. This is critical for compliance and audit. One needs to know what the policy stated at the time a decision was made.

**Change detection:** The system tracks changes and updates the index. When a document is updated, the old version is archived, the new one is indexed with a timestamp, dependent entities in the graph are updated, and caches are invalidated. Module 06, Knowledge Ingestion and Lifecycle follows each change, revocation, and deletion through every derived copy.

**Practical example:** In legal tech, RAG must find the version of a contract that was in effect on the signing date, not the current revision. Temporal metadata enables "search in the past."

## Evaluation and Quality Improvement

### Quality Metrics

Evaluating a RAG system involves several independent dimensions. It is important to understand that high retrieval quality does not guarantee a good answer, and vice versa. All pipeline stages need to be evaluated.

**Context Relevance** (Relevance): how relevant are the retrieved documents to the question? Measures retrieval quality. Low relevance means the retriever finds irrelevant results.

**Context Recall** (Recall): were all relevant documents found? Complements relevance: one can find relevant results but miss important ones. Requires ground truth annotations.

**Answer Faithfulness** (Groundedness): is the answer based on the retrieved documents? Critical for preventing hallucinations. An answer can be correct but not grounded in the context. This is a problem.

**Answer Relevance**: does the answer address the question asked? The model can generate truthful text that does not answer the question.

**How to measure:** Each metric can be evaluated by an LLM-as-judge (a prompt with evaluation criteria) or by a human on a test set. LLM evaluation scales but requires validation on a subset manually.

### Automated Evaluation

**LLM-as-judge:** A strong model is shown the question, context, answer, and evaluation criteria. It returns a score (0-1 or 1-5) and justification. This enables rapid evaluation of thousands of examples without manual effort.

**Frameworks:** RAGAS, TruLens, DeepEval provide ready-made metrics and pipelines. They standardize evaluation and allow comparing different versions of the system. RAGAS, for example, includes faithfulness, answer relevancy, context precision, and context recall.

### Test Sets

A quality test set is the foundation for improvement. It should cover diverse scenarios:
- Typical user questions (80% of volume)
- Complex multi-hop questions (test reasoning)
- Questions with no answer in the knowledge base (the system should admit it)
- Questions with multiple possible answers (test nuance)
- Edge cases (corner cases that break the system)

Test sets can be generated synthetically from documents (an LLM generates questions from text), but manual curation of critical cases is necessary to cover real user problems.

### Feedback Loop

A production system collects two types of feedback:

**Explicit:** The user rates the answer (thumbs up/down, star rating). A rating is direct, but few users leave one and those who do are not representative of everyone who read the answer. Microsoft's Experimentation Platform team names low sample size and selection bias as the standing limits of thumbs data ("How to Evaluate LLMs: A Complete Metric Framework", September 2023).

**Implicit:** The user reformulates the question, regenerates the answer, copies it, or leaves without reacting. These signals exist for every interaction, and each has more than one reading. A reformulation or a regeneration usually means the first answer missed, though a reformulation can also mean the user narrowed their own question. A copy can be real use, or a quote the user pastes elsewhere to check the answer or to complain about it. Leaving can mean failure or success: in web search, Li, Huffman, and Tokuda (Google, SIGIR 2009) found that queries probably answered on the results page itself, which they called good abandonment, made up a substantial share of abandoned queries, and a larger share on mobile than on PC. Treat each implicit signal as a hypothesis about quality and audit a random sample of it against explicit judgments before it drives tuning. Module 11, Data Validity and Uncertainty, gives the full procedure.

Feedback is used for continuous improvement: expanding the test set with problematic cases, fine-tuning components on real data, tuning hyperparameters (chunk size, top-k, reranking threshold).

## Performance Optimization

### Caching Strategies

Caching is critical for production performance. It is applied at several levels:

**Embedding cache:** Identical queries are not vectorized repeatedly. Text hash to cached embedding. Saves time and money on API calls for hosted embeddings.

**Retrieval cache:** Identical queries do not perform search repeatedly. Especially effective for FAQs: frequently repeated questions are cached aggressively (TTL = hours/days).

**Response cache:** Full answers to frequent questions. The most aggressive cache with the greatest savings. But requires caution: invalidation upon data updates is critical.

**Invalidation strategy:** When a document is updated, all caches related to that document are invalidated. This can be expensive. The alternative is a TTL-based cache with a reasonable time-to-live (1-24 hours), which lets a revised, revoked, or deleted document keep appearing in answers until its entries expire.

**Permission scope:** Where users may read different documents, a retrieval or response cache keyed by query text alone serves one user's results to a colleague who may not read them. The key includes the permission scope, or each entry records the documents it used, and a revocation or deletion invalidates every entry built from them (Module 06, Knowledge Ingestion and Lifecycle).

### Streaming

Streaming generation improves perceived latency. The user sees the first tokens within ~500ms, even though the full answer takes 5-10 seconds to generate. This radically improves UX.

**Architectural details:** Retrieval is performed in full, then streaming generation begins. Sources and citations can be shown before the text (the user sees that the system found results), during (inline citations), or after (a list of sources at the end).

### Parallelization

Independent operations are executed in parallel to reduce latency:

- **Search across multiple indexes**: if the database is split into indexes (by document type, by date), search in parallel
- **Batch embedding**: if multiple queries arrive, the embedding model processes them as a batch
- **Parallel reranking**: split the top-100 documents into chunks, rerank each chunk in parallel

### Precomputation

Offline preprocessing reduces online latency:

**Document clustering**: for RAPTOR and hierarchical search. Performed during indexing, not during search.

**Summary precomputation**: for large documents, generate summaries in advance. During search, return the summary + a link to the full document.

**Aggregation materialization**: in Graph RAG, frequently queried patterns (all relationships of an entity) are materialized into the index.

---

## Trainable RAG Systems, 2019 to 2023

A line of research from 2019 to 2023 trained RAG components end-to-end instead of using pre-trained models as-is.

### From Frozen Retriever to Learned Retrieval

Standard RAG uses a "frozen" retriever: the embedding model is trained separately and used as-is. Learned retrieval trains the retriever together with the generator, optimizing for final answer quality. The retriever learns to find documents that help the generator, not just semantically similar ones.

**REPLUG (2023):** Its training variant, REPLUG LSR, minimizes the KL divergence between the retriever's distribution over the top-k documents and a distribution built from how likely the frozen LM finds the correct continuation given each document (Shi et al., arXiv 2301.12652). Documents under which the LM assigns the correct output a higher probability move up in the ranking. Works with any LLM as a black box.

**Atlas (2022):** Meta showed that retrieval-augmented models require less data for fine-tuning. Atlas 11B with retrieval competes with PaLM 540B on knowledge-intensive tasks thanks to joint training of the retriever and generator.

### Fusion-in-Decoder

FiD is an architectural pattern for efficiently working with multiple documents. Each document is processed by the encoder separately, then the decoder applies cross-attention to all encoder outputs simultaneously. This yields linear complexity in the number of documents instead of quadratic with naive concatenation.

### Retrieval as Attention

A radical idea: retrieval is a form of attention at the document level instead of the token level. Approaches like **Memorizing Transformer** (KV cache = retrieved memories), **RETRO** (cross-attention to retrieved chunks), **kNN-LM** (next token = weighted sum of retrieved tokens) integrate retrieval at the model architecture level.

**Challenges of end-to-end training:** Top-K selection is non-differentiable (no gradients through argmax), memory is needed for embeddings of all documents, and the index becomes stale during training. Solutions include Gumbel-Softmax for relaxed selection, contrastive learning, async index updates, and in-batch negatives.

---

## Long Context vs RAG: Trade-offs

Modern models support contexts of 100K-1M+ tokens. Is RAG still needed?

### When to Choose What

**Long context wins:** The entire knowledge base fits in context, non-obvious connections between parts are needed (the retriever would miss them), conversation history is needed in full, and the document is needed in its entirety (chunking breaks meaning).

**RAG wins:** Scale (millions of documents), cost (100K tokens per request reaches hundreds of thousands of dollars a month at high volume), latency (prefilling 100K tokens takes far longer than a few thousand retrieved ones), freshness (new documents are added constantly), precision (relevant fragments are needed).

**Quantitatively:** The input-token ratio sets the cost ratio. 100K tokens of long context against 2.5K retrieved tokens is 40 times the input cost per request at any per-token price, before prompt caching. Prefill latency grows with input length too, by an amount that depends on the model and the hardware.

### Hybrid Approach: RAG + Long Context

The optimal strategy combines both approaches: RAG filters the corpus (1M docs) down to 100, then reranker narrows to top-20, then all 20 are loaded into long context (40K tokens), then LLM synthesizes the answer. This provides the precision of RAG and the depth of understanding from long context.

**Rules of thumb.** Long context wins when the corpus fits comfortably in the window, changes rarely, and questions require synthesis across the full text. RAG wins when the corpus outgrows the window, when data changes frequently, when citations to specific passages are required, or when cost per question matters. Windows of about a million tokens, which frontier models offered by 2026, move the first threshold without removing the input-token ratio of the example above, unless a cached prefix is reused across many questions (Module 17, Long Context Inference works through caching).

**"Lost in the middle" problem:** LLMs have worse recall for information in the middle of long context (U-shaped attention). Solution: place important content at the beginning and end, use explicit citations, chunking with overlap. See Module 02, Context Engineering for the Lost-in-the-Middle analysis.

---

## RAG System Design: Interview Preparation

RAG System Design is a standard question in ML System Design interviews. Interviewers evaluate understanding of ML systems: data pipelines, embedding models, retrieval quality, and critically, the ability to analyze trade-offs.

### Structured Approach

**1. Clarifying Questions (5 minutes):** Scale (documents, QPS)? Latency requirements (<1s)? Precision vs recall trade-off? Data types (text/multimodal)? Regulatory constraints (GDPR, HIPAA)?

**2. High-Level Design (10 minutes):** Core components: Ingestion Pipeline, then Vector Store, then Retrieval Service, then Generation Service, then Evaluation Pipeline. Key decisions: sync vs async ingestion, hosted vs self-hosted embeddings, vector DB selection, single-stage vs multi-stage retrieval.

**3. Deep Dive (20 minutes):**

**Ingestion:** Document, then Preprocessing, then Chunking, then Embedding, then Indexing. Chunking strategy: a critical trade-off:
- Fixed-size (512 tokens): simple, predictable, but breaks semantic units
- Semantic (paragraphs): preserves meaning, but variable size
- Hierarchical: multi-resolution search, complex implementation
- Sliding window: overlap helps with boundaries, but redundant storage

**Retrieval:** Query, then Query Processing, then Retrieval, then Reranking, then Context Assembly. Hybrid search (dense + BM25) for terminology. Reranking (cross-encoder) for top-K refinement.

**4. Trade-offs Discussion (10 minutes):** The most important part. Framework: identify trade-off, then quantify impact, then context-dependent decision, then mitigation.

Examples: Chunk size (small = precision, large = context), Retrieval (hybrid wins for terminology), Reranking (add if latency budget > 200ms), Context (depends on question complexity).

### Vector Database Selection

Choosing a vector database is an infrastructure decision with long-term implications for cost, operational complexity, and scaling ceiling. Each option occupies a distinct niche: fully managed services minimize ops burden, while self-hosted solutions provide control and cost predictability at scale. The table below maps common databases to the fit each was designed for.

| DB | Designed for |
|----|----------|
| **Pinecone** | Fully managed, strict SLAs, enterprise features |
| **Milvus** | Large scale (100M+ vectors), GPU acceleration, on-prem |
| **Qdrant** | Rust engine, rich payload filtering, single binary or cluster, self-hosted or managed |
| **Weaviate** | GraphQL API, multi-modal, Kubernetes-native |
| **Chroma** | Development/prototyping, embedded, local-first |

### Evaluation Framework

**Retrieval metrics:** Precision@K, Recall@K, NDCG.

**Generation metrics:** Faithfulness (grounded in context?), Answer Relevance (addresses question?), Context Relevance (useful context?), Hallucination Rate.

**RAGAS and similar frameworks**: LLM-as-judge metrics for scalable evaluation, checked against human labels on a subset.

**Production monitoring:** Online metrics (latency, error rate), Offline evals (RAGAS, golden set), Automated testing (regression, A/B tests), Human review (spot checks, flagged responses).

### Red Flags in Interviews

Five answers that end the conversation, and what each one tells the interviewer:

- "Just use ChatGPT with all documents in context" says you have not costed a long-context call or measured its latency
- "We'll use the best embedding model" says you have not tested retrieval on domain text
- "Vector search will find everything" says you have not hit the limits of semantic search
- "We'll evaluate with accuracy" says you do not know the RAG-specific metrics
- Saying nothing about production says you have not run one

What lands instead: analyze the trade-offs out loud, name the domain constraint, combine dense retrieval with BM25, quote faithfulness and relevance rather than accuracy, and cover monitoring, fallbacks, and cost without being asked.

---

## Cheaper Graph Approaches

Microsoft's GraphRAG (2024) established the category, and its high indexing cost (many LLM calls for entity extraction and community summarization) prompted research into cheaper alternatives.

### LazyGraphRAG (Microsoft, 2024)

**Problem:** Standard GraphRAG requires expensive upfront indexing, extracting entities, building graphs, computing community summaries. For large corpora this can cost thousands of dollars in LLM API calls before a single query is answered.

**Solution:** LazyGraphRAG defers expensive computation to query time. Instead of precomputing the full graph and all community summaries at indexing, it builds a lightweight index (BM25 + minimal entity extraction) and performs graph construction and summarization on-demand, only for the subgraph relevant to the current query.

**Reported properties** (Microsoft Research blog, November 25, 2024; vendor-run):
- Indexing cost equal to vector RAG's and 0.1% of full GraphRAG's
- On global queries, answer quality comparable to GraphRAG's global search at more than 700 times lower query cost
- Local search and global search both computed on demand, so query cost follows the query's complexity instead of the corpus size

**When to use:** Large or frequently changing corpora where full GraphRAG indexing is prohibitively expensive; scenarios where queries are diverse (only a small fraction of the graph is relevant to any given query).

### LinearRAG (2025)

**Problem:** GraphRAG's community detection and hierarchical summarization add complexity. For many use cases, the graph structure provides diminishing returns over simpler approaches.

**Solution:** LinearRAG (Zhuang et al., arXiv 2510.10114, October 2025) builds a relation-free graph from lightweight entity extraction and semantic links, with no LLM calls during construction, so indexing cost grows linearly with the corpus. Its authors report that it beat graph-based methods such as HippoRAG2, LightRAG, and RAPTOR on multi-hop question answering (HotpotQA, 2WikiMultiHopQA, MuSiQue) and indexed 12.8 to 15.1 times faster than RAPTOR on large datasets. Microsoft's GraphRAG was not among the systems it benchmarked.

### Choosing a Graph Approach

The approaches differ in where they spend LLM calls. Standard GraphRAG spends them at indexing, on entity extraction and community summaries, and its global search spends more at query time, because it maps every question over batches of community summaries. LazyGraphRAG indexes at the cost of vector RAG and does graph work only on the subgraph a query needs. On global queries Microsoft reported answer quality comparable to GraphRAG's global search at more than 700 times lower query cost (vendor-run, above). LinearRAG makes no LLM calls while indexing or retrieving. The right choice depends on corpus volatility, query volume, and budget constraints.

| Approach | Indexing Cost | Query Cost | Best For |
|----------|--------------|------------|----------|
| **Standard GraphRAG** | High (many LLM calls) | Low for local search, high for global search (map-reduce over community summaries) | Static corpora whose precomputed summaries are reused |
| **LazyGraphRAG** | Very low | Medium (LLM work on the query's subgraph only) | Large/dynamic corpora, diverse queries |
| **LinearRAG** | Low (no LLM calls) | Low (no LLM calls in retrieval) | Multi-hop questions over large corpora where indexing cost dominates |
| **No graph (Hybrid RAG)** | Minimal | Low | When entity relationships don't matter |

**Practical guidance:** Start without a graph (Hybrid RAG + Contextual Retrieval). Add GraphRAG only when you have multi-hop questions that require connecting entities across documents. If you add it, start with LazyGraphRAG to avoid upfront indexing costs. Graduate to full GraphRAG only for a stable corpus whose precomputed summaries you will reuse, after measuring its global-search cost against LazyGraphRAG's on your own questions.

## Techniques That Target Specific Failures

Each technique below targets one failure in the retrieval pipeline.

### CAG: Cache-Augmented Generation

**Idea:** Load the entire knowledge base into the model's extended context window once, precompute its key-value (KV) cache, and answer every query against that stored cache, bypassing the retrieval pipeline (Chan et al., "Don't Do RAG: When Cache-Augmented Generation is All You Need for Knowledge Tasks", arXiv 2412.15605). The knowledge base is processed once however many queries follow, and the cache is reset between queries by truncating the tokens each query appended.

**When it works:** The knowledge base fits in context (< 200K tokens), non-obvious connections between documents are needed, retrieval systematically misses relevant content.

**When it does not fit:** Large knowledge base (millions of documents), frequent updates (each one means recomputing the cache), limited budget.

**Hybrid approach:** RAG filters the corpus (1M docs) down to 100, then all 100 are loaded into context, then the LLM synthesizes. This is long-context RAG: the documents change with every query, so there is no reusable cache to precompute.

### Contextual Retrieval (Anthropic, 2024)

A deceptively simple technique, which Anthropic named Contextual Retrieval: before embedding each chunk, **prepend a short context explanation** describing where the chunk fits in the original document. Instead of embedding "He was elected in 1860" in isolation, embed "The following is from a biography of Abraham Lincoln, Chapter 3 (Political Career): He was elected in 1860."

In Anthropic's evaluation it cut the top-20 retrieval failure rate by 35%, from 5.7% to 3.7% ("Introducing Contextual Retrieval", September 19, 2024). The same prefix can go into a BM25 index as well, which Anthropic called Contextual BM25. In the same evaluation, adding contextual BM25 brought the reduction to 49% (failure rate 2.9%), and adding a reranker on top brought it to 67% (1.9%). The context explanation is generated by an LLM once during indexing (not at query time), adding minimal latency to retrieval. The benefit is substantial because many retrieval failures stem from ambiguous chunks that lack the surrounding context needed to match the right query. A chunk about "the company's Q3 results" is ambiguous without knowing which company, the context prefix resolves this.

**When to apply:** Any RAG system where chunks are extracted from longer documents. The technique is complementary to hybrid search and reranking. It improves the quality of the initial embedding, which benefits all downstream stages.

### Late Chunking (Jina AI)

**Problem:** Embedding models see only an isolated chunk. "He was a great scientist" in isolation is meaningless, who is "he"?

**Solution:** Invert the process: first run the entire document through the embedding model (before pooling), obtain token-level embeddings with full context, then split into chunks and apply pooling.

**Result:** Each chunk "remembers" the document's context, so pronouns, references, and abbreviations keep their meaning. In the paper (Günther et al., arXiv 2409.04701), averaged over three embedding models and four BEIR datasets, late chunking raised nDCG@10 by 2.7% to 3.6% relative, depending on how chunk boundaries were set.

**Limitations:** Requires a model with long context (8K tokens), expensive preprocessing.

### ColPali: Vision-Language for RAG

**Problem:** OCR makes errors, layout is lost, table formatting is lost.

**Solution:** Indexes visual patches of the document directly, without OCR. The vision encoder creates embeddings for each patch, and the text query is matched against visual patches via late interaction.

**Results:** On TabFQuAD, a table-heavy set in the ViDoRe benchmark, ColPali scored 83.9 nDCG@5 against 70.8 for the best text pipeline (Faysse et al., ICLR 2025).

### Comparison and Recommendations

Each recent technique targets a specific failure mode in the retrieval pipeline: context loss during chunking, OCR errors in visual documents, or retrieval misses on non-obvious connections. They are not mutually exclusive and can be layered for cumulative benefit. The table below summarizes what each technique solves and when the cost trade-off is justified.

| Technique | Solves | Trade-off | Use When |
|---------|--------|-----------|-----------------|
| **CAG** | Retrieval misses | KV-cache memory, recompute on every update | Small knowledge base, full context |
| **Late Chunking** | Context isolation | Preprocessing cost | Pronouns, references |
| **Contextual Retrieval** | Chunk ambiguity | LLM calls | Critical precision |
| **ColPali** | OCR errors | GPU | PDFs with tables |

**Recommendation:** Start with contextual retrieval and hybrid search, which need no new infrastructure. Add ColPali for visual documents and late chunking for texts with many cross-references.

## Key Takeaways

Advanced RAG goes beyond simple "find and answer." Main directions of development:

**Architectural approaches:**
- **Agentic RAG** transforms the system into an active researcher with planning and adaptation
- **CRAG and Self-RAG** add critical evaluation, self-correction, and fallback strategies
- **Graph RAG** structures knowledge for multi-hop reasoning through entity graphs
- **Multimodal RAG** works with images, tables, diagrams (ColPali without OCR)
- **Temporal RAG** accounts for data dynamics, versioning, and freshness

**Production requirements:**
- Systematic evaluation (RAGAS: faithfulness, relevance, context precision/recall)
- Feedback loop for continuous improvement
- Performance optimization (caching, streaming, parallelization)
- Monitoring and observability

**Targeted techniques:**
- Contextual retrieval (Anthropic, September 2024): context prepended to each chunk cut top-20 retrieval failures by 35%, and by 67% with contextual BM25 and a reranker
- Late chunking (Jina AI, 2024): chunk embeddings computed with the whole document in view
- ColPali: vision-language retrieval without OCR, strongest on visually complex pages such as tables

**Routing by question type:** For a mixed workload, adaptive RAG is a reasonable starting design. A query classifier sends simple factual questions to direct retrieval, multi-hop questions to agentic RAG, and entity-relationship questions to a graph. Where freshness matters, index documents as they arrive instead of in nightly batches.

**Choosing an approach:** Depends on question complexity, data types, quality requirements, and performance. A strong baseline combines hybrid search (dense plus BM25), reranking, and contextual retrieval, with graph, multimodal, or agentic retrieval added for the questions that need them. Long context of about a million tokens reduces RAG complexity for small corpora but does not replace RAG at scale: the input-token ratio and the need for citations keep retrieval in the design.
