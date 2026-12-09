# Advanced RAG Techniques

Basic RAG retrieves once and answers from what it found. In production it fails in predictable ways: a question needs evidence from several sources, the data changes under the index, a chunk cut from its document no longer matches the question it answers, or the answer sits in a table that text extraction mangled. This lesson matches each failure to the technique that targets it and to what that technique costs. The default design stays simple: hybrid search, reranking, and contextual retrieval, with heavier designs added for the questions that need them.

## Taxonomy of RAG Architectures

Each architecture addresses a specific problem of the basic retrieve-then-read pattern:

| Architecture | Key Idea | When to Use |
|-------------|---------------|-------------------|
| **Naive RAG** | Simple retrieve to generate | Prototypes, simple use cases |
| **Retrieve-and-Rerank** | Two-stage retrieval with reranker | When high precision is needed |
| **Hybrid RAG** | Dense (embeddings) + Sparse (BM25) | Terminology, exact matches matter |
| **Graph RAG** | Knowledge graph + vector search | Multi-hop reasoning, entity relationships |
| **Multimodal RAG** | Text + images/tables | Documents with visual content |
| **Agentic RAG (Router)** | LLM selects data source | Multiple heterogeneous sources |
| **Agentic RAG (Multi-Agent)** | Multiple agents for retrieval | Complex research tasks |

Architectures combine in practice: an agentic system can use a graph internally, and hybrid search applies almost everywhere. Each step down the table adds capability and cost. Hybrid search improves recall on exact terms, reranking improves precision, graph and multimodal indexes add structure and other media, and agentic designs let the model plan the search. Start with naive retrieval plus hybrid search, and add complexity only when measured questions fail.

## Agentic RAG

### Agentic RAG for Complex Queries

Agentic RAG is aimed at **complex queries**. On multi-hop questions that need information synthesized from several sources, a single retrieve-then-generate pass often misses evidence that a refined second search would find, and agentic RAG closes that gap by letting the model plan, retrieve again, and check what it has gathered. The gain depends on the question mix, the corpus, and the evaluation set, so measure it on your own multi-hop questions before paying for the extra model calls.

Basic RAG is passive: receive a query, find documents, generate an answer. In agentic RAG the model also runs the search. It analyzes the question and splits it into parts, refines the query when the evidence is insufficient, and looks for further sources when the evidence conflicts, deciding which tools to call, what to ask them, and when to stop.

### Five Components of Agentic RAG

What distinguishes an agentic RAG system from a pipeline with a few extra steps is five interacting components:

1. **Orchestrator**: a ReAct or CoT-based agent that decides the retrieval strategy for each query: whether to search, which sources to query, and in what order.
2. **Specialized retriever agents**: different sources need different retrieval strategies, such as vector search over the knowledge base, a SQL agent for structured data, and web search for current information. The orchestrator delegates to the right specialist.
3. **Short-term memory**: the state of the current task: what has been retrieved, which queries have been tried, what gaps remain. It prevents redundant searches and lets the agent build on earlier results.
4. **Long-term memory**: what queries have been seen before, which retrieval strategies worked, and user preferences. See Module 03, Memory Systems.
5. **Evaluation and refinement loop**: the agent judges whether the retrieved context is sufficient and relevant before generating an answer, and iterates if it is not. This component lets the system recover from a failed retrieval, because it does not assume that retrieval worked.

A router built from components 1 and 2 alone handles simple single-hop queries well. Components 3 to 5 make the system agentic, and they are where the gains on complex, multi-hop queries come from.

### Planning and Tools

Before searching, the agent can reason about what the question requires and form a plan: first find X, then check Y, then answer Z. The plan changes when a search comes back empty or contradicts an earlier result.

The tools follow the question: vector search over the knowledge base for internal documentation, BM25 for exact term matches, SQL for statistics, web search for current events, and a calculator or code interpreter for computation. "How many customers bought product X last quarter?" needs SQL, while "What is known about company Y?" needs vector search and possibly the web.

## Corrective RAG (CRAG)

CRAG evaluates retrieved documents for relevance and reliability before using them. A lightweight retrieval evaluator scores each document's relevance to the query, and the scores choose one of three paths, which the CRAG paper (Yan et al., arXiv 2401.15884) names:

1. **Correct**: at least one score is above the upper threshold, so the system refines the retrieved documents and uses them.
2. **Incorrect**: all scores are below the lower threshold, so it discards them and searches the web with a rewritten query.
3. **Ambiguous**: anything in between, so it combines the refined documents with the web results.

Refinement splits each relevant document into short strips, scores every strip, and keeps only the relevant ones, so the irrelevant parts of a document never reach the generator. It can use a separate critic model or the same LLM with a different prompt. A deployed system adds two fallbacks of its own: when no source has the information, it tells the user so, and when sources contradict each other, it presents each view with its source.

The difference from basic RAG is that the system checks whether retrieval worked instead of assuming it. In the paper's experiments on four datasets, CRAG's gain over standard RAG ranged from 2.8 to 36.6 points of accuracy or FactScore, depending on the dataset and the generator model, so measure it on your own questions.

## Self-RAG

Self-RAG trains the model to emit reflection tokens that steer its own retrieval and generation (Asai et al., ICLR 2024, arXiv 2310.11511). Simple questions within the model's knowledge skip retrieval, and specific ones trigger it.

The decision runs in stages. The model reads the query and emits [Retrieve] or [No Retrieve]. If it retrieves, each document gets an ISREL judgment, relevant or irrelevant. For each relevant document the model generates an answer and checks it with ISSUP: fully supported, partially supported, or unsupported. Each answer then gets ISUSE, a usefulness score from 1 to 5, and the answer with the best combined score is kept. The tokens are invisible to the user, and because the critique happens during generation, an unsupported answer can be dropped before anyone sees it. The effect resembles best-of-n sampling with criteria that mean something.

Whether to retrieve depends on the question and on what the model already knows:

| Question Type | Retrieve? | Reason |
|-------------|-----------|---------|
| General knowledge ("What is Python?") | No | LLM knows |
| Specific facts ("Version of library X?") | Yes | May be outdated |
| Reasoning ("Why does 2+2=4?") | No | Logic, not facts |
| Current events | Yes | LLM does not know |
| Internal documentation | Yes | Private data |

## Graph RAG

### Limitations of a Flat Index

Basic RAG treats documents as independent units, but knowledge has structure: entities connect through relationships, concepts form hierarchies, and events form chains. A flat index loses that structure, and a question about how entities relate needs several documents that one query may not find.

Graph RAG builds a knowledge graph over the documents, with entities such as people, companies, and concepts as nodes, relationships as edges, and each document linked to the entities it mentions. Search combines vector similarity with graph traversal: after finding a relevant node, the system explores its neighbors. A multi-hop question becomes a chain of edges. "Which companies compete with those that X invested in?" means find X, follow its investments, then follow their competitors. The graph also gathers every mention of an entity across documents in one place.

### Graph Construction

Building the graph takes four steps: entity extraction, which finds people, organizations, locations, and products; relation extraction, which finds relationships such as works_at, founded, or acquired; coreference resolution, which recognizes that "John Smith", "J. Smith", and "he" are the same person; and entity linking to external knowledge bases such as Wikidata or a corporate directory.

Relation extraction turns text into a navigable graph, and its method trades precision, cost, and the need for labeled data:

| Method | Description | When to Use |
|-------|----------|-------------------|
| **Rule-based** | Patterns like "X CEO of Y" | Simple, predictable relationships |
| **Supervised ML** | Trained classification model | Labeled data available |
| **Distant Supervision** | Automatic alignment with KB | No labeled data |
| **LLM-based** | Prompt "Extract relations from..." | Flexibility over speed |

Many systems now show an LLM the whole document and ask for entities and relationships as JSON, which is expensive but needs no specialized training. Entity disambiguation decides which node a mention belongs to: "Apple" in a sentence about a new iPhone is the company, not the fruit or the record label.

### Microsoft GraphRAG

Microsoft Research introduced GraphRAG in April 2024 (Edge et al., arXiv 2404.16130) and released it as open source. Indexing runs in six steps: split documents into chunks, have an LLM extract entities and relationships from each chunk, merge them into one graph, detect communities with the Leiden algorithm, which yields a hierarchy of communities, have an LLM summarize each community, and index the chunks, entities, communities, and summaries together. The hierarchy lets the system answer at several levels of abstraction, and it supports two retrieval modes:

| Mode | Description | Use Case |
|-------|----------|----------|
| **Local Search** | Entity-centric, graph traversal from found entities | Specific questions about entities |
| **Global Search** | Community summaries + map-reduce | High-level questions about the entire corpus |

Global search is a map-reduce: the query goes to every community summary in parallel, each summary yields a partial answer, and the partial answers are reduced to one. It fits questions such as "What are the main themes in this corpus?", trend analysis, and any request for an overview instead of a specific fact.

**Microsoft's results:** On two corpora of about a million tokens each, podcast transcripts and news articles, an LLM judge preferred GraphRAG's global answers to naive RAG's in 72% to 83% of comparisons for comprehensiveness and 62% to 82% for diversity, with 125 questions per comparison. The questions asked about themes across the whole corpus, which is where community summaries help, and the price is expensive indexing with many LLM calls.

### Cheaper Graph Approaches

That indexing cost prompted cheaper designs.

**LazyGraphRAG** (Microsoft) defers the expensive work to query time. It builds a lightweight index, BM25 plus minimal entity extraction, and constructs and summarizes only the subgraph relevant to the current query. Microsoft's research blog (November 25, 2024, vendor-run) reported indexing cost equal to vector RAG's and 0.1% of full GraphRAG's, and on global queries answer quality comparable to GraphRAG's global search at more than 700 times lower query cost. Query cost then follows the query's complexity instead of the corpus size. It suits large or frequently changing corpora with diverse queries, where only a small fraction of the graph matters to any one question.

**LinearRAG** (Zhuang et al., arXiv 2510.10114, October 2025) builds a relation-free graph from lightweight entity extraction and semantic links, with no LLM calls during construction, so indexing cost grows linearly with the corpus. Its authors report that it beat graph-based methods such as HippoRAG2, LightRAG, and RAPTOR on multi-hop question answering (HotpotQA, 2WikiMultiHopQA, MuSiQue) and indexed 12.8 to 15.1 times faster than RAPTOR on large datasets. Microsoft's GraphRAG was not among the systems it benchmarked.

### Choosing a Graph Approach

The approaches differ in where they spend LLM calls. Standard GraphRAG spends them at indexing, on entity extraction and community summaries, and its global search spends more at query time, mapping every question over the community summaries. LazyGraphRAG indexes at the cost of vector RAG and does graph work only on the subgraph a query needs. LinearRAG makes no LLM calls while indexing or retrieving.

| Approach | Indexing Cost | Query Cost | Best For |
|----------|--------------|------------|----------|
| **Standard GraphRAG** | High (many LLM calls) | Low for local search, high for global search (map-reduce over community summaries) | Static corpora whose precomputed summaries are reused |
| **LazyGraphRAG** | Very low | Medium (LLM work on the query's subgraph only) | Large/dynamic corpora, diverse queries |
| **LinearRAG** | Low (no LLM calls) | Low (no LLM calls in retrieval) | Multi-hop questions over large corpora where indexing cost dominates |
| **No graph (Hybrid RAG)** | Minimal | Low | When entity relationships don't matter |

Start without a graph, with hybrid search and contextual retrieval. Add a graph only when multi-hop questions that connect entities across documents fail. If you add one, start with LazyGraphRAG to avoid the upfront indexing cost, and move to full GraphRAG only for a stable corpus whose precomputed summaries you will reuse, after measuring its global-search cost against LazyGraphRAG's on your own questions.

## RAPTOR: Recursive Abstractive Processing

A single-level index serves some questions badly. "What is the main idea of the book?" needs an understanding that no chunk holds, while "What code is on page 47?" needs one detailed chunk. RAPTOR (Recursive Abstractive Processing for Tree-Organized Retrieval) builds a tree of abstraction levels and indexes all of them:

1. **Chunking**: split the document into base chunks.
2. **Embedding**: embed each chunk.
3. **Clustering**: group similar chunks, with a Gaussian mixture model or k-means.
4. **Summarization**: have an LLM summarize each cluster.
5. **Recursion**: repeat steps 2 to 4 on the summaries, one level up each time, until a summary covers the whole document.
6. **Indexing**: index every level in one vector store.

Retrieval searches all levels at once, so the level of the answer matches the level of the question. A detailed question ("What is the config file format?") retrieves base chunks, a medium one ("How does the authorization module work?") retrieves cluster summaries, and a high-level one ("What is the philosophy of this framework?") retrieves the top summaries, with summaries supplying context and chunks supplying specifics. RAPTOR suits long documents such as books and specifications, where users ask at several levels of abstraction.

## Multimodal RAG

Documents carry images, diagrams, tables, and charts that basic RAG ignores or flattens. Each medium has its processing paths. Images can be captioned and the text indexed, passed to a vision model when answering, or indexed in a CLIP-like space shared with text. Tables can be converted to text descriptions, loaded as structured data for SQL-like queries, or indexed row by row with their context. Diagrams go through OCR with structure recognition, or a multimodal model describes them.

Each of these paths can misread a value, and the error reaches answers intact, so extraction is scored on annotated pages of each document type before indexing (Module 06, Knowledge Ingestion and Lifecycle).

**Shared embeddings:** models like CLIP train an image encoder and a text encoder so that related images and text land close together. The query "sales growth chart" then finds a chart with no caption, and slides, infographics, and schematics become searchable by description.

**Page images without OCR:** ColPali treats each page as an image, encodes it with a vision-language model (PaliGemma-3B) into one vector per patch, and scores queries against the patches with ColBERT's late interaction. On the ViDoRe benchmark, ColPali averaged 81.3 nDCG@5 against 65.5 to 67.0 for OCR-based text pipelines (Faysse et al., ICLR 2025), and it handles multi-column layouts, merged cells, and mixed text and diagrams that break OCR. Use it for visually complex documents, scans, forms, and tables. For born-digital documents such as Word or HTML files, text extraction suffices. Module 06, Late Interaction Retrieval covers its architecture and variants.

## Temporal RAG

Information ages. A document about the current situation becomes outdated, and historical data gives context without describing the present. Temporal RAG handles this four ways.

**Time filtering:** a question about "current rules" should find only documents in force, and a question about "development history" should find historical ones. The system reads temporal indicators in the query ("now", "in 2020", "historically") and filters accordingly.

**Temporal weighting:** recent documents receive a relevance bonus when the question is not explicitly historical, for example with a decay function such as score x (1 / (1 + age_days)).

**Versioning:** for documents that change, such as policies and API documentation, versions are stored, and the system can return the version in force at a given date. Compliance and audit depend on this, since the question is what the policy said when a decision was made. In legal work, RAG must find the version of a contract in effect on the signing date, not the current revision.

**Change detection:** when a document is updated, the old version is archived, the new one is indexed with a timestamp, dependent entities in the graph are updated, and caches are invalidated. Module 06, Knowledge Ingestion and Lifecycle follows each change, revocation, and deletion through every derived copy.

## Evaluation and Quality Improvement

### Quality Metrics and Test Sets

Retrieval and generation fail separately, so a RAG system is scored on four dimensions. **Context relevance** asks whether the retrieved documents are relevant to the question. **Context recall** asks whether all the relevant documents were found, which needs ground-truth annotations. **Answer faithfulness**, or groundedness, asks whether the answer rests on the retrieved context, since an answer can be correct without the context supporting it. **Answer relevance** asks whether the answer addresses the question at all.

An LLM judge scores each dimension from the question, the context, the answer, and written criteria, and frameworks such as RAGAS, TruLens, and DeepEval package these metrics so that versions of a system can be compared. Validate the judge's scores against human labels on a subset before trusting them. Module 11, RAG Evaluation covers the metrics, the benchmarks, and the scenarios to test before production.

A test set covers typical user questions in proportion to their volume, multi-hop questions, questions the knowledge base cannot answer, where the system should say so, questions with several valid answers, and edge cases that have broken the system before. An LLM can generate questions from the documents, and the critical cases are curated by hand.

### Feedback Loop

A production system collects two types of feedback:

**Explicit:** The user rates the answer (thumbs up/down, star rating). A rating is direct, but few users leave one and those who do are not representative of everyone who read the answer. Microsoft's Experimentation Platform team names low sample size and selection bias as the standing limits of thumbs data ("How to Evaluate LLMs: A Complete Metric Framework", September 2023).

**Implicit:** The user reformulates the question, regenerates the answer, copies it, or leaves without reacting. These signals exist for every interaction, and each has more than one reading. A reformulation or a regeneration usually means the first answer missed, though a reformulation can also mean the user narrowed their own question. A copy can be real use, or a quote the user pastes elsewhere to check the answer or to complain about it. Leaving can mean failure or success: in web search, Li, Huffman, and Tokuda (Google, SIGIR 2009) found that queries probably answered on the results page itself, which they called good abandonment, made up a substantial share of abandoned queries, and a larger share on mobile than on PC. Treat each implicit signal as a hypothesis about quality and audit a random sample of it against explicit judgments before it drives tuning. Module 11, Data Validity and Uncertainty, gives the full procedure.

Audited feedback then feeds improvement: problem cases join the test set, components are fine-tuned on real data, and parameters such as chunk size, top-k, and the reranking threshold are tuned.

## Performance Optimization

### Caching Strategies

Caching applies at several levels:

**Embedding cache:** identical queries are not vectorized twice. A hash of the text maps to its cached embedding, which saves time and the cost of hosted embedding calls.

**Retrieval cache:** identical queries do not search twice. It is most effective for frequently repeated questions, which can be cached for hours or days.

**Response cache:** full answers to frequent questions. It saves the most and needs the most care, because answers must be invalidated when the data changes.

**Invalidation strategy:** When a document is updated, all caches related to that document are invalidated. This can be expensive. The alternative is a TTL-based cache with a reasonable time-to-live (1-24 hours), which lets a revised, revoked, or deleted document keep appearing in answers until its entries expire.

**Permission scope:** Where users may read different documents, a retrieval or response cache keyed by query text alone serves one user's results to a colleague who may not read them. The key includes the permission scope, or each entry records the documents it used, and a revocation or deletion invalidates every entry built from them (Module 06, Knowledge Ingestion and Lifecycle).

### Latency: Streaming, Parallel Work, and Precomputation

Streaming generation improves perceived latency: the user reads the first tokens while the rest is generated. Retrieval completes first, then generation streams, and sources can appear before the text, inline as citations, or as a list after it.

Independent operations run in parallel: searches across indexes split by document type or date, embeddings of several queries in one batch, and reranking of the top 100 documents in parallel chunks. Work that does not depend on the query moves offline: the clustering RAPTOR needs, summaries of large documents returned with a link to the full text, and materialized relationships of frequently queried entities in a graph index.

## Trainable RAG Systems

A line of research from 2019 to 2023 trained RAG components end to end instead of using pretrained models as they are. A standard pipeline uses a frozen retriever, trained separately. Learned retrieval trains it for the final answer, so it ranks documents by how much they help the generator.

**REPLUG (2023):** Its training variant, REPLUG LSR, minimizes the KL divergence between the retriever's distribution over the top-k documents and a distribution built from how likely the frozen LM finds the correct continuation given each document (Shi et al., arXiv 2301.12652). Documents under which the LM assigns the correct output a higher probability move up in the ranking. It works with any LLM as a black box.

**Atlas (2022):** Meta showed that retrieval-augmented models need less data for fine-tuning. Atlas, with 11B parameters and a retriever trained jointly with the generator, competed with PaLM 540B on knowledge-intensive tasks.

**Fusion-in-Decoder (FiD):** each document is encoded separately, and the decoder cross-attends to all encoder outputs at once, so cost grows linearly with the number of documents instead of quadratically as with concatenation.

**Retrieval inside the architecture:** Memorizing Transformer (a KV cache of retrieved memories), RETRO (cross-attention to retrieved chunks), and kNN-LM (the next token as a weighted sum over retrieved tokens) treat retrieval as attention at the document level.

End-to-end training is hard. Top-k selection has no gradient, embeddings of every document must be held in memory, and the index goes stale as the retriever trains. Gumbel-Softmax relaxation, contrastive learning, asynchronous index updates, and in-batch negatives address these problems.

## Long Context vs RAG: Trade-offs

Models with windows of hundreds of thousands to a million tokens raise the question of whether a corpus should be retrieved from or loaded whole.

### When to Choose What

**Long context wins:** The entire knowledge base fits in context, non-obvious connections between parts are needed (the retriever would miss them), conversation history is needed in full, and the document is needed in its entirety (chunking breaks meaning).

**RAG wins:** Scale (millions of documents), cost (100K tokens per request reaches hundreds of thousands of dollars a month at high volume), latency (prefilling 100K tokens takes far longer than a few thousand retrieved ones), freshness (new documents are added constantly), precision (relevant fragments are needed).

**Quantitatively:** The input-token ratio sets the cost ratio. 100K tokens of long context against 2.5K retrieved tokens is 40 times the input cost per request at any per-token price, before prompt caching. Prefill latency grows with input length too, by an amount that depends on the model and the hardware.

### Hybrid Approach: RAG + Long Context

The two combine: RAG filters a corpus of a million documents down to 100, a reranker narrows them to the top 20, all 20 go into a long context of about 40K tokens, and the LLM synthesizes the answer. Retrieval supplies precision, and the long context lets the model read the selected documents whole.

**Rules of thumb.** Long context wins when the corpus fits comfortably in the window, changes rarely, and questions require synthesis across the full text. RAG wins when the corpus outgrows the window, when data changes frequently, when citations to specific passages are required, or when cost per question matters. Windows of about a million tokens, which frontier models offered by 2026, move the first threshold without removing the input-token ratio of the example above, unless a cached prefix is reused across many questions (Module 17, Long Context Inference works through caching).

**"Lost in the middle" problem:** LLMs recall information in the middle of a long context worse than at its ends. Place important content at the beginning and the end, ask for explicit citations, and chunk with overlap. See Module 02, Context Engineering for the Lost-in-the-Middle analysis.

## Techniques That Target Specific Failures

Each technique below targets one failure in the retrieval pipeline.

### CAG: Cache-Augmented Generation

**Idea:** Load the entire knowledge base into the model's extended context window once, precompute its key-value (KV) cache, and answer every query against that stored cache, bypassing the retrieval pipeline (Chan et al., "Don't Do RAG: When Cache-Augmented Generation is All You Need for Knowledge Tasks", arXiv 2412.15605). The knowledge base is processed once however many queries follow, and the cache is reset between queries by truncating the tokens each query appended.

**When it works:** The knowledge base fits in context (< 200K tokens), non-obvious connections between documents are needed, retrieval systematically misses relevant content.

**When it does not fit:** Large knowledge base (millions of documents), frequent updates (each one means recomputing the cache), limited budget.

Loading a retriever's top results into a long context for each query is long-context RAG, the hybrid above. The documents change with every query, so there is no cache to precompute and reuse.

### Contextual Retrieval

Anthropic named the technique Contextual Retrieval: before embedding each chunk, **prepend a short context explanation** describing where the chunk fits in the original document. Instead of embedding "He was elected in 1860" in isolation, embed "The following is from a biography of Abraham Lincoln, Chapter 3 (Political Career): He was elected in 1860."

In Anthropic's evaluation it cut the top-20 retrieval failure rate by 35%, from 5.7% to 3.7% ("Introducing Contextual Retrieval", September 19, 2024). The same prefix can go into a BM25 index as well, which Anthropic called Contextual BM25. In the same evaluation, adding contextual BM25 brought the reduction to 49% (failure rate 2.9%), and adding a reranker on top brought it to 67% (1.9%). An LLM generates each context explanation once, during indexing, so retrieval latency barely changes. The prefix resolves chunks that are ambiguous on their own: a chunk about "the company's Q3 results" says nothing about which company until the prefix names it.

**When to apply:** any RAG system whose chunks come from longer documents. It complements hybrid search and reranking, because it improves the initial embedding that every later stage works from.

### Late Chunking (Jina AI)

**Problem:** an embedding model sees only the isolated chunk, and "He was a great scientist" says nothing about who "he" is.

**Solution:** run the entire document through the embedding model first, keep the token-level embeddings with full context, then split them into chunks and pool each chunk.

**Result:** Each chunk "remembers" the document's context, so pronouns, references, and abbreviations keep their meaning. In the paper (Günther et al., arXiv 2409.04701), averaged over three embedding models and four BEIR datasets, late chunking raised nDCG@10 by 2.7% to 3.6% relative, depending on how chunk boundaries were set. It needs an embedding model with a long context, such as 8K tokens, and the preprocessing costs more.

### Comparison and Recommendations

The techniques target different failures and can be layered:

| Technique | Solves | Trade-off | Use When |
|---------|--------|-----------|-----------------|
| **CAG** | Retrieval misses | KV-cache memory, recompute on every update | Small knowledge base, full context |
| **Late Chunking** | Context isolation | Preprocessing cost | Pronouns, references |
| **Contextual Retrieval** | Chunk ambiguity | LLM calls | Critical precision |
| **ColPali** | OCR errors | GPU | PDFs with tables |

**Recommendation:** Start with contextual retrieval and hybrid search, which need no new infrastructure. Add ColPali for visual documents and late chunking for texts with many cross-references.

## Key Takeaways

**Start with a hybrid baseline.** Hybrid search (dense plus BM25), reranking, and contextual retrieval need no new infrastructure. Graph, multimodal, and agentic retrieval are added for the questions that need them, and long context replaces retrieval only for small, stable corpora, because the input-token ratio and the need for citations keep retrieval in the design at scale.

**Agentic RAG plans, retrieves again, and checks its evidence.** Its evaluation loop recovers from failed retrieval on multi-hop questions at the cost of extra model calls, so measure the gain on your own question mix.

**CRAG and Self-RAG grade evidence before using it.** CRAG routes documents to correct, incorrect, or ambiguous paths with a web fallback, and Self-RAG's reflection tokens decide when to retrieve and whether an answer is supported.

**Graphs answer relationship and corpus-wide questions at an indexing cost.** GraphRAG's community summaries serve global questions, while LazyGraphRAG and LinearRAG move or remove the LLM calls, so start with the cheaper ones.

**RAPTOR indexes every level of abstraction,** so overview questions find summaries and detail questions find chunks.

**Visual content needs scored extraction or page-image retrieval.** Score extraction on annotated pages before indexing. ColPali retrieves page images without OCR and is strongest on visually complex pages such as tables.

**Time is part of relevance.** Filter and weight by date, store versions to answer as of a date, and carry every change through the index and the caches.

**Feedback signals are hypotheses.** Thumbs ratings are sparse and self-selected, and implicit signals have more than one reading, so audit them against explicit judgments before they drive tuning.

**Caches must follow changes and permissions.** Invalidate on update, know what a TTL lets through, and key retrieval and response caches by permission scope.

**Targeted techniques fix named failures.** Contextual retrieval (Anthropic, September 2024) prepended context to each chunk and cut top-20 retrieval failures by 35%, and by 67% with contextual BM25 and a reranker. Late chunking keeps document context in chunk embeddings, and CAG preloads a small, stable knowledge base.
