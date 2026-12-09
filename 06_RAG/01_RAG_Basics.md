# Retrieval-Augmented Generation (RAG) Basics

A language model answers from what it learned in training, which stops at a cutoff date and never included an organization's own documents. Retrieval-augmented generation (RAG) finds the relevant passages when a question arrives and puts them in the prompt, so the answer can rest on current sources and cite them. The decisions here are when retrieval beats fine-tuning or a long context, how the pipeline from ingestion to generation is built, and how to tell whether retrieval or generation failed.

## Problems RAG Solves

### Model Knowledge Limitations

Language models are trained on data collected up to a certain date. Everything that happened after that cutoff date is unknown to the model. In applications such as technical support and legal consulting, information freshness is critically important.

Even for events before the cutoff date, the model may have incomplete or distorted knowledge. Training data is uneven: popular topics are better represented, niche topics are worse. Internal company documentation, specific procedures, private knowledge bases. All of this is absent from the model by definition.

RAG overcomes these limitations by connecting the model to up-to-date data sources. Instead of retraining the model every time documentation is updated, we simply update the knowledge base that the model queries.

**Where basic RAG fits:** The "retrieve-and-read" pattern described in this lesson suits simple, single-hop queries such as factual lookups and FAQ-style questions. Queries that need synthesis from multiple sources, multi-step reasoning, or iterative refinement call for **agentic RAG**, which gives the agent control over retrieval: it plans which sources to query, evaluates results, and retrieves again when the context is insufficient. See Advanced RAG for the full taxonomy of RAG architectures, including agentic RAG, Self-RAG, and CRAG.

### Hallucinations and Reliability

Language models are prone to hallucinations, generating plausible-sounding but factually incorrect information. The model is optimized for producing coherent text, not factual accuracy. It can confidently assert nonexistent facts, confuse dates, and fabricate quotes.

RAG reduces this problem by grounding responses in specific documents. When the model generates a response based on provided context, it is less likely to fabricate facts. Verification becomes possible: one can reference the source and verify the information.

This does not mean complete elimination of hallucinations: the model can still misinterpret context or mix information from different sources. However, the problem becomes manageable, and responses become more reliable.

### Specialization Without Retraining

The traditional approach to model specialization is fine-tuning on domain-specific data. This requires significant computational resources, ML expertise, and time. Every time data is updated, the process must be repeated.

RAG offers an alternative: specialization through context. The knowledge base can contain terminology, procedures, examples, and facts for a specific domain. The model uses this information while retaining its general-purpose core capabilities.

This approach is especially valuable for small organizations and specific tasks where building a specialized model is economically impractical.

## RAG System Architecture

### Conceptual Overview

A RAG system consists of two main components: the retriever and the generator. The retriever is responsible for finding relevant documents in the knowledge base. The generator, the language model, uses the retrieved documents to form a response.

The typical query processing flow is as follows. The user asks a question. The retriever converts the question into a search query and finds the most relevant documents or their fragments. The retrieved context is combined with the original question and passed to the generator. The generator forms a response based on the provided context.

This simple scheme has many variations and refinements, but the basic principle remains the same: separation of retrieval and generation tasks.

### Indexing and Data Preparation

Before a RAG system can answer questions, the knowledge base must be prepared. This process is called indexing and includes several stages.

The first stage is document collection. These can be files in formats: PDF, Word, HTML, Markdown, text files. They can also be data from databases, APIs, and content management systems.

The second stage is text extraction. Textual content is extracted from heterogeneous formats. Preserving structure and metadata is important here: headings, authors, dates, categories. A retriever returns what extraction wrote, so a misread number or a dropped negation passes silently into answers, and extraction quality is measured on its own (Module 06, Knowledge Ingestion and Lifecycle).

The third stage is chunking. Documents are split into appropriately sized parts. Chunk size and splitting strategy affect retrieval quality.

The fourth stage is vectorization. Each chunk is converted into a numerical vector representing its semantic meaning.

The fifth stage is index storage. Vectors and their associated texts are stored in a specialized store optimized for fast similar-vector search.

### Information Retrieval Theory

Before discussing semantic search, it is useful to understand classical IR methods that powered search systems for decades.

**TF-IDF**: the idea is simple: a word is important for a document if it appears frequently in it but rarely in the corpus overall. Term Frequency is calculated as the ratio of the term's frequency in the document to the total number of terms in that document. Inverse Document Frequency is calculated as the logarithm of the ratio of the total number of documents to the number of documents containing the term. The final TF-IDF measure is the product of these two values.

The word "the" has a high TF but a low IDF. A specific term like "tokenization" has a low TF in most documents but a high IDF, yielding a high TF-IDF where it appears.

**BM25**: an improvement over TF-IDF that became the de facto standard for lexical search. The algorithm accounts for saturation: after a certain frequency, additional term repetitions contribute less weight. Length normalization is also applied: long documents do not gain an unfair advantage.

The BM25 formula sums the contribution of each query term, where each term's contribution depends on its IDF and its frequency in the document, adjusted by saturation and length normalization parameters. The k1 parameter controls how quickly saturation is reached. The b parameter determines the influence of document length on the final score.

**Lexical vs Semantic Search:** Lexical search is based on exact word matching. Semantic search operates on meaning similarity. BM25 will not find a document containing "Machine Learning" for the query "ML"; semantic search will. BM25 cannot distinguish "bank" (financial institution) from "bank" (river bank) since the keyword is identical; semantic search will distinguish them through context. BM25 works with new terms immediately; semantic search requires the model to be trained on them. BM25 is very fast; semantic search needs an embedding for every query and every chunk, computed on a CPU, a GPU, or through a hosted API.

Hybrid search combines both approaches: BM25 finds exact matches, semantic search finds conceptually similar documents. Results are merged through ranking methods like Reciprocal Rank Fusion.

### Retrieving Relevant Context

When a user query arrives, the system searches the prepared index. The query is also converted into a vector using the same embedding model. Then a nearest neighbor search is performed, finding chunks whose vectors are most similar to the query vector.

Search results are ranked by relevance. Typically, top-K documents are selected, where K is determined by the balance between context completeness and model input size limitations.

It is important to understand that semantic search differs from traditional full-text keyword search. It finds conceptually similar documents even if they do not contain exact words from the query. The question "How do I connect a payment module?" can retrieve a document about payment gateway integration, even if the words "connect" and "module" never appear in it.

### Response Generation

The retrieved context and original question are combined into a prompt for the language model. The typical format includes an instruction, the context itself, and the user's question. A good RAG prompt explicitly instructs the model to acknowledge the absence of information if the answer is not in the context.

Response quality depends on both the quality of the retrieved context and the model's ability to use it correctly. Both components require attention during system design.

### Practical Pipeline

A modern production-ready pipeline uses specialized solutions at each stage.

**Stage 1: Ingest**: crawlers and parsers collect data from web pages, PDF documents, APIs, and databases. Web crawlers that render JavaScript and return clean Markdown (Firecrawl and Crawl4AI are two examples) handle the web, document parsers such as Unstructured handle office formats and PDFs, and RAG frameworks ship loader collections for common sources.

**Stage 2: Chunk**: documents are split into parts sized for retrieval. Frameworks such as LlamaIndex and LangChain provide recursive, sentence-based, and semantic splitters with overlap settings. Module 06, Chunking Strategies covers the choice, including late chunking.

**Stage 3: Embed**: text becomes vectors for semantic search. The options are hosted embedding APIs and open-weight models you run yourself. Public leaderboards reorder within months, so compare candidates on your own queries (Module 06, Embeddings and Vector Stores).

**Stage 4: Store**: a vector database stores the embeddings and serves nearest-neighbor search with metadata filtering. The choice runs from a managed service through self-hosted engines to an extension of a database you already run, such as pgvector for PostgreSQL, and Module 06, Embeddings and Vector Stores compares the kinds.

**Stage 5: Rerank**: a cross-encoder improves result quality by reading each query-document pair jointly, which yields a more accurate relevance score than comparing two vectors. Hosted reranking APIs and open-weight cross-encoders both exist, and an LLM can rerank a short list as well (Module 06, Retrieval Methods).

A typical pattern: first retrieve top-100 documents using fast embedding search, then rerank them with a cross-encoder down to top-10 for passing to the LLM.

**Stage 6: Evaluate**: evaluation frameworks such as RAGAS and TruLens score context relevance, faithfulness, and answer relevance with an LLM judge, and tracing tools record each step so a failure can be traced to retrieval or to generation (Module 06, Advanced RAG).

A typical production RAG pipeline: Ingest, then Chunk, then Embed, then Store, then Retrieve (hybrid search), then Rerank, then Generate, then Evaluate, then Observe.

## Comparison with Alternative Approaches

### RAG vs Fine-tuning

Fine-tuning "imprints" knowledge into model weights through additional training. RAG provides knowledge in the context with each request.

Fine-tuning is preferable when you need to change the model's style, format, or behavior. If the model must always respond in a specific tone or use specialized terminology as a natural part of its language, fine-tuning may be more effective.

RAG is preferable for working with factual knowledge, especially frequently updated knowledge. Keeping documentation current through RAG is trivial: simply update the knowledge base. Keeping it current through fine-tuning requires retraining.

In practice, these approaches are often combined. The model is fine-tuned to understand domain specifics and formatting, while RAG provides access to current data.

### RAG vs Long Context

Modern models support increasingly long contexts: hundreds of thousands of tokens. This raises the question: wouldn't it be simpler to load all documents directly into the context?

In theory, yes. In practice, there are several limitations. First, cost: processing a long context is proportionally more expensive. Second, quality: models perform worse with information in the middle of a very long context (the "lost in the middle" effect). Third, volume: even a million tokens cannot accommodate a serious enterprise knowledge base.

RAG remains relevant as a way to efficiently select the most relevant information from a large corpus. Long context and RAG complement each other: RAG finds relevant documents, and long context allows fitting more of what was found.

### RAG and Knowledge Graphs

Integrating RAG with knowledge graphs combines the advantages of structured and unstructured data.

**Vector RAG:** Documents are split into chunks, converted into embeddings, and search is performed by semantic similarity. It works with any text and captures implicit relationships. However, extracting precise facts is difficult, and there are no explicit relationships between entities.

**Graph RAG:** Text is analyzed to extract entities and relationships, a knowledge graph is built, and navigation proceeds through traversal. It yields precise facts and explicit relationships. However, it requires entity extraction and loses nuances.

**Hybrid approach:** The graph is used for navigation and structural queries, vectors are used for semantic search. For example: "Find companies associated with Elon Musk and documents about their financial results": the graph finds related companies, and vector search finds relevant financial documents.

A typical Graph RAG pipeline includes: Entity Extraction, Relation Extraction, Graph Construction, Entity Linking with external knowledge bases, and Retrieval through a combination of graph traversal and vector search.

## RAG Quality Metrics

### Retrieval Metrics

Retriever quality is measured using classical IR metrics.

**Precision@K** shows what fraction of the K retrieved documents are actually relevant. **Recall@K** shows what fraction of relevant documents made it into the top-K. **Mean Reciprocal Rank** accounts for the position of the first relevant document. **NDCG** considers both relevance and positions of all documents, giving higher weight to documents ranked higher.

### Generation Metrics

Response quality is evaluated from several perspectives.

**Faithfulness**: does the response correspond to the provided context, are there hallucinations. Low Faithfulness indicates hallucination: the model added information not present in the context.

**Answer Relevance**: does the response address the question asked. Measured through semantic similarity between the question and the answer plus response completeness. Low Relevance means the answer is off-topic or incomplete.

**Context Relevance**: was the retrieved context useful for answering. Evaluates how much the provided context helped the model answer the question.

These metrics are often confused, but they measure different things. An ideal RAG system maximizes all metrics, but sometimes priorities must be chosen.

Automatic evaluation of these metrics is challenging. LLM-as-judge is commonly used: another language model evaluates response quality against defined criteria. Human evaluations are also used, especially during system development and tuning.

### End-to-end Metrics

The ultimate goal of RAG is useful answers for users. End-to-end metrics evaluate exactly this: answer accuracy on test questions, user satisfaction, and task resolution speed.

Creating a high-quality test set is a critical investment. The set should cover typical questions, edge cases, and questions with no answer in the knowledge base.

## Design Exercise: A First RAG Pipeline for HR Questions

An HR assistant answers employees' questions about leave, benefits, and travel from 1,200 policy documents covering three countries, updated monthly, and every answer must cite the paragraph it rests on. Design the first pipeline: how documents are ingested and chunked, with metadata such as country and effective date; how passages are embedded, stored, retrieved, and reranked within the latency budget; how the prompt asks the model to answer only from the passages and cite them; and how a test set of real questions measures retrieval and generation separately. State why fine-tuning and a long context fit this problem worse than retrieval.

A reviewer can tell the design works when a policy update reaches answers through re-indexing with no retraining, when a question about one country cannot retrieve another country's rules, when every answer carries a citation a person can open, and when a wrong answer can be traced to the retriever or to the generator. The contrasting case is a 30-page handbook that changes once a year and fits in the context window with room to spare, where loading it whole may beat a pipeline.

## Key Takeaways

RAG is a powerful paradigm that extends language model capabilities through access to external knowledge. The technology addresses key LLM problems: time-limited knowledge, hallucinations, and difficulty of specialization.

RAG architecture separates retrieval and generation tasks. This allows each component to be optimized independently. Indexing prepares the knowledge base, the retriever finds relevant context, and the generator forms a response based on what was found.

RAG does not exclude other approaches but complements them. Combining it with fine-tuning allows model behavior to be customized. Long contexts in modern models increase the volume of usable information.

Measuring RAG quality requires attention to both components: retrieval effectiveness and generation quality. Creating test sets and systematic evaluation are essential parts of development.
