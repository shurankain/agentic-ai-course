# Embeddings and Vector Stores

## The Nature of Embeddings

Embeddings are numerical representations of text in a multidimensional space. Converting text into vectors enables semantic search in RAG.

Semantically similar texts receive similar vectors. The question "How do I connect a database?" and the phrase "Setting up a DB connection" have high cosine similarity despite using different words. This allows finding relevant information regardless of how the query is phrased.

### From Words to Vectors: The Transformation Process

When text enters an embedding model, a multi-stage transformation takes place. First, the text is split into tokens, subwords or word parts that the model recognizes. Then each token passes through transformer layers, where the attention mechanism allows each token to "look at" the surrounding context.

As the text passes through model layers, each word is enriched with information about its surroundings. The word "key" in the sentence "He inserted the key into the keyhole" will receive activations reflecting a mechanical context, while the same word in "The key to success is persistence" will have different activations related to an abstract concept. This contextual understanding is the core advantage of modern embeddings.

At the final stage, the model aggregates representations of all tokens into a single vector. This can be a mean value (mean pooling), a weighted average, or a special [CLS] token. The result is a vector of hundreds or thousands of numbers, each encoding a specific semantic aspect of the text.

### Geometry of the Embedding Space

To understand why embeddings work, consider the geometry of the resulting space.

**Why Cosine Similarity?**

Embeddings are typically compared using cosine similarity rather than Euclidean distance. Cosine similarity computes the angle between vectors via their dot product, normalized by vector lengths. Euclidean distance, by contrast, measures the straight-line geometric distance between points in space.

Reasons for choosing cosine: invariance to magnitude (vector length may vary for technical reasons; cosine ignores it) and interpretability (values from -1 to 1, easily understood as an angle between directions). For vectors normalized to unit length, as many embedding models return them, cosine similarity, dot product, and Euclidean distance rank neighbors in the same order, because the squared Euclidean distance between two unit vectors equals 2 minus twice their cosine. The measure matters only for vectors that are not normalized, and then the one to use is the measure the model card names.

Properties of the embedding space include clustering (semantically similar texts group together), analogies (vector arithmetic such as "King - man + woman = Queen"), and hierarchies (general concepts at the center, specific ones at the periphery).

**Metric Learning:**

Embedding models are trained through metric learning, a method where the goal is not classification but learning a distance function. The Triplet Loss function is used, which operates on triplets: anchor (reference text), positive (semantically similar text), and negative (semantically distant text). The model learns to place positive closer to anchor than negative, with a margin. This shapes the structure of the space where proximity equals semantic similarity.

## How Embedding Models Work

### Architectural Foundations

Modern embedding models are based on the transformer architecture, but their purpose differs from generative LLMs. A generative model learns to predict the next token and is optimized for producing coherent text. An embedding model learns to create representations that maximally preserve semantics for search and comparison tasks.

Training embedding models is based on contrastive learning. The model receives triplets: anchor (reference text), positive (semantically similar), and negative (semantically distant). The goal is to learn to place positive closer to anchor than negative. This forms a space where geometric proximity corresponds to semantic similarity.

Embedding dimensionality is an important architectural parameter. Small models (384 dimensions) are compact and fast but may miss subtle semantic distinctions. Large models (1536-3072 dimensions) convey nuances of meaning more accurately but require several times more memory and time for distance computation. For most practical tasks, the sweet spot is 768-1024 dimensions.

### Contextual Understanding and Polysemy

The revolution in embeddings came with the transition from static to contextual representations. Older approaches (Word2Vec, GloVe) created a fixed vector for each word. The word "bank" always received the same vector, regardless of whether it referred to a river bank or a financial bank.

Modern contextual embeddings solve this problem fundamentally. The attention mechanism in the transformer allows each token to analyze surrounding words and form a representation that accounts for context. "Bank" in "He sat on the river bank" will get a vector close to "shore," "water," "nature." "Bank" in "She went to the bank to deposit money" will get a vector close to "finance," "account," "money."

This contextual understanding is especially important for technical texts, where a single term can have different meanings across domains. "Pipeline" in the context of oil extraction and in the context of software development are entirely different concepts, and a good embedding model will distinguish between them.

### Length Limitations and Their Consequences

All embedding models have a maximum input length: the context window. This limitation is dictated by the transformer architecture: the attention mechanism has quadratic complexity relative to sequence length. To control computational costs, models limit the maximum length.

Typical values: compact BERT models: 512 tokens, modern models like text-embedding-3: 8192 tokens, specialized models for long texts: up to 32768 tokens. Attempting to feed text longer than the limit results in truncation: the model simply discards all tokens beyond the limit.

This makes chunking critically important. If a 10,000-token document is fed whole into a model with a 512-token limit, only the beginning will be processed and the rest will be lost. Proper chunking ensures that every part of the document receives a quality representation.

An interesting nuance: even if a document fits within the context window, embedding quality may degrade for very long texts. Averaging representations of many tokens "dilutes" specificity. Often, smaller, focused segments yield better search results than full-length documents.

## Choosing an Embedding Model

### Selection Criteria

Choosing an embedding model requires balancing several conflicting factors.

Representation quality is the primary criterion. How accurately does the model capture the semantics of your domain? Benchmarks like MTEB (Massive Text Embedding Benchmark) and RTEB, a retrieval benchmark launched in October 2025 that adds private datasets so models cannot be tuned to the test and whose results form the retrieval section of the MTEB leaderboard, give a picture of a model's capabilities, but real-world testing on your data is irreplaceable. A model leading MTEB/RTEB may underperform compared to a specialized model on medical texts or source code.

Dimensionality affects all other system characteristics. A model with 384 dimensions requires 4 times less memory for vector storage than a model with 1536 dimensions. For one million documents, this is the difference between 1.5 GB and 6 GB of RAM. Search also speeds up proportionally with reduced dimensionality.

Embedding generation speed is critical for real-time systems. Local models can generate hundreds of embeddings per second on an ordinary CPU. API models are limited by network latency and rate limits. When processing terabytes of text, speed becomes the key factor.

Language support is an especially important aspect for non-English applications. Many models were trained predominantly on English and perform poorly with Russian, Chinese, or Arabic. Multilingual models were trained on dozens of languages and deliver acceptable quality across all of them, but may fall short of specialized monolingual models.

Cost and licensing are practical considerations. Cloud APIs charge per thousand tokens. For small volumes this is negligible; for petabytes it becomes significant. Local open-source models require infrastructure but have no variable costs.

### Kinds of Embedding Models

Embedding models come in three kinds, and the names inside each kind change faster than the kinds themselves.

**Hosted embedding APIs** from model providers, with OpenAI's text-embedding-3 models and Cohere Embed as long-running examples, give good quality across diverse tasks through one API call. They add a dependency on an external service, a per-token cost, and network latency, and the provider decides when a model is retired, which forces a re-embedding of the whole corpus.

**Open-weight embedding models**, among them the BGE, GTE, E5, Nomic, and Jina families, run on your own infrastructure, and by 2024 some of them topped the public MTEB leaderboard ahead of hosted models. They give full control and fixed infrastructure costs, and they need administration, GPUs for large volumes, and sometimes fine-tuning for a specific domain.

**Small sentence-transformer models** such as all-MiniLM-L6-v2 remain useful where latency and memory matter more than the last points of quality.

Hosted and open-weight models alike can be multimodal, mapping text, images, video, audio, and PDF pages into one space so that a text query can retrieve a chart or a clip. Google documented that the space of its multimodal embedding model was incompatible with that of its earlier text-only model, so an upgrade meant re-embedding every stored item (Gemini API documentation, read November 2026). Module 09, Multimodal Agents compares visual and text retrieval on document pages.

For non-English applications, test multilingual capability directly. A model trained mostly on English produces poor results on other languages, so look for explicit multilingual training or a model specialized for your target language.

### Specialization vs. Versatility

General-purpose models were trained on vast, diverse corpora: web pages, books, articles. They perform well on a broad range of texts, from news to blogs.

Specialized models were trained (or fine-tuned) on narrow domains. CodeBERT and StarEncoder understand programming syntax and recognize code patterns. SciBERT and PubMedBERT are optimized for academic publications with their specific terminology and structure.

When should you choose a specialized model? When your domain differs from the general-language corpus. Medical texts are filled with Latin terminology. Legal documents use archaic constructions. Source code is a formal language with strict syntax. In these cases, a specialized model can outperform a general-purpose one. Measure the gain on queries from your own domain before switching.

But specialization comes at a cost: a model for code will perform poorly on regular text. If your system needs to handle code, documentation, and user questions, a general-purpose model may be the better trade-off.

## Vector Stores

### Why Specialized Stores Are Needed

Conventional databases are optimized for exact search: find a record with id=123, find all records where name='John'. Vector search is a different task: find records whose vectors are most similar to a given one.

For millions of vectors, brute-force search is unacceptably slow. Specialized vector databases use Approximate Nearest Neighbor (ANN) algorithms, sacrificing minor accuracy for dramatic speedups.

### Index Types

Different ANN algorithms offer trade-offs between speed, accuracy, and memory consumption.

**HNSW (Hierarchical Navigable Small World)** is a popular graph-based algorithm. It builds a hierarchical structure of multiple layers: upper layers are sparse and contain few nodes for fast navigation, the bottom layer is dense and contains all vectors. Search starts from the top layer and greedily descends, refining results at each level.

Key tuning parameters: M defines the number of neighbors at each level (typically 16-64), efConstruction sets the beam width during index construction, efSearch controls the trade-off between speed and quality during search.

HNSW is best when high accuracy is required (recall > 95%), data fits in memory, search speed matters, and data is rarely updated.

**IVF (Inverted File Index)** partitions the space into clusters using the K-means algorithm, creating from 1024 to 65536 centroids. Each vector is assigned to the nearest centroid and stored in the corresponding inverted list. During search, the system finds the nprobe nearest centroids to the query and scans only their document lists, ignoring the remaining clusters.

Tuning parameters: nlist sets the number of clusters (more clusters = more accurate, but slower index construction), nprobe determines how many clusters to check during search (trade-off between speed and quality).

IVF is best for massive data volumes (billions of vectors), limited memory, situations where some accuracy can be sacrificed, and frequently updated data.

**PQ (Product Quantization)** compresses vectors, reducing memory usage. The idea is to split the vector into subvectors, each quantized separately. A 128-dimensional vector is divided into 8 subvectors of 16 dimensions each. Each subvector is encoded through a lookup table with 256 centroids, requiring only 1 byte. Eight bytes replace the 512 bytes the vector takes in float32, a 64x compression. Distance between vectors is computed via precomputed lookup tables.

Combined indexes (IVFPQ, IVFHNSW) merge the advantages of different approaches.

### Kinds of Vector Stores

Vector stores fall into four kinds. The products named below are examples of each, described by design, since features and pricing change between releases.

**Managed services** such as Pinecone run all infrastructure, scaling, and replication behind an API. They remove operational work and bring vendor lock-in and costs that grow with scale. A managed service can also end: Chroma's hosted service reached general availability in August 2025, and in October 2026 Chroma announced that it was joining Replit and would wind the hosted service down, with the open-source database continuing. Keep the source documents and the pipeline that embeds them, so you can re-index elsewhere.

**Self-hosted engines with optional managed clouds** give control at the price of operating them. Weaviate builds in hybrid search and can vectorize data through integrations with embedding services. Qdrant, written in Rust, runs as a single binary or a cluster and supports rich payload filtering, which multi-tenant applications need. Milvus has a distributed architecture that separates storage, compute, and coordination, GPU acceleration, and a choice of index types such as HNSW, IVF, and DiskANN, and it takes the most effort to deploy and run.

**Embedded databases** such as Chroma run inside the application process with no separate server, which makes them the quickest start for prototypes, local development, and demos. Check how far a given one scales before taking it to production.

**Extensions to a database you already run**, such as pgvector for PostgreSQL, store vectors next to regular data with transactions, foreign keys, and familiar tooling. They are the shortest path to RAG without new infrastructure, and they fall behind specialized engines at large volumes.

### Storage Selection Criteria

**Scale** is the first and most important factor. Thousands of vectors (a typical corporate knowledge base): almost any solution will work, including in-memory stores or pgvector. Millions of vectors (e-commerce catalog, large documentation): optimized indexes like HNSW are needed. Billions of vectors (search engine, social network): only distributed systems like Milvus will handle this efficiently.

**Metadata filtering** is critical for multi-tenant applications and complex search scenarios. A RAG system for a company with departments requires filtering by department while preserving vector search.

Filtering implementations vary dramatically. Pre-filtering (first filter documents by metadata, then search for nearest neighbors among them) is accurate but slow when the filter keeps a large share of the corpus, because the search then scans most of it. Post-filtering (find K nearest neighbors, then filter by metadata) is fast but may return fewer than K results. Qdrant and Weaviate support efficient integration of filters into vector search.

**Update frequency** affects index choice. Static data (archives, encyclopedias) can be indexed once with a complex index, achieving maximum search speed. Frequently changing data (news sites, forums, real-time monitoring) requires indexes with fast incremental updates.

**Operational requirements**: a realistic assessment of team capabilities. Are there DevOps engineers? Kubernetes experience? Monitoring, alerting, backup strategies? Managed solutions (Pinecone, Weaviate Cloud) remove all this burden at the cost of price and some loss of control.

## Hybrid Search

### Limitations of Purely Vector Search

Semantic search is a powerful tool, but it has blind spots. The main problem is exact matches and specific terms.

A user searches for "error ERR_CONNECTION_REFUSED." Semantic search understands this is about errors and network problems. It will find articles about network errors, troubleshooting connectivity, TCP connection issues. All of this is semantically relevant. But the document containing the exact error code ERR_CONNECTION_REFUSED may not be at the top of the results.

Rare terms and specific nomenclature are another weakness. The embedding model was trained on a general text corpus. A corporate abbreviation or product identifier was unlikely to appear during training. The model does not know their meaning and cannot properly encode them in the semantic space.

People's names, codes, version numbers, exact wording from regulatory documents: all of these are better found by lexical search, which simply looks for text matches.

### Combining Approaches: The Best of Both Worlds

Hybrid search runs two parallel searches on a single query: semantic (vector) search finds conceptually similar documents, lexical (keyword-based) search finds exact text matches.

Lexical search is typically implemented via BM25: an enhanced algorithm that accounts for term frequency and document length. BM25 assigns a high score to documents containing rare terms from the query, and a low score to documents with common words.

Merging results is a non-trivial task. Semantic search returns cosine similarity from -1 to 1 (typically 0.5-0.95 for relevant documents). BM25 returns arbitrary positive numbers. How do you compare these incomparable scores?

### Reciprocal Rank Fusion: An Elegant Solution

RRF (Reciprocal Rank Fusion) solves the problem of incomparable scores elegantly: it ignores them. Instead of absolute values, only ranking positions are used.

For each document, the sum of reciprocal ranks from all result lists is computed. A smoothing constant (typically 60) is added to the rank for stability. A document at position 1 in both lists receives the highest combined score. A document appearing in only one list receives a lower score.

Advantages of RRF: no calibration of scores between methods is required, it automatically balances contributions from different sources, it is robust to outliers (one method producing an anomalously high score), and it is simple to implement.

This makes RRF a common default for hybrid search in RAG systems.

## Efficiency Optimization

### Choosing Dimensionality

Higher dimensionality means better quality but more memory and slower search. For many tasks, 768 or even 384 dimensions are sufficient. 1536 and above are justified for critical applications or complex domains.

Some models support matryoshka embeddings: a subset of dimensions can be used without losing compatibility. Starting with the first 256 dimensions for coarse search, you can refine with the full 1024.

### Matryoshka Embeddings

Matryoshka representation learning (Kusupati et al., NeurIPS 2022, arXiv 2205.13147) trains embeddings so that a prefix of the vector is itself a usable embedding, which allows variable dimensionality without retraining the model.

In traditional embeddings, the model generates a vector of fixed dimensionality (e.g., 768 dimensions), and you either use all dimensions or none. Matryoshka embeddings work differently: the same 768-dimensional vector can be used partially. The first 64 dimensions give a coarse representation, the first 128 are better, the first 256 are better still, and all 768 give full quality.

The loss function is computed as a weighted sum of contrastive loss for different vector prefixes: 64, 128, 256, 512, 768 dimensions. Each prefix is trained to be useful independently of the rest. This allows flexible dimensionality selection at inference time.

Practical applications: initial recall with 64-128 dimensions for speed and coarse filtering, final ranking with the full 768 dimensions for quality and precise ordering, mobile/edge with 128-256 for limited memory, production trade-off with 256-512 for balance.

Dated examples of models trained this way: OpenAI's text-embedding-3 models (January 2024, through a `dimensions` parameter), Nomic Embed v1.5, and Jina Embeddings v3. Check the model card before truncating, because a model not trained this way loses quality when its vectors are cut.

### Quantization

Quantization reduces numerical precision to save memory. Float32 takes 4 bytes per dimension, int8 takes 1 byte. For one million vectors of dimensionality 1536, this is the difference between 6 GB and 1.5 GB.

The recall cost of int8 quantization depends on the embedding model and the index, and is often small. Measure recall at your k before and after quantizing, on your own queries, and decide whether the 4x memory saving is worth it.

### Filtering and Partitioning

If data naturally divides into categories, partitioning speeds up search. Searching within the "Documentation" partition does not touch the "Blog" partition.

Efficient filtering requires proper indexes. Filtering by a rare value is faster than by a frequent one. A rare-category filter will eliminate most documents before vector search.

### Caching

Frequent queries can be cached. Caching at the query embedding level saves embedding model calls. Caching at the results level saves vector search.

It is important to define an invalidation strategy. When documents are updated, the results cache becomes stale.

## Monitoring and Metrics

### Operational Metrics

**Latency**: time from query to result. P50, P95, P99 show typical and worst-case performance. The target is sub-100ms for interactive applications.

**Throughput**: queries per second. Important for high-load systems.

**Memory usage**: memory consumed by the index. Determines infrastructure cost.

**Recall**: the fraction of the truly relevant documents that appear among those retrieved. Measured on a test set with known answers.

### Quality Metrics

**Hit rate**: how often does a relevant document appear in the top-K? If the needed document is in the top-5 for 90% of queries, the system is working well.

**Mean Reciprocal Rank**: the average reciprocal position of the first relevant result. MRR=1 means perfect ranking.

Regular measurement of these metrics on a representative test set allows tracking degradation and the effect of optimizations.

## Design Exercise: An Embedding Model and a Store for a Catalog

A retailer indexes 3 million product passages in English, German, and Polish. Queries mix descriptions such as "warm waterproof jacket for a child" with exact part numbers, results are filtered by country and stock, and the catalog changes daily. Design the choice: the criteria for the embedding model and the test on your own queries that ranks the candidates, the dimensionality and whether Matryoshka truncation or int8 quantization keeps memory in budget, the kind of vector store and its index type with the parameters you would tune, hybrid search with BM25 merged by reciprocal rank fusion, the filtering approach, and the production metrics for recall and latency.

A reviewer can tell the design works when the model was chosen on real queries in all three languages, when part numbers are found by the lexical side of the hybrid, when recall at k was measured before and after quantization, when the index takes daily updates, and when the source passages are kept so the catalog can be re-embedded with a new model. The contrasting case is 20,000 passages in one language already stored in PostgreSQL, where pgvector next to the existing tables is enough.

## Key Takeaways

Embeddings convert text into numerical representations where semantic similarity is reflected by geometric proximity of vectors. This is the foundation of semantic search in RAG.

The choice of embedding model is determined by quality, dimensionality, speed, and language support. Benchmarks help, but testing on real data is critical.

Vector stores are optimized for nearest-neighbor search. The choice depends on scale, filtering requirements, and operational capabilities.

Hybrid search combines semantic and lexical approaches, compensating for the limitations of each.

Optimization includes dimensionality selection, quantization, filtering, and caching. Metric monitoring provides observability and quality control.
