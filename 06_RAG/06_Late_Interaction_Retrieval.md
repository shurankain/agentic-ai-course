# Late Interaction Models

## Problems with Dense Retrieval

The traditional Dense Retrieval approach uses **a single vector** to represent a document or query. This creates fundamental limitations.

### Single Vector Bottleneck

When an entire document is compressed into a single fixed-dimension vector (typically 768-1536), information is lost. The severity of this information loss varies by document characteristics: long multi-topic documents suffer the most, while short single-topic passages are represented adequately. The following table categorizes the main failure modes of single-vector representations.

| Problem | Description | Consequences |
|---------|-------------|--------------|
| Information Loss | Long document to one vector | Details and nuances are lost |
| Semantic Averaging | Different topics get averaged | Precision decreases |
| Query Mismatch | Different parts of the query are ignored | Relevant documents are missed |
| Long Documents | Especially critical for >512 tokens | Late chunking partially addresses this |

### Example of the Problem

A document contains information about Python, JavaScript, and Rust. With single vector embedding:
- The vector will be "averaged" across the three languages
- A query for "Python async/await" may not find the document
- A query about Rust will find the document with a low score

---

## Late Interaction: An Alternative Approach

**Late Interaction** is an architecture where the interaction between query and document occurs at the level of individual tokens rather than entire texts.

### The Multi-Vector Representation Idea

Instead of a single vector, multiple vectors are created: one per token (or group of tokens). This preserves fine-grained semantic information that would otherwise be averaged away in a single-vector representation. The key architectural difference lies in both how text is represented and how query-document similarity is computed.

| Approach | Representation | Interaction |
|----------|----------------|-------------|
| Dense Retrieval | 1 vector per document | Cosine similarity of two vectors |
| Late Interaction | N vectors (per token) | MaxSim between sets of vectors |

### Why "Late"?

- **Early Interaction** (Cross-Encoder): query and document are processed together through a transformer: accurate but slow, because every query-document pair needs its own forward pass at query time
- **No Interaction** (Bi-Encoder): separate embeddings, only cosine similarity, fast but loses nuances
- **Late Interaction**: separate embeddings but sophisticated interaction via MaxSim: a balance of speed and quality

---

## The MaxSim Operator

**MaxSim (Maximum Similarity)** is the key mechanism of Late Interaction models.

### How It Works

For each query token, the most similar document token is found:

1. Query tokens: q₁, q₂,..., qₘ (each is a vector)
2. Document tokens: d₁, d₂,..., dₙ (each is a vector)
3. For each qᵢ, find max(sim(qᵢ, dⱼ)) across all j
4. Score = sum of all maximums

### Formula

The final score between query Q and document D is computed as a sum over all query tokens qᵢ, where for each query token the maximum dot product with document tokens dⱼ is taken. Mathematically: Score equals the sum over i from 1 to m (where m is the number of query tokens) of the maximum dot product of qᵢ and dⱼ across all j (where j ranges over all document tokens from 1 to n).

### Intuition

Each word of the query "searches" for the most appropriate word in the document. This allows:
- Finding exact term matches
- Handling synonyms (semantically close tokens)
- Ignoring irrelevant parts of the document

---

## Late Interaction Models

### ColBERT and Its Evolution

ColBERT has spawned a family of models, each extending the original architecture with improvements in compression, multilingual support, or long-document handling, so practitioners can pick a variant for their requirements. The table summarizes the main models in the ColBERT lineage as dated examples and their target applications.

| Model | Organization | Features | Application |
|-------|-------------|----------|-------------|
| ColBERT v1 | Stanford | Original architecture | Research |
| ColBERTv2 | Stanford | Improved training, less memory | Production-ready |
| Jina-ColBERT-v2 | Jina AI | 89 languages, 8192 tokens | Multilingual RAG |
| GTE-ModernColBERT | LightOn, on Alibaba's GTE-ModernBERT | Long documents | Long-context retrieval |

### ColBERTv2 (Stanford, 2021-2024)

Key improvements over v1:
- **Residual Compression**: compression of token vectors
- **Denoised Supervision**: improved training
- **Cross-encoder Distillation**: knowledge from a more accurate model

Results:
- The best retrieval quality among the systems compared, in and out of the training domain, at publication (Santhanam et al., NAACL 2022)
- Far cheaper scoring than a cross-encoder, which runs the full model on every query-document pair
- An index 6-10x smaller than ColBERT v1's, from residual compression

### Jina-ColBERT-v2 (Jina AI, 2024)

Features:
- **89 languages** including Russian
- **8192 tokens** context (vs 512 in the original)
- **Flash Attention 2** for efficiency
- Compatible with ColBERT ecosystem

When to use:
- Multilingual systems
- Documents >512 tokens
- International products

### GTE-ModernColBERT (LightOn, 2025)

LightOn built it with PyLate on Alibaba's GTE-ModernBERT base model and released it in April 2025. Its model card reports:
- An average of 54.67 on BEIR, the first model to beat ColBERT-small there (53.79 as ColBERT-small reported it)
- Its strongest result on long documents: a mean of 88.39 on LongEmbed at 32K tokens, about 10 points above the previous best

A model card's headline result belongs to one benchmark, so check which benchmark before treating a model as the best for your data.

---

## ColPali: Vision + Late Interaction

**ColPali** (June 2024) and its successor **ColQwen2** embed document pages as images. Document Screenshot Embedding (Ma et al., EMNLP 2024), posted ten days before ColPali, took the same approach.

### The Problem with the Traditional Approach

Processing PDF documents typically requires:
1. OCR for text extraction
2. Layout detection for structure
3. Table extraction for tables
4. Chunking of the extracted text
5. Embedding of text chunks

Problems:
- OCR errors accumulate
- Visual information is lost (charts, diagrams)
- Complex pipeline with multiple points of failure
- Tables and formulas are handled poorly

### The ColPali Approach

ColPali processes a PDF page as an image:

1. **Input:** image of a document page
2. **Vision Encoder:** PaliGemma (Vision Language Model)
3. **Output:** grid of patch embeddings (Late Interaction representation)
4. **Retrieval:** MaxSim between text query and visual patches

### What ColPali Changes, and What It Costs

ColPali removes the parsing steps from indexing: no OCR, layout detection, or table extraction runs before retrieval, so a page was indexed in 0.39 seconds against 7.22 for a parsing pipeline with captioning (Faysse et al., ICLR 2025, arXiv 2407.01449 v6). The cost moves to storage. About 1,024 patch vectors per page took 257.5 KB in 16-bit floats, against 8.60 KB for the dense model BGE-M3 and 3.00 KB for BM25, and pooling neighboring vectors in groups of three removed 66.7% of them while keeping 97.8% of retrieval quality, with text-dense pages losing more.

On ViDoRe V3, built from 26,000 pages and 3,099 queries in 6 languages, visual retrievers beat textual ones of comparable size, queries about tables and images stayed harder than queries about text, and a hybrid of visual and text retrieval answered hard queries best (Loison et al., arXiv 2601.08620 v2, April 2026). Retrieving the right page is not reading its values, so extraction from the retrieved image keeps its own checks, which Module 09, Multimodal Agents covers.

| Aspect | Text pipeline with OCR | ColPali |
|--------|------------------------|---------|
| Parsing before indexing | OCR, layout, and table extraction | None |
| Indexing time per page, in the ColPali paper | 7.22 s with captioning | 0.39 s |
| Storage per page, in the ColPali paper | 8.60 KB for a dense vector | 257.5 KB, about a third of that after pooling |
| Tables and charts | Depend on the parser | Retrieved from the image, and still harder than text |
| Values for an answer | Text that can be checked against the page | Read from the image, and checked the same way |

### ColQwen2 (2024)

The ColPali team's version built on Qwen2-VL, released in autumn 2024:
- Better quality on documents
- High resolution support
- Multilingual capabilities from Qwen

---

## PyLate: Production-Ready Library

**PyLate** (LightOn, 2024) is a library for working with Late Interaction models in production.

### Capabilities

- Compatibility with Hugging Face models
- Integration with Sentence-Transformers
- Indexes for multi-vector representations, with one dense vector per document token
- Optimized inference

### Architecture

PyLate wraps existing ColBERT-style models and provides:
- Unified API for different models
- Batch processing
- Efficient storage format
- Integration with vector stores

---

## Comparison of Retrieval Approaches

Each retrieval approach occupies a distinct point in the quality-speed-memory trade-off space. In production systems, these approaches are typically combined in a multi-stage pipeline rather than used in isolation: a fast method generates candidates, and a more accurate method reranks the top results. The table below provides a side-by-side comparison to guide architecture decisions.

| Approach | Quality | Speed | Memory | Application |
|----------|---------|-------|--------|-------------|
| BM25 | Low | Very fast | Minimum | Baseline, keyword |
| Dense (Bi-Encoder) | Medium | Fast | Medium | Production RAG |
| Late Interaction | High | Medium | More | High-precision RAG |
| Cross-Encoder | Very high | Slow | Low | Reranking top-K |

### When to Use Late Interaction

**Recommended:**
- High precision requirements
- Documents with heterogeneous content
- Technical documents (code, formulas)
- Financial and legal documents
- When reranking is needed anyway

**Not recommended:**
- Simple FAQ systems
- Limited memory resources
- Billions of documents (Google scale)
- When BM25 is sufficient

---

## Hybrid Architecture: The Best of Both Worlds

The optimal production architecture often combines approaches:

### Two-Stage Retrieval

**Stage 1: Candidate Generation**
- BM25 or Dense Retrieval
- Fast search for top-1000 candidates
- Priority on recall

**Stage 2: Precise Ranking**
- Late Interaction (ColBERT) or Cross-Encoder
- Reranking top-100
- Priority on precision

### Three-Stage with ColPali

For documents with visual content:

1. Dense retrieval on metadata and descriptions
2. ColPali on page images
3. Cross-encoder for final ranking

Measure recall at the first stage and precision at the last with the retrieval metrics in Module 11, RAG Evaluation.

---

## Key Takeaways

1. **Single Vector Bottleneck**: a single vector loses information, especially for long documents

2. **Late Interaction solves this** through multi-vector representation and the MaxSim operator

3. **Models by need, as dated examples:**
   - ColBERTv2: the reference late-interaction model
   - Jina-ColBERT-v2: 89 languages, long context
   - GTE-ModernColBERT: long documents
   - ColPali and ColQwen2: pages as images
   Rankings among them change within months, so compare candidates on your own queries

4. **When to use Late Interaction:**
   - High-precision requirements
   - Complex documents
   - Resources available for multi-vector storage

5. **Production pattern:** dense retrieval for recall, then late interaction reranking for precision
