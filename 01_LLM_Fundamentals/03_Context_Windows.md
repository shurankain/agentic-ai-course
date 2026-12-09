# Context Windows and Managing Them

The context window is the number of tokens a model can take in one call, and it holds the system prompt, the tool descriptions, the conversation, any retrieved material, and the response being generated. What does not fit is invisible to the model, and what fits is not used evenly. The decisions here are how much to put in, where to put it, and when to truncate, summarize, or retrieve instead.

---

## What Goes Into the Context Window

The context window covers more than the prompt you send. It includes:

**System prompt**: baseline instructions that define the model's behavior. For an agent, this might be a description of its role, available tools, and response format.

**Conversation history**: all previous user messages and model responses. With each exchange, the history grows.

**Current user query**: what the model needs to respond to right now.

**The model's response**, the item most often forgotten. The context limit applies to input data and to the generated response. If a model has a context of 8,000 tokens and 7,000 are already occupied by the prompt and history, the model can generate at most 1,000 tokens of response.

---

## Evolution of Context Sizes

The history of context windows is a story of rapid growth. The table below traces the expansion from GPT-2's modest 1K-token window to the multi-million-token contexts available in 2025-2026 models. Each generation roughly doubled or quadrupled the previous limit, driven by architectural innovations (Flash Attention, Ring Attention, GQA) and hardware advances.

| Model | Year | Context Window |
|--------|-----|------------------|
| GPT-2 | 2019 | 1,024 tokens |
| GPT-3 | 2020 | 2,048 tokens |
| GPT-3.5 | 2022 | 4K / 16K tokens |
| GPT-4 | 2023 | 8K / 32K / 128K tokens |
| Claude 2 | 2023 | 100,000 tokens |
| Claude 3 | 2024 | 200,000 tokens |
| Gemini 1.5 | 2024 | 1,000,000+ tokens |
| Llama 4 Scout | 2025 | 10,000,000 tokens |
| Frontier models of OpenAI, Anthropic, and Google | 2026 | about 1,000,000 tokens |

What do these numbers mean in practice? 4,000 tokens is roughly 3,000 words, about six pages at 500 words a page. Enough for a short conversation, but not enough for analyzing a long document.

128K tokens is around 96,000 words, roughly 190 pages. You can load a small book in its entirety.

1M+ tokens in Gemini is a library. Theoretically, you could load "War and Peace" and ask questions about it.

But bigger is not always better. Increasing context comes at a cost.

---

## Why Context Is Limited

### Quadratic Complexity of the Attention Mechanism

The main reason for the limitation is architectural. The Self-Attention mechanism in the Transformer has quadratic complexity with respect to sequence length: O(n²).

What does this mean? For each token, the model must compute "attention" to all other tokens. At 1,000 tokens, that is one million operations. At 10,000: already 100 million. At 100,000: 10 billion.

Memory also grows quadratically when the attention matrix is stored in full. The matrix has size nxn, where n is the sequence length. At 128K tokens with 32-bit numbers, the matrix for a single attention head requires approximately 64 GB of memory, and each layer has dozens of heads. Flash Attention computes attention in tiles without storing the matrix, so its memory grows linearly with the sequence while the computation stays quadratic (Dao et al., arXiv 2205.14135, 2022).

### KV-Cache: Linear but Significant Memory

During text generation, the model caches Key and Value tensors for all processed tokens. This avoids recomputing them at every generation step.

The KV-cache size grows linearly with context length, but the coefficient is substantial. A model with 96 layers, 96 attention heads, and a dimension of 128 per head, the shape of GPT-3, caches 2 x 96 x 96 x 128 numbers for each token, about 2.4 million across keys and values. In FP16 that is about 4.7 MB per token, so the cache for 128K tokens takes about 600 GB of GPU memory for a single sequence. Sharing keys and values among 8 groups of heads, as grouped-query attention does (below), would cut it to about 50 GB.

This creates a practical ceiling: even if the model can algorithmically handle a long context, GPU memory may run out first.

### KV-Cache Compression Methods

Several KV-cache compression techniques have been developed for working with long contexts:

**PagedAttention** (vLLM, 2023): Manages the KV-cache like virtual memory: allocates blocks on demand, avoiding fragmentation. Allows serving more requests simultaneously but does not reduce per-token cache size.

**GQA/MQA** (see LLM Basics): Multiple Query heads share a single Key-Value pair. Llama 2 70B uses GQA with 8 KV-heads instead of 64, reducing the cache by 8x.

**Multi-head Latent Attention (MLA)**: a breakthrough by DeepSeek (2024): Instead of storing full Key and Value matrices, it stores their **compressed latent representations**. During processing, it projects them back into the full space.

How MLA works: instead of saving full Key and Value matrices for each attention head, the system saves one compact latent vector per token in each layer. In DeepSeek-V2 that is 576 numbers (a 512-dimensional latent plus a 64-dimensional positional key), where standard multi-head attention over its 128 heads of 128 dimensions would cache 32,768, about 57 times more. The report equates MLA's cache to grouped-query attention with 2.25 groups. When needed, this latent vector is projected back into the full space to compute Key and Value. This is similar to image compression: instead of storing each pixel individually, we save a compact representation and decompress it when viewing.

Against DeepSeek's earlier dense 67B model, the DeepSeek-V2 report measured a KV-cache reduction of **93.3%, roughly 15x**, without noticeable quality loss (DeepSeek-AI, arXiv 2405.04434, 2024). This allows a model with 236B parameters to process a 128K context on hardware that otherwise could not handle it.

**Quantized KV-Cache**: Stores KV in INT8 or INT4 instead of FP16, which by bit width is 2x or 4x smaller. The quality cost depends on the model, the method, and the context length, and is larger at INT4.

### Computational Economics

Longer context = more computation = longer processing = higher cost.

Doubling the context more than doubles the computation, though it does not quadruple it. Only the attention scores grow with the square of the length. The projections and feed-forward layers, which hold most of the parameters, grow linearly, and they dominate the compute per token until the context reaches about twelve times the model's hidden dimension (Kaplan et al., arXiv 2001.08361, 2020, Section 2.1). Providers bill per token, and some raise the per-token rate for a whole request once it passes a length threshold (Module 01, LLM Providers and APIs).

For users, this means a direct dependency: loading an entire book and asking a question about it can cost tens of times more than loading only the relevant chapters.

---

## The "Lost in the Middle" Problem

Even models with massive context windows have an interesting characteristic: they do not use information equally well from different parts of the context.

Research demonstrates the "Lost in the Middle" phenomenon: information at the beginning and end of the context is used better than information in the middle.

### Connection to Cognitive Psychology

This phenomenon is not unique to LLMs: it mirrors well-studied effects from cognitive psychology:

**Primacy Effect**: Information presented first is remembered better. In information processing theory, this is explained by the fact that initial items receive more attention and transfer to long-term memory.

**Recency Effect**: Recent information is also remembered well, as it is still in "working memory" and has not been displaced by subsequent information.

**The Middle**: Information in the middle competes with both the initial material (proactive interference) and subsequent material (retroactive interference), so it is remembered worst of all.

In LLMs the mechanism is different, but the effect is similar:
- **Positional embeddings**: The model is trained on specific patterns. The beginning of the sequence has a characteristic "attention profile," as does the end.
- **Causal masking**: During processing, each token "sees" everything preceding it. Tokens at the end have access to the full context and can form richer representations.
- **Gradient flow during training**: Initial and final tokens may receive stronger gradients.

Think of the context as a stack of documents. The model "remembers" the top and bottom documents well, but documents in the middle of the stack may be "forgotten" or used less effectively.

This has practical implications for prompt design and RAG systems. If you load 20 documents into the context and ask a question, the model is more likely to find the answer in the first and last documents, even if the most relevant one is somewhere in the middle.

### Mitigation Strategies

**Document reordering.** Place the most important documents at the beginning and end of the context, not in the middle. This exploits the U-shaped curve of accuracy by position: put the highest-relevance content where the model uses it best.

**Reciprocal rank fusion.** When combining results from multiple retrieval sources, use reciprocal rank fusion to ensure the most relevant results appear in positions with the highest attention (beginning of context). This is especially important in multi-source RAG pipelines where document ordering is otherwise arbitrary.

**Chunking with overlap.** Overlapping chunks ensure that important information at chunk boundaries is not lost. A sentence split across two non-overlapping chunks may be missed entirely; a 10-20% overlap eliminates this failure mode.

**Explicit citations.** Instruct the model to cite specific document IDs or section numbers when answering. This forces attention to all provided documents, partially mitigating the middle-neglect effect. When the model must justify its answer with references, it scans the context more thoroughly.

**Model improvements.** Newer long-context models have reduced the effect without eliminating it, and the size of the reduction differs between models. Test on your specific workload: a larger context window does not solve the problem by itself.

---

## Context Extension Techniques

### Sliding Window Attention

Instead of allowing each token to attend to all others, the field of view is restricted. A token "sees" only the N nearest tokens, a sliding window.

Advantages: complexity becomes linear O(n), memory as well. Very long sequences can be processed.

Disadvantages: direct connections between distant parts of the text are lost. A token at the beginning of the document cannot directly "look at" a token at the end.

Mistral 7B used a 4,096-token sliding window in all 32 of its layers, which stacked to a theoretical reach of about 131K tokens (Jiang et al., arXiv 2310.06825, 2023), and Mistral 7B v0.2 dropped the window. Gemma 2 alternated sliding-window and global attention layer by layer (Gemma Team, arXiv 2408.00118, 2024), and Gemma 3 used five local layers for each global one (arXiv 2503.19786, 2025).

### Sparse Attention

A hybrid approach: part of the attention is local (sliding window), part is global (special tokens that see the entire context).

Longformer from AllenAI uses this scheme. The [CLS] token at the beginning has global attention: it sees the entire document. Other tokens have local attention plus the ability to see global tokens.

This is a good trade-off for tasks like document classification or question answering, where information needs to be aggregated from the entire text.

### Advanced Positional Encodings

Traditional positional encodings are fixed: the model is trained on sequences of a specific length and extrapolates poorly to longer ones.

**RoPE (Rotary Position Embedding)** encodes the relative position between tokens as a rotation angle. On its own it also extrapolates poorly: Chen et al. found that positions past the trained window can produce catastrophically high attention scores. Their position interpolation rescales positions into the trained range, and with about 1,000 fine-tuning steps it extended LLaMA models from 2,048 to 32,768 tokens (Chen et al., arXiv 2306.15595, 2023). Later rescaling methods such as YaRN needed less fine-tuning data (Peng et al., arXiv 2309.00071, 2023).

**ALiBi (Attention with Linear Biases)** adds a simple linear penalty based on distance between tokens. The farther apart the tokens, the less "attention" they receive. An elegant solution that does not require positional embeddings at all.

Anthropic and Google have not published the position encodings of Claude or Gemini. Open long-context models document theirs: Llama 3 used RoPE with a raised base frequency (Llama Team, arXiv 2407.21783, 2024), and Gemma 2 combined RoPE with its alternating local and global layers.

### How 1M+ Context Is Achieved: Ring Attention and Sequence Parallelism

Training and serving million-token contexts rely on distributed techniques such as:

**Ring Attention** (2023): Distributes attention computation across multiple GPUs organized in a "ring." Imagine four GPUs connected in a cycle: the first is linked to the second, the second to the third, the third to the fourth, and the fourth loops back to the first. Each GPU holds only a portion of the KV-cache and its own portion of Query requests. During computation, KV data blocks are sequentially passed around the ring from one GPU to the next. This allows each processor to compute attention with all tokens in the sequence. This is like a relay race: each runner passes the baton to the next, and all participants contribute to achieving the common goal. The technology enables processing sequences that physically do not fit in the memory of a single GPU.

**Sequence Parallelism**: The long sequence is split into segments, each processed by a separate GPU. Results are synchronized. It differs from Ring Attention in how the splitting and communication are handled.

**Important limitation**: These techniques require **many GPUs** and **fast interconnect** (NVLink, InfiniBand). A 1M context on a consumer GPU is not feasible. This is datacenter infrastructure.

### Long Context vs RAG: When to Use Which

Having a 1M context does not mean you should always fill it. There is a trade-off between "load everything" and "find what is relevant":

| Criterion | Long Context | RAG |
|----------|------------------|-----|
| **Latency** | Higher (processing everything) | Lower (only relevant data) |
| **Cost** | High (all tokens) | Lower (fewer tokens) |
| **Quality (needle)** | Lost in the Middle | Precise retrieval |
| **Quality (synthesis)** | Better (sees everything) | Depends on chunking |
| **Complexity** | Simple to load | Requires a retrieval pipeline |

**When long context is better:**
- Synthesis of information across the entire document is needed
- The document is structured and order matters (code, legal documents)
- The number of documents is small (1-3)

**When RAG is better:**
- The knowledge base is large (>1M tokens)
- Precise facts are needed (needle-in-haystack)
- Cost/latency is important
- Data is frequently updated

**Hybrid approach**: Use RAG to select the top-K documents, then load them in full into a long context for deep analysis.

---

## Context Management in AI Agents

For agent developers, context management is a critical skill. Without it, the agent will either lose important information or exceed the context limit and stop functioning.

### The Problem of History Accumulation

Imagine an agent that helps a user with work tasks. Each message exchange adds tokens to the history:
- User message: ~50-200 tokens
- Agent response: ~100-500 tokens
- Tool call and result: ~100-1,000 tokens

After 10 exchanges, the history can occupy 5,000-15,000 tokens. After 50, it can easily exceed any reasonable context.

### Truncation Strategy (FIFO)

The simplest approach: when the context fills up, remove old messages while keeping recent ones.

Work out the budget before you traverse anything. Available capacity is the maximum context size minus the system prompt minus a reserve for the model's response, and skipping that last term is the common bug: the history fits, the answer has nowhere to go, and the call fails at generation rather than at admission.

Then walk the history backwards. Start at the newest message, prepend each one that still fits, and stop at the first that does not. Everything older is dropped. Walking forwards instead is the other common bug, because it fills the budget with the oldest messages and truncates the ones the model actually needs.

Advantages: simplicity, predictability.

Disadvantages: critically important information from the beginning of the conversation may be lost. "Remind me what we agreed on at the start", but that information has already been removed.

### Summarization Strategy

A smarter approach: instead of deleting old messages, compress them into a brief summary.

"Previously we discussed: the user wants to build an expense tracking application, chose React for the frontend, PostgreSQL for the database..."

Count the history first and return it untouched when it already fits, since summarizing a conversation that fits costs a call and buys nothing. When it does not fit, compute how many tokens to free and add a buffer of around 500, because the summary itself occupies space and a summary that exactly fills the gap leaves you over budget again.

Split at that boundary: the oldest messages go to the summarizer, the rest stay verbatim. Render the old ones as "role: content" lines, ask for two or three sentences, and put the result back as a system message at the head of the list, labeled as a summary of earlier conversation. Placing it at the head matters, since a summary buried mid-history reads to the model as something that happened at that point in time.

The summary takes far fewer tokens but preserves key information. Recent messages remain in full. This gives context for the current query. The cost is one extra model call on the turn where compression triggers, which shows up as a latency spike rather than a steady tax.

### Prioritization Strategy

An even more advanced approach: evaluate the importance of each message and retain the most important ones, even if they are old.

Importance criteria:
- Recency: newer messages are more important
- Relevance to the current query (semantic similarity)
- Message type: tool results may be more important than small talk
- Explicit markers: "remember this," "this is important"

More complex to implement but yields better results for long interactions.

---

## Working with Long Documents

Agents frequently work with documents that exceed the context size. What do you do if you need to answer a question about a 500-page book, but the context only holds 50?

### Chunking: Splitting into Fragments

The document is split into fragments (chunks), each of which fits into the context. The question is asked against each fragment, and results are aggregated.

Critical decisions:
- **Fragment size**: too small loses context, too large is inefficient
- **Overlap**: fragments overlap to avoid losing information at boundaries
- **Semantic splitting**: splitting along semantic boundaries (paragraphs, sections) is better than splitting by a fixed character count

### Map-Reduce for Long Documents

A pattern from the big data world, adapted for LLMs:

**Map**: each document fragment is processed independently. "Extract key facts about the budget from this fragment."

**Reduce**: processing results from all fragments are combined. "Here are budget facts from different parts of the document. Compose an overall summary."

Advantage: documents of any size can be processed. Disadvantage: expensive (many LLM calls) and connections between distant parts of the document are lost.

### Retrieval-Augmented Generation (RAG)

Instead of loading the entire document, load only relevant fragments.

1. The document is split into fragments in advance
2. Each fragment is indexed via embedding
3. When a question arrives, semantically similar fragments are retrieved
4. Only the retrieved fragments are loaded into the context
5. The model answers the question with access to the relevant information

RAG is the standard approach for working with large knowledge bases. It allows "scaling" the agent's knowledge beyond the context window (see Module 06, RAG Basics for the full pipeline).

---

## Optimizing Context Usage

### Compact Prompts

The system prompt is a constant cost on every request. Optimize it:

Instead of:
"You are a helpful assistant that is designed to help users with their questions. You should always try to provide accurate and helpful responses to the best of your ability."

Write:
"You are a helpful, accurate assistant."

Same meaning, far fewer tokens.

### Minimalist Tool Descriptions

In agents with tools, each tool description consumes tokens. A dozen tools with verbose descriptions means thousands of wasted tokens.

An optimized tool description format should include only the function name, parameter types, return type, and a brief one-line description of what the function does. For example, a web search function can be described as: takes a query string, returns a list of results, searches for information on the web. Avoid detailed explanations, usage examples, or repeating obvious information. Every unnecessary word in a tool description is multiplied by the number of requests to the agent.

### Information Prioritization

Structure the context in descending order of importance:

1. Critical information (system prompt, key instructions)
2. Relevant context (data needed for the current query)
3. Historical information (previous messages)
4. Reference information (if space remains)

When truncation is necessary, the least important parts will be affected.

---

## Design Exercise: A Context Budget for a Contract-Review Agent

A contract-review agent works through sessions of up to 60 turns on a model with a 128K-token window. Every call carries a 2,000-token system prompt, the descriptions of 25 tools, the clauses under review, and the conversation so far. Design the context budget: the response reserve, then the shares for instructions, tools, retrieved clauses, and history; which history strategy applies when, truncation, summarization, or prioritization, and what each must never drop, such as the constraints the user stated in the first turn; where the clause being judged sits, given the lost-in-the-middle effect; and when the agent stops loading whole contracts and switches to retrieval or map-reduce.

A reviewer can tell the design works when the response reserve is subtracted before anything else, when the user's constraints survive every summarization, when the clause under judgment sits at the start or the end of the context, and when a 300-page contract triggers retrieval or map-reduce instead of a truncated load. The contrasting case is a one-off summary of a 20-page document that fits with room to spare, where loading it whole is the design.

---

## Key Takeaways

1. **The context window is a hard constraint.** It includes both input data and the model's response. Exceeding it is impossible: the request simply will not execute.

2. **Context size has grown exponentially**, from 1K tokens in 2019 to 10M+ by 2025 (Llama 4 Scout). But a large context means large computational and monetary costs.

3. **Quality degrades on long contexts.** The "Lost in the Middle" problem means the model uses the beginning and end of the context better than the middle.

4. **Context management is a critical skill** for agent development. Truncation, summarization, and prioritization strategies enable effective operation within constraints.

5. **Long documents require specialized techniques:** chunking, Map-Reduce, RAG. Simply loading the entire document is rarely optimal.

6. **Prompt optimization saves context.** Compact system prompts and tool descriptions leave more room for useful information.

