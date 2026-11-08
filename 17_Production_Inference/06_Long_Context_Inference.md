# Long Context Inference

## The Problem

Context windows grew from a few thousand tokens in 2022 to around a million for frontier models by 2026, and Meta advertised ten million for Llama 4 Scout in April 2025. The problem: classical attention is quadratic in complexity.

For a sequence of length N:
- Time: O(N^2) operations
- Memory for attention matrix: O(N^2), for KV-cache: O(N)
- Bandwidth: O(N^2) data

At N = 128K the attention matrix contains 16 billion elements. For a 32-head, 32-layer model: terabytes of memory.

## RoPE and Extrapolation

**Rotary Position Embeddings:**
The dominant method in modern LLMs (LLaMA, Mistral). Rotates query and key vectors by an angle dependent on position. Relative positional encoding with natural integration into attention.

**The Problem:**
A model trained on 4K tokens, during inference on 32K, encounters positions it has never seen. Result: quality degradation, "forgetting" the beginning of the context, hallucinations.

## RoPE Scaling Techniques

**Position Interpolation (PI):**
Instead of extrapolation: interpolation within the trained range. To extend 4K becomes 32K, all positions are "compressed" into the [0, 4K] range. Simple to implement and needs only brief fine-tuning, within 1,000 steps in the original paper (Chen et al., arXiv 2306.15595), but "compression" reduces position resolution.

**NTK-aware Scaling:**
Not all RoPE frequencies are equally important. High frequencies capture local patterns, low frequencies capture global ones. The NTK approach modifies base frequency, effectively "stretching" low frequencies more. Variants: NTK-by-parts (different scaling per frequency), Dynamic NTK (depends on length).

**YaRN:**
Combines PI and NTK with additional improvements: NTK-aware interpolation, attention scaling (softmax temperature correction), fine-tuning friendly. Its authors extended Llama 2 from 4K to 64K with 400 fine-tuning steps and to 128K with 200 more (Peng et al., arXiv 2309.00071).

**Practice:**
The scaling method ("linear", "yarn", "dynamic") and its factor live in the model's configuration. Serving engines such as vLLM read them from there or from an override at launch and apply no scaling the configuration does not name. The field names have changed between library versions, so take them from the documentation of the version you run.

## Architectural Solutions

**Sliding Window Attention:**
Each token "sees" only a fixed window W of the most recent tokens. O(N x W) instead of O(N^2). Fixed KV-cache. Limitation: tokens beyond the window are "forgotten". Mitigation: information propagates through layers, with L layers and window W, effective reach = L x W. Mistral: W=4096, 32 layers, reach ~128K.

**Landmark Attention:**
A landmark token stands in for each block of S tokens. Each token attends to the landmarks to choose the most relevant blocks, then to the tokens of those blocks and a local window W. Complexity O(N x (W + N/S)), which is still quadratic because of the N^2/S term. Landmarks divide the cost of full attention by about the block size, 50x with the 50-token blocks of the original paper, and leave its growth with length unchanged (Mohtashami and Jaggi, "Landmark Attention: Random-Access Infinite Context Length for Transformers", NeurIPS 2023, arXiv 2305.16300).

**StreamingLLM:**
Observation: models put large attention weights on the first tokens ("attention sinks") regardless of their semantic content. Always retain the first k tokens + sliding window of the last W. Discard the middle. KV-cache = [sink_tokens][recent_window]. Infinite streaming without memory growth. Limitation: no access to middle tokens. Suitable for streaming/chat, not document analysis.

## Memory Requirements

**KV-cache sizing:**
Formula: 2 x H x D x L x N x sizeof(dtype)

LLaMA-70B (64 KV heads / MHA, dim=128, 80 layers), per request:
- 4K tokens: 10.7 GB
- 128K tokens: 343 GB (larger than the model!)

Note: these are per-request figures with full MHA (64 KV heads). With GQA (8 KV heads, as in LLaMA-2-70B), sizes drop 8x. For batched serving, multiply by concurrent requests; the KV-Cache Quantization section of Module 15, Quantization Deep Dive works through a batched example.

**Optimizations:**

KV-cache compression: quantization INT8/INT4 (2-4x compression), eviction policies (LRU, attention-score based, H2O), KV-cache merging (clustering).

Multi-Query Attention (MQA): all heads share a single K,V, dramatic reduction of 1/H. Some loss of expressiveness.

Grouped-Query Attention (GQA): G groups, each with shared K,V. Trade-off between MHA and MQA. Of the Llama 2 models Meta released, only the 70B uses GQA, while the 7B and 13B keep full multi-head attention (Touvron et al., arXiv 2307.09288). Mistral 7B uses GQA (Jiang et al., arXiv 2310.06825).

LLaMA-2-70B with 8 KV heads (instead of 64): 128K cache 343 GB to 43 GB (8x reduction).

## The Cost of Long Context

Long context is not free. Understanding the cost structure helps decide when it is justified and when RAG is cheaper.

**Attention cost scales quadratically, but measured prefill does not.** The attention term is quadratic in sequence length while the feed-forward term is linear, and at the lengths most systems actually run the feed-forward work still dominates. So doubling the context quadruples one component and doubles the other, and what you observe is growth between linear and quadratic. An illustrative count for an 8B model with 32 layers and a hidden size of 4096: the linear term is about 2 x 8 billion x N operations and the causal attention term about 2 x 32 x 4096 x N^2, so attention is about a third of prefill at 32K, about half at 64K, and two thirds at 128K, where one prompt needs about 6.6 PFLOP, over 40 seconds on one A100 running at half its 312 TFLOPS BF16 peak. The quadratic term takes over as length grows, which is why the gap widens at the top of the range rather than at the bottom. Quoting either "linear" or "quadratic" alone will mislead a capacity estimate; measure at your own lengths.

For an interactive product this is the number that hurts. A time to first token of several seconds is the user's whole impression of the system, and it arrives before a single output token has been generated.

**KV-cache cost scales linearly but is large.** A 70B model with GQA at 128K context uses ~42 GB of KV-cache per request. At 10 concurrent requests: 420 GB just for KV-cache: more than the model weights. This limits how many concurrent long-context requests a server can handle, directly impacting throughput and cost per request.

**Token cost at different context lengths.** Most providers charge per input token regardless of context length, but some apply multipliers for very long contexts. Even without multipliers, the raw token cost adds up: a 100K-token document at an illustrative $2.50/MTok input costs $0.25 just to read: before generating any output. Processing this document 100 times (during development and testing) costs $25 for input alone. RAG retrieves only 2-5K relevant tokens per query at a fraction of the cost.

**When 1M tokens is justified.** Genuinely useful for: analyzing an entire codebase (understanding architecture across hundreds of files), legal document review (cross-referencing clauses across a contract suite), book-length content analysis (summarizing, extracting themes), and multi-document synthesis where the relationships between documents matter. Not justified for: simple Q&A where the answer is in one paragraph (retrieving that paragraph costs a small fraction of loading the whole context), keyword-based search tasks, or scenarios where only a small fraction of the context is relevant to any given query.

## The Lost-in-the-Middle Problem

A well-documented phenomenon: information placed in the middle of a long context is retrieved less accurately than information at the beginning or end. The model "forgets" the middle, even though it is technically within the context window.

**What happens.** In Liu et al.'s multi-document question answering test (TACL 2024), models given 20 documents answered best when the relevant one came first or last, a U-shaped curve, and GPT-3.5-Turbo with the relevant document in the middle scored below its 56.1% closed-book accuracy with no documents at all. The drop is a gradient with no hard cutoff, and the authors call longer inputs a trade-off: more information, and more content to reason over. Flash Attention does not change it: it computes exact attention, so it alters speed and memory use and leaves the model's outputs as they were. How strongly a given model shows the effect depends on its training, which is why the test below is worth running.

**Mitigation strategies.** Strategic information placement: put the most important information at the beginning and end of the context, not the middle. For RAG systems, this means placing the highest-relevance retrieved documents first and last in the context, with lower-relevance documents in the middle. Recursive summarization: for very long documents, summarize sections independently, then summarize the summaries, creating a hierarchical compression that preserves key information at every level. Context compression: use a smaller model to extract the essential information from a long document, then feed the compressed version to the main model. This trades one cheap LLM call for a shorter context on the expensive model. Chunked processing: process the long document in segments, extract relevant information from each segment independently, then combine the extracted information for final reasoning. This eliminates the lost-in-the-middle effect entirely but loses cross-segment relationships.

**Practical recommendation.** For production systems, do not assume that putting more context is always better. Test with your specific model and workload: insert a known fact at different positions in the context and measure retrieval accuracy. If accuracy drops below 80% for middle positions, apply mitigation strategies or switch to RAG for that use case.

## Long Context vs RAG

**Long Context, when to use:**
No pipeline complexity, full context for reasoning, no information loss from chunking, simple deployment. Works when documents fit, the task requires cross-document reasoning, the data is static, and a time to first token of seconds is acceptable.

**RAG, when to use:**
Scales to terabytes, cheaper (only relevant chunks), updatable, explainability. Works for massive corpora, frequent updates, cost-sensitivity, source attribution (see Module 06, RAG Basics for the full RAG pipeline).

**Cost comparison for a concrete scenario.** Processing a 200-page technical manual (approximately 80K tokens) to answer user questions. Long context approach: $0.20 per query (80K input tokens at an illustrative $2.50/MTok). RAG approach: $0.005 per query (2K retrieved tokens). At 1,000 queries/day: long context costs $200/day, RAG costs $5/day: a 40x difference. The trade-off: RAG requires an indexing pipeline (one-time setup cost) and may miss cross-document relationships. Long context provides better reasoning quality but at dramatically higher per-query cost.

**Hybrid:**
Retrieve top-k documents, concatenate into a long context, model reasons over the combined input. RAG scalability + long context quality. This is the emerging best practice: use RAG to narrow 1M tokens to 10-30K relevant tokens, then use long context for reasoning over the retrieved set.

Hierarchical: summarize documents, retrieve summaries, expand as needed.

## Practical Recommendations

**Choosing context length:**
- Chat/Assistant: 4-8K
- Code completion: 8-16K
- Document QA: 16-32K
- Multi-doc analysis: 64-128K
- Book/Report analysis: 128K+

**Hardware:**
Hardware follows from the cache arithmetic above, so size it for the model you serve. A 70B model with GQA needs about 43 GB of FP16 cache per 128K-token request on top of 140 GB of FP16 weights, so it needs several GPUs at any context length. An 8B model with eight KV heads across 32 layers needs about 0.5 GB of cache at 4K and about 17 GB at 128K beside 16 GB of weights, so one 48 GB or 80 GB GPU serves a 128K request.

**Latency:**
Prefill grows faster than linearly and slower than quadratically over this range, and its absolute time scales with model size and hardware, so measure it for your own model at the lengths you serve. Decode is bound by memory bandwidth, and every step reads the weights and the request's whole KV-cache, so time per output token grows with context length. For the 70B model above, a 128K request adds about 43 GB of cache to the 140 GB of weights read at each step, so at batch size one each token takes about 30% longer than at short context. In a batch each request reads its own cache, while the weights are read once for all of them.

## Prompt Caching Changes the Arithmetic

Everything above assumes each request pays full prefill. In a real long-context product it usually does not, and that changes which approach wins.

The pattern that makes long context affordable is a stable prefix. Put the large document, the system prompt, and the tool definitions at the front, put the user's question at the end, and every turn after the first reuses the cached KV-cache for the prefix. The first question against an 80K-token manual pays the full prefill time and full input price. The tenth question pays for the question alone. Providers price cached input at a fraction of fresh input, and self-hosted engines get the same effect through automatic prefix caching.

Three rules follow from how the cache is keyed. It matches on an exact prefix, so anything that varies must go after everything that does not: a timestamp or a session identifier injected at the top of the prompt invalidates the cache on every single call, and this is the most common way teams accidentally pay full price forever. Caches expire on the order of minutes, so a user who returns after lunch pays prefill again. And switching model mid-conversation drops the cache entirely, which is a cost the routing logic in Module 03, Resource Optimization has to account for.

This is what narrows the gap with RAG. The 40x cost difference in the comparison above assumes uncached input on every query. Hold the document in a cached prefix across a ten-question session and, at an illustrative 90% discount on cached input, the session costs about $0.40 with long context against $0.05 with RAG: the gap narrows from 40x to about 8x, and long context keeps the cross-document reasoning that chunking loses. RAG still wins outright when the corpus exceeds any context window, when it changes constantly, or when you owe the user source attribution.

## Long Context in the Price List

Some providers price the length itself, which turns a context strategy into a cost decision with thresholds: past a stated input length, the whole request is billed at a higher rate. In October 2026, for example, OpenAI billed GPT-6 requests above 272K input tokens at twice the input rate and one and a half times the output rate, and Anthropic's Haiku 5.5 changed rate above 100K input tokens. An agent that accumulates history can cross such a line partway through a session, and the cost per turn steps up rather than growing smoothly. Read the current thresholds from the provider's pricing page, budget against them, and compact before reaching one when the task allows.

The serving side moved too. vLLM's bi-directional KV-cache transfer, described by the project in October 2026, cut time to first token by up to 3.3x on long multi-turn prompts by moving cached state between instances instead of recomputing it. It is the self-hosted counterpart of prompt caching above: in both cases the saving comes from not paying prefill twice for the same prefix.

## Key Takeaways

Quadratic attention complexity is a fundamental limitation. Long context requires architectural solutions: sliding window, landmarks, sparse attention.

RoPE extrapolation is non-trivial. PI, NTK-aware, and YaRN enable extension without full retraining.

KV-cache is the dominant memory consumer. GQA, quantization, and eviction are critical.

StreamingLLM enables "infinite" context for streaming, but with loss of middle tokens.

Long context vs RAG is not a binary choice. Hybrid approaches combine scalability and reasoning quality.

Hardware requirements grow with context through the KV-cache. At 128K a 70B model needs a multi-GPU server, while an 8B model with GQA still fits one datacenter GPU.

Prefill latency grows faster than linearly and slower than quadratically, because the linear feed-forward term dominates at moderate lengths and the quadratic attention term takes over as context grows. Measure at the lengths you actually serve rather than extrapolating from either label.

Prompt caching is what makes long context affordable, and it decides the comparison against RAG. Keep the document, system prompt, and tool definitions in a stable prefix and the variable question last, since anything that changes at the front invalidates the cache on every call. Caches expire in minutes and do not survive a model switch, so a routing layer has to price that.

Information in the middle of a long context is retrieved less accurately than information at the edges, by an amount that differs between models. Place the highest-relevance material first and last, and test the effect with your own model by inserting a known fact at varying positions rather than assuming it away.
