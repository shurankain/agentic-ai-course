# Modern LLM Architectures

## Beyond the Classic Transformer

The Transformer architecture, introduced in 2017, reshaped natural language processing and became the foundation for all large language models. However, over seven years of its dominance, researchers have identified a number of fundamental limitations that become increasingly critical as model scale grows.

### Fundamental Limitations of the Classic Approach

**Quadratic complexity of the attention mechanism** sets the cost of every long prompt. When you process a sequence of N tokens, attention computes an NxN matrix of relationships. For 1K tokens, that is one million elements. For 100K tokens, ten billion elements. The growth in computational requirements is quadratic: doubling the context length increases computation fourfold.

This limitation defines the fundamental economics of modern LLM systems. Why did most models before 2024 have a context window of 4K-8K tokens? Training on long contexts was possible; inference was what cost too much. A 100K-token context is 25 times longer than a 4K one, and its attention computation is 625 times larger.

**The problem of dense computation** is less obvious but no less critical. In a classic Transformer, every model parameter is activated for every token. Consider a model with 70B parameters: generating a single token requires 70 billion multiplications and additions. But think about the nature of queries: a question about Python programming activates the same parameters as a discussion of quantum physics.

This is fundamentally inefficient. The human brain does not work this way: when you solve a math problem, the neurons responsible for face recognition are not activated. Evolution optimized the brain for sparse activation: only relevant regions are activated. Dense Transformers go against this principle.

**Economic consequences in production systems** turn these limitations into a business problem. In an illustrative case, a service sending one billion requests a day of about 500 tokens each to a 70B model at $0.50 per million tokens spends about $250,000 a day on inference. Compute per token follows the active parameters, so cutting them from 70B to 15B without quality loss would cut that compute by about 80%.

### Evolution of Architectural Thinking

In response to these limitations, the research community pursued two fundamentally different paths:

**The first path: sparse computation (MoE):** If the entire model is not needed for every request, create multiple specialized "experts" and dynamically select the relevant ones. This idea is not new: the first MoE models appeared in 1991. But only in 2023-2024, with Mixtral, did MoE prove its viability in a widely used open model. By 2025 MoE had become the common design for open frontier models: DeepSeek V3 and R1 (671B total, 37B active), Llama 4 Scout and Maverick, and Qwen 3 235B all used it, while the labs behind closed models disclosed little about their architectures.

**The second path: alternative sequence processing (SSM):** If attention with quadratic complexity is the bottleneck, replace it with a mechanism that has linear complexity. State Space Models borrow ideas from control theory: instead of storing the entire history, compress it into a fixed-size state that updates with each new token. Mamba (December 2023) demonstrated that this approach can compete with Transformers.

**Hybrid architectures** represent a third path, an acknowledgment that different parts of the model have different requirements. Perhaps early layers should use SSM for efficient long-sequence processing, while later layers use attention for precise information retrieval? AI21 presented Jamba (March 2024) as the first hybrid of attention and Mamba layers built at the scale of production models.

### Why This Is Critical for Senior Engineers

Architecture selection is not an academic question. It determines:
- **Cost**: direct inference expenses
- **System capabilities**: what the system can and cannot do
- **Latency profile**: system responsiveness
- **Infrastructure complexity**: difficulty of deployment and scaling

A senior engineer or AI lead must understand "how attention works" and "why MoE could reduce costs by 60% for our use case, but would require reworking the infrastructure." This knowledge distinguishes "we use the GPT-4 API" from "we built a cost-effective system with the right architectural trade-offs."

---

## Mixture of Experts: Sparse Computation

### MoE Philosophy: Not All Knowledge Is Needed All the Time

Imagine a university where a student visits every department for every question: from mathematics to linguistics. Absurdly inefficient. It is far more sensible to direct a math question to the mathematics department and literary analysis to the philologists.

Mixture of Experts implements exactly this idea. Instead of a single monolithic feed-forward network in each Transformer layer, a set of specialized "experts" is used: separate neural networks. A routing network (router) decides which experts should process each token.

**Key insight:** when properly implemented, MoE allows increasing the number of model parameters (and, correspondingly, its capacity for storing knowledge) without a proportional increase in computational cost for inference. This breaks the traditional link of "more parameters = more compute."

### Historical Evolution: From Idea to Production

MoE is not a new idea. The concept appeared in 1991, long before the deep learning revolution. But only in recent years have three factors converged to make MoE practical:

**Hardware advances:** Modern GPUs with hundreds of gigabytes of memory can host all experts simultaneously. In 2015, a model with 8 experts of 7B parameters each was impossible on available hardware.

**Training techniques:** Training MoE models requires sophisticated load balancing between experts. Without auxiliary loss functions and capacity constraints, the model "collapses". All tokens are routed to one or two experts, negating the advantages of the architecture. Shazeer et al. introduced noisy top-k gating and an auxiliary balancing loss in 2017 ("Outrageously Large Neural Networks", ICLR 2017, arXiv 1701.06538), and GShard added per-expert capacity limits in 2020 (Lepikhin et al., arXiv 2006.16668).

**Inference infrastructure:** Efficient MoE deployment requires expert parallelism, placing different experts on different GPUs. This differs from standard tensor parallelism and requires all-to-all communication patterns. GShard built expert parallelism into training in 2020, DeepSpeed-MoE extended it to training and inference (Rajbhandari et al., ICML 2022, arXiv 2201.05596), and Megatron-LM added it later.

**Production validation:** Before Mixtral (December 2023), there was no widely available open-source MoE model demonstrating production-ready quality. Mixtral opened the door, and by 2025 MoE was the default for open frontier models. DeepSeek V3 (December 2024) showed that MoE with architectural innovations could match GPT-4o on many benchmarks, for a final training run its report priced at $5.576M at an assumed $2 per GPU-hour. Llama 4 (April 2025) demonstrated MoE with native multimodal early fusion and a 10M token context (Scout variant).

### MoE Architecture: How It Works

A classic MoE layer replaces the feed-forward network in the Transformer:

**Data flow:** Hidden states, then Router Gate, then Top-k Expert Selection, then Experts (E1...E8), then Weighted Sum, then Output

The router computes scores for each expert, then selects the top-k (typically k=1 or k=2) with the highest values. Only the outputs of the activated experts are computed and combined via weighted summation.

**Key point:** The remaining (8-k) experts are completely skipped: their parameters do not participate in computation. This is what enables sparse computation.

### Mixtral 8x7B: MoE in Production

Mixtral, released by Mistral AI in December 2023, became the first widely available MoE model to demonstrate the practical applicability of the architecture.

**Architectural characteristics:**

The name Mixtral 8x7B suggests eight 7B models, but only the FFN layers are replicated: the eight experts hold about 45B parameters together, and the shared attention and embedding layers about 1.6B. The total parameter count reaches approximately 47 billion. Thanks to the Top-2 routing mechanism, only 2 of 8 experts are activated for each token, meaning approximately 13B parameters (~28% of the total) are used per token.

**Results:** Mixtral achieves quality comparable to Llama 2 70B while using about a fifth of the compute per token at inference, 12.9B active parameters against 70B. The Mixtral paper reported these results on standard benchmarks (Jiang et al., arXiv 2401.04088).

**Critical trade-off: memory vs. computation:** Although inference is faster, all 47B parameters must be stored in GPU memory. This means deploying Mixtral requires more GPU memory than a 13B parameter model, despite comparable inference speed. In practice: ~94GB in bf16 or ~24GB with 4-bit quantization.

### DeepSeekMoE: Fine-Grained Experts

DeepSeek went further with a more granular approach: many small experts instead of 8 large ones, plus shared experts that every token uses. Each MoE layer of DeepSeek-V2 has 2 shared and 160 routed experts, with 6 routed experts active per token, so only 21B of its 236B parameters run for each token, and its report placed it among the strongest open models of its time (DeepSeek-AI, arXiv 2405.04434, 2024).

### The Load Balancing Problem

The key challenge in MoE is ensuring uniform expert utilization. Without special measures, a "winner-take-all" effect emerges: the router begins directing all tokens to a few "popular" experts, which:
- Negates the advantages of sparsity
- Leads to underutilization of the remaining experts
- Reduces overall model quality

**Solutions:**

1. **Auxiliary loss**: an additional loss component that penalizes uneven load distribution among experts. The average usage probability of each expert is computed, then the deviation from an ideal uniform distribution (1/num_experts) is measured. The loss increases with imbalance, forcing the model during training to distribute tokens more evenly.

2. **Capacity constraints**: hard limits on the number of tokens a single expert can process within one batch. Tokens beyond an expert's capacity skip that expert and pass to the next layer through the residual connection (Fedus, Zoph, and Shazeer, "Switch Transformers", arXiv 2101.03961). With top-2 routing, as in GShard, a token whose first expert is full can still be processed by its second.

3. **Random routing**: adding stochasticity to routing decisions. Instead of always selecting the top-k experts deterministically, sampling based on router probabilities is used. This prevents complete dominance of some experts over others.

### Expert Parallelism: Deployment Challenge

MoE deployment differs from dense models: instead of tensor parallelism (each GPU holds a portion of each layer), expert parallelism is used (each GPU holds entire experts). This requires an all-to-all communication pattern. Each GPU potentially sends data to every other GPU.

**Practical implications:** High-speed interconnect (NVLink/InfiniBand) is required, otherwise communication overhead will consume the benefits of sparse compute. Latency grows with the number of GPUs. In practice: MoE is efficient on single-server multi-GPU setups, but challenging on distributed clusters.

---

## State Space Models: Linear Complexity

### The Problem of Quadratic Attention Complexity

The self-attention mechanism computes relationships between all pairs of tokens: it multiplies the Query matrix by the transposed Key matrix, normalizes through softmax, and applies the result to the Value matrix. The resulting attention scores matrix has size (seq_len x seq_len). For a 100K token sequence, that is 10 billion elements, for just one attention head of one layer.

Memory is only part of the problem: even with Flash Attention, which optimizes memory access patterns, the computational complexity remains O(n²).

The context window became a competitive advantage. By 2026 frontier models from the major labs offered windows of about 1M tokens and Llama 4 Scout 10M, and long context had become a requirement for many enterprise use cases. But quadratic complexity makes this prohibitively expensive with classic attention.

**Attempts to solve through attention modifications** proceeded in parallel: Sparse Attention (process not all token pairs), Linear Attention (approximate softmax), Flash Attention (optimize memory access). Sparse attention with a fixed window and linear attention do change the complexity, to linear in sequence length (Katharopoulos et al., "Transformers are RNNs", ICML 2020, arXiv 2006.16236), and pay for it with weaker exact recall across the whole context. Flash Attention computes exact attention, so it cuts memory traffic and keeps the quadratic compute.

**SSM offers a radical solution:** abandon attention entirely. Instead of computing relationships between all token pairs, compress history into a fixed-size state and update it sequentially. This yields O(n) complexity, linear, not quadratic.

### SSM: Inspiration from Control Theory

State Space Models come from an entirely different field: control theory and signal processing.

**Classical SSM formulation:** The system has a hidden state x(t) that updates with each new input u(t) according to learnable parameters A, B, C, D. The output y(t) is computed from the current state.

**Key property:** The state x(t) compresses the entire input history into a fixed size, regardless of sequence length. Whether you have processed 100 tokens or 100K tokens, the state has the same size: 16 to 256 values per channel, which across a layer comes to tens of thousands of numbers (about 82,000 in Mamba-2.8B, with 5,120 channels of 16).

**Fundamental difference from Attention:** In the classic attention mechanism, memory grows linearly with sequence length: keys and values must be stored for all previous tokens. Processing 10K tokens requires storing 10K key-value vector pairs. In SSM, by contrast, memory is constant: regardless of whether 100 or 100K tokens have been processed, the state has a fixed size (for example 64 values per channel). When a new token is added, the state is updated in-place, compressing new information into the existing representation. This yields O(1) memory footprint instead of O(n).

### Mamba: Structured State Space Models

Mamba (December 2023) introduced a key innovation: selective state spaces:

**The vanilla SSM problem:** Parameters A, B, C, D are fixed for all inputs. This means the model cannot adaptively choose which information to retain in the state.

**Mamba's solution:** Make B, C, and Δ (discretization step) input-dependent:
- B(x), C(x): input-dependent projection
- Δ(x): controls how strongly the state is updated

### Why Selective State Spaces Are Critical

Understanding **why** input-dependent selection is so important requires a deeper look at the problem:

**The vanilla SSM (S4) problem:** In a classic SSM, parameters A, B, C are fixed. This means every token is "remembered" with equal strength. The model cannot "choose" what is important and what to ignore. Information accumulates linearly, without prioritization.

**Analogy:** Imagine reading a book but being forced to remember every word with equal intensity: both the articles "the" and the key terms. Building understanding is impossible. The human brain works through selective attention, we automatically filter out irrelevant information.

**How selection solves the problem:**

Mamba makes parameters B, C, and Δ (discretization step) input-dependent:
- **Δ(x)** controls "memory strength": a small value means ignoring the token, a large value means a strong state update
- **B(x)** determines "what to write", input-dependent projection highlights relevant features
- **C(x)** determines "what to read": adaptive retrieval from the compressed state

**Key insight:** A selective SSM can emulate attention-like behavior: "paying attention" to important tokens by retaining them in the state with higher weight, and ignoring noise. All while maintaining O(n) complexity instead of O(n²).

**Practical result:** Comparable quality with Transformers on many tasks with better performance on long sequences. This is not a theoretical possibility: Mamba models demonstrate this in practice.

### Mamba-2: Structured State Space Duality

Mamba-2 (May 2024) went further, discovering a deep connection between SSM and attention:

**Key theoretical result: State Space Duality (SSD):** The authors showed that selective SSM can be reformulated as a form of **structured masked attention**. SSM computations are mathematically equivalent to a specific form of attention with a structured mask.

**Why this matters:**

First, it provides **theoretical justification**: SSMs are not merely "similar" to attention; they are mathematically equivalent to a specific subclass. This explains why SSMs can achieve comparable quality.

Second, it enables **optimization**: the reformulation allows using GPU tensor cores optimized for matrix operations instead of sequential scans.

Third, it creates a **unified framework** for SSM and attention layers, simplifying hybrid architectures.

**Practical improvements in Mamba-2:**
- A core layer 2-8x faster than Mamba-1's selective scan in the authors' benchmarks, because the new formulation runs on matrix-multiply hardware (Dao and Gu, ICML 2024)
- Simplified architecture, fewer hyperparameters to tune
- State capacity increased from 16 to 64-256 dimensions, more "memory" for history
- Better scaling on multi-GPU setups

### RWKV-6: A Linear Attention Alternative

RWKV (Receptance Weighted Key Value) is another approach to linear complexity, developed by an active open-source community.

**RWKV philosophy:** Instead of a state space formulation, RWKV modifies the attention mechanism itself for linear complexity through **time-mixing** (processing temporal dependencies) and **channel-mixing** (processing feature dimensions).

**Key difference from Mamba:** RWKV is closer to an RNN with attention-like components, while Mamba stems from state space theory. Both achieve O(n) complexity and O(1) inference per token, but via different paths.

**RWKV-6 evolution:** Eagle (RWKV-5) replaced vector states with multi-headed matrix-valued states, and Finch (RWKV-6) made the decay and token shift data-dependent, an adaptive "forgetting" (Peng et al., "Eagle and Finch: RWKV with Matrix-Valued States and Dynamic Recurrence", COLM 2024, arXiv 2404.05892).

**When to choose RWKV:**
- Open-source project under the Apache 2.0 license: full transparency and control
- Active community development: rapid iterations
- Strong multilingual support, especially for Asian languages
- Focus on edge devices: well optimized for resource-constrained environments

**Trade-offs compared to Mamba:** RWKV has a more mature ecosystem due to its earlier start, but Mamba has stronger theoretical foundations and support from research institutions.

### When SSMs Outperform Transformers

**SSMs win:**
- Long sequences (>32K): a constant-size state vs. a KV cache that grows linearly with context
- Streaming applications: O(1) work per token vs. O(n) attention over a KV cache that grows with every token
- Edge deployment: smaller memory footprint
- Document summarization: efficient processing without precise retrieval

**Transformers win:**
- Precise in-context retrieval ("quote line 47")
- Complex multi-hop reasoning between distant parts of the context
- Few-shot learning: dynamic adaptation through examples in the prompt
- Mature tooling ecosystem, debugging, optimization, deployment

**Empirical reality:** On standard benchmarks, Mamba is roughly on par with a Transformer of the same size. On long context (>32K), Mamba outperforms Transformers in efficiency. On precise information retrieval, Transformers outperform Mamba. The choice depends on the distribution of your specific use cases.

---

## Hybrid Architectures: The Best of Both Worlds

### Why Hybrid Models?

Neither Transformers nor SSMs are universally superior. Hybrid architectures attempt to combine:
- SSM efficiency for long-sequence processing
- Attention precision for retrieval tasks

**Fundamental insight:** Different layers of a model serve different functions. Early layers process syntax and low-level patterns: the full attention matrix is not needed here. Later layers perform reasoning and retrieval: attention is critical here.

This leads to the idea of **layer-wise specialization:** use SSM for most layers (efficiency), but periodically insert attention layers for "global information synchronization."

**The design space is vast:** How many SSM layers per attention layer? What positions are optimal for attention? Static or dynamic routing? Each decision creates a unique trade-off profile.

**Why hybrids only now?** Because only in 2023-2024 did sufficiently mature SSMs (Mamba) and understanding of how to combine them with attention emerge. AI21 announced Jamba as the first production-grade model built on Mamba, meaning a hybrid at the scale of production LLMs, and it showed the approach could work at that scale.

### Jamba: SSM + Attention + MoE

AI21 Labs introduced Jamba (March 2024), a hybrid that combines all three approaches (Lieber et al., arXiv 2403.19887):

**Key characteristics:**
- Alternating Mamba and Attention layers (~7:1 ratio) + MoE in FFN
- 52B total parameters, only 12B active per token
- 256K token context with a smaller memory footprint than a pure Transformer
- Quality comparable to Mixtral 8x7B

**Why this matters:** Jamba showed that a hybrid could reach the quality of a Transformer in its size class, though the released base model had no instruction tuning or alignment. It paved the way for IBM's Bamba and Granite 4.0 and NVIDIA's Nemotron-H.

### Architectural Patterns of Hybrid Models

**Pattern 1: Layer alternation**: SSM layers for efficient processing, periodic attention layers for "global synchronization." For example: 7 SSM layers, then 1 attention layer, then 7 SSM, then 1 attention. Seven of every eight layers are SSM, so the KV cache is an eighth of a same-depth Transformer's, while the remaining attention layers keep their capabilities and still grow in cost with context.

**Pattern 2: Parallel branches**: SSM and Attention process the input in parallel, results are combined (weighted sum or gating). Delivers better quality but requires more compute. Both paths are active simultaneously.

**Pattern 3: Conditional routing**: dynamic selection of the SSM or Attention path based on input characteristics. The most complex approach, but potentially the most efficient: attention is used only when genuinely needed.

### Architecture Selection: A Practical Approach

**Simple starting rule:**
- Long context (>32K) dominates? Use SSM or Hybrid.
- Precise in-context retrieval is critical? Use Transformer.
- Inference cost is the primary concern? Use MoE.
- Need a balance of everything? Use Hybrid (if engineering capacity is available).

**Going deeper: task characteristics determine the choice**

Precise retrieval ("find and quote line 47 from the contract") requires attention: SSMs compress history and lose exact positions. But semantic summarization of a long document works well on SSMs at lower cost.

Streaming applications (real-time chat, live transcription) are a natural fit for SSMs: O(1) per token means constant latency regardless of history length. A Transformer with a KV cache recomputes nothing, but each new token attends over the whole cache, so the cost of every step grows with the length of the history.

High-throughput scenarios with short queries benefit from Transformers, batching is efficient, and quadratic complexity is not critical on short sequences.

**Infrastructure realities**

GPU memory < 24GB: Dense 7B with quantization: deployment simplicity matters more than architectural novelty.

GPU memory 80GB+: MoE (best quality/compute ratio) or large dense models become feasible.

Latency budget < 100ms TTFT: SSM: the absence of quadratic complexity provides predictably low latency.

**Team competency: an underestimated factor**

Team without ML experience? Dense Transformer via cloud API or standard inference servers. Massive ecosystem, minimal surprises.

ML engineers on the team? MoE or SSM can deliver significant gains in cost and performance with acceptable engineering overhead.

Research team? Experiment with hybrids: the potential gains are enormous, but deep understanding is required.

**Risk tolerance and production readiness**

Conservative organization, mission-critical application? Dense Transformer: proven technology, mature tooling, predictable behavior.

Startup optimizing costs, willing to experiment? SSM or MoE can provide a competitive advantage through efficiency.

Enterprise with diverse workloads, long-term investments? Hybrid architectures: more complex now, but potentially the best long-term choice.

---

## Practical Implications for the AI Lead

### Selecting a Model for a Project: A Systematic Approach

When choosing an architecture for a production system, consider not individual characteristics but their interactions:

**1. Use case characteristics determine the optimal architecture**

If your median context length is < 8K tokens, the quadratic complexity of attention is not critical. Dense Transformer provides the best quality and mature tooling. Long requests weigh more than their count suggests: if 80% of requests carry 4K tokens and 20% carry 40K, the long fifth holds 71% of the tokens before attention's quadratic term adds to its share.

**Illustrative case:** a legal document service whose median document is 3K tokens (summaries, contracts), with 15% court cases above 50K tokens. On a dense Transformer the long cases dominate the bill, and an architecture whose cost grows linearly with length attacks exactly that share. How much it saves depends on the length distribution and on whether the hybrid holds quality on the long documents, so measure both on a sample of your own traffic.

**2. Infrastructure constraints are often underestimated**

MoE models need specific infrastructure on top of the extra memory. If you have a fleet of GPU servers across different generations (A100 + V100), expert parallelism may be impractical: different memory capacities and interconnect bandwidths will create bottlenecks.

**Common trap:** "We have 4xA100 80GB, let's run Mixtral." Efficient MoE inference requires high-speed interconnect, because expert parallelism moves activations between GPUs on every layer. On servers without NVLink, communication can consume much of the theoretical throughput, so benchmark the actual topology before committing.

**3. Team expertise: an often-ignored factor**

Debugging MoE routing issues or SSM state corruption requires deep understanding of internals. If you do not have ML researchers on the team, experiments with the newest architectures can turn into months of debugging.

**Rule of thumb:** If your team is comfortable working with huggingface/transformers but has no experience modifying training loops, start with Dense or a well-supported MoE (Mixtral). Leave SSM and hybrids for teams with strong research backgrounds.

### Cost-Benefit Analysis: What Moves the Numbers

Published comparisons of these architectures measure one model pair on one workload, so the durable content is which quantities decide the outcome.

**MoE (Mixtral-style) in production:**
- Compute per token follows the active parameters, and memory follows the total. Mixtral 8x7B holds 46.7B parameters and uses 12.9B per token, so it needs about 3.6 times the memory its compute would suggest.
- The compute saving against a dense model of equal quality depends on which dense model counts as equal, a judgment made per benchmark and per task.
- Expert parallelism adds communication, so the interconnect decides how much of the theoretical throughput survives.
- **Optimal scenario:** High-throughput systems where compute is more expensive than memory

**When MoE pays off:** when request volume is high enough that the compute saved exceeds the cost of the extra memory and the more complex serving stack. Work out both from your own traffic before choosing.

**SSM (Mamba-style) in production:**
- Per-token cost stays flat as context grows, so the advantage over attention widens with sequence length. Gu and Dao reported 5 times the generation throughput of a Transformer of similar size, and Mamba-3B matched Transformers twice its size in their evaluations (2023).
- Precise recall of a detail far back in the context is weaker than with attention, which is why most production designs below are hybrids.
- Kernels, serving engines, and quantization support lag Transformer tooling.
- **Optimal scenario:** Document processing, streaming applications, edge deployment

**When SSM pays off:** when a large share of requests carries long context, or the latency of long generations dominates. Measure that share before choosing.

**Hybrid architectures:**
- A few attention layers mixed into an SSM stack recover precise recall at most of the SSM's efficiency, and the ratio of attention to SSM layers sets the balance.
- They are harder to train, serve, and debug than either pure form.
- Production track record: limited (Jamba was the first widely known example, and the hybrid models covered below came later)
- **Optimal scenario:** When neither Dense nor SSM fully satisfies requirements

**When hybrids are justified:** Enterprise scenarios with diverse workloads where neither quality nor efficiency can be sacrificed, and engineering resources exist for custom optimization.

### The Same Three Architectures, Illustrated

Percentages are easier to argue with than absolutes, so here is one representative model per family at 4K context. The parameter and memory rows are arithmetic from the published sizes. The 4K speed row is a rough illustration of the shape, with no single benchmark, GPU, or serving engine behind it, and the 32K row scales it by the extra bytes each decode step has to read.

| | Dense, Mistral 7B | MoE, Mixtral 8x7B | SSM, Mamba 2.8B |
|---|---|---|---|
| Active / total parameters | 7B / 7B | 13B / 47B | 2.8B / 2.8B |
| Memory, bf16 | ~14 GB | ~94 GB, or ~24 GB at 4-bit | ~6 GB |
| Throughput at 4K | ~150 tok/s | ~100 tok/s | ~200 tok/s |
| Throughput at 32K, batch 1 | ~120 tok/s: each step also reads ~4 GB of KV cache | ~90 tok/s: the same ~4 GB beside ~26 GB of active weights | ~200 tok/s: the state does not grow |

Two readings matter here. Mixtral carries 47B of weights and runs at the speed of a 13B model, which is the whole MoE bargain: total parameters buy quality, active parameters set the speed, and memory pays for the difference. And the last row shows where SSMs gain. At batch 1 a decode step is bound by memory bandwidth, and a Transformer's step reads the KV cache along with the weights, about 4 GB at 32K for both Transformer models here, so they slow by about a fifth and a tenth while Mamba's fixed-size state costs the same at any length. The gap widens under batching, where every request brings its own cache and fewer requests fit on a GPU.

Measure this yourself before believing any of it. Run a warm-up pass so CUDA kernel initialization does not land inside the first timing, call `torch.cuda.synchronize()` on both sides of the measurement since kernel launches are asynchronous and an unsynchronized timer measures the launch rather than the work, and test at the context length you actually serve. Benchmarks published at 2K context tell you nothing about a 32K workload.

### Architecture Trends Through 2025

**MoE became the common frontier architecture:** DeepSeek V3 and R1 (671B total, 37B active), Llama 4 Scout and Maverick, and Qwen 3 235B all used it, and Google described Gemini 2.5 as a sparse MoE; OpenAI did not disclose GPT-5's architecture. Above about 100B parameters, the cost of dense inference pushed open releases toward MoE.

**Llama 4 architecture (April 2025)** deserves special attention. Meta's Llama 4 introduced MoE with native multimodal early fusion: text and vision tokens share one backbone from the start of pre-training, where Llama 3.2 had attached vision through adapter layers. **Scout** (109B total, 17B active, 16 experts) achieves a 10M token context window through an interleaved attention pattern. **Maverick** (400B total, 17B active, 128 experts) was reported by Meta to beat GPT-4o and Gemini 2.0 Flash on a range of benchmarks, a launch marred by Meta's use of an unreleased experimental variant on the LMArena leaderboard. The MoE routing uses a shared expert (always active) plus routed experts, similar to DeepSeek's approach.

**SSMs found their niche but did not replace Transformers:** Mamba-2 (May 2024) established SSM-attention duality, with a core layer 2-8x faster than Mamba-1's. RWKV-6 added adaptive forgetting. Pure SSMs did not surpass Transformers on broad benchmarks. The practical outcome: SSMs excel at long context and edge deployment, but the main event is hybrid architectures.

**Hybrid architectures became the practical path:** Jamba proved the concept in early 2024. By 2025 hybrid designs were widespread: IBM's Bamba and Granite 4.0 and NVIDIA's Nemotron-H, after Google DeepMind's Griffin research model mixed gated linear recurrences with local attention in 2024 (De et al., arXiv 2402.19427). The typical pattern is SSM layers for efficiency with periodic attention layers for retrieval precision.

**Hardware co-evolved with these designs:** NVIDIA's Hopper and Blackwell generations added FP8 and then FP4 tensor-core formats that low-precision training and inference rely on. FP8 mixed-precision training, which the DeepSeek-V3 report validated at the scale of a 671B model, doubles peak tensor-core throughput over BF16 on Hopper GPUs.

---

## Key Takeaways

**Architectural evolution:** We are living through a fundamental shift. Dense Transformers dominated in 2017-2023, but their limitations (quadratic complexity, inefficient parameter utilization) have become a bottleneck. MoE and SSM attack these problems from different angles.

**Trade-offs are inevitable:** MoE provides more capacity with less compute but requires more memory. SSMs deliver linear complexity but handle precise information retrieval less well. Hybrids balance these factors but are harder to deploy. There is no universally best choice.

**Business impact:** Architectural decisions determine technical characteristics and the economics of the entire system. The right choice can cut cost on the workload it fits or enable use cases such as 256K-token contexts, and the size of the saving is a property of your traffic.

**The senior engineer's responsibility:** Understanding these trade-offs distinguishes experienced engineering from simply "using an API." You need to know "how Mamba works" and "why Mamba could save $200K per month for our use case, but would require 3 months of infrastructure work."

**Tooling gap:** New architectures have less mature tooling. Be prepared for additional engineering investment, or accept the conservative choice (Dense Transformer) with full awareness of the missed opportunities.
