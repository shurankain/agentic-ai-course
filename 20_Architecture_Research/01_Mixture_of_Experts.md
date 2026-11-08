# Mixture of Experts: Scaling Through Sparsity

## The Problem of Scaling Dense Models

Scaling laws demonstrated a direct relationship: more parameters equals better quality. However, dense models, where every parameter participates in every computation, hit a fundamental limitation: compute grows linearly with the number of parameters.

GPT-3 with 175B parameters requires approximately 350 GFLOP for every token it processes (about 2 FLOPs per parameter). Dense models kept growing, to 405B parameters in Llama 3.1, and closed labs stopped publishing parameter counts, so the compute bill of a dense frontier model grew with every generation.

Mixture of Experts offers a way out: increase the number of parameters without a proportional increase in compute. Instead of using all parameters for every token, MoE activates only a small subset: specialized "experts."

Mixtral 8x7B demonstrates the power of this approach: the model has 47B parameters but uses only approximately 13B per token: equivalent to a 13B dense model in compute. Meanwhile, quality is comparable to LLaMA 2 70B. A 5x compute savings while maintaining quality.

## MoE Architecture

### Core Concept

MoE replaces a single large FFN block in a transformer with N specialized FFN blocks (experts) plus a router that decides which experts to use for each token.

A standard Transformer uses the sequence: Input, then Attention, then FFN, then Output. An MoE Transformer transforms this into: Input, then Attention, then Router, then selected Experts, then Combine, then Output.

**Router** (gating network): a small neural network, typically a single linear layer, that takes an input token and produces a probability distribution over experts. The gating function G(x) computes the softmax of the product of learnable weights and the input vector, creating a probability distribution over all experts.

**Top-K routing:** Instead of a weighted combination of all experts, only the K experts with the highest probabilities are used. The final output is a weighted sum of the selected experts' outputs, where weights are determined by routing probabilities.

### Switch Transformer: Minimalism Works

In 2021, Google introduced the Switch Transformer with a radical simplification: K=1, meaning each token is routed to only one expert.

Why this works: maximum sparsity at K=1 means compute does not grow with the number of experts, routing simplicity eliminates the need to combine outputs, and experts are forced to become narrow specialists.

Switch Transformer achieved a 7x speedup compared to T5-Base at equivalent quality, scaling to 1.6T parameters. The choice of expert is discrete, yet the router trains by ordinary backpropagation: the layer multiplies the chosen expert's output by the router's softmax probability for that expert, and the gradient reaches the router through that gate value (Fedus et al., arXiv 2101.03961).

### GShard: Load Balancing

Auxiliary load balancing losses predate GShard. The sparsely gated MoE layer of Shazeer et al. (arXiv 1701.06538, 2017) used two of them, one penalizing uneven totals of gate values across experts and one penalizing uneven token counts. Google's GShard (Lepikhin et al., arXiv 2006.16668, 2020) scaled MoE past 600B parameters with a capacity limit for each expert and a single auxiliary loss: the fraction of tokens routed to each expert times that expert's mean gate value, averaged over the experts. The Switch Transformer kept that product and scaled the sum by the number of experts, so the loss under uniform routing stays the same whatever the expert count: N multiplied by the sum, over experts, of the fraction of tokens routed to the expert times the average routing probability for that expert, all multiplied by a coefficient alpha. Fedus et al. swept alpha from 0.1 to 0.00001 and used 0.01, which balanced load quickly without interfering with the training loss (arXiv 2101.03961).

Without balancing, the router tends to "collapse", routing all tokens to a few experts while ignoring the rest. This wastes MoE advantages (unused experts), creates a bottleneck (overloaded experts), and degrades quality (less specialization).

**MoE Routing Health Metrics:**

Expert Utilization Rate shows the fraction of tokens routed to each expert. The ideal value is approximately 1/N for all experts, where N is the number of experts.

Routing Entropy measures distribution uniformity as the negative sum of products of probabilities and their logarithms. Maximum entropy log(N) is achieved with uniform distribution. A ratio H/log(N) close to 1 indicates good balancing.

Expert Collapse Detection identifies collapse when a single expert receives more than 50% of tokens or when active experts number fewer than half the total.

Router Confidence: the average value of the maximum probability after softmax. High confidence means clear selection, low confidence may indicate underfitting.

**Token Dropping Under Overload:**

With Top-K routing and a capacity factor, the maximum tokens per expert is defined: capacity equals c multiplied by K multiplied by batch_size multiplied by seq_len divided by N, where c is the capacity factor and K the number of experts each token is routed to. If the number of tokens exceeds capacity, excess tokens are dropped. At c = 1.0 drops happen frequently, the standard c = 1.25 provides a 25% buffer, and at c = 2.0 drops are rare but require twice the memory.

### Mixtral: The Open-Weight Reference (December 2023)

Mixtral 8x7B (December 2023) from Mistral AI became the reference point for open-weight MoE models:

Architecture: 8 experts per MoE layer, Top-2 routing (each token is routed to 2 experts), 32 transformer layers each with an MoE FFN, 47B total params but only approximately 13B active params.

Technical decisions: Top-2 instead of Top-1 provides more capacity and less risk of information loss, and expert parallelism places each expert on a separate GPU or group of GPUs. Attention is dense across the full 32K-token context. Mistral 7B, whose architecture Mixtral otherwise follows, had used sliding window attention with a 4,096-token window, and Mixtral dropped it (Jiang et al., arXiv 2401.04088, Section 2).

Results: in Mistral's evaluation, Mixtral 8x7B matched or beat Llama 2 70B across the benchmarks reported while using about 13B active parameters per token, roughly a fifth of Llama 2 70B's per-token compute (Jiang et al., arXiv 2401.04088).

### DeepSeek V3 (December 2024)

DeepSeek V3 changed what a frontier-class training run was believed to cost. Its report placed the model close to GPT-4o on its own evaluation setup at a reported training cost far below what closed labs were thought to spend, and the comparison below shows what that claim covered and what it left out.

Specifications: 671B total parameters, 37B activated per token, 2.788M H800 GPU-hours for the full training run, which the report priced at $5.576M at an assumed $2 per GPU-hour while excluding earlier research and ablation runs, 14.8T training tokens, 128K context length. The weights were released under DeepSeek's own model license, with the code under MIT, and the DeepSeek-V3-0324 update moved the weights to MIT in March 2025.

**Architectural Innovations:**

**Multi-Head Latent Attention (MLA):** Standard Multi-Head Attention requires storing K and V for each head: KV cache for 128K context x 70B model amounts to hundreds of GB of memory. MLA compresses KV representation through a learned projection into a latent space of much smaller dimensionality. Result: The size of the cut depends on the baseline. Per token and layer, DeepSeek V3 caches a 512-dimensional latent plus a 64-dimensional positional key, 576 numbers where standard multi-head attention over its 128 heads of 128 dimensions would cache 32,768, about 57 times more. Against the lab's earlier dense 67B model, the DeepSeek-V2 report that introduced MLA measured a KV cache 93.3% smaller, roughly 15x (DeepSeek-AI, arXiv 2405.04434). The cache still grows linearly with context, at a far lower cost per token, and that is what makes inference on 128K context practical.

**Multi-Token Prediction (MTP):** During training, the model predicts the token after next as well as the next one. DeepSeek V3 does this with one sequential MTP module that keeps the full causal chain (prediction depth D = 1), where Gloeckle et al. had predicted several future tokens in parallel through independent output heads. At inference the module can be dropped, or reused to draft a token that the main model then verifies, as in speculative decoding. Result: in the DeepSeek-V3 report, the second predicted token was accepted 85% to 90% of the time, which raised decoding speed to 1.8 times the tokens per second of standard decoding.

**FP8 Mixed Precision Training:** The DeepSeek-V3 report claimed the first validation of FP8 mixed-precision training on a model this large, and it kept FP8 to the matrix multiplications of the linear layers, in the forward pass and in both backward passes. The embedding module, the output head, the MoE gating, the normalization operators, and attention stayed in BF16 or FP32, and master weights and gradients stayed in FP32. To fit FP8's narrow range, activations were scaled in tiles of 1 x 128 elements and weights in blocks of 128 x 128, each with its own scale computed on the fly, and partial sums were promoted to FP32 every 128 elements. Running those multiplications in FP8 can in theory double their speed over BF16, and in validation runs at two smaller scales trained for about 1 trillion tokens, the loss stayed within 0.25% of a BF16 baseline (DeepSeek-AI, arXiv 2412.19437, Section 3.3).

**Auxiliary-loss-free Load Balancing:** The traditional approach uses an auxiliary loss added to the main loss. The problem is that the balance loss can conflict with the main loss, degrading quality. DeepSeek V3 relies mainly on an expert bias term instead: each expert's bias is added to its routing score when the top experts are selected, and after every training step the bias of an overloaded expert drops by a fixed step while that of an underloaded expert rises by it. The bias is not learned by gradient, and the gate values that weight the expert outputs still come from the unbiased scores. Advantage: balance is achieved without a loss term pulling against the main objective. The report kept a complementary sequence-wise balance loss with a very small weight (alpha = 0.0001) to prevent extreme imbalance within a single sequence.

**Comparison with Competitors:**

DeepSeek's technical report compared DeepSeek V3 with the leading chat models of its time on one evaluation setup (arXiv 2412.19437, Table 6). The MMLU scores were close, and the difference was cost: DeepSeek reported $5.576M for the final training run, 2.788M H800 GPU-hours at an assumed $2 per hour, excluding earlier research and ablation runs. OpenAI and Anthropic did not disclose the architecture, size, or training cost of their models.

| Model | Total / active parameters | Context | MMLU, as reported by DeepSeek |
|---|---|---|---|
| GPT-4o | Not disclosed | 128K | 87.2 |
| Claude 3.5 Sonnet | Not disclosed | 200K | 88.3 |
| Llama 3.1 405B Instruct | 405B / 405B (dense) | 128K | 88.6 |
| DeepSeek V3 | 671B / 37B | 128K | 88.5 |

**Practical Implications:**

Inference efficiency: 37B active parameters cost about as much compute per token as a 37B dense model, while MMLU quality matched the 405B dense model.

Memory requirements: BF16 approximately 1.3TB, FP8 (the precision DeepSeek released the weights in) or INT8 approximately 670GB, INT4 approximately 340GB. Requires multi-GPU setup, but MLA reduces KV cache overhead.

Democratization: open weights, under MIT from March 2025, and a low reported final-run cost let companies fine-tune on their own data and gave researchers an open baseline close to the closed models of its time.

Training at scale: the reported cost covered the final run alone, priced at an assumed rental rate, and left out the research and ablation runs before it, so it is a floor for what building a model like this costs. What the run did establish is that FP8 mixed-precision training held up at 671B parameters.

## Router Architectures

### Linear Router

The simplest router is a single linear layer applying TopK to the Softmax of a linear projection of the input. Advantages: minimal overhead, simplicity. Disadvantages: limited expressiveness.

### Expert Choice Routing

Instead of "the token chooses the expert," Expert Choice inverts this: "the expert chooses tokens." Algorithm: The router computes scores for all token-expert pairs, each expert selects the top-K tokens with the highest scores, guaranteeing uniform load.

Formalization: a score matrix is computed as the product of tokens and transposed router weights; expert i processes the tokens with the highest scores in column i.

Advantages: perfect load balancing by design, no need for auxiliary loss, each expert processes exactly a fixed number of tokens.

Disadvantages: a token may not reach any expert (addressed via residual connection), requires global coordination (harder to parallelize).

### Soft MoE

Soft MoE (2023) from Google proposes a fully differentiable approach: the output is the sum over all experts of the product of Softmax slot scores and the expert output from a weighted combination of input tokens.

Idea: Instead of hard routing, each expert receives a weighted combination of input tokens. This allows gradients to flow to all experts.

Trade-off: every expert is active, but each processes only a fixed number of slots, so cost follows the total slot count, whatever the number of experts. Puigcerver et al. reported Soft MoE-B/16 matching or beating ViT-H/14 trained on a similar budget at a tenth of its inference FLOPs ("From Sparse to Soft Mixtures of Experts", ICLR 2024, arXiv 2308.00951). The price of the soft assignment is causality: each slot mixes all tokens of the sequence, which makes Soft MoE hard to use in autoregressive decoders.

### Learned vs Fixed Routing

Hash routing: Deterministic routing based on a hash function of the token. No learnable parameters, perfect balance, but no adaptivity.

Random routing: Random expert selection. Surprisingly performs acceptably: experts specialize on "random slices" of data.

Cluster routing: Tokens are grouped (k-means on embeddings), each cluster is routed to its own expert. Precomputed, not trained end-to-end.

## Capacity Factor and Overflow Handling

With a fixed batch size and Top-K routing, the number of tokens for each expert varies. One expert may receive 100 tokens, another, 10.

The capacity factor defines the maximum tokens per expert: tokens in batch multiplied by K divided by the number of experts multiplied by C, where C is the capacity factor (typically 1.25-2.0). At C = 1.0, each expert has room for exactly its share under perfectly balanced routing, so any imbalance overflows. At C = 2.0, there is double buffer with less overflow but twice the memory.

**Handling Overflow:**

Drop tokens: Discard "excess" tokens. Simple but loses information.

Residual connection: Add the original input directly to the output. Dropped tokens pass through the residual.

Auxiliary experts: A "catch-all" expert for overflow tokens.

Dynamic batching: Redistribute tokens across micro-batches for balance.

Capacity constraints create non-determinism: the same input can produce different output depending on batch composition. This complicates reproducibility, debugging, and evaluation (batch composition must be controlled).

## Expert Parallelism

### Tensor vs Expert Parallelism

Tensor parallelism: A single expert is split across GPUs. AllReduce after each expert.

Expert parallelism: Each expert resides entirely on its own GPU. AllToAll for routing.

For MoE with a large number of experts, EP is generally more efficient: less communication (AllToAll vs AllReduce operations), linear scaling with the number of experts, and simpler implementation.

### AllToAll Communication

AllToAll is a collective operation where each process sends data to every other process. Before the operation, each GPU holds tokens routed to all experts (routed locally). After the operation, each GPU receives all tokens for its assigned expert from all other GPUs.

Communication cost: AllToAll time is defined as (N-1) multiplied by data volume divided by bandwidth, where N is the number of GPUs.

### Hierarchical MoE

For very large numbers of experts (over 64), a hierarchical structure with two levels is used: the Group Router selects a group of experts, the Expert Router selects a specific expert within the group.

Advantages: fewer routing scores per token (the group scores plus the experts of one group, at best about 2 x sqrt(N) instead of N for a flat router over N experts), the possibility of locality-aware routing where groups are placed on the same node, and hierarchical specialization where a group specializes in a broad area (e.g., "math") while experts within it specialize in narrow sub-areas (e.g., "algebra").

## Sparse vs Dense: Trade-offs

### When MoE Wins

Large inference budget: If you can afford a large model but compute is limited, MoE provides more parameters for the same FLOP.

Diverse tasks: a model that must cover many tasks and domains gets more parameters per FLOP, though the routing analyses below found little expert specialization by domain.

Scaling: MoE scales to trillions of parameters more efficiently than dense.

### When Dense Is Better

Small models: Routing overhead and potential balance issues are not justified for models under 10B.

Homogeneous data: If all data is similar, expert specialization does not help.

Strict latency: Additional AllToAll communication increases latency.

Memory-constrained inference: MoE requires loading all experts, even if only a fraction is active.

### Qualitative Differences

Dense models: Smoother representations, better transfer between tasks, easier to interpret.

MoE models: Modular representations, potentially better on out-of-distribution data, harder to debug (which expert is responsible?).

## Analysis of Expert Specialization

Research reveals interesting specialization patterns:

Syntactic specialization: Some experts specialize in nouns, verbs, punctuation, and numbers.

Domain specialization: weak in the published analyses. Mixtral's authors found expert assignment nearly the same for ArXiv papers, biology abstracts, and philosophy texts, and routing that followed syntax instead, such as Python's "self" and code indentation going to the same experts (Jiang et al., arXiv 2401.04088, Section 5).

Positional specialization: Sentence beginnings, sentence endings, and the middle of long contexts.

### Analysis Methods

Expert activation patterns: For each token, activated experts are recorded, then the data is grouped by token types to identify patterns, which token types are routed to which experts.

Expert probing: Linear classifiers are trained on hidden states within each expert to verify what information they store, for example whether an expert can determine part of speech or sentiment.

Ablation studies: An expert is completely disabled, then the model's quality drop is measured on tasks to understand what that expert is responsible for.

### Practical Observations

Not all experts are equally useful: balancing narrows the spread of load across experts without removing it, so measure per-expert utilization on your own model before pruning or quantizing any of them.

Specialization emerges: Experts specialize even without explicit supervision.

Redundancy: Several experts may learn similar functions (potential for pruning).

## MoE at the Frontier (2025)

By 2025 MoE had become the common architecture for the largest models whose design was disclosed: DeepSeek V3 and R1, Llama 4, the largest Qwen 3 model, and, by Google's description, Gemini 2.5. OpenAI's open-weight gpt-oss models (August 2025) were MoE as well, and the architectures of other closed frontier models were not published.

### DeepSeek R1: MoE + Reasoning via GRPO

DeepSeek R1 (January 2025) combined the MoE architecture of DeepSeek V3 (671B total, 37B active) with GRPO (Group Relative Policy Optimization) to create a reasoning model that competes with OpenAI o1.

**Key insight:** MoE provides the capacity (671B parameters of knowledge), while GRPO-based reinforcement learning provides the reasoning capability. Pure RL describes R1-Zero, below. R1 itself began with a small cold-start SFT set before RL and then added rejection-sampling SFT and a second RL stage (DeepSeek-AI, arXiv 2501.12948). R1 showed that an MoE model can reason at the frontier level.

**R1-Zero:** Applying GRPO to the base MoE model without SFT on reasoning traces led to spontaneous emergence of chain-of-thought reasoning. The MoE architecture's large parameter count (knowledge capacity) combined with RL incentives produced reasoning without explicit teaching.

**Distillation:** R1's reasoning was distilled into smaller models (1.5B to 70B), showing that MoE-trained reasoning transfers effectively to dense architectures.

### Llama 4: MoE with Native Multimodal Fusion

Meta's Llama 4 (April 2025) advanced MoE architecture:

**Scout** (109B total, 17B active): 16 experts per MoE layer. Achieves a 10M token context window through an interleaved attention pattern that alternates between local and global attention. Uses a shared expert (always active for base capabilities) plus routed experts.

**Maverick** (400B total, 17B active): 128 experts per MoE layer. Meta compared it with GPT-4o and Gemini 2.0 Flash on general benchmarks at release.

**Native multimodal early fusion:** text and vision tokens share one backbone from the start of pre-training, where Llama 3.2 had attached vision through adapter layers. The MoE routing operates over the combined tokens, so the same experts can specialize in visual or textual patterns.

### Other Notable MoE Models

**DBRX** (Databricks, 2024): 132B total, 36B active, 16 experts. It targeted enterprise use cases with strong instruction following.

**Qwen 3 235B** (Alibaba, 2025): 235B total MoE variant alongside dense models. Hybrid thinking mode: can dynamically switch between fast (no thinking) and reasoning (extended thinking) modes. Uses a GRPO-inspired training approach for reasoning.

**Gemini 2.5 Pro** (Google, 2025): Google published few architectural details, describing it as a sparse MoE with native multimodal processing and a context of 1M+ tokens.

### MoE Design Patterns in 2025

The disclosed frontier designs of 2025 shared three patterns, though not uniformly:

**Shared + routed experts:** DeepSeek V3 and Llama 4 use one or more "shared" experts that are always active (providing base capabilities) alongside routed experts. This guards against information loss from routing failures. Qwen 3 went the other way: its MoE models dropped the shared experts of Qwen2.5-MoE and route each token to 8 of 128 experts (Qwen Team, "Qwen3 Technical Report", arXiv 2505.09388).

**Fine-grained experts:** The trend is toward more, smaller experts (DeepSeek V3: 256 experts, Llama 4 Maverick: 128) rather than fewer, larger experts (Mixtral: 8). Finer granularity enables more specialized routing.

**Auxiliary-loss-free balancing:** DeepSeek V3's expert bias terms avoid the conflict between a balance loss and the main optimization objective. Not every design followed: Qwen 3 kept an auxiliary balancing loss, computed over the whole global batch to leave experts room to specialize.

## Connections to Other Course Topics

Distributed Training (Module 16, Distributed Training Basics): Expert parallelism is a specific type of model parallelism. AllToAll communication requires optimization just like AllReduce.

Scaling Laws (see Module 01, Scaling Laws): MoE changes scaling laws: parameters vs compute become decoupled. "Chinchilla optimal" for MoE is different.

Inference (Module 17, Inference Cost Optimization): MoE inference requires loading all experts (memory), AllToAll for distributed inference, and specific KV cache management.

Quantization (Module 17, Inference Cost Optimization): Unused experts can be quantized more aggressively, active ones more carefully.

## Key Takeaways

MoE decouples parameters and compute. More parameters does not mean proportionally more computation: only active experts consume compute.

The router is a critical component. Routing quality determines MoE efficiency. Poor routing equals wasted parameters.

Load balancing is essential. Without a balancing mechanism, experts collapse: either an auxiliary balance loss or the auxiliary-loss-free bias adjustment introduced with DeepSeek V3.

Capacity factor is a trade-off. More capacity equals less overflow but more memory. Typical choice: 1.25-2.0.

Expert parallelism scales efficiently. Each expert on its own GPU, AllToAll for routing. Linear scaling with the number of experts.

Specialization is emergent and mostly syntactic. Experts specialize on token types and syntax without explicit supervision, while specialization by topic or domain was weak in Mixtral's routing analysis.

The right K depends on expert size. With a few large experts, K=1 is the cheapest and K=2 adds a safety margin. Fine-grained designs split each expert into smaller ones and activate proportionally more of them at the same compute (Dai et al., DeepSeekMoE, arXiv 2401.06066): DeepSeek V3 routed each token to 8 of 256 routed experts, and Qwen 3 to 8 of 128.

By 2025 most frontier models whose architecture was disclosed were MoE (DeepSeek V3 and R1, Llama 4, Qwen 3 235B, and, by Google's description, Gemini 2.5), so the design question moved from whether to use MoE to which MoE design to use.

MoE is not for every scenario. Small models (<10B), homogeneous data, strict latency: dense may be better.

Memory footprint remains high. All experts must reside in memory, even if only a small fraction is active. This limits inference on edge devices.

MoE + reasoning is a powerful combination. DeepSeek R1 showed that MoE's large parameter count (knowledge capacity) combined with GRPO-style RL training produces strong reasoning models.

Common design patterns by 2025: fine-grained expert counts (DeepSeek V3, Llama 4 Maverick, Qwen 3), shared plus routed experts (DeepSeek V3 and Llama 4, not Qwen 3), bias-based balancing (DeepSeek V3), and native multimodal fusion (Llama 4).
