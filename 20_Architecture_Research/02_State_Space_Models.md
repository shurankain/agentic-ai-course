# State Space Models: Beyond Quadratic Complexity

## The Fundamental Problem of the Transformer

Attention is a brilliant mechanism, but with a costly secret: each token must "look" at all previous tokens. This creates quadratic complexity O(n^2) with respect to sequence length.

For short contexts this is not a problem. But for long documents, video, and genomic data, quadratic scaling becomes a killer. Doubling the context increases compute by 4x. A context of 1M tokens requires an attention matrix of 10^12 elements, terabytes of memory.

State Space Models offer a radically different approach: linear complexity O(n) through recurrent hidden state updates. Mamba, a modern SSM, achieves quality comparable to Transformer on many tasks at linear cost.

But this is not a free lunch. The SSM trade-off: efficiency at the cost of certain capabilities. Understanding when to use SSM versus Transformer is critical knowledge for architectural design.

## State Space Models Intuition

SSMs originated in control theory of the 1960s, long before deep learning. The idea is simple: a system is described by a hidden state h(t) that evolves over time under the influence of input x(t).

A continuous-time SSM is described by two equations: the time derivative of the hidden state equals Ah(t) plus Bx(t), the output y(t) equals Ch(t) plus Dx(t). Here h(t) is the hidden state of dimension N, x(t) is the input signal, y(t) is the output, and A, B, C, D are system parameters.

To work with sequences we discretize over time: h_k equals A_bar times h_{k-1} plus B_bar times x_k, y_k equals C times h_k plus D times x_k, where A_bar, B_bar are discretized versions (methods: Zero-Order Hold, Bilinear transform).

### Why is this faster than attention?

Recurrent computation: To obtain y_n you only need h_{n-1} and x_n, O(N) operations regardless of history length.

Convolutional computation: When A, B, and C are the same at every step, which makes the SSM linear time-invariant, it can be equivalently represented as a convolution where the output is the convolution of the input with a kernel K defined by the sequence CB, CAB, CA^2B, and so on. The convolution is computed via FFT in O(n log n), subquadratic.

Dual nature: A time-invariant SSM can be used recurrently for inference (linear time, constant memory) or convolutionally for training (parallel across the sequence). S4 and the structured SSMs before Mamba worked this way, training in parallel like a Transformer and generating like an RNN. Mamba's input-dependent parameters break the time invariance and with it the convolution, so Mamba trains with a parallel scan instead (see Performance optimization below).

### What is lost compared to attention?

In-context retrieval: Attention can directly "copy" information from any position in the context. An SSM must "memorize" it in the compressed state h.

Random access: Attention accesses any position in O(1). An SSM requires traversing the entire sequence.

Position-specific patterns: Attention easily learns "if X is at position 3, then...". An SSM processes everything through uniform dynamics.

## SSM Evolution: From S4 to Mamba

### S4: Structured State Spaces

S4 (2021) from Stanford was the first SSM competing with Transformer on long sequences.

The HiPPO problem: How to initialize the matrix A so the system "remembers" history? Random initialization does not work, gradients vanish or explode.

HiPPO (High-order Polynomial Projection Operator): A special structure for matrix A based on Legendre polynomials. Elements are defined by a formula depending on indices n and k: minus the square root of (2n+1)(2k+1) for n greater than k, minus (n+1) on the diagonal, and zero for n less than k. This special structure forces h(t) to approximate the Legendre polynomial coefficients of the history, optimal compression.

Normal plus low-rank structure: A diagonal A would make the kernel cheap to compute, but the HiPPO matrix cannot be diagonalized stably, because its eigenvector matrix has entries that grow exponentially with the state size N. S4 instead writes A as a normal matrix minus a rank-1 term, which a unitary change of basis turns into a diagonal matrix plus a low-rank correction. It computes the kernel K in the frequency domain, evaluating its generating function at the roots of unity with the Woodbury identity and a Cauchy kernel, and recovers K with an inverse FFT, at close to linear cost in N plus the sequence length. The recurrent update stays the discretized one above, with A_bar from the bilinear transform, at O(N) per step (Gu, Goel, and Re, ICLR 2022, arXiv 2111.00396). Purely diagonal state matrices came a few months later: with a suitable initialization they matched S4 on Long Range Arena and speech classification (Gupta, Gu, and Berant, arXiv 2203.14343, and S4D, Gu et al., arXiv 2206.11893), and Mamba uses a diagonal A.

S4 results (2021): state-of-the-art on Long Range Arena at publication (sequences up to 16K), and close to Transformers on language modeling at linear complexity.

### Mamba: Selective State Spaces

Mamba (2023) was a breakthrough in SSM, the first to compete with Transformer on language modeling.

The key innovation is the Selection Mechanism: Unlike standard SSMs where parameters A, B, C are fixed for all tokens, Mamba makes parameters B, C, and Delta (discretization step size) input-dependent.

For each input token the model dynamically computes these parameters via linear projections: Delta(x) equals softplus of a linear projection of the input (determines the discretization step size), B(x) is a linear projection of the input (controls projection of the input into state space), C(x) is a linear projection of the input (controls the output projection).

This allows the model to selectively decide what to remember: a large Delta value forces the system to forget the previous state more aggressively and pay more attention to the current token, while a small Delta preserves history and reduces the influence of the current input.

Mamba Block architecture: The input token passes through two parallel processing branches. The first branch expands dimensionality via a linear projection, then applies a 1D convolution for local context, after which data is fed into the selective SSM module. The second branch also expands dimensionality via a separate linear projection and is a gating mechanism. Outputs from both branches are multiplied element-wise. This allows the model to selectively pass information. A final linear projection returns the dimensionality to the original size, and the result is added to the input via a residual connection.

Complexity comparison: Transformer has O(n^2) for training and inference, O(n x d) memory for KV cache. Mamba has O(n) for training, O(1) per token for inference, and a recurrent state of d_inner x d_state numbers per layer that stays constant as the sequence grows. With d_state = 16 per channel and d_inner twice the model width, a layer of Mamba-2.8B (width 2,560) carries about 82,000 state values (Gu and Dao, 2023).

Why this matters: Consider the task "The capital of France is [answer]". The model must "notice" that France is being discussed, "recall" that the capital is Paris, and "ignore" irrelevant information in between. Fixed parameters cannot adapt what to memorize. Input-dependent parameters allow selectively increasing Delta for important tokens (stronger influence on state) and decreasing Delta for background tokens (almost no state change).

The Selective Scan algorithm: At each step it computes input-dependent parameters via linear projections and softplus, then discretizes the continuous parameters (A_bar as the exponential of the product of delta and diagonal A, B_bar as the product of delta and B), and then performs a recurrent hidden state update (h is multiplied by A_bar plus B_bar times the current input). The final output is the dot product of C and the updated state h.

Performance optimization: Input-dependent parameters rule out the convolution, and a naive recurrence runs one step at a time while writing the expanded state, batch x length x channels x N values, to GPU memory. Mamba combines three classical techniques. A work-efficient parallel scan computes the linear recurrence in parallel across the sequence. Kernel fusion loads the parameters into fast on-chip SRAM, performs the discretization and the scan there, and writes only the outputs back to high-bandwidth memory. Recomputation rebuilds the intermediate states in the backward pass instead of storing them, and with all three the fused layer has the same memory requirements as an optimized Transformer implementation with FlashAttention (Gu and Dao, arXiv 2312.00752, Section 3.3).

Result: Mamba-3B outperformed Transformers of its size and matched Transformers twice its size in pretraining and downstream evaluation, with 5 times the generation throughput of a similar-size Transformer (Gu and Dao, 2023).

### H3: Hungry Hungry Hippos

H3 (2023) simplified S4 and added two mechanisms to improve language modeling.

Shift SSM: Instead of complex HiPPO, a simple shift operator where h_k equals shift of h_{k-1} plus x_k. This creates a "sliding window" memory.

Input-dependent gating: The output is modulated by the input: y_k equals h_k times gate of x_k.

H3 limitation: Parameters are fixed and do not depend on the input. This limits expressiveness.

## Linear Attention: An Alternative Path

Quadratic complexity of attention is due to softmax: the standard formula Attention(Q, K, V) equals softmax of QK transposed divided by the square root of d times V. You cannot compute softmax of QK transposed times V without the full QK transposed. But you can remove softmax.

Linear Attention: Replace the exponential of the product of q and k with the product of phi(q) transposed and phi(k) for some feature map phi. Linear Attention(Q, K, V) equals phi(Q) times phi(K) transposed times V.

Computational trick: Normally the product QK transposed times V has complexity O(n^2 d). The linear product Q times K transposed times V has complexity O(n d^2) if you first compute S equals K transposed times V. When d is much less than n (typically d=64, n=4096), linear attention is faster.

Feature Maps: ReLU where phi(x) equals ReLU(x) (problem: loss of negative values), ELU + 1 where phi(x) equals ELU(x) plus 1 (guarantees positivity), Random Fourier Features where phi(x) equals exponential of x transposed omega divided by square root of m (approximates the softmax kernel), Polynomial where phi(x) equals (1, x, x^2,...) Taylor expansion of softmax.

Problems with Linear Attention: No normalization (Softmax normalizes weights to sum to 1, Linear attention can produce very large or small values), worse quality (on language modeling linear attention lags behind softmax by several perplexity points), limited rank (phi(Q) times phi(K) transposed times V has rank less than or equal to the dimension of phi, while softmax attention is full-rank).

### RetNet: Retention Networks

RetNet (2023) from Microsoft combines ideas. Retention(Q, K, V) equals the product of Q times K transposed element-wise multiplied by D times V, where D is a causal decay matrix with elements D_{nm} equal to gamma raised to the power of n minus m times the indicator that n is greater than or equal to m.

Three modes: Parallel for training like attention, Recurrent for inference like RNN, Chunkwise hybrid for long sequences.

RetNet achieves quality close to Transformer at linear inference complexity.

## Hybrid Architectures

Research shows that SSMs underperform Transformer on tasks requiring precise retrieval from context, complex reasoning with many variables, and in-context learning of new patterns. Hybrid architectures combine SSM and attention, getting the best of both.

### Jamba: SSM + Attention

AI21 released Jamba in March 2024 and announced it as the first production-grade model built on Mamba, meaning a hybrid at the scale of production LLMs. The released base model had no instruction tuning or alignment.

Architectural features: Jamba stacks four blocks of eight layers, and each block holds one attention layer and seven Mamba layers, a 1:7 ratio of attention to Mamba that AI21's ablations found the most compute-efficient among the best-performing variants. Every layer ends in an MLP, and in every other layer that MLP is a mixture of experts with 16 experts and the top 2 active per token, which gives the model 52B parameters in total and 12B active per token (Lieber et al., arXiv 2403.19887).

How the components combine: Mamba layers efficiently process "background" information and long sequences with linear complexity, Attention layers focus on critical data points (entities, relationships) where precise retrieval is required, MoE modules add model capacity without proportional increase in computational cost since only a subset of experts is activated.

Results: a 256K-token context, quality comparable to Mixtral 8x7B on standard benchmarks with a similar count of active parameters, 12B against Mixtral's 12.9B, and about three times Mixtral's throughput on long contexts, since the Mamba layers keep no KV cache (Lieber et al., arXiv 2403.19887).

### StripedHyena

A hybrid variation from Together AI: Alternating Hyena (SSM-like) and attention layers, Smaller attention windows (local context), SSM for global context.

### Practical Considerations

When to add attention: Early layers (low-level patterns), every N layers (regularly), late layers (high-level reasoning).

Attention window size: Full attention (maximum quality, maximum cost), Sliding window (trade-off), Sparse patterns (task-specific).

### Nemotron 3.5 Lightning: hybrid shipping as a product

NVIDIA released **Nemotron 3.5 Lightning** on August 11, 2026, and it is worth studying because it combines three ideas this course covers separately. It is a 30B mixture of experts with **3B active parameters per token**, interleaving **Mamba-2 layers, MoE layers, and ordinary attention layers**. So the sparsity of MoE, the linear-time sequence handling of an SSM, and the precise retrieval of attention appear in one stack, aimed at long-running agent execution loops.

The design target explains the mix. An agent loop is long, repetitive, and latency-sensitive, which suits Mamba-2 and sparse activation, while occasional precise lookup into the context still needs attention. NVIDIA reports output speed up to 4x models of comparable size, and on one internal benchmark completing 10,000 tasks about 30% faster than a 35B competitor at similar accuracy. Those are vendor and partner evaluations, so repeat them at a fixed quality threshold with your own prompt and harness before believing the ratio transfers.

**Read the context claim carefully, because it is a property of the deployment rather than the weights.** The 1M-token context is validated on GB200, B200, and 8xH100 topologies. On a single H100 80GB, NVIDIA specifies 256K. A context length quoted without the hardware and serving recipe that produced it tells you almost nothing about what you will get.

The license is OpenMDW 1.1, which permits commercial use on terms that differ from Apache 2.0. Check them rather than assuming, since open-weight licensing diverged sharply during 2026.

## When SSM vs Transformer

### SSM Excels

Very long context (over 100K): Genomics (millions of base pairs), audio/video (hours of material), documents (entire books).

Streaming inference: Constant memory independent of history, real-time processing.

Compute-constrained deployment: Edge devices, high-throughput serving.

### Transformer Excels

In-context learning: Few-shot tasks, novel pattern recognition.

Precise retrieval: Question answering with explicit copying, code completion with exact references.

Complex reasoning: Math word problems, multi-hop reasoning.

### Empirical guidelines

Long document summarization: SSM/Hybrid. Code generation: Transformer. Conversational AI: Hybrid. DNA sequence modeling: SSM. Mathematical reasoning: Transformer. Audio transcription: SSM. In-context learning: Transformer. Real-time inference: SSM.

## Beyond Mamba: The Broader Landscape of Efficient Architectures

### xLSTM: Extended Long Short-Term Memory

xLSTM (2024), from Sepp Hochreiter's group (Hochreiter and Schmidhuber introduced the LSTM in 1997), revisits recurrent architectures with modern techniques.

**sLSTM (scalar LSTM):** Introduces exponential gating: the input gate uses an exponential function, the forget gate either a sigmoid or an exponential, and a normalizer state plus a stabilizer state keep the values from overflowing (Beck et al., arXiv 2405.04517). This lets the cell revise its storage decisions. A new memory mixing mechanism allows separate memory cells to interact.

**mLSTM (matrix LSTM):** Replaces the scalar memory cell with a d x d matrix, which holds far more state than a vector of d values. The update rule resembles a form of linear attention: C_t = f_t * C_{t-1} + i_t * v_t * k_t^T. This creates a connection between LSTMs and linear attention models.

**Results:** xLSTM-7B is competitive with Mamba-7B and Transformer-7B on language modeling benchmarks. The matrix memory provides better retrieval capabilities than standard SSMs while maintaining linear complexity.

### Griffin and Hawk: Google's Hybrid Models

Google DeepMind introduced Griffin and Hawk (2024) as hybrid architectures that combine recurrent layers with local attention.

**Hawk** uses a simple recurrent layer (real-gated linear recurrence): a simplified SSM without the structured state space formulation. Each layer processes tokens with O(1) cost per token.

**Griffin** adds local attention windows (typically 1024 tokens) to the recurrent backbone. This addresses the retrieval weakness of pure recurrent models while keeping the overall complexity sub-quadratic.

**Key finding:** Griffin matched Transformer quality on language modeling benchmarks at sizes up to 14B parameters while being more efficient on long sequences, and Griffin 7B and 14B matched Llama-2 after training on over six times fewer tokens (De et al., arXiv 2402.19427). Exact retrieval was the exception. Evaluated as pre-trained models without fine-tuning, Hawk and Griffin did worse than Transformers on copying and exact-retrieval tasks, and Griffin solved a phonebook lookup only while the phonebook fit inside its 1,024-token local attention window. Beyond that length its accuracy fell.

### RWKV-6: Evolution and Community

RWKV-6 (2024) brought significant improvements over RWKV-5:

**Data-dependent decay:** The "forgetting" mechanism adapts based on input content, similar to Mamba's selective mechanism. Important information is retained longer, irrelevant information decays faster.

**Eagle and Finch:** One paper introduced both, as successive versions. Eagle is RWKV-5, which replaced RWKV-4's vector-valued state with multi-headed matrix-valued states whose rows each decay at their own learned rate, so different parts of the state keep information for different lengths of time. Finch is RWKV-6, which made those decay rates and the token shift depend on the input (Peng et al., arXiv 2404.05892).

**Community:** RWKV is developed as an open-source project. The Eagle and Finch paper introduced a multilingual training corpus of 1.12 trillion tokens alongside the models (Peng et al., arXiv 2404.05892), and RWKV-7 "Goose" followed in March 2025 (Peng et al., arXiv 2503.14456).

### The Case for Hybrids

By 2025 the evidence favored **hybrid architectures over pure SSMs** as the practical way to use state space layers.

**Evidence:** No pure SSM had matched Transformer quality on broad benchmarks at scale, while hybrids reported parity at lower inference cost. NVIDIA reported that its Nemotron-H models matched or beat similarly sized open Transformers such as Qwen-2.5 and Llama-3.1 on its benchmarks while running up to 3 times faster at inference (arXiv 2504.03624, 2025). AI21 reported about 3 times the long-context throughput of Mixtral 8x7B for Jamba (March 2024), and IBM reported over 70% less memory for long inputs and concurrent batches with Granite 4.0's hybrid models (October 2025). These are the developers' own figures, measured on the benchmarks they chose.

**Why pure SSMs fall short:** The fundamental limitation is fixed state size. No matter how sophisticated the selection mechanism, compressing an arbitrarily long history into a fixed-size state inevitably loses information. Periodic attention layers act as "checkpoints" that preserve critical information.

**The practical pattern:** SSM/recurrent layers handle the bulk of processing (efficient, linear complexity), while attention layers (inserted every 4-8 SSM layers) handle precise retrieval and complex reasoning. This ratio can be tuned per use case, more attention for retrieval-heavy tasks, more SSM for streaming/long-context.

## Current Limitations of SSM

Limitation 1 Fixed state size: The state h has a fixed size. The entire history is compressed into d_inner x N numbers per layer. For a sufficiently long history, any compression loses information. The Attention alternative: KV cache grows with context but preserves everything.

Limitation 2 Training stability: SSMs are more sensitive to learning rate (require smaller LR), initialization (HiPPO or special initialization is mandatory), and precision (BF16 is sometimes problematic).

Limitation 3 Hardware efficiency: Despite theoretical linearity, in practice selective scan poorly uses tensor cores, is memory bandwidth limited (not compute), and requires custom CUDA kernels. Mamba-2 recast the selective SSM through structured state space duality so that most of its work runs on matrix multiplication units, and its core layer ran 2 to 8 times faster than Mamba's (Dao and Gu, ICML 2024, arXiv 2405.21060).

Limitation 4 Ecosystem: Transformer has optimized libraries (FlashAttention and others), proven training recipes, and extensive community experience. SSM still lags behind in tooling and established practices.

## Connection to Other Course Topics

Flash Attention (Module 15, Flash Attention): IO-aware memory access optimization. Mamba uses analogous principles for selective scan.

Long Context Inference (Module 17, Long Context Inference): SSM is an alternative to RoPE scaling and sliding window for long context. Trade-off: SSMs are linear but lose precise retrieval.

Distributed Training (Module 16, Distributed Training Basics): SSMs carry no attention matrix, so data and tensor parallelism shard them as they would an MLP-heavy model. Sequence parallelism is harder than it looks, because each shard needs the recurrent state at the end of the shard before it.

Scaling Laws (Module 01, Scaling Laws): SSMs have different scaling properties. Compute scales linearly with context. This enables exploration of regimes inaccessible to Transformer.

## Key Takeaways

Quadratic complexity of attention is a fundamental limitation. For long sequences, alternatives are needed.

SSMs offer linear complexity through recurrent state updates. Training runs in parallel, as a convolution for time-invariant SSMs such as S4 and as a parallel scan for Mamba, and inference is sequential like an RNN.

Mamba made SSMs competitive thanks to input-dependent parameters (selectivity). The model "chooses" what to remember.

Linear attention is another path. It removes softmax, replacing it with feature maps. Simpler, but often lower quality.

The landscape has broadened beyond Mamba. xLSTM revives recurrent architectures with exponential gating, Griffin/Hawk combine simple recurrence with local attention, RWKV-6 adds adaptive forgetting. Each offers a different efficiency-quality trade-off.

Hybrids are the practical path forward. Pure SSMs have not replaced Transformers on broad benchmarks. But hybrids (Jamba, Griffin, Nemotron-H, Granite 4.0) deliver Transformer-competitive quality with better efficiency on long sequences.

SSM is not a universal replacement. In-context learning, precise retrieval, complex reasoning: Transformer attention is still needed, which is why hybrids insert periodic attention layers.

Hardware efficiency is improving. Mamba-2's SSD formulation runs most of the work as matrix multiplications. Custom CUDA kernels are maturing. But the Transformer ecosystem (Flash Attention, etc.) still has a significant lead.

The choice depends on the task. Long context streaming: SSM/Hybrid. Few-shot reasoning: Transformer. General purpose: Hybrid with tunable SSM/Attention ratio.

State size is the fundamental trade-off. Fixed memory vs growing KV cache. Compression vs exact storage. Periodic attention layers in hybrids mitigate this limitation.
