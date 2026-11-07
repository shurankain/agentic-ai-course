# vLLM: Modern Inference Engine

## Origins and Release Cadence

vLLM (UC Berkeley, 2023) solved the problem of inefficient memory usage through PagedAttention: an algorithm inspired by OS virtual memory. The vLLM paper reports 2-4x the throughput of FasterTransformer and Orca at the same latency, with larger gains for longer sequences, larger models, and more complex decoding (Kwon et al., SOSP 2023, arXiv 2309.06180). In 2025 the project replaced its engine core with a rewrite, V1, which became the default and retired the original. vLLM ships a release every few weeks, and a minor release can change behavior: in August 2026, release 0.24 stopped setting `CUDA_VISIBLE_DEVICES` internally, so deployments that relied on it bound GPUs differently after upgrading, with no error to flag it. Pin exact versions, read each changelog before upgrading, and test the upgrade on a staging deployment.

Advantages:
- Memory efficiency through fragmentation elimination
- High throughput thanks to continuous batching
- Simple API, HuggingFace compatibility
- OpenAI-compatible server
- Active development

## PagedAttention

**The fragmentation problem:**

The traditional approach allocates contiguous memory for the maximum sequence length. Internal fragmentation: 2 GB allocated, 0.5 GB used: 1.5 GB wasted. External fragmentation: after requests complete, memory is fragmented, a new large request cannot find contiguous space.

Before paged attention, serving systems lost 60% to 80% of their KV-cache memory to this kind of waste: of 32 GB set aside for the cache, only about 6.5 to 12 GB held token states (profiling in the vLLM paper, under Results below).

**Solution through paging:**

An idea from 1960s OS design: divide memory into small fixed pages. The KV-cache is divided into blocks (typically 16 tokens). Each request receives a block table, where blocks can be scattered across memory: contiguity is not required.

During prefill, the system allocates the required number of blocks from the pool. During decode, a new token is appended to the last block. When a block fills up, a new one is allocated. When a request completes, all blocks are returned to the pool.

The attention kernel is modified: it uses the block table to locate K and V values, reads data from different blocks, and performs computations. This is transparent to the model.

**Results:**

Internal fragmentation is virtually eliminated: losses only in the last block (~15 tokens). External fragmentation is eliminated. All blocks are the same size. In the vLLM paper's profiling, earlier systems used only 20.4% to 38.2% of KV-cache memory for actual token states, while vLLM's waste was near zero, and the reclaimed memory is what allows larger batches (Kwon et al., SOSP 2023).

## Continuous Batching

**The static batching problem:**

The system collects N requests, processes them as a batch, and waits for the longest one to finish. Short requests receive padding. The GPU computes useless padding. New requests wait for the batch to complete.

**Solution:**

Requests are added to and leave the batch on every iteration. When a request finishes, it is immediately released and a new one is added from the queue. The batch is always filled with active requests. No padding from dead requests.

Algorithm at each iteration: identify completed requests (EOS or max length), return their blocks to the pool, estimate available memory, add new requests from the queue, execute a decode step for all active requests.

**Throughput advantage:**

Static batching is limited by the maximum length in the batch. Continuous batching constantly processes new requests. The gain grows with the variance of response lengths and with load. With uniform lengths and a light queue there is little to recover.

**Scheduling:**

The scheduler balances memory management (whether there are enough blocks, whether to apply preemption), fairness (preventing starvation), and batching efficiency (grouping similar requests).

Chunked prefill splits long prompts into parts to reduce processing time variance.

**Disaggregated prefill/decode:** Prefill (processing the prompt) and decode (generating tokens) have different compute characteristics: prefill is compute-bound (parallel processing of many tokens), while decode is memory-bandwidth-bound (sequential token generation). Disaggregated serving separates them onto different GPU pools, each sized for its workload. Prefill GPUs maximize throughput with large batch sizes; decode GPUs maximize memory efficiency with continuous batching. Communication between pools transfers KV-cache state. Module 17, Inference Architecture covers when the split pays and what the published studies measured.

## Tensor Parallelism

**When it is needed:**

LLaMA-70B requires ~140 GB for weights alone in FP16. The H100 has 80 GB, not enough. Solution: distribute the model across multiple GPUs within a server via tensor parallelism.

**Implementation:**

The --tensor-parallel-size parameter specifies the number of GPUs. Attention layers are split by heads: 64 heads across 4 GPUs = 16 heads per GPU. FFN layers are split by intermediate dimension. Communication via AllReduce after each layer. NVLink provides 600-1800 GB/s bandwidth (NVLink 4.0: 900, 5.0: 1800 GB/s on Blackwell).

Pipeline parallelism splits the model by layers for even larger models or multi-node setups. These can be combined: tensor-parallel-size 4 + pipeline-parallel-size 2 for 8 GPUs.

## Prefix Caching

**The problem:**

A chatbot uses the same system prompt for all users. RAG includes the same context for similar questions. Few-shot prompts repeat examples. Without caching, every request triggers a full prefill.

**Automatic prefix caching:**

The V1 engine turns automatic prefix caching on by default, and a launch setting turns it off. vLLM hashes each full block of the prefix and looks the hashes up in the cache. Cache hit: reuses KV blocks, computes only the unique part. Cache miss: performs prefill, saves blocks with the hash.

An illustrative case: if prefilling a chatbot's 1000-token system prompt takes 100 ms and the unique part of a request 2 ms, a cache hit cuts prefill from 102 ms to 2 ms, about 50x faster for that step. Cached blocks are physically shared through PagedAttention: all requests reference the same blocks.

## Practical Deployment

**Basic launch:**
The engine runs as an OpenAI-compatible HTTP server, started with a model name and a port.

**Production configuration:**
- Tensor parallelism: how many GPUs one copy of the model is split across
- Weight data type: BF16 on H100-class GPUs
- Maximum context length the server accepts
- GPU memory fraction the engine may claim, usually 0.85 to 0.90 in production
- Prefix caching, on by default in the V1 engine
- Request logging, which recent releases leave off unless it is enabled

The memory fraction sets how much memory is left for KV-cache after the weights. The maximum context length drives allocation planning: a smaller value allows more requests. Flag names for these settings change between releases, so take them from the documentation of the version you run.

## vLLM V1 Engine Architecture

vLLM has undergone a major internal rewrite with the V1 engine, designed to support the expanding requirements of modern LLM serving.

### Multi-Modal Serving

vLLM V1 natively supports multi-modal models, serving models that accept images, audio, and video alongside text:
- **Image inputs** are preprocessed, tokenized (via the model's vision encoder), and managed alongside text tokens in the KV-cache
- **Variable-length visual tokens**: different images produce different numbers of visual tokens, requiring dynamic memory management (PagedAttention handles this naturally)
- Supported models span the major open vision-language families; the project's model list gives the current set
- The OpenAI-compatible API accepts image URLs or base64-encoded images in the messages format

### LoRA Serving

Production systems often need to serve multiple fine-tuned variants of the same base model. vLLM supports **multi-LoRA serving**, loading and serving multiple LoRA adapters simultaneously on a single base model:
- The base model weights are loaded once and shared across all requests
- LoRA adapter weights (typically 0.1-1% of base model size) are loaded per-adapter
- Request-level routing: each request specifies which LoRA adapter to use
- **Adapter memory:** vLLM holds as many adapters on the GPU as one batch may use, sized by the maximum adapter rank, and keeps more in CPU memory to load on demand. S-LoRA (Sheng et al., MLSys 2024, arXiv 2311.03285), a separate research system, went further and paged the KV cache and adapter weights through one shared memory pool
- This enables serving hundreds of fine-tuned models on a single GPU cluster without deploying separate instances for each

### Structured Output (Guided Decoding)

vLLM V1 supports guided decoding to constrain model output to valid formats:
- **JSON schema enforcement**: output conforms to a specified JSON schema
- **Regex constraints**: output matches a specified regular expression
- **Grammar-based**: output follows a formal grammar (e.g., for SQL, code)
- Implementation uses token-level masking: at each step, only tokens consistent with the constraint are allowed

### Performance Improvements

The V1 engine brings significant architectural improvements:
- **Torch.compile integration**: automatic kernel fusion and optimization for supported models
- **Improved scheduling**: better handling of mixed prefill/decode batches
- **Reduced overhead**: lower Python-level overhead for high-throughput serving
- **Speculative decoding integration**: native support for draft-model-based speculative decoding to reduce latency

## Alternatives

**SGLang (LMSYS):**
RadixAttention keeps cached prefixes in a radix tree and matches them at token granularity, where vLLM's hash-based cache matches whole KV blocks. Python DSL for constrained generation.

**TensorRT-LLM (NVIDIA):**
Deep kernel optimization for NVIDIA GPUs. It once required compiling each model into a TensorRT engine; it moved to a PyTorch backend in 2025 and loads Hugging Face checkpoints directly (Module 17, Model Quantization).

**llama.cpp:**
Edge and local deployments. GGUF quantization for extreme compression. Simple setup, low requirements. Popular for local AI.

**Choosing:** decide by the features the workload needs, meaning prefix-cache behavior, structured output, quantized formats, disaggregated prefill and decode, speculative decoding, and hardware support, and check each engine against them; Module 17, SGLang and Alternatives lists them. Local and edge deployments decide by platform first: llama.cpp, or MLX on Apple Silicon.

## Key Takeaways

PagedAttention solves memory fragmentation through the OS virtual memory concept. The vLLM paper measured 2-4x the throughput of earlier systems at the same latency.

Continuous batching eliminates GPU idle time through dynamic batch management at the iteration level. Its gain grows with response-length variance and load.

Prefix caching eliminates redundant computations. The prefill speedup grows with the shared fraction of the prompt.

Tensor parallelism makes large models accessible through transparent distribution across GPUs.

Production-ready out of the box with an OpenAI-compatible API.

vLLM V1 extends capabilities: multi-modal serving (images, audio, video), multi-LoRA serving (hundreds of fine-tuned variants on shared base), disaggregated prefill/decode, structured output enforcement, and speculative decoding integration.

Disaggregated prefill and decode puts the two phases on separately sized GPU pools, which removes the contention that degrades both when they share hardware. Published studies (DistServe, Splitwise) show large gains under strict latency targets at scale, and a small deployment with short prompts gains little and pays for moving the KV cache.
