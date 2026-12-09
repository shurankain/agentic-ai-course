# LLM Providers and Working with APIs

In the early 2010s cloud computing looked the way the LLM market looks now: a handful of large vendors, each with its own API, pricing scheme, and service guarantees, and a steady stream of new offerings. Choosing among them meant weighing quality, cost, latency, reliability, and compliance, and building so that a better offer could be adopted without a rewrite. The same discipline applies to language models, with one difference: models are replaced far faster than cloud services ever were.

This lesson teaches what stays true as models change: how the market is organized, what differs between providers, how reasoning models change the API, how cost is structured, how to choose a model for a task, and how to build for reliability. It deliberately contains no model catalog and no price list. A catalog written today is out of date within weeks, and a model given an outdated price list applies it with confidence. Current models, prices, and limits live on the providers' own pages; the habit to build is reading them there and recording the date.

---

## How the Market Is Organized

Four kinds of supplier sell access to language models:
- **Closed-weight labs** train frontier models and sell them through their own APIs and consumer products. OpenAI, Anthropic, Google, and xAI are the examples that held through 2026.
- **Open-weight publishers** release model weights that anyone can download, host, and fine-tune, under licenses that range from MIT and Apache 2.0 to custom terms. DeepSeek, Alibaba's Qwen team, Moonshot AI, Z.ai, Mistral AI, NVIDIA, and Meta's Llama line are examples from 2025 and 2026.
- **Cloud platforms** resell models from several vendors under one contract, with enterprise terms, regional hosting, and integration with the rest of the cloud: Amazon Bedrock, Microsoft Azure, and Google Vertex AI.
- **Inference providers and routers** host open-weight models, or route requests across vendors, behind one API, usually an OpenAI-compatible one.

**Tiers.** Every major lab sells at least three tiers: a frontier tier for the hardest work, a balanced tier, and a high-volume tier for classification, extraction, and routing. The spread between them is wide. In October 2026 the frontier tiers of OpenAI and Anthropic cost five times their balanced tiers and a hundred times their high-volume tiers: $10/$50, $2/$10, and $0.10/$0.50 per 1M input and output tokens at both. The tier decides what a call costs more than the vendor does, so the first question for any task is which tier it needs.

**Release cadence and lifecycle.** Each lab ships new versions every few months and retires old ones on a published schedule, usually announced months ahead. A retirement breaks every caller of the model, including callers of its short alias: when OpenAI shut down o4-mini on October 23, 2026, about 18 months after its April 2025 release, the dated snapshot and the plain `o4-mini` name stopped working together. A system pins a dated model identifier in configuration, watches the provider's deprecation page, and treats each model change as a release with its own evaluation (Module 13, Deployment Strategies).

**Availability is also a policy question.** Models can disappear for reasons unrelated to uptime or contract. Under a US export-control directive, Anthropic disabled Claude Fable 5 for all customers from June 12 to July 1, 2026, because it could not separate the users the directive covered from everyone else in real time. Several 2026 frontier releases, OpenAI's GPT-5.6 among them, shipped only after a government pre-release review. A design that depends on one model from one provider needs a fallback that has been tested (see "Reliability Strategies" below).

**Where current facts live.** Each provider publishes a models overview, a pricing page, a deprecation schedule, and a changelog. Independent groups such as Artificial Analysis measure quality, speed, and cost per task across providers, and their measurements often disagree with vendor tables. Read both, note the date, and keep prices and model identifiers in configuration, where a change is one edit.

---

## What Differs Between Providers

The differences that shape an architecture outlast any one model. Compare providers on these dimensions, and check each against the documentation for the exact model you plan to use.

| Dimension | What to check | Why it matters |
|---|---|---|
| Tiers and reasoning control | Which tiers exist; effort levels; whether reasoning can be reduced or turned off | Sets the cost and latency of every call |
| Context window | The advertised limit, quality at the lengths you need, and price thresholds for long prompts | Long-context strategies can change cost class partway through a session (Module 01, Context Windows) |
| Modalities | Image, audio, video, and document input; image and audio output | Decides whether a pipeline needs one model or several |
| Tool use and structured output | Parallel calls, forced tool choice, schema-constrained output, and which JSON Schema features are supported | Determines how much validation and retry logic an agent needs |
| Caching | Automatic or explicit; discount on reads; premium on writes; minimum prefix; time to live | Decides what a long system prompt costs |
| Batch processing | Discount and completion window | Cuts the cost of offline workloads |
| Rate limits | Requests and tokens per minute, and how limits grow with spend | Caps throughput and shapes queueing |
| Data handling | Retention defaults, training use, regional hosting, zero-retention options | Compliance (Module 14, Data Protection) |
| Lifecycle | Notice period before retirement; alias behavior | Maintenance cost |
| Availability | Regions, cloud resellers, policy restrictions | Fallback planning |

Many providers and local servers also accept requests in OpenAI's chat format. That makes a first migration cheap, and it hides the differences in the table until they matter. Use the compatible format to try a model quickly, and check the dimensions above before relying on it.

---

## Reasoning Models: How They Change the API

### What Are Reasoning Models?

Reasoning models produce **thinking tokens**, an internal chain of reasoning, before the visible answer. The approach entered APIs with OpenAI's o1 in September 2024 and spread through o3, DeepSeek-R1, Claude's extended thinking, and Gemini's thinking modes. It improves performance on math, science, multi-step planning, and code, at the price of more tokens and more latency. By 2026 reasoning had become a mode of most frontier models, adjusted with an effort setting, instead of a separate model line.

### How the API Differs

**Thinking tokens:**
- Usually hidden or summarized for the user, and billed as output tokens
- On hard queries they can make up most of the output
- Controlled by an effort level or a token budget, depending on the provider and the model generation. Anthropic, for example, moved from a token budget to an effort setting, and from Claude Opus 4.7 (April 2026) its API rejected the old budget parameter

**Sampling parameters:**
- Reasoning models ignore or reject sampling controls. OpenAI's o-series models ran at a fixed temperature, and from Claude Opus 4.7 (April 2026) a non-default `temperature`, `top_p`, or `top_k` returned a 400 error. Leave these parameters out of requests to reasoning models and steer behavior through instructions and the effort setting. Module 01, Generation Parameters explains what the parameters do on models that still accept them.
- Temperature 0 never guaranteed identical outputs, so tests that relied on it need another way to handle variation.

**Other differences:**
- System instructions may use a different role, such as "developer" messages
- Streaming can differ: thinking may not stream at all, or may stream in summarized form
- Some providers bind thinking blocks to the model and conversation that produced them, so replaying them elsewhere fails

**Cost structure:**
- Thinking tokens are billed at the output rate
- A question that a standard call answers in 100 output tokens can take several thousand thinking tokens on a reasoning model; the ratio varies with model, effort, and task
- The effort setting trades quality for cost and latency

### When to Use Reasoning Models

**Use reasoning for:** complex math and logic, multi-step planning, scientific analysis, hard coding problems, and tasks where accuracy matters more than speed.

**Use low or no reasoning for:** simple Q&A, classification, extraction, real-time chat, and high-volume work where cost and latency matter.

**Route between them.** Send each request to the cheapest setting that handles it and escalate the rest. The saving depends on two numbers: the share of traffic the cheap path handles, and the price ratio between the paths. In an illustrative case where 80% of requests can go to a tier that costs a twentieth of the expensive one, total cost falls to 0.8 x 1/20 + 0.2 = 0.24 of the all-expensive cost, a 76% saving. If only 30% of requests qualify, the saving is about 29%. Measure the share on real traffic, and count the cost of misrouted requests that fail and retry (Module 03, Resource Optimization).

---

## Open-Weight Models

Open-weight models publish their weights, which lets anyone host, inspect, quantize, and fine-tune them. "Open weights" is narrower than "open source": most releases include neither the training data nor the full training code. Licenses differ too. Some releases use MIT or Apache 2.0, while others carry custom terms that restrict commercial use, user counts, or regions, so the license decides whether a model is a candidate before its benchmarks do. A few publishers go further and release training data and recipes with the weights, as NVIDIA did with its Nemotron 3 models in 2026.

**The quality gap closed in 2026.** By the summer of 2026 DeepSeek V4 Pro scored about 96.4% on SWE-bench Verified, within about a point of the closed leaders, and Kimi K3 about 93.4%, both on Vals AI's leaderboard, which ran every model in one harness, and on a benchmark that had saturated by then (Module 11, Metrics and Benchmarks). Treating open weights as a budget option several points behind the frontier stopped matching the evidence.

**Constraints that benchmarks do not show:**
- Serving capacity. In July 2026 Moonshot paused new subscriptions for Kimi K3 days after release because demand outran its compute. Self-hosting removes that limit and adds the cost of the hardware.
- License terms, as above.
- Policy. In 2026 open-weight releases became a policy fight: the US administration accused Moonshot of distilling Anthropic's Fable model to train Kimi K3, and the Treasury threatened sanctions against Chinese AI firms. Whether a model stays downloadable and usable is a risk to weigh (Module 18, Enterprise AI Adoption).

**Methods that came from open labs.** Several techniques now common across the industry were published with open-weight releases:
- Mixture of Experts at frontier scale: DeepSeek V3 activated 37B of its 671B parameters per token (Module 20, Mixture of Experts)
- Multi-head Latent Attention, a low-rank compression of the KV cache that the DeepSeek-V2 report put at a 93.3% reduction against the lab's earlier 67B model
- Multi-token prediction, which DeepSeek-V3 also used for speculative decoding at about 1.8 times the generation speed
- FP8 training at frontier scale, with a reported $5.6M for DeepSeek-V3's final training run; the figure assumes a rental price for GPU hours and excludes research, ablations, and earlier runs
- Reasoning from reinforcement learning: DeepSeek-R1-Zero showed reasoning behavior emerging from RL with GRPO, without supervised reasoning traces (Module 10, RLHF and Its Alternatives)
- Thinking and non-thinking modes switchable within one model (Qwen 3)

### Choosing an Open-Weight Model

| Criterion | Question to answer |
|---|---|
| License | Does it allow your use, your user count, and your regions? |
| Size | Total and active parameters, and the memory they need at your precision (see "Local Models") |
| Context | The length you need, and the KV-cache memory it costs at that length |
| Modality | Does it accept the inputs you need? |
| Serving support | Does your inference engine support the architecture, and do quantized builds exist? |
| Provenance | Who publishes it, how it was trained, and what policy risk comes with it |
| Fit | How does it score on your own evaluation set? This criterion decides the matter |

### Interview Questions: Open-Weight Models

1. **What design choices separate Mixture-of-Experts models, and what do they trade?**
   - Expert count and size: many small experts give finer specialization and harder routing
   - Shared experts that every token uses, beside routed ones
   - Load balancing, for example DeepSeek V3's auxiliary-loss-free method
   - Attention compression such as MLA, which cuts KV-cache memory
   - Total parameters set the memory footprint; active parameters set the compute per token

2. **When is an open-weight model preferable to a hosted one?**
   - Data privacy requirements (healthcare, finance)
   - Predictable costs at high volume
   - Fine-tuning needs, including RL-based methods such as GRPO
   - Offline and edge deployment
   - Independence from one vendor's roadmap and policy exposure

3. **What made DeepSeek R1 significant for the field?**
   - Its precursor R1-Zero showed reasoning emerging from pure RL (GRPO) on a base model, without any supervised fine-tuning
   - R1 itself began with thousands of supervised cold-start examples and used a second, larger supervised stage between rounds of RL, and its report put it on par with OpenAI's o1 on reasoning tasks (DeepSeek-AI, arXiv 2501.12948, January 2025)
   - The open-weight release enabled distillation into smaller models
   - It arrived weeks after DeepSeek-V3's published final-run cost, which was widely read as R1's and challenged industry assumptions, with the caveats above

---

## API Structure: Common Principles

Despite differences between providers, most LLM APIs follow similar principles. Understanding the common structure lets you switch between providers and write provider-agnostic code.

### Message Format

Virtually all modern APIs use a "messages" format, an array of messages with roles:

- **system** (or **developer** in some reasoning-model APIs): instructions that define the model's behavior, style, and constraints
- **user**: user messages
- **assistant**: previous model responses
- **tool**: results of tool invocations

This format reflects the conversation structure and gives the model the dialog context. The system prompt usually comes first and defines the assistant's role.

### Core Request Parameters

A typical request includes:
- **model**: a pinned, dated model identifier read from configuration, since identifiers change with every release
- **messages**: the array of messages
- **maximum output tokens**: named `max_tokens`, `max_completion_tokens`, or `max_output_tokens` depending on the API; on reasoning models it has to leave room for the thinking tokens
- **sampling parameters** (`temperature`, `top_p`): honored by standard models, ignored or rejected by many reasoning models
- **stop**: sequences that end generation
- **tools**: descriptions of available tools
- **reasoning effort**: an effort level, or a token budget on older models
- **response format**: a JSON schema for structured output, where supported

### Response Format

The response typically contains:
- **content**: the generated text
- **usage**: input, output, and total tokens; many APIs also report cached input tokens and reasoning tokens separately, which is what a cost model needs
- **finish_reason**: why generation stopped (stop, length, tool_calls, content_filter, or a refusal)
- **tool_calls**: tool invocations the model requested

---

## Pricing: How Cost Is Structured

Providers charge per token, quoted per 1M tokens, with input and output priced differently. The rates change constantly; the structure has held.

**Patterns across the major providers through 2025 and 2026:**
- Output tokens cost more than input tokens: five times at several major providers, and as little as two times at others
- Reasoning tokens are billed as output
- Cached input costs a fraction of the normal input price, and some providers charge a premium to write the cache
- Batch processing costs about half the interactive price, in exchange for a completion window of up to a day
- Some providers raise the rate for prompts above a length threshold, for the whole request. In October 2026 OpenAI billed GPT-6 requests above 272K input tokens at twice the input rate and 1.5 times the output rate, and Claude Haiku 5.5 moved from $0.10/$0.50 to $0.50/$2.50 per 1M tokens above 100K. A context-stuffing strategy can cross such a threshold partway through a session

**Prices fall fast.** Epoch AI estimated in September 2026 that the price of a fixed level of capability had fallen about 47% per quarter since 2023, measured per task. Single cuts can be sharper: OpenAI cut the price of GPT-5.6 Luna by 80% on July 30, 2026, three weeks after general availability. A cost model built on one quoted rate expires quickly, so rates belong in configuration.

**A per-token price is not a per-task price:**
- Tokenizers differ, so the same text costs a different number of tokens. Anthropic's newer tokenizers, Haiku 5.5's among them, produced about 30% more tokens than their predecessors for the same text (Module 01, Tokenization).
- Models differ in how many tokens they spend reasoning and how many tool calls they make before finishing. In October 2026 Artificial Analysis measured an average task at about $1.99 on Gemini 4 Argon, $3.26 on GPT-6 Astra, and $5.98 on Claude Opus 5.5, an ordering the list prices did not predict.
- The number that matters is cost per accepted task: total cost divided by the tasks that meet the acceptance criteria, reported with the rejection and escalation rates beside it, because a system can look cheap by refusing hard work.

### Prompt Caching: How It Works

Prompt caching saves the computed state (the KV cache) of the beginning of a prompt and reuses it in later requests.

**How it works:**
1. On the first request, the model computes the KV cache for the whole prompt
2. The provider stores the KV cache for the repeating **prefix**, the beginning of the prompt
3. A later request with the same prefix is a cache hit, and only the new part is computed
4. The entry expires after its time to live, which ranges from a few minutes to as long as a day depending on the provider and option

**Conditions for a cache hit:**
- The prefix must be **byte-identical**
- The system prompt and the beginning of the messages must match
- The prefix must exceed a minimum length set by the provider, on the order of a thousand tokens or more

**When caching pays.** The saving depends on how often a prefix is reused within its time to live, how much of the prompt the prefix covers, and what writing the cache costs. With cached input billed at a fraction r of the input price and a write premium w, a prefix reused over n calls costs (1 + w) + (n - 1) x r units against n without caching. Take an illustrative pricing where a cache write costs 1.25 times the normal input rate and a cache read 0.1 times. A prefix used once costs 25% more with caching than without. Used twice within the time to live, it costs 1.35 units against 2, about 32% less. Used ten times, it costs 2.15 units against 10, about 78% less. A one-call task loses money to caching, while an agent with a long fixed system prompt and steady traffic saves most of the prefix cost. The saving also grows with the price of the model, so it matters most against a frontier tier.

**Prompt structure for caching.** Put stable content first and variable content last: the system prompt and the tool descriptions, then few-shot examples, then shared context such as documents reused across requests, then the conversation and the user message, which change on every request. Three mistakes defeat the cache. Anything that varies near the top, such as a timestamp or a session identifier, changes the prefix on every call. A gap longer than the time to live, such as a user returning after lunch, forces a fresh write. A switch of model in mid-conversation drops the cache, a cost any routing logic has to count (Module 03, Resource Optimization).

### Batching API: Architecture and Economics

**Batching** processes requests asynchronously in exchange for a discount, typically 50%. It suits analytical tasks, document processing, and content generation that can wait.

**How it works:**
1. **Submit**: send a file of requests, typically JSON Lines
2. **Queue**: requests enter a low-priority queue
3. **Process**: the provider completes them within its window, often 24 hours
4. **Collect**: retrieve results by polling or through a webhook

**Economics:**
- The discount applies to input and output tokens
- The trade is latency, up to the completion window, for cost
- Small batches work, but the operational overhead pays off from roughly a hundred requests upward

**Use cases:**
- Daily processing of accumulated documents
- Generating embeddings for a large collection
- Testing prompt variants on historical data
- Evaluating model quality on a test set
- Clearing a content moderation backlog

**Client-side design.** Accumulate requests in a buffer until a count or a time threshold is reached, submit the batch and store its identifier, poll its status or wait for a webhook, then retrieve the results and update downstream systems. Keep each request's own identifier in the batch so a partial failure can be retried without resubmitting everything.

---

## Choosing a Model for a Task

A model is chosen for a task, measured on that task, and replaced when a cheaper one passes the same measurement. The table gives starting points that hold across model generations; the model names that fill each row change every few months.

| Task | Start with | Measure | Move up when |
|---|---|---|---|
| Classification, extraction, routing | High-volume tier, low effort | Accuracy and schema validity on a labeled sample | Errors on the sample exceed what the task tolerates |
| Long documents | A model whose quality holds at the lengths you need | Questions that depend on details deep in the document; the price above long-prompt thresholds | Quality drops before the window is full; then retrieve or split the input (Module 06, RAG Basics) |
| Code generation and agentic coding | Balanced tier, run in your own agent harness | Task success on your repository, review effort, cost per accepted change | Failures cluster on tasks that need deeper reasoning; the harness moves results as much as the model does (Module 11, Metrics and Benchmarks) |
| Complex reasoning and planning | Balanced or frontier tier with higher effort | Accuracy against cost and latency per task | The cheaper setting fails on a measured share of cases |
| Real-time interaction | Small, fast tier with low effort and streaming | Time to first token and tokens per second at your load | A sampled quality audit falls below target |
| Images, audio, and scanned documents | Models whose support for your input type you have tested | Extraction accuracy on your own files | Accuracy on your files falls short of the task's needs |

Benchmark rankings help narrow the field and cannot replace this measurement: they come from one harness and one task distribution, and the leaders change with every release.

---

## Tool Use / Function Calling

The ability to invoke external functions turns an LLM from a text generator into a component that can act on other systems, which is the basis of AI agents.

### How It Works

1. **Tool descriptions:** you give the model a JSON schema of the available tools, with names, descriptions, and parameters
2. **Request analysis:** the model decides whether a tool is needed
3. **Call generation:** if so, it produces structured JSON with the function name and arguments
4. **Execution:** your code executes the function and obtains the result
5. **Continuation:** the result goes back to the model, which uses it in its answer

### What Differs Between Implementations

All major providers support tool calling in similar JSON formats, and the details differ: whether the model can request several calls at once, whether arguments can be constrained to the schema, whether a specific tool can be forced, how many tools a request can carry, and whether tool calls stream. Features can also disappear between versions of one model family: forced tool choice, which worked on Claude Opus 5, returned an error on Opus 5.5. Check these details against the documentation for the model you use, because an agent that relies on parallel or forced calls breaks on a model without them. MCP (Model Context Protocol) gives a provider-neutral way to expose tools to any model that supports it (Module 05).

### Structured Outputs

Constrained decoding makes a model's output conform to a JSON schema at the level of token generation, so the output parses. That guarantee covers syntax, for the schema features the provider supports, and says nothing about whether the values are right. A response can still fail: generation can stop at the token limit in the middle of an object, the model can refuse, and some schema features are unsupported or ignored. Validate values and domain rules after parsing, and handle truncation and refusal explicitly (Module 08, Structured Output Techniques).

---

## Reliability Strategies

Production systems cannot depend on a single provider. APIs go down, rate limits are hit, models are retired, and access can be withdrawn for policy reasons. Reliability comes from architecture.

### Multi-Provider Architecture

A fallback to an alternative provider follows four steps:

1. **Primary request** to the preferred provider
2. **On failure**: automatic switch to the fallback
3. **Monitoring** of success rates for each provider
4. **Automatic rotation** when the primary degrades

Models from different providers are not interchangeable: the same prompt behaves differently, so test the fallback path as carefully as the primary. A fallback also has to support what the primary did: tool calling, structured output, context length, and data-handling terms. A fallback that can only return text is no substitute for one that must call tools.

### Handling Rate Limits

All providers limit requests and tokens per minute. Working strategies:

- **Exponential backoff** on 429 errors: wait and retry with increasing intervals
- **A request queue** with rate control, so no more than N requests leave per second
- **More capacity through the provider**: a higher limit tier, or deployments in several regions where the provider sells them. Splitting traffic across many keys to get around limits usually breaks the provider's terms
- **Respect the Retry-After header**: if the API says wait 30 seconds, wait 30 seconds

### Timeouts and Retries

LLM requests take from about a second to several minutes for reasoning models. Rules:

- Timeouts set from measured latency: start from the latency distribution of your own traffic for each task type, with longer limits for reasoning calls, and adjust as models change
- Retry with exponential backoff: start at about 1 second and double up to a maximum
- Jitter: add randomness to the delay to avoid a thundering herd
- Circuit breaker: after repeated errors, stop calling the provider and fail fast (Module 01, Integration Patterns)
- One retry layer: provider SDKs often retry transient errors themselves, and a second retry layer on top multiplies the attempts and can repeat tool calls with side effects

### SLA and Reliability Engineering for LLM APIs

What providers guarantee and what they typically deliver are different numbers, and neither is your users' experience. The table lists the dimensions to track, with illustrative ranges; reasoning models sit at the slow end.

| Metric | Description | Illustrative range |
|---------|----------|-------------------|
| **Availability** | Service uptime | 99.9% to 99.99% |
| **Latency P50** | Median response time | 1-3 s (standard), 5-30 s (reasoning) |
| **Latency P95** | 95th percentile | 5-15 s (standard), 30-120 s (reasoning) |
| **Latency P99** | 99th percentile | 15-60 s |
| **Error rate** | Share of 5xx errors | Under 0.1% |

**Latency percentiles: why they matter.** An average hides the tail. In an illustrative distribution where P50 is 2.1 seconds, P95 can be 9.8 seconds and P99 24.3 seconds: one request in a hundred makes its user wait 24 seconds. For interactive applications the tail decides the experience.

**Capacity planning with latency in mind.** By Little's law, the number of requests in flight equals throughput times mean latency: 100 requests per second at a 2-second mean keeps about 200 requests in flight. Tail latency and slow periods raise that number, so connection pools and concurrency limits need headroom above the mean, sized from percentiles measured under load.

**SLA monitoring.** Track:
1. **Latency distribution**: P50, P95, and P99, not only the average
2. **Error rate by type**: 429 (rate limit), 500 (server), 503 (overload)
3. **Token throughput**: tokens per second, for capacity planning
4. **Cost per request and per accepted task**: for budget alerting
5. **Thinking-token ratio**: for reasoning models, thinking tokens against visible output

**Degradation strategies.** Decide before an incident what the system does at each level of load, from shedding low-priority requests to serving cached responses. Module 01, Integration Patterns sets out the levels together with the circuit breaker and fallbacks.

**Practical recommendations.** Never rely on a single provider: even a 99.9% SLA allows about 8.8 hours of downtime a year, and retirements and policy actions are not covered by it. Measure your own metrics, since a provider's SLA is not your users' experience, plan for bursts such as the start of the business day, and set timeouts above the P99 you measured.

---

## Provider Abstraction Layers

A provider abstraction gives application code one interface for many models, so switching providers becomes a configuration change. Libraries do this inside the application; LangChain4j and Spring AI on the JVM, LiteLLM and LangChain in Python, and the Vercel AI SDK in TypeScript were common choices in 2026. Gateways do it as a separate service that also centralizes keys, budgets, logging, and fallbacks.

An abstraction buys one code path, quick trials of alternative models, and one place for retries, rate limiting, and cost tracking. It also costs something. The interface covers what providers share, so provider-specific features such as cache controls, thinking blocks, tool options, and batch APIs arrive late or leak through as special cases, and two models behind one interface still behave differently. A gateway is a dependency on the request path, with its own failures and supply-chain risk (Module 14, Agent Security). Use the abstraction for portability, and test each model behind it as if it were a new integration. Module 07 covers the frameworks themselves.

---

## Local Models

Cloud providers are not always the right choice. Sometimes data cannot leave the organization, full control over the infrastructure is required, or costs have to be predictable.

### When to Consider Local Models

- Strict data privacy: medical data, financial documents, classified material
- Predictable cost: fixed infrastructure expense instead of per-token billing
- Offline scenarios: edge computing, work without internet access
- Customization: full fine-tuning, including RL-based methods like GRPO, on proprietary data
- Independence: no exposure to a vendor's pricing, retirements, or policy actions

### Self-Hosting Options

Self-hosting tools fall into two groups:
- **Desktop and development runners** such as Ollama and llama.cpp: one-command installation and quantized models, suited to development, testing, and single-user work
- **Production inference servers** such as vLLM and SGLang: continuous batching, paged KV-cache memory, prefix caching, speculative decoding, and an OpenAI-compatible API (Module 17, SGLang and Alternatives)

The field consolidates over time. Hugging Face's Text Generation Inference entered maintenance mode in December 2025 and pointed its users to other engines, so choose an engine by the features above and by how actively it is maintained.

### Hardware Requirements

The weights alone set a floor on GPU memory. At 16-bit precision each parameter takes two bytes; at 4 bits, about half a byte plus overhead.

| Model size | Weights at 16-bit | Weights at 4-bit | Note |
|---------------|---------|---------|---------|
| 7-8B | ~16 GB | 4-6 GB | One consumer GPU when quantized |
| 14B | ~28 GB | 8-10 GB | |
| 32B | ~64 GB | 16-20 GB | |
| 70B | ~140 GB | 35-40 GB | One 48 GB GPU or two 24 GB GPUs when quantized |
| MoE, 100B+ total | 200+ GB | 50+ GB | Memory follows total parameters; compute per token follows active parameters |

These figures cover weights only. The KV cache, activations, runtime buffers, and any vision encoder need memory too, and at long context the KV cache can exceed the weights. A claim that a model "runs on 24 GB" means little without the quantization, the context length, and the serving stack behind it.

**Quantization** reduces memory by two to four times at a small quality cost, which should be measured on your own tasks. 4-bit methods such as GPTQ, AWQ, and GGUF formats bring a 70B model to about 35-40 GB (Module 17, Model Quantization).

---

## Design Exercise: Provider Choices for a Document Assistant

A document assistant serves 2,000 employees. Most requests answer questions about a long policy pack that stays the same for weeks, a tenth need multi-step reasoning across documents, and a nightly job tags every new document. Design the provider setup: the tier for each kind of work before any vendor, model identifiers and prices kept in configuration with the date they were read, a tested fallback that supports the same features as the primary, a reasoning mode and its effort level for the hard requests, whether caching the policy pack pays given its reuse and any write premium, the batch interface for the nightly job, and one retry layer with backoff and a circuit breaker.

A reviewer can tell the design works when no model name is hard-coded, when the caching decision rests on how often the prefix is reused within its time to live, when the fallback was tested on the primary's features, and when the routing saving is estimated from the cheap path's share of traffic and the price ratio. The contrasting case is a prototype for a dozen users, where one balanced-tier model with its name in configuration is the whole design.

---

## Key Takeaways

1. **Choose a tier for the task before choosing a vendor.** Every major lab sells frontier, balanced, and high-volume tiers, and in October 2026 the price spread between the top and bottom tiers reached a hundred times.

2. **Model catalogs and prices expire within weeks.** Keep model identifiers and rates in configuration, read current facts on the providers' own pages, and record the date you read them.

3. **Models retire on schedules and can be withdrawn for policy reasons.** Pin dated identifiers, watch deprecation pages, and keep a tested fallback that supports the same features as the primary.

4. **Reasoning became a mode with an effort setting.** Thinking tokens are billed as output, and reasoning models ignore or reject sampling parameters such as temperature.

5. **Cost has a stable structure.** Output costs more than input, cached input less, batch about half; long prompts can cross price thresholds; tokenizers and reasoning habits make per-token prices a poor guide to cost per task.

6. **Caching pays when a long prefix is reused within its time to live.** With a write premium, a prefix used once costs more than no caching at all.

7. **Routing saves in proportion to two measurable numbers:** the share of traffic the cheap path handles and the price ratio between paths.

8. **Open weights reached the frontier on some benchmarks in 2026.** License terms, serving capacity, and policy risk decide whether a given model is usable.

9. **Tool calling and structured output are shared capabilities with different details.** Constrained decoding guarantees that output parses, and the values still need validation.

10. **Reliability needs fallbacks, backoff, circuit breakers, and one retry layer,** with capacity planned from your own measured latency.

11. **Local models suit privacy, predictable volume costs, offline use, and full fine-tuning.** Size the hardware for the weights plus the KV cache at your context length.
