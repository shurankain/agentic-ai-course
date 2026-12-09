# LLM Integration Patterns

A model API answers slowly, with variable latency, under rate limits, and sometimes not at all, while an application serves many users at once who expect fast answers and a bounded bill. The patterns here decide how calls are made, asynchronously or as a stream, how limits and failures are absorbed with backoff, circuit breakers, and fallbacks, and where caching and routing cut cost.

---

## Synchronous vs Asynchronous Requests

### The Problem with Synchronous Approach

The simplest integration method is a synchronous request: send the prompt, wait for the response, return the result. The code is straightforward, but it scales poorly.

An LLM request takes from 1 to 30+ seconds depending on complexity and response length. During this entire time, your application thread is blocked, waiting for the response. With 100 concurrent users, you need 100 threads simply waiting for an API response. With 1000 users, 1000 threads. This is inefficient and quickly hits system limits.

### Asynchronous Approach

Asynchronous execution is the standard for production LLM integration. Instead of blocking the thread, return a `Future` or `Promise`. This allows the system to process other requests while waiting for the response.

In Java, this is implemented through `CompletableFuture`:
- The request is dispatched on a separate thread pool
- The main thread is released immediately
- The result is processed via callback when ready

A blocking HTTP call inside that pool still holds a thread for the whole request, so a 20-thread pool caps concurrency at 20. Serving hundreds of concurrent LLM requests from 20-30 threads needs a non-blocking client, such as the JDK's `HttpClient.sendAsync`, which returns a `CompletableFuture` without holding a thread while the response is pending, or virtual threads (Java 21), which make a blocked thread cheap.

In Python the asyncio event loop plays this role, and Module 07, Python Engineering for AI Systems, covers its task groups, cancellation, deadlines, and bounded queues.

### Reactive Approach

For systems under very high load, reactive programming (Project Reactor, RxJava) is a good fit. Reactive streams enable:
- Processing request streams with backpressure control
- Easy composition and transformation of asynchronous operations
- Built-in operators for timeout, retry, fallback

This is particularly useful when integrating with reactive web frameworks (Spring WebFlux).

### Backpressure in Reactive Streams with LLMs

**Problem:** LLM requests take seconds. If incoming requests arrive faster than the system can process them, a backpressure mechanism is needed.

**What is backpressure:**
Backpressure is a signal from consumer to producer saying "slow down, I can't keep up." In reactive streams, this is a built-in mechanism: the subscriber requests only as many elements as it can process.

**Backpressure strategies for LLMs:**

There are three main strategies for managing overload in reactive systems with LLMs:

1. **BUFFER**: buffering with a limit. Incoming requests accumulate in a fixed-size buffer (e.g., 100 requests). When the buffer fills up, new requests are either rejected or evict older ones. This strategy works well for handling temporary load spikes but requires memory.

2. **DROP**: discarding under overload. If the system cannot keep up, incoming requests are simply dropped with logging. Suitable for non-critical operations where losing some requests is acceptable.

3. **LATEST**: keeping only the most recent request. Under overload, all intermediate requests are discarded, and only the freshest one is processed. Ideal for real-time scenarios where recency matters more than completeness.

**Implementation with Flux/Mono:**

When integrating LLMs into a reactive pipeline, it is critical not to block the event loop. The model call is wrapped in `Mono.fromCallable()` and executed on a `boundedElastic` scheduler: a dedicated thread pool for blocking operations. The pipeline includes timeout operators to limit wait time (typically 30-60 seconds), retryWhen for automatic retries on rate limit errors with exponential backoff, and onErrorResume for graceful handling of timeouts and other errors.

**Key operators for LLMs:**

The following table summarizes the most useful reactive operators for building LLM integration pipelines. Each operator addresses a specific concern (concurrency control, error recovery, or backpressure), and combining them creates a pipeline that survives partial failure.

| Operator | Purpose |
|----------|---------|
| `flatMap(fn, concurrency)` | Limiting parallel calls |
| `subscribeOn(boundedElastic)` | Moving blocking calls off the event loop |
| `timeout(duration)` | Time limit per operation |
| `retryWhen(spec)` | Configurable retry |
| `onBackpressureBuffer/Drop` | Overload control |
| `delayElements(duration)` | Rate limiting via delay |

**Pattern: Controlled Concurrency Pipeline**

A typical production pipeline for LLMs combines all of these mechanisms: buffering with eviction of old requests (DROP_OLDEST), concurrency limiting via flatMap (e.g., maximum 20 simultaneous LLM calls), error handling that returns an empty result instead of breaking the stream, and collection of success/failure metrics via doOnNext and doOnError.

---

## Streaming Responses

### Why Streaming Is Needed

When a model generates a long response, the user may wait 10-20 seconds before the first character appears. This creates a perception of the system "hanging" and results in poor UX.

Streaming solves this problem: the response is sent token by token as it is generated. The first words appear within 200-500ms, and the user sees that the system is working.

Streaming is especially important for:
- Chatbots and interactive assistants
- Long responses (articles, code, analysis)
- Real-time applications

### How Streaming Works

All major providers support streaming via Server-Sent Events (SSE):

1. The client opens an HTTP connection
2. The server (provider API) sends tokens as they are generated
3. The connection remains open until the response is complete
4. Each token is a separate SSE event

Frameworks wrap this in a callback interface: the application receives each partial response as it arrives, then a completion event with the full reply and token usage, or an error. LangChain4j on the JVM, for example, offers streaming model interfaces of this kind.

### Streaming in Web Applications

The following approaches are used to deliver a streaming response to the client:

**Server-Sent Events (SSE):** A unidirectional stream from server to client. Simple protocol with good browser support. Ideal for chat interfaces.

**WebSocket:** Bidirectional communication. Required when the client sends data during streaming (e.g., to cancel generation).

In Spring Boot, an SSE endpoint is created by returning a `Flux<String>` with the `text/event-stream` content type.

---

## Rate Limiting and Retry

### Understanding Rate Limits

All LLM providers impose limits:
- **RPM (Requests per Minute):** number of requests per minute
- **TPM (Tokens per Minute):** number of tokens per minute
- **RPD (Requests per Day):** daily limit

When the limit is exceeded, the API returns 429 Too Many Requests. Continuing to bombard the API with requests is pointless. You need to wait.

### Exponential Backoff with Jitter

The standard pattern for handling rate limits:

1. On receiving a 429 error: wait and retry
2. Wait time increases exponentially: 1s, then 2s, then 4s, then 8s...
3. Add randomness (jitter) to the delay

Jitter is critical: without it, during a mass rate limit event, all clients will retry simultaneously, creating a "thundering herd", a flood of requests at the same moment.

### Respect Retry-After

Many APIs include a `Retry-After` header in the 429 response, indicating how many seconds to wait. Always check this header. It provides the exact time after which you can retry the request.

### Token Bucket for Rate Control

For proactive control (instead of waiting for a 429, limit requests in advance), the Token Bucket algorithm is used:

- A "bucket" holds a certain number of tokens
- Each request "spends" one token
- Tokens are replenished at a fixed rate
- If no tokens are available: the request waits in the queue

This allows even distribution of load and avoids spikes.

### Queueing Theory for LLM Serving

Proper capacity planning for LLM systems requires understanding Little's Law (`L = lambda * W`) and the M/M/c queueing model. These tools help determine the number of concurrent connections needed for a given request rate and latency distribution. For the full treatment with worked examples, see Module 17, Inference Cost Optimization.

---

## Caching

Caching is one of the most effective ways to optimize LLM integration. It reduces costs, decreases latency, and alleviates API load. The caches below store answers. Provider prompt caching is a different mechanism, which bills a repeated prompt prefix at a discount and never returns a stored answer (Module 01, LLM Providers and APIs).

### Exact Match Caching

The simplest form of caching: store each prompt with its response and return the stored response when an identical prompt is received again.

**When effective:**
- Deterministic tasks (classification, data extraction)
- Temperature 0 calls, where a fresh call would usually return the same answer anyway. The cache makes repeats identical, which temperature 0 alone does not guarantee (Module 01, Generation Parameters)
- Popular recurring queries

**When it does not work:**
- Creative tasks (diversity is needed)
- Unique queries (low hit rate)
- Queries with temporal context

Implementation is trivial: hash the prompt as the key, response as the value. Caffeine, Redis, any cache will do.

### Semantic Caching

A more advanced approach: instead of looking for an exact match, search for semantically similar queries.

"What's the weather in Moscow?" and "Moscow weather today" are different strings but semantically identical. A semantic cache will find the match.

**How it works:**
1. Create an embedding (vector) for each query
2. Search the vector store for the nearest stored query
3. If similarity is above the threshold: return the stored response
4. Otherwise: generate a new response and store it

**Trade-offs:**
- Requires an embedding model (additional latency and cost)
- Requires a vector store
- Choosing the similarity threshold: too high = few hits, too low = inaccurate responses

### Similarity Thresholds: Theory and Practice

Choosing the similarity threshold is a key decision in semantic caching. Setting it too high yields very few cache hits and minimal savings; setting it too low returns cached responses for queries that are not truly equivalent. The table below maps cosine similarity ranges to their practical trade-offs, helping you find the right balance for your application.

| Threshold (cosine) | Hit Rate | False Positive Risk | Use Case |
|---------------------|----------|---------------------|----------|
| 0.99+ | Very low | Minimal | Nearly identical only |
| 0.95-0.98 | Low | Low | Conservative cache |
| 0.90-0.95 | Medium | Moderate | Balanced (recommended) |
| 0.85-0.90 | High | Significant | Aggressive cache |
| <0.85 | Very high | High | Risky |

**How to choose the threshold:**
1. Start with a conservative value (0.95)
2. Collect metrics: hit rate, false positive rate
3. Gradually lower it to increase hit rate
4. Stop when false positives become noticeable

**Dependency on embedding model:**
- Different models produce different similarity distributions
- text-embedding-3-small: more "concentrated" distributions
- sentence-transformers: more "spread out" distributions
- Calibrate the threshold for the specific model

### Cache Invalidation

"There are only two hard things in Computer Science: cache invalidation and naming things."

For LLM caches, invalidation is especially important:

**Time-based invalidation (TTL):**
- The simplest approach: expire after N minutes/hours
- Suitable for FAQ-style queries
- Not suitable for dynamic content

**Event-based invalidation:**

Cache invalidation is triggered by system events:
- A knowledge base update invalidates the related queries
- A business logic change invalidates the affected categories
- A new model release is a reason to consider full invalidation

**Versioning:**

Add a version tag to the cache key. When prompts change, use a new version, and the old cache will be automatically ignored. For example, the cache key is formed as hash(query + prompt_version), where prompt_version is incremented with each prompt template change.

**Selective invalidation:**

A tag-based grouping pattern enables invalidating entire categories of queries. When saving a response, tags are added (e.g., "weather" and "moscow"), and then all entries with the "weather" tag can be invalidated with a single command. This is convenient for topic-specific data updates.

---

## Cost Optimization

### Complexity-Based Routing

Not all queries require a powerful model. A simple question like "How many days are in a week?" does not need a frontier model: a small, cheap model handles it just as well, at a fraction of the cost.

Model Router pattern:
1. Classify query complexity (using a cheap model)
2. Route to the appropriate model
3. Send simple queries to a cheap model and complex ones to a more capable model

The classifier itself requires an LLM call, but this pays off at high query volumes.

### Prompt Compression

Longer prompts = more input tokens = higher cost. Compression strategies:

**Remove redundancy:** multiple spaces, blank lines, repeated instructions. All of these are tokens.

**Compress context:** if a long document needs to be included, extract only the relevant parts first.

**Concise examples:** in few-shot prompting, select the shortest examples that preserve the intent.

### Batching

Many providers offer a Batch API with a 50% discount: you submit a batch of requests, they are processed outside of real-time, and results are available within hours.

Suitable for:
- Document processing
- Content generation
- Analytical tasks
- Anything that does not require an immediate response

---

## Error Handling

### Error Types

LLM APIs can return different types of errors:

**Rate Limit (429):** request limit exceeded. Solution: backoff and retry.

**Timeout:** request took too long. Solution: retry with possibly lower max_tokens.

**Invalid Request (400):** incorrect prompt or parameters. Solution: fix the request; retry will not help.

**Content Filter:** response blocked by moderation. Solution: rephrase the request or handle as a content error.

**Server Error (500, 503):** issues on the provider side. Solution: retry or fallback to a different provider.

### Circuit Breaker

A circuit breaker keeps one failing dependency from dragging down everything that calls it. It has three states:

**Closed (normal state):** requests pass through to the API.

**Open (failure state):** after N failures within M seconds, the circuit opens, and requests fail at once without reaching the API.

**Half-Open (probe state):** after a cooldown, one test request goes through. If it succeeds, the circuit closes; if it fails, the circuit opens for another cooldown.

When the API is down, no time or quota goes to futile attempts, and the user gets a quick answer, an error or a fallback. The same mechanism works between agents, with poor answers as the trip condition (Module 04, Consensus and Reliability of Multi-Agent Systems).

### Fallbacks and Graceful Degradation

**Fallback to an alternative provider:** if one provider is unavailable, send the request to another. Test the fallback like the primary, on every feature the request needs (Module 13, Reliability Engineering for Agents).

**Stale cache:** on error, return an older cached response where old data is better than none.

**Graceful degradation:** decide before an incident what the system does at each level of load or failure, so that it degrades predictably instead of failing all at once:

| Level | Trigger | Behavior |
|-------|---------|----------|
| Normal | Everything operational | Full functionality on the primary provider |
| High load | Traffic near the limits | Shed low-priority requests |
| Degraded | Overload or model timeouts | A faster or cheaper fallback model |
| Limited | API unavailable | Cached responses only |
| Minimal | Critical failure | Static responses or simplified functionality |

At every level the user learns what is reduced. A system that fails silently, or pretends to answer, does more harm than one that says a function is unavailable. Multi-agent pipelines add tiers of their own, such as partial results with a warning (Module 04, Agent Orchestration), and a safety check needs its own decision on whether a failed check blocks the request (Module 14, NeMo Guardrails).

---

## Monitoring and Metrics

### Key Metrics

**Latency:** time from request to complete response. Track p50, p90, p99.

**Token Usage:** number of input and output tokens. Directly impacts cost.

**Cost:** approximate or exact cost of requests. Aggregate by model, by endpoint, by user.

**Error Rate:** percentage of failed requests. Break down by error type.

**Cache Hit Rate:** caching effectiveness.

### Alerting

Set up alerts for:
- Error rate > 5%. Something is broken
- P99 latency > 30s: performance has degraded
- Daily cost > budget, budget overrun
- Cache hit rate dropped, possible cache issues

### Distributed Tracing

For agents with many LLM calls, it is important to see the full picture:
- Which calls occurred within a single user request
- How long each one took
- Where the error occurred

LangChain4j integrates with OpenTelemetry, LangSmith, and other tracing systems.

---

## Design Exercise: Integrating a Summary Feature

A web application adds a button that summarizes a customer's case history. Requests arrive in bursts after morning meetings, the provider limits tokens per minute, and users wait at the screen. Design the integration: asynchronous calls with a bound on concurrency, streaming of the summary as it is generated, a token bucket that keeps the application under the provider's limit, retries with exponential backoff, jitter, and respect for Retry-After, an exact-match cache keyed on the version of the case history, with the reason a semantic cache does not fit, a circuit breaker with a fallback when the provider is down, and the metrics and alerts for latency, tokens, cost, and errors.

A reviewer can tell the design works when no request thread blocks on the model, when the first words appear before the summary is complete, when a burst waits in a queue instead of failing, when an edited case history never returns a stale summary, and when an outage produces a clear message or a fallback model instead of a hung page. The contrasting case is a nightly job that summarizes 10,000 closed cases, where batching and a queue replace streaming and the user-facing fallback.

---

## Key Takeaways

1. **Asynchronous execution is mandatory** for production. Synchronous calls do not scale: 20 threads cannot serve 200 users.

2. **Streaming** improves UX, the user sees the response immediately rather than after 10 seconds of waiting.

3. **Rate limiting and retry** are not optional but essential. Exponential backoff with jitter is the industry standard.

4. **Caching** (exact and semantic) reduces costs and latency. Exact caching suits calls where one stored answer can serve every repeat, and unlike temperature 0 alone it guarantees identical responses.

5. **Complexity-based routing** allows using cheap models for simple tasks, saving budget.

6. **Circuit breakers, fallbacks, and degradation levels decided in advance** keep the system working, at reduced function, through provider outages.

7. **Monitoring** covers latency, tokens, cost, and errors. Without metrics, you are flying blind.
