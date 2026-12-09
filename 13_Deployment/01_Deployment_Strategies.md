# LLM Application Deployment Strategies

An LLM request takes seconds or minutes where a classic service call takes milliseconds, its cost follows the length of its context and the price of each model call, and it depends on external providers that rate-limit, fail, and change model behavior without notice. Agents stretch each of these: a session runs for minutes or days, makes a variable number of model calls, and changes external state as it goes. Timeouts, load balancing, circuit breakers, and release practices built for fast, uniform requests have to be redesigned for this.

The decisions are which request pattern each operation uses, how the system survives a provider failure, how a change to code, prompt, model, or retrieval index is released, and how long-running agents are deployed, persisted, and load-tested. The baseline is one orchestration layer in front of every provider, synchronous calls for operations under 30 seconds and asynchronous jobs for the rest, a per-provider circuit breaker with a fallback, and a canary for every release surface. Streaming, WebSockets, serverless functions, and agent state each add requirements of their own.

## Central Orchestrator

A typical LLM application has four layers. An API gateway authenticates, rate-limits, and routes. An application layer implements the business logic, often as separate services for chat, agents, and plain completion. All of them share one orchestration layer, which manages prompts, retries, fallback between providers, caching, and cost monitoring, and below it the providers sit behind a unified abstraction.

Every provider call goes through one layer, and that layer owns five things the application code should never see: which provider serves this request, whether the answer is already cached, whether this provider's circuit is open, how long the call took, and what to do when it fails. Scattering those five across call sites is how a codebase ends up with three different retry policies and no way to answer "what did we spend on Claude last week".

Build the cache key by hashing every input that can change the output: model identifier, each message with its role, temperature, and max tokens. Omitting temperature is the classic bug, because an answer cached for a temperature-0 request then gets served to a request that asked for variation. Hash rather than concatenate, since prompts are long and a key that contains the prompt makes the cache store the corpus twice.

An exact-match cache suits requests where a stored answer to a repeated input is acceptable, at any temperature, since temperature 0 does not make hosted generation deterministic and repeat answers have to come from the cache. A semantic cache matches by embedding, so different phrasings of one FAQ share an answer. The time to live follows the data, hours for static information and minutes for data that changes, and creative generation, where variety is the point, is not cached.

Keep the circuit breaker per provider rather than global. One provider degrading should shift traffic to another, and a global breaker turns a single vendor's bad afternoon into a full outage.

## Deployment Patterns

**Synchronous pattern** is suitable for short operations under 30 seconds: classification, entity extraction, short responses. The critical requirement is predictable execution time. The fundamental limitation: HTTP connections have timeouts at all levels. Synchronous requests occupy threads throughout the entire processing, limiting concurrency. Each subsequent stack level must have a timeout slightly longer than the previous one.

**Asynchronous pattern with polling** solves the timeout problem. The client sends a request, receives a task ID, then polls the status until completion. The HTTP connection closes immediately, processing continues in the background. Requirements: task storage (database or Redis), a queue (RabbitMQ, Kafka, SQS), workers. The Retry-After header hints at the polling interval for the client: 5-10 seconds for pending, less for processing with known progress.

**Server-Sent Events (SSE)** is critical for interactive applications. The user sees tokens as they are generated. A 500 ms delay to the first token feels better than a 5-second wait for the full response. SSE runs over HTTP, simplifying infrastructure. It requires end-to-end support: provider, application server, load balancer, reverse proxy with buffering disabled. Errors are transmitted as special events.

**WebSocket** provides full-duplex communication. Ideal for interactive agents requiring user input during execution. Client message types: start_task, provide_input, cancel. Server message types: thought, action, tool_result, need_input, complete, error. Requires a sticky sessions mechanism or centralized state storage. A heartbeat mechanism keeps the connection active.

## Fault Tolerance

**Circuit Breaker** prevents cascading failures, with the states and the degradation levels taught in Module 01, Integration Patterns. A typical configuration opens the circuit when errors reach 50% over 10 calls, fails requests at once while it is open, and sends a probe call after 30 seconds; on success, the circuit closes again.

**Fallback strategies**: switching to an alternative provider, degrading to a cheaper tier of the same provider, a cached response for similar queries, or an honest unavailability message. The choice depends on quality and availability requirements. A multi-provider setup requires a unified interface. A fallback model needs the same evaluation as the primary, because it can differ in tool calling, structured output, context limits, and refusals (Module 13, Reliability Engineering for Agents).

### Multi-Provider Failover Architecture

Production systems should not depend on a single LLM provider. A failover architecture uses a **unified abstraction layer**: tools like LiteLLM put many LLM providers behind one API, with cost routing, budget enforcement, and spend tracking. The application code calls LiteLLM; LiteLLM routes to the configured provider. **Security caveat:** a proxy library sits in front of every provider key, so its flaws and its releases reach every application behind it. LiteLLM's CVE-2026-42271 was added to the CISA Known Exploited Vulnerabilities catalog on June 8, 2026, and in the same year LiteLLM's own releases were compromised twice, on March 24 and on October 21, the second time through its own release pipeline with valid provenance (Module 07, Python Engineering for AI Systems). Lock the library by version and hash, deploy its container image by digest, adopt a new release after a short cooldown and through review, give it provider keys scoped to the workloads it routes, and patch within hours when an advisory names a flaw. Module 14, Agent Security covers what the two compromises show about provenance.

**Failover chain:** Primary provider (e.g., Anthropic), then Secondary provider (e.g., OpenAI), then Degraded mode (cached responses or simpler model). Each transition is triggered by circuit breaker thresholds. Provider health is monitored continuously: latency percentiles, error rates, and availability.

**Cost-aware routing** extends failover into an optimization strategy: route simple queries (classification, extraction) to cheap models, complex queries (reasoning, analysis) to expensive ones. Run this way, routing saves close to the share of traffic sent to the cheap tier when the price gap between tiers is wide, and it still fails over automatically during outages. See Module 03, Resource Optimization for routing patterns.

**Timeouts** are differentiated by endpoint: Completion 30 seconds, Chat 60 seconds, Agent 5 minutes. At the LLM call level, expected generation length is taken into account. Retry logic considers idempotency: completion is safe, agent workflows are riskier due to side effects. Exponential backoff with jitter: second attempt after 1 second, third after 2-4 seconds with randomization.

## Releasing a Change

Classic release strategy assumes one artefact: you built a binary, you ship it gradually, you watch the error rate, you roll back if it spikes. An LLM system has four release surfaces and only the first is a binary.

The application code is one. The prompt is a second, and it changes far more often. The model version is a third, and it can change without you doing anything at all when a provider updates an alias. The retrieval index is a fourth, and reindexing changes answers without touching a line of code. A release process that only gates the first surface will let the other three reach production unreviewed, which is how a system that passed every test starts giving different answers on Tuesday.

**Pin the model, never the alias.** An alias such as `claude-opus-4-5` resolves to whatever snapshot the provider currently assigns to it. Pin an identifier the provider documents as a fixed snapshot, record it alongside every stored response, and treat a version bump as a release. A snapshot identifier need not carry a date: Anthropic's model IDs from its 4.6 generation (February 2026) have none, and each names one snapshot (Anthropic, models overview). Then when quality moves you can ask which of the four surfaces moved, instead of guessing.

**Canary by user, not by request.** Routing 5% of requests to the new configuration gives a clean sample and a broken experience: the same user gets the old prompt and then the new one in the same conversation, and the inconsistency reads as the system being unreliable. Hash the user identifier and route by that, so a user stays on one side for the whole session. The cost is that you need more traffic before the sample means anything.

**Shadow before canary when the metric is quality.** Send a copy of live traffic to the new configuration, discard its output, and compare offline. No user is exposed, which matters because a quality regression cannot be detected from a single response the way an error can. This is the only safe way to evaluate a model upgrade on real traffic, and it costs a second inference on every shadowed request, so sample rather than mirror everything.

**Rollback triggers have to include quality, and quality is slow.** Error rate and latency are visible within minutes, so wire them to automatic rollback in the usual way. A quality regression is silent: the system returns confident, well-formed, wrong answers at the same latency and the same cost. Detecting it needs the continuous evaluation pipeline from Module 11, Continuous Evaluation, and it needs hours rather than minutes. Plan the canary window around the slower signal, and keep the previous configuration warm for the full window rather than tearing it down once the error rate looks clean. An error budget on a judged quality objective turns that slow signal into a rule for when changes wait, as Module 13, Reliability Engineering for Agents describes.

**Blue-green is awkward here, and the reason is instructive.** Blue-green assumes the two environments are equivalent apart from your change. When the model runs on the provider's infrastructure, both environments call the same model, so the switch does not isolate the variable you most want to isolate. Blue-green earns its keep for self-hosted inference, where the model weights genuinely live in the environment you are swapping.

## Asynchronous Processing

The contract is worth stating precisely, because clients get written against it. The submit endpoint returns 202 with a task identifier and a `Location` header, never the result. The status endpoint returns the state, a progress percentage, the current step, and either the result or the error. Set `Retry-After` to about 5 seconds while the task is queued and about 2 seconds once it is running, since a client that polls at a fixed 1 second will generate more load than the work itself on a queue that is backed up.

Durability comes from where the task lives, not from the worker. Write the task to storage before acknowledging the request, and have the worker take it from the queue rather than from an in-memory handoff. Then a worker that dies leaves the task claimable by another one, which is the entire reason for choosing this pattern over synchronous processing with a long timeout.

Progress reporting is what makes an asynchronous agent bearable to use. Emit the step and the percentage on every meaningful transition, and record the agent's reasoning and actions to the task log as they happen. A task that sits at PENDING for four minutes and then returns an answer is indistinguishable from a hung one.

## Streaming via SSE

Stream at the token level, tag every chunk with an event type, and set the content type to `text/event-stream`. The part that breaks in production is error handling: an exception thrown mid-stream cannot become an HTTP 500, because the status line was sent minutes ago. Convert it into a terminal error event on the same stream, and make sure the client treats an unexpected stream end as a failure rather than as completion.

Two infrastructure details defeat more SSE deployments than any application bug. Response buffering must be off at every hop, since a reverse proxy that buffers will hold the whole response and deliver it at once, which looks exactly like streaming not being implemented. And the server has to keep what it sends: give every event an ID and store the response as it streams, so a client that reconnects mid-stream can send the last ID it saw in the `Last-Event-ID` header and receive the rest, and a client that returns after completion can fetch the whole answer.

## WebSocket for Agents

Use WebSocket when the agent needs to ask the user something mid-run, and not otherwise, since SSE covers one-way streaming at a fraction of the operational cost.

The message vocabulary carries the design. Inbound: start a task, supply input, cancel. Outbound: a thought, an action being taken, a tool result, a request for input, completion, and error. Keep them as distinct types rather than a single message with a flag, because the client renders each one differently and a flag invites the renderer to guess.

The request-for-input path is where implementations go wrong. The agent must genuinely suspend at that point, with the pending request keyed by an identifier, and resume only when the matching reply arrives. An implementation that polls for input or times out into a default answer produces an agent that quietly decides on the user's behalf. On disconnect, cancel the running task rather than orphaning it, and decide explicitly whether the session is resumable, because an agent still burning tokens for a browser tab that closed is a cost leak nobody watches.

## Serverless Deployment

Serverless platforms (AWS Lambda, Google Cloud Functions, Azure Functions) can host LLM applications, but with significant constraints that differ from traditional web workloads.

**Constraints:** Cold start latency (10-30 seconds for loading dependencies, problematic for interactive agents), a time limit on each invocation (15 minutes on Lambda, too short to hold a long agent loop in one call), memory limits (10GB on Lambda: insufficient for local model inference). A long loop needs durable execution, which checkpoints each step and replays the handler after a failure: AWS added it to Lambda as durable functions, with workflows that can run for up to a year (AWS News Blog, "Build multi-step applications and AI workflows with AWS Lambda durable functions", December 2, 2025). Without such a layer, serverless does not suit autonomous agents with multi-step tool use, and it does not suit real-time streaming in any case.

**Where serverless works well:** Async batch processing (document classification, data extraction triggered by S3 uploads), event-triggered agents (process Slack message, handle webhook), low-traffic endpoints where maintaining always-on infrastructure is wasteful, scheduled tasks (daily report generation, periodic evaluation runs).

**Where serverless does NOT work:** Real-time streaming (SSE/WebSocket require persistent connections), long-running agent loops held in one invocation (Devin-style sessions can last hours), self-hosted model inference (memory and timeout constraints), high-throughput production APIs (cold starts degrade P99 latency).

**Hybrid approach:** Use serverless for event-triggered and batch workloads, containers (ECS, GKE, AKS) for real-time and long-running agents. The LLM Orchestration Layer abstracts the difference: the same business logic runs in both environments.

---

## Agent-Specific Deployment Considerations

Deploying AI agents differs from deploying standard LLM applications in several critical ways:

**Long-running sessions.** A chatbot request completes in seconds. An agent session can last minutes (code review), hours (Devin working on an issue), or even days (research agents). Infrastructure must support persistent connections and state management across these timescales. WebSocket keepalives, session storage, and timeout configuration all need adjustment.

**State management across tool calls.** Each tool call in an agent loop may modify external state (files written, APIs called, databases updated). If the agent crashes mid-loop, the system must handle partial state: which actions were completed? Which need rollback? Checkpointing after each successful tool call is essential, see Module 03, Agent Architectures for loop essentials.

**Graceful termination.** Agents must not be killed mid-action. A SIGTERM during a database write or API call can leave systems in an inconsistent state. On Kubernetes, set `terminationGracePeriodSeconds: 180-300` (3-5 minutes) to give agents time to reach a safe checkpoint. The agent's shutdown handler should: complete the current tool call, save state for resumption, release any locks or resources.

**Monthly plans for agent hosting.** A provider can sell agent compute, hosted inference, memory, and tools as one monthly plan instead of separate meters. DigitalOcean's Agent Droplets, launched in public preview on October 1, 2026, worked this way: the monthly fee funded a balance that agent usage drew down at a discount, unused balance generally expired at the end of the month, and usage beyond the balance was billed at standard rates (DigitalOcean, "Introducing Agent Droplets", and its Harness Runtime billing documentation). A plan like that is a monthly spending commitment, so it pays off for a steady workload that uses the whole balance every month, while a bursty one pays for unused balance in quiet months and full rates in busy ones.

**Resource unpredictability.** A standard LLM app makes one API call per request: resource usage is predictable. An agent may make 1 or 50 LLM calls per task, depending on the complexity of the problem it encounters. This makes capacity planning harder, provision for the P99 case, not the average. Autoscaling should monitor token throughput and active agent sessions, not just CPU.

**Shared memory for inference.** vLLM needs a large /dev/shm even though its KV cache lives in GPU memory: PyTorch passes data between vLLM's processes through shared memory, above all between the worker processes of tensor-parallel inference (vLLM documentation, "Using Docker"). The default container shared memory (64MB) is too small and makes the workers crash, so start the container with `--ipc=host` or a larger `--shm-size`, or on Kubernetes mount a memory-backed emptyDir at /dev/shm (Module 13, CI/CD and Self-Hosted).

## Agent State Persistence and Recovery

When an agent crashes mid-task: provider timeout, OOM kill, infrastructure failure: what happens to the work in progress? Without state persistence, the entire task restarts from scratch. For a 30-minute research agent session, that is 30 minutes of lost work and wasted tokens.

**Checkpoint after each tool call.** The minimum viable persistence strategy: after every successful tool call, save the agent's state (conversation history, tool results, plan progress) to durable storage. If the agent crashes, it resumes from the last checkpoint rather than the beginning. LangGraph implements this natively through its checkpoint mechanism (PostgreSQL for production, SQLite for development). For custom agents, the checkpoint is a serialized state object stored in Redis (fast, TTL-based expiry) or PostgreSQL (durable, queryable).

**Database schema for agent sessions.** A production agent needs at minimum: a sessions table (session_id, user_id, agent_type, status, created_at, updated_at), a checkpoints table (checkpoint_id, session_id, state_json, step_number, created_at), and a tool_results table (result_id, session_id, tool_name, input_json, output_json, duration_ms, created_at). The checkpoint state_json contains everything needed to resume: conversation messages, plan state, accumulated results, and current step. Index by session_id and step_number for fast recovery.

**Idempotency for resumable agents.** When an agent resumes from a checkpoint, it must not repeat side effects. If the agent sent an email before crashing, it should not send it again on resume. Implementation: before each tool call, record the intended call in the checkpoint under an idempotency key built from the session, the step, the tool, and a hash of the arguments, and have the tool skip an action whose key already completed. On resume, a recorded call with no result is the one to check against external state. A key built from the session and step alone would treat a different action, chosen by the resumed agent at the same step, as already done. This is the same idempotency pattern used in payment systems: apply it to agent tool calls.

**Session recovery flow:** On agent startup, check for an incomplete session for this user/task. If found, load the latest checkpoint, verify external state consistency (did the email actually send? did the file actually write?), and resume from the next step. If external state is inconsistent, fall back to the last known-good checkpoint. Module 03, Durable Execution and Side Effects treats the journal, the unknown outcome after a timeout, compensation, and durable execution engines in depth.

## Load Testing Methodology for AI Agents

Load testing AI systems differs fundamentally from load testing web APIs. A web API request takes 50ms; an agent session takes 5-60 seconds (or minutes for autonomous agents). Traditional tools configured for millisecond latencies produce misleading results.

**The challenge.** A conventional load test might spawn 1,000 concurrent requests and measure throughput. For agents, 1,000 concurrent sessions means 1,000 simultaneous LLM API calls (hitting rate limits immediately), 1,000 active WebSocket connections (if streaming), and potentially 10,000-50,000 LLM calls in total (each agent session makes 10-50 calls). The load test saturates provider rate limits long before it stresses the application.

**Locust/k6 configuration for agents.** Use long-lived "user" sessions that simulate realistic agent interactions: start a session, send a task, wait for progressive results (5-60 seconds), send a follow-up, wait again. Set think times between interactions to 5-30 seconds (not milliseconds). Ramp up slowly: add 1-2 concurrent users per minute, not 100 per second. Monitor provider rate limit responses (HTTP 429) as the primary saturation signal.

**What to measure.** Concurrent agent session capacity (how many simultaneous sessions before degradation), time-to-first-response under load, session completion rate under load (do agents start failing to complete tasks?), provider rate limit hit rate, memory consumption growth over time (agent state accumulates), and cost per session under load (does cost increase due to retries?).

**Concurrent session limits.** Determine your system's practical limit: start with 10 concurrent sessions, increase by 10, and observe when P95 latency exceeds SLA or session completion rate drops below 95%. This number, not requests-per-second, is the capacity metric for agent systems. Plan production capacity at 60-70% of this limit to handle bursts.

---

## Design Exercise: Deploying a Research Agent

A research agent takes a question, works for 5 to 40 minutes across web search, a document store, and two model providers, and delivers a report by email. Design its deployment: the request pattern from submission to delivery, the orchestration layer with its fallback chain and per-provider breakers, the checkpoints and idempotency keys that let a restarted worker resume without sending the email twice, the termination grace period, the release gates for each of the four surfaces, and the load test that sets its capacity.

A reviewer can tell the design works when submission returns a task identifier at once and progress streams to the user, when a worker restart resumes from the last completed tool call, when the email carries an idempotency key, when a provider outage moves traffic to a fallback that has had its own evaluation, and when capacity is stated in concurrent sessions at the P99 duration. The contrasting case is a classification endpoint that answers in under a second, where a synchronous call behind the orchestration layer is the whole design.

## Key Takeaways

1. **Pick the pattern from the operation.** Synchronous under 30 seconds, asynchronous with polling for anything longer, SSE when the user should see progress, and WebSocket only when the agent has to ask a question mid-run, since WebSocket costs sticky sessions or shared state.

2. **One orchestration layer owns provider choice, caching, breaking, timing, and failure.** Spread across call sites, those five give three retry policies and no answer to what each provider cost. Keep the circuit breaker per provider, since a global one turns one vendor's bad afternoon into your outage.

3. **An LLM system has four release surfaces: code, prompt, model version, and retrieval index.** Only the first is a binary, and the third can change without you acting when a provider updates an alias. Pin snapshot model identifiers, record the version with every stored response, and gate all four.

4. **Plan the canary window around the slow signal.** Error rate and latency surface in minutes and can drive automatic rollback, while a model that returns confident wrong answers at normal latency and cost surfaces in hours, through the evaluation pipeline in Module 11, Continuous Evaluation. Canary by user, and shadow before canary whenever the metric is quality.

5. **Agents break the assumptions of request serving.** A session runs for minutes to days, makes 1 or 50 model calls for the same nominal task, changes external state, and must not be killed mid-action. Checkpoint after every tool call, use idempotency keys so a resumed agent does not send the email twice, allow a termination grace period of 3 to 5 minutes, and plan capacity at P99.

6. **Size agent capacity in concurrent sessions.** Ramp a load test by 1 or 2 users per minute, read HTTP 429 as the real saturation signal, and plan production at 60% to 70% of the point where completion rate falls below 95%.
