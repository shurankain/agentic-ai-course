# Python Engineering for AI Systems: Projects, Typed Boundaries, Concurrency, Testing, and Operations

A Python component that calls a model is ordinary software with three extra hazards: a dependency that is slow, rate-limited, and nondeterministic; output that arrives as untrusted structured data; and tools that change the world on the model's say-so. Most of what keeps such a component working is engineering that predates language models: a pinned environment, validated boundaries, concurrency that cancels cleanly, tests that make no network calls, and one place where retries happen. This lesson teaches those practices as concepts that outlast any framework release. Tools appear as examples of a category, without versions, and the two code sketches use only the standard library.

## What an AI Component Adds to Ordinary Python Engineering

The decision this lesson addresses is how to build a Python service, worker, or batch job around model calls so that it survives production: what to pin, where to validate, how to run calls concurrently, how to test without a model, and where retries live. The inputs are the provider's request and token limits, the latency budget, the cost of a wrong output or a repeated side effect, the systems the component calls and is called by, and the team that will operate it.

The simplest credible baseline is a plain Python program: the provider's SDK or a thin adapter of your own, the standard library's asyncio for concurrency, validation at every boundary, and, when an agent is needed at all, a loop of a few dozen lines (Module 03, Agent Architectures). A framework earns its place when the work needs something expensive to build well, such as state that survives a crash or pauses for human approval, and Module 07, AI Frameworks Overview, gives the categories and what each costs. Everything below applies on both paths, since a framework moves these concerns into its configuration and leaves them in place.

## Project Engineering: Pinned Interpreter, Locked Dependencies, Gates in CI

Reproducibility starts below the application. Pin the interpreter version the project supports, declare dependencies in one manifest, with `pyproject.toml` as the standard place, and resolve them into a lockfile that records the exact version and hash of every package, transitive ones included. PEP 751, accepted in March 2025, standardized a lockfile format, `pylock.toml`, that different tools can read. An installer that checks the recorded hashes refuses any package whose content differs from the one locked, and pip's documentation says its hash-checking mode protects "against remote tampering and network issues". Build the runtime environment from the lockfile, in a container image referenced by digest where the deployment uses containers, so the image that passed the tests is the image that runs.

Linting and type checking are gates: they run in CI and fail the build. A type checker reads annotations before the code runs and catches a class of mistakes at exactly the boundaries this lesson cares about, such as passing a raw model reply where a validated object is expected. uv, Poetry, and pip-tools are examples of tools that resolve and lock dependencies, Ruff of a linter and formatter, and mypy and Pyright of type checkers. Choose one tool per category, pin it like any other dependency, and upgrade it on purpose.

Package the component the way it will run. Code used in the same process gets a library with a typed public interface, and everything else gets a service or worker image. A component that other teams import becomes their dependency, with the supply-chain duties described below.

## Typed Boundaries: Annotations, Validation, Domain Rules, and Authorization

Four different checks are easy to mistake for one another. Annotations state the intended types for a type checker, and the interpreter ignores them at runtime, so a model reply annotated as a shipping address is still whatever arrived. Runtime validation checks shape and types where data crosses a boundary, with a library such as Pydantic or with hand-written checks on dataclasses. Domain rules check values against the business: a refund no larger than the order, a delivery date after the order date, a currency the account supports. Authorization decides whether this caller may perform this action on this record, and it belongs to trusted code, outside anything the model produces. None of the four shows that an answer is correct, and Module 08, Validation and Error Handling, gives the levels from syntax to external checks.

Treat every model output and every tool argument as untrusted input, and validate it where it enters your code. Choose strict or coercing validation on purpose. A coercing validator turns the string "3" into the integer 3 and "true" into a boolean, which suits a web form and hides the difference between a well-formed model reply and a lucky one; strict mode rejects both and makes the failure visible. Represent alternatives as a discriminated union, for example a reply that is an answer, a clarifying question, or an escalation, each with a literal `kind` field, so code handles every case and an unknown case fails loudly. Version every schema that crosses a process boundary, accept the previous version while callers migrate, and never give an existing field a new meaning.

## Asynchronous Execution: Structured Concurrency, Cancellation, and Deadlines

Model calls spend most of their time waiting, so a component that makes many of them runs them concurrently, and concurrency brings four failures that show up under load: a batch that keeps calls running after one has failed, a timeout that never fires because something swallowed the cancellation, a burst that trips the provider's rate limit, a blocking call that freezes every other request. The standard library has a tool for each.

Structured concurrency ties the lifetime of tasks to a scope. `asyncio.TaskGroup`, added in Python 3.11, waits for every task it started. When one fails, the documentation says the remaining tasks "are cancelled and then waited for", and the failures are raised together as an exception group, which the caller handles with `except*` even when only one task failed (Python documentation, "Coroutines and Tasks"). No task outlives the code that started it, so no call keeps spending tokens after its result has stopped mattering. `asyncio.timeout`, also from 3.11, puts a deadline on a block: at the deadline it cancels the current task and raises `TimeoutError` outside the block.

Both mechanisms are built on cancellation, so cancellation has to propagate. The documentation says of `asyncio.CancelledError` that "in almost all situations the exception must be re-raised", and warns that task groups and timeouts "might misbehave if a coroutine swallows" it. Since Python 3.8 it derives from `BaseException`, so `except Exception` around a model call lets it through, while a bare `except` or `except BaseException` stops it. Code that catches it to clean up re-raises it.

Bound the parallelism to the provider's limits. A semaphore caps the calls in flight, and the cap comes from the account's request and token limits, shared among every process that uses the account, never from the number of records. For a very large batch, a fixed set of worker tasks reading from a bounded queue gives backpressure: producers wait while the queue is full, so memory and in-flight work stay flat however many records arrive. Module 01, Integration Patterns, covers rate limits, backoff with jitter, and the Retry-After header.

```python
import asyncio

async def classify_all(records, classify, max_in_flight=8, deadline_s=300):
    """Classify every record or fail as a unit: an error or the deadline cancels the rest."""
    limit = asyncio.Semaphore(max_in_flight)  # sized to the account's request and token limits
    results = {}

    async def one(record):
        async with limit:
            results[record.id] = await classify(record)  # a model call that may raise

    async with asyncio.timeout(deadline_s):    # Python 3.11+: TimeoutError at the deadline
        async with asyncio.TaskGroup() as tg:  # Python 3.11+: a failure cancels the siblings
            for record in records:
                tg.create_task(one(record))
    return results
```

The sketch creates one task per record, which is fine for thousands and wasteful for millions, where the queue of workers takes over.

Keep blocking calls off the event loop. A synchronous database driver, a large file read, or a slow library call inside a coroutine stops every other coroutine until it returns, and asyncio's debug mode logs any callback that takes longer than 100 milliseconds. `asyncio.to_thread` runs such a call in a worker thread, and the documentation notes that because of the global interpreter lock it "can typically only be used to make IO-bound functions non-blocking". CPU-bound work, such as parsing large documents or computing embeddings locally, is a different problem from waiting on the network, and the documentation recommends a process pool for it. Python 3.13 added an experimental free-threaded build, and 3.14 made it officially supported and still optional, so threads can run CPU-bound Python in parallel only on that build, and only while every extension module the work loads supports it, since one that does not re-enables the lock.

## Application Integration: Services, Workers, and a Callable Component

Decide first whether the component is a service that answers requests or a worker that consumes jobs. A request with a person waiting needs streaming and a tight deadline. A batch of documents needs a queue, a checkpoint per item, and no deadline shorter than the slowest legitimate job.

Streaming returns tokens as they arrive, and when the client disconnects, the component cancels the model call, because the tokens are billed whether or not anyone reads them. Authenticate every caller, call other systems with credentials scoped to what the component needs, and read secrets from the environment or a secrets manager, never from code or prompts. Open a database session per unit of work and never hold a transaction open across a model call: a call that takes half a minute holds a connection and its locks for half a minute, and a burst of slow calls exhausts the pool. Shut down gracefully by stopping intake, letting in-flight items finish or checkpoint within a deadline, then cancelling the rest and releasing their leases, so a deployment neither drops nor duplicates work.

A component that another system calls needs a contract that survives both sides changing. Publish a versioned schema for requests and replies. Accept an idempotency key with every request that has an effect and store the result under it, so a caller's retry returns the stored result instead of acting twice (Module 19, Production Agent). Accept the caller's deadline and pass the remaining time downstream. Propagate trace context, the W3C `traceparent` header, so that one trace covers the caller, the model calls, and the tools (Module 12, Tracing and Logging). Carry the end user's identity apart from the calling service's, so authorization can check both.

## Testing Without Model Calls

Unit tests make no model calls. A test that calls a provider is slow, costs money, fails when the network does, and passes or fails by chance, so it cannot gate a merge. Production code depends on a narrow interface, and tests supply a test double that implements it.

Two kinds of double cover most needs. One fills every tool argument and every output schema with valid placeholder values, which exercises the plumbing: dispatch, validation, persistence, and the path the code takes on each kind of reply. The other replays scripted replies, including a malformed one, a refusal, a tool call with a wrong argument, and a timeout, which exercises the decisions the code makes about each. Agent frameworks ship doubles of both kinds. In Pydantic AI's documentation, one test model calls every tool and "tries to generate data that satisfies the JSON schema" of each, another answers with a function the test supplies, and a global setting blocks requests to real models; LangChain ships fake chat models that return scripted replies in order. The pattern itself needs no framework:

```python
from typing import Protocol

class ChatModel(Protocol):
    async def complete(self, messages: list[dict]) -> str: ...

class ScriptedModel:
    """Test double: returns scripted replies in order and records every request."""

    def __init__(self, replies: list[str | Exception]) -> None:
        self.replies = list(replies)
        self.requests: list[list[dict]] = []

    async def complete(self, messages: list[dict]) -> str:
        self.requests.append(messages)
        if not self.replies:
            raise AssertionError("unexpected model call")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply  # script a timeout or a rate-limit error
        return reply
```

Production code takes any `ChatModel`, a provider adapter implements the same protocol, and a test hands the code a `ScriptedModel` with a malformed reply, a valid one, and a `TimeoutError`. It then asserts that the code rejected the first, accepted the second, and reported the third as a failure, and it reads the recorded requests to check what the code sent. Make the suite fail on any real network call, so that a missing double shows up as an error instead of a bill.

Contract tests check the boundary with the provider without calling it on every run. Record real responses once, keep them as fixtures together with the model and SDK version that produced them, and test the parser and the validator against them, including the error shapes the provider documents. Tools get the same treatment: each one is tested alone, permission checks included, before any model drives it.

Offline checks and live evaluations are different instruments. The offline suite runs on every change, is deterministic, and gates merges. Live evaluations call real models on a schedule or before a release, are opt-in, carry a budget, record the model and SDK versions, and report a distribution over repeated trials, since one live run is one sample (Module 11, Continuous Evaluation, and Module 11, Evaluating Context Interventions). Offline success does not establish live quality, and a passing live run does not replace offline coverage.

## Operations: One Retry Layer, Budgets, and Recovery

Put retries in one layer and know which layer that is. Provider SDKs already retry transient failures. The official OpenAI and Anthropic Python SDKs each documented the same policy: certain errors are "automatically retried 2 times by default, with a short exponential backoff", covering connection errors, request timeouts, conflicts, rate limits, and server errors, with a setting to change or disable it (SDK documentation, as read in November 2026). A loop in the application around such a client multiplies the attempts. An SDK that makes up to three attempts inside an application loop of three can reach the provider nine times for one logical request, and a framework that retries on validation errors adds more. A request that timed out on the client may still have run, and been billed, on the server.

A retry around a tool call is worse, because it repeats the call's effect unless the call is idempotent, and a timeout after a write is an unknown outcome whose state is checked before any retry (Module 13, Deployment Strategies). A validation failure sent back to the model for correction is also a retry, one that costs a full round of tokens, so it counts against the same budget.

Budgets are enforced in code: tokens, cost, steps, tool calls, and wall time, per request and per run, with the component stopping and reporting when one runs out. A limiter shared by every task in the process keeps the component under the provider's rate limits before the provider has to refuse. State that matters outlives the process, in a store with a checkpoint per finished step, so that recovery resumes instead of starting over. Traces and logs pass through redaction before they leave the process (Module 12, Tracing and Logging). Dependency upgrades are planned work: read the release notes, run the offline suite and a live evaluation, and expect a client library's major version to change defaults such as timeouts and retry counts.

## The Agent Stack in Four Layers

An agent built in Python sits on four layers, and each changes on its own schedule. Model clients send requests and parse replies for one provider or many. Harness SDKs run a whole agent loop, with tools, permissions, sandboxes, and sessions. Orchestration frameworks make control flow an explicit graph, with state and checkpoints. Protocols and serving engines sit underneath: MCP for tools, A2A between agents, and the engines that run models (Modules 05 and 17). Module 07, AI Frameworks Overview, sorts the frameworks themselves and estimates the cost of leaving one.

Two distinctions separate frameworks that look alike in a feature list. The first is between saving one run and sharing memory across runs. LangGraph's documentation, for example, describes a checkpointer that "saves a snapshot of graph state at each super-step, organized into threads", and separately stores that persist data "for long-term, cross-thread memory". A checkpoint lets one run resume, while a shared store is memory, with every question memory raises about scope, staleness, and who may read it (Module 03, Memory Systems).

The second distinction is between a durable execution engine and the persistence of finished steps. Pydantic AI's documentation puts it as "durability is not storage". Its integrations with engines such as Temporal, DBOS, and Prefect keep one run alive through a crash, with journaled model and tool calls, and retry the call that was in flight. Its step persistence saves finished steps so that a run can be resumed or forked later, does not retry the step that was in flight, and leaves it to your code to decide whether redoing that step is safe. Either way a non-idempotent tool stays unsafe to repeat: the engine's retry repeats it, and with persistence alone the decision to redo it falls to your code. Temporal's own documentation asks for idempotent activities for that reason.

The same patterns recur across Python, Java, TypeScript, and Kotlin frameworks under different names, and a team reviewing a framework in any of them can look for the pattern instead of the API.

| Pattern | What it does | What to check in any language |
|---|---|---|
| Typed agent | Declares an agent's inputs, output, and dependencies as types and validates the model's output against them | Whether validation is strict or coercing, and whether a failure raises or silently resends to the model |
| Tool contract | Derives a tool's schema from a typed function signature and validates arguments before the call | Whether the schema carries domain constraints or only types, and where authorization is checked |
| Interceptor around a model call | Middleware that sees each request and response, for logging, redaction, caching, retries, and guardrails | Whether it runs once per model call or once per agent turn, and whether it sees tool calls at all |
| Interceptor around each tool call | A hook before and after each tool execution, for permission checks, argument rewriting, and audit | Whether it runs in trusted code outside the model's control and can block the call |
| Memory | Message history and longer-lived stores behind one interface | What is kept per run, what is shared across runs, and who can read it |
| Graph | Control flow as nodes and edges with state and checkpoints | Whether resuming replays side effects, and whether a checkpoint covers one run or many |

Languages differ in where the types stop. In Python and TypeScript, static types disappear at runtime, so a typed agent needs a validation library at the boundary. On the JVM, a deserializer maps output onto declared classes and may coerce values depending on its configuration, so strictness is a setting to check there as well.

## Constrained Decoding Is a Serving Mechanism

Constrained decoding makes output match a grammar by construction. At each sampling step the serving engine masks every token that would break a JSON schema, a regular expression, or a context-free grammar, so the model can produce only text the grammar accepts. It guarantees syntax and schema shape, except when generation stops at the token limit and cuts the output short. It guarantees nothing about the values, as Module 08, Structured Output Techniques, explains.

Engines differ in which schemas they can enforce. JSONSchemaBench collected 9,558 JSON schemas from real sources, among them GitHub repositories, function-calling data, and Kubernetes configurations, and measured the share of each split that an engine could enforce, using a 1B-parameter model with greedy decoding and one run per schema (Geng et al., "JSONSchemaBench: A Rigorous Benchmark of Structured Outputs for Language Models", arXiv 2501.10868 v3, February 2025; benchmark result, preprint). On the hardest GitHub schemas, coverage ran from 0.03 for Outlines to 0.41 for Guidance, with llama.cpp at 0.39, XGrammar at 0.28, and OpenAI's API at 0.09. On the function-calling schemas, every engine covered between 0.86 and 0.96. The paper reads the closed APIs' low figures as support for only the subset of JSON Schema they can enforce reliably, and calls those rows not directly comparable. Six of the nine authors were at Microsoft, and the benchmark is hosted by the organization that builds Guidance, which led most cells. What the table supports is the point that outlasts any engine release: coverage depends on the engine and on the schema.

Test the schemas you actually use against the engine you actually run, keep each schema inside the subset that engine supports, and check the values whatever it guarantees. The paper separates three ways an engine can fail a schema: it rejects the schema or runs out of time compiling it, it over-constrains and blocks outputs the schema allows, or it under-constrains and lets through outputs the schema forbids. A test on your own schemas shows which, and the last is the reason to validate output even under constrained decoding.

## Beyond Model Calls: The Computational Repertoire

Python's larger role in AI systems is everything around the model, and many requests are better served with no model call at all (Module 03, Problem Framing and Baselines). The table maps that work to the lessons that teach it.

| Need | Practice | Where the course covers it |
|---|---|---|
| Data transformation | Explicit schemas, joins, missing values, units, and timestamps; exact arithmetic with `decimal` for money; row counts and provenance at each step | Module 03, Problem Framing and Baselines (data work); Module 11, Data Validity and Uncertainty (evidence record) |
| Predictive baselines | A supervised baseline with preprocessing fitted inside validation and splits that match deployment, with scikit-learn as the reference | Module 03, Problem Framing and Baselines; Module 11, Data Validity and Uncertainty |
| Decisions under uncertainty | Calibration, thresholds set from error costs, and review capacity | Module 11, Data Validity and Uncertainty |
| Constrained computation | Decision variables, hard constraints, objectives, and the solver's status, with a solver such as OR-Tools | Module 03, Problem Framing and Baselines (optimization) and Module 03, Planning (solver-assisted planning) |
| Experiments | Written hypotheses, parameterized runs, held-out data, and stored result artifacts | Module 11, Continuous Evaluation; Module 11, Evaluating Context Interventions |
| Integration | Typed contracts, bounded asynchronous work, persistence, and failure handling | This lesson |

Notebooks are for inspection. Transformations, splits, and evaluations live in modules and scripts that run from a clean environment with recorded data versions and seeds, so a result does not depend on the order in which cells ran. None of this path needs a GPU.

## Supply Chain as Practice: Pins, Hashes, and Provenance

Every dependency is code that runs with the component's credentials, so a pin has to be checked as well as recorded. Lock direct and transitive dependencies with hashes the installer verifies, reference container images by digest, and pin CI actions by full commit hash or through the CI system's own lockfile where it has one. A tag is a claim that can move. In March 2025 an attacker repointed the version tags of the tj-actions/changed-files GitHub Action to a malicious commit that wrote CI secrets into build logs (CVE-2025-30066), and workflows that referenced those tags ran it. Docker's documentation calls a digest an "immutable identifier" and calls image tags "mutable". Module 03, Code Generation Agents, separates a pin that is a claim from a verification that is a check.

Verify provenance where the index offers it, and know what it shows. PEP 740, accepted in July 2024, lets PyPI carry attestations that bind a distribution's digest to the identity that published it, such as a CI workflow registered as a Trusted Publisher. PyPI's documentation states the limit: "An attestation will tell you where a PyPI package came from, but not whether you should trust it." A publishing workflow that an attacker controls produces valid attestations for whatever it publishes.

AI tooling is a target, because it holds API keys and runs with developer credentials. On March 24, 2026, two malicious releases of LiteLLM, a widely used multi-provider client, were on PyPI for about 40 minutes. The later one installed a `.pth` file, which the interpreter processes at every start, so its payload ran in any Python process in that environment, whether or not the process imported LiteLLM. LiteLLM attributed the compromise to the Trivy scanner, an unpinned dependency of its CI security workflow, and said its release credentials had sat in the environment as static secrets. On October 21, 2026, a second compromise came through LiteLLM's own release pipeline. Maintainer tokens had been stolen by way of an administrative key leaked in a public commit months earlier, and with them the attackers overrode branch protection, approved the release gate, and published a release to PyPI and to Docker registries whose `.pth` and `sitecustomize.py` files installed a credential stealer and a loader for remote code. It was live for about two hours, and LiteLLM's follow-up noted that the artifacts carried valid Trusted Publishing provenance (LiteLLM's incident posts of March 24 and October 21, 23, and 30, 2026; Module 14, Agent Security).

The practices that follow are ordinary ones. A lockfile with verified hashes keeps a running deployment on the release it tested, although it does not protect a team that updates its lock during the window, which is why lock updates go through review. A short cooldown before adopting a new release leaves time for a compromise to be caught, and in both compromises above the malicious releases were removed within about two hours. CI credentials are short-lived and scoped to one job, and a tool that holds API keys gets the narrowest keys that work.

## Design Exercise: A Python Component Inside a Java System

An existing Java support service owns customers, permissions, and ticket state. A Python batch component reads a quarter's tickets, extracts issue categories with the evidence for each, checks that every ticket was processed, and computes the counts in code. A bounded agent investigates the tickets the extractor could not classify, under a step and cost budget, and proposes categories for a person to accept. Design the boundaries between them.

Trace five things across every hop, from the Java service to the Python job, from the job to the model provider and the agent, and back: the identity of the end user and of each calling service, the deadline and the time remaining, the trace context, the schema version of each message, and an idempotency key for every write back into the Java service. Specify what the Python component may read and write, and enforce it in the Java service, outside any prompt. State the failure behavior when the provider rate-limits the batch, when the job is killed halfway, and when the agent's budget runs out.

Then compare the single-language alternative, a Java batch job that calls the model API directly, and name the facts that would make it the better choice, such as a small batch, no analysis beyond counting, and a team that operates only the JVM. Bring in a Rust worker only after a measured need, for example a parsing step that a profile shows dominating the batch time and a Rust implementation measured faster on the same input. A reviewer checks that every write carries an idempotency key, that cancellation and deadlines propagate, that the counts come from code and cover every ticket, and that the design uses the agent only where the extractor failed.

## Key Takeaways

1. **An AI component is ordinary software with three extra hazards:** a slow, rate-limited, nondeterministic dependency, untrusted structured output, and tools with side effects. The baseline is plain Python with the provider's SDK, asyncio, and validation at every boundary.
2. **Reproducibility is pinned and locked.** Pin the interpreter, lock every dependency with hashes the installer verifies, reference images by digest, and make linting and type checking fail the build.
3. **Annotations, validation, domain rules, and authorization are four different checks.** Validate model output and tool arguments where they enter, choose strict over coercing validation for model replies, use discriminated unions, and version schemas.
4. **Concurrency is structured and cancellable.** A task group cancels the siblings of a failed task, a timeout gives the batch one deadline, cancellation propagates instead of being swallowed, and a semaphore or a bounded queue sizes the work to the provider's limits.
5. **Blocking and CPU-bound work stay off the event loop:** threads for blocking I/O, processes for CPU-bound work, and threads for CPU-bound Python only on a free-threaded build whose extensions all support it.
6. **A callable component carries its contract:** a versioned schema, idempotency keys for writes, the caller's deadline, trace context, and the end user's identity apart from the service's.
7. **Unit tests make no model calls.** Use a double that fills schemas and one that replays scripted replies, record contract fixtures with their versions, and keep opt-in live evaluations apart from the offline gate.
8. **Retries live in one layer.** Provider SDKs already retry, so a second loop multiplies attempts and a retry around a tool repeats its effect; validation retries spend tokens against the same budget.
9. **Checkpoints, shared stores, durable engines, and step persistence are four different things.** Know which one a framework provides, and keep tools idempotent whichever it is.
10. **Most of Python's value lies around the model.** Data transformation, baselines, decisions under uncertainty, solvers, and reproducible experiments need no GPU and often no model call, and the supply chain is pinned, hashed, and verified for what provenance shows.
