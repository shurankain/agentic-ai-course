# AI Frameworks Overview

Frameworks for LLM applications and agents change faster than any other layer of an AI system. Between October 2025 and October 2026, Microsoft named one successor for both of its agent frameworks and marked one of them archived, OpenAI removed its Assistants API and announced the shutdown of its hosted Evals platform, Agent Builder, and reusable prompts API, and Google moved individual users of its terminal agent to a different product with a month's notice. A framework picked for its popularity can be superseded before the system built on it reaches production.

This lesson covers the parts of the choice that stay valid: the kinds of framework and what each buys and costs, how to evaluate a candidate, and how to estimate the cost of leaving it. The other lessons in this module study individual frameworks as design cases, each for the pattern it embodies: typed AI services in LangChain4j, an interceptor chain around the model call in Spring AI, a kernel with plugins in Semantic Kernel, composable function transformations in JAX, and a model-driven loop with a gateway that mediates tools and policy in AWS Strands Agents. Each case also covers how to evaluate the framework and how to leave it, and tells its status as dated history, because versions and class names change faster than the patterns. Module 04, MAS Frameworks compares orchestration frameworks in depth, and Module 05 covers the protocols that let a system change frameworks without rewriting its tools.

---

## Framework Categories

Frameworks differ most in how much of the system they decide for you. The table runs from the thinnest layer to the thickest.

| Category | What it gives you | What it costs | Examples |
|----------|-------------------|---------------|----------|
| Model clients | One call shape for one provider or many, with streaming, retries, and parsed tool calls | Little; the agent loop and its state stay your code | The provider SDKs of OpenAI, Anthropic, and Google; portable clients such as LiteLLM, and the model interfaces of LangChain, LangChain4j, and Spring AI |
| Building blocks | Document loaders, text splitters, retrievers, vector store adapters, prompt templates | Abstraction over steps that are often a few lines of code, and upgrades that move those abstractions | LangChain, LlamaIndex, Haystack |
| Agent harnesses and SDKs | A tested agent loop with tool calling, handoffs between agents, guardrails, tracing, and sessions | The harness's assumptions: hosted tools and built-in tracing often work fully only with one vendor's models | OpenAI Agents SDK, Claude Agent SDK, Google ADK, Pydantic AI, Strands, smolagents |
| Orchestration graphs | Explicit state, branches and cycles, checkpoints, and pauses for human approval | The steepest learning curve, and the graph becomes the architecture | LangGraph; the workflow layer of Microsoft Agent Framework |
| Role-based multi-agent frameworks | Agents defined by role, goal, and task, run in sequence or under a manager agent | Less control over the flow than a graph | CrewAI |
| Managed agent services | A hosted runtime for sessions, sandboxes, identity, and monitoring | Data residency, lock-in, and dependence on the provider keeping the product | The agent services of AWS, Google Cloud, and Microsoft Azure; OpenAI's Agents API |
| Low-code and visual platforms | A visual editor, prebuilt integrations, flows that non-developers can change, and self-hosting on some platforms | Logic kept in the platform's own format, with weaker testing, review, and version control | n8n, Make, Zapier, Dify |

Two layers sit under every category and last longer than any of them. One is the protocols, such as MCP for tools and A2A for calls between agents. The other is the serving engines that run models (Module 17, Inference Architecture). A framework that speaks the protocols can be swapped without rewriting the tools behind them.

Some harnesses were extracted from products. The Claude Agent SDK packages the harness behind Claude Code as a library, and Anthropic renamed it from Claude Code SDK in September 2025. OpenAI's Agents API, launched in public beta in September 2026, offered the harness behind Codex as a hosted service.

---

## Three Levels of Build Choice

The build decision has three levels. At the lowest, call a model API and write the agent loop yourself. In the middle, run an open-source harness or SDK on your own infrastructure. At the top, rent the harness as a service and let the provider manage sessions, compaction, subagents, and sandboxes. Each step up trades control for less operations work. The top level also decides where data lives, so check where the service runs before choosing it: OpenAI's Agents API kept data in the US only at launch.

A hand-written loop is often enough. Its core sends the messages and tool definitions, runs the tool calls the model returns, appends the results, and repeats until the model answers or a step limit stops it (Module 03, Agent Architectures). A framework earns its place when the system needs something expensive to build well: state that survives hours of work and a crash, approval steps for people, tracing across many agents, or dozens of integrations. Either way the component around the loop needs the same engineering, and Module 07, Python Engineering for AI Systems, covers it for Python: locked dependencies, typed boundaries, structured concurrency, tests without model calls, and a single retry layer.

---

## What a Framework Buys and What It Costs

A framework saves code on problems many teams share: provider integration, streaming, tool-call parsing, retries, checkpoints, and tracing. It charges for that in four ways.

The first is churn. Agent frameworks shipped new versions every few weeks in 2025 and 2026; LangChain4j, for example, published five minor releases between mid-August and late October 2026. Pin versions, read the release notes before an upgrade, and budget time for it.

The second is abstraction that leaks. When a call fails, the error passes through the framework's layers, and debugging needs knowledge of the provider's API as well as the framework's.

The third is the framework's built-in assumptions. A harness designed around one provider's API runs other providers' models with fewer features, and a framework's state model becomes the application's state model.

The fourth is exit cost, the subject of the next section.

Features that make up for a weakness of current models age fastest. Semantic Kernel's planners had the model compose a plan over the available functions before calling them. Once models called functions reliably on their own, Microsoft announced in July 2024 that it would retire its function-calling stepwise planner in favor of plain function calling, which did the same work with fewer tokens and more control, and it later removed the planners from Semantic Kernel. Before adopting a framework feature, ask whether it does something the model cannot yet do, and expect it to be replaced once the model can.

---

## Exit Cost: What Changes If the Framework Disappears

Exit cost is the work needed to replace a framework or a hosted product when it is archived, repriced, or withdrawn. Estimate it before adoption with two questions: what does the system store in the framework's or the vendor's format, and how much code calls the framework's API directly?

Four such changes from 2025 and 2026 show where the work falls.

| When | What happened | What users had to move |
|------|---------------|------------------------|
| August 2025 to August 2026 | OpenAI deprecated the Assistants API, in beta since November 2023, and removed it on August 26, 2026, one year later, with the Responses and Conversations APIs as the replacement | Assistants and conversation threads stored on OpenAI's side |
| October 2025 to October 2026 | Microsoft named Microsoft Agent Framework the successor of both AutoGen and Semantic Kernel. It put AutoGen into maintenance mode and promised critical fixes for Semantic Kernel for at least a year after Agent Framework's general release, which came in April 2026. In October 2026 it marked AutoGen archived, with no further bug or security fixes | Agent code written against either framework's API |
| May to June 2026 | Google announced on May 19 that Gemini CLI would give way to Antigravity CLI. On June 18 Gemini CLI stopped serving free, Google AI Pro, and Ultra accounts, while organizations with Gemini Code Assist licenses or paid API keys kept access | Scripts and CI jobs that ran Gemini CLI under individual accounts, with one month's notice |
| June 2026 | OpenAI announced the shutdown of its hosted Evals platform, Agent Builder, and reusable prompts API, eight months after it launched Agent Builder. It pointed Evals users to Promptfoo, an open-source tool, and told prompt users to move prompt text into their own code | Evaluation datasets and graders, visual agent workflows, and stored prompt objects |

Sources: OpenAI's API deprecations page, entries for the Assistants API (August 2025) and for Evals, Agent Builder, and reusable prompts (June 3, 2026); the AutoGen repository README, revisions of October 2, 2025 and October 16, 2026; Microsoft's Agent Framework blog post "Semantic Kernel and Microsoft Agent Framework" (October 7, 2025); Google Developers Blog, "An important update: Transitioning Gemini CLI to Antigravity CLI" (May 19, 2026), and the Gemini CLI team's notice of June 18, 2026.

Notice ranged from one month to a year. In each case the migration work was whatever the application had stored in the vendor's format or written against its API.

Practices that keep exit cost low:

- Keep prompts, tool definitions, evaluation datasets, and graders in your own repository, in plain formats.
- Keep conversation and agent state in your own store, or export it on a schedule when a service holds it.
- Put a thin interface of your own between business logic and the framework, so a replacement touches one module.
- Use standards where they exist: MCP for tools and OpenTelemetry for traces.
- Watch a project's status signals: a successor announcement, a maintenance-mode or archive banner in the README, release activity that stops.

---

## How to Evaluate a Framework

First decide whether the task needs an agent at all. A fixed workflow with one or two model calls costs less to build, test, and run, and many tasks fit one. When an agent is justified, check the candidate against these criteria.

| Criterion | What to check |
|-----------|---------------|
| Control flow and state | Whether the task needs explicit branches, checkpoints, and resumption, which a graph gives, or can let the model choose the next step in a loop |
| Provider neutrality | Which features work only with one vendor's models, hosted tools, or tracing service |
| Observability | Whether traces export in OpenTelemetry format and record tool inputs and outputs, token counts, and cost |
| Testability | Whether an agent runs against a fake model, a recorded run can be replayed, and tools can be tested alone |
| Security | How tool permissions are enforced, where generated code runs, how secrets reach tools, and how the project has handled its past vulnerabilities |
| Maintenance | Who maintains it (one company, a foundation, or volunteers), how often its API breaks, and whether it publishes migration guides |
| Exit cost | What it stores in its own format and how much of your code would touch its API |

---

## Choosing by Situation

| Situation | Start with | The choice changes when |
|-----------|-----------|-------------------------|
| One agent, a few tools, one provider | The provider's SDK or a light harness; write the loop yourself while it stays small | Runs last hours, need approval pauses, or must survive restarts: a graph framework with checkpoints then repays its learning curve |
| Retrieval over documents | A building-block library for loaders, splitters, and vector store adapters | The corpus is one static index with simple queries: a vector database client and a prompt are enough, and fewer layers are easier to debug |
| Several agents with clear roles | A role-based framework for the fastest working prototype | The flow needs conditional branches, cycles, or reproducible runs: a graph gives that control (Module 04, MAS Frameworks) |
| A team committed to one language and platform | A framework native to it, for example LangChain4j or Spring AI on the JVM, Microsoft Agent Framework on .NET, the Vercel AI SDK or Mastra in TypeScript | The agent runs as a separate service: its language can follow the best harness, and the platform calls it over an API or a protocol |
| Business users automating workflows | A low-code platform, self-hosted where data cannot leave the company | A flow becomes business-critical, branches heavily, or needs code review: move it to code |
| Prompts to tune against labeled examples | A programmatic optimizer such as DSPy | No metric exists to optimize against, so the optimizer has nothing to climb |
| A team short of operations capacity | A managed agent service | Data residency or retention rules exclude the provider's regions or terms |

---

## Programmatic Prompt Optimization: DSPy

DSPy, from Stanford NLP, treats prompts as parameters of a program and tunes them against a metric. A developer declares signatures (the inputs and outputs of each step) and composes modules, and an optimizer searches for the instructions, demonstrations, or fine-tuned weights that raise the metric on a training set.

DSPy has no single default optimizer. Its documentation frames the choice by the bottleneck (instructions, demonstrations, or weights), the compute budget, and the shape of the metric. GEPA (Genetic-Pareto; Agrawal et al., arXiv 2507.19457, ICLR 2026) reflects in natural language on execution traces and reads textual feedback returned by the metric. COPRO and MIPROv2 treat the metric as a single number, and on the same budget they can do better than GEPA when the metric returns no feedback.

DSPy also implements Recursive Language Models (Zhang, Kraska, and Khattab, arXiv 2512.24601) as `dspy.RLM`. The long input stays in a Python REPL as variables, the model sees only their names, types, and short previews, and it writes code to inspect them and calls a sub-model on the pieces it selects. Module 02, Context as Computation covers when recursion helps and when it hurts. Module 02, Prompt Optimization covers the optimizers in more depth.

---

## Red Flags When Choosing

- Choosing the most popular option. Stars and downloads measure attention and lag a project's status: on November 2, 2026, the AutoGen repository, marked archived in mid-October, had about four times as many GitHub stars as Microsoft Agent Framework, its successor.
- Unnecessary complexity. A graph or multi-agent framework around a single-agent chatbot adds layers to learn and debug and buys nothing.
- Too little abstraction. A long-running multi-step agent built straight on a model API means rebuilding checkpoints, retries, and tracing by hand.
- No operations story. A framework without tracing, metrics, and logs leaves production failures invisible.
- State you cannot export. Threads, prompts, or workflows that live only in a vendor's store become migration work on the day the product changes.
- A feature that only fills a gap in the models of its day. Expect it to be replaced when the models close the gap.

---

## Key Takeaways

1. Choose a framework by the task's control flow, state, and operating needs. Stars and downloads measure attention and lag a project's status.

2. Frameworks fall into categories by how much of the system they decide: model clients, building blocks, agent harnesses, orchestration graphs, role-based multi-agent frameworks, managed services, and low-code platforms. Each one buys different work and costs different lock-in.

3. A hand-written loop over a model API is often enough. Adopt a graph framework when runs need checkpoints, resumption, and approval pauses.

4. Exit cost is the criterion that survives churn. Keep prompts, tools, state, traces, and evaluation data in formats you own, and put a thin interface between business logic and the framework.

5. In 2025 and 2026 frameworks and hosted products were superseded, archived, and withdrawn with notice of one month to a year: AutoGen, OpenAI's Assistants API and Evals platform, and Gemini CLI for individual accounts among them.

6. Features that make up for a model weakness age fastest. Semantic Kernel's planners gave way to plain function calling once models called functions reliably.

7. Protocols outlive frameworks. MCP for tools and OpenTelemetry for traces let a system replace its framework without rewriting its integrations.
