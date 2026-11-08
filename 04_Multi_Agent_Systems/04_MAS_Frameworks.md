# Frameworks for Multi-Agent Systems

## Why Frameworks Are Needed

Building a multi-agent system from scratch is a large-scale undertaking. You need to implement inter-agent communication mechanisms, lifecycle management, task routing, error handling, state persistence, observability, and much more. Each of these components requires careful design and debugging.

Frameworks for multi-agent systems take on this infrastructure work. They provide ready-made abstractions for creating agents, proven interaction patterns, and tools for debugging and monitoring. Developers can focus on the business logic of their agents without reinventing basic coordination mechanisms.

Choosing a framework is an important architectural decision. Different frameworks make different trade-offs between simplicity and flexibility, between feature completeness and ease of adoption.

## Formal Framework Selection Criteria

### Evaluation System

**Expressive Power:** which MAS patterns can be expressed? Try implementing supervisor, handoff, debate.

**State Management:** how is state managed between agents? Explicit vs implicit, persistence.

**Error Handling:** built-in error handling mechanisms. Retry, fallback, timeout policies.

**Observability:** tracing, logging, metrics. Integration with LangSmith, OpenTelemetry.

**Testability:** how to test agents? Unit tests, mocking, replay.

**Learning Curve:** adoption difficulty. Time to first working system.

**Production Readiness:** readiness for production. Stability, community, documentation.

### Quantitative Evaluation

Framework Score is calculated as the sum of products of criterion weight and framework score per criterion, divided by the sum of weights. Weights depend on the use case. For a prototype, Learning Curve matters more (weight 10); for enterprise, Error Handling, Observability, and Production Readiness are critical (weights 9-10); for research, Expressive Power is key (weight 10).

### Decision Tree

Start with the question: is precise coordination with checkpoints needed? If yes, choose LangGraph. If no, check whether simple handoff-based routing is sufficient. If yes, choose OpenAI Agents SDK. If no, check whether the roles are simple. If yes, choose CrewAI. If no, choose Google ADK or Microsoft Agent Framework.

## LangGraph: Graph-Oriented Orchestration

LangGraph is an extension of LangChain designed for building complex, multi-step agent systems. The central idea is representing the system as a directed graph where nodes are operations (LLM calls, tools, conditions) and edges are transitions between them. LangChain also sells managed deployment for LangGraph applications, with persistence, streaming, and a studio interface for debugging.

### Graph Philosophy

Why graphs? Traditional chains in LangChain are linear: one step follows another. But real agent systems are rarely linear. An agent may return to a previous step for clarification. Multiple agents may work in parallel. The decision about the next step may depend on the result of the current one.

A graph naturally expresses these nonlinear flows. Cycles in the graph allow an agent to iterate until a result is achieved. Branches allow routing to different handlers depending on conditions. Parallel paths allow multiple agents to work simultaneously.

### State as a First-Class Entity

A key feature of LangGraph is explicit state management. The graph state is a data structure that is passed between nodes and accumulates information as execution progresses. Each node receives the current state, executes its logic, and returns state updates.

This approach makes the system inspectable and debuggable. You can save the state at any point and resume execution from the same place. You can inspect the state change history and understand how the system arrived at the current result.

### Internal Architecture

**Execution model:** LangGraph runs a graph by message passing in discrete super-steps, a model its documentation says was inspired by Google's Pregel. The nodes that receive new state in a step run, in parallel where the graph allows. Their updates are merged into the shared state through reducers, and edges, some of them conditional on that state, choose the nodes for the next step. Execution ends when no node has input left. The node-and-edge structure can be drawn and inspected like a state machine. The state itself is arbitrary data and the nodes call models, so the graph limits which transitions can happen, while the results stay as variable as the models inside it.

**Checkpoint Mechanism:** LangGraph supports a checkpoint mechanism for failure recovery. Each checkpoint contains the current graph state, the active node name, transition history, and a timestamp. Saving occurs automatically after each node execution.

Checkpointing advantages: Resume after crash (the system automatically continues from the last saved point), Time travel debugging (you can return to any checkpoint for analysis), Fork execution (continue execution from one point along several different paths), Human-in-the-loop (pause execution, modify state manually, continue).

**Reducers for state management:** when concurrent state updates occur (when multiple nodes try to modify the same field), LangGraph uses reducer functions. Instead of simply overwriting a value, the reducer defines the logic for merging old and new values. For example, for a message list, the reducer does not replace the entire list but appends new messages to the existing ones.

### Production Deployment Patterns

**Checkpointing for resumability.** Production agents crash: providers time out, memory limits are hit, infrastructure fails. LangGraph's checkpoint mechanism means a crashed agent resumes from the last completed node, not from scratch. For a multi-hour research agent, this is the difference between losing 2 hours of work and losing 5 minutes. Checkpoints are stored in PostgreSQL (production) or SQLite (development).

**Human-in-the-loop gates.** Insert a node that pauses execution and waits for human approval. The graph state is persisted, the human reviews, approves or modifies, and execution continues. This is essential for high-stakes agent decisions: financial transactions, content publication, infrastructure changes. The pattern: agent proposes, then human reviews, then agent executes.

**Multi-agent handoffs via subgraphs.** LangGraph supports nested graphs: a node in the outer graph invokes a complete inner graph. This enables composable multi-agent systems where each agent is a self-contained graph. The outer graph handles orchestration; inner graphs handle domain logic. This is the recommended pattern for production multi-agent systems on LangGraph.

### When to Use

LangGraph is the right choice when you need: precise control over execution flow (conditional branching, cycles, parallel paths), state persistence and resumability (checkpointing), human-in-the-loop workflows, or granular observability (LangSmith integration). It is the most expressive multi-agent framework but has the steepest learning curve.

## AutoGen: Multi-Agent Dialogue from Microsoft

AutoGen is a framework from Microsoft Research that focuses on conversational agents, agents that interact with each other through natural dialogue. Microsoft put AutoGen into maintenance mode in October 2025, when it named Microsoft Agent Framework as the successor of both AutoGen and Semantic Kernel, and in October 2026 it marked the project archived, with no further bug or security fixes (AutoGen repository README). The design ideas below carried into Agent Framework, which is the reason to know them.

### Agents as Conversationalists

The central metaphor of AutoGen is group chat. Multiple agents participate in a conversation, each with their own role and expertise. One agent generates code, another reviews it, a third runs tests, a fourth coordinates the discussion. They communicate with each other via text messages, like people in a chat.

This approach is intuitive and flexible. There is no need to design complex interaction schemas: agents simply "talk" until they reach a solution. New agents can easily be added to the conversation.

### Automatic Interaction

The name AutoGen reflects the automatic nature of interaction. When one agent sends a message, the framework determines who should respond and automatically triggers that agent. The chain continues until a termination condition is met.

This simplifies development: there is no need to manually program each transition. But it also creates the risk of infinite loops or unpredictable behavior if agents are not configured carefully.

### Human-in-the-Loop

AutoGen provides good support for including a human in the process. You can configure an agent to request human confirmation before critical actions. A human can intervene at any point by adding their message to the dialogue.

### AutoGen 0.4: Final Major Architecture

AutoGen 0.4 introduced a completely redesigned architecture that was the last major version before maintenance mode. Key features:

**Event-Driven Architecture:** the old model used direct synchronous interaction between agents. The new model introduces an event-driven architecture with a central event bus: Agent A publishes an event, the Runtime receives it, analyzes it, and routes it to Agent B asynchronously. This makes the system more scalable and allows easier isolated testing of components.

**Typed Messages:** version 0.4 uses strictly typed messages instead of arbitrary strings. Each message type is a data structure with defined fields. Strict typing prevents errors at development time and improves IDE autocompletion.

**Modular Components:** the 0.4 architecture is divided into five key components: Agent (base actor with managed lifecycle), Runtime (manages execution and message routing), Memory (pluggable memory stores), Tools (standardized tool interface), Teams (high-level orchestration of agent groups).

**Improved Testability:** the new architecture simplifies testing. Mock runtimes allow writing isolated unit tests for agents. A replay model client plays back a fixed list of model responses, so a test of an agent or a team runs the same way each time without calling a live model, and responses recorded from a real run can be replayed to debug it.

AutoGen 0.4 is incompatible with version 0.2: a full code rewrite is required. Many of these architectural patterns (event-driven, typed messages, modular components) have been carried forward into Microsoft Agent Framework.

## CrewAI: Role-Based Collaboration

CrewAI offers the metaphor of a crew, a group of specialists, each with their own role, working toward a common goal.

### Roles and Tasks

In CrewAI, you define agents through their roles: researcher, writer, editor, analyst. Each role has a description, a set of tools, and a work style. Then you define tasks: specific units of work that need to be completed.

You assign each task to an agent, or, in the hierarchical process, a manager agent allocates tasks to agents by their roles and capabilities (CrewAI documentation on processes). Research tasks go to the researcher, writing tasks go to the writer. This creates an intuitive structure similar to how work is organized in real teams.

### Sequential, Hierarchical, and Flows

CrewAI supports multiple execution modes. In sequential mode, tasks execute one after another, with each subsequent task receiving the result of the previous one. In hierarchical mode, one agent (the manager) coordinates the work of the others.

**Flows** add event-driven orchestration beyond simple sequential/hierarchical patterns. Flows allow defining conditional routing, parallel execution branches, and state management, which a crew running only a sequential or hierarchical process cannot express.

CrewAI also offers a commercial managed deployment, memory that persists across crew executions, and integration with the major LLM providers.

### Delegation and Observability

CrewAI's built-in delegation, where one agent asks another for help mid-task, is a differentiator over LangGraph, where delegation requires explicit graph design. A researcher agent can autonomously delegate a sub-question to a fact-checker without the developer pre-defining this path. CrewAI tracks delegation chains for debugging: which agent delegated to which, what was asked, what was returned.

CrewAI's built-in observability provides agent-level metrics (tasks completed, tools used, tokens consumed), delegation tracking between agents, and integration with external platforms (Langfuse, LangSmith) via callbacks. The multi-agent visibility, seeing how agents delegate, collaborate, and hand off tasks, fills a gap that general-purpose observability tools miss.

### When to Use CrewAI vs LangGraph

CrewAI when: roles are clearly defined, the team metaphor maps to your domain (research team, editorial team, review board), you want fast time-to-prototype, and delegation flexibility matters more than flow control precision. LangGraph when: the execution flow is complex with conditional branches and cycles, you need checkpointing/resumability, human-in-the-loop gates are required, or you need granular state management. In practice, many teams prototype with CrewAI (faster) and migrate to LangGraph (more control) as requirements grow.

### Ideal Scenarios

CrewAI is well-suited for content-generation workflows: topic research, article writing, editing, fact-checking. It also works well for analytical tasks where data needs to be collected from different sources and synthesized into a report. One vendor-published case shows where the gain came from: in a CrewAI case study, PwC's commercial GenAI CTO reported that code generation in a proprietary language rose from about 10% to over 70% accuracy once the agents ran the code they wrote and fed the logs back. The case does not say how accuracy was measured, and the mechanism, execution feedback, is available to any framework.

## Semantic Kernel: Enterprise Orchestration from Microsoft

Semantic Kernel is an SDK from Microsoft for integrating AI into enterprise applications, built for production use in enterprise environments. In October 2025 Microsoft named Microsoft Agent Framework its successor, promised to keep fixing critical bugs and security issues in Semantic Kernel for at least a year after Agent Framework's general release, which came in April 2026, and directed most new feature work to Agent Framework (Microsoft Agent Framework blog, "Semantic Kernel and Microsoft Agent Framework", October 2025). The plugin and function model carried into the new framework; Module 07, Semantic Kernel covers the migration.

### Plugins and Functions

The main abstraction in Semantic Kernel is plugins containing a set of functions. Functions can be native (regular code in C#, Python, or Java) or semantic (prompts to an LLM). The Kernel orchestrates function calls, manages context, and provides integration with LLM providers.

This approach allows gradually adding AI capabilities to existing applications. There is no need to rewrite everything from scratch. It is enough to wrap existing services in plugins and add semantic functions for new functionality.

### Planners, Replaced by Function Calling

Semantic Kernel's first answer to multi-step tasks was the planner. A planner received a goal in natural language, had the model compose a plan from the available functions, and executed the plan step by step. Planners needed careful tuning, because a model could compose a poor plan or call functions that did not exist.

Once models called functions reliably, Microsoft announced in July 2024 that it would retire its stepwise planner in favor of plain function calling, in which the model picks the next function at each step, and it later removed the Stepwise and Handlebars planners from the package (Microsoft's Semantic Kernel blog and planning documentation). The lesson reaches beyond Semantic Kernel: a framework feature that works around a model's weakness lasts only until the models improve.

### Enterprise Features

Semantic Kernel was developed with enterprise requirements in mind: security, regulatory compliance, Azure integration. For organizations on the Microsoft stack it was the natural choice until Agent Framework took over that role.

## OpenAI Agents SDK: Production Handoffs

OpenAI Agents SDK (released March 2025) is the production successor to the experimental Swarm framework. It preserves Swarm's core philosophy of simplicity, agents as instructions + tools + handoffs, while adding production-grade features.

### From Swarm to Agents SDK

Swarm (October 2024) was an experimental framework demonstrating a minimalist approach: an agent is just a set of instructions and functions, interaction between agents is accomplished through handoff, transferring control from one agent to another. The Agents SDK takes this proven pattern and makes it production-ready.

### Key Capabilities

**Handoffs** remain the core interaction pattern. An agent can transfer control to another agent along with the conversation context. This creates a natural routing model: a triage agent determines intent and hands off to a specialist agent.

**Guardrails** run in parallel with the agent, validating inputs and outputs. If a guardrail detects a violation (off-topic request, PII in output), it can interrupt execution before the response reaches the user.

**Tracing** provides built-in observability for every agent run. Each handoff, tool call, and LLM invocation is recorded in a trace that can be visualized in the OpenAI dashboard or exported to external systems.

**Context management** with typed context objects shared across agents in a run. Unlike Swarm's implicit context passing, the Agents SDK uses typed Python dataclasses for type-safe state sharing.

### When to Use

The Agents SDK is well-suited for multi-agent systems built on OpenAI models with handoff-based routing. Its simplicity makes it excellent for customer service flows, triage systems, and workflows where agents specialize by domain. The main limitation is that it is designed around the OpenAI Responses API. Other providers work through its LiteLLM integration, but hosted tools and the built-in tracing assume OpenAI.

## Microsoft Agent Framework: Unified Microsoft Platform

Microsoft Agent Framework is the consolidated agent platform from Microsoft, unifying concepts from AutoGen and Semantic Kernel into a single production-grade framework.

### Architecture

The framework combines AutoGen's event-driven multi-agent patterns with Semantic Kernel's plugin/function model and enterprise integrations. It provides a unified API for building agents that can be deployed on Azure's managed agent service.

### Key Features

**Multi-runtime support:** agents can run locally, on Azure, or in hybrid configurations. **Plugin compatibility:** existing Semantic Kernel plugins work with minimal changes. **Enterprise governance:** built-in audit trail, compliance controls, and Microsoft Entra ID integration. **Multi-model support:** works with Azure OpenAI, OpenAI, and other providers through a unified interface.

### When to Use

Microsoft released version 1.0 in April 2026 with stable APIs and a commitment to long-term support. The 1.0 release supported MCP for tool discovery and invocation and A2A for collaboration with agents built on other frameworks, shipped a browser-based debugger for agent execution, message flows, and tool calls, and worked with models from more than one provider through one interface. Its .NET and Python SDKs shared one API design.

For new projects in the Microsoft stack, Agent Framework is the path Microsoft supports. Organizations with AutoGen or Semantic Kernel code have a migration to plan, covered below.

### Migration from AutoGen / Semantic Kernel

Migrating to Microsoft Agent Framework varies in effort depending on the source framework. AutoGen 0.4 users benefit from architectural alignment, while Semantic Kernel plugin models transfer with minimal wrapping. AutoGen 0.2 projects should be treated as greenfield rewrites given the degree of API divergence.

| Source | What Carries Over | What Changes | Migration Effort |
|--------|------------------|--------------|-----------------|
| **AutoGen 0.4** | Event-driven patterns, typed messages, agent group concepts | Runtime API, message routing, deployment model | Moderate - architectural concepts map well, but API surface differs |
| **Semantic Kernel** | Plugins, functions (native + semantic) | Kernel API replaced by Agent Framework API, SK plugins require adapter wrapping | Low-moderate - plugin model is preserved with minimal changes |
| **AutoGen 0.2** | High-level concepts only | Everything - 0.2 to 0.4 was already a full rewrite | High - treat as a greenfield migration |

**Practical advice:** For existing AutoGen 0.4 deployments, migration takes moderate effort: the event-driven and typed message patterns carry over, while the runtime API and message routing change. For Semantic Kernel, existing plugins can be wrapped with minimal effort. For AutoGen 0.2 systems, consider this a rewrite and evaluate all framework options (LangGraph, OpenAI Agents SDK) rather than defaulting to Microsoft Agent Framework.

## Google Agent Development Kit (ADK)

Google ADK is a toolkit for building agents on Google Cloud, with deep integration with Gemini models and Vertex AI.

### Key Features

**Gemini integration:** native access to Gemini models, including long context, multimodal input, and grounding through Google Search. **A2A support:** built-in support for the Agent-to-Agent protocol for inter-agent communication. **Vertex AI deployment:** managed deployment with auto-scaling and monitoring. ADK is not Python-only, and its Go SDK lets infrastructure teams build agents next to their Go services.

ADK can also load domain skills on demand instead of putting every capability into the prompt up front. The agent discovers and loads the skill modules it needs, which is the ADK form of the just-in-time tool loading pattern (see Module 02, Context Engineering).

### When to Use

ADK is the natural choice for organizations on Google Cloud, especially when they use Gemini models and Google Search grounding.

## Comparison and Selection

Each framework occupies its own niche. The choice depends on the specific requirements of the project.

**LangGraph**: choose when precise coordination and checkpointed state you can resume or inspect are needed. The graph model gives full control over the execution flow, and the LangChain integrations come with it.

**OpenAI Agents SDK**: for handoff-based multi-agent systems on OpenAI models. Excellent for customer service, triage, and domain-specialized routing. Simple, production-ready, with built-in guardrails and tracing.

**CrewAI**: a good choice for content-generation and analytical tasks with a clear division of roles. Low barrier to entry allows getting results quickly. Flows add event-driven orchestration for complex scenarios, and support for MCP and A2A lets its agents use MCP tools and coordinate with external agents without custom integration code.

**Microsoft Agent Framework**: for enterprise applications in the Microsoft stack. It replaced both AutoGen and Semantic Kernel as Microsoft's agent platform, with Azure integration.

**Google ADK**: for Google Cloud with Gemini models, Google Search grounding, and A2A protocol support.

**AutoGen and Semantic Kernel**: legacy. AutoGen has been archived since October 2026 and receives no fixes, so an AutoGen deployment carries unpatched risk and needs a migration plan. Semantic Kernel's fixes rest on the minimum window Microsoft promised in October 2025, so read the project's current support statement before counting on them. New projects should start with one of the alternatives above.

**Pydantic AI**: for type-safe Python multi-agent systems with durable execution. From the Pydantic creators. Best when reliability and type checking matter more than the breadth of integrations. Type safety here has two layers: an optional type checker reads the type hints before the code runs, and Pydantic validates inputs and outputs at run time. Both catch malformed data; neither shows that an answer is correct or that the agent may take an action, which still needs domain checks and authorization.

**Agno** (formerly Phidata): session-based memory and ReasoningTools for multi-agent coordination. Good middle ground between LangGraph's explicit control and CrewAI's simplicity.

### Reasoning Model Support

Reasoning models moved multi-step logic that once needed an agent pipeline into a single model call. Framework support for them differs in depth and changes with each release, so test the framework you choose for four behaviors:

- It passes the provider's reasoning controls through, such as an effort level or a token budget, per agent or per node.
- It keeps the model's reasoning items across tool calls when the provider expects them back to continue the chain of reasoning.
- It reports reasoning tokens separately, since providers bill them as output and they drive cost (Module 01, LLM Providers and APIs).
- Its traces show reasoning summaries where the provider exposes them.

**Practical note:** Reasoning models reduce the need for complex multi-agent orchestration on moderate tasks. A single agent with a reasoning model can sometimes replace a pipeline of several agents that standard models needed. Before adding agents, test whether one reasoning-capable agent does the job.

## Framework Decision Matrix

Selecting a framework requires weighing pattern expressiveness, maturity, operational fit, and exit cost. The matrix below compares the frameworks covered in this lesson on the dimensions that change least between releases. Use it as a starting point, then validate against your specific requirements for state management, observability, and deployment infrastructure.

| Criterion | LangGraph | CrewAI | OpenAI Agents SDK | MS Agent Framework | Google ADK |
|-----------|----------|--------|-------------------|-------------------|-----------|
| **Pattern support** | All (graph = arbitrary flow) | Supervisor, hierarchical, flows | Handoff, routing | All (event-driven) | Supervisor, A2A |
| **State management** | Explicit (reducers, checkpoints) | Implicit (crew context) | Typed context objects | Event-driven state | Session-based |
| **Learning curve** | Steep | Low | Low | Medium | Medium |
| **Best for** | Complex flows, checkpointing | Role-based teams, fast prototyping | Handoff routing on OpenAI | Enterprise Microsoft stack | Google Cloud + Gemini |

**Quick decision guide:**
- Need checkpointing/resumability? Use LangGraph.
- Need fast prototype with role-based agents? Use CrewAI.
- Need simple routing on OpenAI models? Use OpenAI Agents SDK.
- Enterprise Microsoft stack? Use Microsoft Agent Framework.
- GCP + Gemini + A2A? Use Google ADK.
- Type-safe Python? Use Pydantic AI.

## Key Takeaways

Frameworks for multi-agent systems accelerate development by providing ready-made solutions for common orchestration, communication, and state management tasks. They also change quickly: between October 2025 and October 2026 Microsoft replaced two of its frameworks with one successor and archived AutoGen, so weigh exit cost alongside features (Module 07, AI Frameworks Overview).

LangGraph offers a graph-oriented approach with explicit state management. It suits complex, nonlinear flows that need checkpointed state to resume from or inspect, and LangChain sells managed deployment for it.

OpenAI Agents SDK provides a handoff-based model evolved from Swarm, with built-in guardrails and tracing, and fits multi-agent routing on OpenAI models.

CrewAI uses the metaphor of a crew with roles and tasks. Flows add event-driven orchestration beyond simple sequential and hierarchical patterns.

Microsoft Agent Framework succeeded AutoGen and Semantic Kernel as Microsoft's agent platform. Semantic Kernel's planners gave way to plain function calling once models called functions reliably, a reminder that features working around model weaknesses age first.

Google ADK integrates deeply with Gemini models and Google Cloud, with native A2A protocol support.

Judge reasoning-model support by behavior: effort controls, reasoning preserved across tool calls, and separate accounting for reasoning tokens. Test whether one reasoning-capable agent does the job before adding more agents.

The choice runs between provider-aligned SDKs (OpenAI Agents SDK, Google ADK, Microsoft Agent Framework) and provider-neutral options (LangGraph, CrewAI). Decide by current requirements and by how much of the system would change if the framework went away.
