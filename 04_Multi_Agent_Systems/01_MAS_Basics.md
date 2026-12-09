# Multi-Agent System Fundamentals

Multi-agent systems use a specialized team of agents instead of a single general-purpose agent. A research agent finds information, an analyst processes it, a writer converts conclusions into readable text. Each agent focuses on its area of expertise. This enables solutions to problems that are beyond the reach of individual agents.

## When Multi-Agent vs Single-Agent: The Decision Framework

The useful question is whether the task justifies the cost. Anthropic quantified the trade-off for its research system in June 2025: a Claude Opus 4 lead agent with Claude Sonnet 4 subagents outperformed single-agent Opus 4 by 90.2% on an internal research evaluation, and multi-agent runs used about 15 times the tokens of a chat interaction, against about 4 times for a single agent. The gain was real on that evaluation, and so was the cost.

**Start with one agent.** The LangChain "State of Agent Engineering" survey (1,340 respondents, fielded in late 2025, vendor-run) found that 57% of respondents had agents in production. It did not count how many of those were multi-agent. A single agent with good context engineering, strong tool integration, and a capable reasoning model handles FAQ and support, document analysis, data extraction, code generation, and content creation.

**Multi-agent is justified in three specific scenarios.** First, when the task requires genuinely distinct expertise domains: security review is fundamentally different from performance review, and combining both dispositions in one agent degrades quality. Second, when parallel independent subtasks provide measurable latency benefit: searching five data sources at once approaches five times faster only when the searches take similar time, are not rate-limited, and dominate the run, because the slowest search and the sequential steps around it set the floor. Third, when adversarial validation improves reliability, a generator and a critic arguing about a financial analysis catch errors that a single agent misses.

**The cost model is concrete.** An illustrative calculation: if a single agent costs $0.01 per query and a multi-agent system with 3 specialists and a supervisor costs $0.04-0.10, then at 100K queries a day the difference is $1,000 against $4,000-10,000 a day. Anthropic's measured multipliers, about 15 times a chat interaction's tokens for its multi-agent research system and about 4 times for a single agent, come from one complex research workload. Measure your own design's multiple before budgeting.

**Decision heuristic:** Prototype with a single agent + reasoning model first. If it meets the quality bar you set before testing, stop there. Add multi-agent only when you hit clear capability boundaries, because the remaining gain has to pay for a cost that Anthropic's measurements put at nearly four times a single agent's.

**What the measurements add to this.** Anthropic's August 2026 study of multi-agent systems supports the heuristic and sharpens what "capability boundary" means. Coordinated agents auditing open-source projects consumed 27 million tokens against 6.5 million for the same agents working independently, and only 12 of their findings overlapped. Once both groups searched the same scope, cost per finding was comparable.

So the thing a swarm buys is **breadth of search**; the quality of any single answer stays where it was. That is worth paying for when the useful output is a set of things you could not enumerate in advance, and worth nothing when the task has one narrow output. Two more results are worth carrying into any design: merge rates fell as teams grew from 10 to 80 agents, and prescriptive roles and hierarchy produced negligible improvement over plain collaboration. Adding structure does not recover what adding agents costs. Module 04, Consensus and Reliability of Multi-Agent Systems has the failure data in full.

## Why a Single Agent Is Not Enough (When Multi-Agent Is Justified)

When the decision framework above points toward multi-agent, the underlying reasons are fundamental:

**Context window saturation**: finite model memory becomes the bottleneck. When an agent tries to hold task details, accumulated context, instructions for dozens of tools, and the full conversation history, it starts "forgetting" important information. The lost-in-the-middle effect means critical information placed in the middle of long contexts is retrieved poorly. Specialized agents focus only on relevant information, using their context window efficiently.

**Conflicting cognitive modes**: a critical analyst and an optimistic idea generator require opposite dispositions. Within a single agent, they conflict and dilute quality. Separate critic and generator agents argue with each other, improving the result. This is the "debate" pattern. Whether it beats a single agent depends on the task structure: in a controlled comparison of 260 configurations across six benchmarks, multi-agent setups ranged from 80.8% better than a single agent on decomposable financial reasoning to 70.0% worse on sequential planning (Kim et al., arXiv 2512.08296, preprint).

**Horizontal scalability**: a single agent either handles the load or it does not. A multi-agent system scales by adding more workers. When your document processing pipeline needs to handle 10x more documents, you add 10x more processing agents, without changing the orchestration logic.

**Deep expertise**: a general-purpose agent is mediocre at everything. A single agent trying to be a security expert, performance optimizer, and style guide enforcer simultaneously underperforms three specialists. The specialization benefit is largest when domains have distinct terminology, reasoning patterns, and evaluation criteria.

## What Is a Multi-Agent System

A multi-agent system is a computational system where multiple autonomous agents interact to achieve shared or individual goals.

**Autonomy** - agents make decisions independently, without commands at every step. This distinguishes them from traditional distributed systems, where components simply execute assigned functions.

**Local representation** - no single agent sees the full picture. Each observes only a portion of the environment and other agents' actions. This complicates coordination but makes the system more resilient: a failure of one agent does not paralyze the rest.

**Decentralization** - there is no central controller. Agents self-organize to solve tasks. In practice, hybrid approaches with coordination elements are used.

**Emergent behavior** - complex system-level patterns arise from simple interaction rules, much like ant colony organization emerges from individual ant behavior rules.

## Game Theory for Multi-Agent Systems

Game theory provides the mathematical foundation for analyzing interactions among rational agents with shared or conflicting interests.

### Cooperative and Non-Cooperative Games

**Non-cooperative games** model agents acting independently. The "Prisoner's Dilemma" demonstrates that rational agents reach a Nash equilibrium (both defect), even though cooperation would be more beneficial. Individual optimization produces a suboptimal outcome for all.

**Cooperative games** assume coalitions and binding agreements. The question is not "what will each agent choose" but "how to distribute the coalition's payoff."

### Nash Equilibrium

A state where no agent can improve its outcome by unilaterally changing its strategy. Applied in resource conflicts (who yields the GPU), task bidding, and coalition formation.

### Incentive Mechanisms

The inverse problem: how to design rules so that the equilibrium coincides with the desired outcome. Vickrey auctions incentivize honest information disclosure, token-based incentives promote fair work distribution, and reputation systems encourage honest self-assessment.

## Communication Protocols

Communication is the heart of a multi-agent system. Without it, agents remain isolated programs. The choice of communication mechanism has a direct impact on debuggability, latency, and coupling.

### Message Passing

Direct sending of messages to a specific recipient. A message contains: sender, recipient, type (request, command, notification, response), content, and context.

Synchronous passing (sender waits for a response) is simpler but creates bottlenecks. Asynchronous passing (sender continues working) is more efficient but requires callback handling. In practice, most production multi-agent systems use asynchronous message passing: the orchestrator dispatches tasks and collects results without blocking on each agent.

### Shared State (Blackboard)

Shared memory where agents write to and read from. Advantages: publish-subscribe pattern, persistent context, simplified debugging: any agent can inspect what other agents have produced. Disadvantages: synchronization under concurrent access, performance bottleneck, and the risk of state corruption when multiple agents write simultaneously.

The blackboard architecture is a three-component system: the board (multi-level data structure), Knowledge Sources (specialist agents that activate on relevant data), and Scheduler (selects the agent to activate). Effective for tasks with an unknown processing order. LangGraph's shared state model is a modern implementation of this pattern: the graph state is the blackboard, and nodes are knowledge sources.

### Event Bus

An event-driven approach where agents publish events and subscribe to event types. Agent A publishes "document_analyzed" with results; Agent B, subscribed to this event type, automatically receives it and begins its work. Advantages: loose coupling (agents do not need to know about each other), easy to add new agents (subscribe to existing events), natural parallelism. Disadvantages: harder to trace the flow of execution, event ordering can be complex, eventual consistency rather than immediate.

AutoGen 0.4 (January 2025) rebuilt its runtime around this pattern, and Microsoft carried the design into its successor, Microsoft Agent Framework. For production systems, event buses such as Kafka or RabbitMQ provide the infrastructure for event-driven multi-agent coordination.

### Modern Protocol Stack

**A2A (Agent-to-Agent Protocol)**: an open protocol for communication between agents across organizational and framework boundaries. Agent Cards describe capabilities, Tasks manage long-running work, and streaming delivers progressive results. A2A is designed for agents that need to discover and coordinate with each other without sharing a runtime, for example, a travel agent built on LangGraph coordinating with a hotel agent built on CrewAI. See Module 05, Agent-to-Agent Protocol (A2A) for architecture details.

**MCP (Model Context Protocol)**: an open protocol for connecting agents to tools. While not a communication protocol between agents, MCP matters to multi-agent systems because every agent needs tools, and agents built on different frameworks can reach the same MCP servers through one interface. See Module 05, MCP Basics.

**FIPA-ACL**: a historical standard for agent message structure from the 1990s (Foundation for Intelligent Physical Agents). While important for establishing the vocabulary of agent communication (communicative acts: inform, request, query, propose, accept/reject), FIPA-ACL saw limited adoption in practice. Modern LLM agent systems use the lighter-weight A2A and MCP protocols.

**Choosing a communication mechanism:**

The right communication mechanism depends on the system's coordination requirements, scale, and debugging needs. Tighter coupling provides lower latency and easier debugging but limits flexibility, while looser coupling enables scalability at the cost of traceability. The following table summarizes the trade-offs across the four main approaches.

| Mechanism | Coupling | Latency | Debuggability | Best For |
|-----------|---------|---------|---------------|----------|
| Direct messages | High | Low | Easy | Small teams, tight coordination |
| Shared state | Medium | Low | Easy | Iterative refinement, brainstorming |
| Event bus | Low | Medium | Harder | Scalable systems, loose coupling |
| A2A protocol | Low | Medium | Structured (traces) | Cross-framework, cross-org coordination |

## Roles and Specialization

### Functional Specialization

Division by function. A document processing system: a loader retrieves documents and extracts text, an analyzer extracts structured information, a synthesizer combines results, and a responder interacts with the user.

### Domain Specialization

Division by expertise. A travel planning system: a flight expert, a hotel expert, an excursion expert, and a planner that combines their proposals into a coherent plan.

### Hierarchies

Top-level managers decompose tasks and distribute them among workers. Advantages: clarity, complexity isolation, scalability. Disadvantages: single points of failure, slower decision-making, horizontal coordination problems.

## Coordination Challenges

### Conflicts

Contradictory opinions (optimist vs. critic) or resource competition. Strategies: voting (majority opinion), priorities (a security expert has veto power), escalation (passing the decision upward), negotiation (mutually beneficial compromises).

### The Common Knowledge Problem

It is not enough for each agent to know fact X. Each must know that all others know X, and so on recursively. Agent A is not sure that B received the message; B is not sure that A knows about the receipt. Solution: explicit acknowledgments and state synchronization.

### Deadlocks and Livelocks

Deadlock: mutual blocking (A waits for B's resource, B waits for A's resource). Livelock: active work without progress, endless reactions to each other's actions. Prevention: careful protocol design, timeouts, and stalemate detection mechanisms.

### CAP Theorem

A system cannot simultaneously guarantee consistency (identical state), availability (response to every request), and partition tolerance. CP systems sacrifice availability for consistency (finance, exclusive resources). AP systems sacrifice consistency for availability (drafts, recommendations).

## Lifecycle

**Creation** - the agent receives a role, tools, rules, connections to other agents, and initial context.

**Active state** - the main loop: perceiving messages, processing, decision-making, actions, communication.

**Suspension** - saving state without consuming resources (waiting for an external operation, conserving resources). Resumption from the point of suspension.

**Termination** - after task completion, a stop command, an error, or a timeout. Releasing resources, notifying connected agents, saving results.

## When Multi-Agent Is Necessary

Excessive complexity turns a simple task into a debugging nightmare.

### Eight Key Questions

**1. Does it exceed the context window?** A single agent is sufficient if the information fits within the context window. Multi-agent is needed when the material, an unbounded history, or dozens of tool definitions outgrow the context your model handles well. Measure that limit on the model you use instead of assuming a fixed token count.

**2. Conflicting cognitive modes?** Generator vs. critic, explorer vs. executor conflict within a single agent. Multi-agent separates opposing approaches.

**3. Independent scalability?** A single agent scales vertically (more powerful model), multi-agent scales horizontally (more workers). Horizontal scaling is more efficient when load grows on individual functions.

**4. Auditability requirements?** In finance, medicine, and law, tracking who made a decision is important. Splitting into agents creates accountability boundaries.

**5. Are the costs justified?** Multi-agent is more expensive in tokens, latency, debugging effort, and infrastructure. Anthropic's measurement of about 15 times a chat interaction's tokens for its multi-agent system, against 4 times for one agent, is one data point. Estimate each cost for your own design.

**Additional cost-focused criteria:**

**6. Can you tolerate a multiple of the single-agent cost per query?** An illustrative calculation: if a single agent costs $0.01 per query and a multi-agent system with 6 specialists plus a supervisor costs $0.10, then at 100K queries a day the difference is $1,000 against $10,000 a day.

**7. Do you have observability to debug multi-agent interactions?** Without tracing across agent boundaries, debugging multi-agent failures is nearly impossible. Make sure your tracing follows one request through every agent it touches before adopting this architecture (Module 12, Tracing and Logging).

**8. Does a single reasoning model with tools achieve <90% of required quality?** Reasoning models handle much of the multi-step reasoning that once needed a pipeline of agents. If a single agent with tools comes close to the quality a multi-agent system would provide, the remaining gap rarely justifies paying a multiple of the cost. Prototype with a single agent first, and add multi-agent only when you hit clear capability boundaries.

**Decision heuristic:** If fewer than 3 of the 8 questions above point toward multi-agent, use a single agent with tools.

### Anti-Patterns

**Multi-Agent for a summary** - 5 agents for 3 paragraphs. A single agent does the job at a fraction of the cost.

**An agent per function** - separate agents for email validation or date formatting. Use regular functions.

**Hierarchy for hierarchy's sake** - Supervisor, then Manager, then Worker for an atomic task. Redundant levels add latency and errors.

**Swarm for deterministic tasks** - if the step order is known, use a pipeline. Swarm is for exploration, not execution.

## Where Multi-Agent Designs Fit

Survey data says little about architectures. The LangChain "State of Agent Engineering" survey (1,340 respondents, fielded November 18 to December 2, 2025, vendor-run) found that **57% of respondents had agents in production**, up from 51% a year earlier, and it did not count how many of those systems were multi-agent. The case for starting with one agent rests on cost and on the task-structure evidence earlier in this lesson.

Task structure is the better guide. Multi-agent designs suit work with natural decomposition points where parallel work pays: code review split by concern (security, performance, style), customer service with a router in front of product specialists, and research that searches many sources in parallel before one agent synthesizes the results. A single agent with tools suits FAQ and support chat, document analysis, data extraction, code generation, and content creation, where one context can hold the whole task.

---

## Design Exercise: One Agent or Several for Supplier Review

A vendor-risk team wants an assistant that reviews a new supplier: it checks the supplier's security questionnaire, its financial filings, and sanctions lists, and drafts a recommendation that a compliance officer signs. Design the choice between one agent with tools and a multi-agent system. Build the single-agent prototype first and state the quality bar it must miss before anything is added. Then answer the eight key questions for this workload, and if more agents win, choose their roles, the communication mechanism between them, where a critic checks the drafted recommendation, and the tracing that follows one review through every agent.

A reviewer can tell the design works when the prototype and its bar come first, when each added agent answers one of the justified scenarios, distinct expertise, parallel independent work, or adversarial validation, when the token multiple is estimated for this workload instead of borrowed, and when the recommendation shows which agent produced each finding. The contrasting case is a three-paragraph summary of one supplier's annual report, where one agent with a document tool does the job and every added agent is an anti-pattern.

---

## Key Takeaways

Multi-agent systems overcome single-agent limitations through specialization, load distribution, and scaling, at a multiple of the token cost: Anthropic's multi-agent research system used about 15 times the tokens of a chat interaction, against 4 times for a single agent. The decision framework: prototype with a single agent first, add multi-agent only when single-agent hits clear capability boundaries.

Multi-agent is justified for: distinct expertise domains (security review and performance review need different expertise), parallel independent tasks (5 searches simultaneously), and adversarial validation (generator + critic for high-stakes decisions). A single agent with tools handles the bulk of real-world use cases at a fraction of the cost, and multi-agent results run from large gains to large losses depending on how the task decomposes.

Communication mechanisms range from tightly coupled (direct messages) to loosely coupled (event bus, A2A). MCP covers tool access, and A2A covers coordination between agents built on different frameworks. Hierarchy is natural but creates single points of failure. Flat structures are more resilient but harder to coordinate.

Established patterns with natural decomposition points, such as fan-out and fan-in or a router in front of specialists, are easier to test and debug than emergent coordination. Start with them before trying a novel architecture.
