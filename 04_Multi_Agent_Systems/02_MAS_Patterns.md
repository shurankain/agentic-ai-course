# Multi-Agent System Patterns

## Architectural Patterns as a Design Language

Patterns are proven architectural solutions that can be combined for specific tasks. They prevent reinventing the wheel and create a shared vocabulary: the phrase "supervisor pattern" conveys an entire layer of information.

## Choosing a Pattern

### Criteria

**Decomposability**: can the task be broken down into independent subtasks?
**Predictability**: are the types of subtasks known in advance?
**Coordination**: how tightly coupled are the agents?
**Fault tolerance**: what is the cost of a single agent failing?
**Latency**: what delay is acceptable?
**Scalability**: what load growth is expected?

### Algorithm

- Fixed steps? Use Handoff.
- Known domains? Use Mixture of Experts.
- Central coordination acceptable? Use Supervisor/Hierarchical.
- None of the above? Use Peer-to-Peer.

### Metrics

**Coupling Score**: ratio of interaction operations to total operations. <0.2 (peer-to-peer), 0.2-0.5 (supervisor), >0.5 (hierarchy).

**SPOF Risk**: ratio of critical path length to redundancy. >3: avoid centralization.

**Expertise Overlap**: fraction of tasks any agent can handle. >0.7 (simple supervisor), <0.3 (MoE/hierarchy).

These thresholds are illustrative, with no published measurement behind them. Treat them as starting points and check them against traces from your own system.

## Supervisor Pattern

One manager agent, the rest are workers. The supervisor receives a task, identifies the required workers, distributes subtasks, monitors execution, processes results, and produces the final response.

Advantages: simplicity, predictability, clear responsibility, full visibility, single point of control. Suitable for tasks with clear decomposition.

Disadvantages: single point of failure (supervisor failure halts the system), bottleneck as workers scale, poor dynamics for tasks with unpredictable subtasks.

## Hierarchical (Manager-Worker)

A manager agent decomposes the task, distributes subtasks to specialized workers, and synthesizes results. The key distinction from the supervisor pattern: multiple levels of hierarchy are possible, with middle managers coordinating groups of workers.

**Why this works in practice.** The manager-worker pattern maps naturally to how human organizations solve complex problems: a project lead breaks down the work, assigns it to specialists, reviews results, and assembles the final deliverable. LLMs are remarkably good at task decomposition, breaking a complex request into subtasks is a natural language task that plays to the model's strengths.

**Dated example: spec-driven development.** Amazon's Kiro IDE, launched in July 2025, had the agent write requirements first, then a design, then a list of implementation tasks, and only then code, with a person reviewing each artifact before the next stage began. Whether one agent or many produce the stages, the hierarchy lives in the artifacts and their handoff contracts, and the human reviews each level instead of only the final code.

**Another production pattern: code review.** A review manager receives a PR, dispatches it to parallel specialist agents (security reviewer, performance reviewer, style reviewer, architecture reviewer), collects their findings, resolves conflicting recommendations, and produces a unified review comment. This is hierarchical + fan-out/fan-in combined.

Use cases: complex multi-level tasks (creating a marketing campaign: strategist, then channel agents, then copywriters/designers), software projects with natural decomposition, research tasks with specialized sub-questions. Complexity isolation: the top level has no knowledge of lower-level details.

**What the org-chart analogy does and does not buy.** Anthropic's 2026 multi-agent study tested prescriptive roles and a CEO-style hierarchy against plain collaboration on teams of 10 to 80 agents building software, and found negligible improvement from either. That result does not contradict this pattern, and the distinction is worth being precise about, because the two are easy to conflate.

What failed in the study was imposing an org chart on peers working the same codebase. Every agent still saw the whole problem, still chose its own work, and the hierarchy existed only as instruction. What works here is different: the manager **decomposes the task**, so each worker receives a bounded subtask with its own inputs and its own definition of done, and never contends with a peer over the same file.

The lever is the decomposition; the reporting line barely matters. A manager that assigns roles without partitioning the work produces the arrangement the study measured, where merge rates fell as the team grew. Module 04, Consensus and Reliability of Multi-Agent Systems has the failure data.

Challenges: communication overhead (information passes up/down, losing detail at each level), cross-branch coordination (communication through a distant common ancestor), manager as bottleneck (the manager must be capable enough to decompose correctly, a weak manager undermines the entire system).

## Peer-to-Peer Collaboration

Equal interaction with no central authority. Agents discover each other, negotiate, and share information on their own. Coordination emerges bottom-up as an emergent property of local interactions.

Advantages: fault resilience (no single point of failure), dynamic adaptation (agents join/leave freely), efficiency for tasks with unpredictable decomposition.

Difficulties: global consistency (each agent sees only its neighbors), preventing duplication/conflicts. Solutions: consensus protocols, reputation systems, market mechanisms.

## Debate Pattern

Adversarial system: agents take opposing positions, challenge each other, and a **judge agent synthesizes** the best elements from each position. The classic structure: proposer, critic, judge, but variations exist with multiple proposers, multiple critics, or rotating roles.

Use cases: tasks requiring high reliability (financial analysis: "bull" vs. "bear"), generation and verification (code author vs. reviewer), factual accuracy on contested or ambiguous topics where a single model might commit to a wrong answer confidently.

**What the evidence shows:** No consistent figure exists. Debate among model instances improved factuality and reasoning in Du et al.'s experiments (ICML 2024), while a controlled comparison of 260 configurations across six benchmarks found multi-agent setups ranging from 80.8% better than a single agent on decomposable financial reasoning to 70.0% worse on sequential planning (Kim et al., arXiv 2512.08296, preprint). The mechanism, where it works: a single agent commits to an answer and defends it even when wrong (confidence bias). Two opposing agents surface weaknesses that a single agent would overlook. The judge sees both sides and makes a more informed decision.

**Voting/ensemble variant:** Instead of adversarial debate, multiple agents solve the same problem independently, then results are aggregated through majority vote or weighted average. Perplexity's Model Council, launched on February 5, 2026 (Perplexity blog, "Introducing Model Council"), ran this variant across models: three models answered the same query in parallel, and a synthesizer model merged their answers and marked where they agreed and where they differed. This is more expensive (N full solutions instead of 1 solution + critique) but more reliable for critical decisions. The trade-off: debate is 2-3x cost (proposer + critic + judge); voting costs N times as much (N independent solutions). Use a majority vote when the answers can be compared directly, such as a number, a label, or one of a fixed set of options, so that a majority is defined. Self-consistency (Wang et al., ICLR 2023, arXiv 2203.11171) works this way: it takes the most frequent final answer across sampled solutions on arithmetic and commonsense benchmarks. When the answers are free-form arguments, as on contested or subjective questions, a judge has to weigh them: the judge of a debate, or a synthesizer like Model Council's.

Key requirement: true independence of opponents (different models, prompts, data sources). Identical models produce identical blind spots. The judge must be capable of evaluating the quality of arguments, not just averaging positions.

## Swarm Intelligence

Inspired by social insects: a colony exhibits complex behavior from simple individual rules. No central control, global behavior emerges from local interactions.

**Stigmergy**: communication through environmental modification. Agents leave "marks" (traces in shared storage), others detect them and adjust behavior. Shorter paths are reinforced faster. Types: quantitative (mark intensity), qualitative (mark types that drive specialization), temporal (decay that favors recent marks).

**Emergence**: system properties absent in individual elements. The system finds optimal solutions without explicit optimization and adapts without reprogramming.

**Self-organization** requires: positive feedback (amplifying successes), negative feedback (limiting growth), randomness (new patterns), sufficient interactions.

Use cases: optimization and search in vast, poorly structured spaces. A thousand agents sharing discoveries outperform a single one.

Drawback: unpredictability, difficulty debugging emergent bugs.

**OpenAI Swarm**: originally released as an experimental framework (October 2024) demonstrating lightweight agents with handoffs instead of orchestration and stateless execution. Swarm's core patterns (agent handoffs, routine-based delegation) were incorporated into the production **OpenAI Agents SDK** (March 2025), which adds guardrails, tracing, and MCP tool integration. OpenAI described Swarm as educational and pointed production users to the Agents SDK.

## Mixture of Experts

A set of narrowly specialized experts on a single level. A router analyzes the task and directs it to the appropriate expert (the router is not a manager. It only determines relevance).

Advantages: deep specialization in a niche (SQL agent vs. generalist), system versatility (new task types to new experts without rework).

Critical point: routing quality. Incorrect routing leads to poor results. Alternative: multiple experts + response aggregation (more expensive but more reliable).

## Handoff / Pipeline Pattern

Sequential task transfer between specialist agents. Each performs its stage and passes the result to the next: an assembly line for information processing. This is the most deterministic multi-agent pattern and the easiest to debug, because the flow is linear and each agent's input/output is clearly defined.

Example: parser (text extraction), then analyzer (entities, facts), then enricher (external information), then synthesizer (final report). Document processing pipelines, ETL workflows, and multi-stage data analysis all follow this pattern.

**Why pipelines are underrated.** In a field excited about emergent agent coordination, the simple pipeline is often the right answer. When you know the processing steps in advance and each step has a well-defined input/output contract, a pipeline gives you: a fixed control flow (the same stages run in the same order, though an LLM stage can still return different output for the same input), easy debugging (inspect the artifact at each stage), independent testing (unit test each agent in isolation), and straightforward error recovery (retry the failed stage).

**The OpenAI Agents SDK handoff pattern** is a lightweight implementation: Agent A transfers control to Agent B along with the conversation context. The triage agent determines intent and hands off to the appropriate specialist. This is a pipeline with dynamic routing at the first stage.

Advantages: clear separation of responsibilities, independent development/testing, easy to add/replace stages, lowest debugging complexity of all multi-agent patterns.

Limitations: sequential nature (a failure or delay in one stage blocks the entire chain), poor support for feedback loops (late-stage results requiring revision of earlier stages), total latency is the sum of all stages. To add feedback loops, combine with the debate pattern or add a "quality gate" agent that can route back to previous stages.

## Fan-Out/Fan-In

Dispatch subtasks to multiple agents in parallel, then aggregate results. The pattern: an orchestrator decomposes the task into independent subtasks, dispatches each to a specialist agent, waits for all to complete (barrier synchronization), then combines results.

**Common applications:**
- Research agents: parallel web searches across different sources, results synthesized into a report
- Code review: parallel analysis of different files or concerns (security, performance, style)
- Data analysis: parallel queries to different databases or data sources
- Multi-document summarization: parallel summarization of individual documents, then a synthesis pass

**Implementation:** A directed acyclic graph (DAG) where the fan-out node creates N parallel tasks and the fan-in node waits for all N to complete. LangGraph, CrewAI, and most orchestration frameworks support this natively. The critical design decision is the **aggregation strategy** at the fan-in node: simple concatenation, LLM-based synthesis, voting, or weighted combination.

**Trade-off:** Fan-Out/Fan-In trades cost (N parallel agent calls instead of 1) for latency (all run simultaneously) and quality (specialized agents per subtask). When subtasks are genuinely independent, wall-clock time approaches the slowest subtask plus the decomposition and aggregation steps, instead of the sum of all subtasks.

## Writing a Subagent Brief

A decomposition succeeds or fails in the brief, because a subagent knows only what the brief and its tools give it. Anthropic's account of its research system names four parts every brief needs: an objective, an output format, guidance on the tools and sources to use, and clear task boundaries (Hadfield et al., "How we built our multi-agent research system", Anthropic Engineering, June 13, 2025; vendor engineering case study). Without them subagents duplicated work and left gaps, and in one early run a subagent explored the 2021 automotive chip shortage while two others duplicated each other's work on 2025 supply chains. Agents also judged effort poorly, so the lead agent's prompt carried scaling rules, from one agent with 3 to 10 tool calls for simple fact-finding to more than 10 subagents with divided responsibilities for complex research. Subagents stored their work in external systems and passed lightweight references back, which kept results from degrading as they were retold. A later Anthropic post describes subagents that explore with tens of thousands of tokens and return a condensed summary, often 1,000 to 2,000 tokens ("Effective context engineering for AI agents", September 29, 2025).

A brief in that spirit, written as plain text:

```text
Objective: the question this subagent answers, and what the coordinator will do with the answer
Inputs: the documents, records, and versions to work from
Output: the format, and the fields the coordinator will merge
Tools and sources: which to use, which to avoid, and what counts as authoritative
Boundaries: what is out of scope, and which effects are forbidden
Effort: the expected number of tool calls, and when to stop
Evidence: what to return besides the answer, such as sources with revisions and checks run
Escalate: when to stop and report instead of guessing
```

Cognition argued the opposite case. Actions carry implicit decisions, parallel subagents that cannot see each other's decisions make conflicting ones, and agents should share full traces instead of single messages (Walden Yan, Cognition, "Don't Build Multi-Agents", June 12, 2025; position piece from a company that builds coding agents). In his example, a game clone split into a background and a bird came back as two pieces in incompatible styles, and passing the original task to both subagents did not prevent it. He recommended one agent with continuous context, with the history compressed when it outgrows the window.

Each position holds under its own condition. Briefs and parallel subagents fit independent subtasks whose outputs merge by a rule, such as searches over separate sources. Tightly coupled work, where each piece embodies choices the others depend on, such as most code changes, fits one agent, or a sequence that passes the full trace forward. Anthropic drew the same line, calling domains with many dependencies between agents, including most coding, a poor fit for its design. Module 04, Agent Orchestration covers the contract that a brief puts into practice.

---

## When Single-Agent Suffices

Before selecting a pattern, verify that multi-agent is justified: see the decision framework in Module 04, Multi-Agent System Fundamentals. A single agent with a reasoning model handles most production use cases. Multi-agent multiplies token cost (Anthropic measured about 15 times a chat interaction for its multi-agent research system, against 4 times for a single agent) and is justified only when you hit clear capability boundaries: genuinely distinct expertise domains, measurable parallelism benefit, or context that exceeds a single agent's window.

---

## Pattern Selection Framework

Choosing a pattern is an architectural decision with direct cost, latency, and reliability implications. This table maps task characteristics to recommended patterns:

| Dimension | Supervisor | Hierarchical | Pipeline | Fan-Out/Fan-In | Debate | Peer-to-Peer |
|-----------|-----------|-------------|----------|----------------|--------|-------------|
| **Complexity** | Simple | Complex, multi-level | Linear, sequential | Parallelizable | Needs validation | Dynamic, unpredictable |
| **Cost (vs single-agent, rough)** | 2-3x | 3-10x | 2-5x | 2-Nx (N = parallelism) | 2-3x | 3-10x |
| **Latency** | Medium | High (deep hierarchy) | High (sum of stages) | Low (max of parallel) | Medium (2-3 rounds) | Variable |
| **Debuggability** | Easy | Medium | Easy | Medium | Easy | Hard |
| **Fault tolerance** | Low (SPOF) | Medium | Low (one stage fails all) | Medium (partial results) | Medium | High (no SPOF) |
| **Best use case** | Clear decomposition | Large projects | ETL, document processing | Research, code review | High-stakes decisions | Autonomous coordination |

The cost and latency rows are rough planning ranges without measurements behind them. The one measured pair in this module is Anthropic's, given above, so estimate the multiple for your own design before budgeting.

**Decision shortcuts:**
- "I know the steps" becomes Pipeline or Supervisor
- "Steps are independent" becomes Fan-Out/Fan-In
- "Accuracy matters more than speed" becomes Debate
- "I need to scale to 100 agents" becomes Hierarchical or Peer-to-Peer
- "Cost is the primary concern" becomes Single agent (reconsider multi-agent)

## Key Takeaways

**Supervisor**: simplicity, single point of failure. For tasks with clear decomposition.
**Hierarchical**: scalability, complexity isolation. For multi-level tasks.
**Peer-to-peer**: resilience, complex coordination. For dynamic tasks.
**Debate**: adversarial approach to quality. For decision reliability.
**Swarm**: collective intelligence. For large search spaces.
**MoE**: specialization + routing. For heterogeneous queries.
**Handoff**: pipeline. For pipeline workflows.
**Fan-Out/Fan-In**: parallel dispatch + aggregation. For independent subtasks needing speed.
**Subagent brief**: objective, output format, tools and sources, boundaries, effort, evidence, and an escalation rule. For independent subtasks, with tightly coupled work kept in one agent.

The best systems combine patterns. But first, verify that a single agent with a reasoning model cannot solve the problem: multi-agent multiplies cost and adds complexity.
