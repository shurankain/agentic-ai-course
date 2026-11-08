# Multi-Agent System Orchestration

## Coordinating Autonomous Agents

Multi-agent system orchestration is the coordination of multiple autonomous agents to achieve shared goals. The orchestrator ensures that the right agents receive the right tasks at the right time, results are correctly collected and combined, and the system functions as a unified organism.

## Theoretical Foundations

### Petri Nets for Workflow Modeling

Petri net - a mathematical model for describing parallel and distributed systems. It consists of three elements: Places represent states or conditions and are depicted as circles; Transitions represent actions and are depicted as rectangles; Tokens represent resources or execution processes that move through the network.

Application to multi-agent systems: places correspond to task states (waiting, executing, completed), transitions correspond to agent actions, tokens represent specific tasks or requests passing through the system.

Petri nets allow formal analysis of critical properties: Reachability (whether the system can reach a desired state), Liveness (whether every transition can eventually fire from any reachable state, which rules out deadlock), Boundedness (whether the number of tasks in the system is bounded).

### Process Algebras

Process algebras - formal languages for describing parallel processes and their interactions. CSP (Communicating Sequential Processes) allows describing the behavior of agents and supervisors through sequences of actions. An agent is described as a cyclic process: receiving a task, processing it, sending the result, returning to waiting. A supervisor is described in mirror fashion: sending a task, waiting for the result, looping.

Usefulness for multi-agent systems: formal verification (it is possible to mathematically prove the absence of deadlocks before launching the system), analysis of all possible interleavings (orderings of alternating actions of parallel agents), automatic verification of interaction protocols through model checking.

### Choreography vs Orchestration

Two fundamental approaches to coordination: Orchestration (centralized control, the conductor coordinates everyone, agents depend on the orchestrator, single point of failure exists, complexity resides in the orchestrator, changes are localized in the orchestrator, debugging is easier) vs Choreography (decentralized control, agents know the protocol and follow it, agents depend on each other, no single point of failure, complexity is distributed across agents, changes require updating all participants, debugging is harder).

When to use which: Orchestration for well-defined business processes where control is needed; Choreography for high agent autonomy where resilience matters more than control.

## Routing and Dispatching

The first task of the orchestrator is to determine which agent should handle an incoming request or task.

### Static Routing

The simplest approach is to define routing rules in advance. If a request contains the keyword "booking" - route to the booking agent. If "complaint" is mentioned - to the support agent. If the question is about balance - to the account management agent.

Static routing is simple to implement and understand. Rules are easy to verify and debug. But it is inflexible: real requests often do not fit into predefined categories.

### Dynamic Routing

A more advanced approach is to use a language model to determine the route. The orchestrator analyzes the request, understands its intent, and makes a routing decision based on semantics rather than keywords.

Dynamic routing is more flexible but more expensive - each routing decision requires an LLM call. It is also less predictable: two similar phrasings may be routed to different agents.

The compromise option is hybrid routing. Fast static rules are applied first. If they do not yield a definitive answer, an LLM classifier is engaged. This combines the speed of static rules with the flexibility of dynamic ones.

### Multi-Routing

Some tasks genuinely require the participation of multiple agents. A good orchestrator must be able to recognize such situations and route the task to multiple agents in parallel or sequentially.

With parallel routing, the task goes to multiple agents simultaneously. Each handles its own aspect, and the results are then combined. This is fast but requires a result aggregation mechanism.

With sequential routing, the task passes through a chain of agents, where each enriches or refines the result of the previous one. This is slower but allows more nuanced processing.

## Load Balancing

When the system has multiple agents of the same type (for example, three order processing agents), the question arises: how to distribute incoming tasks among them?

**Round-robin:** the simplest algorithm - cyclic distribution. The first task goes to the first agent, the second to the second, the third to the third, the fourth back to the first. This is fair and simple but does not account for the fact that different tasks require different amounts of time. If one agent gets three complex tasks in a row, it will be overloaded while others sit idle.

**Least connections:** a smarter approach - route the task to the agent with the fewest current tasks. This balances the load better but requires tracking each agent's state. Task count is an imperfect metric: one agent may have three simple tasks, another - one complex one.

**Weighted routing:** if it is known that agents have different performance capacities (for example, one runs on more powerful hardware or uses a faster model), weights can be assigned. More performant agents receive more tasks.

**Adaptive load balancing:** advanced systems adapt distribution based on actual performance. They track each agent's task execution time and automatically adjust weights. An agent that has become slower (possibly due to external service degradation) receives fewer tasks without manual intervention.

## State Management Across Agents

When multiple agents collaborate, the question of how they share and manage state becomes critical. Two fundamental approaches exist, with hybrid options in between.

**Shared state (blackboard model).** All agents read from and write to a common state object. LangGraph implements this: the graph state is the shared context, and each node (agent) receives it, modifies it, and returns updates. Advantages: any agent can see what other agents have produced, simple to reason about. Disadvantages: concurrent writes can conflict (LangGraph uses reducer functions to handle this), and the state can grow unboundedly if agents are not disciplined about what they add.

**Isolated state with message passing.** Each agent maintains its own private state and communicates only through explicit messages. The A2A protocol supports this model: agents exchange Tasks and Messages, each maintaining internal state independently. Advantages: no state corruption from concurrent access, easier to scale, cleaner security boundaries (Agent A cannot see Agent B's internal data). Disadvantages: agents must explicitly communicate everything they need. Nothing is implicitly shared.

**CQRS-like patterns for agent systems.** Inspired by Command Query Responsibility Segregation from microservice architecture: one agent writes decisions (commands), another reads results (queries), and they communicate through an event log. This provides a clean audit trail and allows replaying the decision sequence for debugging. Event sourcing (storing the complete event history rather than current state) enables time-travel debugging, replaying the exact sequence of agent interactions that led to a problem.

**Conflict resolution when agents modify shared state.** When two agents simultaneously try to update the same field, a resolution strategy is needed. LangGraph's reducer functions define how to merge concurrent updates (e.g., append messages rather than overwrite). Timestamp-based resolution (last write wins) is simple but can lose data. Semantic merging (agents negotiate on conflicting updates) loses less data but adds latency.

## Error Handling in Multi-Agent Systems

A single agent failing in a multi-agent pipeline can cascade unpredictably. Error handling strategies must account for partial failures, compensating actions, and graceful degradation.

**What happens when one agent fails mid-task.** Consider a 3-agent pipeline: Agent A extracts data, Agent B analyzes it, Agent C generates a report. If Agent B fails after Agent A succeeds, you have a partial result. The orchestrator must decide: retry Agent B (transient failure?), reassign to a backup agent (Agent B is down?), or degrade gracefully (return Agent A's raw output with a disclaimer?).

**Retry strategies.** Exponential backoff with jitter for transient failures (rate limits, temporary unavailability). Maximum retry count per agent (3-5 attempts is typical). Idempotency checks: if Agent B partially completed before failing, retrying should not duplicate work. Circuit breaker pattern: if an agent fails repeatedly, stop sending it work and fall back to an alternative.

**Saga pattern for multi-agent transactions.** Borrowed from microservice architecture: each agent action is paired with a compensating action. Agent A books a hotel, then Agent B books a flight, then Agent C charges payment. If Agent C fails, the saga cancels the flight and then the hotel. Compensation is a new action with its own failure modes: a cancellation can fail, cost a fee, or be impossible once a fare is non-refundable, and until the last compensation finishes, other processes can see the partial state. A saga gives eventual consistency at best, and only for the invariants you designed compensations for, so plan for failed compensations, reconciliation, and a route to a person for the cases no compensation covers. See the Saga Pattern discussion in the Conflict Resolution section below.

**Graceful degradation tiers.** Tier 1: retry the failed agent. Tier 2: fall back to a simpler model (cheaper agent as backup). Tier 3: return partial results with a warning. Tier 4: honestly report the failure. Each tier should be configurable per agent and per task criticality.

## Resource Management Across Agents

Multi-agent systems multiply resource consumption. Without explicit budgeting, costs and latency grow uncontrollably.

**Token budgets per agent.** Each agent should have a maximum token budget per invocation. A research agent that is allowed unlimited tokens will produce exhaustive but expensive results. Setting a budget forces the agent to be concise. Frameworks differ in what they enforce: some offer per-step timeouts and recursion or step limits, and a token cap usually has to be set on the model call or enforced by the orchestrator. The total session budget should be the sum of individual agent budgets plus overhead for orchestration.

**Rate limit sharing.** If all agents use the same LLM provider, they share the same rate limits. A supervisor + 5 workers making simultaneous API calls can exceed rate limits that a single agent would not. Solutions: a shared rate limiter that all agents check before making API calls, or a proxy (LiteLLM) that manages rate limiting centrally.

**Priority queuing.** Not all agents are equally important. A security-checking agent should take priority over a style-checking agent. When resources are constrained, lower-priority agents wait while higher-priority ones execute immediately.

**Timeout and termination.** Runaway agents, stuck in infinite reasoning loops or retrying endlessly, must be killed. Watchdog patterns: set a maximum wall-clock time per agent (e.g., 60 seconds), a maximum iteration count (e.g., 10 LLM calls), and a total session budget (e.g., $0.50). When any limit is exceeded, the orchestrator terminates the agent and falls back to the degradation tier.

## Conflict Resolution

When multiple autonomous agents work on a shared task, conflicts are inevitable.

### Opinion Conflicts

Imagine a system where one agent analyzes text and considers it positive, while another considers it negative. How to resolve the contradiction?

One approach is voting. If three out of five agents consider the text positive, the majority opinion is accepted. This is democratic but can produce mediocre results in cases where the minority is right.

Another approach is weighted voting. Agents are assigned weights based on their historical accuracy. If an agent with weight 0.8 considers the text negative, and two agents with weights of 0.5 each consider it positive (total 1.0 versus 0.8), the positive assessment wins, but the margin is slim.

The third approach is escalation. In cases of serious disagreement, the decision is passed to a more authoritative agent or even a human. This is slow but reliable for critical cases.

### Resource Conflicts

If two agents simultaneously want to modify the same data or use an external API with a limited rate-limit, a synchronization mechanism is needed.

Classic approaches from parallel programming apply here as well. Locks guarantee exclusive access but create the risk of deadlocks. Optimistic concurrency allows parallel work but requires handling collisions on save. Queues serialize access, sacrificing parallelism for simplicity.

### Formal Resolution Algorithms

**Priority-based resolution:** upon detecting a conflict, the system finds the agent with the highest priority and declares it the winner. Losing agents either roll back their actions (rollback) or defer them for later (defer). Priority can be determined statically by agent role, dynamically by load or proximity to data, or by timestamp.

**Voting schemes:** Plurality (the option with the most votes wins), Majority (more than 50% of votes required), Supermajority (2/3 or more required), Unanimity (100% agreement required), Borda count (weighted rank system).

**Arbitration patterns:** when a conflict arises, the system first checks whether a designated arbiter exists - if so, the conflict is forwarded to it. If no arbiter exists, the system checks whether resolution can be delayed - if so, exponential backoff is applied. If waiting is not possible, the conflict is escalated to a human.

### Connection to Microservice Architecture

**Saga Pattern:** a sequence of local transactions, each paired with a compensating action that semantically reverses it when a later step fails. When booking a trip: agent A books the hotel, agent B books the flight, agent C charges the payment. If a later stage fails, compensating actions run: canceling the flight, canceling the hotel reservation, refunding any payment already taken. There is no atomic rollback, because each compensation can itself fail or be impossible. Write down the domain invariants, record partial states, reconcile failed compensations, and keep manual resolution as the last step. Coordination variants: Choreography (each agent independently knows what to do on failure) or Orchestration (a central coordinator manages the rollback process).

**Event Sourcing:** instead of storing the current state, the system stores the complete sequence of events. Advantages: full traceability of all actions, ability to replay the event sequence for debugging, system state recovery after failures by replaying events.

## Consensus Mechanisms

When it is important for all agents in the system to agree on a specific decision or state, consensus protocols are used.

### Why Consensus Is Needed

In a distributed system, each agent has its own local view of the world. Due to communication delays and parallel processing, these views can diverge. Agent A thinks the task is assigned to it. Agent B thinks the task is assigned to it. As a result, either the task is executed twice, or not executed at all.

Consensus is the process by which all agents arrive at a single agreed-upon decision, despite parallelism and possible failures.

### Simple Protocol

In the simplest case, a dedicated coordinator is used. When a decision needs to be made, all interested agents send their proposals to the coordinator. The coordinator collects the proposals, applies a selection rule (for example, majority vote), and broadcasts the final decision to everyone. Agents confirm receipt, and only then is the decision considered accepted.

This works, but the coordinator is a single point of failure. If it is unavailable, consensus is impossible.

### Distributed Consensus

Systems that tolerate node failure use distributed consensus protocols such as Raft or Paxos. In these protocols, there is no permanent leader - one is elected dynamically. If the leader goes down, the remaining agents elect a new one and continue operating.

Distributed consensus is harder to implement but provides resilience to individual agent failures. For critical production systems, this is often a necessity.

## Agent Lifecycle Management

The orchestrator is responsible for coordinating running agents and for their lifecycle: creation, startup, monitoring, shutdown.

### Dynamic Agent Creation

In a static system, all agents are created at startup and exist permanently. But in many cases, it makes sense to create agents dynamically, as needed.

For example, a document processing system can create an analyzer agent for each incoming document and destroy it after processing. This isolates state (one document's context does not affect another) and allows flexible scaling.

The orchestrator in such a system maintains a pool of agents ready to work, creates new ones when the load increases, and "garbage collects" - terminates inactive agents to free up resources.

### Health Monitoring

Agents can hang, crash, or degrade. The orchestrator must continuously track agent status and respond to problems.

Health checks - periodic checks that an agent is responding and functioning correctly. If an agent fails to respond to several consecutive checks, it is considered non-operational.

Heartbeats - agents periodically send "I'm alive" signals to the orchestrator. Absence of a signal is interpreted as a failure.

Watchdog timers - if an agent does not complete a task within the expected time, a timer fires and the task is reassigned to another agent.

### Graceful Degradation

When agents go down, the system must continue operating, albeit with reduced functionality.

If the flight specialist agent is unavailable, the system can either route requests to a general-purpose agent (with a warning about possible quality reduction) or honestly inform the user that the function is temporarily unavailable. What the system absolutely must not do is silently crash or return an error without explanation.

## Scaling

As load grows, a multi-agent system must scale - handle more requests without performance degradation.

**Vertical scaling:** the simplest path - increase resources: more powerful machines, more memory, faster models. This works up to a certain point but quickly hits a ceiling.

**Horizontal scaling:** a more sustainable approach - adding new agents. If one agent processes 10 requests per second, three agents will process 30. In theory, you can scale to any volume simply by adding instances. In practice, horizontal scaling encounters coordination problems. The more agents there are, the more communication between them, and the more complex synchronization becomes.

**Sharding:** an effective scaling strategy - dividing the system into independent segments. For example, user requests with names A-M are processed by one agent cluster, N-Z by another. Clusters operate independently, minimizing coordination between them. Sharding requires a smart distribution function that evenly distributes load across shards and minimizes the need for cross-shard communication.

**What measurement says about adding agents.** The reasoning above holds for stateless request handling, where three agents really do process three times the requests. It does not hold for agents collaborating on shared work. Anthropic measured teams of 10 to 80 agents building software over 12 hours and found pull request merge rates **falling** as the team grew, with two models opening 876 and 980 pull requests while closing few of them. Throughput went up and integrated output went down.

Two results from the same study bear directly on orchestration design. Prescriptive role assignments and a CEO-style hierarchy produced **negligible improvement** over baseline collaboration, so the org chart is not the lever it looks like. And a job queue in a related experiment absorbed 2.4 million polling requests at 30 per second while accepting 117 jobs, which is what horizontal scaling looks like when the coordination layer has no backpressure.

The practical rule that follows: scale the number of agents freely when their work is independent, and treat every additional agent on shared work as a coordination cost that has to be justified. Module 04, Consensus and Reliability of Multi-Agent Systems has the full failure taxonomy.

**Auto-scaling:** advanced systems automatically scale in response to load changes. When the number of requests grows, new agents are created. When it drops, excess agents are stopped to conserve resources. Auto-scaling requires metrics (how to measure load?), policies (at what load to add agents?), and provisioning mechanisms (how quickly can a new agent be created?).

## Key Takeaways

Orchestration is the invisible but critically important layer of a multi-agent system. Without quality orchestration, even excellent agents will work chaotically and inefficiently.

Routing determines which agent receives a task. Static rules are simple but inflexible. Dynamic routing via LLM is more flexible but more expensive. A hybrid approach combines the best of both.

Load balancing distributes work among agents of the same type. Round-robin is simple, least connections is smarter, adaptive algorithms account for actual performance.

Conflict resolution is necessary when agents disagree or compete for resources. Voting, weighted systems, escalation - tools for different situations.

Consensus ensures consistency in a distributed system. Centralized protocols are simpler, distributed ones (Raft, Paxos) are more reliable.

Lifecycle management includes creating, monitoring, and terminating agents. Dynamic creation provides flexibility, health checks ensure reliability, graceful degradation preserves operability during failures.

Scaling - vertical (more powerful machines), horizontal (more agents), with sharding (independent segments), and automatic (in response to load).
