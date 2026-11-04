# An open investigation can earn an adaptive agent

**Decision.** Whether a task needs an agent that chooses its next step from what it has found, or a fixed workflow whose steps are known in advance.

**Inputs needed.** Whether the next source or tool depends on earlier findings, how many steps a typical case takes, which permissions and side effects the agent would hold, how each finding will be checked, and the budget in tokens and time.

**Options.** A fixed workflow. A fixed workflow with one model step. A bounded single agent with search and read tools. Several agents, only where subtasks are independent and can run in parallel.

**Starting experiment.** Run the fixed workflow and a bounded agent on the same real questions, including some whose answers sit in sources nobody listed in advance, and compare coverage, traceability to sources, useful findings, and cost.

**Evidence that justifies more machinery.** The agent earns its place when it finds what the workflow misses at an acceptable cost. More agents earn theirs when subtasks are independent and the measured gain survives the extra tokens.

**Failure modes.** Reflexive avoidance that forces an open question into a fixed pipeline. An agent holding write permissions it does not need. Findings without sources. Parallel agents on sequential work, where errors compound. No stopping rule.

**Required checks.** A step and cost budget with a stopping rule. Read-only tools unless writes are authorized. Every finding traced to a source. A baseline run on the same questions.

**Where the advice changes.** When the steps are known in advance, such as extracting fields, validating them, and filing the record, a fixed workflow is cheaper and easier to test, and it is enough.

**Activation.** Load it for investigating an outage from logs, metrics, and runbooks, for due diligence where each document points to the next, or for an open research question. The contrasting case is a monthly report built the same way every time. Leave it unloaded for a single lookup, such as fetching an order by its number.

**Sources.** [Module 03, Problem Framing and Baselines: Bounded Exploration](../../03_AI_Agents_Core/00_Problem_Framing_and_Baselines.md#bounded-exploration-when-an-adaptive-agent-earns-its-place). [Module 03, What is an AI Agent: When to Use Agents](../../03_AI_Agents_Core/01_What_is_AI_Agent.md#when-to-use-agents-and-when-not-to). [Module 04, Multi-Agent System Fundamentals: When Multi-Agent vs Single-Agent](../../04_Multi_Agent_Systems/01_MAS_Basics.md#when-multi-agent-vs-single-agent-the-decision-framework). Claims `multi-agent-scaling-by-task`, `multi-agent-research-token-cost`, `deployed-agents-practice-survey`.
