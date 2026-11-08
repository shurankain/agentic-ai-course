# AI Agent Architectures

If an AI agent is an autonomous system capable of solving tasks, then the agent architecture is its internal design that determines how it thinks, plans, and acts. Over the past several years, researchers have developed architectural patterns, each embodying a distinct philosophy for approaching problem-solving.

Choosing an architecture is more than a technical decision. It determines how the agent will interact with the world: will it impulsively react to every stimulus or carefully plan its actions? Will it learn from its mistakes or forget them immediately? Will it consider alternative paths or follow a single trajectory?

Simon Willison's definition, from September 2025, is short and precise: **"An LLM agent runs tools in a loop to achieve a goal."** LLM, tools, loop, goal. Everything else is implementation detail. The architectures below are different strategies for how that loop operates.

A useful framing for why these architectures matter comes from Karpathy's **Software 1.0 / 2.0 / 3.0** taxonomy (talk at Y Combinator's AI Startup School, June 2025): Software 1.0 is code written by humans. Software 2.0 is neural network weights, trained instead of written. Software 3.0 is natural-language prompts that program LLMs. Agent architectures carry that idea past a single call: they determine how agents plan, reason, and act when assembling solutions.

---

## Academic Foundations of Agent Architectures

### Classical Definitions of Agency

Before examining specific architectures, it is important to understand the academic foundations on which modern AI agents are built.

**Russell & Norvig (AI: A Modern Approach, 2021)**

The classical definition views an agent through a cyclical process of perception and action. The agent perceives its environment through sensors (perceive), reasons about the best action (reason), executes it through effectors (act), and learns from the results (learn). This cycle repeats continuously, creating a feedback loop between the agent and the environment. Each action affects the environment, the changed environment is perceived anew, and the process continues. This definition remains the foundation for understanding agent systems.

**Wooldridge (Multi-Agent Systems, 2009)**

Wooldridge identified four key properties of agents. These properties form a practical checklist for evaluating how "agentic" a system truly is. A simple chatbot may exhibit only reactivity, while a production agent should demonstrate all four properties to varying degrees.

| Property | Description | Manifestation in LLM Agents |
|----------|-------------|------------------------------|
| **Autonomy** | Acts without direct intervention | Agent independently selects the next step |
| **Social Ability** | Interacts with other agents | Multi-agent systems, A2A (Agent-to-Agent Protocol)/MCP protocols |
| **Reactivity** | Responds to environmental changes | Processing tool outputs, error recovery |
| **Proactivity** | Initiates actions toward goals | Goal-directed planning |

These four properties help assess the "agentness" of a system: the more properties are expressed, the more "agentic" the system is.

### Andrew Ng's 4 Agentic Design Patterns

In 2024, Andrew Ng (founder of DeepLearning.AI, co-founder of Google Brain) proposed a practical taxonomy of four key agentic design patterns:

**1. REFLECTION**: the agent evaluates and improves its own results. This is a self-criticism pattern: after generating a response, the agent analyzes its quality, identifies weaknesses, and iteratively improves it. Includes quality checks, output validation, and gradual solution refinement.

**2. TOOL USE**: the agent extends its capabilities through external tools. Instead of relying solely on its own knowledge, the agent delegates tasks to specialized systems: makes API calls to retrieve data, executes code for computations, queries databases for precise information.

**3. PLANNING**: the agent breaks complex tasks into manageable subtasks. Instead of trying to solve everything at once, the agent formulates a strategy, decomposes the problem into a sequence of steps, and manages progress toward intermediate goals.

**4. MULTI-AGENT**: multiple agents collaborate to solve a task. Each agent has a specialized role, agents can debate to reach consensus, and they divide work according to their competencies.

**Applying the patterns:**

These patterns are not mutually exclusive: production agents typically combine several of them. For example, a RAG agent uses Tool Use for retrieval plus possibly Reflection for relevance assessment. A coding agent combines Planning for decomposition, Tool Use for code execution, and Reflection for test verification. A research agent combines Planning, Tool Use for search, and a Multi-agent approach with different specializations.

### Validated Academic Patterns

The most influential research papers that shaped modern architectures are listed below. Each paper introduced a pattern that production agent frameworks adopted, and coding agents and research systems combine these patterns into hybrid architectures.

| Pattern | Authors (Year) | Key Idea |
|---------|----------------|----------|
| **ReAct** | Yao et al. (2022) | Interleaving reasoning and actions |
| **Plan-and-Execute** | Wang et al. (2023) | Separating planning from execution |
| **Self-Refine** | Madaan et al. (2023) | Iterative improvement through self-feedback |
| **Reflexion** | Shinn et al. (2023) | Verbal reinforcement through self-reflection |
| **Tree of Thoughts** | Yao et al. (2023) | Exploration of alternative reasoning paths |

Each of these patterns is examined in detail below.

---

## ReAct: Reasoning and Acting as a Unified Process

### Philosophy

ReAct (Reasoning + Acting) is an architecture that unifies two fundamental cognitive processes: reasoning and acting. The name reflects the key idea: the agent does not simply act, it thinks aloud, explaining its logic before each step.

Consider a detective investigating a case. They do not silently collect evidence: they verbalize their reasoning: "Interesting, a red hair was found at the crime scene. I need to check which suspects have red hair." Then they take action, checking the suspects. Upon receiving a result, they reason again: "Two of them have red hair. Now I need to establish each one's alibi."

A ReAct agent works the same way. Each cycle of its operation consists of three phases: Thought (reasoning), Action (acting), and Observation (observing the result). This structure makes the decision-making process transparent and debuggable.

### Anatomy of the ReAct Cycle

The ReAct cycle begins with reasoning. The agent analyzes the current situation and articulates what it needs to do and why. This is not decoration, reasoning helps the model focus on the correct next step and avoid impulsive decisions.

After reasoning, the agent selects an action from the available set of tools. It specifies the tool name and parameters for the call. The action choice logically follows from the preceding reasoning: it is not a random selection but a justified decision.

After executing the action, the agent receives an observation: the tool's output. This could be a search engine response, a computation result, file contents, or any other information. The observation becomes input for the next reasoning step.

The cycle repeats until the agent reaches a final answer or exhausts the iteration limit.

### Strengths of ReAct

The main advantage of ReAct is **reasoning transparency**. A developer can inspect at any point what the agent was thinking and why it made a particular decision. This makes debugging and understanding system behavior tractable. In production systems, ReAct agent logs enable rapid problem diagnosis and prompt improvement.

ReAct also stands out for its **simplicity of implementation**. No complex planning or memory mechanisms are needed: a well-formulated prompt and an execution loop are sufficient. A minimalist implementation can fit in 50-100 lines of code.

**Cost efficiency** is another important advantage. ReAct requires a minimal number of LLM calls: typically 5-10 per task. This makes it accessible even on a limited budget.

The architecture works well for a **broad range of tasks**, especially when a solution can be found in a few sequential steps: information search, simple data analysis, question answering with tool use.

### Limitations of the Architecture

However, ReAct has significant limitations. The agent **cannot plan ahead**: each decision is made based on the current state, without considering a global strategy. This is like a chess player thinking only one move ahead. For tasks requiring multi-step strategies, this is critical.

ReAct is **prone to looping**. The agent can endlessly repeat the same actions if it does not get the expected result. It lacks a mechanism for recognizing: "This approach is not working; I need to try something fundamentally different." A practical solution is limiting max_iterations and detecting repeating patterns.

**Absence of learning** means the agent does not improve over time. Each task is solved "from scratch," without leveraging experience from previous attempts. For recurring task types, this is inefficient.

Finally, the **greedy strategy** for action selection can lead to suboptimal solutions. The agent always picks what seems best right now, without exploring alternative paths.

---

## Plan-and-Execute: Think First, Then Act

### Philosophy

Plan-and-Execute represents an entirely different philosophy. Instead of reactively responding to each step, the agent first creates a complete plan for solving the task, then methodically executes it.

This architecture is inspired by how experienced professionals work. An architect does not start building a house by laying bricks one after another on intuition. They create a complete blueprint: foundation, walls, roof, utilities. Only with a whole design in view do they begin implementation.

Plan-and-Execute consists of two independent components: the Planner and the Executor. The Planner analyzes the task and breaks it into a sequence of concrete steps. The Executor takes those steps one by one and carries them out.

### Two-Phase Architecture

The planning phase is a creative process. The Planner receives the task and the list of available tools. Its job is to create a step-by-step plan where each step is concrete, executable, and logically follows from the previous one.

A good plan accounts for dependencies between steps. You cannot analyze data that has not yet been collected. You cannot send a report that has not been written. The Planner must arrange steps in the correct order.

The execution phase is methodical work. The Executor takes the plan and carries it out step by step. For each step, it determines which tool to use and with what parameters. The result of each step is saved and can be used in subsequent steps.

### Adaptive Replanning

A key feature of advanced Plan-and-Execute implementations is the ability to replan. The real world is unpredictable: tools can return errors, data can differ from expectations, new information can emerge.

When the Executor encounters a problem it cannot resolve within the current plan, it returns to the Planner. The Planner analyzes the situation: what has already been completed, what went wrong, what alternatives exist. Then it creates a new plan that accounts for the current reality.

This makes the agent resilient to the unexpected. It does not give up at the first error but searches for workarounds.

### Advantages and Trade-offs

**Advantages of Plan-and-Execute:**

**1. Global optimization**: the Planner sees the entire task and can arrange an optimal sequence of steps. This prevents situations where the agent takes a step that later needs to be undone.

**2. Predictability**: with a plan, it is easier to estimate execution time and required resources. This is critical for production systems where SLA guarantees are needed.

**3. Parallelization**: if the plan contains independent steps, they can be executed in parallel. ReAct, being strictly sequential, does not offer this possibility.

**4. Easier debugging**: when something goes wrong, the plan can be analyzed separately from execution. "Was the plan correct? Or was the problem in execution?"

**Trade-offs and limitations:**

**1. Planning overhead**: creating a plan requires an additional LLM call, increasing latency and cost. For simple tasks, this overhead may be unjustified.

**2. Plan fragility**: if the situation changes rapidly, the plan can become stale. Dynamic tasks require frequent replanning, which negates the advantages.

**3. Implementation complexity**: two components (planner and executor) must be implemented instead of one, their interaction configured, and replanning scenarios handled.

**4. Over-planning risk**: sometimes the agent spends too much effort creating a perfect plan for a simple task where ReAct would have been faster.

---

## Reflexion: Learning Through Self-Analysis

### Philosophy

Reflexion adds a capability to the agent that distinguishes experts from novices: the ability to learn from mistakes. A reflecting agent analyzes what went wrong and how to fix it before it tries again.

Consider a student preparing for an exam. An inexperienced student who receives a poor grade simply rereads the textbook. An experienced student analyzes their mistakes: "I did not understand topic X, confused concepts Y and Z, did not spend enough time on practice." This analysis guides further preparation.

A Reflexion agent works similarly. After each attempt to solve a task, it evaluates the result, analyzes errors, and formulates lessons. These lessons are stored in memory and used in subsequent attempts.

### Three Components of Reflexion

The Reflexion architecture includes three interacting components: Actor, Evaluator, and Reflector.

The Actor executes the task using available tools. This can be any base architecture: ReAct, a simple agent, or even a program.

The Evaluator assesses the Actor's output. The assessment can be binary (success/failure), numeric (completion percentage), or textual (detailed analysis). The Evaluator answers the question: "How well was the task performed?"

The Reflector analyzes failed attempts. It looks for root causes of errors, formulates lessons, and proposes improvements. The Reflector's output is knowledge that will help avoid the same mistakes in the future.

### Memory as a Key Element

Unlike ReAct and Plan-and-Execute, Reflexion necessarily uses memory. Without memory, reflection is meaningless: lessons must be stored somewhere.

In the paper, the memory holds verbal reflections on failed trials of the same task, such as "the function ignores empty input", and is capped at one to three of them (Shinn et al., NeurIPS 2023, arXiv 2303.11366). Before each new attempt, the agent reads those reflections and changes its approach.

Keeping general lessons across tasks, such as "When working with API X, the request rate limit must be considered" or "Tasks of type Y are better decomposed into subtasks", is an extension the paper did not test. ExpeL (Zhao et al., AAAI 2024, arXiv 2308.10144) built it: the agent drew insights from a set of training tasks and recalled them on new ones.

### When Reflexion is Particularly Useful

Reflexion delivers the best results in specific scenarios:

**1. Tasks with clear success criteria**: unit tests for code, correct answers in math, compliance with a specification. The Evaluator can objectively determine success or failure.

**2. Iterative tasks**: where multiple attempts are possible and acceptable. Producing ideal code, writing high-quality text, optimizing a solution. One attempt may be insufficient, but there is an opportunity to improve.

**3. Informative errors**: when failure contains useful information. For example, a traceback on an exception points to a specific line. Or tests reveal which edge cases were not handled. Uninformative errors ("something went wrong") provide no material for reflection.

**4. Patterns of success and failure**: tasks where there are recurring types of errors and successful strategies. Debugging often falls into the same categories of problems. API integration has typical error patterns (rate limits, authentication, malformed requests).

**5. Long-term application**: if the agent solves many similar tasks and keeps its lessons across them, as ExpeL does, accumulated reflections pay off. For one-off tasks, the Reflexion overhead may be unjustified.

**Typical use cases:**
- Code generation with automated tests
- Math problems with verifiable answers
- Text generation per strict specification (legal documents, technical writing)
- API integration where errors are predictable and categorizable
- Optimization tasks where metrics can be iteratively improved

### Reflexion's Connection to Meta-Learning: Learning to Learn

Reflexion is often read as **meta-learning** (learning to learn) for LLM agents. The reading holds within one task, across its trials. Across tasks it needs a memory that outlives the task, as in ExpeL.

**What is Meta-Learning:** In traditional machine learning, a model learns to solve a specific task. In meta-learning, the model learns **how to learn**, it acquires the ability to quickly adapt to new tasks.

**Reflexion as Meta-Learning** achieves this through three mechanisms:

**1. Learning from Self-Generated Experience**: the agent generates a training signal from its own experience, without labeled data from experts. After a failure, it analyzes: "Why did I fail? What did I learn?" These insights guide its next attempt at the task.

**2. Fast Adaptation (Few-Shot Learning)**: after one or more failed trials, the agent improves on the same task within a few attempts. The paper measured gains across trials of a task and reported no transfer to other tasks.

**3. Episodic Memory as Meta-Knowledge**: a memory of generalized lessons ("recursive tasks benefit from memoization," "on API timeout use exponential backoff") instead of specific solutions ("the answer to task X is 42") is what would carry experience to new tasks. Reflexion's own memory keeps the reflections of one task.

**Formal connection to MAML:** Model-Agnostic Meta-Learning finds parameter initializations for fast adaptation. Reflexion achieves a similar effect **without modifying model weights**, using prompt conditioning. This is a form of **in-context meta-learning**.

**Practical implications:**
1. **Transfer learning**: lessons carried from one task type to similar ones can help, as ExpeL showed, and Reflexion itself did not test it
2. **Curriculum learning**: start with simple tasks, accumulate reflections, transition to complex ones
3. **Memory organization**: organize reflections by task type (coding_lessons, research_strategies, general_patterns) for efficient retrieval

---

## LATS: Exploring the Solution Space

### Philosophy

LATS (Language Agent Tree Search) combines language agents with classical search algorithms. Instead of following a single path, LATS explores many alternative paths and selects the best one.

Consider a chess grandmaster. They do not simply make the first move that looks good. They mentally play through multiple variations: "If I move here, the opponent might respond this way or that way. In the first case I'll have an advantage; in the second, I'll lose."

LATS applies this idea to AI agents. The agent generates several possible actions, evaluates each one, and selects the most promising. But it does not discard alternatives entirely: if the chosen path turns out to be a dead end, it can backtrack and try another.

### Tree-Based Search Structure

LATS represents the solution process as a tree. The root is the initial state (the task). Each node is a state after some sequence of actions. Edges are actions that transition from one state to another.

Search begins at the root. The agent generates several possible actions from the current state. This is called "expanding" a node. Each action creates a new child node.

The agent then evaluates each new node: how close is this state to the goal? This is "simulation", predicting the success of the path.

Evaluations propagate up the tree: "backpropagation." Nodes leading to good results receive high scores. Nodes leading to dead ends receive low scores.

On the next iteration, the agent selects the node with the best score for expansion. Gradually, a tree is built where more attention is given to promising directions.

### Balancing Exploration and Exploitation

The key problem in search is balancing exploration and exploitation. Exploration means trying new, unknown paths. Exploitation means deepening into already known good paths.

Too much exploration: the agent wastes resources on unpromising directions. Too much exploitation: the agent can get stuck in a local optimum, missing a better solution.

LATS uses the UCB (Upper Confidence Bound) formula for balancing. This formula considers both the node's score and the number of times it has been visited. Rarely visited nodes receive a "curiosity bonus" that encourages the agent to explore them.

### Rollout Strategies: Evaluating the Future

A **rollout** in LATS is a way to assess how promising a tree node is by "looking" into the future. The choice of rollout strategy determines the quality and cost of the search.

**Three main rollout approaches:**

**1. Random Rollout (Monte Carlo)**: the simplest approach where random actions are taken from the current node to a terminal state. Fast, but has high variance. Suitable when the number of actions is small and the state space is limited.

**2. LLM-guided Rollout**: using a language model for intelligent trajectory completion. The model generates a plausible continuation from the current state to the final answer. Produces more realistic estimates, but each rollout requires an expensive LLM call.

**3. Truncated Rollout with Value Function**: a hybrid approach: a short rollout of a few steps plus state evaluation via a value function. Balances accuracy and speed. AlphaGo used a related mix: it scored each leaf by combining its value network's estimate with the outcome of a fast rollout played to the end of the game (Silver et al., Nature, 2016), and AlphaGo Zero dropped the rollouts and kept the value network alone.

### Value Function: State Evaluation

The value function V(s) estimates the "value" of a state: the expected reward from that state to the end of the task. In the context of LLM agents, the value function can be implemented in three ways:

**1. LLM as critic**: the model evaluates the current state on a 0-1 scale, estimating the probability of reaching the correct solution. Flexible, but requires an additional LLM call per evaluation.

**2. Reward Model**: if a trained reward model is available (e.g., from RLHF), it is used to directly predict state value. Fast and accurate, but requires prior training.

**3. Heuristic Rules**: a set of heuristics for rapid evaluation: are there progress indicators, are there obvious errors, is the solution approaching a final answer. The fastest approach, but requires domain knowledge to develop good heuristics.

### Computational Cost and Applicability

LATS is the most computationally expensive of the architectures discussed. Each iteration requires multiple model calls: generating candidates, evaluating each one, possibly reflecting.

**Cost estimate:** With typical parameters (3-5 candidates per node, tree depth 5, width 4), a single task can require approximately 100 LLM calls. That is 10 to 20 times the calls of ReAct (5-10 calls) and 5 to 10 times those of Plan-and-Execute (10-20 calls).

**LATS is justified when:**
- The cost of error is high (critical decisions, financial transactions)
- There are many possible paths with no obvious best choice
- Sufficient computational budget is available
- Finding the optimal, not just an acceptable, solution matters
- The task has a clear quality metric for evaluating intermediate steps

---

## Advanced Reasoning Techniques

### From Chain-of-Thought to Tree-of-Thought

Chain-of-Thought (CoT) was a breakthrough in LLM reasoning, the model "thinks aloud," sequentially building a logical chain to the answer. But linear chains have a fundamental flaw: a single error in the middle of the reasoning corrupts the entire result. There is no way to go back and try an alternative path.

Tree-of-Thought (ToT) overcomes this limitation by turning the linear chain into a tree. Instead of a single reasoning path, the agent explores multiple branches, evaluates each, and deepens into the most promising ones.

Consider a mathematician solving a complex problem. They do not write a single solution from start to finish. They try approach A, realize it leads to a dead end, go back, and try approach B. ToT formalizes this natural thinking process.

### Tree-of-Thought Structure

ToT consists of four components.

**Decomposition**: breaking the problem into intermediate thoughts. Each thought is a reasoning step small enough to be evaluated and significant enough to make progress toward a solution.

**Generation**: generating possible continuations for the current node. The model proposes several alternative next steps. This can be sampling (generating multiple variants) or propose (explicitly requesting variants).

**Evaluation**: assessing the quality of each step. The model is a critic of its own ideas, determining which branches are promising and which lead to dead ends. The evaluation can be numeric (probability of success) or categorical (sure/maybe/impossible).

**Search**: the tree traversal algorithm. Classical strategies apply here: BFS (breadth-first search) or DFS (depth-first search).

### BFS vs DFS: Exploration Strategies

The choice of search strategy critically affects ToT efficiency. Each strategy has its trade-offs.

**BFS (Breadth-First Search)** explores the tree level by level. First all nodes at the first level, then the second, and so on.

**BFS advantages:**
- Guarantees finding the shortest path to a solution
- Finds all solutions at a given depth
- Works well when the solution is shallow (2-4 levels)

**BFS disadvantages:**
- Requires storing all nodes at the current level in memory
- Exponential growth for wide trees (branching factor 5, depth 4 = 625 nodes)
- Many LLM calls to evaluate all nodes

**When to use BFS:** tasks with shallow solutions, when finding the optimal path matters, when there is budget to explore the full breadth.

**DFS (Depth-First Search)** goes deep along one branch to the end, then backtracks and tries alternatives.

**DFS advantages:**
- Memory-efficient (stores only the current path)
- Quickly finds any solution (not necessarily optimal)
- Fewer LLM calls if the first branch succeeds

**DFS disadvantages:**
- Can get stuck in very deep branches
- Does not guarantee an optimal solution
- Requires a depth limit to prevent infinite search

**When to use DFS:** solutions are deep, memory is limited, any valid solution is sufficient.

**Beam Search**: a practical trade-off that retains the k best nodes at each level (typically k=3-5). Limiting the breadth of exploration keeps the search manageable, which makes beam search the usual starting point for a tree search with a fixed budget.

### Monte Carlo Tree Search and LLMs

MCTS (Monte Carlo Tree Search), the algorithm that gained fame in AlphaGo, also finds application in LLM agents. MCTS adds statistical sampling and exploration/exploitation balancing to tree search.

The MCTS cycle consists of four phases:

**Selection**: descending the tree from root to leaf using UCB (Upper Confidence Bound) for node selection. UCB balances exploitation (selecting nodes with high scores) and exploration (selecting rarely visited nodes).

**Expansion**: adding new child nodes to the selected leaf. Each node is a potential action or thought.

**Simulation**: a "rollout" from the new node to a terminal state. In the LLM context, this can be a quick completion of reasoning to a final answer.

**Backpropagation**: updating the statistics of all nodes on the path from leaf to root. If the rollout led to success, all nodes along the path receive a bonus.

UCB formula for node selection:

$$UCB(i) = \frac{Q(i)}{N(i)} + c \cdot \sqrt{\frac{\ln N(parent)}{N(i)}}$$

Where Q(i) is the cumulative reward of the node, N(i) is the visit count, c is the exploration coefficient. The first term is exploitation (selecting successful nodes); the second is exploration (giving a chance to under-explored nodes).

MCTS is particularly effective for tasks with large solution spaces and delayed reward, when reasoning quality can only be evaluated at the end.

### Graph-of-Thought (GoT)

Tree-of-Thought constrains reasoning to a tree structure: each node has exactly one parent. **Graph-of-Thought** (Besta et al., AAAI 2024) removes this constraint. This allows arbitrary graph structures where nodes can have multiple parents and multiple children.

The key capability this opens up is **merging**, combining partial solutions from different branches into a single refined solution. In ToT, if two branches each discover useful partial insights, those insights remain isolated in separate branches. In GoT, a new node can aggregate the best aspects of both branches.

GoT defines three transformation types:
- **Generation**: create new thoughts from existing ones (same as ToT expansion)
- **Aggregation**: merge multiple thoughts into one (the novel capability)
- **Refinement**: improve a single thought through iteration

**Results:** On sorting, GoT improved quality by 62% over ToT while cutting cost by more than 31%, through reuse of intermediate reasoning (Besta et al., AAAI 2024). The paper also evaluated set intersection, keyword counting, and document merging.

**Trade-off:** GoT requires explicit graph management: the orchestrator must decide when to merge branches and how to handle conflicting partial solutions. This adds complexity compared to the natural tree structure of ToT. GoT is most useful when the solution structure is known in advance (e.g., "we need to combine information from sources A, B, and C") and less useful for open-ended exploration where the optimal structure is unknown.

### ReWOO: Reasoning Without Observation

Most agent architectures (ReAct, Plan-and-Execute, LATS) interleave reasoning with tool execution: the agent reasons, calls a tool, observes the result, reasons again. ReWOO (Xu et al., 2023) takes a radically different approach: **generate the entire plan and all tool calls upfront, then execute all of them without re-calling the LLM.**

The architecture has three components:
1. **Planner**: generates the full plan with all tool calls in a single LLM pass
2. **Worker**: executes the planned tool calls in order, filling each #E placeholder with the earlier result; a tool can itself be a language-model call
3. **Solver**: takes the original query, the plan, and all tool results, and generates the final answer in one LLM pass

**Token efficiency:** On HotpotQA, ReWOO used about 5x fewer tokens than ReAct (Xu et al., 2023), because intermediate observations are not fed back into the LLM's context. The saving grows with the number and size of tool results a task needs. In ReAct, each tool result is added to the growing prompt; in ReWOO, results are consumed only once at the end. ReWOO also showed 4% accuracy improvement on HotpotQA.

**Trade-off:** ReWOO is fragile when the next step depends on what an earlier result says. A step can take an earlier result as its input, because the planner writes placeholders (#E1, #E2) that are filled in before the later calls run (Xu et al., arXiv 2305.18323). The structure of the plan, though, is fixed before any execution, so an empty result, an unexpected answer, or an environment the planner cannot see does not change which steps run. The paper's own limitation is a task such as finding an object in an unfamiliar room, where a planner without observations has to enumerate every possible plan. This makes ReWOO best suited for queries where the plan is predictable: parallel data lookups, information gathering from known sources, and chains of lookups whose shape is known in advance.

**When to choose ReWOO over ReAct:** When you need to minimize LLM calls and costs and the plan structure is predictable, including chains where one lookup feeds the next. When to choose ReAct: when tool results decide which step comes next, when the plan must adapt to intermediate findings.

### O1-style Reasoning: Inference-time Compute

OpenAI's o1 series models demonstrated a paradigm shift: instead of scaling model size, one can scale computation at inference time. The model "thinks longer" on complex questions.

The connection to agent architectures is direct:
- **Extended thinking**: the model generates internal reasoning before the answer, similar to a "scratchpad" in ReAct
- **Search and backtracking**: the internal search resembles ToT/MCTS but is built into the generation process itself
- **Self-correction**: the model corrects errors in its reasoning, like Reflexion

The o1-style approach blurs the boundary between "prompt engineering" and "architecture design." The ability for deep reasoning becomes a property of the model itself, not an external agent framework.

For practitioners, this means: if the model has built-in reasoning (like o1 or Claude with extended thinking), the agent architecture can be simplified. Complex techniques like ToT may be redundant because the model already does something similar internally.

**How internal search differs from explicit ToT/MCTS:** Explicit ToT explores a tree through multiple separate LLM calls: the orchestrator manages the tree structure externally. Reasoning models perform a similar search within a single generation pass, exploring, backtracking, and evaluating paths as part of their extended token output. This is more token-efficient (one context window vs. many parallel calls) but less controllable (the search process is hidden or semi-transparent).

**Choosing the right architecture:**

The decision of whether to use a reasoning model's built-in search or an explicit external architecture depends on the task structure and the level of control required. The following table provides concrete guidance for common scenarios.

| Scenario | Recommended Approach | Why |
|----------|---------------------|-----|
| Complex reasoning, single question | A reasoning model with a thinking mode | Built-in search is sufficient; lower orchestration overhead |
| Multi-step task with external tools | ReAct with a reasoning model | Tool calls need real execution; reasoning improves tool selection |
| Long-running task, many tools, human oversight | Plan-and-Execute | Explicit plan provides checkpointing and auditability |
| Exploration with verifiable outcomes | Explicit ToT/MCTS + PRM | Full control over search with custom evaluation functions |

**Cost consideration:** A reasoning model may use 5,000-20,000 thinking tokens internally on a complex problem, but this is often cheaper and faster than orchestrating 10-50 separate LLM calls in explicit ToT. The trade-off shifts when you need fine-grained control over the search process or domain-specific evaluation at each step.

### Self-Consistency: The Power of Multiple Opinions

Self-Consistency is an elegant technique for improving reasoning reliability without a complex tree structure. The idea is simple: generate several independent reasoning chains and take the majority answer.

Why does this work? Different reasoning paths may lead to different intermediate steps, but the correct answer is usually reached by multiple paths. Erroneous reasoning, however, produces random, inconsistent answers.

Self-Consistency algorithm:
1. Generate k independent CoT reasoning chains (with temperature > 0)
2. Extract the final answer from each chain
3. Select the answer with the highest frequency (majority voting)

Self-Consistency is particularly effective for tasks with discrete answers: math, programming, factual QA. For open-ended tasks with many valid answers, more sophisticated aggregation methods are needed.

An important advantage of Self-Consistency is parallelizability. All k reasoning chains are independent and can be generated in parallel, distinguishing this approach from sequential methods like Reflexion.

### Integration with Agent Architectures

Advanced reasoning techniques do not exist in isolation. They combine with base architectures.

**ReAct + Self-Consistency**: execute several independent ReAct trajectories and select the consensus result. Especially useful for tasks with uncertainty.

**Plan-and-Execute + ToT**: use ToT to generate the plan, then execute it. The tree allows exploring alternative plans.

**LATS as integration**: LATS (Language Agent Tree Search) is literally MCTS applied to the agent context. Tree nodes are agent states, actions are tools, rollout is evaluation of the final result.

Practical advice: start simple (ReAct or basic CoT), add Self-Consistency for improved reliability, move to ToT/MCTS only if the task demands deep search.

---

## The Augmented-LLM Progression (Anthropic, 2024)

Anthropic's "Building Effective Agents" guide (December 2024) set out a framework for deciding how much complexity an agent system actually needs. Its advice is to start by "finding the simplest solution possible, and only increasing complexity when needed." It adds: "Agentic systems often trade latency and cost for better task performance, and you should consider when this tradeoff makes sense."

The progression defines three levels:

**Level 1: Augmented LLM.** A single model with retrieval (RAG), tools (function calling), and memory. No orchestration framework, no multi-step loops. The model processes the request, optionally calls tools, and returns a response. For many applications, the guide observes, "optimizing single LLM calls with retrieval and in-context examples is usually enough." Try customer support, document analysis, code generation, and data extraction at this level first.

**Level 2: Workflows.** Deterministic orchestration of multiple LLM calls. Prompt chaining (output of one LLM call becomes input to the next), routing (a classifier directs to specialized handlers), parallelization (multiple LLM calls run concurrently on different aspects). The key property: the flow is predictable and testable, a developer designs the graph of operations, and the LLM operates within each node. Graph-based orchestration libraries such as LangGraph implement this level, and the guide itself suggests starting with direct API calls before adopting a framework.

**Level 3: Agents.** An autonomous loop where the LLM itself decides the next action at each step. The system is adaptive. It can change strategy based on intermediate results. But it is also less predictable, more expensive, and harder to debug. Use agents only when the task genuinely requires dynamic decision-making that cannot be encoded in a workflow.

Teams that skip to Level 3 prematurely can find that a Level 1 or 2 design would have done the job at lower cost and with better reliability. Start at the lowest level that works. Escalate only when you have evidence that the current level is insufficient.

**Single agent sufficiency:** Reasoning models have internalized much of the multi-step reasoning that previously required multi-agent orchestration. Multi-agent systems multiply cost: Anthropic measured its multi-agent research system at about 15 times the tokens of a chat interaction, against about 4 times for a single agent (June 13, 2025). They also add latency and failure modes. A common pattern by 2026: deterministic orchestration (Level 2 workflows) for control flow, with LLM reasoning for bounded decisions within each step. **Decision rule:** prototype with a single agent using a reasoning model first. Move to multi-agent only when clear capability boundaries justify the cost: for example, when different steps require fundamentally different tool sets, models, or security contexts.

---

## Agent Loop Essentials

Every agent architecture discussed in this chapter (ReAct, Plan-and-Execute, Reflexion, LATS) shares a common foundation: a loop that calls an LLM, executes actions, and iterates. The patterns below are production-critical for any agent loop, regardless of architecture. They are the difference between a demo and a system that runs reliably in production.

**How the loop plays out in practice differs by architecture:**

**ReAct loop example:** User asks "What is the weather in Paris?" The agent generates Thought: "I need current weather data, which is not in my training set." Action: call weather_api(city="Paris"). Observation: 22C, partly cloudy. Thought: "I have the answer." Response: "It is 22C and partly cloudy in Paris." Each iteration is a single thought-action-observation cycle; the agent decides the next step based only on what it just observed.

**Plan-and-Execute loop example:** User asks "Compare revenue of Apple and Microsoft for Q3 2025." The planner produces a plan: [1. Search Apple Q3 2025 revenue, 2. Search Microsoft Q3 2025 revenue, 3. Compare figures and format a table]. The executor then works through each step sequentially, passing results forward. The loop is two-phase: one LLM call for planning, then N tool calls for execution, with optional replanning if a step fails.

**Reflexion loop example:** An agent writes a Python function. Unit tests fail on empty input. The reflector analyzes: "The function does not handle the edge case for empty input: it raises an IndexError instead of returning an empty list." The actor revises the code to handle the edge case. Tests pass. Keeping the general lesson ("always guard for empty collections in list-processing functions") for future tasks takes a memory that outlives this task, which Reflexion's own memory does not provide.

The underlying pattern is the same across all architectures (observe, think, act) but the balance between planning depth and execution speed varies. ReAct optimizes for fast iteration with no upfront planning. Plan-and-Execute invests in a plan to reduce wasted iterations. Reflexion invests in post-hoc analysis to improve future iterations. Understanding this shared loop makes it easier to combine architectures: a Plan-and-Execute outer loop with ReAct inner execution and Reflexion meta-learning is a common production pattern.

**Max iterations: enforced in code, not in the prompt.** A prompt instruction like "stop after 10 steps" is not reliable, the model may ignore it. Set a hard iteration cap in the orchestration code: 10-15 iterations for typical tasks, up to 25 for research/exploration. When the limit is hit, the agent reports its intermediate results rather than failing silently.

**Loop detection.** Track the sequence of (tool, arguments, result) tuples. If the agent calls the same tool with the same arguments three times in a row and gets the same error, it is stuck in a loop. Abort and report the stuck state. Without this, agents can burn through token budgets repeating the same failed action indefinitely.

**Circuit breaker.** Adapted from microservices (Hystrix, Resilience4j): if a tool or external service fails N times in M seconds, stop calling it (OPEN state). After a cooldown period, try once (HALF_OPEN). On success, resume (CLOSED). On failure, re-open. This prevents the agent from wasting iterations on a tool that is temporarily down.

**Checkpointing.** Save the agent's state (plan, completed steps, accumulated context) periodically so that execution can resume from the last checkpoint after a crash, timeout, or manual interruption. LangGraph provides this natively through its persistence layer. For custom agents, save state to a database after each successful tool call.

**Graceful degradation.** When the iteration limit is reached or a circuit breaker trips, the agent should return its best partial result with an explanation of what was completed and what remains. A partial answer is almost always more useful than an error message.

These patterns are mentioned individually across earlier sections (ReAct mentions iteration limits, LATS discusses cost bounds). This consolidation is deliberate. These are universal requirements, not architecture-specific features.

### Fan-Out/Fan-In: Parallel Subtask Processing

A practical multi-agent pattern for tasks that decompose into independent subtasks: dispatch all subtasks in parallel, then aggregate results.

The architecture is a DAG (Directed Acyclic Graph) with a barrier sync: the orchestrator fans out subtasks to parallel workers, each worker processes independently, and the orchestrator waits for all workers before aggregating (fan-in). Wall-clock time equals the slowest subtask, not the sum, which makes this the lowest-latency multi-agent pattern for parallelizable work. It saves time and no money: every worker's tokens are billed, plus the aggregation step.

**Common applications:** code review (parallel analysis of different files), research (parallel web searches on different aspects), data analysis (parallel queries to different sources), document processing (parallel summarization of different sections).

**When to use:** the task naturally decomposes into independent subtasks with a clear aggregation step. **When not to use:** subtasks have dependencies (step 3 needs step 1's output): use sequential orchestration instead.

---

## The Karpathy Loop: An Optimization Pattern

Karpathy's autoresearch (March 2026) showed the ReAct pattern specialized for automated experimentation, and the result works as a general optimization loop. The pattern requires three ingredients: an agent with file access, one objectively testable metric, and a fixed time limit. The agent autonomously modifies artifacts, measures the metric, and iterates at machine speed. Applicable beyond ML to CI/CD optimization, infrastructure tuning, SQL query optimization, and prompt engineering. See Module 03, Practical AI Agent Use Cases for the full analysis of autoresearch, including its two-day run and where the pattern applies.

---

## Cognitive Architectures: Inspired by the Human Mind

Cognitive architectures attempt to model structures of human thinking in an AI agent. Rather than creating architectures from scratch, researchers take cognitive psychology models developed over decades of research as their foundation.

### ACT-R: Adaptive Control of Thought

**ACT-R (Adaptive Control of Thought: Rational)**, created by John Anderson at Carnegie Mellon, describes human cognition as an interaction of specialized modules coordinated by a central production rule system. Production rules take the form "IF condition THEN action" and interact with declarative memory (facts stored as "chunks") and a goal module (managing intentions), all coordinated through working memory buffers.

Key concepts for LLM agents: **activation-based retrieval** (chunks have activation levels based on frequency and recency, determining retrieval speed: implemented via scoring during vector store retrieval), **production conflict resolution** (when multiple rules apply, the one with the highest utility is selected, where utility is the probability of success times the goal's value, minus the execution cost), and **goal stack** (hierarchical subgoal management, like a function call stack).

### SOAR: State, Operator, And Result

**SOAR** emphasizes problem-solving and learning. Its decision cycle runs: Input, then Elaboration, then Decision, then Application, then Output. When an **impasse** arises, SOAR creates a subgoal and solves it recursively. **Chunking** is SOAR's learning mechanism: when a subgoal is resolved, a new rule is created ("IF similar situation THEN apply found solution"), preventing the same impasses in the future. SOAR maps to LLM agents through impasse detection (recognizing insufficient knowledge), subgoaling (Plan-and-Execute decomposition), and chunking (Reflexion-style trajectory saving).

### Cognitive Architecture to LLM Agent Mapping

| ACT-R/SOAR Concept | LLM Agent Implementation |
|-------------------|--------------------------|
| Declarative Memory | Vector store with embeddings |
| Procedural Memory | Tool definitions + few-shot examples |
| Working Memory | Context window |
| Activation decay | Recency scoring during retrieval |
| Production rules | In-context learning / prompting |
| Chunking | Saving successful trajectories |
| Goal stack | Hierarchical planning |

### Applicability

Cognitive architectures are most appropriate for long-lived agents that accumulate experience and improve over time, particularly where personalization matters. However, full implementation is complex. It requires careful tuning of forgetting rates, activation thresholds, and rule weights.

---

## Agent-Computer Interface (ACI)

### Rethinking Agent-Computer Interaction

The term **Agent-Computer Interface (ACI)** comes from the SWE-agent paper (Yang et al., arXiv 2405.15793, May 2024), and Anthropic's guide "Building Effective Agents" (December 2024) applied it to the design of tools for agents. While the traditional approach to tool use focuses on API calls, ACI takes a broader view: how to make the entire computing environment accessible to an agent.

**Key insight:** Just as a UI (User Interface) is designed for human convenience, ACI should be designed for AI convenience. What is intuitive to a human (visual interfaces, context menus) may be inconvenient for an agent, and vice versa.

### ACI Principles

**1. Affordances for AI**: in UI design, an affordance suggests how to use an object (a button looks pressable). ACI introduces affordances for AI. A poor ACI requires the agent to "find the Submit button in the bottom-right corner" (visual understanding + coordinates). A good ACI provides a direct call: submit_form(form_id="checkout").

**2. Structured over Visual**: when possible, provide structured data instead of visual data. A screenshot of a table requires OCR and parsing. JSON/CSV with the table data gives direct access. Visual interfaces for AI are a last resort when no structured API exists.

**3. Semantic Actions**: actions should be semantically meaningful, not low-level. move_mouse(x, y) and click() are brittle and resolution-dependent. click_element(selector="#submit-button") uses semantic identification and is resilient to layout changes.

### ACI vs Traditional Tool Use

The ACI paradigm differs from traditional tool integration in several fundamental ways. While traditional tools focus on individual API calls, ACI treats the entire computing environment as a unified interface designed for agent consumption.

| Aspect | Traditional Tools | ACI Approach |
|--------|-------------------|--------------|
| Focus | Individual APIs | Whole environment |
| Navigation | Coordinates / OCR | Semantic selectors |
| State | Stateless calls | Persistent context |
| Errors | Return codes | Rich error context |
| Discovery | Documentation | Self-describing tools |

### Practical ACI Implementation

**Computer Use Tools (Anthropic)**: the visual fallback that the principles above rank last. In October 2024 Anthropic released a set of versioned tools (computer_20241022, text_editor_20241022, bash_20241022) that gave the agent a whole desktop through screenshots, pixel coordinates, and keystrokes, with a file editor and a shell beside them. The editor and the shell follow the principles above, and the computer tool is what an agent falls back on where no structured interface exists. SWE-agent (Yang et al., arXiv 2405.15793, May 2024) shows the structured end: purpose-built commands to view, search, and edit files, with a linter that rejects a malformed edit. Later versions replaced the 2024 tools, so the tool version belongs in configuration.

**Key features:**
- **Versioned tool types**: each tool type carries a date, and a newer model can reject an older version, as Claude Opus 5.5 rejected an older computer-use tool in October 2026 (Module 03, Computer Use Agents)
- **Composite capabilities**: one tool combines multiple capabilities (the computer tool includes mouse, keyboard, screenshot)
- **Environment awareness**: the caller tells the tool the display size, and the agent learns the rest of the environment from screenshots

### When to Use the ACI Approach

**ACI is justified when:**
- The agent must work with GUI applications
- No ready-made API exists for the task
- The task requires navigating a complex interface
- Universality is needed (one agent for many applications)

**Traditional tools are better when:**
- A clear API exists
- The task is specific and well-defined
- Speed and reliability are important
- Visual understanding is not required

### ACI's Relationship to Agent Architectures

ACI is not an agent architecture but a paradigm for designing the agent's **interface to the world**. ACI can be used with any architecture:

**ReAct + ACI:** The agent reasons ("I need to open a browser"), then executes an ACI action (computer launch browser), receives an observation (browser opened), and continues the cycle.

**Plan-and-Execute + ACI:** The Planner creates a plan of high-level steps (open browser, find information, extract results). The Executor translates each step into a sequence of ACI calls.

---

## Choosing an Architecture: Practical Recommendations

### Selection Criteria

Choosing an architecture is an engineering decision with clear trade-offs. The key factors are as follows.

**1. Task Complexity**

Simple tasks (3-5 sequential actions): **ReAct** is sufficient. Examples: information search, simple calculations, data retrieval.

Medium complexity (5-15 steps with dependencies): **Plan-and-Execute** is optimal. Examples: report generation, multi-source research, ETL pipelines.

High complexity (many alternative paths): **Tree-of-Thought or LATS**. Examples: mathematical proofs, complex planning.

**2. Reliability Requirements**

Errors are acceptable, speed matters: **ReAct** with a retry mechanism.

Errors are critical, retries are possible: **Reflexion** for iterative improvement.

Optimal solution needed, errors are costly: **LATS** with deep search.

**3. Computational Budget**

Limited budget (startups, prototypes): **ReAct** (5-10 LLM calls).

Medium budget (production apps): **Plan-and-Execute** (10-20 calls) or **Reflexion** (3-5 trials x base architecture).

Large budget (critical systems): **LATS** (50-100+ calls) or **Cognitive architectures**.

**4. Time Constraints**

Fast response needed (< 10 sec): **ReAct** or simple **Plan-and-Execute**.

Waiting is acceptable (30-60 sec): **Reflexion** with several trials or **ToT** with limited depth.

Time is not critical (minutes): **LATS** with deep search.

**5. Duration of Application**

One-off tasks: **ReAct** or **Plan-and-Execute**.

Recurring task types: **Reflexion** with a memory kept across tasks (accumulated experience pays off).

Long-lived personalized agent: **Cognitive architecture** (complexity is justified).

### Hybrid Approaches

In practice, pure architectures are rare. Successful production systems combine elements:

**Plan-and-Execute + ReAct**: The Planner creates a high-level plan. Each step is executed by a ReAct agent. This provides global structure with flexible execution.

**Reflexion over any architecture**: Reflexion is a meta-pattern. ReAct, Plan-and-Execute, or ToT can be wrapped in a Reflexion loop to add learning.

**Adaptive architecture**: Architecture is selected based on task characteristics. Simple requests, then ReAct. Complex, then Plan-and-Execute. Critical, then LATS. Requires a task classifier.

**Hierarchical agents**: A master agent (Plan-and-Execute) coordinates specialized sub-agents (ReAct). Each sub-agent is an expert in its domain.

### Practical Selection Workflow

1. **Start with ReAct**: this is the baseline for all tasks. Implement it in a day; verify whether it is sufficient.

2. **Measure metrics**: success rate, latency, cost per task. This provides an objective understanding of the pain points.

3. **Identify the bottleneck**: if failure is due to lack of planning, then Plan-and-Execute. Due to uninformative errors, then improve error handling. Due to suboptimal solutions, then ToT/LATS.

4. **Incrementally add complexity**: do not jump straight to LATS. Try Plan-and-Execute. If insufficient, add Reflexion. Only if it still does not work, consider LATS.

5. **Profile cost**: each added layer of complexity increases cost and latency. Ensure the improvement justifies the overhead.

---

## The Execution Plane Is a Separate Layer

Every architecture in this chapter describes how an agent decides. None of them says where the resulting commands run, and the usual answer, one container per agent for the life of the session, was never a design decision so much as the obvious default. Two releases in August 2026, Cloudflare's runtime below and Microsoft's Orchard further down, argued for treating execution as its own layer, and the argument holds regardless of which vendor you use.

**Cloudflare `@cloudflare/computer`** gives the agent a single interface to files, commands, and network while the platform picks the runtime per operation. A lightweight **isolate** handles file manipulation and data processing, using `just-bash` to translate shell into JavaScript. A full **container** handles npm, native binaries, and Linux dependencies. Both share one SQLite-backed virtual filesystem, populated from object storage or source control and exposed to the container over a FUSE mount, with changes synced back. The stated design target is that containers carry **under 10% of an agent's work**.

Three consequences follow, and each one is a decision the single-container default takes away from you.

A short operation stops paying container startup. Most of what an agent does is read a file, edit a string, run `git status`, and none of that needs a Linux userspace waiting on it.

A dangerous command can be pushed into stricter isolation than a safe one. Under one container per session, every operation inherits whatever isolation the riskiest one required, which means either over-isolating cheap work or under-isolating expensive work.

And the model can change independently of the execution layer. That is the part that matters architecturally: **the model plane and the execution plane have different release cadences**, and coupling them means a model swap becomes an infrastructure change.

Cloudflare published the surrounding cycle as an Agent Development Lifecycle covering build, test, observe, replay, and govern. The name is vendor terminology and not a standard, so do not adopt it as one. The composition is sound for a reason worth stating: agent behavior depends on the model version, the prompt, the tools, external state, permissions, and the order actions happened in. Reproducing a failure therefore means reproducing the whole run, not the prompt. A bug report that contains only the prompt is not a bug report.

### The layer became a product

Within two months of the August releases, the execution plane was being sold and published as a component in its own right. DeepSeek's DSec paper describes the infrastructure it trains agents on: four sandbox backends, function call, container, microVM, and full VM, behind one interface, running more than 380,000 sandboxes concurrently. That is the per-operation choice of isolation described above, at training scale. Microsoft Execution Containers and Nvidia's OpenShell put the same choice into the operating system and the data-center fabric; Module 14, Agent Security covers both.

OpenAI went further and sold the harness itself. Its **Agents API**, which entered public beta on September 10, 2026, ran the harness behind Codex as a service, modeled as four objects: an Agent (model, tools, MCP servers), an Environment (the sandbox), a Session (durable, potentially days long), and Events (the streamed output). Context compaction ran per agent and per subagent, subagents ran in parallel, and the sandbox could be OpenAI-hosted, a third party's, or absent. At launch it charged nothing beyond tokens and sandbox time, data residency was US-only, and zero data retention was not supported, limits that decided where it could fit.

OpenAI's **Dots**, shown at DevDay on September 29, 2026, were the consumer-facing end of the same idea: named, persistent agents, each with its own cloud machine, reachable from Slack and Teams, and within days able to drive local desktops as well. The architectural point is that the agent's runtime outlives any conversation with it, which moves session state, identity, and cost control from the application into the platform.

### Training inside the harness that runs production

**Microsoft Orchard**, which Microsoft Research open-sourced in August 2026 after describing it in "Orchard: An Open-Source Agentic Modeling Framework" (arXiv 2605.15040), manages a Kubernetes sandbox with files, commands, network, and REST APIs, usable for collecting trajectories, supervised training, post-training, reinforcement learning, and evaluation. Model calls from Codex, OpenClaw, or ZeroClaw are intercepted by proxy, so the model trains inside the real harness rather than against a dataset.

This addresses a mismatch the earlier architectures in this chapter make easy to overlook. A classical training set shows question and answer pairs. An agent works in a loop where each tool call mutates the environment, the next observation depends on that mutation, and an evaluator judges the end state. A model trained on pairs and deployed into a loop is being asked to do something it never practiced. Keeping one environment across training and evaluation is the direct fix. The benchmark scores in the Orchard paper are its authors' own, while the framework and the approach are open to independent checks.

### Persistent environments and what they cost

Two products of 2026 show the trade. Cursor's Builds prepared environments in advance and forked warm machines, and xAI's Grok Bot gave an agent a persistent cloud computer that worked across applications and ran on a schedule. Both traded a startup cost for a state-management problem.

A persistent agent accumulates files, cookies, credentials, running processes, unfinished task state, and sometimes a stale error that outlives the task that produced it. That environment needs a TTL, snapshot and rollback, base-image patching, secret scanning, permission revocation, and guaranteed destruction. Browser cold start, repository clone, and dependency install all land inside the latency a user perceives, so token generation speed accounts for only part of the wait.

**When none of this is worth it.** If a run finishes in minutes, holds no state between invocations, and calls two read-only APIs, an ordinary container job is the right answer and a runtime layer is complexity you will maintain for nothing. These products earn their cost on multi-step work where environment preparation, recovery from a failed step, and audit already show up in what a result costs to produce.

## Architecture Comparison Table

The following table summarizes the key characteristics of each architecture discussed in this chapter. Use it as a quick reference when selecting an architecture for a specific use case, keeping in mind that production systems often combine elements from multiple rows.

| Architecture | Complexity | Planning | Learning | Best For |
|--------------|------------|----------|----------|----------|
| ReAct | Low | No | No | Simple tool-based tasks |
| Plan-and-Execute | Medium | Yes | No | Multi-step structured tasks |
| Reflexion | Medium | No | Yes | Tasks with a clear feedback loop |
| LATS | High | Yes | Yes | Complex tasks with uncertainty |
| Cognitive | High | Yes | Yes | Long-term personalized agents |
| **Tree-of-Thought** | Medium | Yes | No | Tasks requiring backtracking |
| **Self-Consistency** | Low | No | No | Improving reliability of discrete answers |
| **MCTS + LLM** | High | Yes | Yes | Search in large solution spaces |

---

## Key Takeaways

1. **The execution plane is a separate layer from the model plane.** The architectures in this lesson describe how an agent decides; none of them says where its commands run. Choosing the runtime per operation rather than per session lets a short edit skip container startup, pushes a dangerous command into stricter isolation, and lets the model change without an infrastructure change. Cloudflare's stated design target of containers carrying under 10% of an agent's work is a vendor goal, so measure the split on your own runs.

2. **Reproducing an agent failure means reproducing the run, not the prompt.** Behavior depends on model version, prompt, tools, external state, permissions, and the order actions happened in. Anything less than the whole trace is a guess.

3. **A persistent agent environment is a stateful resource.** It accumulates files, cookies, credentials, processes, and unfinished state, so it needs a TTL, snapshots, base-image patching, secret scanning, permission revocation, and guaranteed destruction. An idle pod costs money; an idle agent environment costs money and holds live credentials.

4. **ReAct is the workhorse** of the agent world. Simplicity, transparency, and sufficient effectiveness for most tasks make it the starting point for any project.

5. **Plan-and-Execute is necessary for complex tasks** where global vision is critical. Separating planning from execution allows optimizing each phase independently.

6. **Reflexion turns mistakes into lessons**. Instead of blind retries, the agent analyzes failures and improves its approach.

7. **LATS explores alternatives** when the best path is unclear. Tree search enables finding solutions where linear approaches stall.

8. **Cognitive architectures** model human thinking. They are complex to implement but provide the most natural and adaptive behavior.

9. **Tree-of-Thought transforms linear reasoning into trees**. The ability to backtrack is critical for tasks where an error mid-reasoning is fatal.

10. **Self-Consistency is a simple way to improve reliability**. Majority voting across several independent reasoning chains often yields a better result than a single greedily decoded chain.

11. **O1-style reasoning blurs the boundary** between model and agent. When the model itself can "think longer," external agent architectures can be simplified.

12. **The Augmented-LLM Progression**: start at Level 1 (single LLM + tools), escalate to Level 2 (deterministic workflows) only when needed, Level 3 (autonomous agents) only for dynamic decision-making. Anthropic's guide found a single LLM call with retrieval and in-context examples usually enough for many applications.

13. **Choosing an architecture is a trade-off** between simplicity, effectiveness, reliability, and computational cost. Start simple and add complexity only when necessary.

**Reasoning models across this module:** o1/o3-style reasoning is covered from multiple angles: tool use integration in Tool Use, planning implications in Planning, process reward models and verification in Process Reward Models, and code generation applications in Code Generation Agents. For the underlying test-time compute mechanisms, see Module 10, Test-Time Compute.
