# AI Agent Architectures

An agent architecture is a strategy for the loop that every agent runs. Simon Willison's definition of September 2025 is short: an LLM agent runs tools in a loop to achieve a goal. The architectures in this lesson differ in how that loop picks its next step: one step at a time from the last observation (ReAct), from a plan written first (Plan-and-Execute and ReWOO), with lessons from failed attempts (Reflexion), or by searching a tree of alternatives (LATS). A ReAct task typically takes 5 to 10 model calls and a tree search about 100, so the choice moves cost by an order of magnitude.

The decision is which strategy a task needs, and before that, whether it needs an agent loop at all (Module 03, What is an AI Agent). The baseline is a ReAct loop on a capable model, with a step limit enforced in code and a log of every call, which is a loop of a few dozen lines. Each architecture below earns its place through a failure the baseline shows on the team's own tasks: no global plan, tokens spent re-reading tool results, the same mistake repeated across attempts, or a search that a greedy loop cannot do. Reasoning models moved part of that work inside a single model call, which changes when an explicit architecture pays for itself. Module 03, Agent Harness Engineering covers the runtime that carries out the loop's decisions, whichever strategy makes them.

## The Augmented-LLM Progression

Anthropic's guide "Building Effective Agents" (December 2024) set out how much machinery a system needs, with the advice to find the simplest solution possible and add complexity only when it is needed. It defines three levels.

Level 1, the augmented LLM, is one model with retrieval, tools, and memory, without orchestration or multi-step loops: it takes the request, calls tools if it needs them, and answers. The guide observes that single calls optimized with retrieval and in-context examples are usually enough for many applications, so customer support, document analysis, code generation, and data extraction are tried at this level first.

Level 2, workflows, runs several model calls along a path the developer designs. In prompt chaining one call's output feeds the next, in routing a classifier sends each request to a specialized handler, and in parallelization calls on different aspects run at once. The flow is predictable and testable, and the model works inside each node. Graph-based orchestration libraries implement this level, and the guide suggests starting with direct API calls before adopting one.

Level 3, agents, is a loop in which the model decides the next action at each step. It adapts to intermediate results, and it costs more, varies more between runs, and is harder to debug, so it is used when the task needs decisions that no workflow can encode.

Teams that start at Level 3 often find that a Level 1 or Level 2 design would have done the job at lower cost and with better reliability. The same caution applies to adding agents. Multi-agent systems multiply cost: Anthropic measured its multi-agent research system at about 15 times the tokens of a chat interaction, against about 4 times for a single agent (June 13, 2025). Reasoning models took over much of the multi-step reasoning that once needed several agents, so the decision rule is to prototype with a single agent on a reasoning model and move to several only when steps need different tool sets, models, or security contexts (Module 04, Multi-Agent System Fundamentals).

## ReAct

ReAct interleaves reasoning and acting (Yao et al., 2022). Each cycle has three parts: a thought, in which the model states what it needs and why; an action, which is a tool call with its arguments; and an observation, the tool's output, which feeds the next thought. The loop ends at a final answer or at the iteration limit.

The written thoughts make a run inspectable. A developer can see why the agent took each step, which speeds up diagnosis and prompt fixes. The architecture needs no planner and no memory beyond the context, so a minimal implementation fits in 50 to 100 lines, and a typical task takes 5 to 10 model calls.

The limits follow from deciding one step at a time. The agent has no global plan, like a chess player who looks one move ahead. It can loop, repeating an action that keeps failing, with no mechanism for concluding that the approach itself is wrong, which is why implementations cap iterations and detect repeated actions. Each task starts from scratch, with nothing kept from earlier tasks. And the greedy choice of the step that looks best now can miss a better path.

ReAct is the baseline for every comparison below. When another architecture does not beat it on the team's own tasks, the extra machinery is cost without benefit.

## Plan-and-Execute

Plan-and-Execute separates planning from execution (Wang et al., 2023). A planner receives the task and the available tools and writes the whole sequence of steps, ordered by their dependencies, since data cannot be analyzed before it is collected. An executor carries out the steps one at a time, choosing the tool and parameters for each and saving each result for later steps. When a step fails or the data differ from what the plan assumed, the executor returns to the planner, which writes a new plan from what has been done so far.

Seeing the whole task brings four advantages. Steps can be ordered so that none has to be undone, time and cost are easier to estimate, independent steps can run in parallel, and a failure can be traced either to the plan or to its execution. The costs are an extra planning call on every task, plans that go stale when the situation changes quickly, two components and their replanning logic to build, and the temptation to plan a simple task in detail where ReAct would have finished first.

It suits work of 5 to 15 steps with known dependencies, such as a report assembled from several sources. On long tasks that people oversee, the explicit plan doubles as a checkpoint and an audit record.

## ReWOO: Reasoning Without Observation

ReWOO plans every tool call before running any (Xu et al., arXiv 2305.18323, 2023). A planner writes the full plan in one pass, with placeholders such as #E1 and #E2 standing for earlier results. A worker runs the calls in order and fills each placeholder before the call that needs it, and a solver takes the question, the plan, and all results and writes the answer in one final pass. Tool results never flow back into a growing context, so on HotpotQA ReWOO used about 5 times fewer tokens than ReAct and gained 4% in accuracy, and the saving grows with the number and size of the results a task needs.

The weakness is the fixed shape of the plan. A later step can consume an earlier result, but an empty result, an unexpected answer, or an environment the planner cannot see does not change which steps run. The paper's own limiting case is finding an object in an unfamiliar room, where a planner without observations would have to enumerate every possible plan. ReWOO fits predictable plans, such as parallel lookups and chains of lookups whose shape is known in advance, and ReAct fits tasks in which a result decides the next step.

## Reflexion

Reflexion adds learning from failure (Shinn et al., NeurIPS 2023, arXiv 2303.11366). An actor attempts the task with any base architecture. An evaluator judges the result, as pass or fail, as a score, or in text, and a reflector analyzes a failed attempt and writes a lesson in words, such as "the function ignores empty input". The lessons go into a memory that the actor reads before its next attempt. In the paper that memory holds verbal reflections on failed trials of the same task, capped at one to three, and the gains were measured across trials of one task, with no transfer to other tasks reported.

Keeping general lessons across tasks is an extension the paper did not test. ExpeL built it, drawing insights from a set of training tasks and recalling them on new ones (Zhao et al., AAAI 2024, arXiv 2308.10144). Cognitive architectures did the same with rules: when SOAR resolved an impasse through a subgoal, its chunking mechanism stored a rule that avoided the impasse the next time. Module 03, Memory Systems covers what a memory that outlives the task needs.

Reflexion pays off when success can be judged objectively, by unit tests, verifiable answers, or a specification, when repeated attempts are acceptable, and when failures carry information, such as a traceback that points to a line or a test that names the missing case. An error that says only "something went wrong" gives the reflector nothing to work with, and a one-off task rarely repays the extra attempts. Reflexion is also a wrapper: ReAct, Plan-and-Execute, or a tree search can run inside its loop.

## Tree Search: Tree of Thoughts and LATS

Tree search explores several paths and keeps the most promising, which suits problems where an early mistake is fatal and the best path is not obvious. Tree of Thoughts turns a chain of reasoning into a tree (Yao et al., 2023). The problem is broken into intermediate thoughts, the model proposes several continuations for each, a critic scores them, for example as sure, maybe, or impossible, and a search strategy walks the tree. Breadth-first search finds the shallowest solution and grows exponentially with width, since a branching factor of 5 at depth 4 means 625 nodes. Depth-first search uses little memory and returns the first solution it finds, and it needs a depth limit. Beam search keeps the k best nodes at each level, typically 3 to 5, and is the usual start under a fixed budget. Module 02, Advanced Prompting covers Tree of Thoughts and self-consistency as prompting techniques.

LATS, language agent tree search, applies Monte Carlo tree search to an agent, with states as nodes and tool calls as edges. Each iteration selects a node, expands it with several candidate actions, estimates the value of each new state by a rollout or a value function, and propagates the estimates back up the tree. Selection uses the upper confidence bound

$$UCB(i) = \frac{Q(i)}{N(i)} + c \cdot \sqrt{\frac{\ln N(parent)}{N(i)}}$$

where Q(i) is the node's cumulative reward, N(i) its visit count, and c the weight on exploring rarely visited nodes. The value of a state can come from the model acting as a critic, which is flexible and costs a call per estimate, from a trained reward model, which is fast but has to exist, or from heuristics such as signs of progress and obvious errors, which are fastest and need domain knowledge (Module 03, Process Reward Models covers verifiers that score steps).

Cost is the obstacle. With 3 to 5 candidates per node, depth 5, and width 4, one task can take about 100 model calls, 10 to 20 times a ReAct task. LATS is justified when an error is expensive, many paths exist with no obvious best, the budget allows it, an optimal answer matters more than an acceptable one, and intermediate states can be scored. Graph of Thoughts relaxes the tree into a graph whose nodes can merge partial solutions from different branches. On sorting it improved quality by 62% over Tree of Thoughts while cutting cost by more than 31% (Besta et al., AAAI 2024), at the price of an orchestrator that decides when and how to merge.

## Reasoning Models and Explicit Architectures

Reasoning models moved part of this machinery inside the model. OpenAI's o1 series (September 2024) showed that computation at inference time can substitute for model size: the model thinks longer on hard questions, searching, backtracking, and correcting itself within one generation, much as Tree of Thoughts and Reflexion do across many calls. That internal search is more token-efficient, since it runs in one context instead of many separate calls, and less controllable, since it is hidden or only partly visible. A reasoning model may spend 5,000 to 20,000 thinking tokens on a hard problem, which is often cheaper and faster than orchestrating 10 to 50 calls of an explicit tree search. Self-consistency, which samples several independent reasoning chains and takes the majority answer, raises reliability on tasks with discrete answers without any tree, and its chains run in parallel.

| Scenario | Approach | Why |
|---|---|---|
| Hard reasoning on a single question | A reasoning model in its thinking mode | Built-in search is enough, with no orchestration |
| A multi-step task with external tools | ReAct on a reasoning model | Tool calls need real execution, and reasoning improves tool choice |
| A long task with many tools and human oversight | Plan-and-Execute | The explicit plan gives checkpoints and an audit record |
| Exploration with verifiable outcomes | Explicit tree search with a process reward model | Full control of the search and of how each step is scored |

The balance shifts back to an explicit architecture when the search needs domain-specific scoring at each step or a record of every branch it tried. Module 10, Test-Time Compute covers the mechanisms and how they scale.

## Agent Loop Essentials

Every architecture above runs a loop that calls a model, executes actions, and repeats, and the same limits apply to all of them.

Max iterations are enforced in code. An instruction to stop after 10 steps is a request the model can ignore, so the orchestration code holds a hard cap, typically 10 to 15 iterations and up to 25 for research and exploration, and a run that hits the cap reports its intermediate results instead of failing silently. Loop detection tracks the sequence of tool, arguments, and result: the same call with the same arguments and the same error three times in a row means the agent is stuck, and the run stops and reports its state. A circuit breaker stops calling a tool or service that has failed N times in M seconds, tries once after a cooldown, and resumes on success, so a service that is down does not consume the iteration budget.

Checkpointing saves the plan, the completed steps, and the accumulated context after each successful tool call, so that a crash, a timeout, or a manual interruption resumes from the last checkpoint (Module 03, Durable Execution and Side Effects covers what a resumed run checks first). When a limit or a breaker stops the run, graceful degradation returns the best partial result with an account of what was done and what remains, which serves the user better than an error.

Fan-out and fan-in run independent subtasks in parallel and aggregate their results behind a barrier, so the wall-clock time is that of the slowest subtask. It saves time and no money, since every worker's tokens are billed plus the aggregation, and it does not fit subtasks that need each other's output.

Where the loop's commands run, the execution plane, is a separate layer from how the loop decides. Choosing the runtime per operation, a lightweight isolate for a file edit and a full container for a native binary, spares most steps the container's startup and holds a dangerous command to stricter isolation, and keeping the execution plane apart from the model lets either change without the other. Module 13, Containerization and Kubernetes covers the runtimes and the lifecycle of persistent agent environments. Reproducing a failed run means reproducing all of it, meaning the model version, prompt, tools, external state, permissions, and order of actions, as Module 12, LLM Debugging describes.

## Agent-Computer Interface (ACI)

The term agent-computer interface comes from the SWE-agent paper (Yang et al., arXiv 2405.15793, May 2024), and Anthropic's guide of December 2024 applied it to tool design: an agent's tools and environment are designed for a model's use, as a user interface is designed for people. Actions are semantic, so a call such as `submit_form(form_id="checkout")` replaces clicking at coordinates, and `click_element(selector="#submit-button")` replaces `move_mouse(x, y)`, which breaks when the layout changes. Data arrives structured, as JSON or CSV in place of a screenshot of a table. Tools describe themselves, and errors carry enough context to act on. SWE-agent showed the structured end of the range: purpose-built commands to view, search, and edit files, with a linter that rejects a malformed edit.

A computer-use tool that works through screenshots, pixel coordinates, and keystrokes is the fallback for applications with no structured interface (Module 03, Computer Use Agents). Such tools carry a version, and a newer model can reject an older one, so the tool version belongs in configuration. An interface designed this way works with any architecture. A ReAct agent calls it one step at a time, and a Plan-and-Execute executor translates each planned step into a sequence of calls. Module 03, Tool Use covers the design of individual tools.

## Choosing an Architecture

The choice follows the task's shape, its tolerance for error, its budget, and its deadline. The call counts are rough orders of magnitude from the sections above, to be measured on the team's own tasks.

| Task shape | Start with | Model calls | Fits when |
|---|---|---|---|
| A few steps, each depending on the last result | ReAct | 5 to 10 | Speed matters and errors can be retried |
| 5 to 15 steps with known dependencies | Plan-and-Execute | 10 to 20 | Steps can run in parallel or need an audit record |
| A predictable chain or fan-out of lookups | ReWOO | 2, plus the tool calls | Tool results are large and the plan's shape is known |
| Attempts that can be checked and repeated | Reflexion around the base loop | 3 to 5 attempts of the base loop | Tests or a specification judge each attempt |
| Many possible paths and a costly error | LATS | About 100 | An optimal answer is worth minutes and many calls |

Production systems combine these. A planner writes the high-level plan and a ReAct agent executes each step. Reflexion wraps any of the others to add learning across attempts. A coordinator built on Plan-and-Execute directs specialized ReAct workers. A classifier can route simple requests to ReAct and hard ones to a planner, at the cost of maintaining the classifier.

The way to choose is incremental. Start with ReAct, which takes a day to build, and measure success rate, latency, and cost per task. Then find the bottleneck: a missing plan points to Plan-and-Execute, uninformative errors point to better error messages before any new architecture, and poor solutions point to tree search. Add one layer at a time, and check that each layer's gain pays for the calls and latency it adds.

The contrasting case is a task a reasoning model answers in one call. A question that needs hard reasoning and no external action gains nothing from an agent loop, and the explicit architectures matter again once tools, oversight, or per-step scoring enter.

## Worked Example: One Task Under Two Architectures

The example is illustrative. An operations agent receives the question "Which of our three warehouse regions had the largest rise in late shipments last month, and why?" It has three tools: `late_shipments(region, month)`, `incidents(region, month)`, and `carrier_status(carrier, month)`.

Under ReAct, the agent queries the three regions in turn and finds the largest rise in the southern region, 38% against 4% and 6% elsewhere. It searches that region's incidents and finds two: a carrier strike and a warehouse system outage. Its next thought is to check how much each explains, so it calls `carrier_status` for the striking carrier, learns that the strike covered nine days, and answers that the strike explains most of the rise and the outage the rest. The run took six model calls in sequence, each re-reading a context that grew with every result.

Under Plan-and-Execute, the planner writes three steps: query the three regions in parallel, search the incidents of the region with the largest rise, and summarize. The three queries finish in one round instead of three. The incident search returns the same two causes, and the plan has no step that weighs them, so the executor returns to the planner, whose new plan adds the carrier check before the summary. The run took six model calls as well, the plan, three executor steps, the replan, and the summary, with a shorter wall-clock time, and each executor call saw only its own step.

The traces part at the incident search. Up to that point the work was a known fan-out, which the plan ran faster. After it, the next step depended on what the search found, which ReAct handled in the ordinary course of its loop and Plan-and-Execute handled with a replan. On a set of such questions the team would compare success, latency, and cost, and the comparison would favor the planner when most questions end at the fan-out and ReAct when most need a follow-up the plan could not foresee. A hybrid that plans the fan-out and leaves the follow-up to a ReAct step takes the faster half of each.

## Design Exercise: Pick the Loop for Four Agents

Choose an architecture for each of four agents, and name the measurement that would justify moving to a heavier one.

1. A support agent that answers billing questions from account data, usually in two or three lookups.
2. A research agent that compiles a weekly market report from twelve known sources.
3. A coding agent that fixes failing tests in a repository, with the test suite as its judge.
4. An agent that schedules maintenance crews under constraints on skills, travel, and shift rules.

A reviewer can tell the choices work when each one names the task shape that drove it. The support agent is ReAct, since each lookup depends on the last. The report agent is Plan-and-Execute or ReWOO, since its fan-out is known, with a ReAct step for follow-ups. The coding agent is Reflexion around ReAct, since tests judge each attempt and failures carry tracebacks. The scheduling agent belongs to a solver more than to any loop, with a model translating requests into constraints (Module 03, Planning). The contrasting case is the report agent when its sources change every week: the shape of the plan stops being known, and ReAct takes over.

## Key Takeaways

1. **An architecture is a strategy for the agent loop.** ReAct decides one step at a time, Plan-and-Execute and ReWOO plan first, Reflexion learns from failed attempts, and LATS searches a tree.
2. **Start at the lowest level that works.** An augmented LLM first, a workflow second, an agent when the task needs decisions no workflow can encode, and one agent before several.
3. **ReAct is the baseline.** It is transparent and cheap at 5 to 10 calls a task, and it plans one step ahead and can loop, so iteration caps and loop detection are mandatory.
4. **Plan first when the dependencies are known.** Plan-and-Execute orders and parallelizes steps and pays with a planning call and replans, and ReWOO saves tokens when the plan's shape cannot change.
5. **Reflexion needs an objective judge.** It helps when tests or a specification score each attempt and failures carry information, and its paper measured gains within one task.
6. **Tree search buys a better answer at about ten times the calls.** Use it when errors are costly, paths are many, and intermediate states can be scored.
7. **Reasoning models absorb part of the architecture.** A hard single question needs a thinking mode, and explicit search returns when steps need domain scoring or a record of every branch.
8. **Loop limits live in code.** Iteration caps, loop detection, circuit breakers, checkpoints after each successful call, and partial results on a stop apply to every architecture.
9. **Where commands run is a separate layer.** Choose the runtime and its isolation per operation, and reproduce a failure from the whole run.
10. **Add one layer at a time and measure it.** Success rate, latency, and cost per task decide whether a heavier architecture earns its calls.
