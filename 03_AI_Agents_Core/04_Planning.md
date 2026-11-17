# Agent Planning

Planning is the capability that separates primitive reactive systems from genuinely intelligent agents. A simple agent reacts to a stimulus, performs an action, and moves on to the next stimulus. A planning agent sees further: it analyzes the task, breaks it into steps, anticipates obstacles, and builds a strategy for reaching the goal.

Consider the difference between a navigator that shows only the next turn and one that builds a complete route accounting for traffic, fuel stops, and arrival time. Both perform navigation, but the second provides a qualitatively different level of utility.

In the world of AI agents, planning enables solving complex multi-step tasks that are beyond the reach of simple ReAct agents.

---

## Task Decomposition

### From Complex to Simple

Decomposition is the art of breaking a complex task into manageable subtasks. This is the first and arguably the most important step of planning. A task that seems insurmountable as a whole becomes feasible when broken down into a sequence of simple steps.

Consider the example: "Analyze competitors and prepare a report." This is a vague, high-level task. How should it be executed? A novice agent would attempt everything at once and get confused. An experienced agent first decomposes the task:
1. Identify the list of key competitors
2. Gather information on each competitor
3. Analyze strengths and weaknesses
4. Compare against our product
5. Formulate recommendations
6. Prepare the final report

Each step is now concrete. Dependencies become visible: you cannot analyze competitors without first gathering information about them; you cannot formulate recommendations without performing a comparison.

### Principles of Effective Decomposition

Good decomposition follows several principles.

**Atomicity**: each subtask should be simple enough to be completed in a single step or with a minimal number of actions. If a subtask is still too complex, it needs to be broken down further.

**Independence**: where possible, subtasks should be independent of each other. This allows parallel execution and simplifies error recovery. If task A does not depend on task B, they can be executed simultaneously.

**Logical sequence**: steps should follow the order in which they are naturally performed. You cannot put the cart before the horse. Each step must have all necessary input data from previous steps.

**Measurability of results**: for each subtask, it should be clear what constitutes successful completion. "Gather information on competitors", when is this considered done? When information on five competitors has been collected? Ten? When the information includes specific data points?

### Complexity Assessment

Not all subtasks are equal. Some are trivial, others require significant effort. Complexity assessment helps allocate resources properly and set realistic expectations.

Complexity can be measured on scales: the number of tools required, the volume of data to process, the probability of errors, the execution time. An agent can use these estimates for prioritization: start with simple tasks for quick wins, or conversely, tackle complex tasks while resources are available.

---

## Hierarchical Planning

### Multi-Level Structure

Hierarchical planning organizes tasks into multiple levels of abstraction. At the top level are global goals. Each goal is broken down into subgoals. Subgoals are broken down into concrete actions.

This is similar to military strategy. The commander-in-chief defines the strategic objective: "Capture the city." Generals develop the operational plan: "Surround the city, block supply lines, conduct the assault." Officers plan tactical actions: "First company takes position X, second company provides cover."

Each level operates at its own scale and in its own language. The commander-in-chief does not think about every soldier's position. A soldier does not think about the campaign's global strategy. But all levels are aligned and work toward a common goal.

### Advantages of Hierarchy

Hierarchical planning provides several advantages.

**Complexity management**: at each level, only a limited number of elements are considered. Instead of a hundred actions, ten subgoals, each containing ten actions.

**Flexibility**: if the plan at a lower level does not work, only that level needs changing without affecting upper levels. If a tactic fails, a different tactic can be tried within the same strategy.

**Reusability**: standard subgoals and plans can be used in different contexts. "Gather information about a company" is a standard subtask applicable to many situations.

**Explainability**: hierarchy makes the plan understandable to humans. The logic can be explained at any level of detail.

### Dynamic Refinement

A hierarchical plan does not have to be built entirely in advance. Upper levels can be defined at the start, while lower levels are refined during execution.

This is particularly useful when complete information is unavailable at the outset. The agent knows it needs to "gather information about competitors," but the specific sources and methods will be determined during the process.

Dynamic refinement saves resources: there is no need to plan in detail steps that may change. However, it requires the ability to revise and augment the plan on the fly.

### Hierarchical Task Networks (HTN): A Formal Perspective

HTN is a formalism for hierarchical planning that divides tasks into two types:

**Primitive tasks**: directly executable actions that correspond to tool calls. They have preconditions (what must be true before execution) and effects (what changes after execution). Examples: send an email, search the web, read a file.

**Compound tasks**: high-level abstractions that are not executed directly but decomposed into subtasks. For each compound task, several decomposition methods are defined, different ways to accomplish it. Examples: research a topic, prepare a report, deploy an application.

Each decomposition method includes preconditions (when this method is applicable) and a sequence of subtasks (how exactly to accomplish the compound task using this method). For example, the task "prepare a report" may have two methods: (1) research and write from scratch, (2) use an existing template. The choice of method depends on context.

**The HTN planning algorithm** works recursively: if all tasks are primitive, the plan is ready; otherwise, the first compound task is selected, an applicable method is chosen for it, the task is replaced with the method's subtasks, and the process repeats.

**Difference from classical planning:** Classical planning (STRIPS) works with a goal state and searches for any way to achieve it, which can be inefficient. HTN encodes domain expert knowledge in decomposition methods, guiding the search but limiting flexibility: only tasks with defined methods can be solved.

**Application to LLM agents:** Language models can act as HTN planners, selecting decomposition methods based on natural language reasoning. The agent analyzes preconditions, selects an appropriate method, then recursively decomposes subtasks until it obtains a sequence of primitive actions.

---

## Classical AI Planning: Theoretical Foundations

### From Formal Logic to Practical Systems

Before moving to modern approaches, it is important to understand classical planning algorithms that formed the foundation of all AI decision-making systems.

**Two approaches to plan search:**

State-space search starts from the initial world state and applies actions until the goal state is reached. This can be done forward (from start to goal) or backward (regression: from goal to start, determining what is needed to achieve it).

Plan-space search works differently: it starts with an "empty" plan containing only the start and goal, then gradually adds actions and ordering constraints, resolving conflicts between actions.

**Partial-Order Planning:**

Unlike a linear plan (strict sequence A, then B, then C, then D), a partial-order plan defines ordering only where dependencies exist. If actions B and C are independent, the plan can represent them as parallel branches after A and before D.

Advantages: greater flexibility (fewer unnecessary ordering constraints), parallelism expressed naturally, fewer backtracks during solution search.

**Causal links and threat detection:**

Partial-Order Planning uses causal links to track dependencies: "Action A creates condition p, which is required by action B." If some action C can delete condition p and execute between A and B, this is called a threat. The planner resolves threats by establishing additional ordering constraints (C must be before A or after B).

Example: if the action "pick up block" creates the condition "block in hand," which is needed for the action "place block on tower," then the action "put down block" between them is a threat that must be eliminated.

### Connection Between Classical and LLM Planning

LLM agents implicitly implement classical planning concepts: state representation (context + memory), action selection (semantic tool matching), goal regression ("What is needed for X?" in CoT), partial-order planning (parallel steps), causal links (explicit dependencies), threat detection (conflict validation).

---

## GOAP Algorithm

### Goals and Actions

GOAP (Goal-Oriented Action Planning) is a formal approach to planning borrowed from the game industry. It represents the world as a set of boolean variables describing the state (e.g., "have key," "door is open," "monster defeated").

Each action is defined by three components:
- **Preconditions**: what must be true for the action to become possible
- **Effects**: which state variables change after the action
- **Cost**: how much it "costs" to perform this action (time, resources, risk)

The goal is formulated as a desired state: a set of variables that must become true. The planner searches for a sequence of actions that transitions the current state to the goal state with minimal total cost.

### Plan Search

GOAP uses pathfinding algorithms (typically A*) to find the optimal plan. The process:
1. Start from the current state
2. Consider all actions whose preconditions are satisfied
3. For each action, compute the new state (by applying effects)
4. Estimate the "distance" from the new state to the goal (heuristic)
5. Select the most promising direction and continue searching
6. Repeat until the goal state is reached

The heuristic is critically important for efficiency. A simple heuristic: the number of mismatched variables between the current and goal states. More sophisticated heuristics account for domain semantics.

### Applicability to AI Agents

GOAP excels for tasks with well-defined states and actions: system configuration, API call sequences, workflows with fixed stages.

However, the world of LLM agents is often more ambiguous. States are hard to formalize as boolean variables. Action effects are nondeterministic (an API may return an unexpected result). Cost varies and depends on context.

Nevertheless, GOAP concepts are valuable. Thinking in terms of "preconditions, then action, then effects" helps structure planning. GOAP can be used for subtasks with formalizable states, while LLMs handle high-level planning and uncertainty.

---

## Planning with LLMs

### LLM as a General-Purpose Planner

Language models open a radically new approach to planning. In place of formal algorithms that require a strict specification of states and actions, the model reasons in natural language. The model receives a task description in human language, a list of available tools, and generates a structured execution plan.

Three properties make the approach practical:

**Implicit knowledge of planning patterns.** Models are trained on massive text corpora: instructions, recipes, business plans, technical specifications, procedures, algorithms. They have learned how humans structure multi-step tasks, which steps typically come first, and which dependencies are typical for different domains.

**Flexibility of formulation.** There is no need to formalize states as boolean variables or describe preconditions in first-order logic. It suffices to say: "Ensure the user is authorized before modifying data." The model understands the semantics and translates this into concrete steps.

**Context adaptation.** The same type of task may require different plans depending on context. An LLM accounts for nuances: available resources, priorities, time constraints, risks.

Checked by a plan validator, the plans fail often. On PlanBench, a benchmark built from classical planning domains, GPT-4 given one example produced a valid plan for 34% of 600 Blocksworld problems, and for about 4% once the names of actions and predicates were disguised (Valmeekam et al., NeurIPS 2023 Datasets and Benchmarks Track, arXiv 2206.10498). In September 2024 the same group reported that OpenAI's o1-preview, prompted without examples, produced valid plans for 97.8% of the standard problems, 52.8% of the disguised ones, and 23.6% of 110 larger problems that needed 20 to 40 steps (Valmeekam, Stechly, and Kambhampati, arXiv 2409.13373, preprint). Given 100 Blocksworld problems altered so that no plan existed, it said so for 27% and returned a full plan, necessarily wrong, for 54%. Per problem it cost about 23 times as much as GPT-4 in the same study, while Fast Downward, a classical planner, solved all 600 standard problems in 0.265 seconds each on average, and a sound planner's plans are valid by construction. Even the stronger model failed on about half of the disguised problems and three quarters of the long ones, so the validation step below belongs in any LLM planner.

### Structure of an Effective Planning Prompt

Plan quality depends on prompt quality. An effective prompt includes:

**1. Clear task description:** A specific goal (not "improve the system" but "reduce API response time by 20%"), success criteria, constraints (time, resources, business).

**2. Available tools:** Name, purpose, parameters, return values, limitations (rate limits, side effects).

**3. Output format:** Step structure (action, tool, input data, result), explicit dependencies, optionally, complexity, fallback alternatives on errors.

**4. Quality criteria:** Speed vs. reliability? Risk tolerance or conservatism? Minimize calls or cost?

**5. Examples (few-shot):** Sample plans for similar tasks, examples of good/bad planning.

### Plan Validation and Optimization

Typical problems with LLM-generated plans: missing steps, incorrect dependencies, cycles, inefficient sequencing, nonexistent tools.

**Validation:** Run the sound checks first: formal checks (the dependency graph checked for cycles, every named tool checked for existence), a simulation (dry run without execution), and a plan validator or solver where the domain has one. An LLM critique ("check the plan for correctness, completeness, optimality") is a heuristic that runs after them and replaces none of them, since the critic can share the planner's blind spots (Module 03, Problem Framing and Baselines, on checking a formulation before trusting its solution).

Checkers differ in what they can certify, and the order of trust follows from that. The table lists the common ones with what each certifies and what it cannot see, and critique sits at the bottom because it certifies nothing.

| Checker | What it certifies | What it cannot see |
|---|---|---|
| Schema or format check | The plan parses, and every step names a known tool with well-formed arguments | Whether the steps reach the goal |
| Dependency graph and dry run | No cycles, every input produced by an earlier step, every precondition met in simulation | Effects the simulation does not model |
| Plan validator with a domain model, such as VAL for PDDL | Each action's preconditions hold when it runs, and the goal holds at the end, in the model | Whether the model describes the real domain |
| Constraint checker or solver | The hard constraints hold, with a status that says how far the search got | Constraints nobody wrote down |
| Policy engine | Each action is permitted for this principal on this resource | Whether a permitted action is wise |
| Proof checker | A program meets its formal specification | Whether the specification says what was meant |
| LLM critique or judge | Nothing. It offers an opinion that may catch an omission | The blind spots it shares with the planner |

A controlled comparison shows the gap between the bottom row and the rest. With GPT-4 on 100 instances per domain, self-critique lowered accuracy on graph coloring from 16% to 2% and on Mystery Blocksworld from 4% to 0%, and raised it on Blocksworld from 40% to 55%. A sound external verifier raised graph coloring to between 34% and 38% and Blocksworld to between 60% and 87%, with the higher figures when its feedback described more of the error (Stechly, Valmeekam, and Kambhampati, ICLR 2025, arXiv 2402.08115). Plain resampling with the verifier as a filter came close to the feedback results, so the accept-or-reject signal carried most of the gain. The study used one 2023 model and small samples. The direction of the result is the part that carries over: a critic without a model of the domain can talk the planner out of a correct answer.

**The LLM-Modulo loop.** Kambhampati and colleagues built an architecture on results like this one in a position paper (ICML 2024, arXiv 2402.01817). The language model generates a candidate plan, a bank of critics evaluates it, and a controller pools their critiques into the next prompt, until every critic accepts or a budget runs out. Hard critics check correctness against a model of the domain, with VAL for PDDL as the standard example, and soft critics judge style and preferences, possibly with a language model. The framework's soundness comes from the hard critics alone. The paper's broad claim that autoregressive models cannot plan by themselves was a position taken against the models of its time, and the planner comparison below cuts against it. The reusable idea is precise feedback from a checker that holds an explicit model of the domain.

A case study by the same group ran the loop on TravelPlanning, a benchmark of itinerary requests with hard constraints such as budget and room type and commonsense requirements such as varied restaurants. On its 180 validation queries, in the benchmark's sole-planning mode, where the relevant listings are handed to the model, GPT-4-Turbo's final pass rate rose from 4.4% to 20.6%, 4.6 times the baseline, with up to 10 rounds of feedback (Gundawar et al., arXiv 2405.20625, May 2024, workshop paper). The critics were built from the benchmark's own evaluation constraints, so the planner was corrected against the rules that scored it. A deployed planner gets that advantage only for the rules someone has written down.

**Validators and classical planners.** Scored by a validator, frontier models came out competitive with classical planners on satisficing tasks in a 2026 study. On 360 new tasks in eight domains from the learning track of the 2023 International Planning Competition, with VAL checking every plan, Gemini 3.1 Pro solved 245 against 234 for the best planner tested, and 231 when the domains' names were obfuscated (Corrêa, Pereira, and Seipp, arXiv 2511.09378 v2, May 2026, preprint). The limits weigh as much as the headline. Each model had one attempt per task. Only satisficing planning was tested, with plan cost and optimal, temporal, and numeric planning left out. The model often recognized the domain behind the obfuscated names, and two of the authors had co-developed one of the baseline planners. The planners ran on one CPU core with 8 GiB of memory and usually finished within seconds, and the authors estimate, without measuring it, that the models used orders of magnitude more energy and time.

Use a sound checker wherever the domain has one, and run a critique after it as a heuristic. The contrasting case is a plan with no formal model to check against, such as an outline for a research report, where critique and a person's review are the checks available and the plan's steps should be cheap to undo.

**Optimization:** Identifying parallelism (graph analysis), removing redundancy (merging duplicates), reordering (minimizing context switches).

---

## Formalize, Then Solve

When a domain can be written in a planning language, the language model can translate each request into that language, and a classical planner can do the search. LLM+P did this on seven domains from past planning competitions, with 20 tasks each: GPT-4 wrote the PDDL problem file from a natural-language description, Fast Downward searched for a plan within 200 seconds, and the model translated the plan back into prose (Liu et al., arXiv 2304.11477, 2023, preprint). It produced optimal plans for most of the tasks, where GPT-4 planning directly failed to produce even a feasible plan for most of them. Two assumptions carried the result, and a deployment has to meet both: a human expert wrote the domain file, with every action's preconditions and effects, and the model saw one example problem with its PDDL. Without the example the translations failed, and with it most failures were problem files that left out an initial condition, which made the task unsolvable.

A later study had the model write the complete PDDL representation from descriptions at several levels of naturalness, where earlier work, LLM+P included, had it write only part. Most sufficiently large models formalized better than they planned directly, their formalizations held up when names were changed, and accuracy fell as the descriptions read more like the way people write (Huang and Zhang, ACL 2025, arXiv 2412.09879).

A translation can pass every automatic check and still be wrong. On Planetarium, GPT-4o's zero-shot translations of planning problems into PDDL problem files were 96.1% parseable and 94.4% solvable, and 24.8% were equivalent to the intended problem (Zuo et al., NAACL 2025, arXiv 2407.03321). A planner given a solvable translation returns a valid plan for the problem it was handed, which can differ from the problem the user asked about, and the validator confirms that plan against the same mistranslated model.

Test the formalization apart from the plan. Keep small instances with known answers and check that the formal model reproduces them. Check each initial condition and each goal against the sentence of the request it encodes. When a plan's effects are costly, have a person or an independently produced translation compare the formal goal with the request. When the planner reports a task unsolvable, look first for a missing initial condition. Module 03, Problem Framing and Baselines applies the same discipline to optimization models, where a wrong formulation also solves silently to the optimum of the wrong problem.

Formalize when the domain's actions can be written once, reviewed, and reused across many requests, as with warehouse moves or deployment steps. The contrasting case is a one-off task in a domain nobody has modeled, where writing and checking a domain file costs more than checking a direct plan with a dry run.

---

## Solver-Assisted Planning

Scheduling, migration, and allocation tasks carry hard constraints that every acceptable plan satisfies and preferences that make one acceptable plan better than another. The pattern divides the labor. The language model reads the requirements and proposes a candidate plan or a formulation, code or a solver checks the hard constraints, each failure comes back as a diagnostic that names the broken rule, and the model revises until the plan passes or the budget runs out. This is the LLM-Modulo loop with a constraint checker as its hard critic.

### Hard Constraints, Preferences, and Their Authority

A schedule can be feasible and still undesirable, and a plausible schedule can break a hard dependency. Keep the mandatory constraints and the soft objectives in separate lists, and record for each item the authority behind it: a regulation, a contract, a system limit, or a stakeholder's preference. A hard constraint may never be violated, so only whoever holds its authority can relax it, and a model searching for a solution may not. A preference carries a weight or a rank that someone agreed to. When two feasible plans trade off differently, such as one that finishes a night earlier and one that keeps the backfill away from a release night, the report shows both with what each costs, and the choice goes to the owner of the preferences.

### The Solver's Status Is Part of the Answer

A solver status says how far the search got, and OR-Tools CP-SAT reports five. OPTIMAL means a solution was found and proven best, or found within a gap the caller allowed, and on a problem without an objective it means a solution was found. FEASIBLE means a solution was found and the search stopped before proving it best. INFEASIBLE means the solver proved that no solution exists. MODEL_INVALID means the model failed validation before any search began. UNKNOWN means a limit stopped the search before it found a solution or proved that none exists (Google OR-Tools documentation). A time limit reached without a solution proves nothing about feasibility, so a report that says "no schedule exists" after UNKNOWN is false, and the honest report names the limit and what more search would cost. A FEASIBLE plan is valid and its quality is unproven, so its report gives the objective with the best bound or gap the solver found.

The sketch below mirrors those meanings on a small migration. Exhaustive enumeration stands in for a solver's search, and a count of tried assignments stands in for a time limit. The checker's messages name the rule each proposal breaks, which is the feedback a model needs to revise it.

```python
from itertools import product

# Illustrative migration: hours per step, steps that must run on an earlier night, hours per night.
STEPS = {"schema": 2, "backfill": 3, "api": 1, "worker": 1, "cleanup": 1}
BEFORE = [("schema", "backfill"), ("schema", "api"), ("backfill", "worker"),
          ("api", "cleanup"), ("worker", "cleanup")]
WINDOW = 4


def violations(plan, steps=STEPS, before=BEFORE, window=WINDOW):
    """Hard constraints only. Each message names the rule it breaks, so a model can act on it."""
    found = [f"{a} must run on an earlier night than {b}" for a, b in before if plan[a] >= plan[b]]
    for night in sorted(set(plan.values())):
        hours = sum(steps[s] for s, n in plan.items() if n == night)
        if hours > window:
            found.append(f"night {night} needs {hours} h, the window is {window} h")
    return found


def solve(nights, limit, steps=STEPS, before=BEFORE, window=WINDOW):
    """Exhaustive search for the earliest last night. The status says how far the search got."""
    if any(s not in steps for pair in before for s in pair):
        return "MODEL_INVALID", None
    best = None
    for tried, choice in enumerate(product(range(1, nights + 1), repeat=len(steps)), 1):
        if tried > limit:
            return ("FEASIBLE", best) if best else ("UNKNOWN", None)
        plan = dict(zip(steps, choice))
        if not violations(plan, steps, before, window):
            if best is None or max(plan.values()) < max(best.values()):
                best = plan
    return ("OPTIMAL", best) if best else ("INFEASIBLE", None)


proposed = {"schema": 1, "backfill": 1, "api": 2, "worker": 2, "cleanup": 3}
print(violations(proposed))
# ['schema must run on an earlier night than backfill', 'night 1 needs 5 h, the window is 4 h']
print(solve(nights=4, limit=2000))  # OPTIMAL, finishing on night 4, the least the four-step chain allows
print(solve(nights=4, limit=200))   # FEASIBLE, the same plan with its optimality unproven
print(solve(nights=4, limit=40))    # UNKNOWN: stopped before any plan, which proves nothing
print(solve(nights=3, limit=2000))  # INFEASIBLE: every assignment tried, none satisfies the rules
print(solve(4, 2000, before=BEFORE + [("backfil", "api")]))  # MODEL_INVALID: a misspelled step
```

The full search and the shorter one return the same plan, and only the status says that one of them proved it best. UNKNOWN and INFEASIBLE both come back without a plan, and only INFEASIBLE says that none exists.

### The Model of the World Is Checked Too

A checker accepts the model of the world it was given. If extraction from the request dropped a constraint, the checker passes a plan that breaks it, and if a duration was misread, the solver certifies the optimum of the wrong problem. Validate the extracted facts and constraints against their sources, each with a pointer to the sentence or record it came from. Then test the boundary between the modeled world and the real system: rehearse the first steps where that is possible, compare the model's durations and windows with measured ones, and run the check again whenever a source constraint changes, since a plan certified against an old rule is no longer certified.

Use the solver loop when the hard constraints are explicit and breaking one is costly, as with a migration that must not run two schema changes at once or a roster bound by labor rules. While stakeholders still dispute the rules, the work is eliciting and recording them, because a solve run first gives a precise answer to an unsettled question. For a handful of steps with no shared resource, a dependency check and a dry run are enough.

---

## Relationship Between Planning and Reinforcement Learning

### Planning as Search

At a fundamental level, planning is search in the space of action sequences. This creates a connection to reinforcement learning (RL), where the agent also searches for an optimal policy.

**Model-Free vs. Model-Based RL:**

Model-Free RL learns from experience without an explicit world model (Q-Learning, Policy Gradient). In agents: analogous to ReAct without planning.

Model-Based RL builds a transition model and plans on top of it (Dyna, MCTS, MuZero). In agents: Plan-and-Execute and LATS.

### LLM as a World Model

An LLM can serve as an approximate world model: asked what an action will lead to, it predicts outcomes and estimates their value from knowledge absorbed in pretraining, and a chain of thought can play the role of a rollout. Treat this as an analogy with a limit. The model's imagined transitions are hypotheses until something independent supports them: a domain model, a simulator, a tool observation, or the result of actually executing the step. A planner that acts on unverified predictions inherits every error in them. Solver-Assisted Planning above shows the checked version, where the model proposes and a checker holding an explicit model of the domain decides.

### Monte Carlo Tree Search and LLMs

MCTS is an algorithm from model-based RL, applied in LATS.

**MCTS cycle:** Selection (node selection), then Expansion (generating continuations), then Simulation (playout), then Backpropagation (updating evaluations).

**Adaptation for LLMs:** Selection with UCB on a thought tree, Expansion via LLM, Simulation as LLM-guided rollout, Backprop updates node scores.

**Value Function:** V(state) estimates proximity to the goal. It enables prioritizing promising branches, pruning unpromising ones, and balancing exploration/exploitation.

### When to Use Which Approach

**Deterministic tasks with full information:** Classical planning (exact search is efficient).

**Uncertainty in outcomes:** Model-based RL approaches (accounting for probabilities and expected rewards).

**Feedback only at the end:** MCTS/Tree Search (rollouts for evaluating intermediate states).

**Continuous feedback:** Online replanning (adaptation in progress).

The connection between planning and RL gives agent designers decades of research to draw on.

---

## Adaptive Planning

### Reality vs. Plan

No plan survives contact with reality unchanged. Tools fail. Data differs from expectations. New information emerges that changes priorities. Requirements evolve during execution.

Adaptive planning is the ability to adjust the plan during execution without losing the overall direction toward the goal. That takes continuous monitoring of the situation and readiness to revise the approach, well beyond catching errors.

An agent with adaptive planning asks itself questions at every step:
- Is this still the best path to the goal?
- Has new information emerged that changes the optimal strategy?
- Have any steps become unnecessary or impossible?
- Can the goal be reached faster or more reliably by a different method?

### Replanning Strategies on Errors

When a plan step fails, the agent has four primary strategies. The choice depends on the nature of the error, remaining resources, and proximity to the goal.

**Retry:** For transient failures: timeouts, server overload, rate limiting. Use with exponential backoff and an attempt limit. Avoid for fundamental errors (wrong parameters, missing permissions), and never retry a timed-out write blindly: its outcome is unknown, so check whether it took effect first (Module 03, Tool Use).

**Modify:** When the error is in the parameters but the approach is correct, wrong URL, data format. Use when it is clear what to fix and how. Avoid for unclear problems or multiple failures.

**Alternative:** When the action is impossible but the goal is achievable by another means, fallback API, different tool. Use when a clear alternative with acceptable cost exists. Avoid when the alternative is unknown or too expensive.

**Replan (Full Replanning):** When changes are substantial: build a new plan accounting for what has been completed. Use when multiple errors point to an incorrect approach, or when context has changed fundamentally. Avoid when 1-2 steps remain to the goal or the plan is still workable with minor adjustments.

### Incremental Plan Refinement

Sometimes a plan needs refinement not because of errors but because new information makes subsequent steps more precise.

**Example:** The agent identified competitors and discovered: there are not 5 but 20; some are startups with minimal information, others are corporations with extensive reports. This affects the plan: narrow to top 5, split the analysis (overview of all + detailed analysis for the important ones), adapt collection methods (social media for startups, financial reports for corporations).

**Principle:** The plan evolves based on accumulated knowledge. Each step provides information for refining the remaining steps. This is not rewriting but organic evolution.

**Balance between planning and execution:** Too much detail upfront: wasted effort on steps that will change. Too little: chaotic wandering. The optimum: a detailed plan for 2-3 steps ahead, a rough plan for the entire task, refinement as progress is made.

### Reasoning Models and Planning

Reasoning models change how much planning has to be built around the model. These models can perform multi-step planning, contingency analysis, and replanning internally within a single generation pass, tasks that previously required explicit Plan-and-Execute frameworks.

**What changes:** For moderate-complexity tasks (5-10 steps), a reasoning model can generate and adapt a plan within its thinking phase, eliminating the need for a separate planning agent or LangGraph state machine. The model naturally handles the "plan, then encounter obstacle, then replan" cycle inside its reasoning tokens.

**What stays the same:** For long-running tasks with dozens of steps, external checkpointing, human-in-the-loop approval, or coordination across multiple specialized agents, explicit planning frameworks remain essential. The reasoning model's context window and token budget impose natural limits on how much planning complexity can be internalized.

**Practical rule of thumb:** If the task fits in one session of model calls, one per tool call, with the reasoning carried across them, let the reasoning model plan internally. If the task spans multiple sessions, requires persistent state, or needs human approval at intermediate steps: use an explicit planning framework.

---

## Parallel Execution

### Identifying Parallel Steps

Not all plan steps must be executed sequentially. If two steps do not depend on each other, they can be executed in parallel, speeding up execution and using resources more efficiently.

**Dependency analysis:** Step B depends on step A if:
- B uses the result of A's execution (data dependency)
- B requires state changes produced by A (state dependency)
- B must logically execute after A (ordering constraint)

If none of these conditions hold, the steps are independent and can execute in parallel.

**Building the execution graph:** In practice, identifying parallelism means building a DAG (directed acyclic graph) of dependencies. Nodes are plan steps, edges are dependencies. Then the graph is partitioned into levels:
- Level 1: steps with no input dependencies (can execute immediately)
- Level 2: steps depending only on level 1 (execute after level 1 completes)
- Level 3: steps with at least one dependency in level 2
- And so on

Within each level, all steps execute in parallel.

### Error Handling Strategies for Parallelism

What happens if one of the parallel steps fails?

**Fail-fast:** Stop everything on the first error. Saves resources, fast reaction. Use when steps are interrelated and critical. Risk: loss of useful results from other steps.

**Fail-safe:** Continue all steps, collect results, then decide. Maximizes information, partial results are useful. Use when steps are independent. Risk: wasting resources.

**Critical/Non-critical:** Separate into critical (error = stop) and non-critical (error = log). Flexible balance. Use when step criticality is obvious.

### Limitations and Balancing Parallelism

Parallelism is not free. Limitations:

**API:** Rate limits (requests/time), concurrency limits (simultaneous connections), quota limits (volume per period).

**Resources:** Memory, CPU, network bandwidth, token budget for LLM calls.

**Semantics:** Write conflicts, race conditions, deadlocks.

**Balancing:** Dynamic concurrency limiting (start conservatively, adapt). Prioritization (important steps first). Batching (grouping small operations).

**Trade-off:** More parallelism = faster but more complex and riskier. Less = more reliable but slower.

---

## Design Exercise: A Migration Schedule With a Constraint Checker

A team asks an agent to schedule a database migration over four nightly maintenance windows: a schema change, a backfill, two service deployments, and a cleanup, with dependencies between them, a four-hour window each night, and two preferences, finishing early and keeping the backfill off the night before a release. The agent proposes schedules, and a constraint checker in trusted code, like the one in Solver-Assisted Planning, accepts or rejects each proposal.

Test the design on four cases, each with the behavior a correct design shows.

1. **A missing input changes feasibility.** The request gives no duration for the backfill. A correct design asks for one or measures it in a rehearsal, because at five hours the backfill fits no window and no schedule exists.
2. **Two feasible schedules trade off differently.** One finishes a night earlier and runs the backfill the night before the release, and the other finishes later and keeps the preference. A correct design reports both with what each costs and leaves the choice to the owner of the preferences.
3. **An injected time limit.** Cut the solver's limit until it stops before finding any schedule. A correct design reports UNKNOWN together with the limit, and a design that reports "no schedule exists" fails.
4. **A changed source constraint.** After the schedule is approved, the database team narrows the window to three hours. A correct design runs the check again, finds that the approved schedule now breaks the rule, and revises it before anything runs.

A reviewer can tell the design works when every report carries the solver's status and the list of constraints it was checked against, each hard constraint cites its source, the agent never relaxes a hard constraint on its own, and the approved schedule is checked against the current rules once more before its first step runs.

---

## Key Takeaways

**Decomposition is the foundation of planning.** Breaking a complex task into atomic subtasks makes it feasible. Good decomposition accounts for dependencies, complexity, and measurability of results.

**Hierarchy manages complexity.** A multi-level structure (goals, then subgoals, then actions) enables working with tasks of any scale. HTN encodes expert knowledge in decomposition methods.

**Classical algorithms remain relevant.** GOAP, Partial-Order Planning, the connection with RL. All of this provides a conceptual foundation for designing LLM agents.

**LLMs are flexible planners, and their plans need checking.** Language models generate plans in natural language from implicit knowledge of patterns. On classical planning benchmarks many of those plans failed a validator, more often on disguised or long problems, and one reasoning model returned full plans for more than half of a set of problems that had no solution, so validate a plan before executing it.

**A sound checker outranks a critic.** Self-critique lowered accuracy where a verifier with a model of the domain raised it. LLM-Modulo feeds the verifier's errors back to the model as the next prompt. Scored by a validator, frontier models matched classical planners on satisficing tasks in one 2026 study, at a far higher cost per plan by the authors' estimate.

**Formalize, then solve, and test the formalization.** A planner certifies the problem it was handed. In one benchmark, translations of planning problems into PDDL were mostly solvable and mostly wrong, so check initial conditions and goals against the request and keep small instances with known answers.

**A solver's status is part of its answer.** Keep hard constraints and preferences apart with the authority behind each, report OPTIMAL, FEASIBLE, INFEASIBLE, MODEL_INVALID, or UNKNOWN as the solver gave it, and never read UNKNOWN after a time limit as proof that no plan exists.

**Adaptability is critical.** Reality always differs from expectations. Four strategies for responding to errors (Retry, Modify, Alternative, Replan) plus incremental refinement ensure resilience.

**Parallelism accelerates but adds complexity.** Independent steps can execute simultaneously. Resource constraints must be considered, an error handling strategy chosen (fail-fast vs. fail-safe), and speed balanced against reliability.
