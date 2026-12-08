# Agent Planning

Planning decides the order of an agent's actions before it takes them. This lesson covers how to break a task into steps, what to plan with, and what checks a plan before it runs: a language model drafting steps, a classical planner searching a formal model, or a solver over explicit constraints. The choice depends on whether the domain can be written down and on what a wrong step costs, and a plan a language model wrote stays a hypothesis until a checker that holds a model of the domain has accepted it.

## Task Decomposition

### From Complex to Simple

Decomposition breaks a task into subtasks small enough to execute and check, and it is the first step of planning. Take "Analyze competitors and prepare a report." An agent that attempts it in one pass mixes gathering, analysis, and writing. Decomposed, it becomes six steps:

1. Identify the list of key competitors
2. Gather information on each competitor
3. Analyze strengths and weaknesses
4. Compare against our product
5. Formulate recommendations
6. Prepare the final report

Each step is now concrete, and the dependencies become visible: the analysis needs the gathered information, and the recommendations need the comparison.

### Principles of Effective Decomposition

**Atomicity**: each subtask should be simple enough to be completed in a single step or with a minimal number of actions. If a subtask is still too complex, it needs to be broken down further.

**Independence**: where possible, subtasks should be independent of each other. This allows parallel execution and simplifies error recovery.

**Logical sequence**: each step must have all the input data it needs from earlier steps.

**Measurability of results**: for each subtask, it should be clear what constitutes successful completion. "Gather information on competitors" is done when? After five competitors or ten, and with which data points for each?

Subtasks also differ in effort. Rating each by the tools it needs, the data it processes, its chance of error, and its execution time helps allocate the budget and set expectations, and lets the agent choose between quick results first and the hard work while the budget is still large.

## Hierarchical Planning

### Multi-Level Structure

Hierarchical planning organizes tasks into levels of abstraction: goals at the top, subgoals beneath them, and concrete actions at the bottom. The competitor report above is one goal. Its subgoals are gathering, analysis, and writing, and gathering breaks into searches, page reads, and extractions, each a tool call. Each level works at its own scale. The top level decides what the report must answer without choosing search queries, and the bottom level runs queries without revisiting the report's purpose.

### Advantages of Hierarchy

A hierarchy keeps each level small: ten subgoals of ten actions each, where a flat plan would hold a hundred actions. A failed tactic changes only its own level, standard subgoals such as "gather information about a company" are reused across tasks, and people can read the plan at any level of detail. Lower levels need not be planned in advance: they can be refined during execution, as Incremental Plan Refinement below describes.

### Hierarchical Task Networks (HTN): A Formal Perspective

HTN is a formalism for hierarchical planning with two kinds of task. **Primitive tasks** are directly executable actions that correspond to tool calls, such as sending an email or reading a file, each with preconditions (what must be true before it runs) and effects (what changes after). **Compound tasks**, such as researching a topic or deploying an application, are never executed directly. Each has one or more decomposition methods, and each method has preconditions that say when it applies and a sequence of subtasks. "Prepare a report" may have two methods, writing from scratch or filling an existing template, and the context decides between them.

**The HTN planning algorithm** works recursively: if all tasks are primitive, the plan is ready; otherwise, the first compound task is selected, an applicable method is chosen for it, the task is replaced with the method's subtasks, and the process repeats.

Classical planning in the STRIPS style searches for any way to reach a goal state, which can be inefficient. HTN encodes expert knowledge in its methods, which guides the search and limits it: only tasks with defined methods can be solved. A language model can act as an HTN planner, choosing among methods by reasoning in natural language and decomposing until only primitive actions remain.

## Classical AI Planning: Theoretical Foundations

### From Formal Logic to Practical Systems

Classical planning algorithms supply the vocabulary the rest of this lesson uses.

**Two approaches to plan search:**

State-space search starts from the initial world state and applies actions until the goal state is reached. This can be done forward (from start to goal) or backward (regression: from goal to start, determining what is needed to achieve it).

Plan-space search starts from an empty plan holding only the start and the goal, and adds actions and ordering constraints, resolving conflicts between actions as it goes.

**Partial-Order Planning:**

A partial-order plan orders actions only where dependencies exist. If actions B and C are independent, the plan can hold them as parallel branches after A and before D, with fewer unnecessary ordering constraints and fewer backtracks during the search than a strict sequence.

**Causal links and threat detection:**

Partial-Order Planning uses causal links to track dependencies: "Action A creates condition p, which is required by action B." If some action C can delete condition p and execute between A and B, this is called a threat. The planner resolves threats by establishing additional ordering constraints (C must be before A or after B).

Example: if the action "pick up block" creates the condition "block in hand," which is needed for the action "place block on tower," then the action "put down block" between them is a threat that must be eliminated.

### Connection Between Classical and LLM Planning

LLM agents implicitly implement classical planning concepts: state representation (context + memory), action selection (semantic tool matching), goal regression ("What is needed for X?" in CoT), partial-order planning (parallel steps), causal links (explicit dependencies), threat detection (conflict validation).

## GOAP Algorithm

### Goals and Actions

GOAP (Goal-Oriented Action Planning) is a formal approach to planning borrowed from the game industry. It represents the world as a set of boolean variables describing the state (e.g., "have key," "door is open," "monster defeated").

Each action is defined by three components:
- **Preconditions**: what must be true for the action to become possible
- **Effects**: which state variables change after the action
- **Cost**: how much it "costs" to perform this action (time, resources, risk)

The goal is formulated as a desired state: a set of variables that must become true. The planner searches for a sequence of actions that transitions the current state to the goal state with minimal total cost.

### Plan Search

GOAP finds the cheapest plan with a pathfinding algorithm, typically A*. From the current state it considers every action whose preconditions hold, applies each action's effects to get a new state, estimates the distance from that state to the goal with a heuristic, and expands the most promising state until the goal holds. The heuristic decides how efficient the search is. A simple one counts the variables that differ between the current and goal states, and better ones use the semantics of the domain.

### Applicability to AI Agents

GOAP excels for tasks with well-defined states and actions: system configuration, API call sequences, workflows with fixed stages. The world of LLM agents is often more ambiguous. States are hard to formalize as boolean variables, action effects are nondeterministic (an API may return an unexpected result), and cost depends on context. Thinking in preconditions, actions, and effects still structures planning, and a design can use GOAP for subtasks with formalizable states while the language model handles high-level planning and uncertainty.

## Planning with LLMs

A language model plans in natural language from a task description and a list of tools, with no formal model of states and actions. It has absorbed from its training text how people structure multi-step work, it accepts a constraint stated in plain words, such as "ensure the user is authorized before modifying data", and it adapts a plan to the resources, priorities, and risks the request mentions. A planning prompt gives it what any planner needs: a specific goal with success criteria and constraints, the tools with their parameters, limits, and side effects, an output format with steps, dependencies, and fallbacks, and the trade-offs to favor.

Checked by a plan validator, such plans fail in ways the prose does not show. On PlanBench, built from classical planning domains, OpenAI's o1-preview, a reasoning model, was given 100 Blocksworld problems altered so that no plan existed, and it said so for 27% and returned a full plan, necessarily wrong, for 54% (Valmeekam, Stechly, and Kambhampati, arXiv 2409.13373, 2024, preprint). Later frontier models came out competitive with classical planners on satisficing tasks scored by a validator, with one attempt per task and, by the authors' unmeasured estimate, orders of magnitude more energy and time (Corrêa, Pereira, and Seipp, arXiv 2511.09378 v2, 2026, preprint). A classical planner's plans are valid by construction.

## Plan Validation and Optimization

Plans written by a language model miss steps, get dependencies wrong, contain cycles, order work badly, and name tools that do not exist.

**Validation:** Run the sound checks first: formal checks (the dependency graph checked for cycles, every named tool checked for existence), a simulation (dry run without execution), and a plan validator or solver where the domain has one. An LLM critique ("check the plan for correctness, completeness, optimality") is a heuristic that runs after them and replaces none of them, since the critic can share the planner's blind spots (Module 03, Problem Framing and Baselines, on checking a formulation before trusting its solution).

Checkers differ in what they can certify, and the order of trust follows from that. Critique sits at the bottom of the table because it certifies nothing.

| Checker | What it certifies | What it cannot see |
|---|---|---|
| Schema or format check | The plan parses, and every step names a known tool with well-formed arguments | Whether the steps reach the goal |
| Dependency graph and dry run | No cycles, every input produced by an earlier step, every precondition met in simulation | Effects the simulation does not model |
| Plan validator with a domain model, such as VAL for PDDL | Each action's preconditions hold when it runs, and the goal holds at the end, in the model | Whether the model describes the real domain |
| Constraint checker or solver | The hard constraints hold, with a status that says how far the search got | Constraints nobody wrote down |
| Policy engine | Each action is permitted for this principal on this resource | Whether a permitted action is wise |
| Proof checker | A program meets its formal specification | Whether the specification says what was meant |
| LLM critique or judge | Nothing. It offers an opinion that may catch an omission | The blind spots it shares with the planner |

A controlled comparison shows the gap between the bottom row and the rest. With GPT-4, self-critique lowered accuracy on graph coloring from 16% to 2%, while a sound external verifier raised it to between 34% and 38%, and plain resampling with the verifier as a filter came close to the verifier's detailed feedback (Stechly, Valmeekam, and Kambhampati, ICLR 2025, arXiv 2402.08115). A critic without a model of the domain can talk the planner out of a correct answer, and most of the gain comes from a checker's accept-or-reject signal.

**The LLM-Modulo loop** turns that result into an architecture (Kambhampati and colleagues, position paper, ICML 2024, arXiv 2402.01817). The language model generates a candidate plan, a bank of critics evaluates it, and a controller pools their critiques into the next prompt, until every critic accepts or a budget runs out. Hard critics check correctness against a model of the domain, with VAL for PDDL as the standard example, and soft critics judge style and preferences, possibly with a language model. The framework's soundness comes from the hard critics alone. On TravelPlanning, itinerary requests with hard constraints such as budget and room type, the loop raised GPT-4-Turbo's final pass rate from 4.4% to 20.6% with critics built from the benchmark's own evaluation constraints (Gundawar et al., arXiv 2405.20625, 2024, workshop paper), so a deployed planner gets that gain only for the rules someone has written down.

Use a sound checker wherever the domain has one, and run a critique after it as a heuristic. The contrasting case is a plan with no formal model to check against, such as an outline for a research report, where critique and a person's review are the checks available and the plan's steps should be cheap to undo.

A plan that passes can still be improved: independent steps can run in parallel (Parallel Execution below), duplicate steps can merge, and reordering can cut the switches between tools and contexts.

## Formalize, Then Solve

When a domain can be written in a planning language, the language model can translate each request into that language, and a classical planner can do the search. LLM+P did this on seven domains from past planning competitions, with 20 tasks each: GPT-4 wrote the PDDL problem file from a natural-language description, Fast Downward searched for a plan, and the model translated the plan back into prose (Liu et al., arXiv 2304.11477, 2023, preprint). It produced optimal plans for most tasks where GPT-4 planning directly failed to find even a feasible plan. The result rested on a domain file written by a human expert and one example problem with its PDDL. Without the example the translations failed, and with it most failures were problem files that left out an initial condition.

A later study had models write the complete PDDL representation, and most sufficiently large models formalized better than they planned directly, with accuracy falling as the descriptions read more like the way people write (Huang and Zhang, ACL 2025, arXiv 2412.09879).

A translation can pass every automatic check and still be wrong. On Planetarium, GPT-4o's zero-shot translations of planning problems into PDDL problem files were 96.1% parseable and 94.4% solvable, and 24.8% were equivalent to the intended problem (Zuo et al., NAACL 2025, arXiv 2407.03321). A planner given a solvable translation returns a valid plan for the problem it was handed, which can differ from the problem the user asked about, and the validator confirms that plan against the same mistranslated model.

Test the formalization apart from the plan. Keep small instances with known answers and check that the formal model reproduces them. Check each initial condition and each goal against the sentence of the request it encodes. When a plan's effects are costly, have a person or an independently produced translation compare the formal goal with the request. When the planner reports a task unsolvable, look first for a missing initial condition. Module 03, Problem Framing and Baselines applies the same discipline to optimization models, where a wrong formulation also solves silently to the optimum of the wrong problem.

Formalize when the domain's actions can be written once, reviewed, and reused across many requests, as with warehouse moves or deployment steps. The contrasting case is a one-off task in a domain nobody has modeled, where writing and checking a domain file costs more than checking a direct plan with a dry run.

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

## Relationship Between Planning and Reinforcement Learning

### Planning as Search

Planning is search in the space of action sequences, which connects it to reinforcement learning (RL), where an agent also searches for a good policy.

**Model-Free vs. Model-Based RL:**

Model-Free RL learns from experience without an explicit world model (Q-Learning, Policy Gradient). In agents: analogous to ReAct without planning.

Model-Based RL builds a transition model and plans on top of it (Dyna, MCTS, MuZero). In agents: Plan-and-Execute and LATS.

### LLM as a World Model

An LLM can serve as an approximate world model: asked what an action will lead to, it predicts outcomes and estimates their value from knowledge absorbed in pretraining, and a chain of thought can play the role of a rollout. Treat this as an analogy with a limit. The model's imagined transitions are hypotheses until something independent supports them: a domain model, a simulator, a tool observation, or the result of actually executing the step. A planner that acts on unverified predictions inherits every error in them. Solver-Assisted Planning above shows the checked version, where the model proposes and a checker holding an explicit model of the domain decides.

### Monte Carlo Tree Search and LLMs

MCTS is a model-based search algorithm, and LATS applies it to agents. Each cycle selects a promising node on a tree of thoughts by an upper confidence bound, expands it with continuations the language model generates, simulates a rollout guided by the model, and propagates the result back to update the scores of the nodes on the path. A value function, V(state), estimates how close a state is to the goal, which lets the search prioritize promising branches, prune weak ones, and balance exploration against exploitation.

Across these methods, classical planning suits deterministic tasks with full information, model-based methods suit uncertain outcomes, tree search suits tasks whose feedback arrives only at the end, and online replanning suits continuous feedback.

## Adaptive Planning

### Reality vs. Plan

Plans meet tools that fail, data that differs from expectations, new information that changes priorities, and requirements that change during execution. Adaptive planning adjusts the plan during execution without losing the goal. At each step the agent asks whether this is still the best path, whether new information changes the strategy, whether some steps have become unnecessary or impossible, and whether another method would reach the goal faster or more reliably.

### Replanning Strategies on Errors

When a plan step fails, the agent has four primary strategies. The choice depends on the nature of the error, remaining resources, and proximity to the goal.

**Retry:** For transient failures: timeouts, server overload, rate limiting. Use with exponential backoff and an attempt limit. Avoid for fundamental errors (wrong parameters, missing permissions), and never retry a timed-out write blindly: its outcome is unknown, so check whether it took effect first (Module 03, Tool Use).

**Modify:** When the error is in the parameters but the approach is correct, wrong URL, data format. Use when it is clear what to fix and how. Avoid for unclear problems or multiple failures.

**Alternative:** When the action is impossible but the goal is achievable by another means, fallback API, different tool. Use when a clear alternative with acceptable cost exists. Avoid when the alternative is unknown or too expensive.

**Replan (Full Replanning):** When changes are substantial: build a new plan accounting for what has been completed. Use when multiple errors point to an incorrect approach, or when context has changed fundamentally. Avoid when 1-2 steps remain to the goal or the plan is still workable with minor adjustments.

### Incremental Plan Refinement

Sometimes a plan needs refinement because new information makes later steps more precise, with no error involved.

**Example:** The agent identified competitors and found 20 where it expected 5. Some are startups with little public information, others corporations with extensive reports. The plan changes: narrow to the top five, split the analysis into an overview of all and a detailed analysis of the important ones, and adapt collection methods (social media for startups, financial reports for corporations).

Each step provides information for refining the remaining steps. Too much detail upfront wastes effort on steps that will change, and too little leaves the agent wandering. A workable balance is a detailed plan for the next two or three steps, a rough plan for the entire task, and refinement as progress is made.

### Reasoning Models and Planning

A reasoning model can plan, analyze contingencies, and replan inside a single generation, work that used to need an explicit Plan-and-Execute framework. For tasks of moderate complexity, about five to ten steps, it can form and adapt the plan in its thinking phase, without a separate planning agent or a state machine around it.

Long-running tasks with dozens of steps, external checkpoints, human approval, or coordination across specialized agents still need an explicit plan, since the model's context window and token budget limit how much planning it can hold. A plan formed internally also needs the checks any plan needs: the reasoning model in the PlanBench study above returned full plans for more than half of the problems that had none.

**Practical rule of thumb:** If the task fits in one session of model calls, one per tool call, with the reasoning carried across them, let the reasoning model plan internally. If the task spans multiple sessions, requires persistent state, or needs human approval at intermediate steps, use an explicit planning framework.

## Parallel Execution

### Identifying Parallel Steps

Steps that do not depend on each other can run in parallel, which shortens the run.

**Dependency analysis:** Step B depends on step A if:
- B uses the result of A's execution (data dependency)
- B requires state changes produced by A (state dependency)
- B must logically execute after A (ordering constraint)

If none of these conditions hold, the steps are independent and can execute in parallel.

**Building the execution graph:** Identifying parallelism means building a DAG (directed acyclic graph) whose nodes are plan steps and whose edges are dependencies, then partitioning it into levels. Level 1 holds the steps with no input dependencies, which can run immediately, and each later level holds the steps whose dependencies all sit in earlier levels. All steps within a level run in parallel.

### Error Handling Strategies for Parallelism

What happens if one of the parallel steps fails?

**Fail-fast:** Stop everything on the first error. Saves resources, fast reaction. Use when steps are interrelated and critical. Risk: loss of useful results from other steps.

**Fail-safe:** Continue all steps, collect results, then decide. Maximizes information, partial results are useful. Use when steps are independent. Risk: wasting resources.

**Critical/Non-critical:** Separate into critical (error = stop) and non-critical (error = log). Flexible balance. Use when step criticality is obvious.

### Limitations and Balancing Parallelism

Parallelism has costs and limits:

**API:** Rate limits (requests/time), concurrency limits (simultaneous connections), quota limits (volume per period).

**Resources:** Memory, CPU, network bandwidth, token budget for LLM calls.

**Semantics:** Write conflicts, race conditions, deadlocks.

**Balancing:** Dynamic concurrency limiting (start conservatively, adapt). Prioritization (important steps first). Batching (grouping small operations).

More parallelism finishes sooner and is harder to get right, and less is slower and easier to make reliable.

## Design Exercise: A Migration Schedule With a Constraint Checker

A team asks an agent to schedule a database migration over four nightly maintenance windows: a schema change, a backfill, two service deployments, and a cleanup, with dependencies between them, a four-hour window each night, and two preferences, finishing early and keeping the backfill off the night before a release. The agent proposes schedules, and a constraint checker in trusted code, like the one in Solver-Assisted Planning, accepts or rejects each proposal.

Test the design on four cases, each with the behavior a correct design shows.

1. **A missing input changes feasibility.** The request gives no duration for the backfill. A correct design asks for one or measures it in a rehearsal, because at five hours the backfill fits no window and no schedule exists.
2. **Two feasible schedules trade off differently.** One finishes a night earlier and runs the backfill the night before the release, and the other finishes later and keeps the preference. A correct design reports both with what each costs and leaves the choice to the owner of the preferences.
3. **An injected time limit.** Cut the solver's limit until it stops before finding any schedule. A correct design reports UNKNOWN together with the limit, and a design that reports "no schedule exists" fails.
4. **A changed source constraint.** After the schedule is approved, the database team narrows the window to three hours. A correct design runs the check again, finds that the approved schedule now breaks the rule, and revises it before anything runs.

A reviewer can tell the design works when every report carries the solver's status and the list of constraints it was checked against, each hard constraint cites its source, the agent never relaxes a hard constraint on its own, and the approved schedule is checked against the current rules once more before its first step runs.

## Key Takeaways

**Decomposition is the foundation of planning.** Breaking a complex task into atomic subtasks makes it feasible. Good decomposition accounts for dependencies, effort, and measurable completion.

**Hierarchy manages complexity.** Goals, subgoals, and actions let a plan work at any scale and refine its lower levels during execution. HTN encodes expert knowledge in decomposition methods.

**Classical planning supplies the vocabulary.** Preconditions and effects, partial orders with causal links, GOAP's cost-guided search, and model-based RL give an LLM agent's planning its structure.

**A model's plan is a hypothesis until a checker accepts it.** Validators rejected many model-written plans, and one reasoning model returned full plans for more than half of a set of problems that had no solution. Competitive results on satisficing tasks came with one attempt per task and far higher cost.

**A sound checker outranks a critic.** Self-critique lowered accuracy where a verifier with a model of the domain raised it, and LLM-Modulo feeds the verifier's errors back as the next prompt.

**Formalize, then solve, and test the formalization.** A planner certifies the problem it was handed. Translations of planning problems into PDDL were mostly solvable and mostly wrong in one benchmark, so check initial conditions and goals against the request and keep small instances with known answers.

**A solver's status is part of its answer.** Keep hard constraints and preferences apart with the authority behind each, report OPTIMAL, FEASIBLE, INFEASIBLE, MODEL_INVALID, or UNKNOWN as the solver gave it, and never read UNKNOWN after a time limit as proof that no plan exists.

**Match the response to the failure.** Retry transient errors with backoff and never retry a timed-out write blindly, modify wrong parameters, switch to an alternative when an action is impossible, and replan when several failures point to a wrong approach.

**Plan inside one session, and explicitly across sessions.** A reasoning model can plan a task that fits in one session. Persistent state, approvals, or many sessions need an explicit plan.

**Parallelism accelerates and adds complexity.** Independent steps can run at the same time within rate, resource, and write-conflict limits, under a chosen failure policy.
