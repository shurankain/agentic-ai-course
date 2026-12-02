# What is an AI Agent

An AI agent is a program in which a language model chooses the next action and a runtime carries it out. The model reads the goal and what the run has gathered so far, then proposes one step: call this tool with these arguments, or stop and answer. The runtime checks and executes each proposal and feeds the result back, until the model claims the goal is met and the runtime accepts the claim, or a limit on steps, tokens, or time stops the run.

Choosing the path at run time is what separates an agent from the two other ways of using a model. A single model call has no loop. A workflow can chain many calls, but its path is written in code, and the model only fills in steps. The three differ in cost, in how much their output varies, and in how hard they are to test, so the first decision about a task is which one it needs. This lesson prepares that decision and the one after it, how much the agent may do without a person. The baseline is the simplest form that does the job, and before any of them, the non-model method that Module 03, Problem Framing and Baselines asks for.

## The Agent Loop at Runtime

Every pass through the loop has the same parts. The runtime assembles the context: the system prompt, the tool definitions, the goal, and the earlier steps with their results. The model returns a proposal, either a tool call with arguments or a final answer. The runtime checks the proposal against the tool's schema, the caller's permissions, and the remaining budget, executes what passes, and records the outcome as an observation, error messages included. Then it decides whether to go around again.

Module 03, Agent Harness Engineering calls this runtime the harness and states the rule that divides the work: the model proposes, and trusted code enforces. A step limit written into the prompt is a request the model can misjudge, while a step limit the runtime counts holds. The same is true of permissions, budgets, and the claim that the task is done.

Four parts appear in every implementation. The model makes the choices. Tools reach the outside world, such as search, a database, a file system, or an API (Module 03, Tool Use). State carries what the run has learned, from the history in the context window to memory that outlives the session (Module 03, Memory Systems). The harness runs the loop, handles errors, and enforces the limits. Older descriptions split the loop into observe, think, act, and reflect, and Module 03, Agent Architectures compares the designs, such as Reflexion, that add the reflection step: a model call that checks a result against the goal.

The BDI model of Bratman, formalized for AI by Rao and Georgeff, describes an agent by its beliefs about the world, its desires, and the intentions it has committed to. In an LLM agent the beliefs sit in the context and memory, the desires in the goal, and the intentions in the current plan. Classical planners such as STRIPS and hierarchical task networks also build plans from actions, but they need the domain written formally, with each action's preconditions and effects, and in return they guarantee that a plan they find reaches the goal within their model of the domain. An LLM agent reads tool descriptions in plain language and gives that guarantee up. Module 03, Planning shows where a formal planner or a verifier wins it back.

## When to Use Agents (and When Not To)

An agent earns its place when a task takes several steps, the next step depends on what the last one found, and nobody can write the path down in advance. Finding out why an error rate rose is such a task: the first log query decides whether the next look goes to a deployment, a dependency, or one customer's traffic. Reviewing a repository and suggesting changes is another, and so is researching a question across sources and compiling a report. In each case the loop buys a path that no one had to plan, and through its tools it reaches systems that a model alone cannot see. Module 03, Practical AI Agent Use Cases surveys the common kinds.

The loop also costs more than a single call. Every step re-reads a growing context, so tokens and latency grow with the number of steps, and the output varies from run to run, which makes the system harder to test. The other forms come first for that reason. A single call, with retrieved documents or a tool result folded in, handles translation, classification, extraction, and answers from supplied documents. A workflow handles work whose steps are known, such as fetching, transforming, and posting a report every night, with a model inside the steps that need language. Plain code handles a deterministic operation, such as a sum or a known SQL query, and an operation that must be right every time needs code or a verifier around whatever a model proposes. A task with no clear goal, or with no way to tell when it is done, suits none of them until someone defines the goal and the check.

The contrasting case is one request whose form depends on how many causes lie behind it. "Explain why this invoice is higher than last month's" is a workflow when the difference always has the same cause, say usage above the plan: fetch both invoices, compare the lines, write the explanation. It becomes an agent's task when the causes vary, among usage, a price change, proration, a credit, and tax, and the right next lookup depends on what the first one showed. The worked example below runs that version.

Module 03, Agent Harness Engineering extends the choice to five forms, adding prompt instructions, tools, and skills. Module 03, Problem Framing and Baselines answers the question before this one, for requests that are really prediction, search, optimization, causal, or data questions, where a statistical model, a search index, a solver, or governed SQL is the baseline to beat.

## Levels of Autonomy

Autonomy is the set of actions an agent may take without a person, and one agent usually holds different settings for different actions. Three settings cover most systems. Under human-in-the-loop, the agent shows each consequential action before it acts and waits for a person to approve, change, or reject it. That suits high-impact operations such as payments, and the weeks when users are still learning the agent, at the price of speed and a person's attention. Under semi-autonomous operation, policies list what the agent does alone, what it does with a notification, what needs approval, and what is forbidden, and anything outside the lists escalates. Under full autonomy, the agent works until the task is done or a limit stops it. That suits low-risk, repetitive work such as overnight batch processing, and it needs guardrails, monitoring, and a way to roll back.

A risk score places an action. Multiply its impact on a scale of 1 to 10, the probability that the agent gets it wrong, and its irreversibility, which is 1 minus its reversibility. The product reaches 10 only when an error is certain, so the bands have to sit low. With illustrative cut-offs, a score below 0.1 allows full autonomy, 0.1 to 1 suggests semi-autonomous operation, and a score above 1 calls for approval at every step. An irreversible action of impact 10 with a 5% error rate scores 0.5. Set the cut-offs from what an error costs in the system at hand, and require approval for an irreversible high-impact action whatever its score, because a low error rate can hide a catastrophic outcome.

Raising autonomy takes evidence. The thresholds in this paragraph are illustrative, with no study behind them. A move from human-in-the-loop to semi-autonomous might require at least 100 tasks with an approval rate above 95%, the operations that were always approved identified, policies written for them, and alerts in place. A move to full autonomy might require a month or more without a critical incident, an error rate below 1% on the actions taken alone, documented edge cases, and automatic rollback. Check that the sample can carry the threshold. Ninety-six approvals in 100 tasks fit a true approval rate anywhere from about 90% to 99% (95% exact binomial interval). With no errors in n operations, the 95% upper bound on the error rate is about 3 divided by n, so a claim below 1% needs about 300 operations without an error.

Lowering autonomy needs no waiting period. Move the agent to a more controlled setting at once after a critical incident, when its error rate passes the threshold (5%, for example), when conditions change, such as a new API or a new kind of task, or when users complain about quality. Approval has its own failure mode: requests that arrive too often or say too little get approved by habit, and Module 14, Agent Security covers how to design them.

## What Goes Wrong in the Loop

An agent inherits every weakness of a single model call and adds one: an error in an early step becomes the input to every step after it. A model can state a wrong fact with full confidence, and in an agent that fact chooses the next tool call. Check results against a source, retrieve facts instead of trusting the model to recall them, and put a gate in front of high-stakes decisions.

The context window limits what the agent sees at once, and quality can degrade as the context fills (Module 01, Context Windows), so long runs need summaries, retrieval, and memory in tiers. Cost grows with each step, and an agent that makes dozens of calls per task can cost more than the task is worth, which Module 03, Resource Optimization addresses with caching, model choice, and budgets. Output varies between runs on the same input, so a test of an agent measures a rate over repeated runs (Module 12, LLM Debugging). An agent with tools can also do real harm when an attacker steers it through instructions planted in a document it reads or a tool result it trusts (Module 14, Prompt Injection), so its tools get least privilege, a sandbox, and an audit log (Module 14, Agent Security).

Retries are the last trap. A read can be repeated safely. A write such as a payment or an email repeats its effect unless the runtime gives it a key that lets a retry find the first attempt, as Module 03, Durable Execution and Side Effects explains.

## Start Simple and Add One Part at a Time

Anthropic's engineering post "Building Effective Agents" (December 19, 2024) drew on the company's work with dozens of teams and reported that the most successful ones built from simple, composable patterns and did without complex frameworks or specialized libraries. The ladder below turns that into an order of work. Each rung is added only when the one below fails on the team's own test cases.

1. A prompted model. A well-written system prompt handles question answering, classification, and basic generation.
2. Tools, when the task needs data the model lacks or an action in another system.
3. Memory, when history matters across turns or sessions.
4. Reasoning patterns such as ReAct and chain-of-thought, when the task needs multi-step analysis and planning.
5. Several agents, only when one cannot do the work because the steps need different specializations, parallel processing, or separate security contexts (Module 04, Multi-Agent System Fundamentals).

Anthropic's augmented LLM, a model that already has retrieval, tools, and memory, spans the first three rungs, and Module 03, Agent Architectures sets out the three levels of its progression: the augmented model, the workflow, and the agent. Before building each rung, define what success means, which edge cases matter, and what counts as failure, then record why the part was added. The record tells the team what to test when a stronger model arrives, since Module 03, Agent Harness Engineering removes each harness component in turn and keeps those whose removal costs measured quality.

## Worked Example: One Traced Run

The example is illustrative. A billing assistant for a software product has three tools. `get_invoice(account, month)` and `get_usage(account, month)` are reads. `issue_credit(account, amount, reason)` is a write that the team's policy puts behind a person's approval. The harness allows 8 model calls and 20,000 tokens per run. The plan includes 500,000 API calls a month and bills 1 for every 1,000 calls above that. A customer on account A-17 writes: "My March invoice is 40% higher than February's. Why, and can you fix it?"

| Step | The model proposes | The runtime does | What comes back |
|---|---|---|---|
| 1 | `get_invoice(A-17, March)` | Checks that the session belongs to A-17, then runs the read | Base plan 1,000, overage 750, total 1,750 |
| 2 | `get_invoice(A-17, February)` | Runs the read | Base plan 1,000, overage 250, total 1,250 |
| 3 | `get_usage(A-17, March)` | The first attempt times out, and the runtime retries once, since a read is safe to repeat | 1,250,000 calls, of which 500,000 came from one key created in March |
| 4 | `issue_credit(A-17, 500, "usage from new key")` | Holds the write, which needs approval, and queues it for a person | "Pending approval: credit of 500" |
| 5 | A final answer | Checks that the answer cites the invoice lines it relies on | Nothing: the run ends after 5 of 8 calls and about 9,000 tokens |

The answer says that the whole difference is overage, that one key created in March made 500,000 of the calls, and that a credit of 500 awaits approval. The model chose step 3 because step 1 showed an overage, and a price change in step 1 would have sent it to the price list instead. The retry and the hold came from the runtime's rules, which the model could not change, and the run ended on a checked answer inside its budget.

The contrasting case is the workflow that always fetches both invoices and compares the lines. It explains this request with two reads and one model call. The agent pays for its extra cost only if price changes, proration, credits, and tax are common enough among these complaints that a fixed path would miss them, and the team's ticket history can say whether they are.

## Design Exercise: Single Call, Workflow, or Agent

Sort five requests into a single model call, a workflow, or an agent. For each, name the baseline it has to beat and one fact about the task that would move it to another form.

1. Translate a product description into German.
2. Every night, pull the day's new support tickets, tag each with a product area, and post the counts to the team channel.
3. Find out why checkout errors doubled after Tuesday's release, and propose a fix.
4. Answer employees' questions about the travel policy from the policy documents.
5. Match 3,000 vendor invoices against purchase orders and flag the mismatches.

A reviewer can check the sorting by asking what the model decides at run time in each case. Request 1 needs one call. Request 2 is a workflow with a model inside one step. Request 4 is a single call with retrieval. Request 5 is matching code, with a model at most for fields that arrive as free text, and an agent there would add cost and variance to a deterministic job. Request 3 is the only one whose next step depends on what the last one found. It turns into a workflow if the team's runbook already lists the checks that have found every past checkout regression.

## Key Takeaways

1. **An agent is a model choosing actions in a loop that a runtime runs.** The model proposes a tool call or an answer, and trusted code checks, executes, records, and ends the loop.
2. **The path decides the form.** A single call has no loop, a workflow's path is written in code, and an agent's path is chosen at run time from what it observed.
3. **Use the simplest form that does the job.** Plain code or a non-model method where the problem allows, then a single call, then a workflow, and an agent only when the next step depends on what the last one found.
4. **Limits belong in code.** A step limit, permission, or budget written into the prompt is advice, and one the runtime enforces holds.
5. **Set autonomy per action from impact, error probability, and irreversibility.** An irreversible high-impact action needs a person's approval whatever its score.
6. **Raise autonomy only on evidence the sample can carry, and lower it at once after an incident.** With no errors in n operations, the 95% upper bound on the error rate is about 3 divided by n.
7. **Errors compound across steps.** A wrong fact in an early step feeds every later one, so check results against sources during the run.
8. **Retry reads, key writes.** A write repeats its effect on retry unless the runtime can recognize the first attempt.
9. **Add one part at a time.** Tools, memory, reasoning patterns, and more agents each enter when the level below fails on the team's own cases, with the reason recorded.
