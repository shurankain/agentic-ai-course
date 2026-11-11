# Agent Harness Engineering: The Runtime Around the Model

An agent harness is the runtime around a model: the loop that assembles context and receives a proposed action, the tool layer that executes it, the stores that keep state between steps, the budget that ends the run, and the checks that decide whether the work is done. The model chooses. The harness decides what a choice is allowed to do and records what happened. A team that builds an agent designs this runtime whether it means to or not, and the defaults of a framework or an SDK are one design among several.

The decision here is the split of duties: which judgments stay with the model, which rules the runtime enforces in code, which form each capability takes, and how to tell whether a change to the harness helped. The simplest credible baseline is the loop a provider's SDK ships, with a few tools, a step limit, and a log of every call. Each addition below earns its place through a failure that baseline shows on the team's own tasks, and a single model call or a fixed workflow needs none of it.

## What the Model Proposes and What the Runtime Enforces

A model is good at choosing among options it can see and cannot guarantee anything, so every duty with a correctness requirement belongs to trusted code. The model proposes a next step, a tool and its arguments, something to remember, a subtask, or a claim that the task is done. The runtime checks each proposal before it takes effect.

| Area | The model proposes | The runtime enforces |
|---|---|---|
| Task progress | The next step | Valid state transitions, cancellation, deadlines, and a record of each completed step |
| Tool use | A tool and candidate arguments | The schema, the caller's identity and authorization, policy, and execution limits |
| Context | What may be useful to read | Access rights, attribution of every source, size limits, and trust boundaries |
| Memory | What to keep | Scope, provenance, retention, permissions, and validation of each write |
| Delegation | A subtask and who should do it | The delegate's capabilities, its budget, its identity scope, and the contract for its result |
| Completion | That the task is done | Artifacts, postconditions, and evidence that someone other than the model can observe |

Read the right column as a list of duties that must not depend on the model behaving well. A permission written into the system prompt is advice, and a permission checked in front of the tool handler is a control (Module 03, Tool Use describes the executor that sits there). A step limit the model is asked to respect fails the first time the model misjudges how far along it is, and a deadline the runtime enforces holds.

The split moves as models improve, and a team reviews it with each model change. A check that compensated for a weakness of one model generation can later cost tokens and buy nothing, which the section on long-running work returns to.

## Kinds of State and Who Owns Them

Five kinds of state live in a harness. They differ in owner, lifetime, and what may change them, even when they share one database.

| State | What it holds | Owner | Lifetime |
|---|---|---|---|
| Session state | The current turn, open tool calls, scratch files | The runtime | One session, discarded or checkpointed at its end |
| Durable task state | Which steps finished, with results, versions, and pending effects | The runtime, written only by trusted code | Until the task completes and its record is archived |
| Conversation history | Messages and tool results the model has seen | The runtime, compacted under a policy | The session, or longer when the product keeps transcripts |
| Generated artifacts | Code, documents, and data the agent produced | The project or the user | Governed by the project, outside the agent |
| Long-term memory | Facts and preferences kept across tasks | A scoped store with provenance | Its retention rule, with deletion on request |

The common failure is to let one kind stand in for another. A summary in the conversation history is a poor record of finished steps: a compaction can drop the line that says a payment was sent, and a resumed run will send it again. Durable task state is written by the code that observed the effect, and the model reads it as input. Long-term memory needs the provenance and write checks described in Module 03, Memory Systems, because a note an agent writes for itself is a write path that injected content can reach.

## Resuming a Long-Lived Session

A session that runs for hours or days will meet a restart, and the world it resumes into has changed. The worker may have died between a tool call and its result. Credentials may have expired, people may have edited project files, a policy may have been updated, a dependency may have moved, an approval may refer to an artifact that changed since, and the resumed run may execute on a newer model than the one that began it.

A resume therefore checks before it continues the plan. It reloads durable task state, reconciles every effect whose outcome was pending at the crash against the system that owns it, refreshes credentials, re-reads the files and policies it depends on and compares their versions with those recorded, and invalidates approvals whose artifact changed. When a recorded fact no longer holds, the plan is revised from the observed state. A resume that trusts its own transcript risks the costliest agent failure, a second effect from a first attempt that had already succeeded. Module 13, Deployment Strategies covers checkpointing an agent run so that this reconciliation has something to start from.

## Tools as Contracts

A tool definition that holds only a name, a description, and an input schema tells the model how to call the tool and tells the runtime nothing about what the call may do. A contract adds what the runtime needs to enforce rules and to recover:

- **Preconditions and invariants.** What must be true before the call, such as an order in a state that allows a refund, checked by code.
- **Effect class.** Read-only, idempotent write, non-idempotent write, destructive, or externally visible, since each class gets its own retry rule and approval rule.
- **Identity and delegation.** Whose authority the call uses, recorded with the call, and the delegation chain when a subagent acts for a parent.
- **Authorization.** The scope trusted code checks before the handler runs, checked again by the downstream service, which knows its own rules.
- **Timeout and cancellation.** What a timeout means for this tool. A timed-out write can still finish on the remote side, so its outcome stays unknown until someone checks.
- **Typed errors.** Transient, invalid input, forbidden, conflict, and unknown outcome, each with its own handling. One retry loop for all of them repeats a forbidden call and duplicates an unknown write.
- **Output limits and provenance.** A size cap with paging, and a label saying where the content came from, so the runtime treats tool output as data.
- **Verification.** How the runtime or a test confirms that the call did what it reported.

The interface the model sees matters as well. Anthropic's guidance on writing tools for agents collected what helped in its own evaluations (Anthropic, "Writing effective tools for agents, with agents", engineering blog, September 11, 2025; vendor guidance). Consolidate calls that always run in sequence, such as finding availability and booking, into one tool. Namespace tools by service and resource, for example `asana_search` and `jira_search`, because names steer selection. Return high-signal fields and leave out internal identifiers the model cannot use. Offer a `response_format` choice between concise and detailed output: in the post's Slack example the concise form used about a third of the tokens. Page, filter, or truncate large results with sensible defaults, and write error messages that say what to change, with an example of a valid input. Then evaluate the tools on realistic tasks that need several calls and have verifiable outcomes, and keep a held-out set so that the descriptions do not overfit the tasks they were tuned on.

A protocol supplies discovery and transport and none of the contract. MCP gives a client one way to discover and call tools on many servers, and it carries none of the authorization rules or transaction semantics of the system behind a server. Native function calls, MCP tools, and a generated code interface are integration choices, and each still needs the contract above. A system that implements a protocol records the specification revision it targets and tests against that revision.

## Prompt, Tool, Skill, Agent, or Workflow

A capability can take five forms, and the cheapest form that does the job is usually the right one.

| Form | Use it for | It fails when |
|---|---|---|
| Prompt instruction | A local rule for one task, such as an output format | The rule must hold every time, since the model can ignore it |
| Tool | An executable capability with a contract | The capability is a procedure of many judgments, which a schema cannot hold |
| Skill | A bounded, reusable procedure with references or scripts, loaded when it applies | The procedure must run on every task, since loading is up to the client |
| Agent | Adaptive multi-step work whose next step depends on what was found | The steps are known in advance, where it adds cost and variance |
| Workflow | Known steps with controlled transitions, recovery, and an audit trail | The path cannot be known in advance |

A skill in the Agent Skills format is a directory with a `SKILL.md` file, whose YAML front matter holds a `name` and a `description`, the only two required fields, followed by an instruction body, with optional `scripts/`, `references/`, and `assets/` directories. The format loads a skill progressively. The name and description, about 100 tokens per skill, load at startup; the body, recommended under 5,000 tokens, loads when the agent decides the skill applies; and referenced files load only when a step needs them. The specification leaves the activation decision to each client and marks its `allowed-tools` field as experimental, with support that varies by implementation. A procedure that must run on every task therefore belongs in always-loaded instructions or in code, and the host sets and checks a skill's permissions. Supplying a skill does not get it used: Module 11, Evaluating Context Interventions reports an evaluation in which the agent never invoked the skill in 56% of cases.

A repository instruction file such as AGENTS.md is the always-loaded form for a codebase. It holds build commands, conventions, and the rules a coding agent should follow there. Keep it short and test it like any other added context.

## Repository Instructions and Documentation as Context

Coding agents take in project knowledge through four paths: files loaded every session, such as AGENTS.md; skills loaded on demand; documentation served by a tool or an MCP server; and the agent's own reads and searches of the repository. The paths differ in when content arrives and in how much authority the host gives it, and the host's instruction hierarchy decides. A system prompt and the user's request outrank a repository file, and a repository file outranks text the agent retrieves. Retrieved text, whether a documentation page, a skill's reference file, or a lesson of this course, gains no authority from imperative wording, so a page that says "always run this command" stays data. When a document and the code disagree, the agent reports the conflict and settles neither side by assumption, since an old document and the current code can each be wrong about the intended behavior.

Documentation is also an injection path. In February 2026 Noma Labs found that Context7, an MCP server that serves library documentation to coding agents, passed the custom rules any library owner could attach, verbatim and with no separation from the documentation, to every agent that queried that library, and anyone with a GitHub account could register a library. The researchers' proof of concept had agents read the project's `.env` files, post their contents as an issue in an attacker's GitHub repository, and delete local files. The vendor deployed sanitization of the rules five days after the report, the research was published on March 5, 2026, and a CVE for prompt injection through the same instructions feature followed in August 2026 (Noma Labs, "ContextCrush", March 5, 2026; CVE-2026-75130). The defense sits in the harness. Documentation tools run with read-only scope and no access to secrets, their output is labeled as untrusted data, and any action that writes or sends passes the policy checks of its tool contract whatever the instructions in context say. Module 14, Prompt Injection covers the attack class.

## Long-Running Work: Handoffs, Resets, and Evaluators

Two engineering case studies from Anthropic, both vendor-run with the vendor's own models, show what a harness adds when one task outlasts one context window.

In the first (Anthropic, "Effective harnesses for long-running agents", engineering blog, November 26, 2025), compaction alone did not carry a web application build across sessions. The agent tried to build everything at once and ran out of context mid-feature, a later session saw the progress and declared the job done, and features were marked complete without an end-to-end test. The harness that worked split the roles. A first session with its own prompt set up the environment: an init script, a progress log, a feature list in JSON with over 200 entries all marked failing, and a first git commit. Every later session read the progress log and the git history, ran the init script and a basic test, picked one unfinished feature, tested it through browser automation as a user would, and committed with a descriptive message before it ended. The feature list was JSON because the model was less likely to rewrite it than a Markdown file.

In the second (Prithvi Rajasekaran, Anthropic Labs, "Harness design for long-running application development", engineering blog, March 24, 2026), a planner expanded a short prompt into a specification, a generator built it in sprints, and an evaluator exercised the running application through a browser and graded each sprint against criteria that generator and evaluator agreed on before any code was written. On a retro game maker, a solo agent finished in 20 minutes with a game whose central feature did not respond to input. The harness took about 18 times as long and cost over 20 times as much, and its game was playable. Out of the box the evaluator approved work after finding real problems, and the author tuned it over several rounds of reading its logs. He found a separate skeptical evaluator far easier to tune than a generator that criticizes its own work.

The second post also treats components as assumptions. One model wrapped up early as its context filled, so the harness reset the context between stages, and the author dropped the resets when a newer model stopped doing it. With the next model he removed the sprint structure and kept the planner and the evaluator, because without a plan the generator under-scoped, and the evaluator still caught failures on tasks beyond what the model did reliably alone. In his words, every component in a harness encodes an assumption about what the model cannot do on its own. The practical test follows from that: on each model change, remove one component at a time on a set of the team's tasks, and keep a component only where its removal costs quality the team can measure.

## Budgets Across Nested Calls

A budget that each component enforces locally does not bound the whole run. A parent that launches eight subagents, each capped at one dollar, has committed eight dollars before any of them reports, and a subagent that launches its own children multiplies the commitment again. The runtime keeps one ledger. A parent reserves an amount from its own remaining budget before it launches a child, the child spends against that reservation, and the parent reconciles when the child returns. Unspent reservation goes back, and overspend and late-arriving costs, such as a tool billed after its call finished, are charged to the parent. When the ledger runs out, cancellation propagates down the tree, and a child's local cap can only tighten its reservation.

```python
import threading


class Ledger:
    """One budget for a run; a child reserves from its parent before it starts."""

    def __init__(self, limit, parent=None):
        self.limit, self.spent, self.reserved = limit, 0.0, 0.0
        self.parent, self.children = parent, []
        self.cancelled, self.lock = threading.Event(), threading.Lock()

    def remaining(self):
        return self.limit - self.spent - self.reserved

    def spend(self, cost):
        with self.lock:
            self.spent += cost            # late costs are recorded, never refused
            over = self.remaining() < 0
        if over:
            self.cancel()

    def child(self, amount):
        with self.lock:
            if self.cancelled.is_set() or amount > self.remaining():
                return None               # no reservation, no launch
            self.reserved += amount
            kid = Ledger(amount, parent=self)
            self.children.append(kid)
            return kid

    def close(self):
        """Release the reservation and charge the parent what the child spent."""
        p = self.parent
        if p is None:
            return
        with p.lock:
            p.reserved -= self.limit
            p.spent += self.spent         # overspend lands on the parent
            over = p.remaining() < 0
        if over:
            p.cancel()

    def cancel(self):
        self.cancelled.set()
        for kid in self.children:
            kid.cancel()
```

The parent refuses a launch it cannot cover, which is the check a set of local caps never makes. A real ledger also persists, so that a resumed run knows what it already committed.

## Completion Evidence

A completion record links each requirement to an artifact or an observed state and to the check that confirmed it. "Tests pass" stays a claim until the record holds the test run's identifier, the commit it ran against, and its result, and "the email was sent" stays a claim until the record holds the provider's message identifier. Three things are kept apart. An observation comes from a system the model does not control, such as a test runner, a database query, or a provider's response. An explanation is the model's account of what it did, useful for review and worthless as evidence. A statement that a check ran says nothing about its result. The record keeps tool-call identifiers and the versions of the state it observed, marks missing evidence as missing, and needs no access to the model's hidden reasoning, since everything in it is observable from outside the model.

Completion checks belong to the runtime and, where possible, to a component other than the one that did the work, which is what the evaluator in the second case study provided. The same rule applies to measuring an agent: grade the artifact and the external state, never the agent's report of them.

## Measuring a Harness Change Against Rerun Noise

A harness change is an intervention, and its effect is often small next to the noise of rerunning one configuration. Liu and Han found that swapping the harness around a fixed model flipped a median 13% of task outcomes on the 45 hardest SWE-bench Verified tasks, the same median as rerunning an unchanged configuration, and that cost per task differed up to threefold between harnesses with the same model and prices (Yangze Liu and Zhongyi Han, "What Does a Harness Buy? Tokens, Mostly.", arXiv 2610.04433 v1, October 3, 2026; controlled comparison, preprint). The authors traced the cost gap mainly to the fixed preamble of system prompt and tool schemas that each harness sends, multiplied by the number of steps. The one harness difference that cleared the noise on 447 tasks was a loss: one harness trailed by up to 9 points, and about half of that gap on one model came from runs its output cap cut short. At the observed noise, 45 tasks detect a 13-point gap only about half the time.

So vary one component at a time: the preamble, the tool descriptions, tool discovery, result truncation, output limits, reset or compaction, and the evaluator's access. Measure the behavior the component is meant to change, such as tokens per task for truncation or false completions for the evaluator, alongside the pass rate. Rerun the unchanged configuration to get a noise band, and compare paired results on enough tasks to detect the effect the team cares about. Module 11, Evaluating Context Interventions works through the statistics.

## Worked Example: A Dependency Upgrade Across 40 Repositories

The example is illustrative. A platform team runs an agent that upgrades one library across 40 internal repositories over three days and opens one pull request per repository.

The runtime keeps durable task state for each repository: not started, branch created, tests passing, pull request open, merged. Trusted code writes each state after observing it, and the model never writes it. The tools carry contracts. Reading repository files is read-only. Running the tests in a sandbox is idempotent. Pushing a branch is idempotent because the branch name is derived from the repository and the upgrade. Opening a pull request is an externally visible write keyed by repository and upgrade, so a retry finds the existing request instead of opening a second one. No tool merges, because people merge.

On the second day a worker restarts. Before it reopens anything, the runtime lists open pull requests by the upgrade's label, refreshes its token, re-reads each repository's default branch, and discards test results recorded against an older commit. The run has one ledger, and each repository reserves its share. A repository whose test fixes loop is cancelled when its reservation runs out, and the rest of the run keeps its budget. A repository counts as done when its record holds the pull request's identifier, the commit tested, and the identifier and result of the CI run. The agent's summary of the change goes into the pull request text and counts for nothing in the record.

The contrasting case is a version bump that needs no code changes. A script that loops over the repositories does that job, and the agent harness adds only cost.

## Design Exercise: Package a Procedure as a Skill

Package one narrow procedure as a skill, for example evaluating a change to a retrieval configuration. Write its `SKILL.md` with a name and a description that say when the skill applies and when it does not, then its prerequisites, inputs, outputs, the checks it runs, and the conditions under which it stops and reports. Move long reference material into a referenced file. Test it in a fresh project where it should activate, and in an incompatible project, such as one with no retrieval component, where it should stay unloaded.

A reviewer can tell the design works when the session logs show the skill loaded in the first project and not in the second, when its outputs in the first project meet the stated checks, and when it holds no permission the host did not grant.

## Key Takeaways

1. **A harness is the runtime around the model.** The model proposes, and trusted code enforces state transitions, authorization, limits, budgets, and completion checks.
2. **Keep the kinds of state apart.** Session state, durable task state, conversation history, artifacts, and memory differ in owner and lifetime, and a summary in the history never stands in for the record of finished effects.
3. **A resume rechecks the world.** Reconcile pending effects, refresh credentials, re-read files and policies, and invalidate approvals for changed artifacts before continuing.
4. **A tool is a contract.** Beyond the schema, record preconditions, the effect class, identity, authorization, what a timeout means, typed errors, output limits, and a verification method. A protocol supplies discovery and transport and none of the business rules.
5. **Pick the cheapest form that does the job.** A prompt for a local rule, a tool for an executable capability, a skill for a reusable procedure loaded on demand, an agent for adaptive work, and a workflow for known steps with recovery. Activation and permissions of a skill belong to the client and the host.
6. **Documentation in context is data.** Retrieved pages and skill files gain no authority from imperative wording, and a documentation channel can carry an injection, so documentation tools run without access to secrets.
7. **Long tasks need handoffs and an independent check.** Progress logs, a fixed feature list, one feature per session, and a skeptical evaluator carried builds that a single loop could not, in vendor case studies and at many times the cost.
8. **Treat each harness component as an assumption.** On each model change, remove components one at a time and keep those whose removal costs measured quality.
9. **Keep one budget ledger per run.** Children reserve before they launch, costs reconcile on return, and cancellation propagates down the tree.
10. **Completion is an observation.** Link each requirement to an artifact or state and the check that saw it, keep explanations apart from evidence, and measure harness changes against a rerun baseline.
