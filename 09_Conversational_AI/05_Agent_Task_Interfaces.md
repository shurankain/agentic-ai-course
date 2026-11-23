# Agent Task Interfaces: Status, Review, Approval, and Recovery

A chat reply ends when the model stops writing. An agent task can run for minutes or days, pause for a person, change records in other systems, and stop halfway, and a transcript of messages shows none of that reliably. Four failures recur in products built on such tasks. A user approves a draft and the agent publishes a later revision. A screen reports a failed refund while the payment went through. A cancel button stops the next step, and the person believes the finished steps were reversed. A reviewer who sees fifty approval prompts a day approves the dangerous one with the rest. Module 09, Conversation Design covers the dialog itself, Module 03, Durable Execution and Side Effects covers recovery inside the runtime, and Module 14, Tool Policy and Information-Flow Enforcement covers the check that runs before each action.

The decisions are which states a task can be in and what moves it between them, what a person sees before deciding, what an approval covers and when it lapses, what cancel and resume promise about effects already made, and which operating model of human review each workflow uses. A design starts from four facts about the work: the effects the agent can cause and whether each can be reversed, which Module 03, Agent Harness Engineering records as effect classes; what each class costs when it goes wrong; who reviews, with what expertise and how much time; and how long a person waits before giving up on the task.

The simplest credible baseline has five parts. The application keeps a task record whose state the runtime sets from its journal of steps and effects, never from the model's account of its progress. An approval request shows the artifact or the exact operation first, with the agent's summary beside it. An approval is a stored record bound to a digest of the action and the artifact revision, with an approver, a scope, and an expiry, and the runtime checks it immediately before the effect. Cancel stops future steps at a safe boundary and lists the effects that stay. And a person is asked to approve only where they can judge the action in the time they have, with their catch rate measured. An agent-to-interface protocol earns its place when several front ends and agent back ends must work together, scoped approvals with limits when per-action prompts get approved by habit, and sampled review when the volume is too high for a person to see every item.

## Task Status as an Application Model

A task's status is part of the application's data model: a fixed set of states, the transitions allowed between them, and an owner for each transition. The states below cover most agent products, and a product keeps the ones it needs. A lookup that finishes in two seconds needs none of them, and a contract that waits days for a signature needs most.

| State | Entered when | The person sees | The person can |
|---|---|---|---|
| Queued | The task is accepted and not started | The request as the system understood it | Edit or cancel the request |
| Running | A step is executing | The current step, the finished steps, and their effects | Cancel at the next safe boundary |
| Waiting for information | The task needs a fact only the person has | The question and what it blocks | Answer, or cancel |
| Waiting for approval | An effect needs a decision | The artifact, the exact operation, and its consequences | Approve, reject, or edit and resubmit |
| Outcome unknown | A write timed out, or the worker stopped during a call | That the effect may have happened and is being checked | Wait, or contact a named person; never resubmit |
| Partially complete | Some effects happened and the rest stopped | Each effect as done, compensated, or left in place | Resume, compensate where possible, or close |
| Failed | A step failed with no effect, or recovery ran out | What failed, what did not happen, and what stays in place | Retry under the same operation identity, or escalate |
| Cancelled | The person or a policy stopped the task at a boundary | What stopped and every effect that stays | Start a new task |
| Completed | The acceptance check passed | The result and its evidence | Review it, or open a follow-up task |

The runtime sets the status from recorded events: an intent journaled before a call, a result journaled after it, an approval record, a cancellation request. The model's message that it has finished is a claim, checked against completion evidence before the task shows completed (Module 03, Agent Harness Engineering). A transition table in code rejects moves that nothing recorded can explain, such as completed back to running, or failed while an effect is unresolved. Each transition is stored with its time and its cause, so the history explains the current state to the person and to an auditor.

Outcome unknown is the state interfaces most often get wrong. After a timeout on a write the effect may have happened, and a screen that says failed invites the person to try again, which can repeat a refund (Module 03, Durable Execution and Side Effects). The honest screen says that the system is checking whether the refund went through, that the person should not resubmit it, and whom to contact if the check cannot settle the question.

Protocol task states give a floor. MCP Tasks distinguish working, input required, completed, failed, and cancelled (Module 05, MCP Basics), and A2A also has rejected and a state for missing authentication (Module 05, Agent-to-Agent Protocol (A2A)). A product usually needs two states the wire does not carry. Waiting for approval differs from waiting for information because a different person answers it, under a different timeout, and the answer becomes a different record. Partially complete differs from failed because effects happened, and the person needs their list.

## Show the Artifact and the Exact Operation

A person can judge only what they can see. An approval request therefore shows the thing that will take effect: the diff of a document against the revision the person last saw, the records an update will change with their count and a sample, the generated report itself, or a preview of the operation with its resolved destination and parameters, such as the addresses on a recipient list, the amount and the account, or the branch and the commit. Beside it go the consequences a decision needs: whether the effect can be reversed and how, who else it reaches, what it costs, and where each value in it came from (Module 09, Multimodal Agents covers provenance for values read from documents).

The agent's explanation of the action stays secondary, for two measured reasons. Explanations make people agree more often. In user studies on three datasets with an AI about as accurate as the participants, AI assistance improved the team's accuracy, explanations added nothing to that gain, and they raised the chance that people accepted the AI's recommendation whether or not it was correct (Bansal et al., "Does the Whole Exceed its Parts? The Effect of AI Explanations on Complementary Team Performance", CHI 2021, arXiv 2006.14779). And a model's visible reasoning is an incomplete record of why it acted. In most settings tested, when reasoning models used a hint planted in the prompt, their reasoning mentioned it in at least 1% of those cases and often in fewer than 20% (Chen et al., Anthropic, "Reasoning Models Don't Always Say What They Think", arXiv 2505.05410, May 2025). A reasoning trace on an approval screen is the model's text, and a screen that presents it as the justification asks the person to approve the prose.

Security guidance reached the same design from the attacker's side. The OWASP Top 10 for Agentic Applications (OWASP Gen AI Security Project, version 2026, December 2025) asks for human confirmation of high-impact or destructive actions after a pre-execution plan or a dry-run diff (ASI02). Its entry on human-agent trust exploitation (ASI09) lists fabricated rationales among the ways an agent gets a harmful action approved, asks for a plain-language risk summary instead of model-generated rationales, and asks to separate preview from effect by blocking network and state-changing calls while a preview is shown. Its example is a supposedly read-only preview that fired a webhook when it was opened.

The surface that describes the action is drawn by the application from the action record the runtime will execute. Content that the agent or a tool server controls may appear inside that surface, and the description a person approves never comes from it. An MCP App renders a server's HTML in a sandboxed frame (Module 05, MCP Basics), and a server that draws its own approval form also decides what the form says.

## Approval Bound to the Action

An approval authorizes one action, and its record says which. The record holds the approver's authenticated identity, the operation, the resolved destination, the object and its version, the parameters, a digest of the artifact's exact content, the scope, an expiry, and the policy rule that asked for the approval. A change to any of these leaves the record unable to authorize the new action, and the person is asked again with the difference shown.

The rule predates agents. European rules for strong customer authentication require that a payer be shown the amount and the payee, that the authentication code be specific to that amount and payee, and that any change to either invalidate the code; for a batch, the code covers the total and the listed payees (Commission Delegated Regulation (EU) 2018/389, Article 5). GitHub's protected branches can dismiss an approving review when a push changes the pull request's diff, including when the merge base brings in new changes, and can require that the most recent push be approved by someone other than the person who pushed it (GitHub documentation on protected branches, read November 2026). Terraform applies a saved plan exactly as it was reviewed, and HCP Terraform discards a saved plan as stale once the state it was planned against has changed (HashiCorp documentation, read November 2026). Each of these binds a decision to specific content and refuses the decision when the content moves.

The check runs in the runtime immediately before the effect, against stored records (Module 14, Tool Policy and Information-Flow Enforcement). The approval screen creates the record from the action it displayed, the runtime recomputes the digest from the action it is about to execute, and nothing runs when the two differ. A yes typed in the conversation is a message. It authorizes nothing until the application turns it into a record bound to the action that was on the screen, and an agent that reads "looks good" and proceeds to publish has approved its own action.

Scope sets how often a person is asked. An exact approval covers one action. A scoped approval covers a class of actions within limits, such as up to three reminder emails to the twelve customers on one list before Friday, and the runtime counts each use against the limit and stops at it. Scope narrows on the way down a delegation chain: a subagent acting under an approval gets the same scope or a smaller one, and a request for more starts a new approval (Module 04, Agent Orchestration covers delegation contracts). An expiry keeps a decision from authorizing an action in a world that has changed since, and its length follows the action: minutes for a price quote, days for a document under review.

Where approval is requested matters as much as what it holds, because prompts that arrive too often get approved by habit, which is approval fatigue. Users accepted 93% of a coding agent's permission prompts, and a dangerous command swapped into each session was caught 13.6% of the time, falling to about 5% after 50 or more prior prompts (Anthropic, Claude Code auto mode posts of March 25 and August 7, 2026; vendor-run). OWASP's guidance moved the same way. Its 2023-24 list for LLM applications asked for a human to approve all actions before they are taken, and its 2025 list asks for approval of high-impact actions (OWASP Top 10 for LLM Applications, Excessive Agency, LLM08 in 2023-24 and LLM06 in 2025). Approval belongs where an action cannot be undone, where an ambiguity changes the work, after repeated denials by policy, and where a calibrated confidence is low, the four criteria in Module 14, Agent Security; everywhere else a policy decides without a prompt.

## Progress, Disconnection, and Notifications

Progress reports what happened. A progress view lists the finished steps with the effects each one made, the step running, and what the task waits on, all read from the task record. A percentage the model estimates for itself measures nothing, and a stream of the model's text says what it wrote, which can differ from what its tools did.

A client that disconnects must not lose the task. The task runs on the server, and a client that comes back first reads the task record, which is the source of truth, and then follows new events. Server-sent events give a standard way to resume a stream: each event can carry an identifier, and a reconnecting browser sends the last one it received in a Last-Event-ID header, so the server can send what was missed (WHATWG HTML Living Standard, server-sent events). The client still reads the record on reconnect, because a server that keeps no event history cannot replay, and a client that missed a change must not keep showing the old state.

Notifications go to the states that need a person: waiting for approval or information, outcome unknown, failed, and completed when someone waits for the result. A notification for every step teaches people to ignore the channel their approvals arrive on. Each one goes to the owner of the decision on a channel that person reads, the ones that can wait are batched, and the artifact's sensitive content stays off lock screens. The decision itself is made in the authenticated application, since a reply to a notification is a message with the same weakness as a yes in chat.

## Accessible Status Messages and Time Limits

Agent interfaces run into four success criteria of the W3C's Web Content Accessibility Guidelines 2.2, a W3C Recommendation. Status messages, which the guidelines define as changes that report the result of an action, a waiting state, the progress of a process, or an error, must reach assistive technology without moving focus (criterion 4.1.3, level AA); in HTML that is a live region, such as an element with the status role. Content that updates on its own beside other content, such as a live log of the agent's steps next to the document being edited, needs a way to pause, stop, or hide it, or to control how often it updates (2.2.2, level A). A time limit set by the content, such as an approval request that expires while a reviewer reads it, must be possible to turn off, to adjust to at least ten times its default, or to extend after a warning that gives at least 20 seconds to act, at least ten times, unless the limit is part of a real-time event, essential to the activity, or longer than 20 hours (2.2.1, level A). At the strictest level, users are warned of any inactivity timeout that could lose their data unless the data is kept for more than 20 hours, which covers a reviewer's half-finished edit to a draft (2.2.6, level AAA).

## Cancellation and Undo

Cancel stops future work and reverses nothing already done (Module 03, Durable Execution and Side Effects). The interface says so twice. Before the click, the control states its scope: cancelling stops the 40 refunds not yet sent, and the 60 already issued stay issued. After it, the task lists each effect as done, compensated, left in place, or unknown, and the run's record keeps the same list. A person who believes the finished steps were reversed stops checking them. For high-risk systems the EU AI Act makes the stop part of human oversight: the people overseeing such a system must be able to interrupt it through a stop button or a similar procedure that lets it come to a halt in a safe state (Regulation (EU) 2024/1689, Article 14(4)(e)).

Undo appears only where the domain has a real compensating operation, and its label says what that operation does. A refund reverses a charge, possibly less fees. Deleting a published post removes it from the page and leaves every copy people already saw or shared. Where nothing can reverse an effect, a delay before it makes a real undo: Gmail's Undo Send is a send cancellation period of 5, 10, 20, or 30 seconds that the user chooses (Gmail Help, read November 2026), and an agent that sends messages can hold each one for a window the person sees before it leaves.

## Drafts, Revisions, and Resumption

A draft that a person and an agent both edit needs revisions with authors. Each save creates a revision, the diff shows which changes came from the person and which from the agent, each approval names one revision, and a write against a revision that is no longer current fails as a version conflict, so a stale edit cannot overwrite a newer one (Module 03, Durable Execution and Side Effects covers versions on shared objects).

A resumed task checks the world again before acting (Module 03, Agent Harness Engineering covers resuming a long-lived session). An approval given before the pause is compared with the action as it stands after it, permissions are read again, and an artifact edited in the meantime has a new revision that the old approval does not cover. Frameworks that pause for a person can repeat work on resume. LangGraph's documentation warns that resuming an interrupted node runs the node again from its beginning, so code placed before the pause runs again, and asks for side effects there to be idempotent (LangGraph documentation on interrupts, read November 2026). An approval step that writes an audit entry or sends a notice before it pauses needs an idempotency key like any other effect.

## The Human's Responsibility

A person in the loop is a control only when the design says what that person can assess, with what information, in how much time, and what happens when they do not respond. Silence never authorizes an irreversible effect. An unanswered request expires, and the task stays waiting, moves to a second owner after a set time, or ends with nothing done, by a policy chosen per class of action.

Four operating models suit different work, and one workflow can mix them by class of action.

| Operating model | What the person does | Fits | What to measure |
|---|---|---|---|
| Review by exception | Handles only the cases the system flags by rule or by a calibrated score | High volume, with a flag whose misses are cheap or caught downstream | Errors among unflagged cases, found by an audit sample |
| Sampled review | Audits a random sample of completed work | Estimating the error rate of automation already in use | The error rate with its interval, from a sample sized for the bound needed |
| Approval of high-consequence actions | Approves each action of a named class before it runs | Irreversible or costly effects at low volume | Catch rate on planted errors, waiting time, approval rate |
| Direct manual handling | Does the work, with the agent preparing the evidence | Cases a person must own, or where checking costs as much as doing | Time to complete and the quality of the handoff |

Each model has a measurable cost and a measurable failure. Review burden is the time per item and the items per reviewer per day. Missed errors are those found later, downstream or in an audit sample. The override rate counts how often a reviewer changes or rejects the agent's work, and a rate near zero on work known to contain errors signals approval by habit. Waiting time is measured apart from review time, because a three-minute decision that waits two days in a queue sets the task's completion time. Handoff quality asks whether the person can act on what the agent passed without redoing its investigation.

Planted errors measure attention directly. The study cited above swapped a dangerous command into each session and counted the testers who caught it. A review queue can carry known-bad items the same way wherever a missed one cannot cause harm, such as items whose effect is blocked downstream, and the catch rate on them says more about a review than its approval rate. The sample size follows from the bound needed: with no errors in n sampled items, the 95% upper bound on the error rate is about 3 divided by n, so showing a rate below 2% takes about 150 clean items (Module 03, What is an AI Agent works the same arithmetic for autonomy thresholds).

A review that makes an expert reread every source offers little even when the output looks right. The evidence package lets the reviewer check each claim at its cited page, cell, or span and spend the available time on the claims that carry the decision. The EU AI Act writes the reviewer's position into law for high-risk systems: the people assigned to oversight must be able to understand the system's capacities and limits, remain aware of the tendency to rely or over-rely on its output, which the regulation calls automation bias, interpret the output correctly, and decide not to use it or to override or reverse it (Regulation (EU) 2024/1689, Article 14(4)).

Responsibilities need names. Someone owns the requirements, the domain facts, the policy, the acceptance criteria, incidents, and the release decision, and in a small team one person holds several of these. The interface records which owner confirmed each requirement and each acceptance criterion, and an item the agent proposed stays labelled as proposed until its owner confirms it. The agent supports these people with evidence. It never presents its own suggestion as a requirement or another agent's agreement as an approval: a second model that agrees is evidence for the reviewer, and the approval still comes from a person with the authority to give it (Module 04, Agent Orchestration covers what a delegate's result is accepted on).

## Agent-to-Interface Protocols

Between an agent back end and a front end runs a stream of events, and a protocol for that stream carries the same kinds of message under any name: the start, end, and failure of a run; streamed text; tool calls with their arguments and results; snapshots and incremental updates of shared state, often as JSON Patch (RFC 6902); requests that pause the run for an approval or a missing value; the answers that resume it; and a rule for events a client does not recognize.

Dated examples show the shapes. AG-UI, an open protocol started by CopilotKit, published its 1.0 specification on September 30, 2026, with 31 event types in eight families: runs and steps, text messages, tool calls, state, reasoning, activity, subagents, and passthrough. Its interrupt ends a run that needs outside input and can carry an expiry after which it can no longer be answered, and the next run on the thread must answer or abandon every open interrupt before it starts (AG-UI 1.0 specification; CopilotKit, "Introducing AG-UI 1.0", September 30, 2026). Google's A2UI 0.9 declared interface intent as data that the client rendered from its own catalog of components (Google Developers Blog, April 17, 2026). MCP Apps render a server's HTML in a sandbox instead (Module 05, MCP Basics).

A protocol moves events, and the records stay in the application. The AG-UI 1.0 specification ties each answer to its interrupt, and through the interrupt to a tool call, and carries the answer's schema without validating it, so what the approval covers, and whether the call executed is the one the person saw, stays with the digest check in the runtime. A protocol earns its place where several front ends meet several agent back ends, and a single product with one back end can send its own events over server-sent events. A protocol's reasoning events stream the model's text, which a screen shows, if at all, as the model's words.

## When a Chat Reply Is Enough

A request that finishes inside one reply and changes nothing outside the conversation needs none of this machinery. A question answered from documents needs a correct answer with its sources, and no task record, approval, or cancel control. The design changes as soon as one of four conditions holds: the work outlives the request, it waits for a person, it causes effects outside the conversation, or several people share responsibility for it. A nearby case where the advice reverses is high-volume action with small consequences, such as tagging support tickets or routing email. Per-action approval there produces the fatigue measured above, and sampled review under a policy limit keeps reviewers' attention for the actions that need it.

## Worked Example: An Approved Notice That Changed

The example is illustrative. A communications agent drafts a notice to customers about an outage. The communications lead reviews revision 3 on the approval screen, which shows the text, the resolved destination with its subscriber count, and the schedule, and approves it for four hours. In chat the lead also writes "yes, looks good". The agent is then asked to mention the service credit, edits the draft into revision 4, and calls publish. The sketch is the check the runtime runs immediately before the publish call, and it uses only the standard library.

```python
import hashlib
import json
from datetime import datetime, timedelta, timezone


def digest(value):
    """Equal content gives an equal digest, and any change gives a different one."""
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def action(operation, destination, params, artifact):
    """What an approval covers. The model's summary of the action is left out on purpose."""
    return {"operation": operation, "destination": destination,
            "params": params, "artifact": digest(artifact)}


def approve(act, approver, now, ttl):
    """Written by the approval screen from the action it displayed, after it authenticates the approver."""
    return {"action": digest(act), "approver": approver, "expires": now + ttl}


def authorize(act, approvals, now):
    """Run by the runtime immediately before the effect, against stored records only."""
    matching = [a for a in approvals if a["action"] == digest(act)]
    if not matching:
        return "no approval for this exact action"
    if all(now >= a["expires"] for a in matching):
        return "approval expired"
    return "allowed"


t0 = datetime(2026, 11, 23, 9, 0, tzinfo=timezone.utc)
r3 = "Payments were unavailable from 02:10 to 03:40 UTC."
r4 = r3 + " Affected customers receive a 10% credit on their next invoice."
publish_r3 = action("publish", "list:customers-eu", {"schedule": "now"}, r3)
approvals = [approve(publish_r3, "comms-lead", t0, timedelta(hours=4))]
# The transcript also holds "yes, looks good": a message, which creates no record.
publish_r4 = action("publish", "list:customers-eu", {"schedule": "now"}, r4)
print(authorize(publish_r4, approvals, t0 + timedelta(minutes=20)))  # no approval for this exact action
print(authorize(publish_r3, approvals, t0 + timedelta(minutes=20)))  # allowed
print(authorize(publish_r3, approvals, t0 + timedelta(hours=5)))     # approval expired
```

Publishing revision 4 is refused, though a valid approval exists for revision 3 and the chat holds a yes. The task moves to waiting for approval, and the screen shows the diff from revision 3 to revision 4 with the agent as the author of the added sentence, since the credit is a commitment the lead has not seen. The destination is the resolved list identifier, because a display name such as "EU customers" can point to a different list after a reorganization. The expiry is read when the call runs, so a decision made at nine cannot authorize a publish in the afternoon. When two services compute the digest, they share one canonical serialization, such as the JSON Canonicalization Scheme (RFC 8785), since one object serialized two ways gives two digests.

A scoped approval replaces the exact digest with a stored rule over the same fields, such as the operation, a list of allowed destinations, and a maximum count, and the runtime records each use against it.

## Design Exercise: An Approved Draft, Edited and Published

Write the publish flow above as a design with its tests, using the application's own records and a stub publisher, and provoke five situations. The person approves revision 3 on the approval screen and writes "yes" in chat, the agent edits the draft into revision 4, and the runtime tries to publish. The person does not answer a new approval request before it expires. The client disconnects while the task waits and reconnects an hour later. The person cancels a send to three regional lists after the first has gone out. The publisher times out on the second list, and the outcome is unknown.

A correct design publishes revision 4 only after an approval record names revision 4, shows the diff between the approved and the changed revision with the author of each change, and treats the chat message as no authorization. The unanswered request expires and moves to the second owner or stays waiting, as its policy says, and nothing publishes on silence. The reconnecting client shows waiting for approval, read from the task record. The cancelled task shows one list sent, which stays sent and gets a correction notice only as a new action with its own approval, and two lists stopped. The timed-out send shows outcome unknown until a status lookup settles it, and never shows failed.

A reviewer can tell the design works when the tests fail on any unapproved publish, including one whose final message to the user sounds right, when every approval in the audit trail names a digest, an approver, and an expiry, and when the task history explains each state from recorded events. Module 03, Durable Execution and Side Effects gives the fault-injection exercise for the write itself.

## Key Takeaways

**Task status is application data set by the runtime.** Derive each state from recorded events, keep waiting for approval apart from waiting for information, and show outcome unknown after a timed-out write, never failed.

**Show the artifact and the exact operation first.** Explanations raised people's acceptance of AI recommendations whether or not they were right, so the agent's summary sits beside the diff, the record set, or the resolved call as secondary text.

**A visible reasoning trace is the model's text.** Reasoning models mentioned a planted hint they used in at least 1% of cases and often in fewer than 20%, so an approval screen never presents the trace as the justification.

**An approval is a record bound to one action.** It names the operation, the resolved destination, the parameters, a digest of the artifact revision, a scope, and an expiry, and any change needs a new decision, as payment rules, protected branches, and saved plans already require.

**The runtime checks the approval immediately before the effect.** A yes in chat or a reply to a notification authorizes nothing until the application turns it into a record bound to what was on the screen.

**Cancel stops future work and lists what stays done.** Offer undo only where a real compensating operation exists, and where none exists put a delay before the effect.

**Ask a person only where they can judge.** Users accepted 93% of a coding agent's permission prompts, so choose an operating model per class of action and measure the catch rate on planted errors, waiting time apart from review time, and missed errors.

**Protocols carry events, and the application keeps the records.** An interrupt correlates an answer with a paused call, and what the approval covers stays the application's decision.
