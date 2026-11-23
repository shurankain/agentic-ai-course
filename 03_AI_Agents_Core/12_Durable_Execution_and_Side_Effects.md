# Durable Execution and Side Effects: Retries, Unknown Outcomes, and Recovery

An agent that only reads can be rerun from the start after any failure. An agent that writes to the world, by refunding a payment, sending a message, creating a ticket, or deploying a change, cannot, because a second run can repeat an effect the first run already made. Recovery for such an agent rests on one fact: after a timeout, a dropped connection, or a crash, the runtime often does not know whether the effect happened.

The decision here is how a system that changes external state recovers from failure without duplicating or losing effects. The simplest credible baseline is a single process that gives each effect a stable identity, sends it with an idempotency key the receiving service honors, and looks up the effect's state before any retry. A durable execution engine, an outbox, or a saga earns its place when runs outlive a process or a deployment, when several systems must stay consistent, or when the receiving service offers no deduplication. Read-only calls and pure computation need none of this beyond a retry with backoff.

## The Unknown Outcome: A Refund in Four Steps

Take a support agent that issues refunds. First, the application records the action before it calls anything: the action's identity, such as the refund step of ticket 812, the normalized parameters, the user who asked, and the policy decision that allowed it. Second, the payment service accepts the refund and commits it. Third, the network fails before the response arrives. Fourth, the agent's worker restarts, reads its journal, and finds a call with no result.

The tempting reading is that the refund failed and should be retried. The correct reading is an unknown outcome: the call may have committed, failed, or still be running on the remote side. A timeout establishes nothing about failure. A retry under a new operation identity, with a new idempotency key or none, can pay the customer twice, and a failure reported to the user can be false while the money has already moved. The runtime has three honest moves. It can ask the payment service for the refund's state by its identity, repeat the request with the same idempotency key so the service returns the first result, or record the refund as unresolved and route it to reconciliation.

## Idempotency Keys, Status Lookups, and Reconciliation

Four tools turn an unknown outcome back into a known one, and a design uses the ones the downstream system supports:

- **A stable idempotency key.** It is derived from the operation's identity, such as the task and step that issued it, or generated once and persisted before the first attempt, and never generated per attempt. Temporal's documentation, for example, builds the key from the Workflow Run ID and the Activity ID, which stay the same across retries and differ between runs. The key works only where the receiving service enforces it, by storing the first result under the key and returning it to repeats, usually for a limited window.
- **Provider-side deduplication.** Some services deduplicate on a business identifier, such as a client reference stored with the record, which also outlives the key's window.
- **A status lookup.** A query by the operation's identity or reference that says whether the effect exists, run before any retry of a write whose outcome is unknown.
- **Reconciliation.** A periodic job that compares the journal of intended effects with the downstream system's authoritative records, settles each unresolved entry, and reports the ones it cannot settle.

An explicit unresolved state completes the set. A step whose outcome stays unknown after a lookup is recorded as unresolved, with what is known about it, and the run either waits, continues with work that does not depend on it, or hands it to a person. It is never reported as failed or as done.

Where the downstream system offers neither idempotency nor a reliable status query, no runtime technique makes the effect safe to retry. The options left are restricted automation, such as an agent that drafts the action for a person to perform, or manual reconciliation after each failure. No general exactly-once guarantee for external effects exists, and a design that claims one deserves a test that kills the worker at the worst moment.

## Journals and Checkpoints: What Was Recorded Before and After a Call

Recovery depends on what was written durably on each side of a call. A journal entry written before the call records the intent: the operation's identity, its parameters, and its key. An entry written after the call records the result. A crash between the two leaves an intent without a result, which is the unknown outcome, and the resume reconciles it before it goes on. A crash before the intent entry leaves nothing, and the step runs as new. A crash after the result entry leaves a completed step that the resume skips.

A checkpoint of the agent's state draws the same boundary more coarsely. A run checkpointed after each completed step resumes at the step in flight, so that step runs again and has to be idempotent. One agent framework's documentation states the consequences (LangChain, LangGraph documentation, "Durable execution" and "Functional API", read in November 2026; official documentation). On resume, completed task results are restored from the checkpoint, and a task that started but did not finish may run again, so writes inside it use idempotency keys or check for existing results. When no durable business identity exists, a generated key is persisted in its own step before the side effect, which needs the synchronous durability setting so that the checkpoint holding the key survives a crash. The framework's three settings show the trade: persisting only when the run exits is fastest and recovers nothing mid-run, persisting asynchronously can lose the last checkpoint in a crash, and persisting synchronously before each step costs latency and loses nothing that was recorded.

## At-Least-Once Delivery and the Business Effect

Queues and durable engines deliver work at least once. A message is redelivered when its consumer crashes before acknowledging it, and a step is retried when its worker crashes before reporting. Temporal's documentation describes the case for its Activities: a Worker can complete an Activity and crash before reporting the result, and the Activity runs again although it completed (Temporal Technologies, Temporal documentation, "Activity Definition" and the error-handling best practices, read in November 2026; official documentation).

A repeated request is normal under this model, and a repeated business effect is a defect. The consumer separates the two by recording the identities of the messages and operations it has processed, which is an inbox, and by passing the operation's identity downstream as the idempotency key. A refund delivered twice to the worker then reaches the payment service twice under one key, and the customer is paid once.

## The Transactional Outbox and Inbox

When a service must update its own database and tell another system about it, two separate writes can disagree: the database commit succeeds and the message is lost, or the message goes out and the commit rolls back. The transactional outbox writes the outgoing message into a table in the same database transaction as the business change, and a separate relay publishes messages from the table and marks them sent. A crash leaves both writes or neither, and the relay may publish a message twice, which the receiver's inbox absorbs.

The guarantee is local to the boundaries the pattern coordinates, the service's own database and its message relay. An outbox does not make an arbitrary external API exactly-once. When the relay calls a payment service, that call is still an at-least-once delivery that needs the service's idempotency key and a status lookup. An agent that writes to an external system through an outbox has moved the unknown outcome from its own process to the relay, which handles it the same way.

## Two Agents, One Object: Versions and Concurrency Control

Two agents, or an agent and a person, can act on the same object between one agent's read and its write. A ticket assistant reads a ticket, decides to close it, and writes the close after a customer's new reply has reopened it. A write that carries the version it read, and fails when the stored version differs, turns the race into a conflict the runtime can handle: reread, reconsider, then act again or hand over. Locks held across a model call stall other work for seconds at a time, so optimistic version checks suit agents better, with any locks kept to short transactions in trusted code. The typed error for this case is a conflict, distinct from a transient failure, and retrying a conflict without rereading repeats the lost update.

## Compensation, and Effects That Cannot Be Undone

A multi-step action across systems that share no transaction uses compensation: each step is paired with an action that semantically reverses it, and the compensations run in reverse order when a later step fails. This is the saga pattern, and it gives eventual consistency only for the invariants its compensations were designed for. Compensation is a new action with failure modes of its own. A travel agent books a hotel and a non-refundable flight and then fails to take payment. Cancelling the hotel succeeds, cancelling the flight returns only the taxes, and the saga ends with a ticket nobody paid for and a loss that no compensation covers. Other processes can see the partial state while compensations run, and a compensation can itself time out into an unknown outcome.

Some effects cannot be undone at all: a sent message, a published post, a record deleted without a backup, a physical shipment. For those the protection comes before the act, through a preview, an approval bound to the exact artifact, a delay window, or a rule that keeps the action with a person. A design lists its irreversible effects and gives each one such a gate or a recorded reason to accept the risk, and it routes failed compensations to reconciliation and to a person.

## Runs That Outlive a Deployment: Versioning and Cancellation

A run that lasts days meets a deployment of new code. A durable engine that replays a run's history against changed workflow code can take a different branch from the original run, so engines that replay require changes to be versioned, with old runs finishing on the old path or migrating explicitly. Journaled data needs schema versions so that a new worker can read entries an old one wrote. Model and prompt changes count as code changes here, since a resumed run that calls a new model can plan differently from the steps already recorded.

Cancellation stops future work and reverses nothing already done. A cancellation is honored at a safe boundary, between steps and never in the middle of a write, and the record of the cancelled run says which effects happened, which were compensated, and which stay in place. A user who cancels a refund batch halfway keeps the refunds already issued, unless the design runs compensations for them. Module 09, Agent Task Interfaces covers how the interface states this before and after the click, and how it shows an unknown outcome.

## Durable Execution Engines

A durable execution engine applies the journal to the whole program. It records each step's result, such as each model call and each tool call, in an event history. After a crash it replays the history: completed steps return their recorded results without running again, and the step that was in flight runs again under a retry policy. Two rules follow from replay. Code outside the recorded steps must be deterministic, so that replay takes the same path, which rules out reading the clock, generating random values, or calling the network outside a step. And a step that causes a side effect still needs an idempotency key, because the engine guarantees that the step completes at least once and the external service sees every attempt. Temporal's documentation asks for idempotent Activities for exactly this reason.

By 2026 several engines, among them Temporal, Restate, and DBOS, had published integrations with agent SDKs that journal each model and tool call as a step, and Temporal and OpenAI announced theirs on July 30, 2025. Agent frameworks draw two related lines of their own. One separates an engine that resumes a run from a checkpointer that persists the steps a run has settled. The other separates the checkpoints of one run from a store shared across runs, such as long-term memory, which has its own owner and retention. An engine earns its place when runs outlive a process, wait for days on people or other systems, or coordinate many effects, and a short agent call inside one request does not need one. Judge an engine by the faults it handles in fault-injection tests on the team's own workflows, as in the exercise at the end.

## Replay Against a Live Rerun

Two ways of running a recorded agent session again answer different questions. Deterministic replay feeds the recorded model outputs and tool results back into the application code, so it reproduces the application's logic exactly and tests a code change against past runs without calling anything. A live rerun calls the model and the tools again and meets changed data, different model output, and new side effects, so it measures how the system behaves now. Debugging and regression tests of orchestration code use replay, and evaluation of a model or prompt change uses live reruns in a sandbox. Replaying a write must never repeat the business action. In replay the tool layer returns the recorded result, and a live rerun against production systems is a new run with new operation identities and the full set of controls.

## Worked Example: A Refund Agent Across a Crash

The example is illustrative. The sketch below journals each refund before the call and settles it after, with a stable operation identity derived from the ticket and step, a key generated once and stored with the intent, and a lookup by reference before any repeat. It uses only the standard library, and the payment client is assumed to honor idempotency keys and to support a lookup by reference.

```python
import json
import sqlite3
import uuid


class Timeout(Exception):
    pass


class Journal:
    """Intent before the call, result after it; the gap between them is an unknown outcome."""

    def __init__(self, path=":memory:"):
        self.db = sqlite3.connect(path)
        self.db.execute("create table if not exists ops (op_id text primary key,"
                        " key text, params text, state text, result text)")

    def intend(self, op_id, params):
        row = self.db.execute("select key, state, result from ops where op_id = ?",
                              (op_id,)).fetchone()
        if row:
            return row                          # a known operation keeps its key
        key = str(uuid.uuid4())                 # generated once, stored before any call
        with self.db:
            self.db.execute("insert into ops values (?, ?, ?, 'intended', null)",
                            (op_id, key, json.dumps(params)))
        return key, "new", None

    def settle(self, op_id, state, result=None):
        with self.db:
            self.db.execute("update ops set state = ?, result = ? where op_id = ?",
                            (state, json.dumps(result), op_id))


def refund(journal, payments, op_id, order_id, amount):
    key, state, result = journal.intend(op_id, {"order": order_id, "amount": amount})
    if state == "done":
        return json.loads(result)
    if state in ("intended", "unknown"):        # a previous attempt may have committed
        found = payments.find(reference=op_id)
        if found:
            journal.settle(op_id, "done", found)
            return found
    try:
        result = payments.refund(order_id, amount, idempotency_key=key, reference=op_id)
    except Timeout:
        journal.settle(op_id, "unknown")        # unresolved, never "failed"
        return None
    journal.settle(op_id, "done", result)
    return result
```

Suppose the worker dies after the payment service commits the refund for ticket 812 and before the journal records the result. On restart the agent calls `refund` with the same operation identity, `ticket-812/refund`. The journal returns the stored key with the state `intended`, the lookup by reference finds the committed refund, the journal settles it as done, and the customer is paid once. If the provider's lookup lags and finds nothing, the repeat goes out under the same key, and the provider returns the first result. If the call times out again, the entry stays `unknown` for the reconciliation job, and the agent tells the user that the refund is being confirmed.

The contrasting case is a payment service with neither keys nor lookups. There the agent drafts the refund for a person to issue, and the journal records the person's confirmation as the result.

## Design Exercise: Fault Injection Around a Write

Build a small harness around one write, such as the refund above, with a simulated service you control, and inject four kinds of fault. Kill the worker at several points: before the intent is recorded, between the intent and the call, after the remote commit and before the result is recorded, and after it. Drop the acknowledgment after the remote commit. Deliver the same job twice. Revoke the agent's permission, and change the approved artifact, in the middle of a run. After each fault, inspect the authoritative target, meaning the simulated service's records, and the action journal.

The tests fail on any duplicate effect, on any effect that the revoked permission or the changed artifact should have blocked, and on any step reported as failed or done while its outcome is unknown. The test oracle is the target's state and the journal, and a persuasive completion message from the agent counts for nothing. A reviewer can tell the design works when every fault leaves exactly one effect or a recorded unresolved entry, and when the reconciliation job settles every unresolved entry against the target.

## Key Takeaways

1. **A timeout after a write is an unknown outcome.** The effect may have happened, so look it up by its identity, repeat it only under the same key, or record it as unresolved, and never report it as failed.
2. **Give every effect a stable identity before the first attempt.** Derive the idempotency key from the task and step, or persist a generated one first, since a key generated per attempt protects nothing.
3. **Keys work only where the receiver enforces them.** Where a service offers neither deduplication nor a status lookup, restrict automation or reconcile by hand, because no general exactly-once guarantee exists.
4. **Journal the intent before the call and the result after it.** The gap between the two entries is what a resume reconciles, and a checkpointed step in flight runs again.
5. **At-least-once delivery repeats requests, and the design must not repeat effects.** An inbox of processed identities and keys passed downstream turn redelivery into a single effect.
6. **An outbox coordinates only what it spans.** It keeps a service's database and its messages consistent and leaves every external call needing its own key and lookup.
7. **Carry versions on writes to shared objects.** A conflict is a typed error, so reread before acting again, and keep locks out of model calls.
8. **Compensation can fail, and some effects cannot be undone.** Plan for failed compensations, and put a gate before every irreversible effect.
9. **Durable engines replay history and still need idempotent steps.** Code outside steps stays deterministic, workflow and schema changes are versioned, and cancellation stops future work without reversing past work.
10. **Replay reproduces logic, and a live rerun is a new run.** Use replay for orchestration tests and live reruns in a sandbox for model changes, and never repeat a business action in replay.
