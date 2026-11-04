# A timeout after a write is an unknown outcome

**Decision.** What to do when a call that changes external state ends without a clear result: a timeout, a dropped connection, or a crash before the response was recorded.

**Inputs needed.** Whether the operation writes (sends, pays, creates, deletes) or only reads, whether the receiver accepts an idempotency key or offers a status lookup, the operation identity the first attempt used, the cost of a duplicate against the cost of a missed action, and who owns reconciliation.

**Options.** Look up the outcome by the operation's identity and act on what is found. Retry with the same idempotency key where the receiver deduplicates. Record the operation as unknown and hand it to reconciliation. Compensate only after the original effect is confirmed, and only where a compensating action exists.

**Starting experiment.** In a test environment, inject a timeout after the write commits and before the response returns, then check that the system ends with exactly one effect and a recorded outcome.

**Evidence that justifies more machinery.** A durable execution engine, an outbox, or a journal earns its place when workflows span many calls, run for hours, or must survive restarts, and the injected-failure test shows duplicates or lost effects under plain retries.

**Failure modes.** A retry under a new operation identity sends a second refund or a second email. A "failed" message appears for an action that succeeded. A compensating action is treated as a rollback, though it can fail, cost fees, or be impossible. A resumed agent repeats the side effects of its last steps.

**Required checks.** Every write carries an operation identity that survives retries. Unknown is a state of its own in logs, task records, and what the user sees. A resumed run checks external state before it repeats a step.

**Where the advice changes.** For a read-only call, such as a search or a status query, a plain retry with backoff is safe, and it costs only latency and quota.

**Activation.** Load it for retry logic around payments, emails, ticket creation, deployments, or any tool that writes. The contrasting case is retrying a timed-out search. Leave it unloaded for pure computation inside the process, such as parsing a file.

**Sources.** [Module 13, Deployment Strategies: Agent State Persistence and Recovery](../../13_Deployment/01_Deployment_Strategies.md#agent-state-persistence-and-recovery). [Module 19, Production Agent: Idempotency](../../19_Practical_Projects/05_Production_Agent.md#idempotency). [Module 05, MCP Components: Annotations and Metadata](../../05_MCP_Protocol/02_MCP_Components.md#annotations-and-metadata). Claim `idempotent-activities-on-retry`.
