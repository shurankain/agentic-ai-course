# Application integration

Load this profile when a project adds model calls, structured outputs, or tools to an existing application or service. The existing domain code keeps its ownership and boundaries, and the model's part is usually smaller than the first design gives it.

Cards:

- [A timeout after a write is an unknown outcome](../cards/Timeout_After_a_Write_Is_an_Unknown_Outcome.md), for any tool or call that changes external state
- [A behavioral signal is a hypothesis about quality](../cards/Behavioral_Signal_Is_a_Hypothesis_About_Quality.md), when user feedback will rate or train the feature
- [Examples are not exhaustive coverage](../cards/Examples_Are_Not_Exhaustive_Coverage.md), when the feature answers "all", "every", or "none"

Lesson sections:

- [Module 03, Problem Framing and Baselines: Baselines for Common Requests](../../03_AI_Agents_Core/00_Problem_Framing_and_Baselines.md#baselines-for-common-requests)
- [Module 01, Integration Patterns: Rate Limiting and Retry](../../01_LLM_Fundamentals/06_Integration_Patterns.md#rate-limiting-and-retry) and [Error Handling](../../01_LLM_Fundamentals/06_Integration_Patterns.md#error-handling)
- [Module 07, Python Engineering for AI Systems: Asynchronous Execution](../../07_Frameworks/06_Python_Engineering_for_AI_Systems.md#asynchronous-execution-structured-concurrency-cancellation-and-deadlines), [Testing Without Model Calls](../../07_Frameworks/06_Python_Engineering_for_AI_Systems.md#testing-without-model-calls), and [Operations: One Retry Layer](../../07_Frameworks/06_Python_Engineering_for_AI_Systems.md#operations-one-retry-layer-budgets-and-recovery), for a Python service or worker that calls models
- [Module 08, Structured Output Techniques: Levels of Structured Output Guarantees](../../08_Structured_Outputs/01_Structured_Output_Techniques.md#levels-of-structured-output-guarantees)
- [Module 08, Validation and Error Handling: Validation Levels](../../08_Structured_Outputs/03_Validation_and_Error_Handling.md#validation-levels), since a valid schema is not a correct value
- [Module 03, Tool Use: Anatomy of a Tool](../../03_AI_Agents_Core/03_Tool_Use.md#anatomy-of-a-tool) and [Execution and Error Handling](../../03_AI_Agents_Core/03_Tool_Use.md#execution-and-error-handling)
- [Module 03, Agent Harness Engineering: Tools as Contracts](../../03_AI_Agents_Core/11_Agent_Harness_Engineering.md#tools-as-contracts) and [Completion Evidence](../../03_AI_Agents_Core/11_Agent_Harness_Engineering.md#completion-evidence), for effect classes, typed errors, and what counts as done
- [Module 03, Durable Execution and Side Effects: Idempotency Keys, Status Lookups, and Reconciliation](../../03_AI_Agents_Core/12_Durable_Execution_and_Side_Effects.md#idempotency-keys-status-lookups-and-reconciliation) and [The Transactional Outbox and Inbox](../../03_AI_Agents_Core/12_Durable_Execution_and_Side_Effects.md#the-transactional-outbox-and-inbox), for writes that must survive retries and crashes
- [Module 14, Tool Policy and Information-Flow Enforcement: Enforcement Immediately Before the Action](../../14_Security_Safety/06_Tool_Policy_Enforcement.md#enforcement-immediately-before-the-action) and [Information Flow](../../14_Security_Safety/06_Tool_Policy_Enforcement.md#information-flow-a-permitted-tool-a-forbidden-flow), when the feature reads untrusted content and can also act or send
- [Module 14, Prompt Injection: Indirect Injection](../../14_Security_Safety/01_Prompt_Injection.md#indirect-injection-the-hidden-threat) and [Multi-Layered Defense](../../14_Security_Safety/01_Prompt_Injection.md#multi-layered-defense)
- [Module 12, Tracing and Logging: What to Include in a Trace](../../12_Observability/01_Tracing_and_Logging.md#what-to-include-in-a-trace)
- [Module 13, Deployment Strategies: Releasing a Change](../../13_Deployment/01_Deployment_Strategies.md#releasing-a-change)

Leave the training, GPU, and research modules unloaded for integration work.
