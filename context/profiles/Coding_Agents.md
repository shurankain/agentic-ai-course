# Coding agents

Load this profile when a project builds, configures, or evaluates an agent that reads and changes code. The agent that writes the code is separate from the product it delivers, which may need no agent at all.

Cards:

- [A timeout after a write is an unknown outcome](../cards/Timeout_After_a_Write_Is_an_Unknown_Outcome.md), for commits, merges, deployments, and ticket updates
- [An open investigation can earn an adaptive agent](../cards/Open_Investigation_Can_Earn_an_Adaptive_Agent.md), for debugging whose next step depends on what was found
- [A behavioral signal is a hypothesis about quality](../cards/Behavioral_Signal_Is_a_Hypothesis_About_Quality.md), when accepted suggestions or moving on serve as labels

Lesson sections:

- [Module 03, Code Generation Agents: Coding Agent Architecture](../../03_AI_Agents_Core/07_Code_Generation_Agents.md#coding-agent-architecture) and [Integration into the Development Workflow](../../03_AI_Agents_Core/07_Code_Generation_Agents.md#integration-into-the-development-workflow)
- [Module 03, Code Generation Agents: The Acceptance Workflow](../../03_AI_Agents_Core/07_Code_Generation_Agents.md#the-acceptance-workflow), before reporting a change as done
- [Module 03, Code Generation Agents: AI Coding Agent Supply Chain Security](../../03_AI_Agents_Core/07_Code_Generation_Agents.md#ai-coding-agent-supply-chain-security)
- [Module 03, Agent Architectures: Agent Loop Essentials](../../03_AI_Agents_Core/02_Agent_Architectures.md#agent-loop-essentials)
- [Module 03, Agent Harness Engineering: Repository Instructions and Documentation as Context](../../03_AI_Agents_Core/11_Agent_Harness_Engineering.md#repository-instructions-and-documentation-as-context) and [Long-Running Work](../../03_AI_Agents_Core/11_Agent_Harness_Engineering.md#long-running-work-handoffs-resets-and-evaluators), for instruction files, documentation tools, and multi-session builds
- [Module 02, Context Engineering: Four Context Engineering Strategies](../../02_Prompt_Engineering/05_Context_Engineering.md#four-context-engineering-strategies)
- [Module 04, Multi-Agent System Patterns: Writing a Subagent Brief](../../04_Multi_Agent_Systems/02_MAS_Patterns.md#writing-a-subagent-brief), before splitting coupled code changes across subagents
- [Module 11, Evaluating Context Interventions: When an Intervention Earns a Default Place](../../11_Evaluation_Testing/08_Evaluating_Context_Interventions.md#when-an-intervention-earns-a-default-place) and [Designing the Comparison](../../11_Evaluation_Testing/08_Evaluating_Context_Interventions.md#designing-the-comparison-conditions-and-contrasts), before adding an instruction file, a skill, or a memory store to the agent's context
- [Module 11, Continuous Evaluation: Agent Eval Suites](../../11_Evaluation_Testing/04_Continuous_Evaluation.md#agent-eval-suites-tasks-trials-graders-and-outcomes), [Grading Four Things Separately](../../11_Evaluation_Testing/04_Continuous_Evaluation.md#grading-four-things-separately), and [Fault Injection for Agents](../../11_Evaluation_Testing/04_Continuous_Evaluation.md#fault-injection-for-agents), when building the agent's own eval suite
- [Module 11, Evaluation Integrity: Agents That Game Their Tests](../../11_Evaluation_Testing/06_Evaluation_Integrity.md#agents-that-game-their-tests) and [A Checklist Before Trusting a Score](../../11_Evaluation_Testing/06_Evaluation_Integrity.md#a-checklist-before-trusting-a-score), before trusting a pass rate the agent could have gamed
- [Module 11, Metrics and Benchmarks: Reading a Benchmark Result](../../11_Evaluation_Testing/01_Metrics_and_Benchmarks.md#reading-a-benchmark-result) and [The SWE-bench Record](../../11_Evaluation_Testing/01_Metrics_and_Benchmarks.md#the-swe-bench-record)
- [Module 14, Agent Security: Least Privilege and Tool Permissions](../../14_Security_Safety/03_Agent_Security.md#least-privilege-and-tool-permissions) and [Sandboxing Code Execution](../../14_Security_Safety/03_Agent_Security.md#sandboxing-code-execution)
- [Module 14, Tool Policy and Information-Flow Enforcement: Isolation for Code Execution](../../14_Security_Safety/06_Tool_Policy_Enforcement.md#isolation-for-code-execution-what-a-passing-test-proves) and [Testing Utility and Attack Together](../../14_Security_Safety/06_Tool_Policy_Enforcement.md#testing-utility-and-attack-together), for sandbox claims and injection tests through repository content
- [Module 18, Measuring AI Impact: What the Studies Measured](../../18_AI_Governance/08_Measuring_AI_Impact.md#what-the-studies-measured) and [Designs That Can Show Cause](../../18_AI_Governance/08_Measuring_AI_Impact.md#designs-that-can-show-cause), for what productivity studies did and did not measure and how to measure a coding agent's effect

Leave the GPU, distributed-training, and governance modules unloaded unless the agent's task is in those areas.
