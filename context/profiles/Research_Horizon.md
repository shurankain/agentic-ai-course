# Research horizon

Load this profile when a project considers an option beyond an application that calls a hosted model: local or hybrid execution, inputs beyond text, adapting something other than the prompt, training or planning that needs a simulator or a verifier, or actions that reach physical systems. Each question names the evidence that would justify the option. Without that evidence the simpler design stands, and the question becomes a recorded reason for rejecting the option.

Cards:

- [A solver status is a claim about the search](../cards/Solver_Status_Is_a_Claim_About_the_Search.md), for planning that rests on a solver or a constraint checker
- [A timeout after a write is an unknown outcome](../cards/Timeout_After_a_Write_Is_an_Unknown_Outcome.md), for actions whose effects leave the software

Lesson sections, grouped by question.

Does local or hybrid execution meet the task's quality, privacy, latency, and cost needs? The evidence is the local model's quality on the task's own evaluation set, the privacy or residency requirement in writing, latency at the target percentile on the target hardware, and the full cost with operations.

- [Module 01, LLM Providers and APIs: Local Models](../../01_LLM_Fundamentals/05_LLM_Providers_and_API.md#local-models)
- [Module 03, Resource Optimization: The 70/30 Hybrid Model Strategy](../../03_AI_Agents_Core/10_Resource_Optimization.md#the-7030-hybrid-model-strategy)
- [Module 17, Inference Architecture: How Many Users Fit on One GPU](../../17_Production_Inference/01_Inference_Architecture.md#how-many-users-fit-on-one-gpu)

What changes when the system reasons over documents, images, audio, video, or an environment that changes while it works? The evidence is a measured gain over a text-only pipeline on the task's own artifacts, answers that point back to their source region, and the cost at the resolution the task needs.

- [Module 09, Multimodal Agents: Grounding an Answer in the Original Artifact](../../09_Conversational_AI/04_Multimodal_Agents.md#grounding-an-answer-in-the-original-artifact) and [What an Image Costs](../../09_Conversational_AI/04_Multimodal_Agents.md#what-an-image-costs)
- [Module 03, Computer Use Agents: Capabilities and Limitations](../../03_AI_Agents_Core/06_Computer_Use_Agents.md#capabilities-and-limitations)
- [Module 20, Multimodal Architectures: Research Directions Beyond Understanding and Generation](../../20_Architecture_Research/03_Multimodal_Architectures.md#research-directions-beyond-understanding-and-generation)

Should the model, its memory, its tools, or its environment be adapted? The evidence is a failure class traced to one of them, a change that fixes it on held-out cases, and no regression elsewhere.

- [Module 10, Fine-Tuning Basics: The Adaptation-Target Map in Practice](../../10_Fine_Tuning/01_Fine_Tuning_Basics.md#the-adaptation-target-map-in-practice)

Does a training or planning approach depend on a simulator or a verifier the project does not have? The evidence is a verifier or simulator that exists, can be reset and versioned, has been checked against the real system it stands for, and stays apart from the evaluation tasks.

- [Module 10, RLHF and Its Alternatives: Training Tool-Using Agents with RL](../../10_Fine_Tuning/05_RLHF_Alternatives.md#training-tool-using-agents-with-rl) and [The Model, Tool, and Environment Boundary](../../10_Fine_Tuning/05_RLHF_Alternatives.md#the-model-tool-and-environment-boundary)
- [Module 03, Process Reward Models: Hardening the Environment](../../03_AI_Agents_Core/08_Process_Reward_Models.md#hardening-the-environment)

Which constraints appear when software actions reach physical systems? The evidence is a safety case under the domain's standard, limits enforced by a deterministic controller outside the model, a stop that works without the model's cooperation, and a simulator validated against the hardware.

- [Module 03, Durable Execution and Side Effects: Compensation, and Effects That Cannot Be Undone](../../03_AI_Agents_Core/12_Durable_Execution_and_Side_Effects.md#compensation-and-effects-that-cannot-be-undone)
- [Module 14, Tool Policy and Information-Flow Enforcement: Enforcement Immediately Before the Action](../../14_Security_Safety/06_Tool_Policy_Enforcement.md#enforcement-immediately-before-the-action)
- [Module 18, Regulatory Landscape: High-Risk Categories](../../18_AI_Governance/01_Regulatory_Landscape.md#high-risk-categories)

Leave the prompting, retrieval, and framework modules unloaded unless one of these options is chosen and has to be built.
