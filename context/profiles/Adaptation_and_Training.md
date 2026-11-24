# Adaptation and training

Load this profile when a project weighs fine-tuning against prompting or retrieval, prepares training or preference data, considers reinforcement learning for a tool-using agent, or runs training across GPUs. The first question is which observed failure the adaptation should fix, and a prompt, a retrieval change, or a tool often fixes it for less.

Cards:

- [A behavioral signal is a hypothesis about quality](../cards/Behavioral_Signal_Is_a_Hypothesis_About_Quality.md), before user feedback becomes training data

Lesson sections:

- [Module 10, Fine-Tuning Basics: Choosing an Intervention from the Observed Failure](../../10_Fine_Tuning/01_Fine_Tuning_Basics.md#choosing-an-intervention-from-the-observed-failure), [When Fine-Tuning Is Justified](../../10_Fine_Tuning/01_Fine_Tuning_Basics.md#when-fine-tuning-is-justified), and [When Fine-Tuning Is Not Suitable](../../10_Fine_Tuning/01_Fine_Tuning_Basics.md#when-fine-tuning-is-not-suitable)
- [Module 02, Prompt Optimization: Prompting vs Fine-Tuning](../../02_Prompt_Engineering/04_Prompt_Optimization.md#prompting-vs-fine-tuning)
- [Module 10, Data Preparation: Splitting into Train/Validation/Test](../../10_Fine_Tuning/02_Data_Preparation.md#splitting-into-trainvalidationtest)
- [Module 10, Techniques and Evaluation: LoRA](../../10_Fine_Tuning/03_Techniques_and_Evaluation.md#lora-low-rank-adaptation), [Choosing LoRA Hyperparameters](../../10_Fine_Tuning/03_Techniques_and_Evaluation.md#choosing-lora-hyperparameters), and [Model Quality Evaluation](../../10_Fine_Tuning/03_Techniques_and_Evaluation.md#model-quality-evaluation)
- [Module 10, RLHF Alternatives: Training Tool-Using Agents with RL](../../10_Fine_Tuning/05_RLHF_Alternatives.md#training-tool-using-agents-with-rl), [Trajectories as Training Data](../../10_Fine_Tuning/05_RLHF_Alternatives.md#trajectories-as-training-data), and [The Model, Tool, and Environment Boundary](../../10_Fine_Tuning/05_RLHF_Alternatives.md#the-model-tool-and-environment-boundary)
- [Module 10, Preference Data: Data Quality and Its Impact](../../10_Fine_Tuning/09_Preference_Data.md#data-quality-and-its-impact)
- [Module 10, Synthetic Data: Model Collapse](../../10_Fine_Tuning/07_Synthetic_Data.md#model-collapse-the-danger-of-synthetic-loops)
- [Module 11, Data Validity and Uncertainty: Label Noise](../../11_Evaluation_Testing/07_Data_Validity_and_Uncertainty.md#label-noise-random-flips-cost-data-systematic-errors-move-the-target) and [Behavioral Signals as Proxies for Quality](../../11_Evaluation_Testing/07_Data_Validity_and_Uncertainty.md#behavioral-signals-as-proxies-for-quality)
- [Module 16, Distributed Training Basics: Strategy Selection](../../16_Distributed_Training/01_Distributed_Training_Basics.md#strategy-selection)
- [Module 16, Distributed Training Practice: Checkpointing](../../16_Distributed_Training/05_Distributed_Training_Practice.md#checkpointing) and [Fault Tolerance](../../16_Distributed_Training/05_Distributed_Training_Practice.md#fault-tolerance)

Leave the serving, MCP, and framework modules unloaded unless the trained model is about to be deployed.
