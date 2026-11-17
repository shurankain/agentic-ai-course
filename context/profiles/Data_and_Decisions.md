# Data and decisions

Load this profile when a project asks for a prediction, a forecast, the effect of an action, a plan under constraints, or a figure from business data. In this work the language model often has a small role or none, and the first decision is the formulation.

Cards:

- [Risk is not intervention benefit](../cards/Risk_Is_Not_Intervention_Benefit.md), for targeting an offer, a call, or a treatment
- [Examples are not exhaustive coverage](../cards/Examples_Are_Not_Exhaustive_Coverage.md), for totals, complete lists, and claims of absence
- [A behavioral signal is a hypothesis about quality](../cards/Behavioral_Signal_Is_a_Hypothesis_About_Quality.md), for labels built from clicks, ratings, or silence
- [A solver status is a claim about the search](../cards/Solver_Status_Is_a_Claim_About_the_Search.md), for rosters, routes, and allocations
- [An open investigation can earn an adaptive agent](../cards/Open_Investigation_Can_Earn_an_Adaptive_Agent.md), for analysis whose next source depends on the last finding

Lesson sections, in the order a design usually needs them:

- [Module 03, Problem Framing and Baselines: Write the Problem Statement Before the Architecture](../../03_AI_Agents_Core/00_Problem_Framing_and_Baselines.md#write-the-problem-statement-before-the-architecture)
- [Module 03, Problem Framing and Baselines: A Decision Procedure for Choosing the Formulation](../../03_AI_Agents_Core/00_Problem_Framing_and_Baselines.md#a-decision-procedure-for-choosing-the-formulation)
- [Module 03, Problem Framing and Baselines: Prediction](../../03_AI_Agents_Core/00_Problem_Framing_and_Baselines.md#prediction-events-series-and-tables), for forecasters, series, and tables
- [Module 03, Problem Framing and Baselines: Optimization](../../03_AI_Agents_Core/00_Problem_Framing_and_Baselines.md#optimization-the-model-formulates-and-the-solver-solves)
- [Module 03, Planning: Solver-Assisted Planning](../../03_AI_Agents_Core/04_Planning.md#solver-assisted-planning), for schedules, migrations, and allocations with hard constraints and preferences
- [Module 03, Problem Framing and Baselines: Causal Questions](../../03_AI_Agents_Core/00_Problem_Framing_and_Baselines.md#causal-questions-identification-before-estimation)
- [Module 03, Problem Framing and Baselines: Data Work](../../03_AI_Agents_Core/00_Problem_Framing_and_Baselines.md#data-work-governed-figures-and-judgments-over-many-records), for semantic layers, per-record pipelines, and what a total or a claim of absence must account for
- [Module 06, Structured Data and Semantic Layers: Model the Data First](../../06_RAG/08_Structured_Data_and_Semantic_Layers.md#model-the-data-first), [From Intent to a Governed Computation](../../06_RAG/08_Structured_Data_and_Semantic_Layers.md#from-intent-to-a-governed-computation), and [When the Model Writes SQL](../../06_RAG/08_Structured_Data_and_Semantic_Layers.md#when-the-model-writes-sql-layers-of-control), for figures from business data and the controls on SQL a model writes
- [Module 08, Semantic Pipelines: Cascades With Guarantees](../../08_Structured_Outputs/04_Semantic_Pipelines.md#cascades-with-guarantees) and [Evaluating a Semantic Pipeline](../../08_Structured_Outputs/04_Semantic_Pipelines.md#evaluating-a-semantic-pipeline), for one judgment over many records
- [Module 06, Knowledge Ingestion and Lifecycle: Question Contracts](../../06_RAG/07_Knowledge_Ingestion_and_Lifecycle.md#question-contracts-finding-evidence-does-not-prove-completeness), when the records are documents and some may fail to parse
- [Module 11, Data Validity and Uncertainty: Write the Data Contract Before the Recipe](../../11_Evaluation_Testing/07_Data_Validity_and_Uncertainty.md#write-the-data-contract-before-the-recipe)
- [Module 11, Data Validity and Uncertainty: Leakage and Splits](../../11_Evaluation_Testing/07_Data_Validity_and_Uncertainty.md#leakage-and-splits)
- [Module 11, Data Validity and Uncertainty: Selective Labels](../../11_Evaluation_Testing/07_Data_Validity_and_Uncertainty.md#selective-labels-when-a-decision-decides-what-is-observed)
- [Module 11, Data Validity and Uncertainty: Uncertainty Should Change the Action](../../11_Evaluation_Testing/07_Data_Validity_and_Uncertainty.md#uncertainty-should-change-the-action), for calibration, thresholds, and deferral

Leave the agent, framework, and serving modules unloaded unless the formulation calls for an agent or a service.
