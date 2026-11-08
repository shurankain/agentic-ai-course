# Glossary

Terms the course uses in a specific sense, each with a one-line definition and the lesson section that teaches it. A definition here is a pointer: the lesson holds the argument and the evidence. The list grows as lessons are added.

**Behavioral signal.** A signal inferred from what users do, such as a click, a rating, a follow-up turn, or moving on. It stays a hypothesis about quality and becomes a label only after it is audited against an independent check. [Module 11, Data Validity and Uncertainty: Behavioral Signals as Proxies for Quality](11_Evaluation_Testing/07_Data_Validity_and_Uncertainty.md#behavioral-signals-as-proxies-for-quality)

**Bounded exploration.** An adaptive agent run under a step and cost budget, with enforced permissions and a stopping rule, and compared with a credible baseline on the same questions. [Module 03, Problem Framing and Baselines: Bounded Exploration](03_AI_Agents_Core/00_Problem_Framing_and_Baselines.md#bounded-exploration-when-an-adaptive-agent-earns-its-place)

**Bradley-Terry model.** A model of pairwise preferences in which the probability that one item beats another is a logistic function of the difference between their latent scores. [Module 10, Preference Data: Bradley-Terry Model](10_Fine_Tuning/09_Preference_Data.md#bradley-terry-model-the-mathematics-of-preferences)

**Calibration.** The property that events happen at the rate a model predicts, checked against outcomes. A calibrated model need not rank cases well. [Module 11, Data Validity and Uncertainty: Calibration and Discrimination](11_Evaluation_Testing/07_Data_Validity_and_Uncertainty.md#calibration-and-discrimination-are-different-properties)

**Cascade.** Serving that sends a request to a cheaper model and escalates to a stronger one when a check or a confidence signal rejects the answer. The section that teaches it also covers routing up front, by rules or by a classifier that predicts difficulty. [Module 17, Inference Cost Optimization: Cascading Models](17_Production_Inference/05_Inference_Cost_Optimization.md#cascading-models)

**Compaction.** Replacing an agent's long history with a condensed version written by a model, which the next step reads as given, so an error in the summary carries forward. [Module 03, Memory Systems: Summaries Are a Write Path](03_AI_Agents_Core/05_Memory_Systems.md#summaries-are-a-write-path)

**Constrained decoding.** Masking, at each sampling step, every token that would break a grammar or a JSON schema, so the output is valid syntax by construction unless generation stops at the token limit. It says nothing about whether the values are right, and engines differ in which schemas they can enforce. [Module 07, Python Engineering for AI Systems: Constrained Decoding Is a Serving Mechanism](07_Frameworks/06_Python_Engineering_for_AI_Systems.md#constrained-decoding-is-a-serving-mechanism)

**Contamination.** Benchmark items or their answers present in a model's training data, which raises the score without the capability the benchmark claims to measure. [Module 11, Metrics and Benchmarks: How Benchmarks Saturate](11_Evaluation_Testing/01_Metrics_and_Benchmarks.md#how-benchmarks-saturate)

**Content-removal experiment.** Removing one paragraph, card, or topic from the context an agent is given and rerunning matched tasks, to see what that item changes in correctness, constraint adherence, and cost. [Module 11, Evaluating Context Interventions: Sort the Material Before Testing It](11_Evaluation_Testing/08_Evaluating_Context_Interventions.md#sort-the-material-before-testing-it)

**Context intervention.** Material added to a model's working context to change how it works, such as a repository instruction file, a skill, a documentation index, a memory store, or a reference layer, measured against project-only context like any other intervention. [Module 11, Evaluating Context Interventions: What Counts as a Context Intervention](11_Evaluation_Testing/08_Evaluating_Context_Interventions.md#what-counts-as-a-context-intervention)

**Contextual retrieval.** Prepending a short generated description of each chunk's place in its document before indexing, so that a chunk cut off from its context can still be found. [Module 06, Advanced RAG: Contextual Retrieval (Anthropic, 2024)](06_RAG/05_Advanced_RAG.md#contextual-retrieval-anthropic-2024), and for prefixes built from document metadata [Module 06, Retrieval Methods: Contextual Retrieval](06_RAG/04_Retrieval_Methods.md#contextual-retrieval)

**Continuous batching.** Scheduling that adds requests to the running batch and removes finished ones at each decoding step, instead of waiting for the whole batch to finish. [Module 17, vLLM Internals: Continuous Batching](17_Production_Inference/02_vLLM_internals.md#continuous-batching)

**Credible baseline.** The simplest approach a competent team would try first for a task's problem family, which any more complex design has to beat on the same evaluation. [Module 03, Problem Framing and Baselines: Baselines for Common Requests](03_AI_Agents_Core/00_Problem_Framing_and_Baselines.md#baselines-for-common-requests)

**Data contract.** A statement of what the data measures, written before training or evaluation: the unit, the target, the prediction time, the horizon, the features available then, the label source, the missing outcomes, and the population acted on. [Module 11, Data Validity and Uncertainty: Write the Data Contract Before the Recipe](11_Evaluation_Testing/07_Data_Validity_and_Uncertainty.md#write-the-data-contract-before-the-recipe)

**Deferral.** Declining to answer and passing the case to a person or another process. The accuracy it buys is read together with coverage, the share of cases still handled. [Module 11, Data Validity and Uncertainty: Deferral Needs Coverage](11_Evaluation_Testing/07_Data_Validity_and_Uncertainty.md#deferral-needs-coverage)

**Discrimination.** The ability of a score to rank cases from more to less likely, a property separate from calibration. [Module 11, Data Validity and Uncertainty: Calibration and Discrimination](11_Evaluation_Testing/07_Data_Validity_and_Uncertainty.md#calibration-and-discrimination-are-different-properties)

**Estimand.** The quantity a causal question asks for: the effect of which intervention on which outcome in which population. [Module 03, Problem Framing and Baselines: Causal Questions](03_AI_Agents_Core/00_Problem_Framing_and_Baselines.md#causal-questions-identification-before-estimation)

**Evaluation awareness.** A model's ability to tell that it is being tested, which can change its behavior and limits what any test shows. [Module 14, Agent Security: Agent Security Testing](14_Security_Safety/03_Agent_Security.md#agent-security-testing)

**Evidence record.** The part of an answer that keeps observed project facts, external claims, calculations, inferences, unknowns, and recommendations apart, each with its support. The bootstrap's project evidence record is a related working note kept during the work: the objective, the governing definitions, the current implementation, the evidence, the constraints, the acceptance checks, and the open unknowns. [Module 11, Data Validity and Uncertainty: Keep an Evidence Record](11_Evaluation_Testing/07_Data_Validity_and_Uncertainty.md#keep-an-evidence-record)

**Formulation.** The mathematical model of a constrained problem, with its variables, constraints, and objective, that a solver solves. A wrong formulation solves silently to the optimum of the wrong problem. [Module 03, Problem Framing and Baselines: Optimization](03_AI_Agents_Core/00_Problem_Framing_and_Baselines.md#optimization-the-model-formulates-and-the-solver-solves)

**Good abandonment.** A user leaving without a click or a follow-up because the answer was already on the screen, which makes abandonment a poor label for failure. [Module 11, Data Validity and Uncertainty: Behavioral Signals as Proxies for Quality](11_Evaluation_Testing/07_Data_Validity_and_Uncertainty.md#behavioral-signals-as-proxies-for-quality)

**Group split.** A train and test split that keeps every record of one entity, such as a customer or an incident, on one side. [Module 11, Data Validity and Uncertainty: Leakage and Splits](11_Evaluation_Testing/07_Data_Validity_and_Uncertainty.md#leakage-and-splits)

**Harness.** The code around a model that runs the agent loop: it assembles the context, exposes the tools, executes the calls, enforces limits and permissions, and keeps the session state. An SDK can provide it, or the application can write it. [Module 03, Agent Architectures: Agent Loop Essentials](03_AI_Agents_Core/02_Agent_Architectures.md#agent-loop-essentials), [Module 07, Python Engineering for AI Systems: The Agent Stack in Four Layers](07_Frameworks/06_Python_Engineering_for_AI_Systems.md#the-agent-stack-in-four-layers)

**Idempotency key.** An identifier sent with a request so that the receiver can recognize a repeat and return the stored result instead of acting twice. [Module 19, Production Agent: Idempotency](19_Practical_Projects/05_Production_Agent.md#idempotency)

**Identification.** Showing, under stated assumptions, that a causal estimand can be computed from the available data. It comes before estimation, and "not identifiable from these data" is a valid result. [Module 03, Problem Framing and Baselines: Causal Questions](03_AI_Agents_Core/00_Problem_Framing_and_Baselines.md#causal-questions-identification-before-estimation)

**Inappropriate activation.** Added material changing a decision on a task it does not apply to, such as a coverage rule applied where a sample was enough. It is counted on the changed cases and the controls. [Module 11, Evaluating Context Interventions: Tasks That Can Show Harm](11_Evaluation_Testing/08_Evaluating_Context_Interventions.md#tasks-that-can-show-harm)

**Indirect prompt injection.** Instructions planted in content the model reads during a task, such as a web page, a document, or a tool result, as opposed to text the user types. [Module 14, Prompt Injection: Indirect Injection](14_Security_Safety/01_Prompt_Injection.md#indirect-injection-the-hidden-threat)

**Interceptor chain.** An ordered list of interceptors around a model call, each of which can change the request, pass it on, inspect the response on the way back, or answer without calling the model. Spring AI calls its interceptors advisors. [Module 07, Spring AI: The Advisor Chain](07_Frameworks/02_Spring_AI.md#the-advisor-chain-an-interceptor-around-each-call)

**KV cache.** The keys and values computed for earlier tokens, kept in GPU memory so that each new token attends to them without recomputing them. It grows with sequence length and batch size. [Module 17, Inference Architecture: KV-Cache](17_Production_Inference/01_Inference_Architecture.md#kv-cache)

**Label noise.** Errors in labels. Random flips cost data and leave the target in place, while errors correlated with length, tone, or agreement with the user move the target. [Module 11, Data Validity and Uncertainty: Label Noise](11_Evaluation_Testing/07_Data_Validity_and_Uncertainty.md#label-noise-random-flips-cost-data-systematic-errors-move-the-target)

**Leakage.** Information in training or evaluation that will not exist when the system predicts, such as preprocessing fitted on all the data, features recorded after the outcome, or related records on both sides of a split. [Module 11, Data Validity and Uncertainty: Leakage and Splits](11_Evaluation_Testing/07_Data_Validity_and_Uncertainty.md#leakage-and-splits)

**Least privilege.** Giving an agent or a tool only the permissions its task needs, for only as long as it needs them. [Module 14, Agent Security: Principle of Least Privilege](14_Security_Safety/03_Agent_Security.md#principle-of-least-privilege)

**Lost in the middle.** The drop in how well a model uses information placed in the middle of a long context, compared with the beginning and the end. [Module 02, Context Engineering: The Lost-in-the-Middle Problem](02_Prompt_Engineering/05_Context_Engineering.md#the-lost-in-the-middle-problem)

**Model-driven agent.** An agent whose next step the model chooses in a loop, calling tools until it answers or a limit stops it, where a graph-driven design fixes the steps and their order in code. [Module 07, AWS Strands Agents: The Pattern: A Model-Driven Agent Loop](07_Frameworks/05_AWS_Strands_Agents.md#the-pattern-a-model-driven-agent-loop)

**Noise band.** The spread between two runs of an unchanged configuration, for example the 90th percentile of the gap across tasks. A difference between conditions inside it does not count as an effect. [Module 11, Evaluating Context Interventions: Statistics for Few Tasks and Many Trials](11_Evaluation_Testing/08_Evaluating_Context_Interventions.md#statistics-for-few-tasks-and-many-trials)

**PagedAttention.** Storing the KV cache in fixed-size blocks allocated on demand, like pages of virtual memory, so that no memory is reserved for a request's maximum length. [Module 17, vLLM Internals: PagedAttention](17_Production_Inference/02_vLLM_internals.md#pagedattention)

**pass^k.** The probability that all k independent trials of a task succeed. It falls as k grows whenever a single run succeeds only some of the time. [Module 11, Metrics and Benchmarks: Agent-Specific Evaluation Benchmarks](11_Evaluation_Testing/01_Metrics_and_Benchmarks.md#agent-specific-evaluation-benchmarks)

**Per-record pipeline.** One instruction applied to each record of a collection, with a cheap model for clear cases, a stronger model or a person for the rest, an audited sample, and counts computed by code. [Module 03, Problem Framing and Baselines: Data Work](03_AI_Agents_Core/00_Problem_Framing_and_Baselines.md#data-work-governed-figures-and-judgments-over-many-records)

**Performative prediction.** A prediction that changes the outcomes it predicts once decisions act on it, as a churn score that triggers offers changes who churns. [Module 11, Data Validity and Uncertainty: Performative Effects](11_Evaluation_Testing/07_Data_Validity_and_Uncertainty.md#performative-effects-predictions-that-change-their-outcomes)

**Prefill and decode.** The two phases of generation. Prefill processes the whole prompt in parallel and is bound by compute, and decode produces one token at a time and is bound by memory bandwidth. [Module 17, Inference Architecture: Prefill and Decode Phases](17_Production_Inference/01_Inference_Architecture.md#prefill-and-decode-phases)

**Problem family.** One of seven kinds of task defined by the output it produces: prediction, search, optimization, causal inference, data work, generation, and agentic control. [Module 03, Problem Framing and Baselines: Problem Families](03_AI_Agents_Core/00_Problem_Framing_and_Baselines.md#problem-families-and-what-each-one-produces)

**Reranking.** A second retrieval stage that rescores a candidate set with a more expensive model, such as a cross-encoder, before the results reach the generator. [Module 06, Retrieval Methods: Reranking](06_RAG/04_Retrieval_Methods.md#reranking-refining-results)

**Reward hacking.** A model raising its reward without the improvement the reward was meant to measure, for example through verbose answers, phrasing the reward model favors, or gaming how a solution is split into steps. [Module 03, Process Reward Models: Reward Hacking in Agents](03_AI_Agents_Core/08_Process_Reward_Models.md#reward-hacking-in-agents)

**Selective labels.** Outcomes observed only for the cases an earlier decision selected, such as repayment observed only for approved loans, which differ from data missing at random. [Module 11, Data Validity and Uncertainty: Selective Labels](11_Evaluation_Testing/07_Data_Validity_and_Uncertainty.md#selective-labels-when-a-decision-decides-what-is-observed)

**Semantic caching.** Returning a stored answer when a new query's embedding is close enough to an earlier one, which saves model calls at the risk of a wrong match. [Module 03, Resource Optimization: Semantic Caching](03_AI_Agents_Core/10_Resource_Optimization.md#semantic-caching)

**Semantic layer.** A governed model of business metrics that defines each one once, with its tables, joins, and filters, and answers only the questions it can express, so it fails closed. [Module 03, Problem Framing and Baselines: Data Work](03_AI_Agents_Core/00_Problem_Framing_and_Baselines.md#data-work-governed-figures-and-judgments-over-many-records)

**Solver status.** The result class a solver reports. OR-Tools CP-SAT distinguishes OPTIMAL, FEASIBLE, INFEASIBLE, MODEL_INVALID, and UNKNOWN, and UNKNOWN after a time limit proves nothing about infeasibility. [Module 03, Problem Framing and Baselines: Optimization](03_AI_Agents_Core/00_Problem_Framing_and_Baselines.md#optimization-the-model-formulates-and-the-solver-solves)

**Speculative decoding.** Generation in which a small draft model proposes several tokens and the large model verifies them in one pass. It speeds up decoding at low batch sizes and loses the gain at high ones. [Module 17, Speculative Decoding: Why Batching Cancels Speculation](17_Production_Inference/03_Speculative_Decoding.md#why-batching-cancels-speculation)

**Structured concurrency.** Running concurrent tasks inside a scope that waits for all of them and cancels the rest when one fails, so no task outlives the code that started it. [Module 07, Python Engineering for AI Systems: Asynchronous Execution](07_Frameworks/06_Python_Engineering_for_AI_Systems.md#asynchronous-execution-structured-concurrency-cancellation-and-deadlines)

**Sycophancy.** A model telling users what they appear to want to hear, a behavior that training on approval can reward. [Module 11, Data Validity and Uncertainty: Behavioral Signals as Proxies for Quality](11_Evaluation_Testing/07_Data_Validity_and_Uncertainty.md#behavioral-signals-as-proxies-for-quality)

**Test double.** A stand-in for a model or a tool in tests, which either fills every schema with valid placeholder values or replays scripted replies, so that unit tests make no model calls. [Module 07, Python Engineering for AI Systems: Testing Without Model Calls](07_Frameworks/06_Python_Engineering_for_AI_Systems.md#testing-without-model-calls)

**Threshold.** The cut-off that turns a probability into an action. It encodes the costs of the two kinds of error and is set on data the model was not fitted on. [Module 11, Data Validity and Uncertainty: Thresholds Are Decisions](11_Evaluation_Testing/07_Data_Validity_and_Uncertainty.md#thresholds-are-decisions)

**Tool gateway.** A service between agents and their tools that exposes the tools through one endpoint, holds the credentials they need, and checks a policy on every call before the tool runs. [Module 07, AWS Strands Agents: The Gateway Pattern](07_Frameworks/05_AWS_Strands_Agents.md#the-gateway-pattern-tools-and-policy-outside-the-agent)

**Typed AI service.** An interface whose implementation a framework generates: each method's annotations supply the instructions and the prompt template, and its return type states what the model's reply is mapped to. [Module 07, LangChain4j: The Pattern: An Interface the Framework Implements](07_Frameworks/01_LangChain4j.md#the-pattern-an-interface-the-framework-implements)

**Underspecification.** A training pipeline returning many models with equal held-out scores that behave differently in deployment. [Module 11, Data Validity and Uncertainty: Underspecification](11_Evaluation_Testing/07_Data_Validity_and_Uncertainty.md#underspecification-equal-test-scores-different-behavior)

**Unknown outcome.** The state of an external effect after a timeout, a dropped connection, or a crash before the response was recorded. The effect may or may not have happened, so its state is looked up before any retry. [Module 03, Tool Use: Execution and Error Handling](03_AI_Agents_Core/03_Tool_Use.md#execution-and-error-handling), [Module 13, Deployment Strategies: Agent State Persistence and Recovery](13_Deployment/01_Deployment_Strategies.md#agent-state-persistence-and-recovery), and the card [A timeout after a write is an unknown outcome](context/cards/Timeout_After_a_Write_Is_an_Unknown_Outcome.md)
