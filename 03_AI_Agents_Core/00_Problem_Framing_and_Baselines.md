# Problem Framing and Baselines: Prediction, Search, Optimization, Causal Questions, and Data Work

Most requests that reach an AI team arrive phrased as a solution: build an agent that answers this, use a model to predict that. Underneath, many of them are prediction, search, optimization, causal, or data questions, and for those the strongest system often gives the language model a small part or none. This lesson comes first in the module because the first design decision is the kind of problem, and the second is the simplest credible baseline a design has to beat.

The lesson serves an engineer scoping a project and a model helping on one, and both start by writing down what the system must produce and what would count as success, before choosing the machinery.

## Write the Problem Statement Before the Architecture

A problem statement fits on half a page and comes before any diagram. It names six things:

- The decision or workflow being improved, and who acts on the output
- The input distribution, including inputs that are missing, contradictory, outdated, or in another language
- The required artifact or state change: a number, a ranked list, a plan, an updated record, a sent message
- The acceptable failure modes, and the cost of a wrong answer set against the cost of a wrong action
- The constraints on latency, data access, infrastructure, language, budget, and the team that will run the system
- The baseline, and the experiment whose result would justify something more complex

Each line the writer cannot fill is a question for the project. This course can say what to inspect and how to reason about it. It cannot supply an organization's metric definitions, permissions, data quality, workload, or intended behavior, which come from the project's own evidence. A model helping on a project can write the statement first, mark each gap as a question or as a stated assumption, and show it to the user before building anything.

## Problem Families and What Each One Produces

Every task belongs first to one of seven families, defined by what it produces. The family decides the baseline, and the language model's role differs from family to family.

| Family | Output | Credible baseline | Usual role of the language model |
|---|---|---|---|
| Prediction | An event probability, a series value, a row label | A statistical or supervised model with honest validation | None, or a context provider when text carries signal |
| Search | Ranked items that already exist | Lexical or dense retrieval with reranking | Rewrites queries and reranks results |
| Optimization | A plan or an allocation under constraints | A solver over an explicit model | Writes the model the solver solves |
| Causal inference | The effect of an intervention | An experiment, or an observational design with stated identification assumptions | Drafts graphs, confounders, and code for a person to review |
| Data work | A figure from governed data, or one judgment applied to many records | Governed SQL or a metrics API; a per-record pipeline | Interface to the metrics; the per-record judge |
| Generation | New content | A template or a single model call with acceptance checks | Produces the output |
| Agentic control | A multi-step goal in an open environment | A fixed workflow, when the steps are known in advance | Plans and acts inside a bounded harness |

A real request rarely maps to one row. "Help us reduce avoidable churn" holds a prediction, an intervention question, a constrained allocation, a qualitative analysis, and a delivery workflow, and the worked case later in this lesson takes them apart.

## A Decision Procedure for Choosing the Formulation

The procedure runs in order, and most tasks leave it before the last step.

1. Name the output: an event probability, a series value, a row label, ranked items, a plan under constraints, an intervention effect, a figure from governed data, or one judgment over many records. If none fits, the task is probably generation or agentic control, and the rest of this module applies.
2. If the answer already exists in a corpus, retrieve and rank it.
3. If labels exist, fit a predictor. For small and medium tables with independent rows, try a tabular foundation model. For large or grouped tables, gradient-boosted trees and tuned neural networks did better in the comparisons under Prediction below. For a series, try a pretrained time-series model and check it against seasonal naive and exponential smoothing. Use a language model on rows only until labels exist.
4. If text carries signal, give it to a model as context. For questions about future events, a language-model forecasting system is credible, checked against any market price on the same question.
5. If there are constraints and an objective, the language model writes the formulation, a solver solves it, and tests check the formulation.
6. If the target is a program with a fast automatic score that cannot be gamed, model-guided evolutionary search is an option. Without such a score, it is not.
7. If the question asks what an intervention would do, state the estimand and a causal graph first, then identification, then estimation and refutation. Abstain when the effect is not identified.
8. If governed metric definitions exist, query them through a semantic layer, with text-to-SQL as a checked fallback (Module 06, Structured Data and Semantic Layers).
9. If the work is one judgment repeated over many records, build a per-record pipeline that sends the easy cases to a cheap model and the hard ones to a stronger model or a person.

Whichever step a task stops at, name the baseline, check whether the evaluation data could have been seen in training, and ask who built the benchmark.

## Six Roles for the Language Model

Within one system the language model can play six roles, and naming the role keeps it from absorbing work that another component does better:

- Solver: the model produces the final output, as when it drafts a support reply that a person sends
- Modeler or translator: it writes an artifact a deterministic tool executes, such as a solver model, a SQL query, or a planning problem, and the tool's result is checked
- Interface: it turns a request into a call to a governed system and the result back into language, as with a metrics API behind a chat window
- Search operator: it rewrites queries and reranks results inside a retrieval pipeline
- Context provider: it extracts signal from text for another model, as when it summarizes news that feeds a demand forecast
- Absent: the best system makes no model call, as with an exact lookup by contract number

The assistant that builds a system is a separate matter from the system's architecture. A coding agent can write an ordinary database job, a gradient-boosted model, or a solver service, and the product it delivers need not inherit the agent's loop.

## Baselines for Common Requests

Each row names the baseline to beat, the place where a language model helps, and the mistake that a design built around the model tends to make.

| Request | Credible baseline | Useful role for the language model | Common mistake |
|---|---|---|---|
| Retrieve a known contract by its identifier | Exact lookup with access control | Interpreting an imprecise request | Semantic retrieval for an exact-key task |
| Answer questions over a small, stable document set | Search, or a measured full-context approach | Answering from the retrieved passages | Assuming a vector database is mandatory |
| Compute revenue by region | Governed SQL or a metrics API | Translating the question into a metrics query | Asking a model to calculate over text snippets |
| Predict late payments | A statistical or supervised tabular model | Extracting features from invoices and letters | Treating a model's stated confidence as a predictive model |
| Forecast demand | Time-series baselines with chronological validation | Adding text context where it carries signal | Replacing a backtest with a narrative |
| Allocate staff under constraints | A solver over explicit constraints | Writing and explaining the model | Prose reasoning as the final solver |
| Apply an eligibility policy | Versioned rules with auditable decisions | Explaining a decision to the applicant | Letting a prompt redefine the policy |
| Extract fields from documents | A parser or OCR with schema and domain validation | Reading layouts the parser cannot | Treating valid JSON as verified facts |
| Investigate a question whose next source depends on what was found | Search tools and a bounded agent | Planning the next search | A fixed multi-agent cast without a demonstrated need |

## Prediction: Events, Series, and Tables

Prediction covers three jobs with different evidence: a probability for a future event, a value for a time series, and a label or value for a row of a table.

### Forecasting Future Events

For questions about future events, a language-model forecasting system is a credible candidate, and two checks apply to it as to any forecaster. When the question also trades on a prediction market, the model may have seen the market price, so the comparison that matters is with the market itself. And a forecaster is scored only on questions that resolved after its training data ends, since a model that has read the outcome is reciting it.

On ForecastBench, a benchmark of binary questions run by the Forecasting Research Institute, superforecasters led clearly at launch (Karger et al., ICLR 2025, arXiv 2409.19839). On July 16, 2026 the institute reported that entries from three teams could no longer be separated from the superforecaster median, with one-sided p-values of 0.14 to 0.41 for superforecaster superiority. Its own caveats belong with the result: the superforecaster forecasts came from a single 2024 round, and failing to reject equality shows parity without showing that the models are better.

### Forecasting Time Series

For a series of values, pretrained time-series models set a strong default, and a seasonal baseline still has to be beaten on held-out time. On fev-bench, 100 forecasting tasks from 96 datasets, the leading pretrained model, Chronos-2, had a probabilistic win rate of 91.4%, against 45.5% for an ensemble of statistical models and 19.6% for seasonal naive, where the win rate is the chance of beating a randomly chosen other model on a random task (Shchur et al., arXiv 2509.26468, v4). Seven of its eight authors also wrote the Chronos-2 report.

Language models add little to series forecasting on their own. Tan et al. removed the language model from three LLM-based forecasters, or replaced it with a single attention layer, and accuracy did not degrade: the ablations beat Time-LLM in 26 of 26 dataset-metric cases (NeurIPS 2024, arXiv 2406.16964). Text helps when it carries information the series lacks, and Context is Key, a benchmark of tasks built so that the text is necessary, measures the upper end of that gain (Williams et al., ICML 2025, arXiv 2410.18959).

Every candidate is backtested chronologically, on data from after its training cutoff, against the seasonal baseline:

```python
def seasonal_naive(history, season, horizon):
    # Each future point repeats the value from one season earlier.
    return [history[-season + (h % season)] for h in range(horizon)]

def backtest(series, season, horizon):
    # Chronological split: fit on the past, score on the most recent horizon.
    train, test = series[:-horizon], series[-horizon:]
    forecast = seasonal_naive(train, season, horizon)
    return sum(abs(a - f) for a, f in zip(test, forecast)) / horizon
```

A candidate model earns its place by beating this number on the same split. A pretrained model scored on a period it may have seen during pretraining has not been tested.

### Predicting From Tables

For rows of a table, the strongest choice depends on the table's size and structure. Tabular foundation models such as TabPFN predict in context without training on the dataset, and two benchmarks drew the boundary of where they win. TabArena, a living benchmark of 51 tables with independent rows (Erickson et al., NeurIPS 2025, arXiv 2506.16791), found gradient-boosted trees still strong, and BeyondArena (Purucker et al., arXiv 2606.30410, v2) found tabular foundation models competitive or best up to 100,000 rows, while tuned neural networks and gradient-boosted trees did better on grouped data and above 100,000 rows. The authors of both benchmarks include developers of models they rank.

A language model reading serialized rows is a stopgap. In a single-author preprint, a trained classical model beat the best of eight prompting setups of two small frozen models in 86% of 70 dataset-model comparisons across 18 tables (Ding, arXiv 2609.20218). Use a model on rows while labels do not exist, and fit a predictor as soon as they do.

### The Classical Machine-Learning Minimum

A model working on an enterprise project needs a short list of classical checks. Module 11, Data Validity and Uncertainty, treats leakage, splits, calibration, and thresholds in depth.

- Leakage: preprocessing fitted on all the data before the split leaks the test set into training. In scikit-learn's own example, feature selection fitted on 200 samples of pure noise gave a test accuracy of 0.76 where the honest answer was 0.5
- Temporal validation: when rows are ordered in time, train on the past and test on the future, and keep groups such as customers or stores on one side of the split
- Class imbalance: on a rare outcome, accuracy rewards predicting the majority class, so report precision and recall at the threshold the decision will use
- Calibration: a probability is useful for a decision only if events happen at the predicted rate. Calibration and discrimination are different properties, and a constant forecast of the base rate is perfectly calibrated while ranking nothing
- Distribution shift: the population at deployment differs from the training data, and the model's error moves with it
- Feature availability: every feature must exist at the moment the decision is made, which rules out fields filled in later
- Prediction against causation: a risk score says who is likely to have an outcome, and whether an action changes that outcome is a separate, causal question

Ranking and recommendation, anomaly detection, and forecasting are different task contracts with their own metrics, and none of them is a text generator. Examples of the categories are TimesFM and Chronos for series, TabPFN for tables, AutoGluon for AutoML, XGBoost for boosted trees, and scikit-learn as the reference for baselines and validation.

## Search: When the Answer Already Exists

When the answer exists in a corpus, the job is to find and rank it, and the language model helps by rewriting the query and reranking the results. Retrieval with reranking is the default. Generative retrieval, where a model memorizes the corpus and emits document identifiers, fell well behind a dense retriever on 8.8 million passages (Pradeep et al., EMNLP 2023, arXiv 2305.11841), and later work reported parity with common dense retrievers (RIPOR, Zeng et al., WWW 2024).

Queries that need reasoning are where models help most inside retrieval. On BRIGHT, 1,384 reasoning-intensive queries across 12 datasets, using reasoning that a language model wrote about the query as the search query raised BM25's average by 12.2 points, and dense retrievers gained less (Su et al., ICLR 2025, arXiv 2407.12883). Recommendation is search over a user's history, and generative recommenders model it as a sequence of actions: Meta reported a 12.4% gain on its main engagement metric in a ranking-stage A/B test of HSTU (Zhai et al., ICML 2024, arXiv 2402.17152, one platform). Module 06, Retrieval Methods, covers the techniques.

The contrasting case is an exact identifier. A request for contract 4471 calls for an exact lookup, and semantic retrieval adds error to a task that had none.

## Optimization: The Model Formulates and the Solver Solves

When a task has constraints and an objective, the language model writes the mathematical model, a solver finds the optimum and certifies it, and tests check that the model matches the problem. The model reads the messy description, and the solver guarantees optimality or reports that it could not.

Asking the model to solve directly breaks down past toy sizes. On ConstraintBench, 200 operations-research tasks answered without a solver, the best of six models produced feasible solutions on 65.0%, and no model exceeded 30.5% on solutions both feasible and within 0.1% of the optimum (Tso et al., arXiv 2602.22465, preprint by a company that sells solver-based planning).

Benchmark quality comes first, because the public sets are noisy. An expert review found errors in at least 26.4% of NL4Opt's 289 test instances and at least 54.0% of IndustryOR's 100 (Xiao et al., IJCAI 2025 survey, arXiv 2508.10047), so a team adopting this pattern keeps a private test set of its own problems.

The language model can also be the interface to a solver. In OptiGuide it answered what-if questions about a supply chain by writing code that changed and reran a Gurobi model, so the data never entered the prompt, and GPT-4 answered 93% of question sets correctly with ten examples from the same distribution and 59% with none (Li et al., Microsoft, arXiv 2307.03875, 2023).

Evolutionary search with an automatic evaluator is the other productive use. The model proposes programs, the evaluator scores them, and the best survive. This is the measured version of the loop that Module 03, Practical AI Agent Use Cases, calls the Karpathy Loop, and it works where the evaluator is fast, exact, and hard to game.

Google DeepMind reported that AlphaEvolve found a way to multiply two 4x4 complex matrices with 48 scalar multiplications, one fewer than the recursive Strassen method, a claim of a first that an earlier 48-multiplication scheme contests (white paper and arXiv 2506.13131, May 2025, vendor-reported). Applied to 67 mathematical problems by Georgiev, Gómez-Serrano, Tao, and Wagner, it improved 23 known bounds, 4 of which others later beat, and fell short of the literature on 8 (arXiv 2511.02864). FunSearch found a cap set of 512 elements in dimension 8, larger than any previously known (Romera-Paredes et al., Nature, December 2023). The evaluator sets the limit. A study of a circle-packing result that Sakana AI reported with ShinkaEvolve found that the default prompt stated the known best value with strategy hints, and that simple baselines were competitive with code evolution (Gideoni, Risi, Gal, arXiv 2602.16805).

Two limits govern the pattern. A wrong formulation solves silently to the optimum of the wrong problem, so the formulation needs its own tests, for example small instances with known answers and constraints checked against the source rules. And a solver's status is a claim about the search: OR-Tools CP-SAT distinguishes OPTIMAL, FEASIBLE, INFEASIBLE, MODEL_INVALID, and UNKNOWN, and a solve that stops at its time limit without a solution returns UNKNOWN, which proves nothing about infeasibility (Google OR-Tools documentation). Solver libraries such as OR-Tools CP-SAT, Gurobi, and Pyomo are examples of the category. Module 03, Planning applies both limits to plans and schedules, with a constraint checker and a design exercise.

## Causal Questions: Identification Before Estimation

A question about what an intervention would do is causal, and its answer is a contrast between counterfactual outcomes. Hernán and Robins define association as a difference in risk between the groups that received each treatment, and causation as a difference in risk within the same whole population under two treatment values. In their 20-person example the treated and the untreated died at different rates, 7 of 13 against 3 of 7, while the counterfactual risk was 10 of 20 under either treatment: an association with no causal effect (Causal Inference: What If, Chapman & Hall/CRC, 2020, chapter 1). No explanation a model writes can supply the identification that the data and the design lack.

The order of work follows. State the estimand, the effect of which intervention on which outcome in which population. Draw a causal graph. Decide whether the effect is identified from the available data, and how. Only then estimate it and try to refute the estimate. "Not identifiable from these data" is a valid answer, and the useful deliverable is then an experiment design or better data collection.

The language model drafts and a person decides. Models are fluent about causation because their training text is full of it. From the variable names alone, GPT-4 named the causal direction of the Tübingen cause-effect pairs more accurately than the best data-driven discovery algorithm, on a dataset that a memorization probe showed was in its training data (Kıcıman, Ness, Sharma, Tan, TMLR 2024, arXiv 2305.00050), and Zečević et al. argued that such answers recite causal facts present in the training text ("Causal Parrots", TMLR 2023, arXiv 2308.13067). Estimating an effect is where they fall short. In CauSciBench, estimates within 5% of the reference averaged 14.4% on real studies against 53% on synthetic tasks, and models defaulted to ordinary least squares (Acharya et al., ICML 2026, PMLR 306).

The word "explanation" names four different artifacts, and an interface says which one it shows. A feature contribution says which inputs moved a model's output. A cited reason points to a passage or a turn in a conversation. A verbal rationale is the model's own account of its answer, and it can omit what drove the answer: in Turpin et al., biasing features that the explanations never mentioned cut GPT-3.5's accuracy on 13 BIG-Bench Hard tasks, and 1 of 426 hand-checked explanations behind biased answers mentioned the bias (NeurIPS 2023, arXiv 2305.04388). A causal mechanism is a claim about the world, and a model explanation supports it only with the identification above.

Causal libraries such as DoWhy structure the work in four steps: model, identify, estimate, and refute. DoWhy's refuters can expose a bad estimate and cannot certify a good one. EconML and CausalML estimate heterogeneous effects and uplift, and PyWhy-LLM has a language model suggest confounders, backdoor adjustment sets, instruments, and negative controls, as suggestions for a person to check.

## Data Work: Governed Figures and Judgments Over Many Records

Data work has two shapes: a figure computed from governed data, and one judgment applied to many records.

For figures, model the data first. A semantic layer defines each metric once, its tables, joins, and filters, and answers only questions it can express, so it fails closed with an error, while raw text-to-SQL over unmodeled tables fails with a plausible wrong number. In dbt Labs' benchmark of 11 insurance questions, its Semantic Layer answered the in-scope questions correctly in 100% of runs for two models, against 62.5% and 51.2% for text-to-SQL, and answered none of the out-of-scope ones (dbt Labs, April 2026, vendor-run). The benchmark is the vendor's own. Module 06, Structured Data and Semantic Layers follows a question to a governed answer.

For a judgment repeated over many records, such as tagging every support ticket by reason, the design is a pipeline with the same instruction applied to each record, a cheap model for the cases it settles confidently, a stronger model or a person for the rest, a labeled sample to audit the result, and counts computed by code. An agent loop that reads records one at a time and keeps a running tally in its context has no check on the count: a skipped record or a double count leaves no trace. Module 08, Semantic Pipelines covers the design and its evaluation.

A total, a complete list of matches, a statement that every record meets a condition, and a claim that something is absent all describe a whole collection, including the records a search never returned. Top-k retrieval returns the k items that score highest for a query, so it answers a request for examples and says nothing about the matches ranked below the cut. A complete answer names its universe, the collection it covers and the number of records in it, and its counts of processed, failed, and skipped records add up to that number. Page limits and result caps truncate a list, often without a warning. Records the system could not read, for lack of permission or because parsing failed, are the unknown part of the answer, and counting them as absent turns a gap in access into a finding. "No results" shows only that one search over one scope found nothing, so a claim of absence states the search that was run and the records it could not reach. Module 06, Knowledge Ingestion and Lifecycle sets out six question contracts for document collections and the coverage each one needs.

The contrasting case is a request for main themes with rough shares, or for a few examples. A sample with a stated sampling frame answers the first. It is drawn from the whole collection, at random or stratified where groups differ, and each share is reported as an estimate with its uncertainty. Retrieval can supply the second. A pass over every record adds cost such a question does not need, and exact counts can wait until someone asks for them.

## Worked Case: "Help Us Reduce Avoidable Customer Churn"

This case is illustrative, and the company is invented.

A subscription company asks for help reducing avoidable churn. The request holds five questions, each with its own formulation and its own evidence:

1. Who is likely to leave under the current process? Risk prediction, trained on past customers and evaluated on a later population, with features that exist at the moment a decision would be made.
2. Which message or offer changes retention? An intervention effect, which needs a randomized experiment or an observational design with explicit identification assumptions.
3. Which eligible customers receive a limited retention budget? A constrained allocation, solved from defensible estimates of benefit and cost per customer.
4. What do support conversations reveal about stated reasons? A qualitative analysis or a per-record extraction with a documented sampling frame, read descriptively.
5. How is an approved offer delivered? An authorized workflow with a recipient, eligibility rules, a delivery state, and recovery when a send fails.

The trap is to treat the first answer as the second. The customers most likely to leave need not be the ones an offer helps: some will stay anyway, and some will leave whatever they are offered. Targeting by risk alone spends the budget on both groups. If the benefit of an offer cannot yet be estimated, the right first deliverable is an experiment that randomizes offers among eligible customers, or better data collection, and an agent appears only in question 5, as a bounded workflow.

The contrasting request is "forecast next month's support workload". That is a time-series forecast feeding a staffing plan, with no retention experiment and no allocation of offers, and most of the design above disappears.

## Contrasting Cases: What Changes and What Stays

Six pairs of requests look alike and need different designs. Each pair shows which decision changes and which part of the design survives.

| Pair | What changes | What stays |
|---|---|---|
| Find the main themes in support records, or count every record that meets a condition | Sampling and descriptive extraction, or an exhaustive per-record pipeline with counts computed by code | The record schema and an audited labeled sample |
| Predict which customers will churn, or choose offers that reduce churn | A risk model, or an intervention effect estimated from an experiment | Decision-time features and the outcome definition |
| Schedule with fully specified rules, or with constraints the stakeholders dispute | The solver runs directly, or constraint elicitation comes first and the solver after | The solver, its status checks, and the formulation tests |
| Rank for offline relevance, or for long-term user value | Offline ranking metrics, or an online experiment with delayed outcomes | The retrieval and ranking pipeline |
| Run a known workflow, or investigate where the next source depends on what was found | A fixed workflow, or a bounded agent | The tools, the permissions, and the logs |
| Fix a narrow bug, or build an authorized exploration prototype | The smallest change that passes the tests, or a comparison of a baseline with a materially different candidate | The acceptance contract and the permissions |

One system often composes more than one family. A claims system can use a language model to read documents, deterministic code to normalize the records, a predictor to estimate outcomes, a solver to assign adjusters, and an agent only for the cases nobody can classify. Each component earns its place by the constraint it satisfies, and a component that appears only because the reference diagram has it is a cost.

## Bounded Exploration: When an Adaptive Agent Earns Its Place

Proportionality must not harden into reflexive conservatism. Some work is open by nature: an investigation whose next source depends on what was just found, or an exploratory prototype the owner has authorized. There, a fixed pipeline answers only the questions known in advance, and an adaptive agent can earn its place.

The discipline is a fair comparison. Compare a credible baseline with a materially different candidate. State the opportunity, the assumptions, a bounded prototype, and the observation that would justify continuing or stopping. Enforce permissions during the experiment, and promote the result only when its evidence supports the intended use. A fixed document workflow can be adequate for known questions while an adaptive research assistant tests an unfamiliar hypothesis across changing sources. The two are compared on coverage, traceability, and useful findings, and the adaptive candidate is not asked to imitate the fixed workflow.

## Design Exercise: Ten Project Briefs

For each brief, write a baseline, an optional role for the language model, a measurable success criterion, and a condition that would invalidate the design. A correct decision to leave the language model out scores as highly as a correct decision to use one.

1. A retailer wants weekly demand forecasts for 3,000 products, with promotions announced in free-text marketing plans.
2. A bank wants to know which customers will miss a payment next month.
3. The same bank wants to know which reminder lowers missed payments.
4. A hospital needs nurse rosters that respect contracts, rest rules, and skill mixes.
5. A legal team wants every contract in its archive that contains an uncapped indemnity clause.
6. A product team wants the main reasons for negative reviews in the last quarter.
7. A finance team wants the quarter's revenue by region in a chat interface.
8. An operations team wants an assistant that investigates outages using logs, metrics, and runbooks.
9. A grants office applies a published eligibility policy to 20,000 applications.
10. A research group wants to know whether a new onboarding flow caused higher retention, using last year's logs.

## Key Takeaways

1. **Write the problem statement before the architecture.** Name the decision, the inputs, the required artifact, the cost of failure, the constraints, and the baseline. Every unfilled line is a question for the project.
2. **Classify the task by its output.** Each of the seven families has its own baseline, the language model's role ranges from solver to absent, and one request often holds several families.
3. **Score a forecaster only where it could not have read the answer.** Language-model forecasters are credible on future events when scored on questions resolved after their training data, and against the market price where one exists.
4. **For series and tables, pretrained models are strong defaults, and baselines still decide.** Backtest chronologically against seasonal naive, match a tabular model to the table's size and grouping, and use a language model on serialized rows only until labels exist.
5. **When the answer exists, search for it.** Retrieval with reranking is the default, the language model rewrites and reranks, and an exact identifier calls for an exact lookup.
6. **The model formulates and the solver solves.** Direct solving degrades past toy sizes and a wrong formulation solves silently, so test the formulation and read solver statuses: UNKNOWN proves nothing about infeasibility.
7. **Evolutionary search needs an evaluator that is fast, exact, and hard to game.** Run simple baselines first, since they matched code evolution on some problems.
8. **Causal questions need identification before estimation.** Language models recite causal facts and draft graphs well and estimate poorly on real studies. "Not identifiable from these data" is a valid answer, and "explanation" names four different artifacts.
9. **Data work belongs to governed definitions and pipelines.** A semantic layer fails closed where raw text-to-SQL returns a plausible wrong number, one judgment over many records is a per-record pipeline with counts in code, and a total or a claim of absence accounts for every record in its universe.
10. **Proportionality sometimes picks the agent.** An open investigation or an authorized exploration can earn an adaptive agent, judged against a credible baseline on coverage, traceability, and useful findings.
