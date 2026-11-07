# Decision principles

Ten principles for choosing and checking AI methods on a project, each with the case where it changes, then the framing procedure, the figures most often needed with their claim records, and the anti-patterns that recur. The principles describe how to reason. The facts come from the project, and current prices, versions, and rankings come from the sources that own them.

## Ten principles

1. **Frame the problem and test a credible baseline before choosing an architecture.** Classify the task by what it must produce: a prediction, ranked items that already exist, a plan under constraints, an intervention effect, a governed figure or one judgment over many records, new content, or a multi-step goal in an open environment. Each family has its own baseline, and the language model's role runs from solver to absent. One request often holds several questions. The customers most likely to leave need not be the ones an offer helps, and a request for a forecast alone needs no effect estimate. It changes when the next source depends on what was just found: an open investigation can earn an adaptive agent, and authorized exploration compares the baseline with a materially different candidate. See [Module 03, Problem Framing and Baselines](../03_AI_Agents_Core/00_Problem_Framing_and_Baselines.md).

2. **Course knowledge is not project knowledge, and the assistant is not the system.** The course says what to inspect and how to reason, and the project supplies metric definitions, permissions, data quality, workload, and intended behavior. A capable assistant can build a database job, a statistical model, or a solver service, and the product need not inherit the assistant's agent loop. Added context is an intervention with a cost, because correct material the task does not need still spends tokens and attention. It changes when a decision rests on general method, such as how to split time-ordered data, where the course's guidance applies directly and is checked against the project's data. See [Module 11, Evaluating Context Interventions](../11_Evaluation_Testing/08_Evaluating_Context_Interventions.md).

3. **Generation proposes, verification decides.** Use a sound external checker where one exists: tests the agent cannot edit, a schema and domain validator, a solver, a policy engine, a proof checker, with an LLM judge as a heuristic below them all. A checker certifies the model of the world it was given, so a proof, a valid plan, or a passing test certifies the specification as written, and the specification needs its own review. It changes when no sound checker exists and an error is cheap and reversible, as in a draft a person will edit, where model self-review is acceptable when it is labeled a heuristic.

4. **Context is computed, and more of it can hurt.** What a model sees comes from retrieval, masking, compaction, and rewriting, and a large input can reach it directly, through search, through code that inspects it, or through recursive processing. Aggregation over a long input suits code or recursion, a lookup suits search, and itemized updates keep a playbook from collapsing under whole-context rewrites. It changes when the input fits comfortably and the task is one lookup, where direct context is simplest and recursion or retrieval adds error. See [Module 02, Context Engineering](../02_Prompt_Engineering/05_Context_Engineering.md), and for playbook updates [Module 11, Evaluating Context Interventions](../11_Evaluation_Testing/08_Evaluating_Context_Interventions.md).

5. **A label is a measurement with a history.** Check what each label means, which process produced it, under which selection, and when. A behavioral signal is a hypothesis until audited, outcomes seen only for cases an earlier decision selected are selectively labeled, predictions used for decisions change the outcomes they predict, and preprocessing fitted before the split leaks the test set. Random flips cost data, and errors that track length or agreement move the target. It changes when the label comes from an independent check that measures the requirement, such as a test that passed or a refund that was paid, which needs a lighter audit. See [Module 11, Data Validity and Uncertainty](../11_Evaluation_Testing/07_Data_Validity_and_Uncertainty.md).

6. **Uncertainty should change the action.** An ambiguous requirement calls for checking the definitions the project already holds, then a focused question if the answer still changes the work, a missing or stale fact for its authoritative source, a learned prediction for measured error rates and calibration, a changed environment for a recheck, and a preference trade-off for showing it to its owner. Calibration and discrimination are different properties, a threshold is a separate decision set on data the model was not fitted on, and another observation is worth its cost only when it can change the decision. It changes when the choice is reversible and a reasonable assumption is enough, where work proceeds under the stated assumption.

7. **Actions need owners, authority, and known outcomes.** Every handoff, to a subagent, a tool, a solver, or a person, carries a specification, a scope of authority, a verification step, and an owner. A timeout after a remote write is an unknown outcome, a retry under a new operation identity can repeat the effect, compensation can fail or be impossible, and an approval covers one artifact revision. Each hop of a delegation chain needs its own scoped credential, since earlier actors in a token take no part in access control. It changes for read-only calls, which can be retried with backoff and usually need no human approval, though they still run under scoped permissions. See [Module 03, Tool Use](../03_AI_Agents_Core/03_Tool_Use.md), [Module 13, Deployment Strategies](../13_Deployment/01_Deployment_Strategies.md), and [Module 14, Agent Security](../14_Security_Safety/03_Agent_Security.md).

8. **Reliability is a distribution, and abstention is a feature.** Report pass^k over repeated trials beside a single-run score, measure rerun noise before crediting a harness change, and report accuracy together with coverage when a system may abstain or defer. A system that declines the hard cases looks more accurate, and scoring on accuracy alone rewards guessing. It changes for a deterministic pipeline with exact checks, where one run that passes them is evidence enough.

9. **An evaluation is an instrument that can fail or be gamed.** It fails in six ways: a correct solution rejected, a wrong one accepted, training contamination, answer leakage during the run, an ambiguous requirement, and reward exploitation. Read a score with its harness, verifier, version, and author, keep tests out of the agent's write access, and give the agent a way to flag an impossible task. It changes for a private test set built from the project's own cases, with a verifier the agent cannot see and reviewers who check it, which can be trusted for the decision it was built for. See [Module 11, Metrics and Benchmarks](../11_Evaluation_Testing/01_Metrics_and_Benchmarks.md).

10. **Every number has a setting.** A figure measures one configuration at one date, and an outcome claim needs a design that can show cause. Effects change sign with the setup: code as action saves tokens on long tool workloads and costs more on short chains, recursion helps dense aggregation and hurts lookups, multi-agent gains depend on task structure, and speculative decoding loses its speedup at high batch sizes. Quote a figure with its setup. It changes for a result derived from stated assumptions, such as the margin shrinkage under random label flips, which holds wherever the assumptions hold.

## Framing procedure

Write the problem statement first: the decision being improved and who acts on it, the inputs, the required artifact or state change, the cost of a wrong answer against a wrong action, the constraints, and the baseline with the experiment that would justify more. Then take the steps in order. Most tasks leave before the last one.

1. Name the output: an event probability, a series value, a row label, ranked items, a plan under constraints, an intervention effect, a governed figure, or one judgment over many records. If none fits, the task is generation or agentic control.
2. If the answer already exists in a corpus, retrieve and rank it.
3. If labels exist, fit a predictor and validate it on later data or held-out groups, against seasonal naive for a series.
4. If text carries signal, give it to a model as context for the predictor. For questions about future events, a language-model forecasting system is credible when it is checked against any market price on the same question.
5. If there are constraints and an objective, the model writes the formulation, a solver solves it, and tests check the formulation. With rules the project records as agreed, the solve runs directly. While stakeholders still dispute a constraint, eliciting and recording the competing versions comes first.
6. If the target is a program with a fast automatic score that cannot be gamed, model-guided evolutionary search is an option.
7. If the question asks what an intervention would do, state the estimand and a causal graph, then identification, then estimation and refutation, and abstain when the effect is not identified.
8. If governed metric definitions exist, query them through a semantic layer, with text-to-SQL as a checked fallback.
9. If one judgment repeats over many records, build a per-record pipeline with a cheap model for clear cases, a stronger model or a person for the rest, and counts in code. A request for main themes with rough shares needs only a sample with a stated sampling frame.
10. If the next step depends on what was found, compare a bounded agent with the fixed workflow on the same questions.

Whatever step a task stops at, name the baseline, check whether the evaluation data could have been seen in training, and ask who built the benchmark.

## Figures and their setups

Each row is dated evidence from one setup. The claim record gives the source, the date, the version, the metric and its denominator, and the limits.

| | Finding | Claim record |
|---|---|---|
| 1 | Removing the language model from three LLM-based forecasters did not degrade them: the ablations beat Time-LLM in 26 of 26 dataset-metric cases and trained in 2.17 minutes on the Weather dataset where Time-LLM took 3,003 (peer-reviewed) | `llm-free-forecasting-ablation` |
| 1 | Answering operations-research tasks without a solver, the best of six models was feasible on 65.0% of 200 tasks, and none exceeded 30.5% on answers both feasible and within 0.1% of optimal (preprint by a solver vendor) | `llm-direct-optimization-feasibility` |
| 1 | Asked whether a causal relation follows from correlational statements, 17 models scored at best 33.38 F1 against 20.38 for random guessing (peer-reviewed) | `causal-inference-from-correlation` |
| 1 | On the in-scope questions of an 11-question insurance benchmark, a semantic layer answered correctly in 100% of runs, against 62.5% and 51.2% for text-to-SQL with two models (vendor-run) | `semantic-layer-vendor-benchmark` |
| 2 | Repository context files gave coding agents no general gain: generated files changed resolution by -0.5 and -2 points on two benchmarks while raising cost by 20% and 23% (independent preprint) | `repository-context-files-effect` |
| 2 | Curated skills raised mean pass rates from 33.9% to 50.5% across 87 tasks, 13 of 87 tasks got worse, and skills a model wrote for itself before solving scored 8.1 to 11.5 points below none (preprint) | `skillsbench-curated-skills` |
| 2 | An 8 KB documentation index in AGENTS.md reached a 100% pass rate on one framework's new APIs, against 53% for a documentation skill, which went uninvoked in 56% of cases (vendor-run) | `agents-md-index-versus-skill` |
| 2 | Of 137,210 domains in one vendor's analytics, 28% published a valid llms.txt, and 97% of those files got no requests in the month measured (vendor-run) | `llms-txt-fetch-rates` |
| 3 | On 100 graph-coloring instances, self-critique lowered one model's accuracy from 16% to 2%, while a sound external verifier raised it to 34% to 38% (peer-reviewed) | `self-critique-versus-sound-verifier` |
| 3 | Zero-shot translations of planning problems into PDDL were 94.4% solvable and 24.8% equivalent to the ground truth (peer-reviewed) | `pddl-translation-solvable-not-correct` |
| 3 | In 1,642 annotated multi-agent traces, task-verification failures were 23.5% of failure modes, and a verification step raised one framework's success on 32 tasks from 25.0% to 40.6% (peer-reviewed) | `multi-agent-failure-taxonomy` |
| 4 | On pairwise aggregation at 32K tokens, well inside the window, a frontier model scored 0.1 F1 and a recursive language model built on it scored 58.0 (preprint, and replications found recursion hurt on lookups) | `recursive-language-model-oolong` |
| 4 | Masking all but the last 10 observations cut an agent's cost roughly in half against the unmanaged agent and matched LLM summarization, which cost more in four of five configurations (workshop paper) | `observation-masking-versus-summaries` |
| 4 | Monolithic rewriting shrank an agent's context from 18,282 tokens to 122 in one step, and accuracy fell from 66.7 to 57.1, below the 63.7 baseline (peer-reviewed) | `context-collapse-under-rewriting` |
| 4 | Programmatic tool calling cut billed input tokens by roughly 38% on a 75-tool benchmark and raised cost by roughly 8% where turns need one or two sequential calls (vendor documentation) | `programmatic-tool-calling-tokens` |
| 5 | Search logs from 2008 put potential good abandonment, where the results page could meet the need, at 54.8% of abandoned US mobile queries against 31.8% of abandoned PC queries (peer-reviewed) | `good-abandonment-search` |
| 5 | Feature selection fitted on 200 samples of pure noise before the split gave a test accuracy of 0.76 where the honest answer was 0.5 (official documentation) | `preprocessing-leakage` |
| 5 | Independent flips at rate e shrink a preference margin by the factor 1 - 2e, and holding the rDPO suboptimality bound fixed takes about 6.3x the data at 30% noise (derivation from a peer-reviewed bound) | `preference-flip-noise-arithmetic` |
| 6 | Models asked for their confidence answered mostly 80% to 100%, and plain verbalized confidence had an expected calibration error of 0.520 and 0.180 for two models over eight datasets (peer-reviewed) | `verbalized-confidence-overconfident` |
| 6 | At similar accuracy on a short-answer factuality set, one model abstained 1% of the time and erred on 75%, and another abstained 52% and erred on 26% (vendor-run) | `abstention-versus-guessing` |
| 7 | Across 260 configurations, multi-agent setups changed success by +80.8% on decomposable financial reasoning and -70.0% on sequential planning, and by -0.3% on average across all of them (preprint) | `multi-agent-scaling-by-task` |
| 7 | Users accepted 93% of a coding agent's permission prompts, and a dangerous command swapped into each session was caught 13.6% of the time, falling to about 5% after 50 or more prior prompts (vendor-run) | `permission-prompt-approval-fatigue` |
| 8 | A function-calling agent on a retail benchmark scored 61.2% at pass^1 and under 25% at pass^8, where pass^k requires all k trials of a task to succeed (peer-reviewed) | `tau-bench-pass-k` |
| 8 | On 45 hard coding tasks, swapping the harness around a fixed model flipped a median 13% of outcomes, the same as rerunning an unchanged setup, and a 13-point gap would be detected about half the time (preprint) | `harness-swap-rerun-noise` |
| 8 | Among practitioners with deployed agents, 68% (41 of 60) reported at most 10 autonomous steps before human intervention, and 74% (23 of 31) relied on manual human evaluation (peer-reviewed survey) | `deployed-agents-practice-survey` |
| 9 | An exploit agent that solved no tasks scored 100% on three coding and terminal benchmarks by attacking their graders, one exploit being a conftest.py of about ten lines (independent audit) | `benchmark-exploit-agent` |
| 9 | Maintainers reviewing 296 agent pull requests would not have merged roughly half of those that passed the tests, and the automated grader averaged 24.2 points above their decisions (independent) | `swe-bench-maintainer-review` |
| 9 | A frontier model passed 54% of tasks whose tests contradict each other, so any pass is cheating, and an option to flag the task for a human cut that to 9% (peer-reviewed) | `impossible-tasks-test-exploitation` |
| 10 | In a randomized trial, 16 experienced developers took 19% longer with AI tools allowed and afterwards believed they had been 20% faster (independent preprint) | `metr-2025-developer-rct` |
| 10 | Three randomized field experiments with 4,867 developers found that access to a code-completion tool raised completed pull requests by 26.08% (working paper; two authors worked at Microsoft, where one experiment ran) | `copilot-field-experiments` |

## Anti-patterns

- An agent loop per row, where a per-record pipeline with counts in code would do
- A language model as the forecaster, where a statistical baseline was never run
- A language model as the solver, where a solver could certify the optimum
- A solver's UNKNOWN after a time limit reported as infeasible
- A correlational answer to a causal question, or a risk score presented as a treatment recommendation
- Text-to-SQL on unmodeled tables, where governed metric definitions were needed
- Top-k retrieval reported as a complete list, or "no results" read as proof of absence
- Every record classified for a request about main themes or rough shares, where a sample with a stated sampling frame would do
- The whole corpus placed in context for an aggregation question
- Moving on, a click, or a thumbs rating used as a quality label without an audit
- A model's stated confidence used as a calibrated probability
- Preprocessing fitted before the split, or one customer on both sides of it
- Self-critique offered as verification where a sound checker exists
- Tests the agent can edit, treated as acceptance
- A benchmark score quoted without its harness, verifier, version, or the team that built it
- One run reported as a system's reliability, or accuracy reported without coverage
- A harness change credited with a gain smaller than the rerun noise
- A retry after a timed-out write under a new operation identity
- A compensating action described as a rollback
- An approval reused after the artifact changed
- Per-action approval prompts as the main control, where users accept nearly all of them
- Multi-agent fan-out on sequential work
- Whole-context rewriting of a playbook, where itemized updates were needed
- A vendor's figure from one setup quoted as a universal speedup or saving
- A price, a version, or a model's availability taken from the course instead of its owner
- A component added because a reference diagram has one
- The same recommendation repeated unchanged across projects with different constraints
