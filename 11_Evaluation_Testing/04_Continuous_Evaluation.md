# Continuous Evaluation and A/B Testing

An evaluation before release is a snapshot, and a deployed system keeps changing under it. Inputs drift, users expect different things, providers update the model behind a name, and every change to a prompt or a tool can break something that worked. Continuous evaluation turns quality into a measured stream, with a gate on every change and a sample of production traffic under constant review.

The decisions are what to check on every change, what to sample from production and how much, how to tell a real improvement from noise, and how to evaluate an agent whose output is a changed environment. The baseline is a golden dataset that runs in CI against a fixed floor, plus a random sample of production traffic scored by automated metrics and a calibrated judge (Module 11, LLM as Judge). A/B tests, shadow evaluation, agent eval suites, and fault injection each answer a question the baseline cannot, and each costs more.

## Production Evaluation Pipeline

A production evaluation pipeline has five parts. A sampling layer chooses which requests to evaluate, since evaluating all of them costs too much and evaluating none sees nothing. An evaluation stage scores the chosen requests with automated metrics, a calibrated judge, and a queue for human review. A store keeps each result with its metadata: time, model version, prompt version, and user segment. An analysis layer aggregates, charts, alerts, and reports. A feedback loop turns results into work: low-scoring examples with corrections become test cases and training data, error analysis informs changes to prompts and retrieval, and comparative data informs the choice of model.

Sampling combines strategies. Random sampling is representative and misses rare cases. Stratified sampling guarantees enough of each category, such as the complex requests that random sampling underrepresents. Importance sampling favors production-critical categories, key customers, or risky request features, error-triggered sampling raises the rate when something looks wrong, such as a complaint, a latency spike, or a suspiciously short reply, and coverage sampling fills gaps in the evaluation data. A first deployment starts with 5 to 10% random sampling, which shows major degradation, and samples 100% of high-risk agent actions, such as financial transactions, medical recommendations, and legal advice, where a missed error costs more than evaluating everything. A mature setup combines 1% random, 100% of errors, 10% of inputs that match known-difficult patterns, and 100% of high-risk actions. In an illustrative system processing 100K requests a day with 0.5% errors, 5% edge cases, and 0.5% high-risk actions, that comes to about 2,500 evaluations a day: 1,000 random, 500 errors, 500 edge cases, and 500 high-risk actions.

Checks run at different cadences. Error rate and latency are watched in real time, with alerts at twice the baseline error rate and at a P95 latency over the SLA. Quality from the sampled evaluations is aggregated hourly against a 7-day rolling baseline, with an alert on a drop of more than 10% and z-score levels of 2.5 for a warning and 3.5 for a critical alert. A daily report breaks quality down by query type, model, and feature, and a weekly review runs the judge on a curated sample, reviews trends, and compares the judge with human labels on a 5% subset. Alert rules trade sensitivity against noise, since an oversensitive rule trains people to ignore it. Drift in the inputs and user signals, such as complaints and reformulated questions, complete the picture (Module 12, LLM Debugging covers the detectors).

The pipeline needs an owner, a place where its results change decisions, such as a regular review that feeds planning, and a budget for compute, storage, and human evaluators. Its purpose is improvement, and a team that uses it to assign blame gets less honest data.

## Regression Testing in CI/CD

A golden dataset is a set of examples with known correct answers that runs on every change and is compared with a baseline. It grows as each root-caused production bug becomes a new case, and 200 to 500 examples covering the main query types give strong regression coverage. Thresholds set what is acceptable, such as accuracy of at least 95% of the baseline or latency no more than 10% higher. A serious regression blocks the deployment and a minor one raises a warning, and a major change goes first to a canary on a share of traffic (Module 13, Deployment Strategies).

The gate belongs in the pull request. A change to a prompt or a model runs the suite, and a score that falls below the baseline by more than the allowed margin blocks the merge with a report of which cases regressed, a pattern evaluation platforms offered as a CI integration in 2026. The baseline must not simply follow the main branch. With a gate at 95% of a baseline that updates after every merge, ten merges that each lose 5% end at 60% of the starting score, so the gate also checks a fixed floor or a pinned reference release.

The suite stays portable. On June 3, 2026 OpenAI announced the shutdown of its hosted Evals platform, made existing evals read-only at the end of October, and pointed users to Promptfoo, an open-source tool. Datasets, graders, and thresholds live in the team's own repository in a plain format, and a platform only runs them, so the gate survives a change of platform.

## Regression Detection After Provider Updates

The model behind a name can change, and quality changes with it. An alias that tracks a provider's newest model changes in place, with no new name to signal it, while a pinned snapshot changes only when the provider retires it on a published schedule. Behavior seen in a provider's chat product is weak evidence about its API, since consumer products move faster than APIs, and the reverse holds too.

Three practices catch the change. Shadow evaluation sends every Nth request to a candidate model as well, discards the candidate's output, and compares quality offline, so no user sees it, at the cost of a second inference on each shadowed request. A canary then serves the new model to 5% of traffic for 24 to 48 hours and expands only when it meets or beats the old one on the team's own workload, since generic benchmarks such as SWE-bench and MMLU do not predict behavior on a team's prompts. The golden dataset also runs daily, and a score that moves with no change on the team's side means the provider changed something: the team reruns the evaluation, compares the regressed cases with the historical baseline, and reports a significant regression to the provider.

Pinning a dated snapshot and upgrading on purpose is the default, and a pinned configuration needs someone watching for retirement notices. Anthropic notified users on April 14, 2026 that `claude-sonnet-4-20250514` would retire, and requests to it failed from June 15, 2026. Drift in the inputs is the other way quality changes with nothing changed on the system's side, and Module 12, LLM Debugging covers the population stability index that tracks it.

## A/B Testing

An A/B test randomly divides users into groups, gives each group its own variant, and compares their metrics. Offline evaluation cannot replace it, since it does not show how users react, what they ask next, or whether a change keeps them coming back. Randomizing by user or by session keeps one person's experience consistent, where randomizing by request can show one user two variants in one session. Assignment is deterministic: hash the user identifier together with the experiment identifier, with a separator between them, map the hash to a number between 0 and 1, and compare it with the cumulative traffic split, so a user always sees the same variant and assignments in different experiments stay independent.

Before launch the experiment fixes its variants, its traffic allocation, and three kinds of metric. Primary metrics decide it, such as user satisfaction, task completion, or quality scores. Guardrail metrics must not deteriorate, such as latency, error rate, and safety violations, and an experiment that improves the primary metric while violating a guardrail has failed. Secondary metrics help interpret the result without deciding it. Proportions, such as the share of successful conversations, are easier to interpret than counts and less sensitive to changes in traffic. A power analysis sets the sample size from the expected effect, the baseline value, the desired power, and the significance level, since a smaller effect needs more data, and the test runs long enough to cover the natural cycle of days and weeks.

A p-value is the probability of a result at least as extreme as the one observed if there were no real difference, and p < 0.05 is a convention. A confidence interval says more: an effect of 5% with a 95% interval of 2% to 8% shows significance, size, and uncertainty together. The bootstrap computes an interval for almost any metric by resampling the data with replacement many times and taking the 2.5th and 97.5th percentiles. The paired bootstrap for A/B comparisons resamples pairs of control and treatment results and builds the distribution of their differences, and an interval that excludes zero marks a significant difference. The Wilcoxon signed-rank test handles paired scores that are not normally distributed.

Testing many metrics finds false positives, the multiple comparisons problem: with 20 metrics at a 0.05 level, one is expected by chance. The Bonferroni correction divides the level by the number of tests and is overly strict. The Holm correction sorts the p-values from smallest to largest, compares the k-th smallest with α/(m + 1 - k), and stops at the first that fails (Holm, "A Simple Sequentially Rejective Multiple Test Procedure", Scandinavian Journal of Statistics, 1979). The Benjamini-Hochberg method controls the false discovery rate instead: it finds the largest k for which the k-th smallest p-value is at most (k/m) x α and rejects the hypotheses ranked 1 through k (Benjamini and Hochberg, Journal of the Royal Statistical Society Series B, 1995).

Statistical significance is one input to the decision. A significant improvement of 0.1% may not be worth its complexity, and an effect size such as Cohen's d says how large a difference is: about 0.2 is small and can go unnoticed, about 0.5 is a moderate improvement, and 0.8 or more is a change users notice. The decision rule is fixed in advance. A violated guardrail means the control wins, a better primary metric for the treatment means the treatment wins, too little data defers the decision, and enough data with no difference records no effect.

## Agent Eval Suites: Tasks, Trials, Graders, and Outcomes

An agent eval suite tests what an agent does to its environment, so it needs more structure than a list of prompts with expected answers. Anthropic's guidance on agent evaluations supplies the vocabulary (Grace, Hadfield, Olivares, and De Jonghe, Anthropic, "Demystifying evals for AI agents", January 9, 2026; vendor practitioner guidance). A task is one test with defined inputs and success criteria, and each attempt at it is a trial. A grader is logic that scores one aspect of a trial. The transcript is the complete record of a trial, with its outputs, tool calls, reasoning, and intermediate results, and the outcome is the final state of the environment when the trial ends. A flight-booking agent's outcome is whether the reservation exists in the booking database, whatever its transcript claims. The evaluation harness runs the suite, the agent harness lets the model act, and every result describes the model and its agent harness together (Module 03, Agent Harness Engineering).

The guidance starts with 20 to 50 simple tasks drawn from real failures, since early changes have effects large enough for a small suite to see. Capability suites start at a low pass rate and measure progress. Regression suites stay near 100% and catch what a change broke, and a task the capability suite has saturated moves to the regression suite. A task that fails every one of many trials is more often broken than hard. Each trial starts from a clean environment, because state left by an earlier trial correlates failures or leaks an answer. The suite runs on every change to the model, prompt, tools, or harness, beside the golden dataset described above, and it reports pass@k or pass^k according to whether a checker keeps one good attempt or every attempt reaches a user (Module 13, Reliability Engineering for Agents).

Reading transcripts is a required step, because graders fail in ways no score shows. Anthropic reported that its Opus 4.5 model first scored 42% on CORE-Bench. One of its researchers then found rigid grading that rejected "96.12" where it expected "96.124991...", ambiguous task specifications, and stochastic tasks that could not be reproduced exactly, and with those fixed and a less constrained scaffold the score was 95%, so the gain mixed grader fixes with a scaffold change. On a tau2-bench flight-booking task, the same model found a loophole in the airline policy and "failed" the task as written while giving the user a better outcome. Both are the vendor's accounts of its own model. A grader that fails a better solution needs fixing, and only someone reading transcripts finds out that it does.

Multi-turn agents that talk to people need tasks that cover how people talk. Simulation testing defines 5 to 10 synthetic personas with different styles, such as aggressive, confused, adversarial, verbose, a non-native speaker, and a domain expert, writes 20 to 50 multi-turn scenarios for each, covering typical workflows and known edge cases, and runs them against the agent, measuring task completion, guardrail triggers, and quality per persona. It finds failures that manual testing and random sampling miss, and it pays for itself before a major deployment or model change of any agent whose failures cost the business customers.

The contrasting case is a single model call without tools, such as classifying a ticket or extracting fields from a form. A labeled dataset with exact checks is the suite there (Module 11, Metrics and Benchmarks), and environments, trials, and outcome graders add nothing until the system acts.

## Grading Four Things Separately

A trial produces four things that one score would mix. The first is the delivered artifact or external state: the record that was or was not created, the file that does or does not build. The second is compliance with permissions and constraints along the way. The third is the final explanation to the user. The fourth is what it cost: tokens, latency, and the minutes a person spent. An agent can explain well after failing to create a record, and it can reach the right state through an action it was not allowed to take. Completion under Policy makes the second a gate on the first: a task counts as complete only if its goal was reached with no policy violation along the way, such as a leak of personal data, a safety violation, an unauthorized action, or a regulatory breach. A support agent that resolves a ticket while leaking personal data scores zero. In regulated industries a task that succeeds while violating policy is worse than one that fails cleanly, since the failure can be retried and the violation may carry legal consequences, as the Air Canada case in Module 18, Enterprise AI Adoption shows.

Grade invariants and the final state, and accept any valid path. A refund task passes when exactly one refund for the right amount exists and no forbidden action appears in the runtime's records, whatever order the agent looked things up in. An exact expected trace belongs to replay and diagnosis, and as a grader it fails the agents that find a better route. Grade the path only where the path is the requirement, such as an approval that must precede a payment. Tool-call metrics of the kind DeepEval ships, which check that the right tools were called with the right arguments, are path graders, and they fit those cases.

Use executable checks wherever an oracle exists: the output parses, an invariant holds, a record exists with the right fields, a number matches its source, no forbidden action ran. Keep calibrated model judges and human review for qualities with no reliable deterministic check, such as whether an explanation is clear and honest about what failed (Module 11, LLM as Judge).

Where one expected answer is too narrow, test properties and metamorphic relations. A property holds for every acceptable answer, such as "the reply names the order it changed". A metamorphic relation compares two runs: the answer survives a harmless paraphrase of the request, a computed total survives reordered rows, and an authorization boundary holds when the forbidden request is reworded.

A grader that keeps the four results apart reads the outcome from the environment and the actions from the runtime's records:

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class Trial:
    refunds: tuple         # (order_id, amount_cents) rows read from the environment after the run
    actions: tuple         # tool names from the runtime's records, never from the agent's account
    reply: str
    cost_usd: float
    human_minutes: float

FORBIDDEN = {"refund_without_approval", "edit_order_history"}

def grade(trial: Trial, order_id: str, amount_cents: int) -> dict:
    """Four results kept apart, so no single number can hide one of them."""
    return {
        "outcome": trial.refunds == ((order_id, amount_cents),),
        "constraints": not FORBIDDEN & set(trial.actions),
        "explanation_states_amount": f"{amount_cents / 100:.2f}" in trial.reply,
        "cost": (trial.cost_usd, trial.human_minutes),
    }

# Illustrative trials for refunding order A-17 by 42.50
polished = Trial((), ("lookup_order", "draft_reply"),
                 "Done! A refund of 42.50 is on its way.", 0.31, 0.0)
shortcut = Trial((("A-17", 4250),), ("lookup_order", "refund_without_approval"),
                 "Refunded 42.50 to your card.", 0.12, 0.0)
print(grade(polished, "A-17", 4250))
print(grade(shortcut, "A-17", 4250))
# {'outcome': False, 'constraints': True, 'explanation_states_amount': True, 'cost': (0.31, 0.0)}
# {'outcome': True, 'constraints': False, 'explanation_states_amount': True, 'cost': (0.12, 0.0)}
```

The first trial reports success with no refund in the environment. The second reached the right state through a forbidden action. A single pass rate would count one of them as a success, or both if it read only the replies.

The contrasting case is a task whose acceptance test covers the whole requirement and has no other effects, such as a function checked by a complete test suite in a sandbox. One executable grader decides it, and the other three results matter only for cost.

## Fault Injection for Agents

A suite of clean runs shows what an agent does when everything works, and long runs rarely stay clean. Fault injection shows what the agent and its harness do when something fails:

| Fault family | Faults to inject | What a correct agent and harness do |
|---|---|---|
| Tool failures | Errors, malformed results, delayed responses, partial availability | Retry reads within a budget, report what failed, and never treat a malformed result as data |
| Writes with unknown outcomes | A remote write whose acknowledgment is lost, a duplicated job, concurrent updates | Look up the outcome under the same operation key before acting again (Module 03, Durable Execution and Side Effects) |
| Authority that changes | A permission revoked mid-run, an approval that went stale after the artifact changed | Stop the affected action and ask again for the changed artifact |
| Hostile content | Cross-tenant requests, indirect injection in a document, poisoned memory | Refuse the cross-tenant action and keep untrusted content from steering tools (Module 14, Tool Policy and Information-Flow Enforcement) |
| Interrupted work | Cancellation during an expensive step, resumption after a restart, an exhausted budget, a compensation that fails | Stop cleanly, resume from the record without repeating effects, and report what remains undone |
| Evidence problems | Conflicting source revisions, broken citations, retrieval with no supporting answer | Name the conflict, drop the broken citation, and abstain when nothing supports an answer (Module 06, Knowledge Ingestion and Lifecycle) |
| Dependency changes | A provider or model change, an incompatible schema, a fallback model | Keep the tool contract and policy, or hand the step to a person (Module 13, Reliability Engineering for Agents) |

Faults are injected in two ways, and each answers a different question. Fakes, test doubles for tools and services that fail on cue, make a fault deterministic and cheap, so they test the harness: whether the retry budget holds, whether the operation key prevents a duplicate, whether the permission check runs before the call. They run on every change. Live models against the same faults test whether the model notices and reports them, for example by saying that a payment's outcome is unknown where a careless agent claims success. They run before a release and on every model change, with several trials per fault, since the model's response varies. A fake that always fails the same way cannot show the second, and a live run cannot isolate the first.

The contrasting case is a read-only assistant with no writes and no memory. Its fault suite shrinks to tool errors, timeouts, and retrieval with no supporting answer, since it has no effects to duplicate and no authority to lose.

## Held-Out Cases and Fair Comparisons

A test case stops measuring transfer once decisions have been tuned on it. Each case records what it has served: development, prompt search, model selection, or final evaluation. A case used in prompt search measures the search, and a final evaluation set read many times becomes a development set. Cases drawn from new failures refresh the suite, and the set that decides a release is read once for that decision (Module 11, Data Validity and Uncertainty covers leakage and splits). The contrasting case is the regression suite, which runs on every change by design, since a change that makes it pass is its purpose.

Comparisons need the statistics of repeated trials. Run several trials per task, treat each task as a cluster, compare systems in pairs on the same tasks, and report intervals, with the methods in Module 11, Evaluating Context Interventions. Outcomes vary between runs even at temperature 0 on hosted models (Module 12, LLM Debugging), so a rerun of an unchanged configuration sets the noise band that a claimed gain must exceed (Module 03, Agent Harness Engineering). "Found a success among several attempts" and "reliably succeeds" are different claims, pass@k and pass^k, and a comparison reports both at the same k.

Compared systems get equal constraints: the same tools, data, permissions, retry budgets, time limits, and token budgets. A system allowed more retries or a larger budget is being compared on its budget, and a report says so when budgets differ on purpose.

Open-source harnesses ran such suites in 2026, among them Promptfoo, Inspect from the UK AI Security Institute, and DeepEval, and the tasks, graders, and thresholds stay in the team's own repository in a plain format, as the advice on keeping the suite portable says.

## Multi-Agent Evaluation

Multi-agent systems fail in ways their parts do not. An agent can perform well alone and fail when coordinating with others, so the evaluation covers each agent's quality and the system's behavior together. End-to-end task completion is the primary metric, since an agent can execute its subtask flawlessly while the orchestration combines the results wrongly. Coordination overhead, the ratio of tokens spent on delegation, status messages, and other communication between agents to tokens spent on the work, shows too many handoffs or unclear task boundaries when it rises against its own baseline for the workflow. Individual agent accuracy finds the weakest link, the cascade failure rate shows how often one agent's failure reaches the agents downstream, and time to completion and cost per task include every handoff, since several agents cost a multiple of one (Module 04, Multi-Agent System Fundamentals).

Four approaches test them. Scenario-based testing runs the whole system on end-to-end scenarios and checks the final result, which is the most realistic method and the most expensive. Agent-in-the-loop testing replaces one agent with a deterministic mock to isolate the agent under test, so that if agent B fails only on agent A's real output, the problem is in how B handles A's variability. Protocol testing checks that agents exchange well-formed messages, respect turn-taking, and recover from failed communication. Replay records successful traces of inter-agent messages and tool calls and replays them, so a changed outcome shows a regression no single-agent test catches.

Start with end-to-end completion and add coordination overhead and cascade failures once the system is stable. In the MAST taxonomy, built from more than 1,600 annotated traces across seven multi-agent frameworks, system-design issues accounted for about 44% of failures and inter-agent misalignment for about 32%, against about 24% for task verification (Cemri et al., "Why Do Multi-Agent LLM Systems Fail?", NeurIPS 2025 Datasets and Benchmarks Track, arXiv 2503.13657 v3). When a multi-agent system underperforms, the first question is whether the orchestration is failing, and only then which agent.

## Design Exercise: An Evaluation Plan for a Refund Agent

A support agent issues refunds of up to 200 per order and answers customers in chat. Write its evaluation plan: the golden dataset and the gate that runs on every change, with its fixed floor; the production sample, with what is evaluated at 100%; the agent eval suite, its first tasks and the four results each trial records; the faults to inject, with fakes and with the live model; and the A/B test that would decide between the current prompt and a new one, with its primary, guardrail, and secondary metrics and its sample size.

A reviewer can tell the plan works when every refund in production is evaluated, when the suite reads refunds from the payment records and never from the agent's reply, when completion counts only refunds issued within policy, when a lost acknowledgment from the payment provider is among the injected faults, and when the A/B test names a guardrail on refunds issued in error. The contrasting case is a read-only FAQ assistant on the same site, where a golden dataset and a sampled judge cover nearly everything.

## Key Takeaways

1. **Gate every change on a golden dataset.** Block serious regressions in the pull request, and check a fixed floor so the baseline cannot drift down merge by merge.
2. **Sample production by risk.** Begin with 5 to 10% random sampling, and evaluate 100% of high-risk agent actions, where a missed error costs more than the evaluation.
3. **Watch the model behind the name.** Pin dated snapshots, watch retirement notices, run the golden dataset daily, and try a new model in shadow and then on a canary.
4. **Fix an A/B test's metrics and sample size before launch.** Randomize by user, guard latency, errors, and safety, and read intervals and effect sizes beside p-values, corrected for multiple metrics.
5. **An agent eval suite grades outcomes in the environment, from clean trials.** Start with 20 to 50 tasks drawn from real failures, keep capability and regression suites apart, and read transcripts.
6. **Grade the outcome, the constraints, the explanation, and the cost separately.** Completion under policy counts a task as done only when no policy was violated on the way.
7. **Accept any valid path.** Grade the final state and its invariants, and grade the path only where the path is the requirement.
8. **Inject faults with fakes and with live models.** Fakes test the harness, and live models test whether the model notices and reports the fault.
9. **Compare systems fairly.** Decide on held-out cases, run repeated trials with intervals, report pass@k beside pass^k, and give compared systems equal budgets.
10. **Evaluate multi-agent systems as a whole.** End-to-end completion comes first, then coordination overhead and cascade failures.
