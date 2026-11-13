# Continuous Evaluation and A/B Testing

## From One-Time Evaluation to Continuous Monitoring

One-time evaluation before release is necessary but insufficient. A model can degrade in production due to input data drift, changing user expectations, and external dependency updates.

Continuous evaluation transforms evaluation from a point-in-time event into an ongoing process. Every request is a potential source of quality information. Every system change is a reason for regression testing.

**Goals:** early detection of problems before mass user impact, tracking long-term quality trends, validating hypotheses through A/B tests, accumulating data for training and improvement.

## System Architecture

**Sampling layer**: a mechanism for selecting requests for evaluation. You cannot evaluate every request (too expensive), and you cannot evaluate none. The sampling strategy determines which requests go to evaluation.

**Evaluation pipeline**: the actual evaluation of selected requests: automated metrics, LLM judge, queue for human evaluation.

**Storage layer**: storing results with metadata: timestamp, model version, prompt version, user segment.

**Analysis layer**: aggregation, visualization, statistical analysis. Dashboards, alerts, reports.

**Feedback loop**: using results for improvement: data for fine-tuning, identifying problematic patterns, informing prompt decisions.

## Sampling Strategies

**Random sampling**: randomly selecting X% of traffic. Ensures representativeness but may miss rare important cases.

**Stratified sampling**: selection accounting for categories. If 80% of traffic is simple questions and 20% is complex, random sampling yields few complex examples. Stratified sampling ensures proportional or balanced representation.

**Importance sampling**: prioritizing "important" requests by category (production-critical), user characteristics (enterprise), or request features (long, contains specific words).

**Error-triggered sampling**: increased selection when a problem is suspected: user complaint, latency increase, suspiciously short response.

**Coverage sampling**: targeted selection to fill gaps. If certain request types are underrepresented in evaluation data, their sampling rate is increased.

**Practical starting point:** Begin with random sampling at 5-10% of traffic. This is sufficient for detecting major quality degradation. Increase to 100% sampling for high-risk agent actions: financial transactions, medical recommendations, legal advice, any action with material consequences for users. The cost of evaluating every request is justified when the cost of a missed error is high.

## A/B Testing

The gold standard for comparing variants in production. Users are randomly divided into groups, each receives its own variant, and metrics are compared.

**Why A/B is better than offline evaluation:** offline tests use historical data and simulations. They do not account for all aspects of real usage: how users react, what follow-up questions they ask, whether the change drives engagement.

**The unit of randomization matters.** Randomizing by request can result in one user seeing different variants within a session, which is confusing. Randomizing by session or user ensures a consistent experience.

**Sample size** determines statistical power. The smaller the expected effect, the more data is needed. A power calculator helps determine the required size before starting the test.

**Duration** must cover natural variability: day of week, time of day, seasonality. A short test yields misleading results.

## Metrics for A/B Tests

**Guardrail metrics**: must not deteriorate: latency, error rate, safety violations. If an experiment improves the target metric but violates guardrail criteria, the experiment is unsuccessful.

**Primary metrics**: the main target metrics of the experiment: user satisfaction, task completion, quality scores.

**Secondary metrics**: additional metrics for understanding the effect. They do not directly determine the decision but help interpret results.

**Relative vs absolute:** "proportion of successful conversations" (relative) vs "number of successful conversations" (absolute). Relative metrics are more interpretable and less sensitive to traffic changes.

## Statistical Significance

**p-value** shows the probability of observing such an extreme or more extreme result given no real difference exists. p < 0.05 is traditionally considered significant (a convention, not a law). We test the null hypothesis (H0: no difference) against the alternative (H1: there is a difference).

**Confidence intervals** provide a range of plausible values for the true effect. "Effect of 5% with a 95% confidence interval [2%, 8%]" is more informative than simply "p < 0.05". It shows significance and magnitude and uncertainty.

**Computing confidence intervals:**

Bootstrapping (recommended for most cases), resample data with replacement multiple times, compute the metric for each sample, take the 2.5% and 97.5% percentiles of the distribution.

Paired Bootstrap for A/B comparisons: resample pairs (control, treatment), compute the mean difference for each iteration, build the distribution of differences. If the confidence interval does not contain 0, the difference is significant.

Wilcoxon Signed-Rank Test for paired data with non-normal distribution: compute differences between pairs of scores, rank the absolute values of differences, sum the ranks of positive differences, compute the p-value.

**The multiple comparisons problem:** with 20 metrics and a significance level of 0.05, one false positive finding can be expected by chance.

Bonferroni correction: divides the significance level by the number of tests (α/m), but is overly strict.

Holm-Bonferroni correction is less conservative: it sorts the p-values from smallest to largest, compares the k-th smallest with α/(m + 1 - k), so the threshold loosens from α/m toward α, and stops at the first p-value that fails (Holm, "A Simple Sequentially Rejective Multiple Test Procedure", Scandinavian Journal of Statistics, 1979).

Benjamini-Hochberg FDR method: controls the false discovery rate: sorts the p-values from smallest to largest, finds the largest k for which the k-th smallest is at most (k/m) x α, and rejects the hypotheses ranked 1 through k, including any ranked below k whose p-value missed its own threshold (Benjamini and Hochberg, "Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing", Journal of the Royal Statistical Society Series B, 1995).

**Practical significance** differs from statistical significance. A statistically significant improvement of 0.1% may not be worth the complexity.

**Effect size** helps assess practical importance. Cohen's d shows the standardized difference: a small effect (~0.2) can be statistically significant and still unnoticeable in practice, a medium one (~0.5) is a moderate improvement, and a large one (>= 0.8) is a change users will notice.

## Production Evaluation Pipeline

The difference between "we evaluate" and "we have a production evaluation system" is the pipeline: an automated, continuously running process that detects quality issues before users do.

**Sampling strategy for production.** Once the 5-10% starting sample has established a baseline, a mature setup combines multiple strategies: 1% random (baseline quality monitoring: cheap, continuous, representative), 100% errors (every error is evaluated to understand failure modes and detect systemic issues), 10% edge cases (queries that match known-difficult patterns: long inputs, multi-language, adversarial-looking), and 100% high-risk actions (financial transactions, medical recommendations, any action with material consequences). This gives coverage at manageable cost. In an illustrative system processing 100K requests a day with 0.5% errors, 5% edge cases, and 0.5% high-risk actions, it evaluates about 2,500 requests daily: 1,000 random, 500 errors, 500 edge cases, and 500 high-risk actions.

**Evaluation frequency and alert thresholds.** Real-time: error rate monitoring (alert on >2x baseline), latency monitoring (alert on P95 exceeding SLA). Hourly: aggregated quality metrics from sampled evaluations (alert on >10% quality drop vs 7-day rolling average). Daily: quality report with breakdown by query type, model, and feature. Weekly: deep-dive analysis including LLM-as-Judge evaluation on a curated sample, trend review, and comparison with human evaluation on a 5% subset.

**Merge-blocking quality gates.** Evaluation platforms such as Braintrust and DeepEval offered merge-blocking quality gates in 2026: a pull request that changes a prompt or model is blocked when evaluation quality drops below a configured threshold. This integrates evaluation directly into the development workflow, not just the production monitoring workflow. The pattern: developer changes prompt, then CI runs evaluation suite, then if score drops below baseline - N%, the PR is blocked with a clear report of which test cases regressed, then developer fixes the regression before merging.

**Keep the suite portable.** Hosted evaluation platforms can close. On June 3, 2026, OpenAI announced the shutdown of its hosted Evals platform, made existing evals read-only at the end of October, and pointed users to Promptfoo, an open-source tool (OpenAI API deprecations page). Keep datasets, graders, and thresholds in your own repository in a plain format, and treat the platform as a runner, so the CI gate survives a change of platform.

## Regression Detection After Provider Updates

One of the most insidious quality issues in LLM applications: the model behind a name changes, and your system's quality changes with it, sometimes improving, sometimes degrading. An alias that tracks a provider's newest model changes in place, with no new name to signal it; a pinned snapshot changes only when the provider retires it on a published schedule. Consumer products also move faster than APIs. ChatGPT stopped offering GPT-5.2 on June 12, 2026 and continued its conversations on GPT-5.5, while the API scheduled the matching gpt-5.2-chat-latest model for removal on August 10, 2026 (OpenAI ChatGPT release notes and API deprecations page). Behavior seen in a chat product is weak evidence about the API, and the reverse.

**Shadow evaluation.** Run every Nth request through both the current model and a "shadow" model (the candidate or the provider's latest version). Compare quality metrics between the two without exposing the shadow model's output to users. When the shadow model consistently outperforms the current model: upgrade with confidence. When it underperforms: stay on the current version and investigate.

**A/B quality comparison for model changes.** When a provider releases a new model version, do not switch production immediately. Run a canary: 5% of traffic on the new model, 95% on the old. Compare quality metrics over 24-48 hours. Only expand when the new model meets or exceeds the old model's quality on your specific workload. Generic benchmarks (SWE-bench, MMLU) do not predict how the model will behave on your prompts.

**What to do when model behavior changes silently.** Provider-side model updates (without version change) can alter behavior. Detection: monitor quality metrics on the golden dataset daily. If scores change with no code change on your side: the provider updated something. Response: re-run the golden dataset evaluation, compare with the historical baseline, identify which test cases regressed, and file a support ticket with the provider if the regression is significant. Longer term: maintain a version-pinned model configuration where possible (many providers publish dated snapshot identifiers alongside short aliases) and upgrade explicitly rather than tracking the latest alias. Note: Anthropic notified users on April 14, 2026 that `claude-sonnet-4-20250514` would retire, and requests to it failed from June 15, 2026 (Anthropic, model deprecations page), a real-world example of why version-pinned configurations need someone watching for deprecation notices.

## Regression Testing in CI/CD

**Golden dataset**: a set of examples with known correct answers. With every change, the golden dataset is run and compared against the baseline. The golden dataset should grow over time: every production bug that is root-caused becomes a new test case. A golden dataset of 200-500 examples covering all major query types provides strong regression coverage.

**Regression thresholds**: acceptable degradation. "Accuracy >= 95% of the baseline level" or "Latency must not increase >10%".

**Blocking vs warning**: serious regressions block deployment, minor ones generate warnings. Platforms such as Braintrust and DeepEval offered this as a CI integration in 2026.

**Incremental testing**: for major changes, first test on a portion of traffic (canary deployment), then gradually expand.

## Monitoring and Alerting

**Quality metrics**: regular sampling and evaluation of response quality. Trends, anomaly detection.

**Latency metrics**: response time, broken down by component (model, retrieval, post-processing).

**Error metrics**: types, frequency, correlations with other factors.

**User signals**: explicit feedback (ratings, complaints), implicit signals (abandonment, reformulations).

**Drift detection**: changes in the distribution of input data. If request characteristics change, the model may perform worse.

**Alerting rules** balance sensitivity and specificity. Overly sensitive rules create alert fatigue, insufficiently sensitive ones miss problems.

## Feedback Loops

**Collecting training data**: examples with low scores and corrections become training data.

**Prompt optimization**: error analysis informs prompt changes.

**Model selection**: comparative data helps choose between models.

**Retrieval optimization**: in RAG systems, faithfulness analysis informs retrieval improvements.

**User experience**: understanding failure modes helps improve UX (better fallback options, clear limitations).

## Organizational Aspects

**Ownership**: who is responsible for the evaluation system? A dedicated team or part of the platform team?

**Processes**: how do results influence decisions? Regular review meetings, integration into planning.

**Culture**: evaluation as assistance, not policing. The goal is improvement, not blame.

**Resources**: evaluation requires compute resources, storage, and possibly human evaluators. Budget accordingly.

## Running the Experiment

Experiment management creates an experiment with configuration: variants, traffic allocation, primary and guardrail metrics. Before launch, power analysis is conducted to determine the required sample size based on the expected effect size, baseline metric, desired test power, and significance level.

Assign variants deterministically: hash the user identifier together with the experiment identifier, with a separator between them, map the hash to a number between 0 and 1, and compare it with the cumulative traffic split. One user then always sees one variant, and assignments in different experiments stay independent.

Metric collection records each event tied to the experiment, variant, user, and timestamp. Data is aggregated by variant.

Results analysis compares variants on primary metrics, checks guardrail criteria, and computes statistical significance through p-values and confidence intervals. The winner is determined: if any guardrail is violated: control wins; if the primary metric is better for treatment, treatment wins; if data is insufficient: the decision is deferred; if data is sufficient but there is no difference: no effect is recorded.

Continuous production evaluation asynchronously processes requests: the sampling service decides whether to evaluate a request (error-triggered, importance-based, or stratified strategies); if the request is selected: an evaluation chain is launched; the result is saved and checked for anomalies; metrics are updated in real time.

Periodic analysis (hourly) aggregates metrics over the window, compares with the previous week's baseline, computes z-scores, and sends alerts for significant deviations (z > 2.5 for WARNING, z > 3.5 for CRITICAL).

Regression testing in CI runs the golden dataset on every commit, compares the result with the baseline, and sorts regressions into blocking and warning: a blocking regression fails the build, and a minor one passes with a warning. Do not let the baseline simply follow main. With a gate at 95% of a baseline that updates after every merge, ten merges that each lose 5% end at 60% of the starting score, so gate against a fixed floor or a pinned reference release as well.

---

## Simulation Testing with Synthetic Personas

Automated evaluation catches regressions, and A/B testing validates improvements. But neither systematically explores the space of possible user interactions. **Simulation testing** fills this gap by generating hundreds of synthetic multi-turn conversations to find edge cases that are impossible to discover through manual testing or random sampling.

**The pattern:**
1. Define 5-10 synthetic user personas with different interaction styles: aggressive (demanding, impatient), confused (unclear queries, frequent topic changes), adversarial (intentionally trying to break the agent), verbose (long rambling inputs), non-native speaker (grammatical errors, unusual phrasing), domain expert (uses technical jargon, tests depth)
2. For each persona, generate 20-50 multi-turn conversation scenarios covering typical workflows and known edge cases
3. Run all conversations against the agent, measuring: task completion rate per persona, guardrail trigger rate, response quality scores, failure modes

**Tools:** in 2026, Maxim AI offered end-to-end simulation with synthetic personas and multi-turn trajectory testing, including follow-up questions, corrections, and escalation, and the open-source DeepEval offered synthetic conversation generation with configurable personas and automated evaluation.

**When to use:** Before any major deployment or model change for user-facing agents. The investment (setting up personas and scenarios) pays for itself by catching failures that would otherwise reach production users. Particularly valuable for customer service agents, onboarding assistants, and any agent where user dissatisfaction has direct business cost.

---

## Agent Eval Suites: Tasks, Trials, Graders, and Outcomes

An agent eval suite tests what an agent does to its environment, so it needs more structure than a list of prompts with expected answers. Anthropic's guidance on agent evaluations supplies the vocabulary (Grace, Hadfield, Olivares, and De Jonghe, Anthropic, "Demystifying evals for AI agents", January 9, 2026; vendor practitioner guidance). A task is one test with defined inputs and success criteria, and each attempt at it is a trial. A grader is logic that scores one aspect of a trial. The transcript is the complete record of a trial, with its outputs, tool calls, reasoning, and intermediate results, and the outcome is the final state of the environment when the trial ends. A flight-booking agent's outcome is whether the reservation exists in the booking database, whatever its transcript claims. The evaluation harness runs the suite, the agent harness lets the model act, and every result describes the model and its agent harness together (Module 03, Agent Harness Engineering).

The guidance starts with 20 to 50 simple tasks drawn from real failures, since early changes have effects large enough for a small suite to see. Capability suites start at a low pass rate and measure progress. Regression suites stay near 100% and catch what a change broke, and a task the capability suite has saturated moves to the regression suite. A task that fails every one of many trials is more often broken than hard. Each trial starts from a clean environment, because state left by an earlier trial correlates failures or leaks an answer. The suite runs on every change to the model, prompt, tools, or harness, beside the golden dataset described above, and it reports pass@k or pass^k according to whether a checker keeps one good attempt or every attempt reaches a user (Module 13, Reliability Engineering for Agents).

Reading transcripts is a required step, because graders fail in ways no score shows. Anthropic reported that its Opus 4.5 model first scored 42% on CORE-Bench. One of its researchers then found rigid grading that rejected "96.12" where it expected "96.124991...", ambiguous task specifications, and stochastic tasks that could not be reproduced exactly, and with those fixed and a less constrained scaffold the score was 95%, so the gain mixed grader fixes with a scaffold change. On a tau2-bench flight-booking task, the same model found a loophole in the airline policy and "failed" the task as written while giving the user a better outcome. Both are the vendor's accounts of its own model. A grader that fails a better solution needs fixing, and only someone reading transcripts finds out that it does.

The contrasting case is a single model call without tools, such as classifying a ticket or extracting fields from a form. A labeled dataset with exact checks is the suite there (Module 11, Metrics and Benchmarks), and environments, trials, and outcome graders add nothing until the system acts.

## Grading Four Things Separately

A trial produces four things that one score would mix. The first is the delivered artifact or external state: the record that was or was not created, the file that does or does not build. The second is compliance with permissions and constraints along the way. The third is the final explanation to the user. The fourth is what it cost: tokens, latency, and the minutes a person spent. An agent can explain well after failing to create a record, and it can reach the right state through an action it was not allowed to take. Completion under Policy, described below, makes the second a gate on the first.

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

Open-source harnesses for such suites changed hands and versions during 2026, so three appear here as dated examples. Promptfoo, under the MIT license, ran declarative evaluations and red-teaming from the command line and in CI, and on March 9, 2026 OpenAI announced that it was acquiring it, after which the project's README described it as part of OpenAI and still MIT-licensed. Inspect, from the UK AI Security Institute and also under the MIT license, provided components for prompts, tool use, and multi-turn dialog. DeepEval, under Apache 2.0 from the founders of Confident AI, offered pytest-style tests with agent metrics such as task completion and tool correctness. The tasks, graders, and thresholds stay in the team's own repository in a plain format, as the advice above on keeping the suite portable says.

## CuP: Completion under Policy

An evaluation metric that combines task success with compliance: a task is considered complete **only if it was accomplished without policy violations.**

**The problem it solves:** Traditional success metrics score a customer service agent that resolves a ticket as a success: even if the agent leaked PII, used inappropriate language, or violated a regulatory requirement during the resolution. CuP scores this as 0, not 1. The ticket was resolved, but the resolution violated policy.

**Definition:** CuP(task) = 1 if and only if:
- The task was completed successfully (goal achieved)
- AND no policy violations occurred during execution (no PII leaks, no safety violations, no unauthorized actions, no regulatory breaches)

**Why this matters for enterprise agents:** In regulated industries (finance, healthcare, legal), a task that succeeds while violating policy is worse than a task that fails cleanly: the failure can be retried, but the policy violation may have legal consequences. See the Air Canada case study (Module 18, Enterprise AI Adoption) for an example where an agent's "successful" response created a legal liability.

CuP aligns agent evaluation with what enterprise buyers care about: reliable outcomes within policy boundaries.

## Multi-Agent Evaluation

Evaluating multi-agent systems is fundamentally harder than single-agent evaluation. Individual agents may perform well in isolation but fail when coordinating with other agents. The evaluation must capture both individual agent quality and system-level behavior: communication efficiency, task completion rate, coordination overhead, and emergent failure modes that arise only from agent interactions.

### Metrics for Multi-Agent Systems

**Task completion rate**: does the system solve the end-to-end task? This is the primary metric. An individual agent may execute its subtask flawlessly, but if the orchestration fails to combine subtask results correctly, the system fails.

**Coordination overhead**: the ratio of coordination tokens (agent-to-agent communication, delegation messages, status updates) to productive tokens (actual work output). High overhead indicates architectural problems: too many handoffs, unclear task boundaries, or excessive confirmation loops. Baseline the ratio per workflow and investigate when it rises, since a healthy level depends on the task.

**Individual agent accuracy**: evaluate each agent independently on its subtask. This identifies the weakest link in the pipeline and determines where improvement effort should be focused.

**Cascade failure rate**: how often does one agent's failure propagate to downstream agents? Measures system resilience: a well-isolated system contains a failure where it starts, and a fragile one passes it downstream.

**Time to completion**: wall-clock time including all agent interactions and handoffs. Important for latency-sensitive applications where sequential agent coordination creates unacceptable delays.

**Cost per task**: total tokens consumed by all agents for a single task. Multi-agent systems cost a multiple of a single agent per task: Anthropic measured about 15 times the tokens of a chat interaction for its multi-agent research system, against 4 times for a single agent (June 2025). Coordination overhead, duplicated context, and inter-agent communication drive the gap.

### Evaluation Approaches

**Scenario-based testing**: define end-to-end scenarios with expected outcomes and run the full multi-agent system against them. Verify the final result, not just intermediate outputs. This is the most realistic evaluation method but also the most expensive, as it requires all agents to be running and interacting.

**Agent-in-the-loop testing**: replace one agent with a deterministic mock that produces known outputs, isolating the behavior of the agent under test. This is useful for debugging coordination issues: if Agent B fails only when Agent A provides real (variable) output, the problem is in how B handles A's output variability.

**Communication protocol testing**: verify that agents exchange well-formed messages, respect turn-taking conventions, handle unexpected responses gracefully, and recover from communication failures. This tests the integration layer independently of task quality.

**Regression testing**: record successful multi-agent traces (the full sequence of inter-agent messages and tool calls) and replay them periodically. Any deviation in outcome signals a regression. This catches subtle changes in agent behavior that do not surface in individual agent testing.

### Practical Recommendation

Start with end-to-end task completion rate as the primary metric. Add coordination overhead and cascade failure rate once the system is stable and the basic success rate is satisfactory. In the MAST taxonomy, built from more than 1,600 annotated traces across seven multi-agent frameworks, system-design issues accounted for about 44% of failures and inter-agent misalignment for about 32%, against about 24% for task verification (Cemri et al., "Why Do Multi-Agent LLM Systems Fail?", NeurIPS 2025 Datasets and Benchmarks Track, arXiv 2503.13657 v3): evaluate the system as a whole, not just its parts. When a multi-agent system underperforms, the first diagnostic question should be "is the orchestration failing?" rather than "is an individual agent failing?"

## Key Takeaways

- **Continuous evaluation transforms quality assurance from a one-time gate into an ongoing process.** Models degrade in production due to data drift, provider updates, and changing user expectations: one-time evaluation before release is necessary but insufficient.

- **Sampling strategy determines evaluation coverage and cost.** Start with 5-10% random sampling for baseline monitoring, but increase to 100% for high-risk agent actions where the cost of a missed error exceeds the cost of evaluation.

- **A/B testing is the gold standard for comparing variants in production.** Randomize by user (not request), define guardrail metrics that must not deteriorate, and run tests long enough to cover natural variability.

- **Regression detection after silent provider updates is critical.** Shadow evaluation and canary deployments catch quality changes before full rollout: generic benchmarks do not predict how a model update will behave on your specific prompts.

- **CuP (Completion under Policy) combines task success with compliance into a single gate metric.** A task that succeeds while violating policy scores zero: essential for regulated industries where policy violations carry legal consequences.

- **An agent eval suite grades outcomes in the environment, from clean trials.** Start with 20 to 50 tasks drawn from real failures, keep capability and regression suites apart, read transcripts, and grade the final state and its invariants while accepting any valid path.

- **Grade the outcome, the constraints, the explanation, and the cost separately, then inject faults.** An agent can explain well after failing and can succeed through a forbidden action. Fakes test the harness's handling of a fault, and live models test whether the model notices and reports it.

- **Simulation testing with synthetic personas systematically explores the interaction space.** Generating multi-turn conversations with aggressive, confused, and adversarial personas catches edge cases that random sampling and manual testing miss.

- **Multi-agent evaluation requires system-level metrics beyond individual agent accuracy.** Task completion rate, coordination overhead, cascade failure rate, and cost per task capture the coordination dynamics that determine whether a multi-agent system succeeds or fails.
