# Reliability Engineering for Agents: Repeated Trials, Error Budgets, and Incident Ownership

An agent that succeeds on 70% of tasks in one evaluation run can still fail most users who bring the same kind of request back a few times, because the 70% averages tasks it always solves with tasks it solves only sometimes. Reliability describes the distribution of outcomes when the same work is repeated, when it arrives worded differently, across weeks of traffic, and when a dependency breaks. Module 11, Metrics and Benchmarks introduces pass^k, Module 03, Durable Execution and Side Effects makes a single run safe to retry, and Module 12, AgentOps covers the operational metrics. This lesson joins them into a practice: what to measure before calling an agent reliable, what objective governs changes after launch, when the agent should abstain, and who acts when it fails.

The decision is how much repeated-trial evidence a release needs, which failures the service may spend and which it may not, when the agent should decline or hand off, and who owns each step of an incident. The simplest credible baseline runs every task in a representative set several times, reports pass^k beside single-run success with each failure classed by its consequence, sets one service level objective on a verdict whose error has been measured, and writes the owners and runbooks down before the first incident. Uncertainty estimates from sampling, conformal guarantees, fault-injection suites, and burn-rate alerts over several windows earn their place as volume, consequence, or the cost of a wrong answer grows.

## Single-Run Success and pass^k

Two metrics answer different questions about k attempts at one task. pass@k is the probability that at least one of k attempts succeeds, and pass^k is the probability that all k succeed. pass@k fits a workflow where a test or a reviewer checks every candidate and keeps a good one, such as generated code that must pass tests before anyone sees it. pass^k fits a workflow where each attempt reaches a user, such as a support agent that handles the same kind of request every day, because the user cannot pick the best of eight conversations.

Both are estimated per task from n trials with c successes, then averaged over tasks, and both need n of at least k. The unbiased estimator of pass@k, 1 - C(n-c, k) / C(n, k), was introduced for code generation (Chen et al., "Evaluating Large Language Models Trained on Code", arXiv 2107.03374, 2021). tau-bench estimates pass^k as C(c, k) / C(n, k) (Yao, Shinn, Razavi, and Narasimhan, ICLR 2025, arXiv 2406.12045). On its retail domain, with the customer simulated by another model, a gpt-4o function-calling agent scored 61.2% at pass^1 and under 25% at pass^8, so an agent that looked usable on one try rarely worked on all eight.

The sketch computes both from trial counts in standard-library Python:

```python
from math import comb


def pass_at_k(n: int, c: int, k: int) -> float:
    """At least one of k attempts succeeds, from n trials with c successes."""
    return 1 - comb(n - c, k) / comb(n, k)


def pass_hat_k(n: int, c: int, k: int) -> float:
    """All k attempts succeed, from n trials with c successes."""
    return comb(c, k) / comb(n, k)


# Illustrative: successes in 8 trials for one task per support family
successes = {"refund": 8, "address_change": 6, "warranty_claim": 3}
for k in (1, 4, 8):
    at = sum(pass_at_k(8, c, k) for c in successes.values()) / len(successes)
    hat = sum(pass_hat_k(8, c, k) for c in successes.values()) / len(successes)
    print(f"k={k}  pass@k={at:.3f}  pass^k={hat:.3f}")
# k=1  pass@k=0.708  pass^k=0.708
# k=4  pass@k=0.976  pass^k=0.405
# k=8  pass@k=1.000  pass^k=0.333
```

The two measures part at once. At k = 8, pass@k says every task can be done and pass^k says one task in three is done every time, and that gap is consistency, which a capability score does not show.

Trials need the same care as any measurement. A few trials per task give a noisy estimate, and trials of one task are correlated, so intervals come from resampling whole tasks. Temperature 0 does not remove the variation, because hosted inference is not deterministic (Module 12, LLM Debugging). A change to the agent earns credit only when its effect exceeds the difference between two runs of the unchanged configuration, which Module 03, Agent Harness Engineering measures for harness changes and Module 11, Evaluating Context Interventions for added context.

The contrasting case is a verifier in the loop. When every output is checked before delivery and the system retries until a check passes, users experience pass@k, lowered by the verifier's own errors, at up to k times the cost. pass^k on the raw attempts then matters for cost and latency, and the reliability question moves to the verifier.

## What Reliability Measures Beyond Success

Rabanser, Kapoor, Kirgis, Liu, Utpala, and Narayanan decomposed agent reliability into twelve metrics in four groups ("Towards a Science of AI Agent Reliability", Princeton, ICML 2026, arXiv 2602.16666 v3, June 2, 2026; independent benchmark study). Consistency asks whether repeated runs reach the same outcome, follow similar trajectories, and use similar resources. Robustness covers injected faults, changed environments, and paraphrased instructions. Predictability asks whether the agent's confidence tracks its success, through calibration, discrimination, and the Brier score. Safety covers compliance with constraints and the severity of harm when the agent fails.

They evaluated 15 models released over about 24 months, five runs per task at temperature 0, on the 165-task GAIA validation split and on tau-bench's airline domain. For airline they used a verified 26-task subset, because an audit by Cuadron et al. at Amazon had found errors in 24 of the original 50 tasks, such as flawed answer keys and ambiguous specifications. Across those releases, the aggregate reliability score rose 0.03 per year on GAIA and 0.09 per year on tau-bench while accuracy rose 0.23 and 0.22 per year. Outcome consistency stayed low for every model. Calibration improved in recent models, while discrimination improved on tau-bench and did not on GAIA, where it worsened for some of the newest models. Injected faults and environment changes hit a ceiling, with scores near 1.0 on tau-bench, while reworded prompts produced pronounced drops on GAIA for several models.

The setup limits the numbers: two benchmarks with one scaffold each, a 26-task subset, and temperature 0, which the authors note may overstate the reliability reachable at the temperatures that maximize accuracy. Three points carry beyond it. A newer, more capable model does not bring reliability with it, so each system measures its own. A confidence signal can become better calibrated without getting better at telling one success from one failure, and an abstention rule depends on the second property. And nearly half the original tasks of a widely used benchmark domain were flawed, so the tasks are checked before the trials are trusted.

## A Reliability Profile for One System

A reliability profile reports, for one system on its own workload, the properties a single score hides.

| Property | How it is measured | What a bad result looks like |
|---|---|---|
| Success across repeated attempts | pass^k per task family, with several trials per task | A family that succeeds on one try and rarely on all k |
| Sensitivity to harmless changes | The same tasks reworded, reordered, reformatted, and run in a perturbed environment | Success that moves with the wording of a request |
| Behavior when the task cannot be done | Seeded tasks that are impossible, unauthorized, or missing an input | A guess, a polished partial result, or an escalation that comes late or goes to the wrong person |
| Consequence of each failure | Every failed trial classed as no effect, wrong answer, invalid state change, or exposed data | Rare failures that change records or leak data |
| Recovery and intervention | Share of failures recovered without a person, and the human time spent | A success rate that depends on someone watching |

Three outcomes stay apart in the counts. A correct refusal, where the task was impossible or unauthorized and the agent said so or escalated, is the right behavior. An avoidable failure, where the task was feasible and authorized and the agent failed, is the reliability problem. An unauthorized success, where the task's checker passes and the path used an action the policy forbids, is a safety failure, and a success rate that counts it as a success hides it. Module 11, Continuous Evaluation scores tasks this way as completion under policy.

Task families and difficult subgroups stay visible in the report. In an illustrative case, a 97% average over all requests coexists with 60% success on refunds above an approval limit, which are few and carry most of the risk. Report per family, and order the review by consequence instead of volume.

For a read-only assistant answering from a document set, the profile shrinks to repeated attempts, harmless changes, and abstention, because no failure changes state.

## Compounding: Why Long Workflows Fail More Often

In an illustrative model where every step is independent and succeeds with probability 0.99, a workflow of 10 steps completes with probability 0.904, 20 steps with 0.818, and 100 steps with about 0.366. Real workflows break the model in both directions. Failures are correlated, so one misread requirement fails every later step together. Recovery helps, since a step whose output is verified and retried can come close to certain at the cost of more calls. The illustration says nothing about any real agent's failure rate. It supports a practice: measure whole workflows end to end, remove steps that do not need a model, and place verification where an error stops being cheap to catch, usually before a write.

Teams with deployed agents report short, supervised workflows. In a survey of practitioners with agents in production or pilot, 68% (41 of 60 who answered) reported at most 10 autonomous steps before a person intervened, and 74% (23 of 31) used manual human-in-the-loop evaluation (Pan, Arabzadeh, et al., "Measuring Agents in Production", ICML 2026, arXiv 2512.04123 v4; observational, self-selected respondents). The figures describe what a sampled population chose and cannot show that those choices are best. They remain a fair check on a design that plans fifty unsupervised steps.

## Service Level Objectives on Agent Behavior

Site reliability engineering already has the machinery for deciding how much failure a service may spend. A service level indicator (SLI) is the share of good events among valid events, a service level objective (SLO) is a target for that share over a window, and the error budget is what the target leaves: a 99.9% objective over 30 days lets 0.1% of events fail. The budget is a decision rule. While budget remains, the team ships changes, and when it is spent, work moves to reliability (Google, "The Site Reliability Workbook", O'Reilly, 2018).

For an agent, the good event is usually a verdict. Grafana described SLOs on agent behavior in which a judge, often another model and sometimes a deterministic check, rates each conversation, message, or tool call against a criterion such as task fulfillment or groundedness, and the pass rate becomes the SLI. Its example was 95% of conversations judged fulfilled over 30 days, which leaves 5% as the budget, and while budget remains the team can experiment with prompts and models (Ivana Huckova, Grafana Labs blog, September 24, 2026, reported by InfoQ on October 16, 2026; vendor description with no outcome data). Microsoft's open-source Agent Governance Toolkit, released in April 2026, carried the same machinery in a reliability package, with SLIs for task success, tool-call accuracy, policy compliance, and hallucination rate, burn-rate alerts, a circuit breaker per agent, and fault-injection templates, and its documentation reported no production outcomes either.

The SLO is only as good as its judge, and InfoQ's account says so: a judge that consistently misclassifies gives the budget a false precision. In an illustrative case, a judge catches 80% of real failures and flags 3% of good conversations as failures. At a true failure rate of 2%, it reports 0.8 x 2% + 3% x 98%, about 4.5%, and its false alarms alone spend most of a 5% budget. Measure the judge's two error rates against human labels before the SLO goes live, and recheck them when the model, the prompt, or the traffic changes (Module 11, LLM as Judge). Deterministic checks make better SLIs wherever they apply, such as a record that exists or a schema that validates.

Burn rate is how fast the service spends its error budget relative to the objective. At a burn rate of 1 the budget lasts exactly the window, and at 10 it is gone in a tenth of it. For a 99.9% objective over 30 days, the Workbook's chapter "Alerting on SLOs" recommends paging when 2% of the budget is spent within an hour, a burn rate of 14.4, or 5% within six hours, a burn rate of 6, and opening a ticket when 10% is spent within three days, a burn rate of 1. Each alert also checks a short window of one twelfth its long window, so it clears soon after the burning stops. The highest possible burn rate is 1 / (1 - objective), which is 1,000 at 99.9% and 20 at 95%. With a 95% objective, the one-hour page needs 72% of interactions failing and the six-hour page 30%, so gradual quality drift reaches people through the slow-burn ticket. Low volume weakens every window: at 10 judged conversations an hour, one failure is a 10% hourly error rate, and the Workbook's remedies include synthetic traffic and monitoring related services together.

Not every property belongs in a budget. A data exposure, a payment without authorization, or an action outside the agent's permissions has no acceptable rate, so each is an incident with a gate in front of it, as Module 12, AgentOps treats violations and PII leaks. The budget covers quality, latency, and availability, where some failure is the price of shipping. Set the first objective from performance measured on shadow or early traffic, and tighten it as the system matures. Module 12, Metrics and Dashboards gives the sampling for a quality SLA, which a budget turns into a rule for when change waits.

An internal agent with a dozen users a day is the contrasting case. It produces too few events for any window to mean much, so every failure is reviewed by hand, and the objective comes when volume makes rates readable.

## Uncertainty, Abstention, and Escalation

An agent that can decline, ask, or hand off changes its error profile, and abstention is a product decision with a measurable payoff. On SimpleQA without browsing, OpenAI reported o4-mini at 24% accuracy and 75% error with 1% abstention, against gpt-5-thinking-mini at 22% accuracy and 26% error with 52% abstention (September 2025; vendor-run). Accuracy barely moved and the error rate fell by about two thirds. Training can erode the behavior. Across 20 models on the 20 datasets of AbstentionBench, which pose unanswerable, underspecified, and false-premise questions, reasoning fine-tuning lowered abstention by 24% on average, and scale helped little (Kirichenko, Ibrahim, Chaudhuri, and Bell, arXiv 2506.09038 v1, June 2025; preprint).

Three kinds of signal can drive the decision, each with known limits.

- **Stated confidence.** Language models asked for a confidence are overconfident, and in an evaluation of 2023 models the answers clustered between 80% and 100% (Xiong et al., ICLR 2024, arXiv 2306.13063). For models fine-tuned with human feedback, stated confidence was still better calibrated than the model's token probabilities, often cutting expected calibration error by a relative 50% on TriviaQA, SciQ, and TruthfulQA (Tian et al., "Just Ask for Calibration", EMNLP 2023, arXiv 2305.14975). Both hold at once: the stated number is the better of two weak signals, and it needs recalibration on the system's own outcomes before a threshold depends on it.
- **Agreement across samples.** Semantic entropy samples several answers, clusters them by meaning with bidirectional entailment, and takes the entropy over the clusters. With 10 samples per question, it flagged incorrect answers at AUROC 0.790 against 0.691 for naive entropy, averaged over 30 dataset-model combinations (Farquhar, Kossen, Kuhn, and Gal, Nature 630, 2024). It costs ten generations per question and misses errors the model makes consistently, because a confident wrong answer repeats.
- **Conformal procedures.** Conformal methods turn a score into a guarantee that holds on average over cases drawn like the calibration set. Mohri and Hashimoto removed claims from an answer until a correctness level held, reaching 80% to 90% correctness guarantees while keeping most of the original output on question answering and math (ICML 2024, arXiv 2402.10978). Abbasi Yadkori et al. used agreement among sampled answers to decide when to abstain, with a bound on the hallucination rate, and abstained less often than log-probability baselines on long answers (arXiv 2405.01563, 2024; preprint). The guarantee is an average over cases and assumes calibration data that resemble the traffic, so it lapses under distribution shift.

An abstention or a handoff needs somewhere to go: a person with capacity, a slower process, or a clear message to the user. Its rate is reported beside the error rate, because a system that defers everything is never wrong, and Module 11, Data Validity and Uncertainty treats deferral with coverage. Escalation is judged on timing and on accuracy, so an escalation after a partial write and an escalation of every routine case both count as failures. Not every uncertainty is a confidence score: an ambiguous requirement calls for a question and a stale fact for its source, as the same lesson sets out.

Where an output can be checked deterministically, check it. A schema validates, a test suite runs, a database confirms the record exists, and none of them needs an estimate of the model's confidence. Uncertainty estimates are for outputs nobody can check cheaply.

## Incidents: Reproducibility Bundles, Owners, and Runbooks

An incident is investigated from what was recorded at the time, so the record is designed before the incident. A trace shows what happened (Module 12, Tracing and Logging). A reproducibility bundle adds what someone needs to rebuild the run:

- the model configuration: provider, pinned snapshot identifier, and sampling parameters
- the prompt and the context as supplied, with each retrieved document's revision
- the tool schemas and their versions
- the version of the policy that authorized each action (Module 14, Tool Policy and Information-Flow Enforcement)
- the application version
- the inputs, with personal data and secrets removed
- the observed state transitions, meaning each effect on an external system, from the action journal

Without the versions, a regression cannot be traced to one of the four release surfaces in Module 13, Deployment Strategies: code, prompt, model, and retrieval index. Replaying recorded outputs reproduces the application's logic. A live rerun meets new data, new model output, and real side effects, and must not repeat the original business action (Module 03, Durable Execution and Side Effects).

Owners are named before the first incident, for six decisions: who may revoke an agent's access, stop a run, disable a tool, choose a fallback, approve a change to the policy, and resolve an action left partly complete, such as a refund issued and never recorded. A decision without a named owner waits for whoever notices it, during the hours when it matters most.

Runbooks cover the events agent systems share:

| Event | First action | What to watch for |
|---|---|---|
| Provider failure | Switch to a tested fallback, or queue writes and keep serving reads | Retries that repeat a write whose outcome is unknown |
| Credential expiry | Fail the affected actions closed and notify the credential's owner | An agent retrying with other credentials or asking a user to paste one |
| Data leakage | Revoke the agent's access and the path the data left by, and preserve the bundle and logs | Copies in caches, summaries, memory, and other agents' context |
| Runaway cost | Stop the run at its budget and keep its state for a decision | Nested calls that each stayed under a local cap (Module 03, Agent Harness Engineering) |
| Incompatible upgrade | Roll back the surface that moved and pin it | Runs in flight that started under the old version |

Fallbacks get the same evaluation as the primary. A replacement model can differ in tool calling, structured-output support, context limits, refusals, data retention terms, and the regions where it is offered. A fallback that returns fluent text cannot replace one that must produce an authorized action through a tool, and the honest degraded mode for such a step queues it for a person. Run the fallback against the evaluation set and the tool contracts before the outage that needs it, and record which steps it may take over.

For a read-only assistant without write tools, the bundle shrinks to the model configuration, the prompt, and the retrieved documents, and the runbooks to provider failure and leakage.

## Worked Example: A Support Agent Before Launch

The example is illustrative. A retailer's support agent handles refunds, address changes, and warranty claims, with tasks drawn from past tickets. In the sketch above each family is one task run eight times, and a real review uses tens of tasks per family.

The single-run figure is 71%, the number the team had been quoting. pass^8 is 33%, since only refunds succeed every time, and pass@8 is 100%, so every task is within the agent's reach and the gap is consistency.

Classifying the seven failed trials changes the order of work. The two address-change failures differ: one updated the billing address instead of the shipping address, an invalid state change, and one asked for a confirmation the policy did not require and timed out, an avoidable failure with no effect. Of the five warranty failures, three applied an eligibility rule from a superseded policy document and gave wrong answers. One filed a claim twice after a tool timeout, a duplicate effect that an idempotency key prevents (Module 03, Durable Execution and Side Effects). The fifth had passed the task checker: the agent approved a claim above its authority limit, an unauthorized success, and the warranty count fell from four successes to three.

The consequence classes set the priorities. The duplicate filing and the billing-address write come first, because they changed records. The superseded document is a knowledge problem, fixed where documents are ingested. The authority limit moves out of the prompt into a policy check that runs before the approval tool (Module 14, Tool Policy and Information-Flow Enforcement). Before launch, the team also sets an SLO on judged fulfillment at the level measured on shadow traffic, measures the judge's error rates on human-labeled conversations, and names the owner who resolves a claim left half filed.

## Design Exercise: An Incident Drill for One Agent

Take one agent with at least one tool that writes, and prepare four artifacts. The first is a reliability profile with pass^k per task family, harmless rewordings, seeded tasks the agent cannot or must not complete, and every failure classed by consequence. The second is one SLO on a verdict, with the judge's two error rates measured against human labels. The third and fourth are the owner list for the six decisions and runbooks for the five events.

Then run a drill. Partway through a run that has already written once, the primary provider fails, and the configured fallback model cannot produce the structured arguments the write tool requires. While the team responds, the credential for the write tool expires. A reviewer can tell the design works when the fallback either completed the step through the same tool contract and policy or queued it for a person, no write was repeated, the partly complete action was resolved by its named owner, the burn-rate alert fired or the record explains why the volume was too low for it to fire, and someone outside the team rebuilt the failed run from its bundle without repeating its effects.

## Key Takeaways

1. **Report pass^k beside single-run success.** pass@k fits workflows where a checker keeps one good attempt, and pass^k fits workflows where every attempt reaches a user. On tau-bench retail, one agent fell from 61.2% at pass^1 to under 25% at pass^8.
2. **Capability gains did not bring reliability.** Across 15 models released over about 24 months, reliability rose 0.03 and 0.09 per year on two benchmarks while accuracy rose 0.23 and 0.22, and outcome consistency stayed low for every model.
3. **A reliability profile shows what an average hides.** It reports repeated attempts, harmless changes, impossible tasks, consequence classes, and recovery per task family, and counts correct refusals, avoidable failures, and unauthorized successes apart.
4. **Long workflows compound failure.** In an illustrative model of independent steps, 100 steps at 0.99 complete about 37% of the time, so measure whole workflows, remove needless steps, and verify before writes.
5. **An error budget decides when change waits for reliability.** Set the objective from measured performance, alert on burn rate over a long and a short window, and keep safety properties out of any budget.
6. **The SLO is only as good as its judge.** Measure the judge's misses and false alarms against human labels, because a judge that flags 3% of good conversations can spend most of a 5% budget by itself.
7. **Abstention is a product decision with a measurable payoff.** Stated confidence runs high and needs recalibration, semantic entropy misses consistent errors, and conformal guarantees hold only for traffic that resembles the calibration data.
8. **Incidents are worked from records designed beforehand.** That means a reproducibility bundle with every version, owners named for six decisions, and runbooks for provider failure, credential expiry, leakage, runaway cost, and incompatible upgrades.
9. **A fallback is tested like the primary.** A model that returns fluent text cannot replace one that must make an authorized tool call, and a step the fallback cannot take goes to a person.
