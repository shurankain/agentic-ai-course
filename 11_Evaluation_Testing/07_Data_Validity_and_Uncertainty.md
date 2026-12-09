# Data Validity and Uncertainty: Labels, Feedback, and Decisions Under Doubt

Every model and every evaluation rests on labels, and a label is a measurement that some process made, under some selection, at some time. When the measurement does not mean what the project assumes, a better model fits the wrong target faster. This lesson covers what labels mean and how they fail, what to do with behavioral feedback and noisy annotation, and how uncertainty should change the next action, whether the actor is a classifier, a router, or an agent deciding whether to ask, look something up, or act.

## Write the Data Contract Before the Recipe

A data contract states what the data measures before anyone trains or evaluates on it. It names eight things:

- The unit of analysis: a customer, a ticket, a session, a document
- The target definition, in words a reviewer can check against a single record
- The prediction time, the moment the system will make its call
- The outcome horizon, how long after the prediction the outcome is observed
- The features available at the prediction time, and only those
- The label source: who or what produced each label, and by what rule
- The missing outcomes: which records have no label, and why
- The population the system will act on, which may differ from the one that produced the labels

Six review questions test a contract. Each has a failure it uncovers and a case where it bites.

| Question | Failure it uncovers | Case |
|---|---|---|
| What does the label mean? | A proxy read as the target | "Ticket closed" used as "problem solved", though some support platforms count a customer who stops replying as resolved (Module 09, Conversation Design, gives Intercom's "assumed resolution" as an example) |
| Did each feature exist at decision time? | Leakage from the future | A resolution-code field in a triage model, filled in after the ticket was solved |
| Which records lack labels, and why? | Selective labels | Only escalated cases receive an expert label |
| Do related records cross the split? | An inflated test score | Variants of one incident in both the training and the test data |
| What will the system's actions change? | Performative feedback | A router changes which team resolves a case and which cases get reviewed |
| Who defines disagreement? | A target nobody holds | Annotators applying different authorized policies |

## Leakage and Splits

Leakage is information that reaches training or evaluation and will not be there when the system predicts. Its common forms are preprocessing fitted on all the data, features recorded after the outcome, and related records on both sides of the split. scikit-learn's documentation shows how large the first can be: feature selection fitted on 200 samples of pure noise before the split gave a test accuracy of 0.76 where the honest answer was 0.5. Fitting every step inside the validation procedure, as a pipeline does, removes it.

Every split needs a stated reason. Repeated entities, such as customers, devices, or incidents, need a group split that keeps each entity on one side. Data ordered in time needs a chronological split that trains on the past and tests on the future. Neither covers the other's failure. A group split with shuffled time can still leak the future, and a chronological split can still put one customer on both sides. When both risks apply, train on earlier periods and keep the entities that appear in the test period out of training whenever the deployed system will meet new ones. A system that serves the same customers again sees their history at prediction time, so for it a chronological split alone matches deployment. Write down which failure each choice prevents.

## Selective Labels: When a Decision Decides What Is Observed

When an existing decision determines which outcomes become observable, the observed outcomes may not represent the population a new system will act on. Lakkaraju, Kleinberg, Leskovec, Ludwig, and Mullainathan named this the selective labels problem. Whether a defendant fails to appear in court is observed only for defendants a judge released, and what the judge saw beyond the recorded features can shape both the decision and the outcome, which rules out imputation that assumes data missing at random (KDD 2017). Their evaluation method, contraction, compares a model with a stricter decision-maker at the same acceptance rate, on the caseload of the most lenient one. It needs many decision-makers, cases assigned to them as if at random, and varied leniency, and it covers acceptance rates only up to the most lenient decision-maker's. It is one tool for evaluation and leaves selection bias in training untouched.

The practical defenses come before any model. Log every decision with the information it used. Where it is ethical and permitted, randomize a small share of decisions, which yields outcomes for cases the old process would never have selected. Evaluate on the population the new system will act on, and say which part of it the labels cover.

## Performative Effects: Predictions That Change Their Outcomes

A prediction that drives a decision can change the outcomes it predicts. A churn score that triggers retention offers changes who churns, and a fraud model changes how fraudsters behave. Perdomo, Zrnic, Mendler-Dünner, and Hardt formalized this as performative prediction. They showed that repeated retraining converges to a stable point when the loss is smooth and strongly convex and the outcome distribution responds to the model weakly enough, and that it can fail to converge when any of those conditions is dropped (ICML 2020, arXiv 2002.06673). The conditions exclude neural networks, and a stable point need not be the best one, so periodic retraining fixes a feedback loop only where the conditions hold. The defenses are a randomized holdout that the model does not act on, monitoring of how outcomes move after deployment, and treating the deployed model as an intervention whose effect gets measured.

## Behavioral Signals as Proxies for Quality

A behavioral signal is a hypothesis about quality, and it becomes a label only after it is checked. "The user moved on" measures the absence of an immediate objection. It misses latent defects, security regressions, and wrong answers accepted without checking, and moving on can also mean the user gave up or finished the task elsewhere. A label built on it rewards answers that look right at a glance.

The evidence shows how far behavior and quality can come apart:

- Abandonment can mean success. In Google search logs from 2008, Li, Huffman, and Tokuda estimated that potential good abandonment, where the results page itself could meet the need, made up 54.8% of abandoned mobile queries in the US against 31.8% of abandoned PC queries (SIGIR 2009)
- A follow-up turn's meaning depends on its kind. Kim et al. built a taxonomy of 18 follow-up patterns, applied it to 2,061 logged exchanges from Naver's conversational search engine, and found clarifying queries, reactions to the response, excluding or substituting a condition, and criticizing the response associated with lower satisfaction ratings (LLM4Eval workshop at SIGIR 2024, arXiv 2407.13166)
- Ratings are sparse and self-selected. Microsoft's Experimentation Platform team named small samples and selection bias as the standing limits of thumbs data (September 2023)
- Training on approval moves a model toward what users like on sight. OpenAI's postmortem of the April 2025 GPT-4o update named a reward signal built from thumbs-up and thumbs-down data among the changes that together weakened the signal holding sycophancy in check, after offline evaluations had generally looked good (May 2, 2025)
- Mined feedback is a noisy learning signal. In Liu, Zhang, and Choi's experiments, models fine-tuned on rewrites that used the content of users' negative feedback from LMSYS-Chat-1M and WildChat scored higher than models fine-tuned on rewrites made without it on MT-Bench in three of four settings, and lower on WildBench in all four (EMNLP 2025, arXiv 2507.23158)
- A router's own metrics can measure the proxy. Cursor reported in 2026 that turns its router rated most likely to succeed received a positive next-action signal 96% of the time against 71% for turns rated least likely. The same label was the training target and the measure, so the figure shows that the predictor tracks the proxy (Module 03, Resource Optimization)

As of November 2026 this course found no published study that validates the inference behind such labels, that a user who moves on without objecting was satisfied, against explicit ratings for LLM assistants.

A proxy becomes a label through five steps:

1. Write down what the proxy is supposed to mean and what else could produce it.
2. Audit a random sample against explicit judgments or delayed outcomes: a revert within a fixed number of days, a reopened ticket, a bug traced to the change, the user returning to the same task.
3. Report agreement between the proxy and the audit by task type, and recheck it whenever a model or the interface changes.
4. Keep a holdout with explicit labels, so that a router or reward model trained on the proxy can be checked against something it did not optimize.
5. Never optimize a short-term approval signal alone. Pair it with a quality or stability counter-metric.

Collection is free and validation is not, so the audit is the annotation cost of the design and belongs in its estimate. A signal tied to an independent check, such as a test suite that passed or a refund that was paid, needs a lighter audit than one inferred from silence, as long as the check measures the requirement.

Two further problems belong with any behavioral label. The first is the unobserved route. A router's logs hold an outcome only for the route it chose, so an accepted answer from a cheap model says nothing about whether an expensive one would have done better. Comparing routes needs a small share of traffic routed at random, with the choice probabilities logged. On Yahoo front-page news traffic, Li, Chu, Langford, and Wang showed that replaying logs collected under uniformly random selection gave a provably unbiased offline estimate of a new policy (WSDM 2011, arXiv 1003.5956). With any other logging policy, the logged probabilities feed an importance-weighted estimate. The second is provenance. Each label records which signal it rests on: the user continued, a reviewer accepted, an independent check passed, or nothing was observed. Delayed and missing feedback stay states of their own and never count as silent positives, and an agent's unreviewed memory never becomes a verified training label.

## Label Noise: Random Flips Cost Data, Systematic Errors Move the Target

Label problems come in four kinds, and each needs a different response:

- Random corruption: labels flip independently of content, which costs data and leaves the target in place
- Systematic mislabeling: errors correlate with length, confident tone, position, or agreement with the user, which moves the target, so more data converges on the wrong answer
- Legitimate disagreement: annotators apply different defensible standards, and an average produces a target nobody holds, so keep per-annotator labels or condition on the policy each one applied
- A poorly defined target: the guideline does not determine the answer, so relabeling cannot fix it, and the guideline needs rewriting before agreement is measured again

Random noise below 50% weakens a signal without erasing it. If each pairwise label flips independently with probability e, a true preference probability p becomes e + (1 - 2e)p, so the ordering survives and the margin over one half shrinks by the factor 1 - 2e, to 0.4 of its clean strength at e = 0.3. The suboptimality bound of rDPO, a DPO loss corrected for a known flip rate, grows as 1/(1 - 2e) and shrinks as 1/sqrt(n), so holding it fixed takes about 1/(1 - 2e)^2 as much data: about 1.6x at 10% noise, 2.8x at 20%, 6.3x at 30%, and 25x at 40% (Chowdhury, Kini, Natarajan, ICML 2024, arXiv 2403.00409). The multipliers follow from a bound and were not measured directly. For classifiers, Natarajan, Dhillon, Ravikumar, and Tewari showed that symmetric flips at any rate below one half leave the Bayes-optimal decision unchanged, while unequal flip rates move its threshold (NIPS 2013). Real annotation is noisy anyway: InstructGPT's training labelers agreed with each other on 72.6% of comparisons and its held-out labelers on 77.3%, and RLHF on their labels worked (Ouyang et al., NeurIPS 2022, arXiv 2203.02155). Module 10, Data Preparation, gives the DPO experiments that measured the effect.

Systematic noise is the dangerous kind. Singhal, Goyal, Xu, and Durrett found in three settings that most of the reward gain from RLHF came from longer responses (COLM 2024, arXiv 2310.03716). Sharma et al. found that humans and preference models both preferred convincingly written sycophantic responses over correct ones a non-negligible fraction of the time (ICLR 2024, arXiv 2310.13548). Audit labels for length, tone, position, and agreement with the user before buying more of them. Module 11, Human Evaluation, covers agreement statistics and what low agreement means.

## Underspecification: Equal Test Scores, Different Behavior

A held-out score does not single out one model. D'Amour et al. showed that a machine-learning pipeline can return many predictors with equivalently strong held-out performance in the training domain that behave differently in deployment, with examples from computer vision, medical imaging, natural language processing, clinical risk prediction from health records, and medical genomics (JMLR 2022, arXiv 2011.03395). They named this ambiguity a failure distinct from a structural mismatch between training and deployment data: the pipeline leaves open which of the equivalent predictors comes out, and deployment reveals the choice. Two models with the same test accuracy can differ on the dimension a deployment cares about.

The response is a few stress tests chosen from the project's own failure mechanisms: a new customer group, a new document template, evidence presented in a different order, a changed horizon, a rare and costly case, a feature that should be irrelevant. A passing test supports a bounded claim about the change it tested and says nothing about the changes it did not.

## Uncertainty Should Change the Action

Different uncertainties call for different actions, and hedging every sentence helps none of them.

| Source of uncertainty | Action | Example |
|---|---|---|
| An ambiguous requirement | Inspect the existing definitions, then ask a focused question if the choice changes the work | "Active customer" defined three ways in three dashboards |
| A missing or stale fact | Consult its authoritative source, or mark the dependency unresolved | A policy version, a price, an API's behavior |
| A learned prediction that can be wrong | Measure error rates, calibration, and the threshold on relevant data | A churn score that triggers an offer |
| A changed environment | Recheck the state, or act under a version condition | A file edited since the plan was made |
| Options that reflect preferences | Expose the trade-off and let the owner choose | Speed against cost, recall against review load |

A reversible choice can proceed under a stated assumption. The useful output is a short statement of what is uncertain, why it matters to the decision, and what would settle it.

### Calibration and Discrimination Are Different Properties

A probability serves a decision when events happen at the predicted rate, which is calibration. Ranking cases from more to less likely is discrimination. The two are different properties: a constant forecast of the base rate is perfectly calibrated while ranking nothing, as the decomposition of proper scoring rules into reliability and resolution shows (Murphy, Journal of Applied Meteorology, 1973; Bröcker, Quarterly Journal of the Royal Meteorological Society, 2009).

Confidence and correctness can drift apart. Guo, Pleiss, Sun, and Weinberger found the image networks of their day overconfident: a 110-layer ResNet on CIFAR-100 had 16.53% expected calibration error, cut to 1.26% by temperature scaling, a single scalar fitted on validation data (ICML 2017). That result describes the architectures of its time, later work found newer image models among the best calibrated (Minderer et al., NeurIPS 2021), and neither says anything about a language model's stated confidence, which has its own evidence. In Xiong et al., language models of 2023 asked for their confidence answered mostly between 80% and 100%, the expected calibration error of plain verbalized confidence averaged 0.520 for GPT-3 and 0.180 for GPT-4 over eight datasets, and GPT-4's average AUROC for separating its correct from its incorrect answers was 62.7% (ICLR 2024, arXiv 2306.13063). Calibrate any confidence signal against outcomes on the project's own data before a decision depends on it.

### Thresholds Are Decisions

A probability becomes an action through a threshold, and the threshold encodes the costs of the two errors. A scikit-learn classifier predicts the positive class when its estimated probability exceeds 0.5, or its decision function exceeds 0, and the library's documentation calls these hard-coded rules not ideal for most use cases. It tunes the threshold by cross-validation against a metric chosen for the use case, and it warns never to use the same data for training the classifier and tuning its threshold, because of overfitting (scikit-learn User Guide, "Tuning the decision threshold for class prediction", version 1.9.1). Set the threshold from the costs, on data the model was not fitted on, and revisit it when the costs or the population change.

### Deferral Needs Coverage

A system that can decline to answer looks more accurate, because it stops handling the hard cases. Selective classification makes the trade-off explicit: with a confidence score that ranks errors well, rejecting more inputs lowers the error on the inputs kept and lowers coverage, the share still handled. Geifman and El-Yaniv reported a 2% top-5 error on ImageNet, guaranteed with 99.9% probability, at almost 60% coverage (NIPS 2017, arXiv 1705.08500). Language models show the same trade-off. On SimpleQA without browsing, OpenAI reported o4-mini at 24% accuracy and 75% error with 1% abstention, against gpt-5-thinking-mini at 22% accuracy and 26% error with 52% abstention (September 2025), so a score on accuracy alone rewarded guessing. Report accuracy and coverage together, and defer to a person or another process only where it has the capacity to take the deferred cases.

## The Value of Another Observation

At each step, an agent or an analyst can retrieve, ask, calculate, verify, delegate, or act. Another observation is worth its cost when it can change the decision. In an illustrative case with invented inputs, a wrong action costs 100, the chance of being wrong is 0.10 without a check and 0.02 with one, and the check costs 1. Acting without it carries an expected loss of 10. Checking first carries 2 plus the cost of 1, so the check is worth 7. At a cost of 9, the same check would lose by 1, and acting without it would be the better call.

Each input to that arithmetic deserves scrutiny. Where did the probabilities come from, and do they transfer to this case? Are the costs symmetric, or is one of them unquantifiable, such as harm to a person? Does a hard policy rule out acting whatever the expected value? The output to look for is the smallest observation that can change the decision: one query, one question to the user, one test run.

## Keep an Evidence Record

An answer that a person or a model will act on separates six kinds of statement:

- An observed project fact, pointing to the repository, document, API response, or observation it came from
- An external claim, with its source, date, and version
- A calculation, with its inputs, units, formula, and a check
- An inference, with its assumptions and support
- An unknown, with its impact and the cheapest way to resolve it
- A recommendation, with its trade-off and the condition that would change it

For extraction work, each value carries a source location where feasible, such as a revision, a page, a table cell, or a text span, and keeps its original form beside the normalized one for dates, currencies, decimal separators, units, and names written in more than one language. A reviewer can then check a figure against its source directly, and a later run can tell a changed source from a changed extraction.

## Design Exercises

1. **Repair the measurement before comparing models.** A support team hands over a year of tickets to train a model that predicts escalation. The data has a resolution-code field filled in after closing, customers who appear dozens of times, outcomes that arrive weeks later, and expert labels only for tickets that a supervisor reviewed. Write the data contract, name the leakage and the selective labels, choose the split and say which failure each choice prevents, and describe the smallest change to data collection that would make an honest evaluation possible. Compare two models only after that.
2. **Return a traceable answer under conflict.** An agent is asked for the current refund window. Its retrieved documents include a plausible but outdated policy page, a newer memo that contradicts it, and a support macro with a number that neither document supports. Specify the answer the agent should give: it names the conflict, cites each source with its date, flags the unsupported number, and returns either an answer traceable to the authoritative source or a bounded unresolved result with the question that would settle it.

## Key Takeaways

1. **A label is a measurement with a history.** Write the data contract first: the unit, the target, the prediction time, the horizon, the available features, the label source, the missing outcomes, and the population acted on.
2. **Leakage and splits need reasons.** Fit preprocessing inside validation, split by group for repeated entities and by time for ordered data, and apply both constraints when both risks are present.
3. **A decision can decide what is observed.** Selective labels differ from data missing at random, so log decisions, randomize a small share where permitted, and evaluate on the population the system will act on.
4. **Predictions can change their own outcomes.** Retraining converges only under stated conditions, so keep a randomized holdout and measure the deployed model as an intervention.
5. **A behavioral signal is a hypothesis about quality.** Audit it against explicit judgments or delayed outcomes, keep a labeled holdout, pair approval with a counter-metric, log choice probabilities when comparing routes, and record which signal each label rests on.
6. **Random noise costs data, and systematic noise moves the target.** A flip rate e shrinks the margin by 1 - 2e and takes about 1/(1 - 2e)^2 as much data, about 6.3x at 30% noise. Audit for length, tone, and agreement bias before buying more labels.
7. **Equal test scores can hide different behavior.** Stress-test the failure mechanisms the deployment cares about, and claim only what was tested.
8. **Uncertainty should change the action.** Depending on its source, ask, look up, measure, recheck, or expose the trade-off, and state the uncertainty once with what would settle it.
9. **Calibration and discrimination differ, thresholds are decisions, and deferral needs coverage.** Calibrate confidence on the project's own data, set thresholds from the error costs on data the model was not fitted on, and report coverage beside accuracy.
10. **Look for the smallest observation that can change the decision,** and keep an evidence record that separates facts, external claims, calculations, inferences, unknowns, and recommendations.
