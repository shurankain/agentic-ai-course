# Human Evaluation of LLMs

Some qualities of a model's output only a person can judge: whether an answer helped with the task, whether it was clear, whether its tone fit, whether it earned trust. Automated metrics measure proxies for these, such as word overlap or embedding similarity, and only their correlation with human judgments says what a BERTScore of 0.85 means. Human evaluation is therefore the reference for those qualities, and the calibration for every judge and metric that stands in for it (Module 11, LLM as Judge).

The decisions are which qualities need people, which people, how many judgments, and how to make the labels reliable enough to act on. The baseline is a small panel of qualified evaluators with a written rubric, a pilot that measures their agreement, and pairwise comparison wherever two systems are compared. A crowd, a long campaign, and a ranking across many systems each add cost and failure modes that the baseline does not have.

## Where Human Judgment Belongs

Human judgment is the wrong reference where something more authoritative exists. An answer that can be checked against a system of record, a calculation, or an executable test is checked that way, since a person reading a refund amount is less reliable than a query against the ledger. People also disagree and make factual errors, so their disagreement is measured and kept, because an averaged ground truth built from evaluators who legitimately differ hides exactly what the evaluation should report.

Human evaluation earns its cost in five situations. It calibrates an automated metric or a judge, which needs human labels once and then at intervals. It decides between fundamentally different approaches, where a metric may miss what matters. It covers a new task that has no benchmark. It validates a release, confirming that the automated numbers are not misleading. And it investigates complaints that the automated metrics do not explain. It is expensive, slow, and subjective, and it scales poorly, so the rest of the time automated evaluation carries the load.

## Task Design and Rating Scales

A precise task gives consistent labels, and a vague one gives noise. "Rate the quality of the answer" produces noise. "Rate the completeness of the answer from 1 to 5, where 1 means it contains none of the requested information and 5 means it contains all of it without omissions" produces labels. A good answer is broken into dimensions, such as correctness, completeness, clarity, and usefulness, each rated separately, and since an evaluator facing 15 criteria at once makes errors, a complex judgment is split into simple tasks.

The scale trades nuance against agreement. A binary yes or no is easy to explain and agrees well, and it erases the difference between almost good and completely bad. A 5-point scale is the usual compromise, and anchored labels, from "strongly disagree" to "strongly agree" or a described example for each point, agree better than bare numbers. A 0 to 100 slider gives the most resolution and the least agreement. Best-worst scaling, which picks the best and the worst answer from a set, is more reliable than absolute ratings and needs more items per judgment.

Pairwise comparison, which asks which of two answers is better, is the most reliable choice when systems are compared. People make comparisons more easily than absolute judgments, they agree more often, and their personal baselines cancel out, since two evaluators who differ in strictness still agree on which answer is better. Pairs grow quadratically, N(N-1)/2 for N answers, so a large comparison samples pairs or runs a tournament, and an Elo rating turns the results into a ranking.

## Annotation Guidelines

The guideline decides whether the labels are worth collecting. It starts from a concrete rubric: for each dimension, what each score means, an annotated example, and what the neighboring scores look like, so evaluators see where one rating ends and the next begins. A short guideline with a handful of annotated examples tends to agree better than a long one without examples, and agreement measured after each revision confirms it for the task at hand.

Three distortions appear in almost every campaign. Anchoring lets the first items calibrate everything after them, so the order is randomized and each session opens with calibration examples. Fatigue makes ratings noisier as a session runs on, so sessions are capped, starting around 30 to 45 minutes with breaks, and items repeated late in a session show where the limit lies. Scale compression clusters ratings in the middle, so the guideline describes what a 1 and a 5 look like and includes calibration examples at both extremes.

## Agreement Between Evaluators

Agreement between evaluators, inter-annotator agreement, is the first sign of whether the labels mean anything. Cohen's kappa measures the agreement of two annotators beyond what chance predicts, and Krippendorff's alpha extends it to any number of annotators and to missing labels, computed as one minus the ratio of observed to expected disagreement. On the Landis and Koch scale, a kappa above 0.8 is almost perfect agreement, 0.6 to 0.8 is substantial and acceptable for most tasks after a review of the ambiguous cases, 0.4 to 0.6 is moderate and calls for a revised guideline and more training, and below 0.4 is a reason to stop and find the cause before collecting more. Krippendorff's own guidance is stricter: rely on data with an alpha of at least 0.800, use data between 0.667 and 0.800 only for tentative conclusions, discard data below 0.667, and raise the bar when a wrong conclusion is costly (Krippendorff, Content Analysis: An Introduction to Its Methodology, 2nd edition, 2004).

Low agreement has four causes: a hard task, an ambiguous guideline, underqualified evaluators, or evaluators who legitimately disagree. The first three call for a rewrite, training, or different evaluators, and then a new measurement. The fourth is common for subjective qualities such as tone, and there each evaluator's label is kept and the spread reported, because a majority vote hides the disagreement. Agreement is computed throughout a campaign, since it degrades as evaluators tire or meet items the guideline did not foresee. Module 11, Data Validity and Uncertainty covers what noisy and systematically wrong labels do to the numbers built on them.

## Choosing Evaluators

Three kinds of evaluator fit different questions. Domain experts judge factual correctness in specialized fields, safety-critical content, and technical depth, so a medical question needs a physician. They are also expensive, slow, few, and carry biases of their own. Crowd workers recruited through platforms such as Prolific or Mechanical Turk give hundreds of judgments within hours at low cost, and they fit fluency, format compliance, pairwise preferences, and general helpfulness. Target users are sometimes the best judges of usefulness, since students judge whether an explanation is clear to a student better than professors do. A combined design sends correctness to experts, fluency and helpfulness to the crowd, and real-world usefulness to users, and each item goes to the cheapest evaluator who can judge it reliably, since an expert's judgment costs many times a crowd judgment.

Each item gets at least three judgments, aggregated by majority vote or averaging with the individual labels kept, and a crowd item gets three to five. The number of items follows from a power analysis, since the smaller the difference to detect, the more items it takes. As a rough guide, 50 to 100 items with three judgments each show large differences, a difference of 5 to 10% needs hundreds of items, and a claim that matters deserves a statistician.

Crowd labels are trusted only after they are compared with experts' labels on the same items. An expert panel labels a 10% subsample, and the crowd's agreement with it decides whether crowd labels are good enough for routine quality monitoring. Safety-critical decisions take expert labels whatever that agreement is.

## Bias and Quality Control

Evaluators carry systematic biases. Longer answers look more complete even when the extra length is filler. Order and position shift ratings, since the first and last options in a list draw more attention and evaluators favor the left or first answer in a pair at a measurable rate. So the order of items is randomized, the position of each system is randomized on every pair and restored only when the result is recorded, conditions are balanced, and the evaluation is blind to which system produced an answer.

Paid annotation also attracts evaluators who are fast before they are careful, and three controls exist before the first task goes out. Attention checks, items with a known answer that look like real ones, are mixed in at a fixed ratio of about 10 to 15% of tasks, and an evaluator who fails more than 20% of them is excluded along with their data. A minimum completion time rejects a submission that arrived faster than the text can be read, such as under 10 seconds for a complex item, and re-queues the item. Qualification routes each task only to evaluators who qualify for it, and never to one who has already judged it, so one opinion does not arrive twice under different names. Gold questions with known ratings also give each evaluator a reliability score, which can weight their labels.

Around these sits ordinary discipline: a pilot with 5 to 10 evaluators to find problems in the guideline and the interface, training with a calibration session that discusses disagreements, monitoring of agreement and attention checks as labels arrive, a debriefing on the ambiguities evaluators met, and versioned guidelines with the raw labels kept.

## Aggregation, Rankings, and Significance

Results are aggregated per task. Ratings give a mean, a median, and a standard deviation, and pairwise votes give a majority, with the share of votes for the winner as its strength. Many systems compared in pairs are ranked with Elo, where after each comparison a rating moves by `new = old + K x (actual - expected)` and `expected = 1 / (1 + 10^((opponent - own)/400))`. Whether one system beats another is tested on their direct comparisons with a binomial test. Fewer than 10 direct matches is too few to say anything, and a p-value below 0.05 is the usual threshold, which Module 11, Continuous Evaluation sets beside confidence intervals and effect sizes. A result with no detectable difference is a finding about the sample size as well as the systems, and it is reported as one.

## Worked Example: Comparing Two Support Models

The example is illustrative. A team must choose between two models for a support assistant, the current one and a cheaper candidate. Automated metrics show no difference, and the decision turns on whether the replies stay clear and helpful.

The team samples 200 real tickets, generates a reply from each model, and writes a guideline for one pairwise question, which reply would better help this customer, with five annotated examples, among them a case where the shorter reply is better. Three support leads who know the product pilot it on 20 pairs, and their Krippendorff's alpha is 0.58. The debriefing shows why: the guideline did not say whether a reply that asks a clarifying question counts as helpful. The revised guideline says it does when the ticket is ambiguous, and a second pilot reaches 0.81.

Each of the 200 pairs then goes to three evaluators, with the position of each model randomized per pair and 20 attention items mixed in. One evaluator fails 4 of the 20 checks and is excluded and replaced. Of the 200 pairs, the candidate wins 88 by majority, loses 97, and 15 split. On the 185 decided pairs, 88 against 97 is well within chance, with a two-sided binomial p-value of about 0.56, so the team reports no detectable difference at this sample size, chooses the cheaper model, and looks at the 15 split pairs, which turn out to be mostly ambiguous tickets.

The contrasting case is a choice between replies whose correctness can be checked, such as order totals. A query against the order system decides it, and a human panel would add cost and noise.

## Design Exercise: Explanations From a Triage Assistant

A triage assistant explains to patients why it recommends a level of care. Design the human evaluation of those explanations before release: the qualities that need people and the ones a check can decide, who evaluates each, the guideline with its anchors, the agreement required before collecting at scale, the number of items and judgments, and the quality controls for any crowd.

A reviewer can tell the design works when the medical correctness goes to clinicians and clarity to people like the patients, when the guideline shows what a 1 and a 5 look like for each quality, when collection waits for an alpha of at least 0.8 on a pilot, when disagreement about tone is reported instead of averaged away, and when crowd labels for clarity are checked against a clinician panel on a subsample before they count. The contrasting case is an internal tool whose explanations go only to clinicians, where clinicians judge everything and no crowd is needed.

## Key Takeaways

1. **People are the reference for qualities only people can judge.** Helpfulness, clarity, tone, and trust need them, and facts, calculations, and executable behavior are checked against systems and tests.
2. **A precise task and an anchored scale give usable labels.** Split quality into dimensions and show what each score looks like.
3. **Compare in pairs when comparing systems.** Evaluators agree more often and their baselines cancel out, and Elo turns pairs into a ranking.
4. **A short guideline with annotated examples beats a long one without.** Measure agreement after each revision.
5. **Agreement decides whether labels are usable.** Rely on an alpha of at least 0.8, treat 0.667 to 0.8 as tentative, and find the cause of low agreement before collecting more.
6. **Keep legitimate disagreement visible.** A majority vote hides it, so report the spread for subjective qualities.
7. **Send each item to the cheapest evaluator who can judge it.** Check crowd labels against experts on a subsample before relying on them.
8. **Quality controls exist before the first task.** Attention checks, a minimum completion time, qualification, and no repeated judges.
9. **Randomize order and position, and keep evaluation blind.** Length, position, anchoring, and fatigue bias every campaign.
10. **Test differences for significance.** Fewer than 10 direct comparisons say nothing, and no detectable difference at a given sample size is a finding to report.
