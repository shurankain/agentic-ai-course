# Human Evaluation of LLMs

## Where Human Judgment Belongs

The end consumer of model outputs is usually a person, and some qualities only a person can judge: whether an answer helped with the task, whether it was clear, whether its tone fit, whether it earned trust. Automated metrics measure proxies for these, such as word overlap or embedding similarity, and only correlation with human judgments tells you what a BERTScore of 0.85 means.

Human judgment is the wrong reference where something more authoritative exists. If an answer can be checked against a system of record, a calculation, or an executable test, check it that way: a person reading a refund amount is less reliable than a query against the ledger. People also disagree and make factual errors. Measure their disagreement and keep it, because an averaged "ground truth" built from evaluators who legitimately differ hides exactly what the evaluation should report.

**Limitations:** expensive, slow, subjective, scales poorly. The art of building an evaluation system lies in finding the right balance between human and automated evaluation.

## Task Design

The quality of human evaluation critically depends on task formulation. A poorly designed task yields inconsistent, unreliable results.

**Clarity of criteria**: the evaluator must understand exactly what is required. Bad: "Rate the quality of the answer". Better: "Rate the completeness of the answer on a scale of 1-5, where 1 means the answer contains none of the requested information, and 5 means it contains all necessary information without omissions".

**Examples for each scale point** improve consistency. Show what a 2-point answer looks like, what a 4-point answer looks like. This calibrates understanding of the scale.

**Avoid ambiguity**: break down a "good" answer into specific dimensions: correctness, completeness, clarity, usefulness.

**Cognitive load**: an evaluator with 15 criteria will make errors. Break complex evaluation into simple tasks or use a hierarchy.

## Rating Scales

**Binary** (yes/no): easy to explain, high agreement. But loses nuance: the difference between "almost good" and "completely bad" is erased.

**5-point**: a popular trade-off. Sufficient granularity without excessive complexity.

**Likert with anchors**: "1: Strongly disagree, 2: Disagree, 3: Neutral, 4: Agree, 5: Strongly agree" is more reliable than bare numbers 1-5.

**Continuous** (slider 0-100): maximum granularity, but requires more cognitive effort and may reduce agreement.

**Best-worst scaling**: selecting the best and worst answer from a set. More reliable than absolute ratings, but requires more examples.

## Pairwise Comparison

Comparing pairs instead of assigning absolute scores has significant advantages.

**Easier for the evaluator**: "which answer is better?" is more natural than assigning a numerical rating. People handle comparative judgments better.

**Higher inter-annotator agreement**: evaluators agree more often when comparing pairs than when assigning absolute ratings.

**Less sensitive to bias**: different experts have different "baselines" in absolute ratings. Pairwise comparison neutralizes this difference.

**Elo rating** and similar systems allow building a global ranking based on pairwise comparisons.

**Limitation:** quadratic growth in the number of pairs. For N answers, N(N-1)/2 comparisons are needed. Solutions: sampling, tournament-style evaluations.

## Annotation Guidelines: The Foundation of Consistent Evaluation

The difference between useful and useless human evaluation comes down to the quality of annotation guidelines. Vague guidelines produce noisy data. Precise guidelines produce consistent assessments a reviewer can act on.

**Building effective annotation guidelines.** Start with a concrete rubric, not abstract criteria. For each dimension (correctness, completeness, clarity), define exactly what each score means with examples. In practice, a short guideline with a handful of annotated examples tends to produce better inter-annotator agreement than a long one without examples. Measure agreement after each revision to confirm it for your task. The document should answer three questions for every possible situation: what score to assign, why, and what the adjacent scores look like (so annotators understand the boundaries between ratings).

**Inter-annotator agreement (IAA) as a quality signal.** Cohen's kappa measures agreement between two annotators beyond what chance would predict. On the Landis and Koch scale, kappa > 0.8 is almost perfect agreement: guidelines are clear, annotators are calibrated. Kappa 0.6-0.8 is substantial, acceptable for most tasks, but review guidelines for ambiguous cases. Kappa 0.4-0.6 is moderate: guidelines need revision, consider additional training. Below 0.4, which that scale calls fair or worse, stop and find the cause before collecting more. An ambiguous guideline calls for a rewrite and a new agreement measurement. Evaluators who disagree for defensible reasons, common on subjective qualities such as tone, call for keeping each evaluator's label and reporting the spread, because a majority vote hides the disagreement. Compute IAA continuously throughout the campaign, not just at the start. Agreement can degrade as annotators fatigue or encounter novel examples not covered by the guidelines.

**Common pitfalls that destroy annotation quality.** Anchoring bias: the first example an annotator sees calibrates all subsequent ratings. Mitigate by randomizing example order and providing calibration examples at the start of each session. Fatigue effects: attention drops and ratings become noisier as a session goes on. Cap session length, starting around 30-45 minutes with breaks, and check agreement on items repeated late in a session to find your own limit. Scale compression: annotators tend to avoid extreme ratings (1 and 5), clustering around 3. Counteract with guidelines that explicitly describe what a 1 and a 5 look like, and include calibration examples at the extremes.

## Crowdsourcing Evaluation at Scale

For production AI systems processing millions of requests, evaluation must scale beyond what a small expert panel can handle. Crowdsourcing provides volume, but quality control is essential.

**When to use crowd workers vs domain experts.** Crowd workers (Mechanical Turk, Prolific, Appen) handle: fluency judgments (is the response well-written?), format compliance (does it follow instructions?), pairwise preferences (which answer is better?), and general helpfulness assessment. Domain experts are required for: factual correctness in specialized domains (medical, legal, financial), safety-critical assessments, and evaluation of technical depth. An expert judgment costs many times a crowd judgment, and the gap widens with the expertise the task needs, so route each item to the cheapest rater who can judge it reliably.

**Quality control for crowd annotations.** Attention checks, insert known-answer questions (10-15% of tasks) to identify inattentive workers. Workers who fail more than 20% of attention checks are excluded and their data is discarded. Gold standard questions: embed pre-evaluated examples with known correct ratings. Measure each worker's deviation from gold standard to compute a reliability score. Weight their annotations by this score. Minimum time thresholds: evaluations completed in under 10 seconds for a complex task are likely unread. Reject and re-queue. Redundancy: assign each example to 3-5 workers and aggregate through majority voting or weighted averaging. Redundancy costs more but produces more reliable results than relying on single annotators.

**The crowdsourcing evaluation pipeline.** Design task and guidelines, then pilot with 5-10 workers (calibration), then launch with attention checks and gold standards, then monitor IAA in real time, then exclude unreliable workers, then aggregate results, then validate against expert panel on a 10% subsample. Measure the agreement between crowd and expert labels on that subsample before relying on the crowd. It decides whether the crowd labels are good enough for quality monitoring, and safety-critical decisions need expert labels whatever the agreement.

## Selecting Evaluators

**Domain experts** provide expert assessment of content. Medical Q&A requires physicians. Limitations: expensive, slow, small pool, specific biases.

**Crowd workers** (MTurk, Prolific, Appen) provide scale: hundreds of evaluations within hours at low cost. Quality is variable; control mechanisms are needed: qualification tests, attention checks, rejection criteria, agreement thresholds.

**Target users**: sometimes the best evaluators. If the model is for students, students will assess clarity better than professors.

**Combined approach:** domain experts for correctness, crowd workers for fluency and helpfulness, target users for real-world usefulness.

## Number of Evaluators

**Minimum three** evaluators per example with majority voting or averaging.

**Inter-annotator agreement (IAA)** measures consistency: Cohen's kappa, Krippendorff's alpha, ICC. Low agreement indicates a difficult task, poor instructions, underqualified evaluators, or evaluators who legitimately disagree. Majority voting hides the last case, so keep the individual labels.

**Power analysis** determines the required sample size to detect an effect of a given magnitude. The smaller the expected difference, the more examples are needed.

**In practice:** for rough evaluation, 50-100 examples x 3 evaluations. For fine-grained comparisons (5-10% difference), hundreds of examples. For statistical rigor: consult a statistician.

## Bias in Human Evaluation

**Anchoring**: early examples influence the perception of subsequent ones.

**Order effects**: presentation order affects ratings. Randomize the A/B order.

**Length bias**: longer answers are perceived as more complete, even if the extra length is filler.

**Positional bias**: in a list of options, the first and last items attract more attention.

**Fatigue effects**: evaluation quality decreases over time. Long sessions produce less reliable results.

**Mitigation:** order randomization, condition balancing, session length limits, calibration examples, blind evaluation.

## Process Organization

**Preparation:** clear instructions, calibration examples, convenient interface.

**Pilot study**: testing on a small sample reveals problems with instructions and the interface.

**Evaluator training:** task explanation, example walkthrough, calibration session with discussion of disagreements.

**Monitoring:** tracking IAA in real time, checking attention checks, identifying outliers.

**Debriefing:** feedback from evaluators about problems and ambiguities.

**Documentation:** recording decisions, versioning instructions, preserving raw data.

## When to Use Human Evaluation

**Metric development**: calibrating automated metrics requires ground truth from humans. Conduct it once, then use the calibrated automated metrics.

**Critical decisions**: choosing between fundamentally different approaches. Automated metrics may miss important nuances.

**Novel tasks**: for non-standard tasks, no ready-made benchmarks exist.

**Final validation**: before a production release, verify that automated metrics are not misleading.

**Problem investigation**: when users complain but automated metrics look good.

## Running an Evaluation Campaign

A campaign is easy to launch and easy to poison, and the difference is in three controls that have to exist before the first task goes out.

**Attention checks, mixed in at a fixed ratio.** These are items with a known correct answer, indistinguishable from real ones. Without them you cannot tell a careful evaluator from a fast one, and paid annotation attracts fast ones.

**A minimum completion time.** A submission that arrives faster than the text can be read is not an evaluation. Reject on time as well as on content, and block an evaluator who fails attention checks systematically rather than once, since anyone can misread a single item.

**Qualification and no repeats.** Route each task only to evaluators who qualify for it, and never to one who has already judged it, or the same opinion arrives twice wearing different names.

Result analysis aggregates evaluations by task. For numerical ratings, the mean, median, and standard deviation are computed. For pairwise comparisons: majority voting with confidence as the proportion of votes for the winner.

Inter-annotator agreement is computed via Krippendorff's alpha: observed disagreement and expected disagreement are calculated, alpha = 1 - observed/expected. Krippendorff's own guidance (Content Analysis: An Introduction to Its Methodology, 2nd edition, 2004) is to rely on data with alpha of at least 0.800, to use data between 0.667 and 0.800 for tentative conclusions only, to discard data below 0.667, and to raise the bar when a wrong conclusion is costly.

Pairwise comparison scales through Elo. Randomize which system is shown first on every pair and restore the true order only when recording the result, because evaluators favor the left or first option at a measurable rate and an unrandomized harness turns that bias into a ranking. Update with `new = old + K x (actual - expected)`, where expected is `1 / (1 + 10^((opponent - own)/400))`.

Statistical significance is verified through a binomial test on direct comparisons between systems. With fewer than 10 direct matches: insufficient data. A p-value < 0.05 is considered significant.

## Key Takeaways

- **Human evaluation is the reference for the qualities only people can judge.** Automated metrics for usefulness, clarity, and tone need calibration against it, while facts, calculations, and executable behavior are better checked against authoritative state and tests. People disagree and err, so keep their disagreement visible.

- **Annotation guidelines determine evaluation quality.** A short rubric with a handful of annotated examples tends to produce better inter-annotator agreement than a long document without examples, and agreement measured after each revision confirms it.

- **Inter-annotator agreement (IAA) must be monitored continuously, not just at the start.** Cohen's kappa above 0.8 signals strong agreement. Below 0.4, find out whether the guideline is ambiguous or the evaluators legitimately disagree before redesigning anything.

- **Pairwise comparison is more reliable than absolute scoring.** Evaluators agree more often, the method is less sensitive to individual bias, and it enables Elo-style global rankings.

- **Crowdsourcing scales human evaluation but requires strict quality control.** Attention checks, gold standard questions, minimum time thresholds, and 3-5x redundancy raise the quality of crowd labels, and their agreement with expert labels on a held-out subsample decides whether they are good enough to use.

- **Bias is systematic and must be actively mitigated.** Anchoring, length bias, positional bias, and fatigue effects all degrade evaluation quality: randomization, session limits, and calibration examples are essential countermeasures.
