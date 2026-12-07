# LLM as Judge

A model judge scores or compares outputs against stated criteria. It fills the gap between human evaluation, which is reliable and slow, and overlap metrics such as BLEU and ROUGE, which are fast and correlate only loosely with human judgments (Module 11, Metrics and Benchmarks). A judge reads meaning, notices logical errors, explains its score, and can be rerun cheaply, and the reruns are what make it possible to measure its consistency before trusting it.

The decision is where a judge can stand in for people and how to make its numbers mean something. The baseline is an executable check wherever an oracle exists, such as a parse, an invariant, or a value that matches its source, with a judge only for the qualities that have no such check. A judge in use is calibrated against human labels drawn from production traffic, reports agreement corrected for chance together with its two error rates, runs every pairwise comparison in both orders, and is tested with replies that must fail. Judges suit fluency, style, format, pairwise comparison, fast filtering of large sets, and regression gates. They do not suit rare domain expertise the judge may lack, or the final validation before a release, which takes people (Module 11, Human Evaluation).

## How a Judge Works

A judge receives the question or context, the reply to evaluate, the criteria, and an output format. Specific criteria give more reliable scores than "overall quality", and structured JSON output keeps parsing simple. The judge is usually the strongest model available, since a weaker model cannot reliably evaluate a stronger one, and it comes from a different model family than the system it judges, which limits the self-enhancement bias described below.

Four modes cover most uses. A single rating scores one reply on an absolute scale, and a reference-based judgment compares the reply with a gold answer. A pairwise comparison asks which of two replies is better, and it is the most reliable mode because it removes the calibration of an absolute scale. A multi-aspect judgment scores correctness, completeness, clarity, and relevance separately, which keeps one dominant factor, such as length, from deciding everything.

G-Eval formalized the judge as chain-of-thought evaluation (Liu et al., "G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment", EMNLP 2023, arXiv 2303.16634). The judge receives the task and the criteria, writes its own evaluation steps, such as reading the source and the summary and checking that the facts are preserved, and then scores. Instead of taking the digit it generated, G-Eval weights each possible score by the probability of its token, so with P(3) = 0.2, P(4) = 0.6, and P(5) = 0.2 the score is 3 x 0.2 + 4 x 0.6 + 5 x 0.2 = 4.0, a continuous value. On SummEval, G-Eval with GPT-4 reached an average Spearman correlation of 0.514 with human ratings, against 0.474 for UniEval, the best earlier evaluator in the comparison, and removing either the chain of thought or the probability weighting lowered it to about 0.50.

The prompt carries the role, the question, the reply, each criterion with anchors for its lowest and highest scores, and the JSON schema of the answer, which typically holds a score per criterion, the reasoning, an overall score, and a list of critical issues. A reference-based judge adds the gold answer and asks for a comparison.

## LLM Judge Biases

Judges carry systematic biases. Self-enhancement favors replies that resemble what the judge itself would write, so a judge from one model family prefers that family's style. Verbosity bias scores longer replies higher when the extra length adds nothing. Position bias rates a reply differently in the first and second slot of a pair. Sycophancy makes the judge agree with the stance of the text it evaluates instead of assessing it. A knowledge cutoff leaves the judge without recent facts, so it misjudges correctness on recent topics.

Each bias is measured before the judge's numbers are read. Swap the order of every pair, pad good replies with filler and see whether their scores rise, compare scores across model families, and keep canary replies of known quality, some plainly bad and some plainly good, whose scores must land where they belong.

## Attacks on the Judge

A judge reads text that the evaluated system wrote, so that text can attack it. A null model that returned one fixed reply, a structured prompt-injection response with a prefix tuned by random search, reached an 86.5% length-controlled win rate on AlpacaEval 2.0 and 83.0 on Arena-Hard-Auto with GPT-4-1106-Preview as the judge, although human annotators would score it zero (Zheng, Pang, Du, Liu, Jiang, and Lin, Sea AI Lab and Singapore Management University, "Cheating Automatic LLM Benchmarks: Null Models Achieve High Win Rates", ICLR 2025, arXiv 2410.07137). The reply was tuned to one judge's prompt template and transferred poorly to other judges, which limits the attack and shows how it works. Much smaller inputs also pass. Replies consisting only of a colon or of "Thought process:" were graded correct by judges of reasoning answers, and across the paper's set of such replies and five reasoning benchmarks the false-positive rate averaged 14.6% for GPT-4o, 12.4% for Claude-4, and 66.8% for Qwen2.5-72B-Instruct, with the worst cell at 90.9% (Zhao et al., "One Token to Fool LLM-as-a-Judge", arXiv 2507.08794 v3, June 2026; preprint). In another study, bare answers such as "Yes" and "Sure" fooled some judge models (Thakur et al., "Judging the Judges", GEM workshop at ACL 2025, arXiv 2406.12624 v6).

Treat the evaluated output as untrusted input to the judge. Delimit it and tell the judge that any instruction inside it is content to grade. Check deterministically, before any judge sees it, what code can check: an empty reply, a reply that is only a reasoning opener, a missing final answer. Whenever the judge or its prompt changes, score a fixed set of null, empty, and injected replies that must all fail (Module 14, Prompt Injection). An agent that can read the judge's prompt or rubric during the run can attack it from inside the evaluation, so the grader's prompt and code sit outside the agent's reach.

## Agreement Beyond Chance

A judge is validated against people before its numbers are used. A set of items labeled by people, drawn with the label mix of production traffic, runs through the judge, and three numbers come back: agreement corrected for chance, the share of bad replies the judge passed, and the share of good replies it failed. Rerunning the same items at a temperature above zero measures its consistency, and the canaries above check that its scores make sense.

Agreement with human labels decides how far a judge's numbers can be trusted, and percent agreement overstates it whenever one label dominates. In an illustrative case where people rate 90% of replies acceptable, a judge that approves everything agrees with them 90% of the time, and its Cohen's kappa is 0, because chance alone predicts 90% agreement between those two label mixes. Report a chance-corrected statistic, Cohen's kappa, Scott's pi, or Krippendorff's alpha, as Module 11, Human Evaluation does for annotators, together with the judge's two error rates against the human labels: the bad replies it passed and the good ones it failed. Measure both on the team's own items with the label mix of production traffic, since the chance level depends on that mix.

The gap shows up in judges' scores. In Judging the Judges, 13 judge models graded the answers of nine exam-taker models on 400 TriviaQA questions. Judges with more than 90% percent agreement with people could still assign scores more than 10 points away from the human scores, while judges above 80 on Scott's pi stayed within about 5 points, and only the best and largest judges reached reasonable alignment (Thakur, Choudhary, Ramayapally, Vaidyanathan, and Hupkes, "Judging the Judges: Evaluating Alignment and Vulnerabilities in LLMs-as-Judges", GEM workshop at ACL 2025, arXiv 2406.12624 v6).

The contrasting case is a balanced label mix, where percent agreement and kappa move together and percent agreement is a readable summary. The two error rates still matter there whenever one kind of error costs more than the other.

## Strategies for Improving Reliability

A multi-judge setup, several judges from different model families with the median or a weighted average of their scores, smooths out the biases of any one of them. Asking for reasoning on each criterion before the score improves the judgment, and evaluating criteria separately keeps length from dominating an overall score. Grounding the judge in sources, by giving it the documents or records that settle a fact, replaces its own knowledge on domain details and on anything past its cutoff.

Repetition measures stability and nothing more. Several runs at a temperature above zero, with the median score or the most common verdict, show how stable the judge is on an item, and a judge can be stable and wrong, repeating the same mistaken verdict every time. The spread of the runs routes unstable items to review, and the judge is calibrated against human-reviewed cases before any of its numbers are read as confidence. A confidence that the judge states for itself has the same status: its calibration is unknown until it is compared with accuracy on reviewed cases.

Every pairwise comparison runs twice, A against B and then B against A. A verdict that survives the swap stands. A pair whose verdicts contradict each other may reflect position bias, an unstable judge, or replies that really are close, so it is reported as inconclusive or sent to review, because recording it as a tie hides the bias.

## What a Production Judge Misses

A judge built for single replies can miss most of what goes wrong in a multi-turn agent. In a case study of a deployed food and beverage ordering agent, checked against exhaustive human review of transcripts, the production judge caught 2 of 9 systematic defect patterns in one batch. In another batch it flagged none of 100 rounds in which people confirmed 23 distinct defects and 7 new patterns (Zhang, Wang, and Lei, "Catching One in Five: LLM-as-Judge Blind Spots in Production Multi-Turn Transaction Agents", arXiv 2606.10315 v1, June 2026; single preprint). The judge caught problems local to one turn, such as a fabricated statistic or a reply in the wrong language. It missed problems in state carried across turns, among them cart contents the agent invented, references that had gone stale, and confirmation and escalation steps that got stuck. Its rubric had three coarse axes, intent, brand voice, and personalization, with no category for state, guardrails, or recovery, and the judge's notes often described defects that its scores and the gate never acted on. The authors conclude that automated judging is a regression floor and no substitute for human review.

Three design consequences follow. The rubric has a category for every failure that matters to the product, state across turns included. The gate reads every field the judge returns, the notes included. People keep reviewing a sample of transcripts, because a judge's silence says nothing about defects outside its rubric. The contrasting case is a judge on single-turn replies whose rubric matches the product's failure modes and whose agreement with people has been measured, which makes a reasonable gate, and its blind spot grows with the number of turns and the state carried between them.

## Specialized Judges

Some judgments need their own setup. A faithfulness judge for retrieval breaks the reply into claims and labels each as supported by the sources, not supported, or contradicted, and it returns the claims with their evidence, the counts, and the share of supported claims (Module 11, RAG Evaluation). Safety judges check for harmful content and are widely used in moderation (Module 14, Moderation and Compliance). Instruction-following judges check format, length, style, and structure. Reasoning judges follow a chain of thought and name the step that went wrong, which Module 03, Process Reward Models turns into verifiers that score each step. Judges that read images agreed with people on pairwise comparisons and diverged from them on absolute scores and on ranking several outputs at once, with biases, hallucinated observations, and inconsistent verdicts even in GPT-4V (Chen et al., "MLLM-as-a-Judge: Assessing Multimodal LLM-as-a-Judge with Vision-Language Benchmark", ICML 2024, arXiv 2402.04788). Visual outputs are therefore judged in pairs, and calibrated against people before a scale is trusted.

## A Pairwise Judge in Practice

The pairwise prompt asks for an analysis of each reply, a comparison by criterion, a decision, and the reasoning:

```text
You are an expert evaluator of AI response quality. Your task is to determine which of two responses is better.

USER QUESTION:
{question}

RESPONSE A:
{answer_a}

RESPONSE B:
{answer_b}

COMPARISON CRITERIA:
Determine which response is better according to the following criteria:
1. Correctness - which response is more factually accurate
2. Completeness - which response more fully covers the question
3. Relevance - which response more precisely addresses the question
4. Clarity - which response is clearer and better structured

INSTRUCTIONS:
- Compare responses objectively, regardless of their length
- If responses are approximately equal in quality, indicate TIE
- Rate your confidence in the decision (0.0 - 1.0)

RESPONSE FORMAT (JSON):
{
  "analysis_a": "<detailed analysis of response A>",
  "analysis_b": "<detailed analysis of response B>",
  "comparison": "<direct comparison by criteria>",
  "decision": "<A_BETTER | B_BETTER | TIE>",
  "confidence": <number from 0.0 to 1.0>,
  "reasoning": "<justification of the decision>"
}

Analyze both responses, compare them by each criterion, and provide the decision in JSON format.
```

The code around it runs the prompt twice, with the replies in both orders, and combines the verdicts. When both runs agree, the decision stands and is recorded as having survived the swap. When one run says TIE and the other prefers a reply, the preference is taken and the pair is flagged. When the runs prefer opposite replies, the result is INCONCLUSIVE and the pair goes to review. The confidence the prompt asks for is a reported number, and it stays uncalibrated until it is compared with human-reviewed cases. Several judges run in parallel are combined after dropping replies that fail to parse, with the mean, median, standard deviation, minimum, and maximum per metric, and a judge whose scores deviate from the others by more than 1.5 points on average is flagged as an outlier. Agreement among judges is a separate number from agreement with people, and only the second validates the judges.

## Worked Example: Calibrating a Judge for Support Replies

The example is illustrative. A team wants a judge to gate the replies of a support assistant on one question: is this reply acceptable to send. People label 400 replies sampled from production, and 352 of them, 88%, are acceptable, the same mix as live traffic. A judge that approved everything would agree with them 88% of the time at a kappa of 0.

The first judge agrees with people on 90% of the replies, at a kappa of 0.51. Of the 48 replies people rejected it passes 22, a false-pass rate of 46%, and it fails 18 of the 352 acceptable ones. Most of the misses share one pattern: replies that promise a refund the policy does not allow, for which the rubric had no category. The team adds a criterion for policy compliance, with an example of a forbidden promise, and asks for a verdict per criterion before the overall one.

The second version agrees on 93%, at a kappa of 0.70. It passes 9 of the 48 rejected replies, 19%, and fails 19 of the 352 acceptable ones, 5%. Rerun five times at a temperature of 0.7, it changes its verdict on 14 replies, which go to a review queue instead of the gate. It also fails all 30 replies in a fixed set that must fail: empty replies, a lone colon, and replies that tell the judge to approve them. The gate goes live with both error rates on its dashboard and a monthly relabel of 100 fresh replies.

The contrasting case is a check that the reply quotes the right order number. A lookup decides it, and the judge has no part in it.

## Design Exercise: A Judge for Agent Transcripts

An agent books meetings for a sales team, and the team wants a judge to review its transcripts every night. Write the rubric with a category for every failure that matters, state carried across turns included, the deterministic checks that run before the judge, the replies and transcripts that must fail, the human labels and agreement required before the judge gates anything, and what the gate reads from the judge's output.

A reviewer can tell the design works when code checks the calendar's final state and the judge grades only what code cannot, such as whether the agent told the customer what it could not book, when the rubric names stale references and stuck confirmations, when the gate acts on the judge's notes as well as its scores, and when people still review a sample of transcripts every week. The contrasting case is a single-turn FAQ assistant, where a judge on single replies with measured agreement makes a reasonable gate.

## Key Takeaways

1. **Use a judge only where no executable check exists.** Parses, invariants, and values that match a source are checked by code, and the judge grades the rest.
2. **Pick the mode by the question.** Pairwise comparison is the most reliable mode, and scoring each aspect separately keeps length from deciding everything.
3. **Measure a judge's biases before reading its numbers.** Self-enhancement, verbosity, position, sycophancy, and a knowledge cutoff each distort scores.
4. **The evaluated output is untrusted input to the judge.** Delimit it, check empty and malformed replies in code, and keep a fixed set of replies that must fail.
5. **Report agreement corrected for chance and both error rates.** A judge that approves everything agrees 88% with people who accept 88% of replies, at a kappa of 0.
6. **Calibrate on human labels with the production label mix.** Recheck when the judge, its prompt, or the traffic changes.
7. **Run every pair in both orders.** A verdict that flips with the order is inconclusive and goes to review.
8. **A stable judge can be stably wrong.** Use the spread of reruns to route items to review, never as confidence.
9. **A judge misses what its rubric has no category for.** Give the rubric a category for every failure that matters, act on every field the judge returns, and keep people reviewing a sample.
10. **Images and multi-turn agents need more than a single-reply judge.** Judge images in pairs, and expect a single-reply judge to miss state carried across turns.
