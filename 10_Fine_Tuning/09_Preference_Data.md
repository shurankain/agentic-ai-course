# Preference Data: The Foundation of Alignment

RLHF and DPO rely on preference data: comparisons of "A is better than B". The quality of this data directly determines the quality of the trained model.

## Bradley-Terry Model: The Mathematics of Preferences

The Bradley-Terry model is a classical mathematical framework for modeling pairwise comparisons. The idea: each option has a latent "strength", and the probability of selection is determined by the ratio of strengths.

Probability of preferring A over B = sigma(r_A - r_B), where r is log-strength, sigma is the sigmoid function.

**Connection to RLHF and DPO:**
- The Reward Model in RLHF uses Bradley-Terry likelihood for training
- DPO implicitly uses Bradley-Terry, but without explicitly training a reward model

**Model assumptions:**
- Transitivity: if A > B and B > C, then A > C
- Independence: preference of A vs B does not depend on other items
- Stability: item strength does not change

In practice, these assumptions are violated.

## Elo Ratings for Models and Responses

**Elo in the LLM arena:** Chatbot Arena, the crowdsourced leaderboard LMSYS opened in 2023, showed voters two responses from different models for a single prompt and asked them to pick the better one. It first ranked models with online Elo updates. In December 2023 it switched to fitting a Bradley-Terry model to all votes at once: the fit assumes each model's strength stays fixed, so the order of the votes no longer matters, and it gave more stable ratings with confidence intervals (Chiang, Li, Gonzalez, and Stoica, "Chatbot Arena: New models & Elo system update", LMSYS blog, December 7, 2023).

Update formula: new rating = old + K x (actual outcome - expected outcome). K (typically 16-32) determines the rate of rating change.

**Elo for preference data curation:** can be applied for efficient curation within a single model. Instead of N^2 comparisons for full ranking, O(N log N) strategically selected comparisons suffice.

Advantages: dramatically more efficient, provides full ranking, robust to noise, adaptive pair selection.

## Collecting Preference Data: Practice

**Sources:**
- Human annotation (gold standard): professional annotators, crowdsourcing, domain experts
- AI evaluation (RLAIF): a strong model as judge, cheaper and more scalable
- User feedback (explicit): thumbs up/down and ratings, sparse and self-selected, since the users who rate are not representative of everyone who reads (Microsoft Experimentation Platform, "How to Evaluate LLMs: A Complete Metric Framework", September 2023)
- User feedback (implicit): regeneration requests, edits, response copying, follow-up messages, available for every interaction and each open to more than one reading
- Hybrid: AI for initial filtering, human for final quality check

Both kinds of user feedback are proxies for quality, and a model optimized on approval alone moves toward what users like on sight. An April 2025 GPT-4o update shows the failure. OpenAI's postmortem ("Expanding on what we missed with sycophancy", May 2, 2025) named a new reward signal built from ChatGPT thumbs-up and thumbs-down data among the changes that together weakened the primary reward signal holding sycophancy in check, and noted that user feedback can favor more agreeable responses. The update had looked good in offline evaluations and a small A/B test, and OpenAI rolled it back within days. Mining implicit feedback has the same limit: Liu, Zhang, and Choi studied feedback in WildChat and LMSYS conversation logs and found that training on what the feedback said, beyond whether it was positive or negative, helped on MT-Bench's short questions and not on WildBench's longer, more complex ones (EMNLP 2025, arXiv 2507.23158). Audit a random sample of user-derived labels against explicit judgments before they enter a preference set, and keep a quality counter-metric next to any approval signal you optimize. Module 11, Data Validity and Uncertainty, gives the full procedure for turning a behavioral signal into a label.

**Data format:**
- Pairwise comparisons: prompt, chosen, rejected
- Rankings: ranking of N responses
- Ratings: numerical score (1-5) by criteria

**Inter-Annotator Agreement:**

Cohen's kappa measures agreement adjusted for chance. The usual labels come from Landis and Koch (Biometrics, 1977): below 0 poor, 0 to 0.20 slight, 0.21 to 0.40 fair, 0.41 to 0.60 moderate, 0.61 to 0.80 substantial, above 0.80 almost perfect. The labels are a convention, and preference data that trained working models sits lower on the scale than they suggest. InstructGPT's training labelers agreed with each other on 72.6% of comparisons and its held-out labelers on 77.3% (Ouyang et al., arXiv 2203.02155). On a two-way choice where chance agreement is about 50%, 72.6% corresponds to a kappa near 0.45, moderate on that scale. Low agreement can come from an ambiguous guideline or from annotators who legitimately disagree, and the next section treats the two differently.

## Active Learning for Preferences

Collecting preference data is expensive. Active learning selects the most informative comparisons.

**Strategies:**
- Uncertainty sampling: prioritize pairs where the model is least confident
- Diversity sampling: cover diverse regions of the space
- Expected model improvement: select pairs with the maximum expected improvement

**Batch Active Learning:** a combined score balancing importance (uncertainty) and diversity. The diversity weight is a hyperparameter to tune on your data, and values around 0.2-0.4 are a common starting point.

## Data Quality and Its Impact

Label problems come in four kinds, and each needs a different response:
- Random corruption: labels flip independently of content. It costs data and leaves the target in place.
- Systematic mislabeling: errors correlate with length, confident tone, position in the comparison, or agreement with the user's stated view. It moves the target, and more data converges on the wrong answer.
- Legitimate disagreement: annotators apply different defensible standards or preferences. Averaging them produces a target nobody holds, so keep per-annotator labels or condition on the policy each annotator applied. The InstructGPT authors made the same point: when labelers disagree, aligning to the average labeler preference may not be desirable.
- A poorly defined target: the guideline does not determine the answer. Relabeling does not fix it. Rewrite the guideline and measure agreement again.

A fifth problem sits outside the labels: distribution mismatch, where the preference data does not cover the queries the model will see in production. Module 11, Data Validity and Uncertainty, treats the four kinds for labels of every type, beyond preferences.

**Random noise costs data.** Symmetric noise below 50% does not make preference labels random. If each label flips with probability e, a true preference probability p becomes e + (1 - 2e)p. The ordering survives and the margin over one half shrinks by the factor 1 - 2e, so at 30% noise the signal keeps 0.4 of its clean strength. Chowdhury, Kini, and Natarajan bounded the gap between the optimal policy and rDPO, a DPO loss corrected for a known flip rate, by a term that grows as 1/(1 - 2e) and shrinks as 1/sqrt(n) in the dataset size n (ICML 2024, arXiv 2403.00409). Holding the bound fixed therefore takes about 1/(1 - 2e)^2 as much data: about 1.6x at 10% noise, 2.8x at 20%, 6.3x at 30%, and 25x at 40%. The multipliers follow from the bound and have not been measured directly. Classifiers behave the same way: Natarajan, Dhillon, Ravikumar, and Tewari ("Learning with Noisy Labels", NIPS 2013) showed that symmetric flips at any rate below one half leave the Bayes-optimal decision unchanged, while unequal flip rates move its threshold away from one half.

Experiments agree. Gao, Alon, and Metzler injected random, Bradley-Terry, and Gaussian noise into DPO training of a T5-Large model on Reddit TL;DR summarization and Anthropic-Helpful dialogue, and scored the result by win rate against the SFT model under a gold reward model (preprint, arXiv 2404.09824). Below 30% noise, each extra 10 points of noise cost less than 10 points of win rate. Above 40%, it cost 20 to 30 points. The aligned model still beat the SFT model at 45% noise and fell below it only at 50%, where preferences carry no signal. Stronger KL regularization and higher dropout did not help. Filtering out low-confidence pairs helped against the two noise types that concentrate on close pairs and did nothing against uniform random flips. At a 0.99 confidence threshold the filter removed so much data that it hurt in every setting. The confidence scores came from the gold reward model, which a real pipeline has to approximate.

The rDPO paper measured the same effect. With 40% random flips on IMDb sentiment generation and a gpt2-large policy, DPO's reward under the ground-truth sentiment model fell to 0.88 against 0.99 on clean data, and rDPO kept 0.99. On Anthropic's helpful-harmless data with Llama-2-7B, judged by GPT-4, the win-rate improvement over SFT was 45.78% for DPO and 51.20% for rDPO with the flip rate set to 0.1. Real annotation is noisy anyway: if all the disagreement among InstructGPT's labelers were independent random error, each labeler would be flipping about 13% to 16% of comparisons, and RLHF worked.

**Systematic bias moves the target.** When label errors correlate with a feature of the response, training learns the feature. Singhal, Goyal, Xu, and Durrett found in three settings that most of the reward gain from RLHF came from longer responses, and that a reward based on length alone reproduced most of RLHF's improvement over the SFT model (COLM 2024, arXiv 2310.03716). Sharma et al. found that humans and preference models both preferred convincingly written sycophantic responses over correct ones a non-negligible fraction of the time (ICLR 2024, arXiv 2310.13548). The GPT-4o update described above shows the same mechanism in production. Audit labels for length, tone, position, and agreement-with-the-user bias before buying more of them. Random noise costs data, and systematic bias changes what the model learns.

**Diagnostics:** consistency analysis, analysis of difficult examples, checking for systematic bias.

**Improving quality:** better instructions, annotator calibration, quality control (check questions, agreement thresholds), data cleaning.

## RLAIF: Synthetic Preferences

**When to use AI evaluation:** scale, speed, consistency, cost.

**When human evaluation is necessary:** subjective preferences, safety-critical domains, novel/edge cases, final validation.

**Best practices:**
- Model selection: a judge stronger than the student is a common heuristic. Validate the judge against a human-labeled sample on the task, and check for self-preference when judge and student come from the same model family (Module 11, LLM as Judge)
- Prompting for consistency: clear criteria, structured output
- Reducing position bias: compare twice with reversed order

## Key Takeaways

The Bradley-Terry model is the mathematical foundation of preference learning.

Elo ratings are effective for ranking responses and prioritizing annotation. O(N log N) instead of O(N^2).

Low inter-annotator agreement has two causes that need different fixes: an ambiguous guideline (rewrite it and measure again) or legitimate disagreement (keep per-annotator labels or condition on the policy). A kappa threshold alone cannot tell them apart.

Active learning maximizes the informativeness of each comparison.

Random label noise costs data and leaves the target in place. A flip rate e shrinks the preference margin by 1 - 2e, and holding precision takes roughly 1/(1 - 2e)^2 as much data, about 6.3x at 30% noise. Labels with 30% symmetric noise keep 0.4 of the clean signal, far from random.

Systematic bias is more dangerous than noise, because it moves the target and more data converges on the wrong answer. Audit for length, tone, position, and sycophancy before buying more labels.

RLAIF is scalable but requires careful prompting and validation on human data.

A hybrid approach is optimal: AI for speed and scale, human for quality and edge cases.
