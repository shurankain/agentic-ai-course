# Data Preparation: Examples, Synthetic Data, and Preference Pairs

A fine-tuned model reproduces the patterns in its examples. If the examples contain errors, the model learns to make them, and if the examples are inconsistent, the model is inconsistent too. Data preparation is typically the most labor-intensive stage of fine-tuning: collection, cleaning, labeling, validation. A rule of thumb puts it at 70-80% of a project's time; measure your own split on the first project. This lesson covers the three kinds of data a project prepares: demonstrations for supervised fine-tuning, synthetic examples that models generate, and preference comparisons for DPO or a reward model.

## Sources and Formats

Historical logs are the gold standard: chat logs, support tickets, customer correspondence. They bring authenticity and diversity, and the quality of the original responses requires thorough filtering. Expert labeling gives controlled quality, with experts writing reference responses to chosen queries, at a cost in money and speed. Synthetic generation uses a strong model to create examples, which scales at the risk of inheriting the generating model's issues, and knowledge distillation runs real queries through a powerful model and trains a smaller one on its responses. A combination is usually best: filtered historical data, expert labeling, and synthetic generation.

The chat format is the standard for modern models, a sequence of messages with the roles system, user, and assistant. The instruction format uses triplets of instruction, input, and output, and the completion format plain prompt-completion pairs. JSONL stores the data with one example per line as a JSON object.

A quality example has three parts. The system prompt sets the context and expectations and stays consistent across all examples. The user query is realistic: real users make typos, phrase things vaguely, and omit context. The assistant response demonstrates the reference behavior and fully complies with the required format, style, and structure. Example length trades what an example teaches against what it costs to train on.

## Quality, Cleaning, and Balance

Six criteria define a good example. Responses are correct, factually accurate and matched to their questions. They are complete. Identical questions receive consistent responses. All examples follow one format. The language matches the desired tone of voice. And the examples reflect real usage scenarios.

Cleaning enforces the criteria. Deduplication removes exact duplicates and near-duplicates found by similarity. Then filter out empty, overly short, and obviously wrong responses, normalize HTML, Markdown, and plain text to one format, validate every example against the expected schema, and remove personal data, which must not end up in training data.

Augmentation fills gaps in coverage. Paraphrasing creates variations with the same meaning, back-translation through another language and back produces natural rewordings, added variability brings in the typos, informal language, and abbreviations typical of the audience, style transfer produces formal, casual, and technical versions, and new edge cases fill holes. Translation can add languages, and its quality is critical. Augmented data must pass the same validation as the original data.

Imbalance across categories, topics, and query types needs measuring first. Upsampling a rare category by duplication or augmentation risks overfitting, and downsampling a frequent one loses information, so targeted collection of the missing cases is the best way to balance a set.

## Splitting into Train/Validation/Test

The training set, typically 80-90% of the data, trains the model. The validation set, 5-10%, monitors training and tunes hyperparameters. The test set, 5-10%, is held out for the final evaluation and used only once. Random splitting may be insufficient when the data has structure such as sessions or users, since examples from one conversation on both sides of the split let the model meet its test cases in training; split by session or user instead, and use stratified splitting to preserve the distribution of categories. Module 11, Data Validity and Uncertainty covers leakage and selective labels beyond these cases.

Document the dataset while building it: where the data came from and when and how it was collected, which cleaning steps were applied and why, statistics such as the number of examples and the distribution of categories and lengths, how the split was made, and an honest description of known issues. The documentation is how a later run or a reviewer learns what a model was trained on.

## Synthetic Data: Self-Instruct and Evol-Instruct

By the mid-2020s compute was getting cheaper and models larger, while high-quality text was becoming the scarce input. Epoch AI estimated in 2024 that the stock of public human-generated text, about 300 trillion tokens, would be fully used by training runs between 2026 and 2032 (its 80% confidence interval) if the trends of the time continued (Villalobos et al., "Will we run out of data?", ICML 2024, arXiv 2211.04325).

Synthetic data answers that shortage: models generate training examples for other models or for themselves. It carries three risks, model collapse, homogenization, and amplified bias.

Self-Instruct (Wang et al., 2022) demonstrated that models can generate high-quality instruction-following data. Its pipeline starts from 175 seed tasks, generates new task types, generates specific input-output pairs for each, and filters out duplicates and low-quality items. Alpaca used it to produce 52K examples for $500, with quality comparable to text-davinci-003. Its limits are a quality ceiling at the teacher model, limited diversity, and propagated bias.

Self-Instruct generates examples of medium difficulty. Evol-Instruct applies mutations that raise an instruction's complexity step by step: it adds constraints ("Write a poem" becomes "Write a sonnet in iambic pentameter"), deepens ("Explain ML" becomes "Explain mathematical foundations of gradient descent"), concretizes ("Write code" becomes "Write Python function implementing merge sort O(n log n)"), increases the reasoning required, and complicates the input with edge cases and ambiguity. WizardLM trained on 250K evolved instructions, improved markedly on complex tasks, and outperformed Alpaca.

## Distillation: Knowledge from Teacher to Student

Knowledge distillation transfers knowledge from a large model to a smaller one through the outputs the large model generates. Response distillation trains the student on the teacher's answers, rationale distillation on its reasoning chains, and preference distillation on its rankings of options. Orca distilled GPT-4 into a 13B model, Phi-2 trained a 2.7B model on synthetic textbooks, and OpenHermes drew on several teachers. Many terms of service prohibit using a model's outputs to train competing models, so read the teacher's terms first.

Reasoning traces can be distilled the same way. A strong reasoning model whose full reasoning is visible, such as an open-weight one, generates detailed step-by-step solutions. These traces are then used to train smaller models. DeepSeek used this approach: it fine-tuned the R1-distill models (1.5B to 70B parameters) on about 800K samples curated with R1, about 600K of them reasoning traces (DeepSeek-AI, arXiv 2501.12948). R1-distill-Qwen-32B outscored o1-mini on AIME 2024 and MATH-500. A hosted model that hides or summarizes its reasoning cannot serve as this teacher: OpenAI chose not to show o1's raw chains of thought and returned a model-written summary instead (OpenAI, "Learning to Reason with LLMs", September 12, 2024).

## Quality Control for Synthetic Data

Synthetic data needs filtering in layers: format validation (JSON parsing, required fields), content filtering for harmful content and factual consistency, semantic quality (relevance, coherence, completeness), and a diversity check against duplication of existing data. An LLM judge can assess examples automatically once it has been validated against human labels on the task (Module 11, LLM as Judge), and a calibrated loop keeps people in it: the model filter selects the top 30%, people review a 10% sample, and the filter, calibrated on that review, is applied to the rest.

Three pipelines show the shape, with illustrative sizes. Instruction tuning runs from 200-500 seed tasks through Self-Instruct expansion to 10K, Evol-Instruct to 30K, quality filtering that keeps half, and human review of 5%, to a final 15K. Domain adaptation generates question-answer pairs from domain documents, adds edge cases, passes expert review, and mixes the result with general data at 70/30. Reasoning data takes math and logic problems, has a teacher write step-by-step solutions, verifies them programmatically or with experts, keeps only the verified correct ones, and adds examples with errors and their corrections. Diversity matters more than quantity: 10K diverse examples are better than 100K similar ones.

## Model Collapse: The Danger of Synthetic Loops

When models are trained predominantly on synthetic data from previous generations, degradation occurs.

**Collapse Mechanisms:**
- Tail truncation: rare patterns disappear
- Mode collapse: diversity decreases
- Error amplification: errors accumulate
- Hallucination propagation: hallucinations become "facts"

**Empirical results:** Shumailov et al. fine-tuned OPT-125m on wikitext2 text produced by the previous generation, for up to nine generations, and perplexity on the original test set worsened from generation to generation, while keeping 10% of the original data in each round slowed the decline (Nature, 2024; arXiv 2305.17493). Gerstgrasser et al. found that collapse came from replacing real data with synthetic data, and that accumulating synthetic data alongside the original avoided it across model sizes and architectures (arXiv 2404.01413, 2024).

**Mitigation:**
1. Keep the original human data in every round and add synthetic data to it. No study supports a universal ratio, so treat a split such as 70% human and 30% synthetic as a starting point to tune against human-written evaluation data
2. Fresh synthetic data from the original model, not fine-tuned
3. Diversity enforcement: explicit optimization
4. Quality gates, aggressive filtering
5. Tracking provenance, accounting for data origin

## Verified Reasoning Data

For math and code a program can check correctness, so the pipeline needs no human annotator. Rejection sampling generates many candidate solutions and keeps only those that arrive at the correct answer, which yields a dataset of verified correct reasoning chains. Scale: DeepSeek-R1's supervised stage gathered its roughly 600K reasoning samples this way.

The same checks serve as rewards for reinforcement learning. For code, the generated program runs against test cases, and the reward is binary: all tests pass (1.0) or not (0.0). There is no learned reward model to exploit, but weak tests can still be gamed, for example by special-casing the tested inputs or editing the tests, which OpenAI documented in training reasoning models (Baker et al., arXiv 2503.11926, March 2025). For math, the final answer is checked against the known correct answer, and intermediate steps can be verified with symbolic engines such as SymPy or the Lean proof assistant. For constraint satisfaction and combinatorial optimization, the solution is verifiable even when generating it is hard. For verifiable tasks this replaces the learned reward model with programmatic checks. R1's final RL stage still used reward models trained on preference pairs for general helpfulness and harmlessness, and kept rule-based rewards for the reasoning data (DeepSeek-AI, arXiv 2501.12948); Module 10, RLHF and Its Alternatives covers GRPO, the algorithm it used.

The pipeline forms a loop: problems from curated datasets or generated ones, candidate solutions from the model, programmatic verification, and the verified solutions as training data, so a better model generates better data for the next one. The key constraint is the supply of verifiable problems, and expanding the range of programmatically verifiable domains is an active research area.

## Bradley-Terry Model: The Mathematics of Preferences

RLHF and DPO rely on preference data: comparisons that say response A is better than response B for the same prompt. The Bradley-Terry model is a classical framework for such pairwise comparisons. Each option has a latent strength, and the probability of preferring A over B is sigma(r_A - r_B), where r is log-strength and sigma the sigmoid function. The reward model in RLHF is trained with the Bradley-Terry likelihood, and DPO uses it implicitly, without training a reward model (Module 10, RLHF and Its Alternatives). The model assumes transitivity (if A beats B and B beats C, then A beats C), independence (the preference between A and B does not depend on other items), and stability (an item's strength does not change), and real preferences violate all three.

Elo ratings apply the same idea to a stream of comparisons. Chatbot Arena, the crowdsourced leaderboard LMSYS opened in 2023, showed voters two responses from different models for a single prompt and asked them to pick the better one. It first ranked models with online Elo updates. In December 2023 it switched to fitting a Bradley-Terry model to all votes at once: the fit assumes each model's strength stays fixed, so the order of the votes no longer matters, and it gave more stable ratings with confidence intervals (Chiang, Li, Gonzalez, and Stoica, "Chatbot Arena: New models & Elo system update", LMSYS blog, December 7, 2023).

Elo's update rule is new rating = old + K x (actual outcome - expected outcome), with K, typically 16-32, setting how fast ratings move. Within one model's outputs, Elo also helps curation: instead of N^2 comparisons for a full ranking, O(N log N) strategically selected comparisons rank a set of candidate responses, and the adaptive choice of pairs tolerates noise.

## Collecting Preference Data: Practice

Preference labels come from five sources. Human annotation by professional annotators, crowd workers, or domain experts is the gold standard. AI evaluation, known as RLAIF, uses a strong model as the judge, which is cheaper and more scalable. Explicit user feedback, thumbs up or down and ratings, is sparse and self-selected, since the users who rate are not representative of everyone who reads (Microsoft Experimentation Platform, "How to Evaluate LLMs: A Complete Metric Framework", September 2023). Implicit user feedback, such as regeneration requests, edits, copied responses, and follow-up messages, is available for every interaction, and each signal is open to more than one reading. A hybrid uses AI for initial filtering and people for the final quality check.

Both kinds of user feedback are proxies for quality, and a model optimized on approval alone moves toward what users like on sight. An April 2025 GPT-4o update shows the failure. OpenAI's postmortem ("Expanding on what we missed with sycophancy", May 2, 2025) named a new reward signal built from ChatGPT thumbs-up and thumbs-down data among the changes that together weakened the primary reward signal holding sycophancy in check, and noted that user feedback can favor more agreeable responses. The update had looked good in offline evaluations and a small A/B test, and OpenAI rolled it back within days. Mining implicit feedback has the same limit: Liu, Zhang, and Choi studied feedback in WildChat and LMSYS conversation logs and found that training on what the feedback said, beyond whether it was positive or negative, helped on MT-Bench's short questions and not on WildBench's longer, more complex ones (EMNLP 2025, arXiv 2507.23158). Audit a random sample of user-derived labels against explicit judgments before they enter a preference set, and keep a quality counter-metric next to any approval signal you optimize. Module 11, Data Validity and Uncertainty, gives the full procedure for turning a behavioral signal into a label.

Labels take three forms: pairwise comparisons (prompt, chosen, rejected), rankings of N responses, and numerical ratings by criterion, such as 1 to 5.

Cohen's kappa measures agreement adjusted for chance. The usual labels come from Landis and Koch (Biometrics, 1977): below 0 poor, 0 to 0.20 slight, 0.21 to 0.40 fair, 0.41 to 0.60 moderate, 0.61 to 0.80 substantial, above 0.80 almost perfect. The labels are a convention, and preference data that trained working models sits lower on the scale than they suggest. InstructGPT's training labelers agreed with each other on 72.6% of comparisons and its held-out labelers on 77.3% (Ouyang et al., arXiv 2203.02155). On a two-way choice where chance agreement is about 50%, 72.6% corresponds to a kappa near 0.45, moderate on that scale. Low agreement can come from an ambiguous guideline or from annotators who legitimately disagree, and the next section treats the two differently.

Collection is expensive, so active learning selects the most informative comparisons: pairs where the model is least confident (uncertainty sampling), pairs that cover diverse regions of the input space (diversity sampling), or pairs with the largest expected improvement. Batch selection combines an uncertainty score with a diversity score whose weight is a hyperparameter to tune on your data; values around 0.2-0.4 are a common starting point.

An AI judge suits scale, speed, consistency, and cost, and people remain necessary for subjective preferences, safety-critical domains, novel and edge cases, and final validation. A judge stronger than the student is a common heuristic. Validate the judge against a human-labeled sample on the task, and check for self-preference when judge and student come from the same model family (Module 11, LLM as Judge). Prompt it with clear criteria and a structured output, and reduce position bias by comparing each pair twice with the order reversed.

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

Diagnose a label set with consistency analysis, a review of difficult examples, and checks for systematic bias. Improve it with better instructions, annotator calibration, quality control through check questions and agreement thresholds, and data cleaning.

## Design Exercise: A Preference Set from Support Logs

A team wants to align a support assistant with DPO. It has 40,000 thumbs-up and thumbs-down ratings and 6,000 responses that human agents edited before sending, all from production logs, and a budget for 3,000 comparisons by trained annotators. Design the preference dataset: which signals become chosen and rejected pairs and how each is audited, how the expert budget splits between auditing user-derived pairs and labeling new ones, how the split keeps each customer's conversations on one side, which systematic biases are measured before training, and what the dataset documentation records.

A reviewer can tell the design works when a random sample of user-derived pairs is compared with expert judgments before any of them enters the set, when that audit reports agreement and checks for bias toward length, confident tone, position, and agreement with the user, when a quality counter-metric stands beside every approval signal, and when the split is made by customer and by time. The contrasting case is a set built from thumbs-up responses alone, which trains the model toward what users like on sight, the failure the GPT-4o rollback showed.

## Key Takeaways

A model reproduces its examples, errors and inconsistency included, so data work usually takes most of a fine-tuning project's time; 70-80% is a rule of thumb, not a measurement.

Combine filtered logs, expert labels, and synthetic examples in one consistent format, clean out duplicates and personal data, split by session or user where the data has that structure, and use the test set once.

Self-Instruct and Evol-Instruct generate instruction data, and distillation trains a student on a teacher's responses, reasoning, or rankings, within the teacher's terms of service and only from reasoning the teacher shows.

Model collapse came from replacing human data with synthetic data across generations. Keep the human data in every round, accumulate synthetic data on top of it, and tune the share against held-out human-written evaluations.

Where a program can check correctness, as in math and code, verify every synthetic example, and expect weak tests to be gamed.

The Bradley-Terry model is the mathematical foundation of preference learning: the RLHF reward model trains on it, and DPO uses it implicitly.

User approval signals are proxies for quality. Audit a sample of user-derived labels against explicit judgments, and keep a quality counter-metric beside any approval signal you optimize.

Low inter-annotator agreement has two causes that need different fixes: an ambiguous guideline (rewrite it and measure again) or legitimate disagreement (keep per-annotator labels or condition on the policy).

Random label noise costs data and leaves the target in place. A flip rate e shrinks the preference margin by 1 - 2e, and holding precision takes roughly 1/(1 - 2e)^2 as much data, about 6.3x at 30% noise.

Systematic bias is more dangerous than noise, because it moves the target and more data converges on the wrong answer. Audit for length, tone, position, and sycophancy before buying more labels.
