# Scaling Laws: The Science of Model Scaling

## When Bigger Really Is Better

The loss of a language model falls along power laws in its parameters, its training data, and its training compute, smoothly enough to plan with. Kaplan et al. at OpenAI showed this in 2020, and it changed how training runs are budgeted: a team trains a few small models, fits the curve, and predicts the loss of a model many times larger before paying for it.

For an architect, the laws answer four questions. The first is what a training run costs. Training compute is about 6 x N x D floating-point operations for N parameters and D tokens, and the price of that compute falls quickly, so price it from current GPU rates. The second is what size a budget should buy. Compute-optimal training uses about 20 tokens per parameter, and a model that will serve heavy traffic is often trained smaller and longer than that. The third is what scale does not predict: some abilities appear abruptly on some metrics, and small models do not forecast them. The fourth is where to spend compute at inference, where reasoning longer on a hard request is a scaling axis of its own, chosen per request.

## Original OpenAI Scaling Laws

### Mathematical Formulation

The original scaling laws (Kaplan et al., 2020) relate loss to three factors by power-law relationships of the form L = (constant / size)^α. A power law gives the same proportional gain for each doubling of the factor, which is what makes it usable for planning.

**Loss as a function of parameters:** L(N) = (N_c / N)^α_N, where N_c and α_N are fitted constants. Kaplan et al. fitted the parameter exponent at about 0.076 for non-embedding parameters, so doubling the parameter count, from 7B to 14B for example, lowers loss by about 5%, and every further doubling lowers it by the same proportion.

**Loss as a function of data:** L(D) = (D_c / D)^α_D. Doubling the data from 500B to 1T tokens yields approximately the same improvement as doubling the parameters.

**Loss as a function of compute:** total compute C, counted in floating-point operations (FLOPs), follows L(C) = (C_c / C)^α_C. This is the planning formula: a fixed GPU budget predicts the final loss.

**Combined law:** the three factors combine into one formula that accounts for the interaction of parameters and data. With it a team can ask, for the same compute, whether a 13B model on 1T tokens or a 7B model on 2T tokens ends with the lower loss.

### Key Empirical Findings

**Smoothness of scaling:** the relationship stayed a power law over the whole range measured, with some trends spanning more than seven orders of magnitude. That is what makes extrapolation possible: train small models, plot the curve, and predict a model a thousand times larger.

**Parameter priority:** at a fixed compute budget, the original fits favored larger models trained on less data. That led to models like GPT-3, 175B parameters trained on 300B tokens, which the Chinchilla work below showed to be undertrained.

**Diminishing returns:** each doubling removes the same fraction of the remaining reducible loss, so the absolute gain per doubling shrinks as the model grows. Later fits add an irreducible term: Hoffmann et al. put the floor at about 1.69 nats on their data (Chinchilla, 2022), and no amount of scale removes that remainder.

**The constants are local:** the exponents and constants belong to an architecture, a dataset, and a tokenizer. A team that plans with a scaling law fits it on small runs of its own setup instead of borrowing published constants.

### Practical Implications of the Original Laws

From these fits, OpenAI recommended growing parameters faster than data: for 10 times more compute, about 5 times more parameters and 2 times more data, with large models stopped early once loss stopped improving. GPT-3 followed that strategy, and so did the largest models after it: Gopher (280B), Megatron-Turing NLG (530B), and PaLM (540B), the last published in April 2022, a week after the Chinchilla paper. All of them were large and, by the standard that came next, undertrained.

## Chinchilla: Rethinking Optimal Scaling

### Most Large Models Were Undertrained

In March 2022, DeepMind published "Training Compute-Optimal Large Language Models" (Hoffmann et al., arXiv 2203.15556), known as the Chinchilla paper. It found that GPT-3, Gopher, Megatron-Turing NLG, and their peers had been trained on too few tokens for their size. With compute split optimally between parameters and data, each should have been smaller and trained much longer, and a model a quarter of Gopher's size, trained that way, did better on the same budget.

### The Compute-Optimal Ratio

In the Chinchilla fits, the optimal parameter count N and token count D grow equally with compute: both are proportional to the square root of C. Kaplan's fits had N proportional to C^0.73 and D to C^0.27. For 100 times more compute, Kaplan's exponents called for about 29 times the parameters and 3.5 times the data, and Chinchilla's for 10 times each.

**The rule of thumb:** compute-optimal training uses about 20 tokens per parameter, so a 7B model is trained on 140B tokens and a 70B model on 1.4T.

### Tokens per Parameter in Practice

The table compares models by their ratio of training tokens to parameters (D/N). A ratio near 1 or 2 is far below the compute-optimal 20, and a ratio well above 20 means deliberate overtraining for cheaper inference.

| Model | Parameters | Training Tokens | Ratio D/N | Status |
|--------|-----------|-----------------|-----------|--------|
| GPT-3 | 175B | 300B | 1.7x | Undertrained |
| Gopher | 280B | 300B | 1.1x | Undertrained |
| Chinchilla | 70B | 1.4T | 20x | Compute-optimal |
| LLaMA | 65B | 1.4T | 21x | Compute-optimal |
| LLaMA 2 | 70B | 2T | 29x | Over-optimal |

By the rule, GPT-3's 175 billion parameters called for 3.5 trillion tokens, almost 12 times what it was trained on.

### The Test: Chinchilla Against Gopher

DeepMind tested the prediction directly. Chinchilla (70B parameters, 1.4T tokens) used the same compute budget as Gopher (280B parameters, 300B tokens) and outperformed it on nearly every evaluated task, by wide margins. On MMLU it averaged 67.6% against Gopher's 60.0% and did better on 51 of the 57 subjects, worse on 4. On 62 BIG-bench tasks it averaged 65.1% against 54.4% and did worse on 4 (Hoffmann et al., arXiv 2203.15556, 2022).

The smaller model was also cheaper to serve: a quarter of the memory, 140GB in 16-bit precision against Gopher's 560GB, and about a quarter of the computation per token. What it cost was data, 1.4T tokens of usable text.

### Data Becomes the Limiting Factor

After the paper, new models moved to compute-optimal or overtrained recipes. Meta's LLaMA (February 2023) put 65B parameters on 1.4T tokens, exactly the Chinchilla ratio, and later small models trained far past it. That made good data the scarce input: a compute-optimal 70B model needs 1.4T tokens of quality text, and the supply is finite. Books, scientific papers, code, aggressive filtering, and synthetic data from stronger models became part of the scaling plan (Module 10, Data Preparation).

### Why Chinchilla Optimal Is Not Always Optimal

Chinchilla optimal minimizes training compute for a target loss. A deployed model also pays for every request it serves, and at volume that cost dominates.

**Inference cost at scale:** an illustrative calculation with round numbers. Suppose training a 70B model costs 10 million dollars once and inference costs $0.01 per request. At 1 billion requests inference has cost as much as training, and a service with 100 million daily users making 10 requests each gets there in one day. Over a year inference costs 3.65 billion dollars, 365 times the training bill, so halving inference cost with a smaller model saves about $1.8 billion a year, enough to justify a training budget about 180 times the original $10 million.

**Total cost of ownership:** TCO = Training_cost + Inference_cost x Total_requests. Inference cost grows with the parameter count, the context length, and the number of tokens in the response, so going from 70B to 7B parameters cuts the compute per generated token about tenfold, which quickly recoups extra training.

**When to overtrain a small model:** the deployment scenario sets the strategy, and Chinchilla-optimal is rarely the best choice for systems with high request volumes or edge constraints.

| Scenario | Strategy | Example |
|----------|-----------|--------|
| High volume API | Overtrain small | Llama 3 8B: over 15T tokens |
| Edge deployment | Max overtrain | Phi-3-mini: 3.8B, aggressive training |
| Low volume, quality critical | Chinchilla large | Research models |
| One-off analysis | Undertrain large | Quick experiments |

**LLaMA 2 as the counterexample:** Meta trained both the 7B and the 70B LLaMA 2 models on 2 trillion tokens. The ratio rule assigns 140B tokens to a 7B model, so the 7B model was trained about 14 times past compute-optimal, a ratio of about 285 tokens per parameter. In exchange it runs on a single GPU, with about a tenth of the memory and the computation per token of the 70B model.

**Choosing the strategy:**
1. Estimate the requests the model will serve before it is replaced, typically one to two years of traffic.
2. Find the break-even point, where the extra training cost equals the inference savings: the extra cost divided by the saving per request. Spending an extra 5 million dollars to make a 7B model good enough to replace a 13B one, at a saving of $0.001 per request, breaks even after 5 billion requests, 500 days at 10 million requests a day.
3. If more than about a billion requests are expected, overtrain a smaller model.
4. If quality is critical and volume is low, as in research or specialized tasks, train a Chinchilla-optimal larger model.
5. Account for latency: smaller models respond faster.

## Emergence: Qualitative Leaps During Scaling

### The Phenomenon of Emergent Abilities

Some abilities stay near chance across a range of smaller models and then rise sharply at a larger scale, which the smaller models give no way to extrapolate. Wei et al. called these emergent abilities.

**Multi-step arithmetic:** On a BIG-Bench test of 3-digit addition and subtraction and 2-digit multiplication, GPT-3 stayed near zero until about 13B parameters (2 x 10^22 training FLOPs) and LaMDA until about 68B, after which both jumped well above random (Wei et al., "Emergent Abilities of Large Language Models", TMLR 2022). The threshold belongs to a model family and a benchmark.

**Theory of mind:** understanding what other people know, believe, and intend. Claimed successes on standard belief-attribution tasks did not survive small alterations that preserve the logic of the task (Ullman, arXiv 2302.08399, 2023), so no reliable scale threshold exists.

**Chain-of-thought reasoning:** the ability to reason step by step before answering. In the original chain-of-thought experiments, smaller models produced fluent but illogical chains and gained nothing, and gains appeared around 100B parameters: for PaLM 540B they ranged across five math benchmarks from 1.8 points on ASDiv to 39 on GSM8K, where accuracy rose from 17.9% to 56.9% (Wei et al., NeurIPS 2022). Later models changed the picture: many reason step by step without being asked, and for them an explicit request for a chain of thought had little effect while costing more tokens (Meincke, Mollick, Mollick, and Shapiro, "The Decreasing Value of Chain of Thought in Prompting", arXiv 2506.07142, June 2025).

### Real Jumps or Metric Artifacts

Two explanations compete. One treats emergence as a phase transition: the model improves smoothly until its internal structure reorganizes, the way water turns to ice at a threshold temperature. It would explain abilities that really do appear suddenly, and it remains a hypothesis.

The other says many jumps are made by the metric. Schaeffer, Miranda, and Koyejo ("Are Emergent Abilities of Large Language Models a Mirage?", NeurIPS 2023) showed that many jumps disappear when the metric changes. An exact-match score is a threshold. A model whose accuracy per digit rises smoothly scores 0% on adding two three-digit numbers until it gets every digit right, and then appears to jump. Scored by the share of correct digits, the same models improve smoothly, first on units, then tens, then hundreds.

The practical reading combines the two. Some abilities may change abruptly, many jumps are artifacts of the metric or of task selection, and in either case small models do not reliably predict when a new ability appears. Scaling laws predict loss, not abilities.

### Practical Implications for Emergence

**Use continuous metrics where possible:** partial credit, such as correct digits for arithmetic, or the log-probability of the correct answer, shows progress that exact match hides.

**Do not extrapolate new abilities from small models:** a 1B model's failure on a task says little about a 10B model. A new capability is evaluated at the scale that will be deployed.

**Treat a sharp jump as a question about the metric:** rescore with a continuous metric and see whether the jump survives.

**Test on your own tasks:** many public benchmarks score exact matches, so your use cases with graded metrics show what matters.

### Grokking: Delayed Learning

Grokking is generalization that arrives long after the training loss has bottomed out. Power et al. observed it on small algorithmic datasets such as modular arithmetic: networks fitted the training set early, validation accuracy stayed at chance, and after much longer training it rose toward perfect ("Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets", arXiv 2201.02177, 2022).

Two lessons follow. Training loss is a poor predictor of what a model can do, since a model can fit its data without learning the rule behind it. And held-out task metrics belong in every training run: when loss has converged and a task metric has not, longer training can still help, though the evidence comes from small algorithmic tasks, not from language models at scale.

## Scaling Laws for Downstream Tasks

### Beyond Perplexity: What Matters in Practice

Scaling laws are fitted on next-token loss, or on perplexity, the exponential of that loss, because it is smooth and cheap to compute. A product needs task metrics such as summary quality, translation accuracy, or code that passes its tests, and they scale less predictably.

Plotted against model size on log-log axes, many tasks still give roughly a straight line, a power law as with loss, but the slope differs by task. Simple classification saturates at small sizes, while multi-step reasoning keeps improving slowly at the largest. Some tasks also have a floor, a size below which the model produces well-formed output that is wrong, as small models do with code that compiles and does nothing useful. The size a task needs is therefore measured on that task, with the procedure under Choosing Model Size below.

### When Scaling Does Not Work: Important Limitations

Scale does not fix four kinds of failure.

**Knowledge after the cutoff:** a model knows nothing after its training data ends, whatever its size. Retrieval, retraining, or fine-tuning on new data supplies it.

**Domain knowledge the data lacked:** a model trained on the general web stays weak on medical diagnosis or legal documents at any size until domain data enters training or fine-tuning.

**Exact recall:** a model learns patterns and is not a database. Phone numbers, prices, and identifiers come from a lookup, with the model on top.

**Long chains of reasoning:** olympiad problems and proofs improve slowly with size. Chain-of-thought prompting, self-consistency, search, and test-time compute help more (Module 10, Test-Time Compute).

### Scaling Laws for Fine-Tuning: Different Mathematics

Fine-tuning scales differently from pretraining, and intuition carried over from pretraining misleads.

| Aspect | Pretraining | Fine-tuning |
|--------|-------------|-------------|
| Data requirement | Grows with parameters, about 20 tokens each | Often 100 to 10,000 examples |
| Compute | C ≈ 6ND (enormous) | Orders of magnitude below pretraining |
| Scaling exponent | About 0.3 for parameters and for data in the Chinchilla fits | Task-dependent; fit it on your own data |
| Bottleneck | Compute and data quantity | Data quality |

**What has been measured:** Zhang, Liu, Cherry, and Firat fitted fine-tuning results for bilingual models of 1B to 16B parameters, on translation and summarization, to a power-based multiplicative joint scaling law between fine-tuning data size and each other factor, such as model size or pretraining data ("When Scaling Meets LLM Finetuning", ICLR 2024, arXiv 2402.17193). Fine-tuning gained more from a larger model than from more pretraining data, and the best fine-tuning method depended on the task and the amount of data.

**Returns diminish quickly:** in pretraining more data almost always helps, while in fine-tuning each added example buys less, and where the gains become small is a property of the task. An illustrative curve for a classification task: 100 examples yield 60% accuracy, 1,000 yield 80%, 10,000 yield 90%, and 100,000 yield 92%, so the last tenfold increase buys 2 points.

**Base model size and fine-tuning data multiply:** in the joint law above, the two factors scale the remaining loss together, so neither can be judged alone. Whether a large model with 1,000 examples beats a small one with 100,000 on your task is a comparison to run, and for simple tasks such as sentiment classification or named entity recognition even small models saturate early.

**LoRA and other PEFT methods:** the published comparisons disagree, so measure. Biderman et al. found that, in standard low-rank settings, LoRA substantially underperformed full fine-tuning on code and math while forgetting less of the base model's other skills ("LoRA Learns Less and Forgets Less", TMLR 2024, arXiv 2405.09673). Zhang et al. found that adding more PEFT parameters was generally ineffective. Compare a LoRA run with a full fine-tune on your own evaluation set before settling on a configuration (Module 10, Techniques and Evaluation).

**When to use fine-tuning vs prompting:** with fewer than about 100 labeled examples, few-shot prompting usually does better, because fine-tuning overfits. From hundreds to thousands of examples, a low-rank adapter has enough data to adapt. Above about 10,000, full fine-tuning becomes worth its cost, or QLoRA when memory is short, which trains low-rank adapters on a frozen 4-bit base (Dettmers et al., arXiv 2305.14314). These thresholds are planning defaults to confirm on the task.

**Fine-tuning adds new knowledge slowly:** Gekhman et al. found that fine-tuning examples carrying facts new to the model were learned much more slowly than examples consistent with what it already knew, and that once learned they increased its tendency to hallucinate ("Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?", EMNLP 2024, arXiv 2405.05904). Fine-tuning mostly helps a model use what it learned in pretraining, so a domain the base model barely saw, such as specialized medical terminology, calls for a base model trained on that domain or for retrieval.

## Practical Implications for Architectural Decisions

### Choosing Model Size: A Step-by-Step Approach

**For training a new foundation model from scratch,** which large companies and research organizations do:

1. Fix the compute budget C in FLOPs or in dollars, for example 1,000 A100 GPUs for two months.
2. Compute the optimal parameter count. With C = 6ND and D = 20N, N_opt is about the square root of C divided by 120, and D_opt is about 20 times N_opt.
3. Check that D_opt tokens of quality data exist.
4. If they do not, reduce N and train longer on the data available. That is overtraining relative to Chinchilla optimal, and it beats an undertrained large model.

**For selecting an existing pre-trained model,** the more common case:

1. Prepare a test set for the task with a metric that matters to it. Public benchmarks may not track your task.
2. Run three to five models of one family that span sizes, for example 1B, 7B, 13B, and 70B, with identical prompts and settings.
3. Plot log model size against the metric. If the points fall near a straight line, extrapolate, but not beyond about 10 times the largest size tested, and expect saturation. If 7B gives 60% and 13B gives 70%, a straight line in log model size predicts about 97% at 70B, which a bounded metric rarely reaches. Plan for a smaller gain, for example 80-85%, and confirm it by testing the 70B model.
4. Weigh the gain against inference cost. A 70B model costs about 10 times as much per token as a 7B model, and whether 20 to 25 more points are worth that depends on the use case.

### Trade-off: Train-Time vs Inference-Time Compute

Overtraining moves compute into training to make every request cheaper. Test-time compute moves it the other way: the model spends more computation on a request, by reasoning longer, sampling several answers, or searching, and quality becomes a function of four variables, Quality = f(N, D, C_train, C_inference). OpenAI's o1 made reasoning at inference a product in September 2024, and the major providers followed with per-request controls, a token budget or an effort level depending on the provider and the model generation (Module 01, Generation Parameters). Module 10, Test-Time Compute covers the providers' controls, the mechanisms, distillation into small models, and how GRPO trained DeepSeek-R1 to reason.

Total compute becomes C_train, spent once, plus C_inference multiplied by the number of requests, and C_inference is chosen per request. Translating one word needs no deliberation, and a proof may justify a hundred times the default.

| Strategy | C_train | C_inference | Use Case | Example |
|-----------|---------|-------------|----------|--------|
| Traditional LLM | High | Fixed (low) | General tasks | A standard chat model |
| Reasoning model | Medium | Variable (high) | Reasoning tasks | A model with a thinking mode |
| Small + TTC | Low | Very high | Quality-critical | A small distilled reasoning model |
| Large + minimal | Very high | Low | Latency-critical | Large model, instant responses |

**When test-time compute beats a larger model:** it pays when request volume is moderate, difficulty varies so that compute can follow it, quality matters more than latency, and the user can wait. In 2025, o4-mini outscored GPT-4o on math and coding benchmarks at a lower per-token price, and DeepSeek's R1-distilled 7B model outscored GPT-4o on AIME 2024 and MATH-500 (DeepSeek-AI, arXiv 2501.12948, 2025), results on math and code that do not transfer as a general size ratio.

**Sampling has its own curve:** self-consistency samples several reasoning paths and takes the most frequent answer. Wang et al. (ICLR 2023) sampled 40 paths and reported gains over a single greedy chain of thought from 3.9 points on ARC-Challenge to 17.9 on GSM8K across five benchmarks. Gains flatten as samples grow while cost grows linearly, so a 13B model with ten samples sometimes beats a 70B model with one, a comparison to run on the task.

**Architecture follows:** a router that sends simple requests to a fast path and hard ones to extended reasoning saves in proportion to the share of simple requests and the cost gap between the paths, and Module 01, LLM Providers and APIs works the arithmetic. Thinking tokens make the cost of a request variable, so a cost model needs the distribution of task difficulty instead of an average request, and evaluation adds quality per dollar and the latency-quality frontier to quality itself.

### When to Increase Model vs Data vs Compute: Decision Matrix

Teams with constrained resources decide where to invest next: a larger model, more training data, or more compute.

| Situation | Recommendation | Rationale |
|----------|--------------|-------------|
| Abundant data, limited compute | Small model, overtrain | Maximize data usage, compensate for size |
| Abundant compute, limited data | Large model, undertrain | Large model uses limited data more efficiently |
| Balanced resources | Chinchilla-optimal | Optimal use of both resources |
| Inference-critical (high volume) | Overtrain small model | Inference savings outweigh training cost |
| Quality-critical (low volume) | Chinchilla-optimal large model | Maximum quality matters more than inference efficiency |

## Key Takeaways

**Loss follows power laws in parameters, data, and compute.** The fits held over the whole range measured, so a few small runs on your own setup predict the loss of a much larger model. Each doubling removes the same fraction of the remaining reducible loss, down to an irreducible floor.

**Compute-optimal training uses about 20 tokens per parameter.** Chinchilla showed that GPT-3 and Gopher were undertrained: a model a quarter of Gopher's size, given more tokens on the same compute, beat it on 51 of 57 MMLU subjects.

**Serving volume moves the optimum toward small, overtrained models.** At billions of requests inference dominates total cost, which is why LLaMA 2 7B was trained about 14 times past the compute-optimal token count.

**Data becomes the constraint.** A compute-optimal 70B model needs 1.4 trillion tokens of quality text, so filtering and synthetic data are part of the scaling plan.

**Many emergent jumps are made by the metric.** Exact match turns smooth gains into jumps, and partial credit shows the curve. Small models still do not predict when a new ability appears, so test at the target scale.

**Training loss does not show what a model can do.** Grokking showed generalization arriving long after the loss converged, so track held-out task metrics.

**Task metrics scale less predictably than loss.** Measure three to five sizes on your own test set, extrapolate no more than about tenfold, and expect saturation.

**Scale does not supply missing knowledge.** Facts after the cutoff, domains absent from training, and exact recall need retrieval, fine-tuning, or tools.

**Fine-tuning saturates quickly and adds facts slowly.** Model size and fine-tuning data act jointly, each added example buys less, and facts new to the base model are learned slowly and raise hallucination. Whether LoRA matches a full fine-tune is a measurement on your data.

**Test-time compute is a per-request scaling axis.** Reasoning longer or sampling more can let a smaller model beat a larger one on hard tasks, so route requests by difficulty and price the variable thinking tokens.
