# Scaling Laws: The Science of Model Scaling

## When Bigger Really Is Better

In 2020, OpenAI researchers published a paper that changed the industry. They discovered that language model performance follows remarkably predictable mathematical laws: increasing the number of parameters, data, and compute leads to quality improvements along strict power-law relationships.

This discovery transformed LLM development from an empirical art into an engineering discipline. Previously, researchers relied on intuition and experimentation: "let's try a model twice as large and see what happens." Now it became possible to compute optimal configurations, predict results before training begins, and make informed decisions about allocating budgets in the millions of dollars.

Imagine you are planning to train a model with a budget of 10 million dollars. Before scaling laws, you would have proceeded by trial and error. Now you can mathematically compute: how many parameters the model should have, how many tokens it needs to be trained on, and what quality you will get in the end, all within a few percent accuracy.

Understanding scaling laws goes far beyond academic interest. For an AI architect, these laws determine:
- How much it costs to train a model of the required quality (training compute is about 6 x N x D floating-point operations for N parameters and D tokens, and the price of that compute falls quickly, so price it from current GPU rates)
- What model size is optimal for a given budget (with 1 million dollars, it is better to train a 7B parameter model for longer than a 70B model briefly)
- When it makes sense to increase data versus parameters (for most tasks, a balanced ratio of 20:1 tokens to parameters)
- What qualitative leaps to expect during scaling (in the original experiments, prompting for a chain of thought began to help at about 100B parameters)

---

## Original OpenAI Scaling Laws

### Mathematical Formulation

The original scaling laws (Kaplan et al., 2020) established power-law relationships between loss and three factors. A power-law relationship means that improvement follows the formula L = (constant / size) raised to the power alpha. This is fundamentally different from a linear or exponential relationship and has important practical implications.

**Loss as a function of parameters:** model quality improves proportionally to the number of parameters N raised to the power alpha. The formula is L(N) = (N_c / N)^α_N, where N_c and α_N are empirically determined constants. Kaplan et al. fitted the parameter exponent at about 0.076 for non-embedding parameters, so doubling the parameter count, from 7B to 14B for example, lowers loss by about 5%, and every further doubling lowers it by the same proportion.

**Loss as a function of data:** analogous to parameters, quality depends on the number of training tokens D. The formula L(D) = (D_c / D)^α_D shows that doubling data from 500B to 1T tokens yields approximately the same improvement as doubling parameters.

**Loss as a function of compute:** total compute C (measured in FLOPs, a count of floating-point operations) also follows a power-law relationship L(C) = (C_c / C)^α_C. This is the key formula for planning: if you have a specific GPU budget, it allows you to predict the final quality.

**Combined law:** all three factors combine into a single formula that accounts for the interaction of parameters and data. This enables optimization of resource allocation: for example, deciding whether it is better to train a 13B model on 1T tokens or a 7B model on 2T tokens given the same compute budget.

### Key Empirical Findings

**Smoothness of scaling:** The most surprising finding is that the relationship remains strictly power-law across many orders of magnitude. A model with 1 million parameters, 100 million, and 100 billion parameters: all follow the same curve. This means extrapolability: you can train a small model, plot the graph, and predict the quality of a model 1000 times larger.

**Parameter priority:** With a fixed compute budget, the original laws recommended using larger models with fewer data. This led to the creation of "wide" models like GPT-3 (175B parameters on 300B tokens). It later turned out this was a mistake, more on this in the Chinchilla section.

**Diminishing returns:** Each doubling removes the same fraction of the remaining reducible loss, so the absolute gain per doubling shrinks as the model grows. Later fits add an irreducible term: Hoffmann et al. put the floor at about 1.69 nats on their data (Chinchilla, 2022), and no amount of scale removes that remainder. It is impossible to achieve perfect quality simply by increasing size.

**Universality:** The laws work across different architectures (Transformer, LSTM, even CNN for language), different languages (English, Chinese, code), and different tasks (generation, classification). This speaks to the fundamentality of the phenomenon, scaling laws reflect something deep about the nature of learning, not the specifics of a particular architecture.

### Practical Implications of the Original Laws

Based on these laws, OpenAI recommended a specific scaling strategy: with a 10x increase in compute, increase parameters approximately 5x and data only 2x. Large models were recommended to be trained for fewer epochs, using early stopping when loss stops improving. Priority was given to model size over data volume.

This strategy led to the creation of GPT-3 (175B parameters on 300B tokens) and defined the industry's architectural decisions for several years. The largest models that followed kept this pattern: Gopher (280B), Megatron-Turing NLG (530B), and PaLM (540B), the last published in April 2022, a week after the Chinchilla paper. All of them were "wide" but relatively "undertrained" by modern standards.

However, everything changed in 2022.

---

## Chinchilla: Rethinking Optimal Scaling

### The 2022 Revolution

In March 2022, DeepMind published the paper "Training Compute-Optimal Large Language Models," known as the "Chinchilla paper." Their conclusions differed radically from OpenAI's recommendations and literally turned the industry upside down within months.

**Key insight:** Most existing models were severely undertrained. GPT-3, Gopher, Megatron-Turing NLG: all these giants with hundreds of billions of parameters were trained for too little time. With optimal distribution of compute between parameters and data, training needed to go longer: tens of times longer than was previously practiced.

This was a shocking discovery. The industry had spent hundreds of millions of dollars training enormous models that were suboptimal. It turned out that better results could be achieved with a model 4 times smaller, simply by training it properly.

### Chinchilla Scaling Law: New Mathematics

The new formulation of the optimal ratio reveals symmetry: the optimal number of parameters N and tokens D scale equally with compute C, both proportional to the square root of C. Mathematically, N_opt is proportional to C^0.5, and D_opt is also proportional to C^0.5.

This differs drastically from the original OpenAI scaling laws, which recommended N proportional to C^0.73 and D proportional to C^0.27. The difference is enormous: with a 100x increase in compute, OpenAI's exponents called for increasing parameters about 29x and data about 3.5x, while Chinchilla recommended parameters 10x and data 10x.

**Chinchilla rule of thumb:** For compute-optimal training, the number of tokens should approximately equal 20 multiplied by the number of parameters. This simple rule is easy to remember and apply: a 7B parameter model should be trained on 140B tokens, a 70B model on 1.4T tokens.

### Comparing Approaches: The Numbers Speak for Themselves

The table below contrasts pre-Chinchilla and post-Chinchilla models by their data-to-parameter ratio (D/N). Models with a ratio near 1-2x were catastrophically undertrained by modern standards, while a ratio of 20x represents the Chinchilla compute-optimal point. Values above 20x indicate deliberate overtraining for inference efficiency.

| Model | Parameters | Training Tokens | Ratio D/N | Status |
|--------|-----------|-----------------|-----------|--------|
| GPT-3 | 175B | 300B | 1.7x | Undertrained |
| Gopher | 280B | 300B | 1.1x | Undertrained |
| Chinchilla | 70B | 1.4T | 20x | Compute-optimal |
| LLaMA | 65B | 1.4T | 21x | Compute-optimal |
| LLaMA 2 | 70B | 2T | 29x | Over-optimal |

Note: GPT-3 with 175 billion parameters was trained on only 300 billion tokens, a ratio of just 1.7. By Chinchilla standards, it should have been trained on 3.5 trillion tokens: almost 12 times more! Gopher is even worse: 280B parameters on 300B tokens. This is catastrophic undertraining.

### Proof Through Experiment: The Triumph of Chinchilla

DeepMind tested the prediction directly. Chinchilla (70B parameters, 1.4T tokens) used the same compute budget as Gopher (280B parameters, 300B tokens) and outperformed it on nearly every evaluated task, by wide margins. On MMLU it averaged 67.6% against Gopher's 60.0% and did better on 51 of the 57 subjects, worse on 4. On 62 BIG-bench tasks it averaged 65.1% against 54.4% and did worse on 4 (Hoffmann et al., arXiv 2203.15556, 2022).

This led to four conclusions:
- **4x fewer parameters to store**: instead of 560GB (Gopher in FP16), only 140GB (Chinchilla)
- **4x faster inference**: proportionally fewer computations per token
- **Better quality**: despite the smaller size
- **Same training cost**: the same compute budget

This is an ideal trade-off: better on nearly every task. The only "downside" is the need for more data, but there are trillions of tokens of data available on the internet.

### Practical Consequences: How the Industry Changed

**Industry reassessment:** After the Chinchilla publication in March 2022, all new models began following a compute-optimal or even overtrained approach. LLaMA from Meta (February 2023): 65B on 1.4T tokens, exactly Chinchilla-optimal. Mistral 7B: overtrained for maximum inference efficiency. Phi models from Microsoft: aggressively overtrained small models.

**Inference vs Training trade-off:** The industry realized that a model can be deliberately overtrained (trained on more tokens than is optimal for training) to produce a smaller model for cheap inference. This makes sense for high-load APIs: overpay once on training, but save millions on inference every day.

**Data becomes the limiting factor:** With compute-optimal training, high-quality data is often insufficient. A 70B model requires 1.4T tokens of quality text. The internet is large, but not infinite. This triggered a race for quality data: books, scientific papers, code, synthetic data from stronger models. Techniques emerged for data filtering, data augmentation, and constitutional AI for generating quality data.

### Why Chinchilla Optimal Is Not Always Optimal

Chinchilla optimal minimizes training cost for a fixed quality level. This is an important metric, but in real production it is not the only one and often not even the primary one.

**Inference cost dominates at scale:** An illustrative calculation with round numbers: suppose training a 70B model costs 10 million dollars, a one-time expense, and inference costs $0.01 per request.

The break-even point occurs at 1 billion requests: 10 million dollars divided by $0.01 per request. A service with 100 million daily users making 10 requests each reaches that in one day, after which inference cost exceeds training cost.

Over a year of operation, inference will cost 3.65 billion dollars, while training was only 10 million, meaning inference is 365 times more expensive. In this scenario, a 50% reduction in inference cost (through a smaller model) saves about $1.8 billion a year, enough to justify a training budget about 180 times the original $10 million.

**Total Cost of Ownership formula:** The total cost of ownership for a model is TCO = Training_cost + Inference_cost x Total_requests. Inference cost is proportional to the number of parameters, context length, and number of tokens in the response. If you expect billions of requests, reducing the model from 70B to 7B cuts the compute per generated token by roughly 10 times, which quickly recoups additional training cost.

**When to overtrain a small model:**

The optimal training strategy depends on the deployment scenario. The table below maps four common situations to their recommended approach. Chinchilla-optimal is rarely the best choice for production systems with high request volumes or edge constraints.

| Scenario | Strategy | Example |
|----------|-----------|--------|
| High volume API | Overtrain small | Llama 3 8B: over 15T tokens |
| Edge deployment | Max overtrain | Phi-3-mini: 3.8B, aggressive training |
| Low volume, quality critical | Chinchilla large | Research models |
| One-off analysis | Undertrain large | Quick experiments |

**LLaMA 2 as an anti-Chinchilla example:** Meta deliberately chose an overtraining strategy for LLaMA 2. The 7B model was trained on 2 trillion tokens, a 285x excess over the parameter count. The 70B model on the same 2T tokens, a 28x excess.

By Chinchilla optimal, the 7B model should be trained on 140B tokens, and the 70B on 1.4T tokens. Reality: both models were trained equally long on 2T tokens. The 7B model is "overtrained" 14x relative to optimal.

Why? Because LLaMA 2 7B runs 10 times faster than 70B, requires 10 times less memory, and can run on a single GPU instead of multiple. For production deployment, this is critical. The additional training cost (14x overtraining) pays for itself within weeks of service operation.

**Practical recommendations for choosing a strategy:**
1. Calculate expected total requests over the model's lifetime (typically 1-2 years before retraining)
2. Compute the break-even point where training cost equals inference savings
3. If more than a billion requests are expected, overtrain a smaller model
4. If quality is critical and volume is low (research, specialized tasks), use a Chinchilla-optimal large model
5. Account for latency requirements: smaller models respond faster

---

## Emergence: Qualitative Leaps During Scaling

### The Phenomenon of Emergent Abilities

At a certain scale, models suddenly acquire abilities that cannot be extrapolated from smaller models. This is called emergence, the appearance of new qualities from quantitative growth.

Imagine: you train a 1B parameter model and it cannot solve simple arithmetic problems. You train 3B: still no. 7B: no. Then you train 10B and suddenly it starts adding multi-digit numbers with 70% accuracy. This is not a smooth improvement from 0% to 70%. It is a jump. The 9B model cannot do it, the 10B model can.

**Examples of emergent abilities:**

**Multi-step arithmetic:** On a BIG-Bench test of 3-digit addition and subtraction and 2-digit multiplication, GPT-3 stayed near zero until about 13B parameters (2 x 10^22 training FLOPs) and LaMDA until about 68B, after which both jumped well above random (Wei et al., "Emergent Abilities of Large Language Models", TMLR 2022). The threshold belongs to a model family and a benchmark. The ability requires retaining intermediate results in the model's "working memory."

**Word manipulation:** Anagrams, rhymes, counting letters in a word: these abilities appear at different scales. Models learn to generate meaningful text long before they begin to understand its structure at the character level.

**Theory of mind:** Understanding the mental states of other people: what they know, what they think, what their intentions are. This is a high-level ability requiring modeling of other agents' internal states. Claimed successes on standard belief-attribution tasks did not survive small alterations that preserve the logic of the task (Ullman, arXiv 2302.08399, 2023), so no reliable scale threshold exists.

**Chain-of-thought reasoning:** The ability to reason step-by-step, where the model "thinks aloud" before answering. In the original chain-of-thought experiments, smaller models produced fluent but illogical chains and gained nothing, and gains appeared around 100B parameters: PaLM 540B rose from 17.9% to 56.9% on GSM8K, while the gain on ASDiv was 1.8 points (Wei et al., NeurIPS 2022). Later models changed the picture: many reason step by step without being asked, and for them an explicit request for a chain of thought had little effect while costing more tokens (Meincke, Mollick, Mollick, and Shapiro, "The Decreasing Value of Chain of Thought in Prompting", arXiv 2506.07142, June 2025).

### The Mechanism of Emergence: The Great Debate

The question of the nature of emergence is one of the most hotly debated in modern ML. On one hand, it looks like magic: the model suddenly "realizes" new concepts. On the other hand, it may be an illusion created by our measurement metrics.

**Phase transition hypothesis:**
Some researchers suggest that emergence is a genuine phase transition, analogous to physical phenomena. Water cools smoothly from 10°C to 1°C, but at 0°C a qualitative jump occurs: it turns into ice. Perhaps something analogous happens in neural networks: the model improves smoothly up to a certain threshold, after which the internal structure reorganizes and new abilities appear.

This hypothesis is tempting because it explains why some abilities genuinely appear suddenly. It also has analogies with percolation theory in physics: when enough nodes in a network become connected, the system suddenly acquires the ability to transmit a signal from one end to the other.

**Alternative hypothesis: metric artifact (2023):**
A team of researchers from Stanford and Google in 2023 published a provocative paper "Are Emergent Abilities of Large Language Models a Mirage?" They showed that many "jumps" disappear when the measurement metric is changed.

The key idea: if you measure performance with a binary metric (correct/incorrect, 0 or 1), you create an artificial threshold. The model's actual ability may grow smoothly from 0.1 to 0.9, but until it exceeds 0.5 (or another threshold for a "correct" answer), you see 0% accuracy. Then suddenly: boom, 80% accuracy. A jump!

But if you measure with a continuous metric (e.g., log-probability of the correct answer, or partial correctness), the same process looks like a smooth curve. No jump.

Example: the task "add two three-digit numbers." If an answer is counted as correct only with an exact match (374 + 892 = 1266), small models give 0%, because they err in at least one digit. But if you count partial correctness (how many digits are correct), you see smooth improvement: the model first learns to add units correctly, then tens, then hundreds. This is a gradual process, not a jump.

**Community consensus (2024-2025):**
The debate continues, but a practical consensus is forming:
- Some abilities do appear abruptly. These are real phase transitions
- Many "jumps" are artifacts of measurement, metric choices, and task selection
- Practically important: one cannot reliably extrapolate small model quality to large models for new abilities
- Testing at the target scale is necessary rather than relying on scaling laws for new task types

### Practical Implications for Emergence

**What this means for development:**

**Use continuous metrics where possible:** Instead of binary "correct/incorrect," use metrics that show degree of correctness. For example, for arithmetic: count how many digits are correct, not just the entire answer. For text generation: use BLEU, ROUGE, perplexity, not just exact match. This allows you to see real progress and avoid the illusion of emergence.

**Do not rely on extrapolation from small models:** If a 1B model cannot solve a task, this does not mean that 10B will also fail. Scaling laws predict overall quality (perplexity), but not the appearance of new abilities. Evaluating new capabilities requires testing at the actual scale.

**Test on real tasks, not just benchmarks:** Many standard benchmarks use binary metrics and may create the illusion of emergence. Test on your actual use cases with relevant metrics.

**"Emergence" may indicate a problem with the metric:** If you observe a sharp jump in performance during scaling, ask the question: is this a real new ability or a measurement artifact? Try different metrics and see whether the jump persists.

### Grokking: Delayed Learning

A separate mysterious phenomenon is grokking: an ability appears later than when training loss reaches its minimum. The model may "memorize" the training data (loss drops to zero) but not generalize (test accuracy remains low). Then, after hundreds or thousands of additional training epochs, test accuracy suddenly surges.

The typical grokking pattern: training loss drops quickly in the first epochs and reaches near zero. Test accuracy remains at the level of random guessing. Many more epochs pass without visible progress. And suddenly, for example at epoch 3000, test accuracy begins to rise and reaches 90%+ within a few epochs.

This contradicts the usual intuition: it would seem the model has already converged, loss is not improving, so why continue training? But grokking shows that processes of "restructuring" in a positive sense continue inside the model, the model transitions from memorization to understanding patterns.

**Grokking reveals critically important things:**

**Training loss is a poor predictor of real abilities:** Low training loss does not guarantee generalization. The model can perfectly memorize data but not understand the rule. This is especially important for synthetic tasks (algorithms, mathematics) and structured reasoning.

**Validation on downstream tasks is essential:** Do not rely solely on training/validation loss. Regularly test the model on the real tasks you care about. Grokking may mean that the ability will appear. You just need to train longer.

**Sometimes it is worth training longer than loss suggests:** If loss has converged but performance on downstream tasks is unsatisfactory, try continuing training. Grokking may occur. This is especially relevant for tasks requiring reasoning.

---

## Scaling Laws for Downstream Tasks

### Beyond Perplexity: What Matters in Practice

Perplexity (cross-entropy loss on the next token) is a convenient metric for scaling laws because it is smooth, continuous, and easy to compute. But in practice, we care about specific tasks: summarization, translation, code, question answering. How does scaling affect them?

The good news: scaling laws work for downstream tasks too. The bad news: they work differently for different tasks, and extrapolation is harder.

**Key observations:**

**Linear relationship in log-log scale is preserved:** If you plot "model size" (on the X-axis in logarithmic scale) against "task quality" (on the Y-axis in logarithmic scale), you get an approximately straight line. This indicates a power-law relationship, just as with perplexity.

**Different exponents for different tasks:** Some tasks scale aggressively (doubling the model improves quality), others slowly. For example, simple sentiment classification scales well: a 7B model is already close to the maximum. Complex reasoning scales slowly: even 70B models are far from ideal.

**Task-specific thresholds:** For some tasks, there is a minimum size below which the model cannot cope at all. For example, reasonable-quality code generation requires a minimum of 3-7B parameters. Smaller models generate syntactically valid but logically meaningless code.

### Practical Framework for Evaluating Scaling on Your Task

If you plan to use an LLM for a specific task and want to understand what model size is needed, follow this process:

**Step 1:** Prepare a test set for your task with a relevant metric. Do not rely on public benchmarks: they may not correlate with your tasks.

**Step 2:** Test 3-5 models of different sizes. It is important to cover several orders of magnitude: for example, 1B, 7B, 13B, 70B. You can use public models (LLaMA, Mistral) to avoid training your own.

**Step 3:** Evaluate each model on your metric. Use identical prompts and conditions for all models.

**Step 4:** Plot a log-log graph: log(model size) on the X-axis, log(quality metric) on the Y-axis. If you see an approximately straight line, extrapolation is possible.

**Step 5:** Extrapolate to the target quality and compute the required model size. Account for margin of error: extrapolation beyond 10x is risky.

### When Scaling Does Not Work: Important Limitations

Scaling is a powerful tool, but not a universal one. There are tasks and situations where simply increasing the model is ineffective or useless.

**Factual knowledge cut-off:** The model cannot know facts after its training date, regardless of size. If training ended in January 2024, the model does not know events of February 2024, even if it has a trillion parameters. Solution: RAG (retrieval-augmented generation), regular retraining, or fine-tuning on new data.

**Specific domain knowledge:** Without domain-specific data, size will not help. A model trained on the general internet performs poorly on medical diagnoses or legal documents, regardless of size. Specialized data during training or fine-tuning is required.

**Exact retrieval:** Exact information retrieval (e.g., "what is company X's phone number?") scales poorly. Models learn patterns but are not perfect databases. For exact retrieval, use actual databases or search + LLM.

**Complex multi-step reasoning:** Improvement is slow with scaling. Tasks like "solve a math olympiad problem" or "write a proof of a theorem" require dozens of reasoning steps. Scaling helps but is insufficient. Special techniques are needed: chain-of-thought prompting, tree-of-thoughts, self-consistency, or test-time compute scaling.

### Scaling Laws for Fine-Tuning: Different Mathematics

Fine-tuning has radically different scaling laws from pretraining. Understanding this is critically important because intuition from pretraining can be misleading.

**Key differences from pretraining:**

Fine-tuning operates under fundamentally different scaling dynamics than pretraining. The table below highlights the critical contrasts: fine-tuning requires orders of magnitude less data and compute, saturates much faster, and is bottlenecked by data quality rather than quantity.

| Aspect | Pretraining | Fine-tuning |
|--------|-------------|-------------|
| Data requirement | D ∝ N (proportional to parameters) | D << N (100-10K examples sufficient) |
| Compute | C ≈ 6ND (enormous) | Orders of magnitude below pretraining |
| Scaling exponent | About 0.3 for parameters and for data in the Chinchilla fits | Task-dependent; fit it on your own data |
| Bottleneck | Compute/Data quantity | Data quality |

**What has been measured:** Zhang, Liu, Cherry, and Firat fitted fine-tuning results for bilingual models of 1B to 16B parameters, on translation and summarization, to a power-based multiplicative joint scaling law between fine-tuning data size and each other factor, such as model size or pretraining data ("When Scaling Meets LLM Finetuning", ICLR 2024, arXiv 2402.17193). Fine-tuning gained more from a larger model than from more pretraining data, and the best fine-tuning method depended on the task and the amount of data.

The practical difference from pretraining is where returns flatten. In pretraining, more data is almost always better. In fine-tuning, each added example buys less, and the point where gains become minimal is a property of the task that you measure.

**Practical observations and numbers:**

**Returns diminish quickly:** An illustrative curve for a classification task: 100 examples yield 60% accuracy, 1000 examples 80%, 10000 examples 90%, 100000 examples 92%. In such a curve, going from 10K to 100K (a 10x increase in data) yields 2 points. Where your task saturates is a measurement on your data.

**Base model size and fine-tuning data multiply:** in the joint law above, the two factors scale the remaining loss together, so neither can be judged alone. Whether a large model with 1,000 examples beats a small one with 100,000 on your task is a comparison to run, and for simple tasks such as sentiment classification or named entity recognition even small models saturate early.

**LoRA and other PEFT methods:** the published comparisons disagree, so measure. Biderman et al. found that, in standard low-rank settings, LoRA substantially underperformed full fine-tuning on code and math while forgetting less of the base model's other skills ("LoRA Learns Less and Forgets Less", TMLR 2024, arXiv 2405.09673). Zhang et al. found that adding more PEFT parameters was generally ineffective. Compare a LoRA run with a full fine-tune on your own evaluation set before settling on a rank.

**When to use fine-tuning vs prompting:**

The choice between prompting and fine-tuning depends primarily on how much labeled data is available. The table below provides practical guidance for selecting the right approach and LoRA rank at each data scale, from a handful of examples to large curated datasets.

| Fine-tuning Data | Best Approach | Rationale |
|--------------------|---------------|-------------|
| <100 examples | Few-shot prompting | Fine-tuning will overfit, prompting is more effective |
| 100-1K | LoRA rank 8-16 | Sufficient data for adaptation, low rank is adequate |
| 1K-10K | LoRA rank 32-64 | Can learn complex patterns, higher rank is beneficial |
| >10K | Full fine-tuning, or QLoRA when memory is short | Full fine-tuning updates all parameters; QLoRA trains low-rank adapters on a frozen 4-bit base (Dettmers et al., arXiv 2305.14314) |

**Fine-tuning adds new knowledge slowly:** Gekhman et al. found that fine-tuning examples carrying facts new to the model were learned much more slowly than examples consistent with what it already knew, and that once learned they increased its tendency to hallucinate ("Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?", EMNLP 2024, arXiv 2405.05904). Fine-tuning mostly helps a model use what it learned in pretraining, so a domain the base model barely saw, such as specialized medical terminology, calls for a base model trained on that domain or for retrieval.

---

## Practical Implications for Architectural Decisions

### Choosing Model Size: A Step-by-Step Approach

**For training a new foundation model from scratch:**

If you plan to train your own model (typically done by large companies or research organizations), follow this process:

**Step 1:** Determine your compute budget C in FLOPs or in dollars. For example, you have 1000 A100 GPUs for 2 months, or a budget of 5 million dollars.

**Step 2:** Compute the optimal number of parameters N_opt using the Chinchilla formula. Simplified: with C = 6ND and D = 20N, N_opt approximately equals the square root of (C divided by 120). This yields a balanced distribution between model size and training volume.

**Step 3:** Compute the optimal number of tokens D_opt. Formula: D_opt = C divided by (6 multiplied by N_opt). Or more simply: D_opt is approximately 20 multiplied by N_opt per the Chinchilla rule.

**Step 4:** Verify data availability. Do you have D_opt tokens of quality data? If not, you have two options: collect more data or adjust the plan.

**Step 5:** If quality data is less than D_opt, reduce N (model size) and train longer on the available data. This will be overtraining relative to Chinchilla optimal, but better than an undertrained large model.

**For selecting an existing pre-trained model:**

The more common scenario is selecting from existing models for your use case.

**Step 1:** Define the target quality on your task. What is acceptable quality? What metric matters?

**Step 2:** Evaluate several model sizes on your task: for example, 7B, 13B, 70B. Use publicly available models.

**Step 3:** Build a scaling curve and extrapolate if needed, and expect saturation. If 7B gives 60% and 13B gives 70%, a straight line in log model size predicts about 97% at 70B, which a bounded metric rarely reaches. Plan for a smaller gain, for example 80-85%, and confirm it by testing the 70B model.

**Step 4:** Factor in inference cost. A 70B model is 10 times slower and more expensive than 7B. Are the additional 20 to 25 points over 7B worth a 10x increase in cost? That depends on your use case.

### Trade-off: Train-Time vs Inference-Time Compute

One of the most important strategic choices in ML is how to balance training costs against inference costs.

**Overtraining strategy for inference-critical cases:**

If inference cost is critical (high-load API, edge deployment), it makes sense to deliberately overtrain a smaller model. Example: LLaMA 2 7B was trained on 2 trillion tokens, a 285x excess over parameters. By Chinchilla optimal, this is excessive for training. But the result: a 7B model with quality close to a 13B model, but inference 2 times faster.

The economics are straightforward: additional training costs more (14x overtraining means approximately 14x more GPU-hours). But you get a smaller model that runs faster on every inference call. With billions of requests, savings on inference outweigh additional training cost.

**Break-even calculation formula:** Inference cost is proportional to N (number of parameters) multiplied by requests_per_day. Training cost is a fixed one-time cost. The break-even point (when additional training pays off) approximately equals Training_cost divided by ((N_large minus N_small) multiplied by cost_per_request) divided by daily_requests.

Example: you additionally spent 5 million dollars on overtraining 7B instead of using 13B. The difference in inference cost: $0.001 per request. At 10 million requests per day, the savings are $10,000 per day. Break-even in 500 days. Beyond that: pure profit.

### When to Increase Model vs Data vs Compute: Decision Matrix

In practice, teams face constrained resources and must decide where to invest next: a larger model, more training data, or more compute. The table below provides a decision matrix for the most common resource profiles, showing the recommended strategy and the reasoning behind it.

| Situation | Recommendation | Rationale |
|----------|--------------|-------------|
| Abundant data, limited compute | Small model, overtrain | Maximize data usage, compensate for size |
| Abundant compute, limited data | Large model, undertrain | Large model uses limited data more efficiently |
| Balanced resources | Chinchilla-optimal | Optimal use of both resources |
| Inference-critical (high volume) | Overtrain small model | Inference savings outweigh training cost |
| Quality-critical (low volume) | Chinchilla-optimal large model | Maximum quality matters more than inference efficiency |

---

## Scaling Laws 2.0: Modern Developments

### Test-Time Compute Scaling: An Established Paradigm

Test-time compute (TTC) emerged in 2024 with OpenAI o1 and is now an established scaling dimension, adopted by all major providers. Every frontier lab offers reasoning models that trade inference compute for quality.

**Traditional scaling:** Model quality was determined by three factors, number of parameters N, data volume D, and compute during training C_train. Formula: Quality = f(N, D, C_train). Inference was simply applying the model, with no additional "thinking."

**Test-time scaling:** Quality now also depends on compute during inference C_inference. Formula: Quality = f(N, D, C_train, C_inference). The model can "think longer" on complex tasks, generating intermediate reasoning, testing hypotheses, correcting errors. By 2025 it was the default approach for complex tasks.

**How the major providers introduced it (2024-2025):**
- **OpenAI**: o1 (September 2024), then o3-mini (January 2025) and o3 and o4-mini (April 2025), with a `reasoning_effort` setting. OpenAI's December 2024 preview of o3 reported 96.7% on AIME 2024 and 87.7% on GPQA Diamond
- **Anthropic**: extended thinking from Claude 3.7 Sonnet (February 2025), with visible thinking blocks and a `budget_tokens` control that later Claude models replaced with effort levels
- **Google**: thinking modes on Gemini 2.5 (2025), with a `thinkingBudget` parameter
- **DeepSeek-R1** (January 2025): an open-weight reasoning model reported at o1-level performance on math and code, trained with GRPO

### Train-Time vs Test-Time Compute Trade-off

Providers expose this choice per request.

**Formalizing the trade-off:** Total compute now equals C_train (one-time) plus C_inference multiplied by N_requests. The key innovation: C_inference is now a variable that can be chosen for each request.

For a simple request ("Translate 'hello' to French"), you can use C_inference = 1x, minimal thinking, fast response. For a complex request ("Prove Fermat's theorem for n=3"), you can use C_inference = 100x: extended reasoning, deep deliberation.

**Comparing strategies:**

The table below maps the four main compute allocation strategies against their training and inference cost profiles. Each strategy targets a different use case, and understanding these trade-offs is essential for choosing the right architecture for a given deployment scenario.

| Strategy | C_train | C_inference | Use Case | Example |
|-----------|---------|-------------|----------|--------|
| Traditional LLM | High | Fixed (low) | General tasks | A standard chat model |
| Reasoning model | Medium | Variable (high) | Reasoning tasks | A model with a thinking mode |
| Small + TTC | Low | Very high | Quality-critical | A small distilled reasoning model |
| Large + minimal | Very high | Low | Latency-critical | Large model, instant responses |

**When test-time compute is economically advantageous:**

Condition: Cost_TTC must be less than Cost_larger_model. This holds with: low request volume (not billions of requests per day), variable task complexity (some requests are simple, some complex: compute can be allocated adaptively), quality prioritized over latency, ability to "think" asynchronously (the user is willing to wait).

**Smaller models + TTC vs larger models:** In 2025, o4-mini outscored GPT-4o on math and coding benchmarks at a lower per-token price, and DeepSeek's R1-distilled 7B model outscored GPT-4o on AIME 2024 and MATH-500 (R1 report). Small models with enough test-time compute can reach strong reasoning on such tasks.

**Architectural implications:**

**Adaptive compute allocation:** A system with a router that determines task complexity from the request. Simple requests (factual questions, translation) receive minimal deliberation, fast response. Complex requests (math, code, reasoning) receive extended reasoning: the model "thinks" for minutes. The saving depends on the share of simple requests and the cost gap between the two paths. Module 01, LLM Providers and APIs works the arithmetic for routing.

**Latency/quality toggle for the user:** The user can choose a mode: "Fast mode": 1-2 seconds, reduced quality, for quick questions. "Thinking mode": 30-60 seconds, maximum quality, for important tasks. "Background mode": hours, best quality + cheaper (very extended deliberation), for non-urgent analysis.

**New evaluation metrics:** Quality per unit of compute (accounting for both training and inference), quality per dollar (full economic efficiency), latency-quality Pareto frontier (optimal trade-off between speed and quality).

### Scaling Laws for Reasoning: The Specifics of Thinking

Reasoning tasks have distinct scaling laws, different from general tasks:

**Chain-of-thought scaling:** The benefit of prompting for a chain of thought depends on scale and task. In Wei et al.'s experiments it was absent or negative for small models and appeared around 100B parameters, with gains from 1.8 to 39 points across five math benchmarks for PaLM 540B. The size of the gain is a property of the model family and the benchmark.

**Self-consistency and sampling:** Generating multiple responses and selecting the most frequent answer improves accuracy. Wang et al. (ICLR 2023) sampled 40 reasoning paths and reported gains over a single greedy chain of thought of 17.9 points on GSM8K, 12.2 on AQuA, 11.0 on SVAMP, 6.4 on StrategyQA, and 3.9 on ARC-Challenge. Gains flatten as samples grow, while cost grows linearly with them.

**Optimal strategy:** A balance between model size and the number of CoT samples/thinking time. Sometimes a 13B model with 10 samples is better than a 70B model with 1 sample, cheaper and higher quality for certain tasks.

### GRPO and Reinforcement Learning for Reasoning

DeepSeek-R1-Zero demonstrated that reasoning capabilities can emerge from pure reinforcement learning on a base model, with no supervised fine-tuning first. Its RL method, GRPO (Group Relative Policy Optimization), was introduced in DeepSeekMath (Shao et al., arXiv 2402.03300, 2024). GRPO drops PPO's value model and uses the scores of a group of outputs sampled for the same prompt as the baseline. Each output still needs a reward: DeepSeekMath trained a reward model, and the reasoning training in the R1 report used rules that checked answer accuracy and format (DeepSeek-AI, arXiv 2501.12948, 2025; see Module 10, RLHF Alternatives for the full mechanism). The scaling insight: training compute invested in RL-based reasoning yielded large gains on math and coding benchmarks. In DeepSeek's R1 report (January 2025), the 7B model distilled from R1 outscored GPT-4o on AIME 2024 and MATH-500, a result on math benchmarks that does not transfer as a general size ratio.

**Distillation scaling:** DeepSeek distilled R1's reasoning into smaller models (1.5B, 7B, 8B, 14B, 32B, 70B variants). Distillation follows its own scaling law: smaller distilled models retain a surprising fraction of the teacher's reasoning capability. R1-distill-32B outperforms many larger standard models on reasoning benchmarks: reasoning compresses well into smaller models.

### Implications for System Architecture

**Reasoning models can be smaller:** It is not necessary to train a gigantic model for reasoning tasks. A small model with effective test-time compute can outperform a large model with minimal thinking. Small distilled reasoning models such as DeepSeek's R1-distilled 7B (2025) outscored much larger standard models on math benchmarks.

**Adaptive compute by task type:** Different tasks require radically different inference budgets. The architecture should determine the task type and allocate corresponding compute. Classification: 1x, summarization: 2-5x, reasoning: 10-100x. Reasoning controls, a token budget or an effort level depending on the provider and the model generation, enable per-request optimization (Module 01, Generation Parameters).

**Cost modeling becomes more complex:** You cannot simply multiply the cost per request by the number of requests. Thinking tokens add variable inference cost. You need to model the distribution of task complexity, adaptive compute allocation, and the latency-quality trade-off for each request type.

---

## Key Takeaways

**Scaling laws are predictable power-law relationships** between compute, parameters, data, and quality. The relationships have held across several orders of magnitude of compute, which enables model development planning with mathematical precision. If you know the budget, you can predict quality before training begins.

**Chinchilla optimal: D ≈ 20N**: for compute-optimal training, the number of tokens should be approximately 20 times the number of parameters. This radically changed the industry in 2022, showing that GPT-3 and other models were catastrophically undertrained. Modern models follow this rule or deliberately deviate from it for economic reasons.

**Emergence is real but often overstated**: some abilities appear abruptly at a critical scale on the metrics used, chain-of-thought gains among them. But many "jumps" are artifacts of binary measurement metrics: multi-digit arithmetic scored with partial credit improves smoothly. Use continuous metrics to see the real picture of gradual improvement.

**Overtraining is economically justified for inference efficiency**: if your model will handle billions of requests, it is worth overpaying on training to get a smaller, faster model. Inference cost dominates for high-volume services. LLaMA 2 7B was overtrained 14x relative to Chinchilla optimal precisely for this reason.

**Test-time compute is an established scaling dimension**: by 2025 every major provider offered reasoning models. DeepSeek-R1-Zero demonstrated that reasoning can emerge from pure RL. Its method, GRPO, came from DeepSeekMath a year earlier. Distillation enables efficient transfer of reasoning capabilities to smaller models. Budget control APIs enable per-request cost-quality optimization.

**Scaling is not universal**: there are tasks where simply increasing the model is ineffective: factual knowledge after the cut-off date, exact retrieval from memory, domain-specific knowledge without corresponding data. For these cases, specialized solutions are needed (RAG, fine-tuning, external tools).

**Data is becoming the main bottleneck**: with Chinchilla-optimal scaling, a 70B model requires 1.4 trillion tokens of quality data. High-quality text is not infinite. The industry is moving toward synthetic data, aggressive filtering, and multimodal data to overcome this limitation.

**Fine-tuning has different scaling laws**: model size and fine-tuning data act jointly, each added example buys less, and facts new to the base model are learned slowly and raise hallucination. Where your task saturates, and whether LoRA matches a full fine-tune on it, are measurements on your own data.
