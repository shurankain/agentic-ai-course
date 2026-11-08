# Synthetic Data for Fine-Tuning

## Data as a Bottleneck

By the mid-2020s compute was getting cheaper and models larger, while high-quality text was becoming the scarce input. Epoch AI estimated in 2024 that the stock of public human-generated text, about 300 trillion tokens, would be fully used by training runs between 2026 and 2032 (its 80% confidence interval) if the trends of the time continued (Villalobos et al., "Will we run out of data?", ICML 2024, arXiv 2211.04325).

Synthetic data is the answer to this challenge. Models generate training examples for other (or the same) models.

Risks: model collapse, homogenization, amplification of biases.

## Self-Instruct: Instruction Generation

Self-Instruct (Wang et al., 2022) demonstrated that models can generate high-quality instruction-following data.

**Processing Pipeline:**
1. Seed tasks (175 examples)
2. Task generation: new task types
3. Instance generation: specific input-output pairs
4. Filtering, removing duplicates, low quality

**Results:** Alpaca, 52K examples for $500, quality comparable to text-davinci-003.

**Limitations:** quality ceiling (no higher than teacher model), diversity limits, bias propagation.

## Evol-Instruct: Complexity Evolution

Self-Instruct generates medium-difficulty examples. Evol-Instruct applies "mutations" to instructions, progressively increasing their complexity.

**Evolution Types:**
- Add constraints: "Write a poem" becomes "Write a sonnet in iambic pentameter"
- Deepen: "Explain ML" becomes "Explain mathematical foundations of gradient descent"
- Concretize: "Write code" becomes "Write Python function implementing merge sort O(n log n)"
- Increase reasoning: "Solve 2+2" becomes "Prove that the square root of 2 is irrational"
- Complicate input: adding edge cases, ambiguity

**WizardLM Results:** 250K evolved instructions, significant improvement on complex tasks, outperforms Alpaca.

## Distillation: Knowledge from Teacher to Student

Knowledge distillation, transferring knowledge from a large model to a smaller one through generating high-quality responses.

**Types:**
- Response distillation: teacher generates responses, student reproduces them
- Rationale distillation: teacher generates reasoning chains
- Preference distillation: teacher ranks options

**Examples:** Orca (GPT-4, then 13B), Phi-2 (synthetic textbooks, then 2.7B), OpenHermes (multi-teacher).

**Legal considerations:** many ToS prohibit using outputs to train competing models.

## Data Augmentation

**Paraphrasing**: generating variations with the same meaning but different wording.

**Back-translation**: intermediate translation to another language and back for natural variations.

**Seed expansion**: generating new questions based on existing pairs.

**Style transfer**: creating variations in different styles (formal, casual, technical).

## Quality Control for Synthetic Data

**Multi-layer filtering:**
1. Format validation: JSON parsing, required fields
2. Content filtering: harmful content, factual consistency
3. Semantic quality: relevance, coherence, completeness
4. Diversity check, no duplication of existing data

**LLM-as-Judge**: using a model for automated quality assessment of examples.

**Human-in-the-loop**: AI filter selects top 30%, humans review a 10% sample, calibrated filter is applied to the rest.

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

## Practical Pipelines

**Instruction Tuning** (illustrative sizes):
Seed tasks (200-500), then Self-Instruct expansion (10K), then Evol-Instruct (30K), then Quality filtering (50%), then Human review (5%), then Final dataset (15K).

**Domain Adaptation:**
Domain-specific documents, then QA generation, then Edge cases, then Expert review, then Mix with general data (70/30).

**Reasoning:**
Math/logic problems, then Teacher step-by-step solutions, then Verification (programmatic/expert), then Only verified correct, then Add examples with errors and corrections.

## Synthetic Reasoning Data (2024+)

The training of reasoning models (o1, o3, DeepSeek R1, Qwen QwQ) created massive demand for a new category of synthetic data: multi-step reasoning traces with verifiable correctness.

### Reasoning Trace Generation

**Teacher-generated reasoning chains:** A strong reasoning model whose full reasoning is visible, such as an open-weight one, generates detailed step-by-step solutions. These traces are then used to train smaller models. DeepSeek used this approach: it fine-tuned the R1-distill models (1.5B to 70B parameters) on about 800K samples curated with R1, about 600K of them reasoning traces (DeepSeek-AI, arXiv 2501.12948). R1-distill-Qwen-32B outscored o1-mini on AIME 2024 and MATH-500. A hosted model that hides or summarizes its reasoning cannot serve as this teacher: OpenAI chose not to show o1's raw chains of thought and returned a model-written summary instead (OpenAI, "Learning to Reason with LLMs", September 12, 2024).

**Self-play and rejection sampling:** Generate many candidate solutions, keep only those that arrive at the correct answer. For math and code, correctness is verifiable programmatically. This produces a dataset of verified correct reasoning chains without human annotation. Scale: DeepSeek-R1's supervised stage gathered its roughly 600K reasoning samples this way.

### RL from Programmatic Verifiers

A paradigm shift in 2024-2025: instead of training reward models on human preferences, use **programmatic verifiers** as the reward signal.

**For code:** Execute the generated code against test cases. The reward is binary: all tests pass (1.0) or not (0.0). There is no learned reward model to exploit, but weak tests can still be gamed, for example by special-casing the tested inputs or editing the tests, which OpenAI documented in training reasoning models (Baker et al., arXiv 2503.11926, March 2025).

**For math:** Check the final answer against the known correct answer. Optionally, verify intermediate steps using symbolic math engines (SymPy, Lean proof assistant).

**For logic and reasoning:** Formalize the problem and check the solution programmatically. Constraint satisfaction problems, combinatorial optimization: the solution is verifiable even if generating it is hard.

**GRPO with programmatic rewards:** DeepSeek R1's training pipeline combines Group Relative Policy Optimization with programmatic verification. For each problem: generate K candidate solutions, then verify each programmatically, then turn the rewards into group-relative advantages, then update the policy. For verifiable tasks this replaces the learned reward model with programmatic checks. R1's final RL stage still used reward models trained on preference pairs for general helpfulness and harmlessness, and kept rule-based rewards for the reasoning data (DeepSeek-AI, arXiv 2501.12948).

**Implications for synthetic data pipelines:**

The new pipeline for reasoning data: problems (from curated datasets or generated), then candidate solutions (from the model), then programmatic verification, then verified solutions as training data. This is a self-improving loop: better models generate better solutions, which produce better training data, which train even better models. The key constraint is the availability of verifiable problems, expanding the range of programmatically verifiable domains is an active research area.

## Key Takeaways

Synthetic data is a powerful tool when human data is scarce.

Self-Instruct and Evol-Instruct are the primary techniques for generating instruction data.

Distillation is effective but has legal constraints.

Quality control is critical, without it, synthetic data causes harm.

Model collapse came from replacing human data with synthetic data across generations. Keep the human data in every round, accumulate synthetic data on top of it, and verify what each round adds.

No universal mix exists: accumulate synthetic data alongside human data, and tune the share against held-out human-written evaluations.

Verification where possible: for code/math, verify programmatically.

Diversity matters more than quantity: 10K diverse examples are better than 100K similar ones.

Synthetic reasoning data is a new frontier (2024-2025). Programmatic verifiers replace human annotators for code and math. Distillation from reasoning models (R1 to R1-distill) is remarkably effective. GRPO with programmatic rewards simplifies the RLHF pipeline.
