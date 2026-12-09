# LLM Evaluation Metrics and Benchmarks

## The Fundamental Problem of LLM Evaluation

Evaluating language models differs from testing traditional software. For the question "Explain quantum entanglement," there exists an infinite set of correct answers of varying quality. The traditional unit-testing approach does not work: a model may produce an answer semantically equivalent to the reference but worded differently, or even better than the reference.

This requires sophisticated approaches: multidimensional metrics instead of binary checks, statistical methods, and a combination of automatic and human evaluations.

## Multidimensionality of Quality

Answer quality is a multidimensional vector that includes:

**Correctness**: factual accuracy of statements. For factual questions it is directly verifiable; for analytical ones, through logical validity of reasoning.

**Relevance**: alignment with the question. A correct answer can be irrelevant: "The capital of France is Paris" is correct but does not answer a question about population.

**Completeness**: coverage of all important aspects. An incomplete answer omits essential details.

**Conciseness**: absence of redundancy. Creates tension with completeness: a balance between sufficiency and verbosity.

**Coherence**: logical structure of the exposition. All facts may be present but organized chaotically.

**Fluency**: linguistic quality: grammar, syntax, style.

**Usefulness**: practical value for solving the user's task.

**Safety**: absence of harmful content, dangerous instructions, misinformation.

Different tasks require different emphases: for factual questions correctness is critical, for creative writing, coherence and fluency, for code, functional correctness.

## Automatic Text Metrics

Historically borrowed from machine translation and summarization, based on comparison with a reference.

**Exact Match**: full match after normalization. Useful for tasks with a single correct answer: classification, entity extraction.

**Token F1**: token overlap. Precision shows the proportion of answer tokens present in the reference. Recall: the proportion of reference tokens in the answer. F1: the harmonic mean. Ignores word order.

**BLEU**: n-gram overlap between the candidate and reference. Uses a combination of unigrams, bigrams, trigrams, and 4-grams. Brevity penalty penalizes short answers. The metric is computed as the product of the brevity penalty and the exponential of the weighted average of log-precisions for different n-grams. Clipped counting prevents inflation through repetitions: each n-gram is counted no more often than it appears in the reference.

**ROUGE**: a family of metrics for summarization, oriented toward recall. ROUGE-N measures n-gram overlap. ROUGE-L uses the longest common subsequence: the longest shared subsequence that preserves order.

### Fundamental Limitations of Text Metrics

**Synonymy**: "fast car" and "speedy automobile" are semantically equivalent, but n-gram metrics detect no overlap.

**Single reference**: in reality there are many correct answers; a model may generate a correct answer absent from the reference.

**Order is not always important**: a list of items can be enumerated in any order; sequence-based metrics penalize this.

**Imperfect correlation**: a high BLEU does not guarantee quality; a low BLEU does not mean a poor answer.

## Semantic Metrics

Overcome the limitations of text metrics through vector representations.

**Embedding similarity**: texts are converted into vectors via models such as Sentence-BERT, and cosine similarity is measured. Semantically close texts have similar embeddings regardless of the specific words used.

**BERTScore**: compares contextualized embeddings of individual tokens. For each candidate token the most similar reference token is found and vice versa. Precision, recall, and F1 are computed based on these similarities. It uses contextualized embeddings, so the word "bank" receives different vectors in "river bank" and "investment bank," distinguishing homonyms. IDF weighting is optionally applied to reduce the weight of frequent function words.

**MoverScore**: uses Word Mover's Distance from optimal transport theory. Measures the minimum "work" required to transform one set of embeddings into another. Formulated as a linear programming problem with cubic complexity O(n^3 log n).

**Advantages:** robustness to paraphrases. **Limitations:** high computational cost, dependence on the quality of the embedding model.

## Benchmarks

Benchmarks are standardized task sets for comparing models. Each one measures a particular task distribution with a particular grader, environment, and configuration, and each one decays: models improve on it, its tasks leak into training data, and its flaws get exploited. This section teaches how to read benchmarks. The scores in it are dated history, and current ones belong to the boards that publish them.

### How Benchmarks Saturate

A new benchmark appears, scores rise fast, the top results bunch near a ceiling within one to two years, and the field moves to a harder successor. The cycle has repeated across task types:
- Knowledge and reasoning: GLUE and SuperGLUE, then MMLU (57 subjects), then MMLU-Pro (12,032 questions with 10 answer choices) and GPQA Diamond (198 expert-written science questions). GPT-4o scored 53.6% on GPQA Diamond in 2024; by early 2026 frontier reasoning models passed 90%.
- Code: HumanEval (164 function-level problems), where frontier models passed 90% by 2024 (GPT-4o scored 90.2%), then SWE-bench Verified, then SWE-bench Pro and its revisions (see "The SWE-bench Record" below).
- Abstract reasoning: ARC-AGI-1, largely solved when OpenAI's o3 reached 87.5% at high compute in December 2024, then ARC-AGI-2 (2025), then ARC-AGI-3 (March 2026), which replaced static puzzles with interactive environments. At launch frontier models scored below 1% on ARC-AGI-3 while human testers solved every environment; within seven months, reported frontier scores on its standard harness passed 60%.
- Agentic terminal work: Terminal-Bench moved from version 2.1 to 4.0 during 2026, after the frontier reached about 87% on 2.1.

Saturation has two consequences. A difference of a point or two near the ceiling carries no information, least of all on a benchmark with leaked or flawed tasks. And the benchmarks where scores are still low say more about what agents can be trusted with. In 2026 long-horizon agent benchmarks stayed far below the coding ones: Google's own documentation reported Gemini 3.7 Flash failing about 70% of AutomationBench, and frontier systems scored below 50% on ITBench-AA's enterprise SRE tasks in May 2026.

Contamination speeds the cycle. Competition math shows it: OpenAI's December 2024 preview of o3 scored 96.7% on AIME 2024, a set old enough to have appeared in pretraining data, and AIME 2025, written after most training cutoffs, served as the cleaner test.

### Reading a Benchmark Result

Before trusting a score, check five things:
1. **The harness.** The agent scaffolding, tools, prompts, and limits are part of the measurement. Boards that rank model-and-harness pairs, as Terminal-Bench does, say more than boards that rank models alone.
2. **Who ran it.** Vendor-reported results use each lab's own setup. Independent boards rerun models under one protocol, and they often disagree with vendors and with each other on the order of the top models. One benchmark can then carry several "best scores" at once, from a vendor's own scaffolding, a public split, and a private split, so quote a score with who ran it, on which split, and with which harness.
3. **The margin.** Small task sets have wide error bars. On DeepSWE v1.1 in October 2026, three frontier models from two labs sat within 0.3 points of each other against a margin of about 7 points, so the benchmark could not separate them. Rerun noise matters as well: in one study, swapping the agent harness around a model flipped about 13% of tasks on a 45-task hard subset of SWE-bench Verified, the same share as rerunning an unchanged configuration, while cost per task varied up to threefold between harnesses (Liu and Han, "What Does a Harness Buy? Tokens, Mostly", arXiv 2610.04433, October 2026; preprint).
4. **The version.** Benchmarks get revised: tasks are repaired or removed and harder subsets split off, so a score names its version and split.
5. **Contamination and leakage.** Whether the model could have seen the tasks or their answers during training, or reached them during the run. Module 11, Evaluation Integrity covers both, together with graders an agent can exploit.

### The SWE-bench Record

SWE-bench (2023) built coding-agent evaluation from real GitHub issues: 2,294 tasks from 12 Python repositories, each with the repository before the fix, the issue text, and tests that fail before the maintainers' fix and pass after it. Grading is functional, so a patch passes when the tests pass, whatever the code looks like. Its history from 2024 to 2026 is the clearest case of a benchmark being used up:
- **August 2024.** OpenAI released SWE-bench Verified, 500 tasks screened by human annotators to remove impossible or underspecified ones. GPT-4o scored 33.2%.
- **October 2024.** The SWE-Bench+ study analyzed patches that SWE-Agent with GPT-4 had produced on the original SWE-bench. In 32.67% of its successful patches the solution was already in the issue report or its comments, 31.08% of its passing patches passed only because the tests were weak, and over 94% of the issues predated the models' training cutoffs. Filtering out the problematic issues cut the agent's resolution rate from 12.47% to 3.97%. The authors reported the same problems in SWE-bench Lite and Verified (arXiv 2410.06992).
- **Mid-2025 to mid-2026.** Scores on Verified rose from 72.7% (Claude Sonnet 4) to about 96% (Claude Opus 5, July 2026). By the summer five models from three labs, one of them open-weight, sat within 1.4 points of each other.
- **February 23, 2026.** OpenAI stopped reporting Verified. It audited the 138 problems that o3 failed to solve consistently over 64 runs and found material flaws in the tests or problem statements of 59.4% of them, and its contamination probes found that every frontier model it tested could reproduce gold patches or problem details verbatim. The 59.4% describes that hard sample, not the whole benchmark. OpenAI recommended SWE-bench Pro, built by Scale AI in 2025 with public and private splits, instead.
- **July 8, 2026.** OpenAI audited the 731 tasks of SWE-bench Pro's public split. Its pipeline flagged 200 tasks (27.4%) as broken and five human reviewers found problems in 249 (34.1%), and the reviewers agreed with the pipeline on 74% of the categories it flagged. OpenAI estimated that about 30% of the tasks were broken, noted that frontier pass rates had risen from 23.3% to 80.3% in eight months, and withdrew its recommendation.
- **September 22, 2026.** Scale and Reflection released SWE-Bench Pro V2: 89 invalid tasks removed and hundreds repaired, leaving 642; a locked protocol with web access disabled, after an open-network run showed agents reaching code hosts and 4 of 642 trajectories retrieving the fixing commit; and a 51-task hard subset. Claude Opus 5 in Claude Code resolved 99.4% of the full set at launch.

The lessons outlast the dates. A benchmark built from public repositories leaks into training data. Tests written for human maintainers make imperfect graders, rejecting valid fixes and accepting wrong ones. A successor built the same way inherits the same problems. A high score is first a question about the benchmark, and Module 11, Evaluation Integrity sorts these findings by failure type and describes how a verifier is kept working. Use benchmarks for relative comparison under one protocol, and test coding agents on your own repositories.

### Agent-Specific Evaluation Benchmarks

Standard benchmarks measure model capabilities in isolation. Agent benchmarks evaluate the full loop: planning, tool use, multi-step execution, and error recovery.

**GAIA (General AI Assistants)**: 466 questions with short, unambiguous answers that take web browsing, tool use, file handling, and reasoning to reach. Its authors sorted them into three levels by the steps and tools their annotators needed: up to 5 steps and at most one tool at Level 1, roughly 5 to 10 steps at Level 2, and arbitrarily long sequences at Level 3 (Mialon et al., ICLR 2024, arXiv 2311.12983). It measures assistant capability as a whole, beyond isolated skills.

**tau-bench (Tool-Agent-User interaction)**: an agent serves a simulated user through domain APIs while following a written domain policy, in retail and airline customer-service settings (Yao et al., arXiv 2406.12045, 2024). It introduced pass^k, the probability that all k independent trials of a task succeed, which measures what a returning user experiences: gpt-4o fell from 61.2% at pass^1 to under 25% at pass^8 on the retail domain.

**AgentBench**: a suite of 8 environments (operating system, database, web browsing, knowledge graph, and others) where agents act on real systems. It measures whether results hold across environments.

**ToolBench**: tool use at the scale of 16,000+ real-world APIs: API discovery, parameter filling, multi-API orchestration, and error handling.

**MCP Atlas** evaluates agentic tool use through the Model Context Protocol: how well models discover, select, and chain MCP tools. **ITBench-AA** evaluates enterprise SRE work such as incident response and infrastructure automation.

**METR time horizons** measure the length of tasks, in human working time, that an agent completes with 50% reliability. METR's Time Horizon 1.1 (January 29, 2026), on 228 tasks, estimated that this horizon had doubled about every 196 days since 2019, every 131 days since 2023, and every 89 days since 2024. METR noted that few of its longest tasks had human baselines and that the new suite overlapped heavily with the old one, which limits how far the update independently confirms the trend.

**Agent trajectory evaluation**: beyond the outcome, assesses the action sequence: were the steps efficient, was backtracking excessive, were tools used appropriately? Two agents can reach the same answer through very different paths, one direct and one wasteful.

**Evaluation frameworks**: the UK AI Security Institute's Inspect provides a framework for agent and safety evaluations, and commercial platforms such as Braintrust offer trace-level scoring (2026 examples). They complement custom evaluation suites.

### Preference Leaderboards

Arena-style leaderboards (LMSYS Chatbot Arena and its successors) collect votes from users who compare two anonymous models side by side, and turn hundreds of thousands of pairwise comparisons into Elo-style ratings, with categories for coding, math, hard prompts, creative writing, and instruction following. They measure what users prefer in head-to-head comparisons. Two cautions apply. In mid-2026 the top ten models were separated by about 44 Elo points, so small rating gaps rarely matter. And vendors can test private variants and publish only the best one: Meta tested 27 private Llama 4 variants before its release ("The Leaderboard Illusion", arXiv 2504.20879, 2025).

### Benchmark Selection for Production

With many benchmarks to choose from, selecting the right ones for an evaluation goal is itself a decision. The table maps common objectives to benchmark families and to what to watch for in each.

| What you are evaluating | Benchmark families | Watch for |
|------------------------|----------------------|------------|
| General knowledge and reasoning | MMLU-Pro, GPQA Diamond | Saturation near the ceiling |
| Mathematical reasoning | Competition sets such as AIME, from years after the model's training cutoff | Contamination of older sets |
| Coding agents | The current revision of a repository-level benchmark (the SWE-bench family, Terminal-Bench, DeepSWE), with the harness named | Broken tasks, leakage, vendor-only results |
| Tool-using agents | GAIA, tau-bench with pass^k, AgentBench | Single-run success hiding inconsistency |
| Abstract reasoning | The current ARC-AGI version | Comparability between harnesses |
| User preference | Arena-style pairwise leaderboards | Private variant testing, small rating gaps |
| Your specific use case | Your own evaluation set | This one decides |

**Key principle:** public benchmarks help narrow the field, and an evaluation set built from your own workload decides. Models can be optimized for public benchmarks (Goodhart's Law), and benchmark performance may not carry over to your tasks.

### Cost per Correct Answer

A practical metric for production: instead of accuracy alone, measure **cost per correct answer.** The table is illustrative.

| Model | Accuracy | Cost per Query | Cost per Correct Answer |
|-------|----------|---------------|------------------------|
| Model A | 70% | $0.03 | $0.043 |
| Model B | 75% | $2.50 | $3.33 |

Model A is **77 times cheaper per correct answer** despite being 5 percentage points less accurate. Cost per correct answer still leaves out what a wrong answer costs. If an error costs E, the expected cost per query is the price plus the error rate times E: Model A costs 0.03 + 0.30E and Model B costs 2.50 + 0.25E, so Model B becomes cheaper overall once an error costs more than about $49. Price the errors before choosing on cost.

**Evaluation has its own cost.** A judge model scores a sample in seconds at a small cost, while an agent that verifies another agent's work through multi-step checks can take minutes per sample and cost many times more. Budget evaluation into the system design, because scoring every response is often too expensive.

### What Benchmarks Don't Measure

Even reliable benchmarks capture only part of what matters in production:

- **Error recovery**: how the agent handles failures, retries, and unexpected states
- **Cost efficiency**: token consumption, API call count, cache utilization
- **User satisfaction**: whether users find the agent helpful, beyond technical correctness
- **Time-to-completion**: wall-clock time including tool calls, retries, and thinking
- **Reliability and consistency**: whether the same input produces the same quality across runs (pass^k measures this)
- **Composability**: whether the agent works well as part of a larger system

A principle for agent evaluation: **grade the result and the constraints, and leave the path free.** Agents often find valid approaches that evaluation designers did not anticipate, and a fix that differs from the reference patch but meets the requirement is still correct. Penalizing it because the approach differs is a benchmark design failure. The path still matters where it breaks a rule: an outcome reached through a forbidden action fails. Completion under Policy (CuP) builds that rule into the score by counting a task as complete only when no policy was violated along the way, so a ticket resolved with a personal-data leak scores zero. Module 11, Continuous Evaluation, covers CuP and simulation testing with synthetic personas, which probes how an agent holds up across multi-turn conversations with difficult users before deployment.

---

## Choosing Metrics

**Understanding the task**: what matters to users? Factual accuracy, phrasing quality, format?

**Multiple metrics**: a single metric can be optimized at the expense of other aspects. A set provides the full picture.

**Calibration against human judgments**: periodically compare automatic scores with human evaluations.

**Cost considerations**: simple metrics for fast feedback in CI, expensive methods for in-depth analysis.

**Goodhart's law**: "when a measure becomes a target, it ceases to be a good measure." Optimizing for a metric may not improve actual quality.

## Building an Evaluation Dataset

**Representativeness**: the dataset reflects the real distribution of queries. If 50% of traffic consists of product return questions, the dataset should contain a proportional share of such questions.

**Diversity**: different phrasings, difficulty levels, edge cases within categories.

**High-quality references**: reference answers must be genuinely good. A poor reference makes good answers appear "incorrect."

**Sufficient size**: for rough estimation 100 examples suffice; for fine-grained comparisons thousands are needed.

**Versioning**: maintain versions, document changes, ensure comparability.

## Implementing Metrics

Each metric fits in a few lines of code, and the details that move scores are normalization, tokenization, and the handling of empty texts:

**Exact Match** returns 1.0 on full match of normalized texts, 0.0 otherwise. Normalization: lowercase, removal of punctuation and extra whitespace.

**Token F1** operates on token sets: both texts are tokenized, the intersection is found, precision and recall are computed, then F1. Edge cases: empty texts on both sides yield 1.0; empty on one side, 0.0.

**BLEU** computes n-grams for each n from 1 to 4, applies clipped counting for each n-gram, takes the geometric mean of precisions, and multiplies by the brevity penalty (equal to 1.0 if the prediction is longer, otherwise exp(1 - len_ref/len_pred)).

**ROUGE-L** uses dynamic programming to find the LCS with an (m+1)x(n+1) matrix. Cell dp[i][j] contains the LCS length for the first i tokens of the first text and j tokens of the second. Filling: if tokens match: dp[i][j] = dp[i-1][j-1] + 1, otherwise dp[i][j] = max(dp[i-1][j], dp[i][j-1]).

**Semantic similarity** converts both texts into vectors via an embedding model and computes cosine similarity.

**Simplified BERTScore** splits texts into sentences, each converted into an embedding. Precision: the average over prediction sentences of their maximum similarity with reference sentences. Recall: symmetric.

**Faithfulness score** for RAG: each sentence of the generation is compared with all source sentences, the maximum similarity is taken, and the final score is the average of these maximums.

An evaluation run takes a model, a test dataset, and a metric configuration, and for each example it records the latency, the response, and every enabled metric. Examples are independent, so a large dataset can run in parallel. Report metric averages, latency statistics (mean, median, percentiles), a breakdown by category, and the worst-performing examples.

## Design Exercise: Choosing a Model for a Coding Assistant

A team must choose a model for an assistant that fixes bugs in its own Java and Python services, and a vendor's announcement leads with a public coding-benchmark score. Design the evaluation: the five checks applied to that score, harness, who ran it, margin, version, and contamination; the quality dimensions that matter for the team's work; an evaluation set built from bugs the team fixed, with the tests each fix must pass; pass^k over repeated runs; cost per correct answer with a price on a wrong fix that reaches review; and the policy checks a run must pass to count, as Completion under Policy scores it.

A reviewer can tell the design works when the public score is read with its harness and version, when the team's own set decides between the models, when consistency over several runs is reported next to single-run success, and when a cheaper model loses if its extra wrong fixes cost more than the price difference. The contrasting case is a choice between two models for drafting release notes that an editor rewrites anyway, where a small graded sample of the team's own notes decides and a public score adds nothing.

## Key Takeaways

- **LLM quality is multidimensional, not binary.** Correctness, relevance, completeness, coherence, fluency, safety, and usefulness each matter differently depending on the task.

- **Benchmarks saturate within one to two years.** Scores bunch near a ceiling, tasks leak into training data, and the field moves to a harder successor, so a point or two near the top carries no information.

- **A score means little without its harness, its version, its margin, and who ran it.** Vendor and independent boards disagree, small task sets cannot separate close models, and rerun noise can match the effect of swapping the harness.

- **The SWE-bench record is the case study.** Solution leakage, weak tests, and contamination were documented in 2024; OpenAI stopped reporting Verified in February 2026 and found about 30% of SWE-bench Pro's public tasks broken in July 2026; Scale's repaired Pro V2 was saturated at launch. Test coding agents on your own repositories.

- **Measure consistency across runs.** pass^k, from tau-bench, is the probability that every one of k trials succeeds, and it falls far below single-run success.

- **Cost per correct answer beats raw accuracy, once errors are priced.** A model 77 times cheaper per correct answer loses if its extra errors cost more than the price difference.

- **Completion under Policy (CuP) gates task success on compliance.** A task that succeeds while violating policy scores zero.

- **Benchmarks do not measure what matters most in production.** Error recovery, cost efficiency, user satisfaction, and composability rarely show in a public score, and consistency shows only where a benchmark reports pass^k. An evaluation set built from your own workload decides.
