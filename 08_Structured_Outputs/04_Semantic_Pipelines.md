# Semantic Pipelines: One Judgment Over Many Records

Some tasks apply one model judgment to many records: tag every support ticket by reason, keep the contracts that contain an uncapped indemnity, match complaints to the products they mention, rank reviews by urgency, group related cases and summarize each group. The work has the shape of a query. Written as a pipeline of semantic operators, it runs under ordinary code that tracks every record, and an optimizer can choose the models and the plan. Module 03, Problem Framing and Baselines places this shape among the problem families, Module 08, Data Extraction covers extraction from a single document, and Module 06, Structured Data and Semantic Layers covers figures computed from governed tables. This lesson covers the bulk case: the operators, cascades whose accuracy is guaranteed against a reference, plan rewriting, the semantic functions of data warehouses, variance between runs, evaluation, and when the shape does not fit.

The decisions are whether the work is a pipeline at all, which operators and models it uses, which reference its accuracy is measured against and to what target, how it is checked, and what its report says about the records it did not process. The simplest credible baseline has five parts. Plain code applies one prompt to every record, with bounded concurrency and retries. Each output follows a typed schema. Every record gets a status: processed, failed, or skipped. Counts are computed by code from the row outputs. A random sample is checked by a person. Cascades with calibrated thresholds, plan rewriting, and a cost-based optimizer earn their place as volume, cost, and the number of operators grow.

## The Shape: Declarative Operators Over Records

A semantic operator is a relational operator whose condition or output is a natural-language instruction that a model evaluates. LOTUS defined one such set, with names such as sem_filter, sem_map, sem_join, sem_topk, sem_group_by, and sem_agg, and it specified the expected behavior of each operator by a gold algorithm, the reference implementation that calls the oracle model on every input, or on every pair for a join (Patel et al., "Semantic Operators: A Declarative Model for Rich, AI-based Data Processing", arXiv 2407.11418 v3, March 2025).

| Operator | What it does | Example | Typical failure |
|---|---|---|---|
| Filter | Keeps the records that meet a condition | Complaints that describe a safety issue | Borderline records flip between runs |
| Map or extract | Produces fields for each record | Product, symptom, and date from each complaint | A field invented where the record has none |
| Classify | Assigns one label from a fixed set | Ticket reason: billing, shipping, defect, other | Labels drift when the set is ambiguous |
| Join | Pairs records from two tables that meet a condition | A complaint with the catalog entry it refers to | The gold algorithm calls the model on every pair |
| Rank or top-k | Orders records by a criterion | The ten most urgent reviews | Scores from separate calls are not comparable |
| Group and aggregate | Clusters records and summarizes each group | Themes in a month of feedback, with counts | A summary that hides the records it left out |

Three things follow from the shape. The plan is visible, so it can be optimized: a cheaper model where it suffices, a filter before an expensive join, batching that fits the model's context. Execution is code, so every record has a status, retries are bounded, and counts are exact. The expected behavior is defined, so an optimized plan can be checked against it.

An agent loop that reads records one at a time has none of this. Each step costs a model call to decide what to do next, a running tally in the context has no check on its count, and a skipped or double-counted record leaves no trace. An agent earns its place where the next step depends on what the last one found, which Module 03, Problem Framing and Baselines covers under bounded exploration. The contrasting case is a pipeline whose individual operators need judgment about which tool to call: there one bounded agent per record can sit inside the pipeline as an operator, while the pipeline keeps the statuses and the counts.

## Cascades With Guarantees

A cascade runs a cheap proxy over every record, such as a small model, an embedding similarity, or a trained classifier, and sends only the uncertain records to the expensive oracle model. The thresholds that decide which records the proxy settles are learned on a random sample of records labeled by the oracle, so that a precision or recall target holds with probability at least 1 - delta. Kang and colleagues introduced this setting for selection queries with proxy models and showed that earlier approaches could fail their precision and recall targets badly (Kang et al., "Approximate Selection with Guarantees using Proxies", PVLDB 2020, arXiv 2004.00827).

LOTUS applied it to semantic operators, with targets stated relative to the gold algorithm. On FEVER fact-checking, the optimized program scored 91.0 against 91.2 for the unoptimized one, 99.8% of its accuracy, and ran 1.7 times faster. For a join on the BioDEX biomedical dataset, the gold algorithm was estimated at 6,092,500 model calls, and the plan LOTUS chose made 5,290, about 1,000 times fewer, with another table in the paper reporting 5,644 calls for the same join. Its default targets were 0.9 with delta 0.2, so a target held with probability 0.8 unless the user asked for more.

The guarantee covers agreement with the oracle and says nothing about whether the oracle is right. A cascade with a 95% recall target finds at least 95% of what the oracle would have found, with the stated probability, and the oracle's own misses pass through untouched. Measuring agreement with the truth takes a separate sample labeled by people, and its budget belongs in the plan from the start.

The sketch below shows one distribution-free way to set a recall-oriented threshold. A filter keeps safety complaints. The proxy scores every record, records scoring under a cut skip the oracle, and the cut comes from the proxy scores of the sampled records the oracle called positive. With k such positives, taking the j-th lowest as the cut skips more than a share miss_rate of all positives only if fewer than j sampled positives fall below the true quantile, a binomial event whose probability the code bounds by delta.

```python
import math
import random


def binom_cdf(x, n, p):
    return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(x + 1))


def skip_below(positive_scores, miss_rate, delta):
    """Proxy score under which a row skips the oracle. With probability at least 1 - delta over the
    labeled sample, the rows skipped hold at most miss_rate of the oracle's positives."""
    scores, j = sorted(positive_scores), 0
    while j < len(scores) and binom_cdf(j, len(scores), miss_rate) <= delta:
        j += 1
    return scores[j - 1] if j else None  # None: too few positives in the sample to skip any row


random.seed(7)
rows = []  # illustrative: 3% of 200,000 support records mention a safety issue
for _ in range(200_000):
    truth = random.random() < 0.03
    proxy = random.gauss(0.7 if truth else 0.3, 0.12)        # a cheap model's score
    oracle = truth and random.random() > 0.05                # the expensive model misses 5%
    rows.append((proxy, oracle, truth))

sample = random.sample(rows, 6000)  # drawn at random from the same rows, labeled by the oracle
cut = skip_below([p for p, o, _ in sample if o], miss_rate=0.05, delta=0.05)
sent = [r for r in rows if cut is None or r[0] >= cut]      # the oracle judges only these
found = sum(o for _, o, _ in sent)
print(f"oracle share {len(sent) / len(rows):.1%}")
print(f"recall against the oracle {found / sum(o for _, o, _ in rows):.1%}")  # what is guaranteed
print(f"recall against the truth {found / sum(t for *_, t in rows):.1%}")     # what is not
```

With these illustrative numbers the oracle judges 10.7% of the records, the cascade finds 97.5% of what the oracle would have found, above the 95% target, and it finds 92.8% of the true positives, because the oracle misses 5% of them on its own. A rare class needs a large sample: with a 5% miss rate and a delta of 0.05, the rule cannot skip a single record until the sample holds at least 59 oracle positives, which at a 3% positive rate means about 2,000 sampled records. Published methods also correct for testing several thresholds on one sample, which this sketch does not need, since it computes one cut.

The cost arithmetic follows from the oracle share, and this example is illustrative. Take one million records, a proxy that costs 1 unit per record, and an oracle that costs 40. Sending every record to the oracle costs 40 million units. The cascade costs 1 million for the proxy, 240,000 for a labeled sample of 6,000, and 4.28 million for the 10.7% of records the oracle judges, about 5.5 million in all, or 14% of the oracle-only cost, before the human-labeled sample that measures the oracle itself.

Use a cascade when volume is high, the proxy separates the classes reasonably well, and a sample can be labeled by the oracle. The contrasting case is a judgment where the proxy's scores barely separate positives from negatives: the cut falls so low that nearly every record goes to the oracle, and the sample has cost money without saving any.

## Rewriting the Pipeline

A pipeline can also be rewritten. DocETL let an agent apply rewrite directives to a declared pipeline: split a long document into chunks with surrounding context, map each chunk, and merge the results; have a validator review an output and refine it over a few rounds, which its authors called gleaning; aggregate at a finer key before rolling up; add steps that shrink documents before an expensive operation; and merge duplicate keys such as "NYC" and "New York City" before aggregating (Shankar, Chambers, Shah, Parameswaran, and Wu, "DocETL", PVLDB 18(9), 2025, arXiv 2410.12189). Across four document analysis tasks, its plans scored 21% to 80% higher on task-specific metrics such as precision, recall, and F1 than strong baselines, LOTUS among them, in the journal version, while the arXiv abstract gives 25% to 80% and its first version reported three tasks.

A database optimizer rewrites a query into an equivalent one, so the answer cannot change. A rewrite of an LLM pipeline can change the answer, since splitting a document can separate a clause from the exception that qualifies it. DocETL therefore evaluated candidate plans on a sample, with validation prompts that an agent wrote for the task, and chose among the top plans by pairwise comparison. The plan it picks is only as good as that validator, so hold out a labeled set the optimizer never saw and score the chosen plan on it, which Module 11, Evaluation Integrity explains.

Abacus, a cost-based optimizer in the Palimpzest system, estimated each physical operator's quality, cost, and latency by running it on a small set of validation examples and returned the best plan for the stated objective. On biomedical and legal document processing and on multimodal question answering, the plans it found scored 6.7% to 39.4% higher in quality and ran 10.8 times cheaper and 3.4 times faster than the next best system (Russo et al., PVLDB 19(5), 2026, arXiv 2505.14661 v3), results measured by the system's authors.

An optimizer earns its search cost when the pipeline has several operators, runs often, or runs on a large volume. The contrasting case is a single, stable prompt over a modest table, where a hand-written pipeline with a checked sample is cheaper than the search for a better one.

## Semantic Operators in Data Warehouses

By 2026 Snowflake, BigQuery, and Databricks offered semantic operators as SQL functions, covering filtering, classification, extraction, scoring or similarity, and aggregation across rows, and DuckDB offered them through an extension. The names, parameters, and models behind them changed between releases, so a design names the operator type it needs and checks the platform's current documentation for the function that provides it, its error behavior, and where its model runs. Speed and cost claims for these functions come from the vendors.

Error behavior decides what a count means. Snowflake documented that its classification function returned NULL by default for a record it could not process and let the query complete, with error details available on request, and BigQuery documented that its managed AI functions returned a plain value without status information from the model (platform documentation, read November 2026). A `COUNT` over such a column drops the failed records without a word, and a `GROUP BY` collects them into a NULL group that a chart may never show. Count the NULLs, ask for error details where the platform offers them, and report failures as part of the result.

The contrasting case is data that may not leave a processing boundary. A warehouse function that calls a model in another region or another provider's service can break that boundary even though the query never left the warehouse's SQL interface.

## Run-to-Run Variance

A semantic pipeline run twice on the same data at temperature 0 can return different rows. Hassanzadeh and Subramanian of IBM re-executed published workloads and found that between 0.07% and 10.2% of rows changed their operator output over five executions, depending on the model, and up to 24.0% on one extraction task (arXiv 2610.13823, October 2026, preprint). In SemBench's published results, 21% of text results changed quality between executions, including 12 of 50 cells on plans that were themselves deterministic, and five executions did not settle 7 of 112 published comparisons on text queries. A fixed seed had no consistent effect. The authors traced the variance mainly to the serving stack, where batching with other requests changes the order of floating-point operations, and the changes concentrated on records close to a decision tie. A calibrated cascade kept its guarantee while the rows it returned changed, and it inherited its oracle's variance.

Four rules follow. Record each operator's output, since a stored output is what makes an answer reproducible. Report a result's spread over several executions, and choose the number of executions from the variance you observe. Report failed executions and never the best of several. Store the decision margin with each output, so that records near a tie can be reviewed or rerun on purpose.

The contrasting case is a one-time labeling job whose outputs are stored and audited. The stored outputs are then the record, and variance matters only if the job runs again.

## Evaluating a Semantic Pipeline

A pipeline has two references. Agreement with the oracle is what the guarantees cover. Agreement with the truth needs its own sample labeled by people, drawn at random, large enough for the rarest class that matters, and budgeted with the oracle calls.

Score these, each against the right reference:

- **Row-level precision and recall** for each operator, on the labeled samples.
- **Entity resolution errors**, both distinct entities merged and duplicates left apart.
- **Aggregation correctness**, with counts computed by code from row outputs and checked against the sample.
- **Traceability**, so every reported count lists the record identifiers behind it.
- **Coverage**, with processed, failed, and skipped records adding up to the input.
- **Cost and latency**, per record and in total.
- **Stability**, as the share of rows whose output changed across executions.

A concise narrative must not hide dropped records, and a report that says "most complaints concern delivery" without the counts and the failures behind it fails review however well it reads. A cheaper plan that quietly weakens the question also fails, such as a rewrite that drops a condition or a proxy that turns "describes a safety issue" into "contains the word safety", even when it scores well on the optimizer's own validator. Fixtures make these failures visible: a record that cannot be parsed, a duplicate pair spelled differently, a record on the decision boundary, and a long document whose relevant passage sits at the end.

## When Not to Build a Semantic Pipeline

The shape fits one judgment over many records that a sample can check. Five cases call for something else:

- **Per-record work that needs tools or several reasoning steps**, such as investigating each account through three systems, calls for a bounded agent per record inside the pipeline, or for a different design.
- **A small number of records**, where a person is faster and more accurate than any pipeline worth building.
- **A judgment nobody can sample-check**, since without a reference there is neither a guarantee nor an evaluation.
- **A governed figure**, which comes from the governed computation that Module 06, Structured Data and Semantic Layers describes.
- **A request for main themes or examples**, which a sample or a retrieval answers at a fraction of the cost, as Module 03, Problem Framing and Baselines explains for data work.

## Design Exercise: Three Builds of One Support Report

Take 50,000 support records and one report: classify each record by reason, resolve duplicate references to the same product, extract the evidence for each reported defect, group related cases, compute the counts with code, and produce a report in which every number traces to record identifiers. Build it three ways on identical inputs and acceptance criteria: a general-purpose agent with tools, a fixed batch pipeline with one prompt per step, and a declarative semantic pipeline with a cascade and an optimizer.

Test each build on four changes.

1. **A missed-record fixture.** Twenty records fail to parse or come back NULL. A correct build reports them as failed, and its counts of processed, failed, and skipped records add up to 50,000.
2. **A changed batching or decomposition strategy.** Change the batch size or the chunking. A correct build reports how many row outputs changed, and its report changes only within the stability it measured.
3. **Duplicate product references.** Two spellings of one product and two products with similar names. A correct build merges the first pair and keeps the second apart.
4. **A second execution.** Rerun the whole build. A correct build replays stored outputs where the inputs did not change, reports the spread where it recomputed, and keeps the run that a decision used.

A reviewer can tell the builds apart when each one hands over its coverage counts, its per-operator precision and recall against the human-labeled sample, its agreement with the oracle where it used a cascade, its cost, and the list of records behind every number in the report. A polished summary with no such list fails, whichever build produced it.

## Key Takeaways

**One judgment over many records is a pipeline.** Semantic operators such as filter, map, classify, join, rank, and aggregate make the plan visible and optimizable, while code keeps a status for every record and computes the counts.

**A cascade's guarantee is relative to its oracle.** Thresholds learned on an oracle-labeled sample make a precision or recall target hold with probability 1 - delta, and agreement with the truth needs its own human-labeled sample. LOTUS kept 99.8% of its unoptimized accuracy on fact-checking at 1.7 times the speed, with default targets that held with probability 0.8.

**Rare classes need large samples.** The binomial rule in this lesson cannot skip a single record until the sample holds 59 oracle positives at a 5% miss rate and a delta of 0.05.

**A rewrite can change the answer.** Splitting, gleaning, and merging keys improved published pipelines by 21% to 80%, and an optimizer's choice is only as good as its validator, so the chosen plan is scored on a held-out labeled set.

**Warehouse semantic functions change by release, and their failures can be silent.** Name the operator type, read the current documentation, and count the NULLs a function returns for records it could not process.

**Semantic pipelines vary between runs at temperature 0.** Up to 10.2% of rows changed over five executions in one study, so record outputs, report the spread, and store decision margins.

**Evaluate against two references and account for every record.** Score precision and recall, entity resolution, aggregation, traceability, coverage, cost, and stability, and reject a summary that hides dropped records or a plan that weakened the question.
