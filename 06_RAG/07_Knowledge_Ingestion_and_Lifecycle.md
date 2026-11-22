# Knowledge Ingestion and Lifecycle: From Source Document to Checked Answer

A retrieval pipeline can rank perfectly and still answer wrongly when the passage it found was misread at ingestion, superseded by a later revision, or withdrawn from the person asking. The other Module 06 lessons cover the retrieval side: chunking, embeddings, search, and reranking. Module 18, Enterprise RAG covers access control lists, lineage, and retention, and Module 06, Advanced RAG covers stored versions under Temporal RAG. This lesson follows one document along the whole path, from parsing and provenance to an answer, and back through every derived copy when the source is revised, withdrawn, or deleted. It adds no new retrieval architecture.

The decisions are which parsing path each kind of document needs, what every extracted unit records about its origin, what happens to each derived copy when a source changes or a permission is withdrawn, and what the answer to a given question must cover. The simplest credible baseline has five parts. A manifest lists every source document with its revision, permissions, parser version, and processing status. Extraction is checked on an annotated sample of each document type before anything is indexed. Permissions apply before retrieval. One deletion path reaches every derived store. A freshness objective is written down as a number. Vision-language parsers, change data capture, dependency graphs over summaries and reports, and permissions below the document level earn their place as document types, change rates, volume, and the cost of exposure grow.

## Parsing Quality and Retrieval Quality Are Measured Apart

A retriever returns what ingestion wrote. If optical character recognition (OCR) read a liability cap of 5,000,000 as 500,000, dropped the "not" from "shall not be liable", or separated a table's values from the row that gave their units, a perfect ranking delivers the error intact. OHRBench measured this cascade on 8,561 document images from seven domains with 8,498 question-answer pairs. With text from the best OCR solution it tested, Qwen2.5-VL-72B, the end-to-end F1 score was 31.1, against 36.1 with the ground-truth structured text, a drop of 14%, and the losses were larger at the retrieval and generation stages (Zhang et al., Shanghai AI Laboratory and Peking University, "OCR Hinders RAG: Evaluating the Cascading Impact of OCR on Retrieval-Augmented Generation", ICCV 2025, arXiv 2412.02592 v4). In that study MinerU, Marker, and Nougat could not parse charts at all, and reading order was hardest for the vision-language and end-to-end OCR models.

A wrong value that reaches the context usually becomes the answer. In ClashEval, six models including GPT-4o adopted incorrect retrieved content over their own correct prior knowledge more than 60% of the time, across more than 1,200 questions in six domains, and the less confident a model was in its first answer, the more readily it took the retrieved value (Wu, Wu, and Zou, Stanford, "ClashEval", NeurIPS 2024 Datasets and Benchmarks, arXiv 2404.10198). An answer built on a misread number arrives with a citation, which makes it more convincing than an invented one.

So each stage gets its own measurement on its own fixtures. Extraction is scored on annotated pages, field by field, for the values answers depend on: amounts, dates, names, units, and negations. Retrieval is scored on whether the units holding the answer came back, given correct text. The answer is scored on supported claims and valid citations. An end-to-end score alone cannot say which stage failed. An aggregate character error rate also hides the failures that matter most. On microfilm scans of historical Uruguayan documents, vision-language OCR beat traditional OCR on character and word error rates while adding spurious content and fluent substitutions that changed the meaning, and it distorted named entities at little cost to either rate (Gardella et al., "When Low CER is Not Enough", arXiv 2607.24077 v3, September 2026; preprint).

Every extracted unit, whether a chunk, a table cell, or an extracted field, carries a provenance record that lets a reviewer trace it back:

| Field | Why it is kept |
|---|---|
| Document identity and revision | Separates current text from superseded text and lets a deletion find every copy |
| Origin | The source system and the record or path within it, so a sync can compare the index with the source |
| Permissions | The access rule read at ingestion, with the time it was read, so a stale rule can be detected |
| Timestamps | When the source changed, when its content takes effect, and when it was ingested, three different times |
| Parser and version | Which extraction produced the text, so a parser fix can find every unit it would change |
| Source location | Page, region or cell, and character offsets, so a citation opens on the value it cites |
| Extraction status | Passed, failed, or flagged, with the checks that ran |

Extraction failures are caught before the text counts as evidence. Cheap checks find most of them: a page with ink and no text, text far shorter than the document type's norm, long repeated sequences where a vision model looped, characters from an unexpected script, table rows that do not add up to the printed total, and two parsers disagreeing on a number. A unit that fails is quarantined with its status recorded, kept out of evidence, and counted in every coverage report, as the section on question contracts below requires.

The contrasting case is a born-digital corpus whose text is available from the files themselves, such as an internal wiki in Markdown or HTML. A deterministic parser that reads the file's own structure, the provenance record, and a few spot checks are enough there, and an extraction benchmark adds cost without finding much.

## Hard Documents and the Parser for Each

Parsing quality varies with the traits of a page more than with its file format. A fixture set for a corpus covers each trait that occurs in it, with pages annotated by someone who can read the source:

| Document trait | What goes wrong | Path to test first | What the fixture checks |
|---|---|---|---|
| Born-digital text | Headings flattened, lists merged | A deterministic parser that reads the file's structure | Headings and section paths match the source |
| Multi-column layout | Reading order interleaves the columns | Layout-aware parsing with reading-order detection | A sentence that crosses a column break reads whole |
| Tables with merged cells | Values come loose from their headers and units | Layout-aware table extraction, or a vision-language model on the page image | Each cell's value, row header, column header, and unit |
| Scanned pages | Misread digits, dropped negations, invented text on degraded pages | OCR or a vision-language parser, compared on the team's own scans | Numbers, names, and negations word for word, and a blank page yields no text |
| Charts | No text at all, or a caption standing in for the data | A vision-language reading marked as read from the image, or the chart's source data | Values read from the chart against the underlying data |
| Footnotes, headers, and footers | Page furniture repeated in every chunk, or a footnote cut from the clause it qualifies | Layout-aware parsing that labels page furniture | Each footnote attached to its reference |
| Spreadsheets | Rendered as an image or flat text, losing formulas and sheets | Cells, formulas, and sheet names read from the file format | A computed cell matches its formula, and hidden sheets are accounted for |
| Code blocks | Whitespace and line breaks lost | Extraction that preserves whitespace | The block still parses |
| Mixed languages | Recognition tuned for one language garbles the others | A parser configured per language, or a multilingual model | A sample per language, scored apart |

Four parser paths cover these traits. A deterministic parser reads structure the file already contains: DOCX, HTML, spreadsheets, and PDFs with a text layer. OCR recognizes characters in an image. A layout-aware pipeline combines layout detection, OCR, table structure recognition, and reading order. A vision-language model reads the page image and writes text or structured output directly. Retrieval over page images, as in ColPali (Module 06, Late Interaction Retrieval), skips extraction for search. The reading of values then moves to the answering model, and an exhaustive question still needs extracted records to count.

Which path wins depends on the document type. In OmniDocBench's original study, pipeline tools did better on common documents such as academic papers and financial reports, and on dense pages such as newspapers, where most vision-language models failed. General vision-language models did better on slides, exam papers, handwritten notes, and fuzzy scans, and their low scores came mainly from content missing on dense pages and text hallucinated on pages that were hard to read (Ouyang et al., Shanghai AI Laboratory, "OmniDocBench", CVPR 2025, arXiv 2412.07626). Multimodal models lean on language priors when a degraded image gives too little to read, and write plausible text in place of uncertainty (He et al., "Seeing is Believing? Mitigating OCR Hallucinations in Multimodal Large Language Models", NeurIPS 2025, arXiv 2506.20168). A fixture set therefore includes degraded pages and a blank page, which must produce no text.

Public benchmarks rank the same parsers differently, and two of them come from parser makers: OmniDocBench from OpenDataLab, which also builds MinerU, and olmOCR-Bench from the Allen Institute for AI, which builds olmOCR. Their published tables, read in November 2026, scored five parsers as follows:

| Parser | OmniDocBench v1.6, overall | olmOCR-Bench, overall |
|---|---|---|
| PaddleOCR-VL (0.9B) | 94.18 | 80.0 |
| MinerU 2.5 | 93.04 | 75.2 |
| olmOCR | 85.74 | 82.4 |
| Mistral OCR | 85.66 | 72.0 |
| Marker | 78.44 | 76.1 |

Each benchmark placed its maker's parser above the other maker's. MinerU led olmOCR by 7.3 points on OmniDocBench, and olmOCR led MinerU by 7.2 points on olmOCR-Bench. Versions differed between the tables where they were stated: olmOCR-Bench listed MinerU 2.5.4, olmOCR v0.4.0, and Marker 1.10.1, while OmniDocBench named no olmOCR checkpoint and listed Marker 1.8.2. The scales differ too, since OmniDocBench averages text edit similarity, table structure, and formula scores, and olmOCR-Bench counts passed unit tests, so a column compares only with itself. The tables cannot show whether the reversal comes from tuning toward one's own benchmark or from document mixes that differ. For a reader the consequence is the same: a ranking belongs to its benchmark, its version, and its documents. Size did not decide the result either. PaddleOCR-VL, at 0.9 billion parameters, scored above every general-purpose vision-language model in the OmniDocBench table, the best of which scored 93.70.

Compressing a page into fewer tokens trades fidelity for cost, and one vendor's figures show the scale. DeepSeek-OCR, which encodes a page as vision tokens, reported 97% decoding precision when the page's text needed fewer than ten times as many tokens as its vision encoding, and about 60% accuracy at twenty times (Wei, Sun, and Li, DeepSeek-AI, "DeepSeek-OCR: Contexts Optical Compression", arXiv 2510.18234, October 2025; vendor-run). A pipeline that compresses pages measures fidelity at its own ratio on its own documents.

Open-source parsers changed quickly, so three appear here as dated examples. Docling, started at IBM Research Zurich and hosted by the LF AI & Data Foundation under the MIT license, documented layout analysis, reading order, table structure, OCR for scans, and support for vision-language models (Docling Technical Report, arXiv 2408.09869). MinerU shipped under its own license built on Apache 2.0, whose 2026 text required attribution in online services and a commercial license above set thresholds of users or revenue. olmOCR shipped under Apache 2.0. A license review belongs in parser selection beside the fixture scores.

No public benchmark picks the parser for a private corpus. Thirty to fifty annotated pages per document trait, scored per field and broken down by trait the way OmniDocBench's attribute filters break down its own results, decide more than any leaderboard, and the same set runs again whenever a parser or its version changes.

## What Happens to Every Derived Copy

One source document becomes many artifacts: chunks, embeddings, keyword index entries, extracted tables and fields, summaries, knowledge-graph entities, cached retrieval results and answers, memory items, generated reports, evaluation sets, traces, and backups. A lifecycle design states, for each artifact, what happens on six events:

| Event | What the system does | How a test shows it |
|---|---|---|
| A document is revised | The new revision is traceable, and superseded chunks stop passing as current evidence while staying available as history | A question whose answer differs between revisions gets the new answer for today and the old one for an earlier date, each citing its revision |
| The embedding model or parser changes | Index generations and derived artifacts are identifiable, and rebuilds are controlled and evaluated | Every vector carries its generation, no query compares vectors across generations, and the new generation is scored before the switch |
| A user loses permission | Retrieval and cached answers stop exposing the material within the stated revocation window | After revocation, the questions that used to retrieve the material return none of it, caches included |
| A document is deleted | A deletion with a tombstone reaches every index, cache, summary, and memory item derived from it | After the deletion window, no store returns the document or anything built from it |
| Two sources disagree | The answer keeps the conflict and names the time or authority that applies | A fixture with two conflicting sources gets an answer that states the conflict and the rule that settles it, or says nothing settles it |
| A source becomes unavailable | Derived copies follow a written freshness and availability policy | With the source offline, answers carry a note of their age until the policy's limit, then stop |

Deletion has the longest reach. An embedding counts as a copy of its text: from embeddings alone, Vec2Text recovered 92% of 32-token inputs exactly and recovered full names from clinical notes (Morris et al., Cornell, "Text Embeddings Reveal (Almost) As Much As Text", EMNLP 2023, arXiv 2310.06816). Many stores delete in two steps. The Milvus documentation, read in November 2026, described a delete as a logical mark that hides an entity from search at once, physical removal at a later compaction, and a separate garbage collection that frees the old segments. A backup restores deleted data unless the restore path reapplies tombstones, the records of deletions kept after the content is gone. A model fine-tuned on a document keeps what it learned, and removing that is an open research problem, so revocable material stays out of training sets. Logs, backups, generated reports, and training artifacts each have their own lifecycle and obligations, and removal from a vector collection settles none of them. Module 14, Data Protection covers retention and erasure requests, and Module 18, Enterprise RAG covers lineage and legal holds.

Finding every derived copy requires recording, at build time, what each artifact was built from, because lineage cannot be reconstructed later from an embedding or a summary. One record per artifact and a traversal are enough to start:

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class Derived:
    artifact_id: str
    kind: str              # chunk, embedding, summary, cached_answer, report
    built_from: frozenset  # source revisions or other artifacts it was built from

def affected_by(change: str, artifacts: list) -> list:
    """Every artifact built from the changed item, directly or through other artifacts."""
    found, frontier = {}, {change}
    while frontier:
        hits = [a for a in artifacts
                if a.built_from & frontier and a.artifact_id not in found]
        found.update({a.artifact_id: a for a in hits})
        frontier = {a.artifact_id for a in hits}
    return sorted(found.values(), key=lambda a: a.artifact_id)

# Illustrative lineage around one contract revision
artifacts = [
    Derived("chunk-17", "chunk", frozenset({"contract-4471@rev3"})),
    Derived("chunk-18", "chunk", frozenset({"contract-4471@rev3"})),
    Derived("chunk-90", "chunk", frozenset({"contract-5102@rev1"})),
    Derived("emb-17", "embedding", frozenset({"chunk-17"})),
    Derived("emb-18", "embedding", frozenset({"chunk-18"})),
    Derived("summary-q3", "summary", frozenset({"chunk-18", "chunk-90"})),
    Derived("report-board", "report", frozenset({"summary-q3"})),
    Derived("answer-5521", "cached_answer", frozenset({"chunk-17"})),
]
for a in affected_by("contract-4471@rev3", artifacts):
    print(a.kind, a.artifact_id)
# cached_answer answer-5521
# chunk chunk-17
# chunk chunk-18
# embedding emb-17
# embedding emb-18
# report report-board
# summary summary-q3
```

The traversal finds seven artifacts, and each kind needs its own action. The chunks and embeddings are deleted or rebuilt, the cached answer is dropped, and the summary is regenerated from chunk-90 alone. The board report was already delivered and cannot be recalled from inboxes, so its owner sends a correction. The same records serve a parser fix, which finds every unit the old parser produced, and a revocation, which finds every cache entry and summary that exposed the material.

A change of embedding model or parser creates a new index generation. Vectors from two embedding models live in different spaces, so a query embedded by the new model cannot be compared with chunks embedded by the old one. The new generation is built beside the old, scored on the fixture set and on retrieval questions with known answers, and switched for all readers in one step. The old generation stays until the switch has held for an agreed period, and then it is deleted under the same rules as everything else.

Synchronization with the sources takes three common forms. Polling by modification time is simple and misses deletions, because a deleted document no longer appears in the listing. Event notifications from the source system arrive quickly and can be lost. Change data capture reads a database's transaction log, so it sees inserts, updates, and deletes in order. Whichever form is used, a periodic reconciliation compares the source's full inventory with the manifest and repairs the difference. Reprocessing is keyed by document identity and revision, so a repeated event changes nothing (Module 03, Durable Execution and Side Effects covers idempotent handling).

Freshness is written as an objective: the longest acceptable delay between a change at the source and its visibility in answers, per document class. An illustrative set for a support assistant makes 99% of pricing changes visible within one hour, revocations and deletions within 15 minutes, and everything else within a day. It is measured with canaries, known edits made at the source and timed until answers reflect them, and like any other objective it spends an error budget (Module 13, Reliability Engineering for Agents). A document untouched for a year may still be correct, so the staleness signal is the gap between the source's current revision and the indexed one, never the age of the document.

When two sources disagree, the system keeps both and the answer says so. Models left to resolve conflicts on their own handle them badly. On WikiContradict, 253 human-annotated instances of contradictions that Wikipedia editors had flagged, every model tested struggled to produce answers that reflected the conflict when given both passages, especially when the contradiction was implicit (Hou et al., IBM Research, NeurIPS 2024 Datasets and Benchmarks, arXiv 2406.13805). Authority and time therefore live in metadata and rules: which source governs, such as the signed contract over the FAQ, and which revision applies on the date the question asks about, judged by its effective date rather than its ingestion date. When a rule settles the conflict, the answer names the rule. When none does, the answer presents both sources with their dates.

A source that goes offline leaves its derived copies behind. A written policy per document class says how long they may still be served, with a note of their age, and when they stop being served at all.

## Permission-Sensitive Retrieval

Permission checks belong before retrieval. An authorized search space is the set of units a user may read, computed for the request and applied inside the search, so nothing outside it is scored. Filtering after retrieval removes forbidden results from the final list, and by then their text has passed through every earlier stage.

A late filter also shrinks results without notice. In an illustrative case, a user who may read 2% of a corpus runs a top-50 search. If the permitted chunks were spread evenly through the ranking, filtering would leave one on average, and none about 36% of the time. Real rankings correlate with permission, since people mostly search their own team's documents, which helps on some queries and hurts on others. Either way the user sees a short answer with no sign that the search ran mostly over documents they cannot open.

Before a late filter runs, restricted text can reach:

- a reranker, including one hosted by an external provider that receives the candidate text
- the answering model, whose context the user may be able to extract
- a retrieval or response cache shared across users
- a citation preview or snippet built from the candidate
- a trace or log that records retrieved text
- an evaluation set sampled from production traffic

Instructions to the model do not protect what is already in its context. Zeng et al. showed retrieval-augmented systems leaking their private retrieval databases under both targeted and untargeted prompting (Findings of ACL 2024, arXiv 2402.16893). Whatever reaches the context can reach the user, which is why the boundary sits before retrieval.

Caches need the permission scope in their key. A response cache keyed by query text alone serves one user's answer to a colleague who may not read its sources. Each cache entry records the scope it was computed under, or the documents it used, and a revocation or deletion invalidates every entry built from the affected documents, found through the same lineage records. A shared cache is also a channel: timing differences in the key-value caches and semantic caches of serving systems let an adversary infer other users' prompts (Song et al., "The Early Bird Catches the Leak: Unveiling Timing Side Channels in LLM Serving Systems", accepted at IEEE Transactions on Information Forensics and Security, arXiv 2409.20002 v5).

Revocation has a latency, and the stated policy names it. A group change in the directory reaches the index's permission metadata at the next sync, and a cached answer lives until it expires or is invalidated. A test revokes one user's access, repeats the questions that used to retrieve the material, and measures the time until none of them does, caches included.

Two details from Module 18, Enterprise RAG apply here as well. A "not found" that differs from "access denied" reveals that a document exists, and a document whose sections carry different classifications needs permissions on its units. A coverage report that counts inaccessible documents also reveals their existence, so the policy decides whether the answer states that count or states its scope as "documents you can access".

The contrasting case is a corpus every user may read in full, such as public product documentation. Permission filtering adds nothing there, while the deletion and freshness paths still matter.

## Question Contracts: Finding Evidence Does Not Prove Completeness

Before choosing between retrieval, long context, and a pass over every document, state what the answer must cover. Six question contracts recur, each with its own coverage requirement and evaluation:

| Question contract | Required coverage | How to evaluate |
|---|---|---|
| Find supporting evidence | Enough relevant evidence for the claim | Supported-claim accuracy and valid source locations |
| Answer a specific fact | The authoritative record that applies, at the right time, that the user may read | Exactness, authority, effective time, and access checks |
| Find every matching instance | All relevant units of the declared corpus | Recall, with coverage accounting that includes parse failures |
| Compare all alternatives | A defined candidate set judged on the same criteria | Missing-option checks and consistent treatment |
| Confirm absence | A defined search universe and a procedure adequate for it | Evidence that the procedure covered the universe, with residual uncertainty stated |
| Monitor change | Comparable source states over time | Change detection, freshness, and invalidation |

When the specific fact is a figure computed from tables, such as revenue for a period, the authoritative record is a governed computation, which Module 06, Structured Data and Semantic Layers covers.

"No matching result was retrieved" does not establish "no matching item exists". The first describes one search over one scope. The second is a claim about a universe, and it holds only when the universe was enumerated and every unit examined, or examined by a procedure whose miss rate was measured. Module 03, Problem Framing and Baselines states the general rule for totals, complete lists, and claims of absence, and the contracts above apply it to documents.

Exhaustive analysis of documents keeps an input manifest, one row per document with its status: processed, failed, unsupported, or inaccessible. The answer reports the counts, and they add up to the manifest, as in "19 contracts with uncapped indemnity among 332 processed, with 5 scans that failed OCR and 3 password-protected files listed below". Parsing a document and interpreting it correctly are separate events, so a processed document can still be misread, and the extraction audit's error rate per document trait goes into the report beside the counts.

Aggregating a whole corpus inside one context can fail even when the text fits. On OOLONG-Pairs, a task that needs nearly every pair of entries, base GPT-5 scored 0.1 F1 at 32K tokens, while a recursive language model built on it, which kept the input in a Python REPL and called smaller models over parts of it, scored 58.0 at recursion depth 1 (Zhang, Kraska, and Khattab, MIT CSAIL, "Recursive Language Models", arXiv 2512.24601 v3, May 2026; preprint). Replications found recursion hurt on lookups and on other tasks whose inputs fit in context, so recursion is a candidate for aggregation, measured against a code pass over extracted records, and never a default. Module 02, Context as Computation gives the replications and the limits a recursive run needs.

Fixtures for these contracts hide the only relevant clause where pipelines fail: in a footnote, in a chart label, in a scanned appendix, or in a late revision that supersedes the main text. Each fixture tests the declared contract, so a find-every question fails if one hidden instance is missing, however good the rest of the list.

The contrasting case is a request for evidence or examples, such as "show me how our contracts usually word the indemnity clause". Retrieval with citations meets that contract, and a pass over every document spends money the question does not need.

## Worked Example: A Supplier-Contract Repository Over One Quarter

This example is illustrative, with invented figures chosen to show the checks.

A procurement team keeps 340 supplier contracts: 260 born-digital PDFs and 80 scans, many with scanned appendices that hold the liability schedules. Access follows business units, and terminated contracts are kept for a fixed period after termination and then deleted.

Before indexing, the team annotates 60 pages: 20 born-digital, 20 scanned, and 20 with tables. Every liability cap on the born-digital pages is extracted correctly. On the scans, 17 of 20 are right, with two misread digits and one dropped "not". Tables keep units attached to their values on 18 of 20 pages. The team routes scans through a vision-language parser, has a second parser read every monetary value on scanned pages, and queues disagreements for a person. The 5 scans that yield no usable text at all are marked failed in the manifest.

The first exhaustive question asks which contracts have uncapped indemnity. A top-20 retrieval returns 11 matches, a list that looks complete. The pass over the manifest processes 332 contracts, with 5 failed scans and 3 password-protected files marked unsupported, and finds 19 matches among the processed ones, so the retrieval list had 58% recall. The answer reports 19 matches in 332 processed contracts and lists the 8 it could not examine.

In the second month, an amendment rewrites the liability clause in 14 contracts. The lineage records find the superseded chunks and embeddings of all 14, plus 3 summaries, 1 board report, and 41 cached answers. The new revisions are indexed, the old ones stay as history for questions about earlier dates, the summaries are regenerated, the cached answers are dropped, and the board report's owner sends a correction.

In the third month, a manager moves from procurement to sales. The directory sync runs every 30 minutes and the revocation objective is 15 minutes, so the team switches the sync to the directory's change events. The revocation test then finds a gap the sync could not close: the response cache, keyed by query text with a six-hour expiry, still served the manager an answer built from procurement-only contracts. The cache key gains the user's permission scope, and revocations now invalidate entries through the lineage records.

At quarter end, a contract reaches the end of its retention period. Its deletion reaches the chunks, embeddings, keyword index, caches, and one summary, which is regenerated without it. The vector store hides the entity at once and removes it at the next compaction, and the backup restore procedure reapplies tombstones. The board report from the previous quarter cited the contract. Reports follow their own retention rule, so the report's owner decides what happens to it, and the deletion record captures that decision.

## Design Exercise: One Corpus, Three Contracts, and a Revocation

Assemble a corpus of 50 to 200 documents with an annotated answer key: born-digital text, scans with tables, at least one chart whose values matter, footnotes that qualify clauses, and two revisions of one document. Hide the only relevant clause for one question in a footnote, for another in a chart label, for a third in a scanned appendix, and for a fourth in the later revision.

First, answer three questions against the same source set with four candidates: direct context where the corpus fits, indexed retrieval, programmatic inspection with code over extracted records, and bounded recursive processing with a shared budget. The questions are a local fact, a comparison across documents, and an exhaustive extraction. Every answer needs traceable support, the exhaustive answer accounts for every unit in the manifest with partial processing visible, and the recursive candidate stops within its budget on a deliberately hard case. No candidate is declared the winner in advance.

Second, score extraction from the scans, tables, and chart against the annotations, with parsing errors, interpretation errors, and calculation errors counted apart. A correct total computed over wrong supporting values fails, and every value cites its page and region.

Third, change the sources: publish the later revision, revoke one user's access, and delete one document. Report which artifacts each event reached, how long each took against a freshness objective written before the exercise, and what the revoked user could still see at each check.

A reviewer can tell the design works when the exhaustive answer's counts add up to the manifest, each hidden clause is found or reported as not examined, no answer after the revision cites the superseded text as current, the revoked user receives nothing from the index, caches, previews, or traces after the stated window, and the deleted document survives only where a written retention rule keeps it, with that rule named.

## Key Takeaways

1. **Measure parsing, retrieval, and answers apart.** A retriever returns what ingestion wrote. On OHRBench, text from the best OCR solution gave an end-to-end F1 of 31.1 against 36.1 for ground-truth text, and in ClashEval models adopted wrong retrieved values over correct knowledge more than 60% of the time.
2. **Every extracted unit carries its provenance.** Document identity, revision, origin, permissions, three timestamps, parser version, source location, and extraction status let a citation open on its value and a deletion find every copy.
3. **Choose the parser per document trait, on your own pages.** Pipeline tools did better on common and dense documents and vision-language models on slides, handwriting, and fuzzy scans. Each of two maker-run benchmarks placed its maker's parser above the other maker's, so an annotated fixture set decides.
4. **Catch extraction failures before text becomes evidence.** Pages with ink and no text, looped output, unexpected scripts, tables that do not add up, and parsers that disagree on a number send a unit to quarantine, and quarantined units count in coverage.
5. **Every derived copy needs an answer for six events.** Revision, a new embedding model or parser, revocation, deletion, conflict, and an unavailable source each need a defined behavior and a test, and lineage recorded at build time finds the copies.
6. **Deletion from a vector collection settles nothing else.** Embeddings can be inverted back to text, stores delete logically before physically, backups restore what tombstones do not reach, and logs, reports, and training artifacts have their own lifecycles.
7. **Freshness is an objective measured from the source change.** Write the acceptable delay per document class, measure it with canary edits, and read staleness as the gap between the source revision and the indexed one.
8. **Permissions apply before retrieval.** A late filter lets restricted text reach rerankers, external models, caches, previews, and traces, and it shrinks results without notice. Caches carry the permission scope in their key.
9. **State the question contract before the architecture.** Supporting evidence, a specific fact, every instance, all alternatives, absence, and change each need different coverage, and "no matching result was retrieved" never establishes that nothing matches.
