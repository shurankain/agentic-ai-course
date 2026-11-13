# Examples are not exhaustive coverage

**Decision.** How to answer a question about every record in a collection: a total, a complete list of matches, a statement that every record meets a condition, or a claim that something is absent.

**Inputs needed.** The universe the answer must cover and the part the system can access, how records are identified, the match condition stated so a reviewer can check one record against it, and the error the answer can tolerate.

**Options.** A code filter when the condition is exact. A governed query when the figure has a defined metric. A per-record pipeline when each record needs a judgment, with a cheap model for clear cases and a stronger model or a person for the rest. A sample with an interval when an estimate is enough. Top-k retrieval returns examples, so it fits only a request for examples.

**Starting experiment.** Enumerate the universe and count it in code, then measure the per-record judgment's recall and precision on a labeled sample before the full pass.

**Evidence that justifies more machinery.** Move from a code filter to a model judgment when the condition cannot be stated exactly, and from a cheap model to a stronger one or a person when the audit shows misses in a category that matters.

**Failure modes.** A top-k result reported as the complete list. A silent cap on results or pages. A running tally in an agent's context, where a skipped or double-counted record leaves no trace. Records the system cannot access counted as absent. "No results" from a search read as proof that nothing exists.

**Required checks.** The answer names the universe and its size. Processed, failed, and skipped counts add up to it. A claim of absence says what was searched, how, and what was out of reach. Counts come from code.

**Where the advice changes.** When the task asks for representative themes or examples, retrieval or a sample with a stated sampling frame is enough, and an exhaustive pass wastes money.

**Activation.** Load it for "find every contract with an uncapped indemnity clause", "how many tickets mention a refund", or "confirm that no record holds a card number". The contrasting case is "what are the main complaints in last quarter's reviews". Leave it unloaded for fetching contract 4471 by identifier.

**Sources.** [Module 03, Problem Framing and Baselines](../../03_AI_Agents_Core/00_Problem_Framing_and_Baselines.md#data-work-governed-figures-and-judgments-over-many-records) and [Module 06, Knowledge Ingestion and Lifecycle](../../06_RAG/07_Knowledge_Ingestion_and_Lifecycle.md#question-contracts-finding-evidence-does-not-prove-completeness). Claims `recursive-language-model-oolong`, `long-context-without-literal-match`.
