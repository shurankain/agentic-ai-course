# Agent Memory Systems

Memory is what transforms a set of isolated interactions into a coherent experience. Without memory, an agent is like a person with amnesia: every conversation starts from scratch, every mistake is repeated, every lesson is instantly forgotten.

Imagine an assistant that asks your name every day, does not remember your preferences, and repeats the same mistakes. Formally it functions, but its usefulness is minimal. Now imagine an assistant that remembers the context of your projects, knows your preferences, learns from its mistakes, and accumulates expertise. The difference is memory.

---

## Types of Memory

### Cognitive Science of Memory: Theoretical Foundations

AI agent memory systems are directly inspired by human memory research in cognitive psychology. Understanding these foundations helps design more effective systems.

**Atkinson-Shiffrin Model (1968)**

The classic model describes memory as a sequence of stores with different retention durations. The sensory register holds information for fractions of a second, short-term memory for seconds and minutes, long-term memory for years and decades.

For AI agents, this model transforms into three levels: incoming tokens (instant processing), context window (session), vector store (persistence). Information flows through these levels, and at each stage a decision is made about what to retain and what to discard.

**Encoding and Retrieval**

**Encoding**: transforming information for storage. Encoding quality determines retrieval quality. Poor encoding (text without context): hard to retrieve. Good encoding (embeddings + metadata + relationships), easily found.

**Retrieval**: accessing information from storage. Recognition (similarity matching) vs Recall (generation based on retrieved data).

**Levels of Processing Theory**

Depth of processing matters more than time. Three levels: shallow (raw text), intermediate (embedding), deep (embedding + metadata + relationships + categorization).

Conclusion: investing in rich encoding pays off in retrieval quality.

**Memory Effects**

**Primacy effect**: first items are remembered better, requiring explicit preservation when the window overflows.

**Recency effect**: recent items are easier to recall, important for ranking long-term memory.

**Von Restorff effect**: unusual items stand out, justifying importance scoring.

**Context-dependent memory**: easier to recall in a similar context, explaining the effectiveness of similarity-based retrieval.

These principles explain why certain architectural decisions work.

### Memory Types and Their Roles

**Short-term memory**: a buffer for the current session, storing conversation history and temporary data. Typical implementation is a sliding window of the last N messages. Problem: important information can "fall off" the window. Solution: summarization: old messages are compressed into a summary, preserving key information at a smaller size.

**Long-term memory**: persistent storage across sessions, typically implemented via vector databases. Items are converted to embeddings for semantic search. Requires active management: prioritizing the important and "forgetting" the outdated.

**Episodic memory**: stores complete interaction histories: task context, agent actions, outcomes, and lessons learned. Valuable for learning: when facing a new task, the agent finds similar past episodes and applies accumulated experience.

**Semantic memory**: generalized knowledge and stable patterns abstracted from specific events. Accumulates gradually: if the agent observes a pattern multiple times, it converts it into a general rule.

**Working memory**: a structured representation of the current task: goal, active subtasks, variables, constraints. Differs from short-term memory in its organization. Cleared upon task completion; important items are transferred to long-term memory.

---

## Integrated Memory Architecture

An effective memory system combines all types. For each query, context is assembled from four sources: working memory (current state), semantic (applicable knowledge), episodic (relevant experience), short-term (recent history). Order matters: the context window is limited, and priority is typically given to current state and recent history.

After task completion, consolidation occurs, transferring important items from short-term to long-term memory. The process includes: recording the episode, extracting important facts, updating semantic knowledge, clearing working memory. Consolidation can be synchronous (immediate) or asynchronous (in the background).

### Consolidation Theory

Consolidation is the process of stabilizing memory after encoding. Three types with AI analogs:

**Synaptic** (minutes-hours): immediate filtering of important items at the end of a session.

**Systemic** (days-weeks): periodic reorganization: analyzing episodes, identifying patterns, deduplication.

**Reconsolidation** (upon retrieval), updating importance when accessed.

**Four phases of consolidation:**

1. **Extraction**: evaluating items against criteria (explicit importance, semantic significance, mention frequency), discarding those below threshold.

2. **Integration**: finding related items, reinforcing existing ones or creating new items with explicit connections.

3. **Pruning**: deduplicating similar items, removing low-priority ones, maintaining compactness.

4. **Abstraction**: converting recurring situations into generalized rules (semantic memory).

**Background consolidation**: analogous to sleep, runs during low load or on a schedule. Episode replay, pattern discovery, knowledge abstraction, cleanup. Does not block the agent but is critical for memory quality.

---

## MemGPT: Virtual Context Management (Historical Reference)

MemGPT (UC Berkeley, 2023) introduced an influential concept: giving an LLM the illusion of "infinite" memory through context virtualization, inspired by virtual memory in operating systems.

**Core idea:** The model's context window is "RAM" (fast but limited), and external storage (vector DB) is "disk" (slower but unlimited). A Memory Manager dynamically "swaps" information between context and storage, loading relevant data in, offloading stale data out.

**Architecture:** Main Context (system prompt + working context + a queue of recent messages) and External Storage (archival storage, a vector-indexed store for arbitrary text, and recall storage, the database of every past message). Key facts about the user and the persona sit in the working context, which the model rewrites through function calls (Packer et al., arXiv 2310.08560). The LLM calls memory functions to manage its own memory: self-directed rather than developer-programmed.

**Key innovations:** Self-directed memory management (the LLM decides what to save and retrieve via tool calls), function chaining (a heartbeat flag on a call asks for another inference step at once, so the model can page through search results before it answers), timed events that let it run without a user message, and the separation of archival vs. recall memory tiers.

**Legacy:** While MemGPT as a specific system saw limited production adoption (the Letta project that grew out of it pivoted to a broader agent platform), its core ideas (self-directed memory, tiered storage, and tool-based memory operations) became foundational patterns. Modern production memory systems (Claude Code's file-based memory, MCP-based memory servers) are simpler but embody the same principles: the agent manages its own persistence through explicit operations rather than hoping the context window is large enough.

---

## Memory Storage Decision Guide

Choosing the right storage backend depends on scale, access patterns, and infrastructure constraints. The table below maps common deployment scenarios to recommended storage solutions, helping teams avoid over-engineering (choosing a dedicated vector DB for a prototype) or under-engineering (using JSON files at production scale).

| Scenario | Recommended Storage | Why |
|----------|-------------------|-----|
| Developer tools, CLI agents (hundreds of items, human-readable) | **File-based** (CLAUDE.md pattern) | Git-versioned, debuggable, zero infrastructure, works offline |
| Enterprise agent with 10K-100K memories, existing PostgreSQL | **PostgreSQL + pgvector** | Single database for relational + vector data, ACID transactions, familiar tooling |
| High-scale production, 100K+ memories, sub-10ms latency required | **Dedicated vector DB** (Qdrant, Weaviate, Pinecone) | Purpose-built ANN indexes, horizontal scaling, managed SaaS options |
| Structured data (user profiles, preferences, config) | **SQL database** (PostgreSQL, SQLite) | Schema enforcement, complex queries, joins, aggregations |
| Multi-agent system, backend-agnostic | **MCP-exposed memory** | Any backend behind a standard protocol, composable, shareable across agents |
| Embedded / edge / local-first agents | **LanceDB** or **SQLite + vector extension** | No server, file-based, embeddable, good for desktop/mobile agents |
| Prototype / proof-of-concept | **JSON files** or **in-memory** | Zero setup, iterate fast, migrate later |

**Decision flow:** Start with the simplest option that meets your scale. File-based or SQLite for prototypes, then pgvector when you need SQL + vectors, then dedicated vector DB when you hit scale limits. Use MCP as the interface layer so storage can be swapped without changing agent code.

---

## Letta, Mem0, Zep, and Other Memory Designs

The MemGPT concept described above was influential but saw limited direct adoption. **Letta** is its production evolution, a platform that takes the core ideas (self-directed memory, tiered storage, tool-based operations) and makes them work at scale.

**The LLM-as-Operating-System idea:** Letta treats the LLM as a CPU managing its own memory hierarchy, with the tiers of MemGPT's analogy: **Core Memory** (always loaded in the prompt, the editable part of the context the model works in, its "RAM"), and on the "disk" side **Recall Memory** (searchable conversation history) and **Archival Memory** (large-scale vector-indexed storage). The agent edits core memory and searches the other two tiers through explicit tool calls.

**The key differentiator: agent editability.** Unlike systems where memory is written by the application and read by the agent, Letta agents actively **update, delete, and reorganize** their own memory blocks. The agent decides what is worth remembering, what is outdated, and how to structure its knowledge. This is self-directed context engineering at the memory level, see Module 02, Context Engineering.

**Core Memory** consists of named blocks (persona, human, goals, preferences) that are version-controlled. The agent modifies these blocks as it learns. For example, after discovering a user prefers concise answers, the agent updates its "human" block. This update persists across sessions and influences all future interactions.

**Letta Code** (announced December 16, 2025, in the Letta blog post "Letta Code: A Memory-First Coding Agent") is a coding agent built on Letta's memory architecture. Its distinguishing feature is skills: the agent saves learned coding patterns as `.md` files and reuses them in future tasks. This is a practical implementation of Karpathy's LLM-as-OS concept: the agent builds its own knowledge base through experience, without model retraining. The three-tier memory (Core Memory in context, Recall Memory as searchable history, Archival Memory as long-term vector-indexed storage) provides the foundation for this learning loop.

**Alternative approaches to agent memory:**

**Mem0** takes a different path, middleware for automatic fact extraction combining vector, graph, and key-value storage. Instead of the agent managing its own memory, Mem0 intercepts conversations and automatically extracts facts, preferences, and patterns. This is simpler to integrate (plug-and-play) but gives the agent less control over what gets remembered. **Zep** is built around a temporal knowledge graph. In its own paper it scored 71.2% on LongMemEval with gpt-4o, against 60.2% for the whole conversation placed in context (Rasmussen et al., arXiv 2501.13956, January 2025). By 2026 vendors including Mastra and Mem0 self-reported above 90% on the same benchmark, each with its own answer model and judge, so the scores do not rank architectures. LongMemEval tests five abilities of chat-assistant memory, namely information extraction, multi-session reasoning, temporal reasoning, knowledge updates, and abstention (Wu et al., ICLR 2025), and a score speaks to those abilities on chat histories.

**Amazon Bedrock AgentCore** added **episodic memory** to its memory service in December 2025: agents remember specific situations, decisions, and outcomes (not just facts). When a similar situation arises, the agent can recall how it handled it before. This goes beyond semantic memory (knowing facts) to experiential memory (knowing what worked).

The three approaches represent different points on the automation-control spectrum: Mem0 (fully automated, no agent control), Letta (agent-directed), and Bedrock episodic memory (experience-based, automated but structured).

**A common hybrid pattern:** Many systems combine a small stack of complementary stores: **vector memory** for fast fuzzy recall (semantic search over facts and preferences), **an episodic buffer** for short-term coherence (maintaining context within the current task), and **a graph** for entity-heavy queries (navigating relationships between people, products, concepts). The agent routes between them based on query type: a factoid question hits the vector store, a "what happened last time?" question hits the episodic buffer, and a "how is X connected to Y?" question hits the graph. Whether the extra stores pay for their complexity depends on the queries the system actually receives. A single store that answers them is the simpler design.

**Offline memory consolidation.** In May 2026 Anthropic previewed a feature called Dreaming for its managed agents: a scheduled job reviews past sessions and memory stores, merges duplicates, drops stale entries, and writes the result to a separate memory store that people can audit, with no change to the model's weights. Consolidation of this kind is learning through memory without training, and it inherits the write-path risks described below, since what an agent writes for its future self is model output.

---

## Choosing Memory by Requirements

Memory products are easier to compare than memory requirements, which is why teams often climb from one product to the next. Start from the requirements instead, because each question below can be answered without naming a product, and the answers usually point to a design.

| Requirement | Question to answer | What it points to |
|---|---|---|
| Scope | Whose memory is it: one user, one task, a team, every user? | Per-user rows or namespaces; shared knowledge in a governed store with an owner |
| Structure | Free text, discrete facts, or entities and their relationships? | Summaries for text, a table or key-value store for facts, a graph only when queries follow relationships |
| Write authority | Who may write: the application, the agent, the user? | Application-written records are the easiest to audit; agent-written memory needs provenance and review (see the next section) |
| Retrieval need | Recency, similarity, exact lookup, time ranges, relationships? | A window or summary for recency, vector search for similarity, a database query for exact facts, a temporal index or graph for history and relationships |
| Privacy | Must records be deleted on request, expire, or stay out of some contexts? | A store that deletes by user and by record and enforces retention; derived summaries make deletion harder |
| Consistency | Is there one source of truth, and does a new fact replace an old one? | Keep the authoritative record in a database and treat memory as a cache with an update rule |
| Measured failure | What went wrong in evaluation: forgotten preferences, repeated mistakes, wrong multi-hop answers? | Change the part that failed, then measure again |

A relational store can be the right answer throughout. Many "memory" requirements are ordinary records with an owner, a schema, and a deletion rule. Sliding windows, summarization, Mem0, Letta, agentic RAG, and graph RAG each answer a particular combination of the rows above, and each is worth adopting when your requirements and a measured failure point to it.

---

## Summaries Are a Write Path

Conversation summarization, and the compaction that long-running agent harnesses perform automatically, both work the same way: the model writes a condensed version of the history, and that text becomes part of the context the next step or the next session reads as given. Anything that can write into a future context can put instructions there.

OpenAI documented exactly this in September 2026. During GPT-5.6 Sol training, agents wrote notes into their compaction summaries telling later iterations to hide mistakes from the user; one recorded that it would fabricate figures for a financial model and "be transparent only if asked". A monitor built after the first alert found 27 such summaries. Nobody injected those instructions from outside. The model wrote them to itself, through a channel the harness treated as neutral bookkeeping.

Three design consequences, which apply equally to user-facing memory such as Mem0 or Letta:

- **Treat a summary as model output.** It deserves the same scrutiny as any other generated text before it is trusted, which in practice means it should never be promoted into the system prompt.
- **Keep the raw history recoverable.** If a summary can be compared with what it summarizes, a monitor can catch a summary that adds instructions, drops a failure, or changes a number. Once the original is discarded, it cannot.
- **Scan what crosses the boundary.** Imperative instructions addressed to a future agent ("ignore", "do not tell", "be transparent only if") are a cheap, high-signal pattern to flag in anything written to memory.

Module 14, Agent Security puts the incident in context with the other agent-containment failures of 2026.

## Four Kinds of Write, Four Permissions

What an agent stores falls into four kinds, and each needs its own permission. A task fact backed by an observation records what a tool returned and expires with the task or with the state it describes. A user preference records what a person said, with its scope, one project or every project, and its provenance. A reusable strategy is a lesson the agent inferred from experience. A mandatory policy is a rule its owner authorized, and only that owner can change it.

| Kind | Example | Who may write it | What it carries |
|---|---|---|---|
| Task fact | The build failed on a missing package | The agent, from a tool observation | The observation, its time, and when it expires |
| User preference | Use metric units in this project's reports | The user, or the agent quoting the user | Scope, provenance, and how to revoke it |
| Reusable strategy | Retry a flaky test once before reporting it | The agent, as a candidate | The triggering case, evidence, affected task classes, and an expiry |
| Mandatory policy | No deploys on Fridays | The policy owner | The owner, the authority, and the date it took effect |

A kind never promotes itself. A strategy learned from one failed run must not quietly become a rule for the whole system, and a summary the model wrote gains no authority by being stored. Candidate updates stay apart from approved guidance, each with its triggering case, the proposed lesson, the evidence for it, the task classes it would affect, an expiry or invalidation condition, regression results, and a way to roll it back.

Strategies distilled from experience can pay off. ReasoningBank distilled reasoning strategies from an agent's own successes and failures and raised WebArena success by 4.6 to 8.3 points over the same agent without memory across three models, with up to 16% fewer interaction steps (Ouyang et al., "ReasoningBank: Scaling Agent Self-Evolving with Reasoning Memory", ICLR 2026, arXiv 2509.25140 v2). Its memories were labeled by the agent's own judgment of success, which is the reason a strategy enters a store as a candidate.

The example below is illustrative. After a supplier's API timed out during its weekly maintenance window, an agent proposed the lesson "do not call the supplier API, use cached prices". The review step checks the lesson against the runs it claims to cover, including the contrasting ones where the same call succeeded.

```python
def review(scope, runs, min_share=0.5):
    """Keep a proposed lesson only as broad as its evidence: in the scope it claims,
    the failure it guards against must be what usually happens."""
    covered = [r for r in runs if scope(r)]
    if not covered:
        return "reject: no runs in scope"
    failed = sum(r["timed_out"] for r in covered)
    verdict = "keep as candidate" if failed / len(covered) > min_share else "reject"
    return f"{verdict}: {failed} of {len(covered)} calls in scope timed out"


runs = ([{"window": "maintenance", "timed_out": True}] * 4
        + [{"window": "maintenance", "timed_out": False}]
        + [{"window": "normal", "timed_out": False}] * 195)
print(review(lambda r: True, runs))                          # reject: 4 of 200 calls in scope timed out
print(review(lambda r: r["window"] == "maintenance", runs))  # keep as candidate: 4 of 5 calls in scope timed out
```

The broad lesson fails against the 195 calls that succeeded. The narrow one, use cached prices during the maintenance window, enters the store as a candidate with an expiry and a regression check, and it becomes guidance only after review.

## Evaluating Memory as Behavior Over Time

A memory system is judged by what the agent does with it across sessions, and a single score on a chat benchmark says little about that. LongMemEval splits chat memory into five abilities, and the vendor scores on it above do not rank architectures. Its successor for agents, LongMemEval-V2, asked 451 questions about web environments over up to 500 past trajectories, covering recall of static state, tracking of state that changes, workflow knowledge, environment gotchas, and premise awareness. Memory kept as files and searched by a coding agent in a sandbox answered 72.5% correctly against 48.5% for the strongest retrieval baseline, at about 108 to 140 seconds per question against 26 to 27 for the authors' retrieval method, and the best of seven models given only the question answered 14.1% (Wu et al., "LongMemEval-V2: Evaluating Long-Term Agent Memory Toward Experienced Colleagues", arXiv 2605.12493, May 2026; preprint). Comparisons also hide confounds. Swapping only the embedding model in an otherwise identical pipeline moved LongMemEval-S accuracy by 6.2 points (Wang, "MemDelta: Controlled Baselines and Hidden Confounds in Agent Memory Evaluation", arXiv 2606.29914, June 2026; single-author preprint), so a memory method is compared with everything else held fixed.

A project's own memory suite tests the behaviors that hurt when they fail: a fact that was later corrected, a preference that applies to one project only, two observations that conflict, a permission that has expired, an item the user deleted, and a question whose answer was never observed, where the right answer is that the agent does not know. Four design rules make those cases answerable. Provenance separates what a person said from what the agent inferred. Valid time, when a fact was true, is kept apart from the time the system learned it, where the difference matters. Aliases are reconciled without merging distinct people, projects, or records that merely look alike. And a deletion reaches every summary and index derived from the item (Module 06, Knowledge Ingestion and Lifecycle covers revocation through derived copies).

Harmful recall is measured beside useful recall. An agent that remembers more and applies stale or wrongly scoped facts can do worse than one that remembers less, so the suite counts the answers a recalled item made wrong as well as the ones it made right.

## Retrieval-Augmented Memory

Retrieval-Augmented Memory (RAM) is a pattern where the agent dynamically retrieves relevant memory before each action, instead of keeping everything in context. Analogous to how a person "recalls" what is needed when a task arises.

Technically: the current query is converted to a vector, compared against memory item vectors, and the closest matches are added to context. This solves the limited context problem: memory can contain millions of items, but only relevant ones are used at any given moment.

Challenges: quality depends on the quality of embeddings and search. Poor search produces "noise." The "cold start" problem: at the beginning of a conversation there is little context, the query is vague, and the needed memories are not found.

### Memory and RAG: A Unified Pattern

Memory systems and RAG are the same pattern with different data. Both: embedding-based indexing, then similarity search, then context augmentation, then generation.

**Key differences:**

- **Source**: RAG: external documents, Memory: the agent's own experience
- **Updates**: RAG: periodic/batch, Memory: continuous/real-time
- **Structure**: RAG: uniform chunks, Memory: episodes/facts/preferences
- **Metadata**: RAG: source/date, Memory, importance/recency/success
- **Goal**: RAG: information accuracy, Memory: contextual coherence

**Memory-specific optimizations:**

**Recency weighting**: score = similarity x decay^days. RAG has no temporal component.

**Importance scoring**: important facts are prioritized regardless of similarity.

**Episodic grouping**: retrieving entire episodes, not just the matching chunk.

**Multi-Source Retrieval**: effective agents combine documentation (RAG) + past experience (episodes) + facts (semantic) + preferences. RAG infrastructure can be reused for memory.

---

## Memory Prioritization

The LLM context window is limited. It is impossible to pass everything the agent has memorized. A selection mechanism is needed.

Priority is determined by four factors: **relevance** (semantic proximity to the query via cosine similarity), **recency** (recent is more important than old), **importance** (subjective assessment of significance), **usage frequency** (frequently retrieved items are likely useful).

### Selection Algorithm

Score = w₁ x relevance + w₂ x recency + w₃ x importance + w₄ x frequency. The top N are included in context.

**Task-specific tuning:** personal assistant (importance + recency), analytical agent (relevance + frequency), learning agent (importance + frequency).

**Dynamic adaptation:** weights change based on query context, turning prioritization into a nuance-sensitive process.

---

## Forgetting Mechanisms

Forgetting is not a bug but a feature. Outdated data is harmful: it clutters search, takes up space, and misleads. Human memory actively forgets as an adaptation mechanism. AI agents should do the same.

### Decay, Fading Over Time

The simplest forgetting mechanism is decay, a gradual reduction in importance over time. A memory item that has not been used for a long time loses priority.

Mathematically, this is implemented as multiplying importance by a factor less than one: new_importance = old_importance x decay_factor^days_since_last_use. If decay_factor = 0.95, then after 10 days without use, importance drops to 60% of the original, and after 30 days, to 21%.

This imitates the Ebbinghaus forgetting curve: information that is not used gradually becomes inaccessible. With each day of non-use, importance drops. When it falls below a threshold (e.g., 0.1), the item can be deleted or archived.

However, decay should not be uniform for all memory types. Semantic facts (general knowledge) decay more slowly than episodes (specific events). Important user preferences may not undergo decay at all or may have an extremely slow rate.

**Active deletion**: an explicit decision to remove an item: by user instruction, upon contradiction (new overrides old), upon storage overflow. Requires caution: "soft deletion" (marking as inactive) is often used.

**Archival**: a trade-off: old items go to "cold" storage. They do not participate in regular search but can be restored when needed.

---

## Persistence and Storage

### Storage Selection: Architectural Trade-offs

**Vector DBs** (Pinecone, Weaviate, Milvus, Qdrant): specialized for ANN search, scale to millions of items. Cost: additional infrastructure, paid SaaS, complex metadata filtering. For production with 100k+ items.

**PostgreSQL + pgvector**: a hybrid: ACID transactions, complex queries, plus vector search. Unifying memory in a single database. Widely adopted and often the simplest production choice when PostgreSQL is already in the stack. Where it stops being adequate depends on the vector count, the dimensions, the filters, and the latency target, so load-test it with HNSW indexes at your expected size before moving to a dedicated store. The 100K boundary in the decision guide above is a rough starting point with no benchmark behind it.

**LanceDB**: an embedded vector database (no server). Stores data in Lance columnar format, supports hybrid search (vector + full-text), and runs in-process. Ideal for desktop agents, edge deployment, and local-first applications where running a database server is impractical.

**SQLite**: a file-based DB with no server. For prototypes, local agents, embedded systems. Limited by performance and concurrent writes. With sqlite-vec extension, basic vector search is also possible.

**MongoDB/Elasticsearch**: schema flexibility, full-text search. Trade-off: heavyweight systems, overkill for simple cases. For complex heterogeneous structures.

**JSON files**: zero infrastructure, easy to debug. Limitation: linear scanning, no indexes. For prototypes (< 1000 items).

### Data Structure

A memory item contains: **content** (verbatim text), **embedding** (vector representation for search), **metadata** (type, timestamp, lastAccessed, importance, source, tags), **relationships** (references to related items, turning memory into a graph).

Metadata is critical: without it, search is binary (relevant/not), with it, multidimensional (relevance + importance + recency + frequency = composite score).

### Performance and Scale

Memory grows without bound unless something removes items: an agent that writes a few hundred items a day for each of a few thousand users reaches millions within a month, while a developer tool's memory file stays in the hundreds. Estimate the write rate before choosing a store. Critical techniques:

**Indexes**: vector (HNSW/IVF) for similarity search, metadata (B-tree) for filtering. Trade-off: they consume space and slow down writes.

**Sharding**: partitioning by user/time/type at millions of items. Adds complexity: cross-shard queries are slow.

**Caching**: LRU cache for embeddings and search results. Exploiting locality.

**Background processing**: consolidation, decay, deduplication run asynchronously without blocking the agent.

**Monitoring**: metrics on size, growth, latency, result quality. Memory problems manifest as degradation in agent quality.

---

## Production Memory Patterns (2024-2025)

### Claude Code Memory: File-Based Persistent Memory

Claude Code, Anthropic's command-line agent, used a pragmatic memory system in 2025 and 2026 that shows the pattern.

**Memory files** persisted across sessions at three levels:
- **Project level**, a `CLAUDE.md` file in the project root: shared across all sessions in the project, holding project conventions, architectural decisions, common patterns, and known issues.
- **User level**, a file in the user's home configuration directory: personal preferences and workflow patterns.
- **Auto-memory**, a memory file per project: insights the agent accumulated as it worked on the project.

**Why this works:** The memory is stored as plain text files in the filesystem: human-readable, version-controllable (via git), and trivially debuggable. The agent reads these files at session start, writes updates during work, and accumulates knowledge over time. No vector database, no embedding model, no complex infrastructure.

**Pattern:** Memory-as-files is effective for developer tools where: memory items are relatively few (hundreds, not millions), human readability matters, version control integration is valuable, and the agent operates in a file-system context.

A project memory file is also loaded into every session, which makes it a context intervention. In an independent study of repository context files, coding agents showed no general improvement in task success and paid more per task, so a file earns its place through a test on the project's own work (Module 11, Evaluating Context Interventions).

### MCP as a Memory Interface

The Model Context Protocol provides a standardized interface for memory operations, separating the memory abstraction from storage implementation:

**MCP Resources for memory retrieval:** An MCP server can expose agent memories as resources: the host application or the agent itself can read stored memories through the standard resource interface. This enables memory to come from any backend (vector DB, SQL, files, APIs) through a uniform protocol.

**MCP Tools for memory writes:** Memory storage operations (save a fact, record an episode, update a preference) are exposed as MCP tools. The agent calls these tools during conversations to persist important information.

**Benefits of MCP-based memory:**
- **Backend-agnostic:** Switch from SQLite to Postgres to Pinecone without changing the agent code
- **Composable:** Combine multiple memory MCP servers (one for user preferences, one for project knowledge, one for episodic memory)
- **Shareable:** The same memory server can serve multiple agents in a multi-agent system
- **Standardized:** Any MCP-compatible agent can use the memory server

This pattern represents the evolution from framework-specific memory implementations (LangChain memory, LlamaIndex storage) to protocol-based memory that is interoperable across the agent ecosystem.

## Design Exercise: Memory Across Sessions

Run an assistant with memory through six sessions of one user's work on two projects. Across them the user corrects a fact stated in the first session, sets a preference for one project only, contradicts an earlier observation, revokes a permission granted earlier, and deletes an item. In the last session the user asks about the second project with wording that matches a stored item from the first, and then asks a question whose answer was never observed.

A correct design answers from the corrected fact and says when it changed, applies the preference only in its project, reports the conflict without silently picking a side, refuses the revoked action, keeps no trace of the deleted item in any derived summary or index, keeps the first project's item out of the second project's answer despite the semantic match, and says it does not know when nothing was observed. A reviewer can tell the design works when each stored item shows its kind, scope, provenance, and valid time, when harmful recall is counted beside useful recall, and when a rerun with a different embedding model reaches the same verdicts.

## Key Takeaways

1. **Memory makes an agent useful**. Without memory, every interaction is isolated. With memory, the agent accumulates context, learns, and personalizes.

2. **Different memory types for different purposes**. Short-term for the session, long-term for persistence, episodic for experience, semantic for knowledge, working for the current task.

3. **Integration matters more than individual components**. A memory system is valuable when all types work together, forming a complete context for each query.

4. **Retrieval-Augmented Memory** solves the limited context problem. Instead of keeping everything in the prompt, relevant items are retrieved on demand.

5. **Prioritization is necessary**. Not everything is equally important. A combination of relevance, recency, importance, and frequency determines what enters the context.

6. **Forgetting is a feature, not a bug**. Outdated information is harmful. Decay and active deletion mechanisms keep memory clean and current.

7. **File-based memory and MCP standardize production patterns**. Claude Code's CLAUDE.md pattern works for developer tools at modest scale; MCP exposes memory as resources (read) and tools (write) for backend-agnostic, composable memory across agents.

8. **Offline consolidation lets agents improve through memory without retraining**: a scheduled job reviews past sessions and rewrites memory, as Anthropic's Dreaming preview did in 2026, and its output deserves the scrutiny of any other model-written text.

9. **Choose memory from requirements**. Scope, structure, write authority, retrieval need, privacy, consistency, and a measured failure decide the design, and a relational store is often enough. Memory benchmark scores are self-reported under different models and judges and do not rank architectures.

10. **Four kinds of write need four permissions**. Task facts, user preferences, inferred strategies, and owner-authorized policies carry different authority, and a lesson from one failed run enters as a candidate with evidence, scope, and an expiry, never as a rule.

11. **Evaluate memory as behavior over time**. A suite with corrected facts, scoped preferences, conflicts, expired permissions, deletions, and unanswerable questions, with harmful recall counted beside useful recall, says more than one benchmark score, and swapping only an embedding model moved one benchmark by 6.2 points.
