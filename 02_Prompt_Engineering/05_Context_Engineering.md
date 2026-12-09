# Context Engineering

## Evolution: from Prompt Engineering to Context Engineering

In June 2025, Shopify's CEO Tobi Lütke wrote that he preferred the term **Context Engineering** to prompt engineering, and Andrej Karpathy endorsed it about a week later. The industry quickly adopted it as a more accurate description of working with LLMs. Harrison Chase, CEO of LangChain, argued in "The rise of 'context engineering'" (LangChain blog, June 23, 2025) that when an agent fails, either the model was not good enough or it was not given the context it needed, and that "more often than not (especially as the models get better)" the cause is the second.

The new name tracks a shift in where failures come from. Many agent failures trace to what the model was given: missing facts, irrelevant documents, stale state, badly ordered instructions. The harness around a model matters too, and its effect has to be measured against rerun noise: in one 2026 study, swapping the harness around the same model flipped about as many tasks as rerunning an unchanged configuration, while cost per task varied up to threefold (Module 11, Metrics and Benchmarks).

### Why Context, not Prompt?

**Prompt Engineering** focuses on: instruction formulation, example selection (few-shot), query structure.

**Context Engineering** encompasses: the entire context window, dynamic information management, persistent memory across sessions, coordination between agents. It manages seven layers of information: system prompt, conversation history, retrieved documents, tool definitions, memory, task context, and world model.

> "Prompt Engineering is like writing a good letter. Context Engineering is like organizing the entire correspondence."

---

## Karpathy's Analogy: LLM as CPU

Karpathy proposed a powerful analogy for understanding LLMs:

- **CPU (processor)** corresponds to the **LLM (model weights)**: processing
- **RAM (random-access memory)** corresponds to the **Context Window**: working memory
- **HDD/SSD (storage)** corresponds to the **Vector DB**: long-term storage
- **OS (operating system)** corresponds to the **Agent Loop**: resource management

### Key Insight

The context window holds the task-visible working set. The model also draws on parametric knowledge learned in training and stored in its weights, and an agent can reach external state (files, databases, memory stores) and information behind tools that the context does not yet contain. Within one generation step, though, the model can attend only to what is in the context, which is why choosing what goes into it is an engineering problem.

---

## The Lost-in-the-Middle Problem

Before diving into strategies, it helps to know how models use a long context. They use information at the **beginning and end** of the context better than information in the middle, the "Lost-in-the-Middle" effect (Liu et al., 2023). Position is one of several such effects: accuracy also falls as the input grows at fixed difficulty, and it falls faster when distractors are present or when the question shares few words with the passage that answers it.

The practical implication is architectural: critical instructions belong at the start of the context (system prompt), key constraints should be repeated at the end (the "sandwich" pattern), and important retrieved documents should not be buried between less relevant ones. When assembling context for an agent, the ordering of information is not cosmetic. It directly affects the quality of reasoning.

The effect does not wait for long contexts. With 20 retrieved documents, about 4K tokens, GPT-3.5-Turbo answered 75.8% of questions correctly when the relevant document came first and 53.8% when it sat tenth, and extended-context models showed the same drop (Liu et al., "Lost in the Middle", TACL 2024, arXiv 2307.03172). Newer models reduced the effect by amounts that differ between models, so measure it at the lengths you use. Module 02, Context as Computation gives the evidence on length and distractors and compares plain context with retrieval, code, and recursive processing for inputs that are too long or too dense.

---

## Four Context Engineering Strategies

Lance Martin of LangChain grouped context management strategies into four buckets: write, select, compress, and isolate ("Context Engineering for Agents", LangChain blog, June 2025). This lesson abbreviates them as **WSCI**.

### 1. WRITE, Persisting Outside the Context

**Problem:** The context window is limited (8K to 2M tokens in 2024, about 1M at the frontier by 2026); information is lost between sessions.

**Solution:** Write important information to external storage.

**What to persist:** user facts (preferences, history), intermediate work results (drafts), decisions made and their rationale, errors and how they were resolved.

**WRITE Tools (from simplest to most complex):**

- **File-based memory** (e.g., Claude Code's CLAUDE.md): plain text files the agent reads and writes. Human-readable, git-versioned, zero infrastructure. Effective for developer tools with modest memory scale
- **Scratchpads**: temporary agent notes for complex computations
- **MCP memory servers**: standardized read/write interface, backend-agnostic (can use files, SQL, or vector DB behind the protocol)
- **Vector DBs**: semantic search over memory for RAG systems, scales to millions of items
- **MemGPT / Letta**: one of the early approaches (2023) to automatic paged memory management for long dialogues, inspired by OS virtual memory. The concept (self-directed memory via tool calls, tiered storage) has been broadly influential, though simpler patterns often suffice in production, see Module 03, Memory Systems for a detailed comparison

---

### 2. SELECT, Choosing Relevant Context

**Problem:** There is a lot of information, but not all of it is relevant to the current query.

**Solution:** Intelligent selection of the needed information.

**SELECT Techniques:**

- **Semantic search**: meaning-based search via embeddings (primary method for RAG)
- **Keyword search**: exact term matching (technical terms, codes)
- **Hybrid search**: combination of semantic and keyword search (production systems)
- **Metadata filtering**: filtering by attributes (temporal data, categories)
- **Reranking**: re-ranking results (improving precision)

**SELECT Process:**
1. Receive the user query
2. Find candidates via semantic/hybrid search
3. Filter by metadata (date, category, source)
4. Rerank via cross-encoder
5. Select top-K for context

---

### 3. COMPRESS, Compressing Information

**Problem:** There is too much information, even relevant information.

**Solution:** Compression without loss of meaning.

**COMPRESS Techniques:**

- **Summarization**: ratio 5-10x, loss of details, applied to long documents
- **Fact extraction**: ratio 10-20x, loss of context, for structured data
- **Sliding window**: ratio 2-3x, loss of older content, for dialogues
- **Hierarchical compression**: ratio 3-5x, loss of lower levels, for structured documents

**Hierarchical Compression:**
- Level 1: Full document (10K tokens)
- Level 2: Summary (2K tokens)
- Level 3: Key facts (500 tokens)
- Level 4: Single sentence (50 tokens)

Depending on available space in the context, the appropriate level of detail is used.

---

### 4. ISOLATE, Isolation via Multi-Agent

**Problem:** A single agent cannot hold everything needed for a complex task in its context.

**Solution:** Splitting context across specialized agents.

**ISOLATE Advantages:** each agent fully uses its own context window, specialization reduces noise in the context, parallel processing is possible, easier to debug and improve.

**Isolation Patterns:**

- **Sequential pipeline**: agents work sequentially (linear workflows)
- **Hierarchical**: Orchestrator + Executors (complex tasks)
- **Debate/Critique**: Proposer + Critic (quality improvement)
- **Parallel specialists**: parallel processing (independent subtasks)

---

## Context Engineering for Different Tasks

### Customer Support Agent

- **WRITE**: preferences to a vector DB, history to Redis
- **SELECT**: Hybrid search over FAQ + Customer history
- **COMPRESS**: Sliding window of last 10 messages
- **ISOLATE**: Intent, then Retrieval, then Response, then QA

### Code Assistant

- **WRITE**: changes to Git, decisions to a scratchpad
- **SELECT**: Semantic + Keyword over codebase index
- **COMPRESS**: Signatures + Docstrings (without function bodies)
- **ISOLATE**: Planner, then Coder, then Tester, then Reviewer

---

## Context Engineering Metrics

No target on these metrics transfers between projects. Optimize task quality and cost under a budget, define each metric operationally before measuring it, and set any threshold from your own data.

- **Context Utilization**: share of the window used per call. Track it to see where compaction triggers and what long contexts cost. The useful ceiling is the point where your own quality measurements start to drop
- **Relevance Score**: relevance of retrieved context, scored by a defined judge or by labels. Set the threshold from a labeled sample
- **Memory Hit Rate**: share of queries where retrieved memory was used in the answer. Define "used" before measuring
- **Compression Ratio**: input-to-output size of a compression step, read together with task quality on a held-out set
- **Token Efficiency**: tokens that contributed to the answer over total tokens, an estimate that depends on how "contributed" is judged

These metrics describe the context a system assembles. Whether a piece of added material, such as an instruction file, a skill, or a memory store, improves the work at all is a separate measurement, made against project-only context and a rerun of it, as Module 11, Evaluating Context Interventions, describes.

---

## Context Engineering Anti-Patterns

### Context Stuffing
Cramming everything into the context without filtering. Leads to: low response relevance, high token costs, loss of important information in the "noise".

### Static Context
Using the same context for all queries. Problems: irrelevant information, stale data, inefficient token usage.

### Lack of Memory Strategy
Processing every query from scratch. Consequences: loss of interaction history, repeated questions to the user, inability to learn from experience.

### Correct Approach: Dynamic Context Management
Adaptive context assembly for each query, balance between completeness and relevance, persistent memory for important facts.

---

## MCP as Context Engineering Infrastructure

The **Model Context Protocol (MCP)** maps directly to the WSCI framework: MCP Resources enable SELECT (discovering and retrieving external context), MCP Tools enable WRITE (persisting results to external systems), and MCP Prompts enable COMPRESS (pre-structured context templates). MCP standardizes context engineering across tools, IDEs, and agent frameworks: the same MCP server works in Claude Code, Cursor, or a custom agent to the extent each client implements the features the server uses, since client and server declare their capabilities when they connect (MCP specification, lifecycle section). For the full MCP architecture and ecosystem, see Module 05, MCP Basics.

### Agentic Search as Context Engineering

A significant development in 2024-2025 is the emergence of **agentic search**, where the agent itself manages the SELECT strategy dynamically.

Traditional RAG: fixed pipeline (query, then embed, then retrieve, then generate). The SELECT strategy is static: the same retrieval pipeline runs for every query.

Agentic search: the agent reasons about what information it needs, formulates targeted queries, evaluates retrieved results, and iterates if the results are insufficient. The agent applies Chain-of-Thought to the SELECT strategy itself:

1. Analyze the question: what information is needed?
2. Formulate a search strategy, which sources, what queries?
3. Execute retrieval: run searches in parallel where possible
4. Evaluate results: is the retrieved context sufficient?
5. Iterate if needed, refine queries, try different sources

This is the SELECT strategy elevated from a pipeline component to an agent capability. Examples: Perplexity's search agent, OpenAI's deep research, Claude's web search integration, all implement agentic search patterns.

## A Four-Level Context Hierarchy

A practical framework for thinking about the four levels of context that an agent manages, each with different update frequencies and management strategies. The table below organizes these levels from the most stable (system prompt, changed only at deployment) to the most dynamic (agent memory, accumulated across sessions). Recognizing which level a piece of information belongs to determines how it should be cached, compressed, and persisted.

| Level | Analogy | Content | Update Frequency | Management |
|-------|---------|---------|-----------------|------------|
| **Level 1: System Prompt** | Constitution | Agent role, rules, constraints | Rarely (per deployment) | Static, human-authored |
| **Level 2: Retrieved Context** | Working desk | Documents, tool results, RAG output | Per query | SELECT + COMPRESS strategies |
| **Level 3: Conversation Context** | Working memory | Current dialog, recent messages | Per turn | Sliding window, summarization |
| **Level 4: Agent Memory** | Long-term experience | Facts learned, user preferences, past decisions | Across sessions | WRITE strategy, vector DB, Letta |

The hierarchy implies a management strategy: Level 1 is stable and cacheable (ideal for prefix caching). Level 2 is dynamic but scoped to the current task. Level 3 requires active compression as conversations grow. Level 4 requires a persistence layer (see Module 03, Memory Systems).

---

## Self-Directed Context Engineering

Through 2025 and 2026, context engineering shifted from static pipelines toward **self-directed context management**, where the agent itself decides what to see, what to retrieve, what to summarize, and what to evict.

In traditional RAG, the context assembly pipeline is fixed: query, then embed, then retrieve, then inject into prompt. The same pipeline runs for every query regardless of what the agent actually needs. Self-directed context engineering gives the agent control over its own context.

**Letta's LLM-as-OS paradigm** takes this furthest: the agent manages a three-tier memory system: Core Memory always in the prompt, Recall Memory holding the searchable message history, and Archival Memory for long-term facts outside the context, the last two read and written through tool calls. The agent decides when to write to memory, when to search its archives, and when to forget, through explicit tool calls, not pipeline logic. See Module 03, Memory Systems for details.

**Claude Code's compaction pattern** illustrates a more practical approach: when the conversation context nears a configurable limit, the system automatically summarizes earlier turns into a compressed representation. The agent continues working with the summary + recent context. A session can then run longer than the window allows, at the cost of whatever the summary leaves out.

**Dreaming (Anthropic, May 2026)**, previewed for Anthropic's managed agents, extended self-directed context to an offline dimension. Between sessions, a scheduled job reviewed past sessions and memory stores, merged duplicates, dropped stale entries, and wrote the result to a separate memory store that people can audit. This is self-directed context engineering applied to the agent's own experience: it optimizes what the agent knows before the next task begins. See Module 03, Memory Systems for details.

**System instructions in the middle of a conversation.** With Claude Opus 4.8, Anthropic's Messages API began accepting `system` records inside the `messages[]` array as well as in the top-level `system` parameter, for that model and its successors. The system prompt could then change mid-conversation without breaking the prefix cache. For agentic loops, this is a practical context engineering advancement: an orchestrator can inject updated system instructions (e.g., new constraints, tool availability changes, phase transitions) at any point in the conversation while retaining cache efficiency for all preceding turns. Previously, any system prompt modification invalidated the entire prefix cache, forcing a full recomputation.

**Agent Teams** decompose a complex task so that each sub-agent receives only the context relevant to its subtask. Instead of one agent with an overloaded context, multiple agents each have focused, high-quality context. This is the ISOLATE strategy applied to context engineering, see Module 04, Multi-Agent System Fundamentals.

**Playbooks that learn from execution.** Agentic Context Engineering (ACE) keeps an evolving playbook: itemized bullets, each with an identifier and counters of how often it was marked helpful or harmful. A Generator works on tasks, a Reflector turns their traces and feedback into lessons, and a Curator emits small additions that deterministic code merges into the playbook, while a de-duplication step compares bullets by embedding and prunes the redundant ones (Zhang, Hu et al., "Agentic Context Engineering: Evolving Contexts for Self-Improving Language Models", ICLR 2026, arXiv 2510.04618 v3). The paper names two failures the design avoids, and both come from the adaptation method. Brevity bias is the tendency of prompt optimizers to collapse toward short, generic prompts that drop domain detail. Context collapse happens when a model rewrites the whole accumulated context at each step and the rewrites shrink it into less informative summaries; Module 02, Context as Computation gives the case study.

With DeepSeek-V3.1 in every role, ACE raised the AppWorld average from 42.4 to 59.4 when adapted offline with ground-truth labels and to 57.2 without them, against 46.4 for GEPA. On two finance benchmarks the average rose from 69.1 to 81.9, against 72.5 for GEPA and 70.9 for MIPROv2, and on DDXPlus, a medical diagnosis benchmark, from 75.2 to 90.2. Without incremental updates, the gain on AppWorld's normal test split fell from 17.0 to 3.6 points.

The limits teach as much as the gains. Adapting online without labels, ACE fell below the base model on FiNER, 67.3 against 70.7, and harmful reflections injected at every iteration also pushed it below the base. With a 70-billion-parameter Llama model the FiNER gains shrank to 2.4 points with labels and 1.7 without. The lower cost the paper reports is the cost of adaptation, where rollouts and latency fell against GEPA; at evaluation, ACE read 366,395 input tokens per query against 168,504 for GEPA, with 91.8% of them served from the prompt cache. Its authors also note that some tasks, HotPotQA among them, do better with concise high-level instructions. An independent benchmark of office tasks later found ACE's in-domain gain of 4.90 points shrink to 0.03 on cross-office workflows it had not learned from (Liu et al., "EvoCowork: A Benchmark for Real-World Office Tasks", arXiv 2610.14828, October 2026; preprint).

**Skills learned from experience.** Skills follow the same pattern. In the June revision of SkillsBench, curated skills raised pass rates on average and made a minority of tasks worse, and skills a model wrote for itself before solving scored 8.1 to 11.5 points below no skills at all (Module 11, Evaluating Context Interventions gives both versions of the benchmark). Guidance a model wrote helped when it was distilled from execution feedback, as with ACE above and with ReasoningBank, which Module 03, Memory Systems describes.

The common thread is that the agent now writes part of its own context, and each store it writes is a write path. A playbook, a skills file, and a memory store feed every future context, so what a model writes for its future self gets the scrutiny given to external input: it is model output, it can carry an error or an instruction forward, and storing it grants no authority. Module 03, Memory Systems covers summaries as a write path and the permission each kind of write needs.

---

## Token Budget Management

In an agentic loop where the LLM is called 10-20 times per task, every wasted token compounds. Token budget management is the discipline of controlling what enters the context and how much of the window it consumes.

**Just-in-time tool loading** is the highest-impact optimization. Rather than loading all tool descriptions into every LLM call (a common pattern in early agent frameworks), the system includes only the tools relevant to the current step, and it can choose them in two ways. A selector outside the model can pick them before each call: rule-based (keyword matching on the query), semantic (embed the query, match against tool description embeddings), or LLM-based (a cheap model routes to relevant tools). Or the model can search for them itself: tool definitions are marked as deferred, the model starts with only a search tool, and the definitions it finds are loaded into context. Anthropic's tool search feature works the second way. In Anthropic's description of it ("Introducing advanced tool use on the Claude Developer Platform", November 24, 2025), an agent with more than 50 MCP tools used about 77K tokens of context before any work began, and about 8.7K with tool search, which the post reported as an 85% reduction, though its own token counts work out to about 89%. That is a vendor example from one setup; measure the saving on your own tool set.

**Tool description budgeting:** In the vendor post above, 50-plus MCP tools took about 72K tokens of definitions, and five servers with 58 tools took about 55K, roughly 950 to 1,400 tokens per tool. A common rule of thumb, with no study behind the number: keep tool descriptions under about **10% of the available context window**. For a 128K context model, that is 12.8K tokens, about 10 tools of that size before tool descriptions alone crowd out actual task context. Past that point dynamic filtering usually pays for its complexity. Check tool-selection accuracy as the tool count grows.

**Dynamic context filtering** selects which context elements to include based on the current step. The three approaches below trade off speed against filtering accuracy; most production systems use semantic filtering as the best compromise between latency and relevance.

| Filter Type | Mechanism | Speed | Quality |
|-------------|-----------|-------|---------|
| **Keyword** | Regex/string match on query | <1ms | Low (misses synonyms) |
| **Semantic** | Embedding similarity | ~10ms | Medium |
| **LLM-based** | Cheap model classifies relevance | ~200ms | High (but adds latency and cost) |

For most production systems, semantic filtering is the sweet spot: fast enough for real-time and accurate enough to avoid loading irrelevant context.

---

## Production Context Patterns

Five patterns that consistently reduce context costs and improve quality in real agent deployments:

**1. Header Deduplication.** In batch processing scenarios, the same system prompt, instructions, and formatting headers appear in every request. Deduplicating these shared headers can save 20K+ tokens per batch. The pattern: extract common headers into a shared prefix, rely on provider prefix caching to avoid re-processing.

**2. Dynamic Tool Loading.** Classify the user's intent with a fast model or heuristic, then load only the 3-5 tools relevant to that intent. This is just-in-time loading applied at the framework level. Reduces the constant overhead of tool descriptions from every LLM call.

**3. Conversation Compaction.** When conversation context exceeds a threshold (for example, 70% of the window), automatically summarize earlier turns. The summary preserves key decisions and facts while discarding verbatim dialogue. Claude Code implements this as automatic compaction; custom agents can implement it as a periodic summarization step.

**4. Semantic Caching.** Before calling the LLM, embed the current query and search a cache of recent query-response pairs. If a cached query has similarity above a threshold (typically >0.95), return the cached response. The share of calls saved is the cache hit rate on your traffic: high for repetitive support and FAQ-style queries, near zero for specific or creative ones. Measure it, and check a sample of hits for cached answers that no longer fit the question. Not suitable for creative tasks where variety is desired.

**5. Progressive Disclosure.** Instead of loading the full context for a task upfront (which might be 500K tokens of codebase or documentation), load a hierarchical summary first (10-15K tokens). The agent requests detail on specific sections as needed. This mirrors how humans work with large information sets, overview first, detail on demand.

---

## Token-Optimized Output Formats

JSON is the default structured output format, but it carries significant overhead: braces, quotes, colons, commas, and key names consume tokens that carry no semantic information. For high-volume applications, this overhead is material.

**TOON (Token-Oriented Object Notation)** is a compact format for passing structured data to models. It declares field names once for a uniform array and writes each record as delimited values, so the savings come from eliminating repeated key names and structural characters. The project's own benchmark has reported roughly 40% fewer tokens than formatted JSON at similar accuracy, with much smaller savings against compact JSON, and JSON can be smaller for deeply nested data. The table below is illustrative: one flat 10-field record inside a long uniform array, where the header's cost is spread across many records.

| Format | Tokens for 10-field record | Relative Cost |
|--------|---------------------------|---------------|
| JSON | ~45 tokens | 1.0x |
| TOON/minimal delimiters | ~14 tokens | 0.31x |

**When to use JSON:** external APIs, persistent storage, human-readable logs, any boundary where interoperability matters.

**When to use TOON or minimal formats:** internal agent-to-agent communication, intermediate tool results that will be consumed by another LLM call, high-volume structured output where every token costs money. At millions of requests per day, a few dozen tokens per record become a cost line of their own.

In practice, many production systems use JSON at system boundaries (API inputs/outputs) and minimal formats internally (agent-to-agent, tool results).

---

## The LLM Wiki Pattern

In April 2026, Karpathy published **LLM Wiki**, a concept that quickly went viral as an "anti-RAG" pattern. The core idea: instead of performing retrieval from raw documents on every query, **have an LLM compile the knowledge into a structured wiki once, then maintain it incrementally**.

**Three-layer architecture:**

1. **Raw sources**: immutable documents (articles, papers, data). Never modified.
2. **Wiki**: markdown files maintained by the LLM: summaries, entity descriptions, concept explanations, cross-references. The LLM creates and updates these.
3. **Schema**: configuration (analogous to CLAUDE.md) defining structure, categories, and maintenance workflows.

**Three operations:**

- **Ingest**: process a new source, update relevant wiki pages with new information
- **Query**: search the wiki + synthesize an answer with citations back to sources
- **Lint**: health-check: find contradictions, outdated data, orphan pages, coverage gaps

**When LLM Wiki beats RAG:** For small-to-medium knowledge bases (hundreds to low thousands of documents) where questions require synthesis across multiple sources. A compiled wiki with pre-computed cross-references enables answers that naive RAG, which retrieves individual chunks without their relationships, cannot produce. Karpathy's key insight: "The tedious part of maintaining a knowledge base is not the reading or the thinking: it's the bookkeeping." LLMs do not tire of bookkeeping.

**When RAG still wins:** Large corpora (millions of documents), real-time data that changes continuously, cases where provenance and citation to exact source passages are required, and any scenario where the knowledge base does not fit in the context window even as a compiled wiki. See Module 06, Advanced RAG for the full taxonomy.

The two approaches are complementary: LLM Wiki for curated, synthesis-heavy knowledge; RAG for large-scale, real-time retrieval. Some production systems use both, a wiki for core domain knowledge and RAG for long-tail queries.

---

## Design Exercise: Context for a Finance Operations Agent

A finance operations agent answers questions about invoices and payments in sessions of up to 30 turns. It can reach 60 tools on five MCP servers, a 300-page policy manual, and each user's saved preferences. Design its context with the four strategies: what it writes outside the window, what it selects for each step, what it compresses as the session grows, and what it isolates in a subagent, such as reconciling one supplier's account. Place each item on the four-level hierarchy, decide how tool definitions load and what share of the window they may take, place the constraints, and name the metrics and the rerun comparison that would show a change helped.

A reviewer can tell the design works when the system prompt is a stable prefix that can be cached, when tools load just in time and selection accuracy is checked as their number grows, when anything the agent writes to memory is checked before a later session reads it, and when each change is judged against rerun noise. The contrasting case is a 40-page procurement handbook that changes quarterly and needs answers combining its sections, where a compiled wiki loaded every session can replace retrieval.

---

## Key Takeaways

1. **Check the context before upgrading the model.** Many failures trace to missing, stale, or misplaced context. Measure any context or harness change against rerun noise: in the harness study cited at the start of this lesson, swapping harnesses moved cost per task far more than it moved outcomes.

2. **4 WSCI Strategies:** **W**RITE (persist outside context), **S**ELECT (choose only relevant), **C**OMPRESS (reduce without losing meaning), **I**SOLATE (split across agents). Every context management decision maps to one of these.

3. **Lost-in-the-Middle:** LLMs attend to context beginnings and ends better than middles. Place critical instructions at the start, repeat constraints at the end. This worsens with context length.

4. **Self-directed context engineering**: agents increasingly manage their own context through agent-editable memory, automatic compaction, evolving playbooks, and subagents with their own windows. Itemized updates avoid the collapse of whole-context rewriting, label-free adaptation can fall below the base model, and what an agent writes into its future context is a write path to check (Module 03, Memory Systems).

5. **Token budget management** is mandatory for production agents. Just-in-time tool loading (77K tokens of context cut to 8.7K in one vendor example), a context budget for tool descriptions (about 10% is a common starting point), semantic filtering for dynamic context selection.

6. **LLM Wiki is the anti-RAG pattern** for curated, synthesis-heavy knowledge bases. RAG wins for large corpora and real-time data. Both are complementary.

7. **MCP became the common protocol for connecting agents to tools and context.** WSCI maps directly to MCP primitives.
