# AI Agents Course: Full Contents

> Every lesson in the course, with the topics inside it. Each heading links to the file.
> 21 modules, 133 lessons. [00_Home](00_Home.md) is the shorter map if you want the seven parts first.
> To read in order, start with the [core path](00_Home.md#core-path): 38 of these lessons in three levels.

---

## 01. LLM Fundamentals

### 01.1 [LLM Basics](01_LLM_Fundamentals/01_LLM_Basics.md)
- What LLMs are and why they are "large"
- Transformer architecture: a revolution in language processing
  - The world before Transformers (RNN, LSTM, GRU)
  - Attention is all you need
  - How the attention mechanism works (Query, Key, Value)
  - Multi-Head Attention: looking from multiple perspectives
  - Causal attention: no peeking into the future
- Feed-Forward Networks: where knowledge is stored
- Transformer layers: depth of understanding
- Positional encoding: understanding word order (RoPE, ALiBi)
- Scale of modern models
- Emergent abilities: when quantity transforms into quality
- In-Context Learning: learning without training
- Connection to AI agents

### 01.2 [Tokenization](01_LLM_Fundamentals/02_Tokenization.md)
- Why you can't just use characters or words
  - Character-level approach
  - Word-level approach
  - The sweet spot: subword tokenization
- BPE: the algorithm that conquered the world
  - How BPE trains
  - Determinism and consistency
- Other tokenization algorithms
  - WordPiece (Google)
  - SentencePiece
- Special tokens: beyond just text
- Practical aspects: counting and saving tokens
- Code tokenization specifics
- Tokenization problems and their consequences
- Tokenization in the context of AI agents
- **When the tokenizer changes under you**: Anthropic's 2026 tokenizer change as the worked case, about 30% more tokens for the same text; compare cost per task on your own text

### 01.3 [Context Windows](01_LLM_Fundamentals/03_Context_Windows.md)
- What goes into the context window
- Evolution of context sizes
- Why context is limited
  - KV-cache and its optimization
- The "lost in the middle" problem
- Context extension techniques
  - Sliding Window Attention
  - Sparse Attention
  - RoPE, ALiBi
- Context management in AI agents
- Working with long documents
- Optimizing context usage

### 01.4 [Generation Parameters](01_LLM_Fundamentals/04_Generation_Parameters.md)
- How LLMs generate text
- Temperature: degree of randomness
- Top-p (Nucleus Sampling): adaptive selection
- Top-k: hard limit
- Combining parameters
- Other important parameters
  - Max tokens
  - Stop sequences
  - Frequency/Presence penalty
- Generation parameters in AI agents
- Impact on cost and performance

### 01.5 [LLM Providers and APIs](01_LLM_Fundamentals/05_LLM_Providers_and_API.md)
- How the market is organized: closed-weight labs, open-weight publishers, cloud platforms, routers
- Tiers, release cadence, model retirement, and availability as a policy question
- What differs between providers: a comparison checklist
- Reasoning models: thinking tokens, effort settings, sampling parameters removed
- Open-weight models: licenses, the 2026 quality parity, constraints, methods from open labs
- API structure: common principles
- Pricing structure: output and input, caching, batch, long-prompt thresholds, cost per task
- Prompt caching and batching mechanics
- Choosing a model for a task
- Tool use, function calling, and structured outputs
- Reliability strategies: fallbacks, rate limits, retries, SLAs, capacity planning
- Provider abstraction layers
- Local models: self-hosting options and hardware sizing

### 01.6 [Integration Patterns](01_LLM_Fundamentals/06_Integration_Patterns.md)
- Synchronous vs Asynchronous requests
  - The synchronous approach problem
  - Asynchronous approach (CompletableFuture)
  - Reactive approach (Project Reactor)
- Streaming responses
  - Why streaming matters
  - Server-Sent Events (SSE)
  - WebSocket
- Rate Limiting and Retry
  - Understanding rate limits (RPM, TPM)
  - Exponential backoff
- Caching
  - Exact match caching
  - Semantic caching
- Cost optimization
- Error handling
- Monitoring and metrics

### 01.7 [Modern Architectures](01_LLM_Fundamentals/07_Modern_Architectures.md)
- Mixture of Experts (MoE)
  - The philosophy of sparse computation
  - MoE architecture: router, experts
  - Mixtral 8x7B: MoE in production
  - DeepSeekMoE: fine-grained experts
  - Load balancing and Expert Parallelism
- State Space Models (SSM)
  - The quadratic complexity problem of attention
  - Mamba: selective state spaces
  - Mamba-2: Structured State Space Duality
  - When SSMs outperform Transformers
- Hybrid architectures
  - Jamba: SSM + Attention + MoE
  - IBM Bamba and Granite 4.0, NVIDIA Nemotron-H
  - Architectural patterns of hybrid models
- Choosing an architecture: decision framework

### 01.8 [Scaling Laws](01_LLM_Fundamentals/08_Scaling_Laws.md)
- Original OpenAI Scaling Laws
  - Power-law dependencies of loss on N, D, C
  - Practical implications
- Chinchilla: rethinking optimal scaling
  - D_optimal ≈ 20 x N
  - Compute-optimal training
- Emergence: qualitative leaps at scale
  - The phenomenon of emergent abilities
  - Grokking: delayed learning
- Scaling Laws for downstream tasks
- Practical implications
  - Choosing model size
  - Trade-off: Train-time vs Inference-time compute
- Test-Time Compute Scaling
  - o1/o3 models
  - A new dimension of scaling

### 01.9 [Interpretability](01_LLM_Fundamentals/09_Interpretability.md)
- Why understanding what's inside a model matters
- Circuits and Features
  - Attention heads as pattern matchers
  - Induction heads, name movers, and backup heads
  - Composition of simple components
  - Attribution graphs over a replacement model, their coverage of about a quarter of prompts tried, and open-source circuit tracing
- Superposition Hypothesis
  - More features than dimensions
  - Sparse Autoencoders (SAE) for decomposition
  - Natural language autoencoders: explanations scored by rebuilding the activation from the text, evaluation awareness in audits, false claims, and cost
- Probing and Activation Analysis
  - Linear probes for specific features
  - Activation patching and causal tracing
- Logit Lens and Tuned Lens
  - Reading intermediate representations
  - Evolution of predictions through layers
- **Character directions and self-reports (2025-2026)**: persona vectors, the assistant axis and activation capping, introspection experiments, and what an engineer can use without access to activations
- Connection to alignment and safety
- Current limitations of interpretability

### 01.10 [Implementation from Scratch](01_LLM_Fundamentals/10_Implementation_from_Scratch.md)
- Why interviews ask for components implemented from scratch
- Self-Attention mechanism
  - Query, Key, Value intuition
  - Scaling and softmax
  - Multi-Head Attention
- Positional Encoding
  - Sinusoidal positions
  - Rotary Position Embedding (RoPE)
- Tokenization
  - BPE algorithm
  - Building the vocabulary
- Architectural components
  - Layer Normalization
  - Feed-Forward Network
  - Residual Connections
- Assembling the Transformer Block
- Text generation
  - Temperature and top-p (nucleus) sampling
- Computing attention step by step: masking, a stable softmax, and the multi-head projection

---

## 02. Prompt Engineering

### 02.1 [Introduction to Prompting](02_Prompt_Engineering/01_Prompting_Basics.md)
- The prompt as a natural language program
- Why this is critical for AI agents
- Anatomy of an effective prompt
  - Role and context
  - Structure and components
- Basic prompting techniques
  - Zero-shot prompting
  - Few-shot prompting
  - Chain-of-Thought (CoT)
- Structuring prompts
- Common mistakes and how to avoid them
- Iterative development process
- Practical prompt examples: zero-shot, few-shot, chain-of-thought, and an agent system prompt

### 02.2 [Advanced Prompting](02_Prompt_Engineering/02_Advanced_Prompting.md)
- From basic techniques to mastery
- Self-Consistency: the power of consensus
- Tree of Thoughts: exploring the solution space
- ReAct: merging reasoning and action
- Meta-Prompting: the model improves prompts
- Role-Based Prompting: expert roles
- Structured Output: schema guarantees and their limits
- Prompt Chaining: decomposing complexity
- Practical prompt examples: ReAct, Tree of Thoughts, and Self-Consistency

### 02.3 [Agent Prompts](02_Prompt_Engineering/03_Agent_Prompts.md)
- The special nature of agent prompts
- System prompt: the agent's constitution
- Role-based design
- Tool descriptions: the art of precision
- Planning prompts
- Prompts for reflection and self-correction
- Multi-agent prompts
- Agent prompt anti-patterns
- Practical prompt examples, with a tool definition in MCP form and its read-only hint

### 02.4 [Prompt Optimization](02_Prompt_Engineering/04_Prompt_Optimization.md)
- From a working prompt to production-ready
- Prompt testing: the foundation of optimization
- A/B testing prompts
- Token optimization
- Prompt versioning
- Production monitoring
- Automated optimization
- DSPy: programmatic prompt optimization, with GEPA's results against GRPO and MIPROv2 and its limits
- An optimization protocol: development, validation, and untouched test sets, one component at a time, failure shifts, and a gain that stopped at a new task family
- Prompt compression
- Self-critique as a heuristic, below a sound external checker
- Prompt sensitivity and perturbation testing
- Prompting vs fine-tuning, chosen by the observed failure

### 02.5 [Context Engineering](02_Prompt_Engineering/05_Context_Engineering.md)
- Evolution: from Prompt Engineering to Context Engineering (Lütke and Karpathy, June 2025)
- Context Engineering philosophy: everything that shapes the context
- Context before model upgrades: measure context and harness changes against rerun noise
- The Lost-in-the-Middle Problem
- WSCI context management strategies
  - Write: persisting outside the context (file-based memory such as CLAUDE.md, scratchpads, MCP memory servers, vector DBs, MemGPT/Letta)
  - Select: choosing what's relevant (RAG, search, filtering)
  - Compress: compressing context (summarization, fact extraction, sliding windows, hierarchical compression)
  - Isolate: separating streams (multi-agent delegation)
- A Four-Level Context Hierarchy (system prompt, retrieved context, conversation, agent memory)
- Self-Directed Context Engineering (Letta, Claude Code compaction, Agent Teams), evolving playbooks (ACE's results and limits, brevity bias and context collapse), skills learned from experience, and the write-path rule
- Token Budget Management (just-in-time tool loading by a selector or by tool search)
- Production Context Patterns (header dedup, dynamic tool loading, compaction, semantic caching, progressive disclosure)
- Token-Optimized Output Formats (TOON: roughly 40% fewer tokens than formatted JSON on its own benchmark)
- The LLM Wiki Pattern (Karpathy, April 2026): anti-RAG for curated knowledge
- MCP as Context Engineering Infrastructure (2024-2025)

### 02.6 [Context as Computation](02_Prompt_Engineering/06_Context_as_Computation.md)
- Three problems: long input, long horizon, and learning across episodes
- Why a larger window does not settle it: context rot, distractors, low literal overlap, and searches that give up early
- Four ways to reach the material, with the question to ask and the failure to test for each, and a table of starting points
- Recursive language models: the prompt as a REPL variable, results and two replications, costs and limits, and a tested sketch with budget, depth, provenance, and an aggregation check
- Code as action: CodeAct, vendor token figures, independent comparisons, and the limits for retried writes and excluded tools
- Managing a long agent run: observation masking, summaries as a write path, context folding, and provider context editing
- Design exercises: typed calls against code, and one corpus four ways

---

## 03. AI Agents Core

### 03.0 [Problem Framing and Baselines](03_AI_Agents_Core/00_Problem_Framing_and_Baselines.md)
- The problem statement before the architecture
- Seven problem families and what each produces
- A nine-step decision procedure for choosing the formulation, and the checks that apply wherever a task stops
- Six roles for the language model, from solver to absent
- Baselines for common requests
- Prediction: event forecasting (ForecastBench, Metaculus), time series (fev-bench, a seasonal-naive backtest), tables (TabPFN, TabArena, BeyondArena), the classical machine-learning minimum
- Search: retrieval with reranking, generative retrieval at scale, reasoning-intensive queries (BRIGHT)
- Optimization: the model formulates and the solver solves; noisy optimization benchmarks, direct solving (OPRO, ConstraintBench), evolutionary search (AlphaEvolve, FunSearch), solver statuses
- Causal questions: identification before estimation; Tübingen pairs, Corr2Cause, CauSciBench; four kinds of explanation
- Data work: semantic layers against raw text-to-SQL; per-record pipelines
- Worked case: reducing avoidable churn (illustrative); six contrasting pairs; bounded exploration
- Anti-patterns and a design exercise with ten project briefs

### 03.1 [What is an AI Agent](03_AI_Agents_Core/01_What_is_AI_Agent.md)
- The agent loop at runtime: the model proposes, the harness checks, executes, records, and stops the run
  - Four parts of every agent: model, tools, state, harness
  - BDI and classical planning (STRIPS, hierarchical task networks) as background
- When to use agents (and when not to): single call, workflow, or agent, and one request that changes form
- Levels of autonomy: human-in-the-loop, semi-autonomous, fully autonomous, a risk score, and the sample sizes behind raising autonomy
- What goes wrong in the loop: compounding errors, context limits, cost, run-to-run variation, attacks through tools, retried writes
- Start simple and add one part at a time: five rungs, with Anthropic's "Building Effective Agents" (December 2024)
- Worked example: one traced run of a billing assistant (illustrative)
- Design exercise: sort five requests into a single call, a workflow, or an agent

### 03.2 [Agent Architectures](03_AI_Agents_Core/02_Agent_Architectures.md)
- **Academic foundations of agent architectures**
  - Russell & Norvig: Perceive, then Reason, then Act, then Learn
  - Wooldridge: Autonomy, Social Ability, Reactivity, Proactivity
  - Andrew Ng's 4 Agentic Design Patterns (Reflection, Tool Use, Planning, Multi-agent)
  - Validated academic patterns (ReAct, Plan-and-Execute, Self-Refine, Reflexion, ToT)
- Willison's agent definition: "An LLM agent runs tools in a loop to achieve a goal"
- Software 1.0 / 2.0 / 3.0 (Karpathy): human code, then neural weights, then natural-language prompts
- ReAct: Reasoning and action as a unified process
- Plan-and-Execute: Think first, then act
- Reflexion: Learning through self-analysis
- LATS: Exploring the solution space
- Graph-of-Thought (GoT): arbitrary graph structures, 62% quality improvement over ToT on sorting
- ReWOO: Reasoning Without Observation, about 5x fewer tokens than ReAct on HotpotQA
- The Augmented-LLM Progression (Anthropic): Augmented LLM, then Workflows, then Agents
- Agent Loop Essentials: max iterations, loop detection, circuit breaker, checkpointing
- The Karpathy Loop: an optimization pattern from autoresearch (March 2026)
- Cognitive architectures: Inspired by the human mind
- Choosing an architecture: Practical recommendations
- **The execution plane became a product**: DeepSeek DSec (380K concurrent sandboxes), OpenAI Agents API (Agent, Environment, Session, Events), Dots

### 03.3 [Tool Use](03_AI_Agents_Core/03_Tool_Use.md)
- The Function Calling concept
- Anatomy of a tool
  - JSON Schema description
  - Input/Output
- Types of tools
- Tool selection strategies
- Execution and error handling
- Tool security
- An executor in plain Java: risk class and policy before the handler, timeouts, and unknown outcomes on writes
- How frameworks turn methods into tools, and the four things to check: generated schema, errors, policy placement, loop limit
- **Forcing a tool call**: `tool_choice` broke on a model upgrade (Opus 5.5, October 2026), so the executor enforces the shape instead

### 03.4 [Planning](03_AI_Agents_Core/04_Planning.md)
- Task decomposition
- Hierarchical planning
- GOAP algorithm (Goal-Oriented Action Planning)
- Planning with LLMs, and how often their plans failed a validator on PlanBench (2023, 2024)
- Plan validation: what each checker certifies, self-critique against a sound verifier, the LLM-Modulo loop, and frontier models against classical planners with VAL (2026)
- Formalize, then solve: LLM+P, formalization accuracy, and PDDL translations that were solvable and wrong
- Solver-assisted planning: hard constraints and preferences with their authority, the five CP-SAT statuses, and a tested status sketch
- Adaptive planning
- Parallel execution
- Design exercise: a migration schedule with a constraint checker

### 03.5 [Memory Systems](03_AI_Agents_Core/05_Memory_Systems.md)
- Types of memory
  - Short-term memory
  - Long-term memory
  - Episodic memory
  - Semantic memory
  - Working memory
- Integrated memory architecture
- Retrieval-Augmented Memory
- Memory prioritization
- Forgetting mechanisms
- Persistence and storage
- **Memory Storage Decision Guide** (file-based, then pgvector, then vector DB, then SQL, then MCP, then LanceDB, then JSON)
- **Letta, Mem0, Zep, and Other Memory Designs**: Letta (LLM-as-OS, three-tier memory, agent editability), Mem0 (auto-fact extraction middleware), Zep and LongMemEval, Amazon Bedrock episodic memory, hybrid stores, offline consolidation
- **Choosing memory by requirements**: scope, structure, write authority, retrieval need, privacy, consistency, and the measured failure, with a relational store often the right answer
- **Summaries are a write path**: agents left instructions to successors in compaction summaries; three design rules for memory
- **Four kinds of write, four permissions**: task facts, preferences, inferred strategies, and policies; candidates apart from approved guidance; ReasoningBank; a tested review that narrows an overbroad lesson
- **Evaluating memory as behavior over time**: LongMemEval-V2, an embedding swap that moved accuracy, a project's own memory suite, four design rules, and harmful recall
- Design exercise: memory across sessions

### 03.6 [Computer Use Agents](03_AI_Agents_Core/06_Computer_Use_Agents.md)
- When the agent goes beyond text
- Claude Computer Use: architecture and capabilities
  - Three tools: computer, text_editor, bash
  - Coordinate system and screenshot analysis
- Capabilities and limitations
  - Speed: a screenshot and a model call per action
  - Coordinate accuracy
  - Context via screenshots
- Computer Use security
  - Sandboxing and isolation
  - Domain allowlists
  - Human-in-the-loop for critical operations
- OSWorld: what it measures, and scores from 14.9% at the October 2024 launch to a vendor-reported 83.9% on the OSWorld 2.1 offline subset in September 2026
- **Effort settings and tool versions**: a small model's score halved at default effort (October 2026), and tool versions belong in configuration
- **Browser-agent risks**: injected page content (VPI-Bench), signed-in sessions, the user's legal position (Amazon v. Perplexity, 2026)
- Use Cases: QA automation, Legacy integration, Data entry
- Computer-use environments, with products as dated examples

### 03.7 [Code Generation Agents](03_AI_Agents_Core/07_Code_Generation_Agents.md)
- From autocomplete to autonomous developers
- IDE-integrated tools
  - What the category does: inline completion, edits over an indexed repository, agent mode
  - Dated history, 2021 to 2026: Copilot, Cursor, the Windsurf deal, consolidation, usage-based pricing
  - Choosing an IDE tool: context depth, agent capability, model choice, data handling, pricing, ownership and exit
- Autonomous coding agents
  - Three deployment shapes: hosted asynchronous agents (Devin), terminal agents (Claude Code), and cloud sandbox agents (Codex), plus self-hosted open source (OpenHands)
  - Patterns worth copying: sub-agents, checkpoints, hooks, scheduled routines
- SWE-bench: the coding-agent benchmark of 2024 to 2026
  - SWE-bench Verified: from 33.2% (2024) to about 96% (July 2026), dropped by OpenAI in February 2026
  - SWE-bench Pro: about 30% of public tasks found broken (July 2026), repaired V2 saturated at launch; name the harness with any score
- Architectural patterns
  - Plan, then Edit, then Test, then Debug loop
  - Codebase understanding via RAG
  - Multi-file editing
- Code agent security
  - Sandboxed execution
  - Git-based changes
  - Review before commit
- **The acceptance workflow**: seven steps from requirement to report, proportional verification, and checks with a different source of truth than the code
- **Formal verification, measured**: vericoding and AlgoVeri results, a proof certifying the specification as written, Verus and Kani for Rust
- **Spec-driven development**: what practitioners reported, the one measured gain, and property-based tests derived from requirements
- **Terminal agents**: Gemini CLI's account-based cutoff as a migration lesson (June 2026) and Aider's Architect/Editor pattern
- **Vertical integration**: the SpaceX and Cursor deal, closed August 14, 2026, put IDE, runtime, routing, telemetry, and compute under one owner. The five contract questions, with OpenAI's announced Cursor cutoff as a worked exit-path case
- **Synchronous and asynchronous agents**: when multi-agent coding helps and when one agent suffices
- **The cost reality**: Uber exhausted its planned 2026 AI budget by April, as dated history
- AI coding agent supply chain security
  - Hallucinated package attacks
  - AI-to-AI code review
  - MCP tool description injection, with CurXecute (2025) as the worked case
- **Pins, hooks, and the workspace**: Plugin4Shell and sandbox escapes through host-trusted files

### 03.8 [Process Reward Models](03_AI_Agents_Core/08_Process_Reward_Models.md)
- Why separate reward models for agents
- Process vs Outcome Reward Models
  - PRM: reward for each step
  - ORM: reward only for the result
  - When to use which
- PRM Architecture
  - Step-level scoring
  - Aggregation strategies
- **Reasoning models and PRM training**: DeepSeek R1 trained with rule-based rewards and GRPO, programmatic verifiers, and why GRPO still needs a reward source
- Reasoning verification
  - Math reasoning validation
  - Code generation verification
- Reward hacking in agents
  - Exploitation problems
  - A hack learned in training that generalized into misalignment, inoculation prompting, and misalignment that returns under triggers
  - Hardening the environment: exploit rates from 6.5% to 0.8% in one benchmark
  - Mitigation strategies
- Connection to RLHF and Test-Time Compute

### 03.9 [Practical AI Agent Use Cases](03_AI_Agents_Core/09_Agent_Use_Cases.md)
- Taxonomy of AI agent applications
- **Coding Agents**: IDE and terminal agents that work alongside the developer, asynchronous agents that return a pull request
- **Agentic RAG**: Perplexity, Glean. Router and Multi-agent patterns
- **Workflow Automation**: n8n, Make, Zapier
- **Voice Agents**: pipeline latency and end-to-end turn time; ElevenLabs, Vapi, and Retell AI as dated examples
- **Computer Use Agents**: Anthropic, ChatGPT agent (formerly Operator); reliability over long tasks
- **Browser Automation**: three designs (Browser Use, Stagehand, Playwright MCP); deterministic steps first, the model for the rest
- **Automated Research Agents (Karpathy Loop)**: autoresearch's two-day run (about 700 changes, 11% faster training) and where the pattern applies
- **Deep Research**: Gemini, OpenAI, OWL
- **No-Code/Low-Code Builders**: n8n, Dify, Lovable, Bolt.new, v0, Replit Agent; generated code needs security review
- **Code Review / Data Analysis / Internal Employee Agents**
- Criteria for choosing a use case

### 03.10 [Resource Optimization](03_AI_Agents_Core/10_Resource_Optimization.md)
- AI agent economics: Cost-aware approach
- Cost-Aware Model Routing
  - Tiered architecture: economy, standard, and premium tiers, priced as October 2026 ratios
  - Confidence-based routing
  - Cursor's production router (August 2026) and how to read its numbers
- Token Budgeting
  - Static vs Dynamic budgets
  - Per-step allocation
  - Graceful degradation
- Semantic Caching
  - Exact match vs Semantic similarity
  - Cache invalidation strategies
  - When semantic caching pays and when it does not
- Circuit Breaker Pattern for LLMs
  - States: Closed, then Open, then Half-Open
  - Fallback strategies
- Rate Limiting and Priority Queues
- Monitoring and Cost Alerts
- Agent Distillation: prototype, then trace, then fine-tune, then deploy
  - Budget control: a token budget or an effort level per agent step
- KV-Cache Management for Multi-Turn Agents (prefix caching, with savings that depend on reuse)
- **Agent Project Economics**: TCO framework (development as a minority of three-year cost, a planning heuristic), complexity-based cost table of illustrative bands
- Build vs Buy Thresholds (a heuristic: buy below about 10K interactions a month, build above about 200K, a gray zone between)
- The 70/30 Hybrid Model Strategy (a cheap tier for volume, open-weight or hosted, and a frontier tier for complex reasoning)
- **Agent billing: usage over seats**: why agent loops broke flat-rate pricing, with 2026 examples
- **The routing layer is changing hands**: Cursor sold and a sale of OpenRouter agreed in one quarter; keep the routing policy and data in your own hands
- **Cost per accepted task**: every cost of the workload, human review included, over the tasks that met their acceptance criteria, reported with the rejection, escalation, and unresolved rates

### 03.11 [Agent Harness Engineering](03_AI_Agents_Core/11_Agent_Harness_Engineering.md)
- What the Model Proposes and What the Runtime Enforces: task progress, tool use, context, memory, delegation, completion
- Kinds of State and Who Owns Them: session state, durable task state, conversation history, artifacts, long-term memory
- Resuming a Long-Lived Session: reconcile pending effects, refresh credentials, re-read files and policies, invalidate stale approvals
- Tools as Contracts: preconditions, effect class, identity, authorization, timeout meaning, typed errors, output limits, verification
  - Writing tools for agents (Anthropic, September 2025): consolidation, namespacing, concise responses, paging, errors that say what to change, held-out tool evaluation
- Prompt, Tool, Skill, Agent, or Workflow: the cheapest form that does the job; the Agent Skills format and its progressive loading
- Repository Instructions and Documentation as Context: the instruction hierarchy, and documentation as an injection path (ContextCrush, 2026)
- Long-Running Work: Handoffs, Resets, and Evaluators: two vendor case studies (2025, 2026), and components as assumptions to remove
- Budgets Across Nested Calls: reservation, reconciliation, and cancellation down the tree
- Completion Evidence: observations, explanations, and the record that links requirements to checks
- Measuring a Harness Change Against Rerun Noise: the harness-swap study and one component at a time
- Worked Example: A Dependency Upgrade Across 40 Repositories (illustrative)
- Design Exercise: Package a Procedure as a Skill

### 03.12 [Durable Execution and Side Effects](03_AI_Agents_Core/12_Durable_Execution_and_Side_Effects.md)
- The Unknown Outcome: A Refund in Four Steps: why a timeout establishes nothing about failure
- Idempotency Keys, Status Lookups, and Reconciliation: stable keys, provider deduplication, lookups, unresolved states, and where no exactly-once exists
- Journals and Checkpoints: What Was Recorded Before and After a Call: intent and result entries, the step in flight, and durability settings
- At-Least-Once Delivery and the Business Effect: redelivery, the inbox, and one effect per operation
- The Transactional Outbox and Inbox: a guarantee local to the boundaries it coordinates
- Two Agents, One Object: Versions and Concurrency Control: version checks on writes, conflicts as typed errors
- Compensation, and Effects That Cannot Be Undone: sagas whose compensations fail, and gates before irreversible effects
- Runs That Outlive a Deployment: Versioning and Cancellation: versioned workflow code and schemas, cancellation at safe boundaries
- Durable Execution Engines: event history, replay, deterministic code outside steps, and idempotent steps
- Replay Against a Live Rerun: reproducing logic against measuring behavior, and never repeating a business action
- Worked Example: A Refund Agent Across a Crash (illustrative, with a journal sketch)
- Design Exercise: Fault Injection Around a Write

---

## 04. Multi-Agent Systems

### 04.1 [Multi-Agent System Fundamentals](04_Multi_Agent_Systems/01_MAS_Basics.md)
- Why a single agent is not enough
- What a multi-agent system is
- Inter-agent communication protocols
- Agent roles and specialization
- Coordination challenges
- Agent lifecycle
- 8-question decision framework (including cost-focused criteria)
- Where multi-agent designs fit: a survey with no architecture counts, and task structure as the guide

### 04.2 [Multi-Agent System Patterns](04_Multi_Agent_Systems/02_MAS_Patterns.md)
- Architectural patterns as a design language
- Supervisor pattern
- Hierarchical agents
- Peer-to-Peer collaboration
- Debate pattern and its voting variant (Perplexity's Model Council, February 2026)
- Swarm Intelligence
- Mixture of Experts for agents
- Handoff pattern
- **Fan-Out/Fan-In**: parallel dispatch + aggregation (DAG with barrier sync)
- **Writing a Subagent Brief**: objective, output format, tools and sources, boundaries, effort, evidence, and escalation; Cognition's counterpoint and the condition that separates the two
- **When Single-Agent Suffices**: reasoning models reduce multi-agent need; multi-agent cost as a multiple of a single agent's

### 04.3 [Agent Orchestration](04_Multi_Agent_Systems/03_Agent_Orchestration.md)
- Coordinating autonomous agents, with theoretical foundations (Petri nets, process algebras, choreography)
- **Coordination Follows the Dependencies**: five questions before a split, structures by task, and why role labels create no boundary
- **Delegation as a Contract**: task, resources, effects, budget, deadline, evidence, and escalation; contract-first decomposition and liability firebreaks
- Routing and dispatching
- Load balancing
- Conflict resolution
- Consensus mechanisms
- Agent lifecycle management
- Scaling
- Design Exercise: A Polished Report Against Its Contract (with an acceptance check sketch)

### 04.4 [MAS Frameworks](04_Multi_Agent_Systems/04_MAS_Frameworks.md)
- Why frameworks are needed
- LangGraph: graph-oriented orchestration
- AutoGen: multi-agent dialog from Microsoft, archived in October 2026
- CrewAI: role-based collaboration
- Semantic Kernel: enterprise orchestration from Microsoft; planners replaced by function calling
- OpenAI Agents SDK: production handoffs, from Swarm
- Microsoft Agent Framework: successor to AutoGen and Semantic Kernel, and the migration
- Google ADK
- Comparison and selection; reasoning-model support as four behaviors to test

### 04.5 [Consensus and Reliability of Multi-Agent Systems](04_Multi_Agent_Systems/05_MAS_Consensus_and_Reliability.md)
- When agents must agree
- Types of consensus in AI systems
- Voting mechanisms
  - Simple Voting, Weighted Voting, Quorum
- Adversarial consensus: debates and verification
- Distributed consensus protocols (CFT, BFT)
- Market-based consensus mechanisms
- Error propagation: how errors spread in MAS
- **Measured failure modes**: herding (18 of 30 agents on one branch), queue collapse (2.4M polls, 117 jobs), false consensus, conflict escalation, emergent price collusion
- **Coordination buys breadth, not quality**: 27M vs 6.5M tokens, only 12 findings overlapping
- **Structure is not the lever**: prescriptive roles and CEO hierarchy gave negligible improvement, merge rates fell from 10 to 80 agents
- **Failure evidence across frameworks and configurations**: MAST failure categories and the 260-configuration comparison
- **A deployment review without copying the majority**: what deployed teams chose, and the questions to ask instead
- Evaluating multi-agent system quality

---

## 05. MCP Protocol (Model Context Protocol)

### 05.1 [MCP Basics](05_MCP_Protocol/01_MCP_Basics.md)
- A new standard for AI interaction
- The problem MCP solves
- What MCP is
- MCP Architecture (Host, Client, Server)
- MCP advantages
- MCP in the context of agent systems
- **Pinning revisions**: dated specification releases, two a year since October 2026, and SDK pinning
- **STDIO configuration as code**: OX Security's April 2026 findings and the nginx-ui endpoint flaw
- **MCP Apps**: interactive results in a sandboxed frame, the first official extension (January 2026)
- **MCP Server Cards and the registry**: capabilities readable without a session, and a registry that holds metadata only
- **MCP Tasks**: long-running operations with progress and cancellation, an extension since 2026-07-28
- **MCP 2026-07-28 revision**: stateless core, no handshake or sessions, MRTR replaces server-initiated requests, Tasks as an extension, mandatory caching fields, formal deprecation policy
- **Why MCP spread**: a shared pain, neutral governance, a two-sided network, and a published lifecycle
- **Protocols at different layers**: MCP (agent to tool), A2A (agent to agent), ANP (agent to open network), and when to adopt each

### 05.2 [MCP Components](05_MCP_Protocol/02_MCP_Components.md)
- Resources: access to data and content
  - URI schemes
  - MIME types
  - Resource templates
- Tools: executing actions
  - Input schemas
  - Annotations as untrusted hints (`readOnlyHint`, `destructiveHint`, `idempotentHint`, `openWorldHint`)
- Prompts: interaction templates
- Sampling: reverse model queries (**deprecated 2026-07-28**, migrate to a provider API)
- Elicitation and **MRTR**: the server states what it needs, the client retries
- Tasks: the `io.modelcontextprotocol/tasks` extension since 2026-07-28, polled via `tasks/get`
- Component interaction
- **Agent Plugins** (August 2026): `plugin.json`, `SKILL.md` skills, optional `mcp.json`, and why a plugin is a supply-chain dependency
- **WebMCP**: a page declares its own tools through `document.modelContext`, proposed in the W3C Web Machine Learning Community Group (August 2025)
- Lifecycle and discovery: four ways to find servers, and what a registry entry proves

### 05.3 [MCP Server Development](05_MCP_Protocol/03_MCP_Server_Development.md)
- Architectural principles
- Server lifecycle
- Transport mechanisms (stdio, Streamable HTTP)
- Error handling
- Security
- Testing MCP servers
- Monitoring and observability
- **Tooling for MCP servers**
  - FastMCP and the decorator model (`MCPServer` in Python SDK 2.0)
  - MCP Inspector: the unauthenticated local proxy fixed in 0.14.1
  - Choosing an SDK by conformance tier, and testing against the clients your users run
- Migrating an existing server to 2026-07-28 in ten steps

### 05.4 [MCP Client Integration](05_MCP_Protocol/04_MCP_Client_Integration.md)
- Client application architecture
- Connecting to servers
- Aggregating multiple servers
- Integration with language models
- User interface
- Client-side security, including STDIO configuration as code and token exchange for downstream calls

### 05.5 [Agent-to-Agent Protocol (A2A)](05_MCP_Protocol/05_A2A_Protocol.md)
- Inter-agent communication
- MCP vs A2A: different levels of abstraction
  - Vertical vs horizontal integration
  - Complementary protocols
- A2A Architecture
  - Agent Cards: JSON at `/.well-known/agent-card.json`, skills described by media types
  - Identity and trust: TLS, declared authentication schemes, signed cards
  - Tasks: states, polling, streaming, webhooks
  - Messages and Artifacts
- **Version and governance history**: Linux Foundation (June 2025), version 1.0 (March 2026), AAIF (August 2026)
- Security: authentication, least privilege through scoped credentials, audit trails
- Comparison with Agent Protocol, FIPA-ACL, and custom gRPC
- MCP + A2A integration
- **A third layer, agents signing in to businesses**: Personal Agent Protocol draft 0.1 (`poppy.json`, OAuth scopes, cross-channel tokens) and its gaps

---

## 06. RAG (Retrieval-Augmented Generation)

### 06.1 [RAG Basics](06_RAG/01_RAG_Basics.md)
- Problems RAG solves
  - Information freshness
  - Hallucinations
  - Domain-specific knowledge
- RAG system architecture
  - Indexing pipeline
  - Retrieval pipeline
  - Generation pipeline
- Where basic RAG fits, and when agentic RAG takes over
- **Practical pipeline**: ingest, chunk, embed, store, rerank, evaluate, and the kind of tool each stage needs
- Comparison with alternative approaches
- RAG quality metrics

### 06.2 [Chunking Strategies](06_RAG/02_Chunking_Strategies.md)
- Fundamental considerations
  - Chunk size
  - Overlap
- Splitting strategies
  - Fixed-size chunking
  - Structure-based
  - Semantic chunking
  - Recursive chunking
  - Agentic (LLM-based)
- Document type specifics
- Chunking optimization

### 06.3 [Embeddings and Vector Stores](06_RAG/03_Embeddings_and_Vector_Stores.md)
- The nature of embeddings
- How embedding models work
- Choosing an embedding model
  - Kinds: hosted APIs, open-weight models, small sentence-transformers
  - Multilingual testing
- Vector stores
  - Kinds: managed services, self-hosted engines, embedded databases, database extensions
  - Exit cost: a managed service can end (Chroma's October 2026 announcement)
- Index types (HNSW, IVF, PQ)
- Hybrid search
- Efficiency optimization, including Matryoshka embeddings (Kusupati et al., 2022)
- Monitoring and metrics

### 06.4 [Retrieval Methods](06_RAG/04_Retrieval_Methods.md)
- The role of retrieval in RAG
- Basic search methods
  - Semantic search
  - Keyword search (BM25)
  - Hybrid search
- Advanced retrieval techniques
  - Query expansion
  - HyDE
  - Multi-query retrieval
- Reranking: refining results
  - Cross-encoder reranking
  - Reranker options: hosted APIs, open-weight cross-encoders, LLM listwise rerankers
- Contextual retrieval
- Filtering and metadata
- Iterative and multi-hop retrieval

### 06.5 [Advanced RAG](06_RAG/05_Advanced_RAG.md)
- Beyond basic RAG
- **RAG architecture taxonomy**
  - Naive RAG (Retrieve-Read)
  - Retrieve-and-Rerank (two-stage)
  - Hybrid RAG (dense + sparse: BM25/TF-IDF)
  - Graph RAG (Microsoft GraphRAG, April 2024)
  - Multimodal RAG (CLIP-style embeddings, ColPali)
  - Agentic RAG Router (LLM selects the source)
  - Agentic RAG Multi-Agent (agent coordination)
- Corrective RAG (CRAG)
- Self-RAG
- GraphRAG's results (an LLM judge preferred it to naive RAG in 72-83% of comparisons on coverage) and cheaper graph approaches (LazyGraphRAG, LinearRAG)
- **Techniques that target specific failures**
  - CAG (Cache-Augmented Generation): the knowledge base preloaded into context with a precomputed KV cache
  - Late Chunking (Jina AI), chunking after full embedding
  - Contextual Retrieval (Anthropic): LLM generates context for chunks
  - ColPali: vision-language for multimodal retrieval
- Evaluation and quality improvement
- Performance optimization

### 06.6 [Late Interaction Retrieval](06_RAG/06_Late_Interaction_Retrieval.md)
- Problems with dense retrieval: the single-vector bottleneck
- Late Interaction: principles and advantages
  - Multi-vector document representation
  - MaxSim operator for scoring
  - Token-level matching
- ColBERT and its evolution
  - ColBERTv2: residual compression, denoised supervision, cross-encoder distillation
  - An index 6-10x smaller than ColBERT v1's
- Modern Late Interaction models
  - Jina-ColBERT-v2: multilingual, 8K context
  - GTE-ModernColBERT (LightOn, April 2025): long-document results from its model card
  - ColPali: Vision-Language Late Interaction
- PyLate: Python library for Late Interaction
  - Unified API and optimized inference
  - Hugging Face integration
- Hybrid Architecture: Dense + Late Interaction
- Trade-offs and when to use

### 06.7 [Knowledge Ingestion and Lifecycle](06_RAG/07_Knowledge_Ingestion_and_Lifecycle.md)
- Parsing quality and retrieval quality measured apart: the OCR cascade into answers, and wrong retrieved values adopted over correct knowledge
- The provenance record every extracted unit carries, and extraction failures caught before text counts as evidence
- Hard documents: tables, scans, charts, footnotes, spreadsheets, code, and mixed languages, with the parser path to test first
  - Pipeline tools against vision-language models by document type
  - Two parser benchmarks that each placed their maker's parser above the other maker's
  - Docling, MinerU, and olmOCR as dated examples, with their licenses
- What happens to every derived copy on revision, a new embedding model or parser, revocation, deletion, conflict, and an unavailable source
  - Embeddings as copies, logical deletes, tombstones, and backups
  - Lineage records, with a tested sketch that finds every affected artifact
  - Index generations, change data capture, reconciliation, and a freshness objective
- Permission-sensitive retrieval: an authorized search space against a late filter, caches keyed by permission scope, and revocation latency
- Question contracts: six kinds of question and the coverage each needs, an input manifest, and adversarial fixtures
- Worked example: a supplier-contract repository over one quarter
- Design exercise: one corpus, three contracts, and a revocation

### 06.8 [Structured Data and Semantic Layers](06_RAG/08_Structured_Data_and_Semantic_Layers.md)
- How a query that runs returns a plausible wrong number: join fan-out, missing exclusions, date semantics, nulls, units, and scope
- Model the data first: semantic layers that fail closed, a vendor benchmark with a modeled project, and a semantic-layer document in the prompt
- From intent to a governed computation: eight checks, with a tested sketch that contrasts a naive query with a governed metric
- When the model writes SQL: six layers of control, prompt-to-SQL injection, and row-level security that table owners bypass
- Benchmarks as dated evidence: BIRD and its label noise, Spider 2.0, BIRD-Interact, DSBench, and MLE-bench
- Routing a question to its authoritative source when a table and a document disagree
- Worked example: "How much did we make last quarter?"
- Design exercise: one question over a table and a folder of reports

---

## 07. Frameworks

### 07.0 [AI Frameworks Overview](07_Frameworks/00_Frameworks_Overview.md)
- Framework categories: model clients, building blocks, agent harnesses, orchestration graphs, role-based multi-agent frameworks, managed services, low-code platforms
- Three levels of build choice: call the model, run an open harness, or rent the harness as a service
- What a framework buys and what it costs: churn, leaky abstractions, built-in assumptions, exit cost
- Exit cost, with AutoGen, Semantic Kernel, the Assistants API, OpenAI's hosted Evals, and Gemini CLI as 2025-2026 history
- How to evaluate a framework, and choosing by situation with the case that changes the choice
- DSPy: optimizers chosen by bottleneck, budget, and metric; Recursive Language Models as `dspy.RLM`
- Red flags when choosing

### 07.1 [LangChain4j](07_Frameworks/01_LangChain4j.md)
- A design case for the typed AI service: an interface the framework implements by calling a model
- The pattern built with the Java standard library: annotations, a dynamic proxy, and an enum return type checked against the reply
- Memory, tools, retrieval, guardrails, and decision models behind the interface
- What the pattern hides: the assembled request, the tool loop and its cap, tool exceptions, malformed replies, a shared memory by mistake
- How to evaluate it and how to leave it: framework types kept out of the interface
- How LangChain4j changed, 2023 to 2026, as dated history

### 07.2 [Spring AI](07_Frameworks/02_Spring_AI.md)
- A design case for portable model interfaces chosen by configuration and for an interceptor chain around every model call
- The advisor chain in plain Java: a budget check that answers without the model and a memory advisor, with the ordering rules
- What belongs outside the chain: retries on the model client, which moved to vendor SDKs for the OpenAI and Anthropic clients in Spring AI 2.0, and caching in provider options
- Tools registered explicitly, retrieval, and MCP in both directions
- A metadata filter is a query language: the 2026 filter-injection fixes
- How to evaluate it and how to leave it

### 07.3 [Semantic Kernel](07_Frameworks/03_Semantic_Kernel.md)
- A design case for a kernel that holds model services and plugins
- Semantic and native functions with one shape, in a plain Python sketch
- Planners, a retired feature: STRIPS and PDDL roots, and the move to automatic function calling
- Memory as retrieval, and the move from memory stores to vector store connectors as dated history
- How to evaluate it inside the support window, and the migration to Microsoft Agent Framework

### 07.4 [JAX Ecosystem](07_Frameworks/04_JAX_Ecosystem.md)
- JAX philosophy: NumPy + Autodiff + XLA
- Key transformations (jit, grad, vmap, pmap and shard_map)
- Ecosystem: Flax (Linen and NNX), Optax, Orbax
- JAX vs PyTorch: when to choose which
- Practical patterns
- Migrating from PyTorch

### 07.5 [AWS Strands Agents](07_Frameworks/05_AWS_Strands_Agents.md)
- A design case for the model-driven agent and for a gateway that mediates tools and policy
- Model-driven against graph-driven designs, and the workloads that suit each
- A bounded model-driven loop in plain Python, its levers, and its failure modes
- Multi-agent patterns in Strands 1.0: agents as tools, swarms with explicit limits, graphs, and handoff to a person
- AgentCore Gateway and Policy: one MCP endpoint, and a Cedar policy checked on every tool call before it runs
- Dated history of Strands and AgentCore, 2025 and 2026; how to evaluate it and how to leave it

### 07.6 [Python Engineering for AI Systems](07_Frameworks/06_Python_Engineering_for_AI_Systems.md)
- What an AI component adds to ordinary Python engineering, and a plain Python baseline
- Project engineering: pinned interpreter, lockfile with hashes, images by digest, linting and type checking as CI gates
- Typed boundaries: annotations, runtime validation, domain rules, and authorization; strict against coercing validation; discriminated unions; schema versions
- Asynchronous execution: task groups, cancellation that propagates, deadlines, bounded parallelism and backpressure, blocking and CPU-bound work, free-threaded builds
- Application integration: services and workers, streaming, database sessions, graceful shutdown, a callable component's contract
- Testing without model calls: two kinds of test double, contract fixtures, offline checks against opt-in live evaluations
- Operations: one retry layer over the provider SDK's own, budgets, rate limits, recovery, upgrades
- The agent stack in four layers; checkpoints against shared stores; durable engines against step persistence; patterns shared across languages
- Constrained decoding as a serving mechanism, and engines' schema coverage (JSONSchemaBench)
- The computational repertoire beyond model calls
- Supply chain practice: hashes, digests, commit pins, provenance and its limits, the LiteLLM compromises
- A design exercise: a Python component inside a Java system

---

## 08. Structured Outputs

### 08.1 [Structured Output Techniques](08_Structured_Outputs/01_Structured_Output_Techniques.md)
- When text is not enough
- The unstructured text problem
- Structured output guarantee levels
  - Prompt-based
  - JSON mode
  - JSON Schema and function calling, with constrained decoding where the provider enforces the schema
  - Schema + validation + retry
- Choosing the method for your task
- **Mechanisms for structured output**: native modes, forced tool calls, constrained decoding in your own stack, and templates, with vendors as dated examples
- **Structured Extraction Tooling** (Instructor, BAML, Outlines: dev/production/cost-critical)
- **Token-Oriented Object Notation (TOON)**: fewer tokens than JSON for uniform arrays, less against compact JSON
- Typed mapping in application frameworks, and the two choices it hides
- **Decision models** (autumn 2026): typed predicate, choice, and score answers without text, and how to measure calibration before choosing a threshold

### 08.2 [Data Extraction](08_Structured_Outputs/02_Data_Extraction.md)
- Turning chaos into order
- Types of extraction tasks
  - Entity extraction
  - Relationship extraction
  - Attribute extraction
  - Document structuring
- Extraction strategies
- Working with context
- Handling ambiguity
- Scaling extraction
- **Multi-modal extraction**: ColPali (vision-based, no OCR, 81.3 against 65.5 to 67.0 nDCG@5 on ViDoRe)
- Extraction with a validation loop

### 08.3 [Validation and Error Handling](08_Structured_Outputs/03_Validation_and_Error_Handling.md)
- Why the model is not always right
- Validation levels
  - Syntactic validation
  - Structural validation (JSON Schema)
  - Semantic validation, including business rules
  - Consistency validation
  - External validation
- Error handling strategies, and a cap on retries
- Feedback loops (retry with correction)
- Handling edge cases
- Logging and monitoring
- Validation with retries, stage by stage, and self-checking

### 08.4 [Semantic Pipelines](08_Structured_Outputs/04_Semantic_Pipelines.md)
- The shape: declarative semantic operators over records, each defined by a gold algorithm, against an agent loop per record
- Cascades with guarantees: proxy and oracle, thresholds learned on an oracle-labeled sample, targets relative to the oracle, and a tested binomial rule
- Rewriting the pipeline: DocETL's rewrite directives and plan evaluation, and Abacus as a cost-based optimizer
- Semantic operators in data warehouses as dated examples, and the NULLs a function returns for records it could not process
- Run-to-run variance at temperature 0, and the rules for recording and reporting results
- Evaluating against two references, with coverage, traceability, and stability
- When not to build a semantic pipeline
- Design exercise: three builds of one support report

---

## 09. Conversational AI

### 09.1 [Dialog Management](09_Conversational_AI/01_Dialog_Management.md)
- Conversation as a dance
- Anatomy of a dialog
- Dialog state
- Intent recognition
- Slot filling
- Multi-turn dialogs

### 09.2 [Conversation Design](09_Conversational_AI/02_Conversation_Design.md)
- The art of dialogue
- Conversation flows
- Handling misunderstandings
- Fallback strategies
- Personality and tone
- Greetings and farewells
- Handling problematic situations
- Personalization

### 09.3 [Voice and Multimodality](09_Conversational_AI/03_Voice_and_Multimodality.md)
- Voice interface: from sound to meaning
  - Speech-to-Text
  - Text-to-Speech
- Voice agent architecture
- **Voice timing**: end of turn, interruptions, speculative work, what the user heard against what the model generated, with a tested sketch and a design exercise
- **MCP Integration for Voice Agents** (latency budgets, speech-friendly tool responses)
- **Native speech-to-speech**: the Realtime API's history, full duplex and the second meter, session limits, and leaderboards against your own calls
- Latency against human turn gaps (Stivers et al., 2009) and ITU-T G.114
- Voice interface design specifics
- Security and ethics of multimodal systems
- **Buying a voice stack**: four kinds of provider, total cost per resolved call, the build-or-buy crossover, and emotion detection under the EU AI Act

### 09.4 [Multimodal Agents](09_Conversational_AI/04_Multimodal_Agents.md)
- What a vision-language model adds to a conversation, and combining modalities in one conversation
- Grounding an answer in the original artifact: provenance for every value, stages scored apart, models that pointed at their evidence poorly, and a tested check that fails a right total over wrong cells
- Multimodal retrieval: ViDoRe V3, ColPali's storage and pooling, and embedding upgrades that require re-embedding
- Screens: ScreenSpot-Pro and the coordinate frame after resizing
- Video: scoring related questions together (Video-MME-v2)
- What an image costs: tokens for one 1080p screenshot by provider and setting, as documented in November 2026
- Evaluating multimodal outputs, and images, screens, and audio as attack surfaces
- Design exercise: evidence from scans, tables, and charts

### 09.5 [Agent Task Interfaces](09_Conversational_AI/05_Agent_Task_Interfaces.md)
- Task status as an application model: states set by the runtime from recorded events, outcome unknown after a timed-out write, and protocol task states as a floor
- Showing the artifact and the exact operation first: explanations that raised acceptance whether or not the AI was right, reasoning that rarely mentioned a planted hint, and OWASP's agentic guidance on previews
- Approval bound to the action: the approval record, precedents in payment authentication, protected branches, and saved plans, the check in the runtime, scope, expiry, and approval fatigue
- Progress, disconnected clients, and notifications; accessible status messages and time limits (WCAG 2.2)
- Cancellation and undo, drafts with revisions, and resumption that checks the world again
- The human's responsibility: four operating models of review, planted errors, sample sizes, human oversight in the EU AI Act, and named owners
- Agent-to-interface protocols as dated examples (AG-UI 1.0, A2UI 0.9, MCP Apps), and when a chat reply is enough
- Worked example with a tested approval check, and a design exercise: an approved draft, edited and published

---

## 10. Fine-Tuning

### 10.1 [Fine-Tuning Basics](10_Fine_Tuning/01_Fine_Tuning_Basics.md)
- What fine-tuning is
- Where fine-tuning fits in the methods ecosystem
- When fine-tuning is justified
- When fine-tuning is not appropriate
- Choosing an intervention from the observed failure, and the targets an adaptation can change
- The adaptation-target map in practice: one diagnosis per target, from symptom to change and check
- Data requirements for fine-tuning
- Cost and resources
- Risks and limitations
- Design exercise: one failure class, several interventions, after repairing a leaky baseline

### 10.2 [Data Preparation](10_Fine_Tuning/02_Data_Preparation.md)
- The importance of data quality
- Data sources
- Data formats (JSONL, conversations)
- Structure of a quality example
- Data quality criteria
- Cleaning and filtering
- Data augmentation
- Train/validation/test split
- Handling imbalance
- Dataset documentation

### 10.3 [Techniques and Evaluation](10_Fine_Tuning/03_Techniques_and_Evaluation.md)
- Full fine-tuning vs Parameter-Efficient methods
- LoRA: Low-Rank Adaptation
  - Rank selection
  - Target modules
  - Alpha parameter
- LoRA hyperparameter selection: every layer including the MLP, a learning rate about ten times full fine-tuning's, and rank 1 for RL
- QLoRA: quantized adaptation, and its speed cost
- DoRA and GaLore, with a PEFT comparison table
- Hosted fine-tuning APIs, and the exit risk when a provider winds one down (OpenAI, 2026)
- Fine-tuned model quality evaluation
- Metric types
- Iterative improvement process
- Production monitoring
- Model versioning and management

### 10.4 [RLHF and Alignment](10_Fine_Tuning/04_RLHF_and_Alignment.md)
- Why classical fine-tuning is not enough
- RLHF architecture
  - Three stages: SFT, a reward model trained with the Bradley-Terry loss, and PPO with clipping and a KL penalty
  - Failure modes: reward hacking, Goodhart's law, mode collapse, specification gaming
  - Scale and cost of RLHF
- DPO: Direct Preference Optimization
  - Advantages, and its limits under noisy preferences (rDPO)
- Beyond DPO: ORPO, KTO, IPO, SimPO, GRPO
- RLAIF: AI as annotator, and Constitutional AI

### 10.5 [RLHF Alternatives](10_Fine_Tuning/05_RLHF_Alternatives.md)
- Problems with classical RLHF
  - PPO instability
  - Computational cost
  - Reward model bottleneck
- DPO: Direct Preference Optimization
  - Closed-form reward optimization
  - Reference model requirement
  - Practical implementation
- KTO: Kahneman-Tversky Optimization
  - Binary signal (no paired comparisons)
  - Loss aversion principle
  - Working with imbalanced data
  - SFT optional with a strong enough base model
- ORPO: Odds Ratio Preference Optimization
  - No reference model needed
  - SFT + alignment in one step
- SimPO: Simple Preference Optimization
  - Length normalization
  - Maximum simplicity
- GRPO: Group Relative Policy Optimization, with group-relative advantages in place of a value model
  - Variants that change the clipping (DAPO, GSPO, CISPO), compared in a study of 400,000 GPU-hours
- Online DPO and iterative methods (online IPO, SPPO)
- OpenAI's reinforcement fine-tuning (2025) and its wind-down
- Method comparison table, and published comparisons, among them two studies that found tuned PPO ahead of DPO
- Hugging Face TRL Integration
- **Training tool-using agents with RL**: when to train at all, verifiable rewards, environments that reset, and open trainers
- **Trajectories as training data**: equal credit across steps, rewarded fixes that were wrong, and five concerns to check before a run
- **The model, tool, and environment boundary**: what training validates, model output as a candidate label, and an RL policy against an authorization policy
- **Experiment**: two rewards for one simulated refund task, with an exercise

### 10.6 [Test-Time Compute](10_Fine_Tuning/06_Test_Time_Compute.md)
- OpenAI o1/o3: a reasoning breakthrough
  - AIME 2024: 9% (GPT-4o) to 74% (o1), single sample, and why sampling settings change such figures
  - Extended thinking and self-correction
- Test-Time Compute mechanisms
  - Process Reward Models (PRMs)
  - Best-of-N Sampling
  - Self-Consistency
  - Tree Search with Value Function
  - Budget Forcing
- DeepSeek-R1: Open-Source Reasoning
  - Pure RL approach
  - Distillation into small models
- **The Test-Time Compute Paradox**: longer CoT does not guarantee better answers; inverse scaling on purpose-built tasks, and higher reasoning effort lowering accuracy in most HAL runs
- Reasoning illegibility, and what a monitor in the reward or a length penalty does to monitorability
- **Reasoning for Verification, Not Generation**: cheap model generates, reasoning model verifies (cost optimization)
- Compute-Optimal Inference Strategies
  - About 4x less compute than best-of-N in one math study (Snell et al.)
  - When extra test-time compute beats a larger model: question difficulty for the base model and inference volume
  - Smaller models + TTC vs larger models

### 10.7 [Synthetic Data](10_Fine_Tuning/07_Synthetic_Data.md)
- Self-Instruct: instruction generation
  - Self-Instruct pipeline
  - Limitations and risks
- Evol-Instruct: complexity evolution
  - Evolution types (constraints, deepen, concretize)
  - WizardLM results
- Distillation: teacher to student
  - Response, Rationale, Preference distillation
  - Legal and ethical considerations
- Data Augmentation for Fine-Tuning
  - Paraphrasing, Back-translation
  - Style transfer
- Quality Control for Synthetic Data
  - Multi-layer filtering
  - LLM-as-Judge
- Model Collapse: the danger of the synthetic loop
  - Collapse mechanism
  - Mitigation strategies
- Practical Pipelines

### 10.8 [Continued Pretraining](10_Fine_Tuning/08_Continued_Pretraining.md)
- What continued pretraining is, and where it sits beside pretraining, SFT, and RLHF
- When CPT is needed and when it is excessive
- Mechanics: objective, learning rate schedule, and token volumes as rules of thumb
- Catastrophic forgetting
  - Mitigation: data mixing, replay, EWC, layer-wise learning rates, checkpoint averaging
- Domain-adaptive pretraining (DAPT) against task-adaptive pretraining (TAPT), with BERT-era and LLM-era examples
- CPT for low-resource languages
- Practical recommendations: data preparation, base model choice, domain and general perplexity
- CPT vs SFT: a decision tree by data volume and domain shift
- Combining CPT, SFT, and preference tuning

### 10.9 [Preference Data](10_Fine_Tuning/09_Preference_Data.md)
- The importance of quality preference data for alignment
- Bradley-Terry model
  - Mathematical formulation and its assumptions
  - Elo ratings for ranking responses and curating data
- Collecting preference data
  - Human, AI, and user-feedback sources, and user feedback as a proxy for quality
  - Inter-annotator agreement, and what kappa labels miss
  - Active learning for efficient collection
- Data quality and its impact
  - Four kinds of label problem: random corruption, systematic mislabeling, legitimate disagreement, a poorly defined target
  - Random noise costs data: the shrinking margin, rDPO, and noise-injection experiments
  - Systematic bias moves the target: length and sycophancy
- Synthetic preferences (RLAIF): when to use AI evaluation, judge validation, position bias

### 10.10 [DoRA and Advanced PEFT Methods](10_Fine_Tuning/10_DoRA_and_Beyond.md)
- Beyond LoRA: the evolution of PEFT methods
- DoRA (Weight-Decomposed Low-Rank Adaptation)
  - Decomposition: magnitude + direction
  - ICML 2024 results: +3.7 points over LoRA on LLaMA-7B commonsense reasoning
- GaLore (Gradient Low-Rank Projection)
  - Full-parameter training with memory close to LoRA's at equal rank, at a time cost
- QA-LoRA: Quantization-aware LoRA, so the merged model stays quantized
- LongLoRA: Efficient long context fine-tuning
- Method comparison table
- Decision framework: when to choose what, and checking the LoRA baseline behind a reported gain

---

## 11. Evaluation & Testing

### 11.1 [Metrics and Benchmarks](11_Evaluation_Testing/01_Metrics_and_Benchmarks.md)
- Why LLM evaluation is a hard problem
- Multi-dimensionality of quality
  - Correctness, Relevance, Completeness
  - Conciseness, Coherence, Fluency
  - Usefulness, Safety
- Automatic text-matching metrics
  - Exact Match
  - Token F1
  - BLEU
  - ROUGE
- Limitations of text metrics
- Semantic metrics
  - Embedding similarity
  - BERTScore
  - MoverScore
- How benchmarks saturate: knowledge, code, abstract reasoning (ARC-AGI-1 to ARC-AGI-3), terminal work
- Reading a benchmark result: harness, who ran it, margin and rerun noise, version, contamination
- **The SWE-bench record (2024 to 2026)**: SWE-Bench+ leakage and weak tests, Verified dropped (February 2026), about 30% of Pro broken (July 2026), Pro V2 saturated at launch
- Agent-specific evaluation benchmarks
  - GAIA, tau-bench (Tool-Agent-User) and pass^k, AgentBench, ToolBench, MCP Atlas, ITBench-AA
  - METR time horizons (doubling about every 89 days since 2024, Time Horizon 1.1)
  - Agent trajectory evaluation
- Preference leaderboards and private variant testing
- Benchmark selection for production
- **Cost per Correct Answer**: and the price of errors
- **What Benchmarks Don't Measure**: error recovery, cost efficiency, consistency, composability; grading the result and the constraints, with CuP in brief
- Principles of metric selection
- Building an evaluation dataset

### 11.2 [Human Evaluation](11_Evaluation_Testing/02_Human_Evaluation.md)
- Where human judgment belongs, and where authoritative state and tests do better
- Task design for evaluators
- Rating scales (Likert, ordinal)
- Pairwise comparison
- Evaluator selection
- Number of evaluators and statistical power
- Bias in human evaluation
- Organizing the evaluation process
- When to use human evaluation

### 11.3 [LLM as Judge](11_Evaluation_Testing/03_LLM_as_Judge.md)
- The idea of using LLMs for evaluation
- G-Eval: chain-of-thought steps and probability-weighted scores
- LLM-as-Judge architecture
- The judge prompt
- Evaluation modes
  - Single rating
  - Reference-based
  - Pairwise comparison
  - Multi-aspect
- LLM judge biases
  - Self-enhancement bias
  - Verbosity bias
  - Position bias
  - Sycophancy
- Attacks on the judge: a fixed null reply, single-token replies, and the judged output as untrusted input
- Calibration and validation
- Agreement beyond chance: kappa against percent agreement, and the judge's two error rates
- Reliability improvement strategies
  - Multi-judge, chain-of-thought, self-consistency
  - Randomized position, criteria decomposition, confidence estimation, reference grounding
- When to use LLM-as-Judge
- What a production judge misses: defects in state carried across turns
- Specialized evaluation types, multimodal judges included
- Practical implementation: criteria, parsing, pairwise and multi-judge aggregation
- Practical judge prompts: single rating, pairwise comparison, and multi-aspect evaluation

### 11.4 [Continuous Evaluation](11_Evaluation_Testing/04_Continuous_Evaluation.md)
- From one-time evaluation to continuous monitoring
- Continuous evaluation system architecture
- Sampling strategies
  - Random sampling
  - Stratified sampling
  - Importance sampling
  - Error-triggered sampling
  - Coverage sampling
  - Practical starting point: 5-10% random, 100% for high-risk
- **Simulation Testing with Synthetic Personas** (Maxim AI, DeepEval)
- Agent eval suites: tasks, trials, graders, transcripts, and outcomes
  - Capability and regression suites, clean trials, and transcripts read as a required step
  - Grading outcome, constraints, explanation, and cost apart, with a tested grader sketch
  - Fault injection with fakes and with live models
  - Held-out cases, paired comparisons under equal budgets, and open-source harnesses as dated examples
- **CuP: Completion under Policy**: task success + policy compliance
- A/B testing
- A/B test metrics
  - Guardrail metrics
  - Primary metrics
  - Secondary metrics
- Statistical significance
- Regression detection after provider updates: aliases, snapshots, product against API
- Regression testing in CI/CD; an eval suite that survives a platform shutdown
- Monitoring and alerting
- Feedback loops
- Organizational aspects

### 11.5 [RAG Evaluation](11_Evaluation_Testing/05_RAG_Evaluation.md)
- Problems with older benchmarks: MS MARCO, SQuAD, Natural Questions, HotpotQA
- BEIR Benchmark
  - 18 datasets
  - Zero-shot evaluation protocol
  - Metrics: nDCG@10, Recall@100
- FreshStack
  - Recent data and real user queries
  - Multi-domain evaluation
  - Anti-leakage, with a caveat for models with later training cutoffs
- 4 dimensions of RAG quality: retrieval quality, generation faithfulness, answer correctness, latency and cost
  - Illustrative targets, calibrated on your own labeled queries
- 8 scenarios before production, and fixtures for revised, revoked, and deleted documents
  - Failure mode analysis
  - Edge cases
  - Adversarial queries
- RAGAS Framework
  - Faithfulness: supported claims over all claims
  - Answer Relevance: correspondence to the question
  - Context Precision: relevant chunks ranked first
  - Context Recall: coverage completeness
- Evaluation without ground truth: LLM-as-Judge, user feedback signals, comparative evaluation
- Practical approaches: claim-level faithfulness, BEIR runs, a production evaluator, scenario tests

### 11.6 [Evaluation Integrity](11_Evaluation_Testing/06_Evaluation_Integrity.md)
- Three conditions for a score to mean something, and prevention over detection
- Six failure types and the response to each, with the SWE-bench family as the case
- Contamination: canary strings, date splits, fresh copies of a benchmark, and why detection after the fact is weak
  - Prevention through post-cutoff, refreshed, private, and in-house task sets, with their limits
- Leakage and harness exploits during the run: git history, an exploit agent, empty replies counted as successes
  - A tested sketch of a grader that passes a null agent
- Agents that game their tests: reward hacking rates, impossible tasks with an exit, visible against held-out tests
- Maintaining the verifier: unearned passes across model generations, a four-step repair cycle, versions and names
- Who built the benchmark: benchmarks made by makers, and evaluation ownership
- Evaluation awareness and sandbagging
- A checklist before trusting a score, with its limits
- Design exercise: verify the verifier

### 11.7 [Data Validity and Uncertainty](11_Evaluation_Testing/07_Data_Validity_and_Uncertainty.md)
- The data contract and six review questions for labels
- Leakage and splits: group and chronological, and the failure each prevents
- Selective labels (contraction) and performative prediction
- Behavioral signals as proxies: good abandonment, follow-up patterns, thumbs data, the April 2025 GPT-4o rollback; a five-step validation, the unobserved route, signal provenance
- Label noise: four kinds of label problem, the 1 - 2e margin and the data cost of random flips, systematic bias
- Underspecification and stress tests chosen from the project's failure mechanisms
- Uncertainty that changes the action: calibration against discrimination, thresholds as decisions, deferral with coverage (selective classification, SimpleQA)
- The value of another observation; the evidence record
- Two design exercises

### 11.8 [Evaluating Context Interventions](11_Evaluation_Testing/08_Evaluating_Context_Interventions.md)
- What counts as a context intervention: instruction files, skills, documentation indexes, retrieved references, memory, playbooks, reference layers; supplied, read, applied, improved
- Evidence with versions: the AGENTS.md study, SkillsBench in two versions, an index against a skill, llms.txt requests, playbook collapse under rewriting, NoLiMa and prompt format
- Six categories of material and the content-removal experiment
- Conditions A to E with a rerun, content contrasts tied to hypotheses, placement held fixed
- Tasks that can show harm: activation, changed, and control cases; contrasting pairs; held-out tasks; no credit for breadth
- Content, delivery, and use failures, and the reviewer-selected card as a diagnostic
- Scoring: seven dimensions, failure counts, blinded grading, length control, two views of cost
- Statistics for few tasks: paired differences, tasks as clusters, a noise band from a rerun, success criteria before the run
- When an intervention earns a default place, and the case of facts the model cannot infer
- Worked case: this course's pilot of its own agent layer
- A design exercise on small decisions in Java, Python, and Rust

---

## 12. Observability

### 12.1 [Tracing and Logging](12_Observability/01_Tracing_and_Logging.md)
- Unique challenges of LLM system observability
- Three pillars of observability (Logs, Metrics, Traces)
- Anatomy of an LLM application trace
- What to include in a trace
- Structured logging
- OpenTelemetry for LLMs
  - GenAI semantic conventions: still in development in 2026, with renamed attributes, so pin the version
- Specialized LLM observability platforms: framework-native, self-hostable open source, proxy gateways
- Storage and retention

### 12.2 [Metrics and Dashboards](12_Observability/02_Metrics_and_Dashboards.md)
- Metrics philosophy in the world of language models
- LLM system metrics hierarchy
- Tokens as the currency of the LLM economy
- Latency: from first token to completion
  - Time to First Token (TTFT)
  - Percentiles (P50, P95, P99)
- Quality metrics: measuring the immeasurable
  - Faithfulness, Relevance
  - Hallucination rate
- Business metrics and ROI
  - Cost per conversation
  - Resolution rate
  - User satisfaction
  - Counter-metrics beside each business metric
- Metrics collection architecture
- Dashboards: from information to understanding
- Alerting: balancing sensitivity and noise
- Cost monitoring and budgeting
- Production quality monitoring

### 12.3 [LLM Debugging](12_Observability/03_LLM_Debugging.md)
- Step 1, classify the symptom: five layers with their first checks, slowness and cost, the failing step in a chain or agent
- Step 2, reproduce the failure from the logged request: why seed and temperature 0 do not repeat hosted output, snapshots, production replay
- Step 3, change one thing, stated as a testable hypothesis
- Step 4, measure the fix over repeated runs: the zero-failure bound, the regression set, canary rollout
- RAG debugging workflow: retrieval, ranking, context assembly, generation, and working back from the grounding ratio
- Hallucination detection in production: consistency, grounding ratio, contradiction tracking, fact validation
- Anomaly detection: z-score, CUSUM, EWMA, PSI
- Worked example: a wrong answer traced to a superseded document (illustrative)
- Design exercise: an intermittent parse failure

### 12.4 [AgentOps](12_Observability/04_AgentOps.md)
- AgentOps: DevOps + MLOps for AI agents
- Evolution: DevOps, then MLOps, then LLMOps, then AgentOps
- AgentOps Lifecycle
  - Plan: scope and architecture decisions
  - Build: prompts, tools, and guardrail rules under version control
  - Evaluate: pre-production testing and red teaming
  - Deploy: canary, A/B testing, shadow mode, gradual rollout
  - Monitor: real-time observability and alerting
- Key AgentOps metrics, baselined per intent or policy
  - Session Success Rate
  - Token Efficiency
  - **Agent-Specific Quality:** Loop Detection Rate, Decision Quality, Planning Efficiency
  - Guardrail Trigger Rate, with violations and PII leaks treated as incidents
- Tool categories: tracing and evaluation platforms, evaluation frameworks with plan-quality and plan-adherence metrics, framework-native debuggers, session replay
- Incident Response for agents
- Multi-agent observability: cross-agent trace links and delegation chains
- Knowledge base freshness monitoring: revision lag against a freshness objective, and coverage calibrated on labeled queries
- Agent health scoring, with safety as a gate outside the average
- Session-based instrumentation and three alert thresholds

---

## 13. Deployment

### 13.1 [Deployment Strategies](13_Deployment/01_Deployment_Strategies.md)
- Deployment specifics in the language model world
- LLM application architecture
  - API Gateway
  - Application Layer
  - LLM Orchestration Layer
- Synchronous deployment pattern
- Asynchronous pattern with polling
- Server-Sent Events and streaming
- WebSocket for interactive agents
- Circuit Breaker and Fallback strategies
- **Multi-Provider Failover Architecture** (LiteLLM, cost-aware routing), with the proxy library locked by hash and digest
- **Serverless Deployment** (Lambda/Cloud Functions, constraints and when to use)
- **Agent-Specific Deployment** (long sessions, graceful termination, resource unpredictability, shm-size)
- Timeout management
- LLM response caching
  - Exact match caching
  - Semantic caching

### 13.2 [Containerization and Kubernetes](13_Deployment/02_Containerization_and_Kubernetes.md)
- Containerization as the foundation of modern deployment
- Docker image optimization
  - Multi-stage builds
- Configuring JVM for containers
- Health checks and graceful shutdown
- Docker Compose for local development
- Kubernetes: basics for LLM applications
  - Deployments and rolling updates
- Service and Ingress
- Horizontal Pod Autoscaler
- Resource Management
- ConfigMaps and Secrets

### 13.3 [CI/CD and Self-Hosted](13_Deployment/03_CI_CD_and_Self_Hosted.md)
- Continuous integration for LLM applications
- CI Pipeline structure
- Continuous Deployment and release strategies
  - Canary deployments
  - Blue-green deployments
- Smoke Tests and Quality Gates
- Self-hosted models: why and when
- vLLM: high-performance inference
- Infrastructure for GPU workloads
- Inference optimization
- Hybrid approach: self-hosted + cloud
- Inference server monitoring
- **Policy gates for generated infrastructure**: 16,326 exposed Supabase databases and the CI checks that catch them

### 13.4 [Reliability Engineering for Agents](13_Deployment/04_Reliability_Engineering_for_Agents.md)
- Single-Run Success and pass^k: pass@k against pass^k, their estimators, rerun noise, and a verifier in the loop
- What Reliability Measures Beyond Success: twelve metrics in four groups, tested on 15 models
- A Reliability Profile for One System: repeated attempts, harmless changes, impossible tasks, consequence classes, and unauthorized successes
- Compounding: Why Long Workflows Fail More Often, with an illustrative model and what deployed teams reported
- Service Level Objectives on Agent Behavior: judged verdicts as indicators, the judge's own error, error budgets, and burn-rate alerts
- Uncertainty, Abstention, and Escalation: stated confidence, semantic entropy, and conformal procedures
- Incidents: Reproducibility Bundles, Owners, and Runbooks, with fallbacks tested like the primary
- Worked Example: A Support Agent Before Launch (illustrative, with a pass^k sketch)
- Design Exercise: An Incident Drill for One Agent

---

## 14. Security & Safety

### 14.1 [Prompt Injection](14_Security_Safety/01_Prompt_Injection.md)
- A new class of vulnerabilities
- OWASP Top 10 for LLM Applications (2026 edition)
- **OWASP Top 10 for Agentic Applications** (December 2025): ASI01-ASI10 (goal hijack, tool misuse, identity and privilege abuse, supply chain, and six more)
- **Cyber-capable models (2026)**: gated access, how to read their capability numbers, and discovery outpacing repair
- Anatomy of direct injection attacks
- Indirect Prompt Injection: the hidden threat, documentation servers included
- Injection through images, screens, and audio: visual injection on computer-use and browser-use agents, text revealed by image downscaling, faint text in screenshots, and a less defended audio channel
- Jailbreaking: bypassing restrictions
- Multi-layered defense, **Spotlighting** technique
- Sandwich Defense and context isolation
- LLM-as-Guard: using the model for protection
- Measuring a defense against an adaptive attacker: 12 defenses broken, an action classifier bypassed after a fixed benchmark logged zero, and a red team against blocking monitors
- System prompt protection
- Defense examples: attack strings, a sandwich prompt, a guard check that fails closed, and a sanitizer for invisible characters
- Real-world incidents and design rules: CVEs (EchoLeak, the Copilot auto-approval injection, CurXecute), agentjacking and dependency invention, the lethal trifecta, and the Agents Rule of Two

### 14.2 [Data Protection](14_Security_Safety/02_Data_Protection.md)
- New dimensions of the privacy problem
- PII Detection: the first line of defense
- Masking and anonymization
- System prompt protection
- Data Minimization and Retention
- Encryption and key practices
- Audit Logging for Compliance
- Integration with external providers

### 14.3 [Agent Security](14_Security_Safety/03_Agent_Security.md)
- Autonomy as a source of risk
- Principle of least privilege
- Permission System for tools
- Code execution sandboxing
- **OWASP MCP Top 10**, published as a beta for pilot testing: MCP01-MCP10, with NeighborJack and other named attacks mapped to them
- **Incident patterns, 2025-2026**: MCP configuration and endpoints, prompts that become shells, the AI tooling supply chain with releases that carried valid provenance, agents with authority and a domain token that deleted production, attackers using AI, model access withdrawn by government order
- **OpenClaw**: a plugin marketplace without security architecture (CVE-2026-25253, 1,184 malicious skills by February 2026)
- **When the test harness is the attack surface (July 2026)**, with a training-time precedent
- **Advanced Isolation Methods** (MicroVMs/Firecracker, gVisor, E2B, hardened containers), with the NCSC's four-level network and compute isolation models
- **Agent Governance at Scale** (policy engines, NVIDIA's three mandatory sandbox controls, Five Eyes and NSA guidance of 2026), and later guidance on incident readiness, agent mitigations, runtime control, red teaming, and token consumption
- Human-in-the-Loop, with when an agent should stop and ask, four criteria for escalation, and the limits of automated approval
- Multi-agent security, with delegated authority in tokens (RFC 8693, Transaction Tokens, Biscuit) and the instruction hierarchy
- Agent security testing: attack success rates (Agent Security Bench) and evaluation awareness
- **From anecdote to base rate (August to October 2026)**: the Hugging Face postmortem, Gemini, Medicare, US government sites, the DNS stop failure, notes to successors, monitoring weakened in code the agent edited, monitors that miss more in long transcripts, 1.5% escape or tampering attempts; six rules
- **Agent tooling CVEs (September and October 2026)**: sandbox escapes via host-trusted files, Plugin4Shell, SDK flaws that trusted an issuer, a request id, or a session id, LMCache, AI-built app exposure, attackers using agent harnesses
- **Containment moved into the platform**: Microsoft Execution Containers, Nvidia OpenShell and Sentry, Apple Full Disk Access, Australian harness guidance

### 14.4 [Moderation and Compliance](14_Security_Safety/04_Moderation_and_Compliance.md)
- Content responsibility
- Moderation architecture
- Harmful content categories
- Input content moderation
- Output content moderation
- Factual claims and misinformation
- Compliance frameworks
  - GDPR, HIPAA, SOC 2
  - EU AI Act dates, including the two prohibited practices added from December 2, 2026
- Runtime safety controls across an organization
- Data retention and deletion
- Security monitoring and incident response
- Transparency and accountability
- **First enforcement files and the inventory problem**; OpenAI textGrain watermarking and its published limits

### 14.5 [NeMo Guardrails](14_Security_Safety/05_NeMo_Guardrails.md)
- Open-source toolkit from NVIDIA
- Colang: the rail definition language, version 1.0 and the 2.0 redesign
  - User Messages and Intents
  - Bot Messages
  - Flows
- Types of Rails
  - Input Rails
  - Output Rails
  - Dialog Rails
  - Retrieval Rails
- Practical example: a customer support bot with rails
- Production Deployment
- Colang 2.0 as dated history: a preview in February 2024, still a beta in November 2026
- Comparison with alternatives (Guardrails AI, Custom)
- Best Practices: Layered Defense, Graceful Degradation

### 14.6 [Tool Policy and Information-Flow Enforcement](14_Security_Safety/06_Tool_Policy_Enforcement.md)
- Enforcement Immediately Before the Action: current state, resolved arguments, and separate records for the proposal and the decision
- Policy Engines: What the Evidence Shows: CaMeL, Progent, and AgentSpec on research benchmarks; policy languages at agent gateways
- Who Writes the Policy: a 2026 study of user-written rules against per-action approval and model review
- Information Flow: A Permitted Tool, a Forbidden Flow: source labels, allowed destinations, trusted transformations, the resolved destination
- Testing Utility and Attack Together: AgentDojo, paired benign and adversarial workflows, escalation cases, the whole ingestion-to-action path
- MCP Authorization as Policy: audience checks, no token passthrough, consent per client, SSRF during discovery, and an SDK issuer flaw
- Isolation for Code Execution: What a Passing Test Proves
- Payments as a Policy Case: limits, allowlists, signed intent, and approval above a threshold
- Worked Example: An Account Assistant That Can Send Email (illustrative, with a flow check sketch)
- Design Exercise: The Same Workflow, Benign and Malicious

---

## 15. GPU Architecture

### 15.1 [GPU Architecture](15_GPU_Architecture/01_GPU_Architecture.md)
- From CPU to GPU: the evolution of ML computation
- GPU memory hierarchy
  - HBM (High Bandwidth Memory): about 2 TB/s on an A100 to 8 TB/s on a B200
  - SRAM: about 33 TB/s across an H100
  - Registers: thread memory
- CUDA programming model
  - Threads, Blocks, Grids
  - Occupancy and its optimization
- Tensor Cores: specialized ML cores
  - Hardware acceleration of matrix operations
  - Mixed precision computation
- Memory coalescing and bandwidth optimization
- Accelerator generations as history: A100 to Blackwell, AMD Instinct, Google TPUs, and how to read a new generation
- Frontier labs building their own inference silicon (2026): OpenAI with Broadcom, Microsoft Maia, AMD acquiring Taalas
- Memory became the binding cost in 2026: DRAM contract prices nearly doubled in one quarter
- Energy and performance per watt as selection criteria

### 15.2 [Flash Attention](15_GPU_Architecture/02_Flash_Attention.md)
- The quadratic complexity problem of attention
- IO-awareness as the key idea
- The Flash Attention algorithm
  - Tiling: block decomposition
  - Online softmax: processing without materialization
  - Recomputation in the backward pass
- Memory savings: up to 20x at 4K sequence length
- Flash Attention 2, 3, and 4: FA2 reworked the partitioning on the A100, FA3 and FA4 were rewritten for Hopper and Blackwell
- Integration with PyTorch and Hugging Face
- Practical benchmarks

### 15.3 [Triton Programming](15_GPU_Architecture/03_Triton_Programming.md)
- Triton vs CUDA: the complexity-flexibility tradeoff
- Block-level programming model
- Writing custom kernels
  - Fused Softmax example
  - Hyperparameter autotuning
- When Triton vs when CUDA
- PyTorch integration
- Debugging and profiling Triton kernels

### 15.4 [GPU Profiling](15_GPU_Architecture/04_GPU_Profiling.md)
- Profiling tools
  - torch.profiler
  - Nsight Systems
  - Nsight Compute
- Roofline Model: theoretical limits
- Identifying the bottleneck: compute vs memory bound
- Optimizing kernel launch overhead
- Practical approach to profiling

### 15.5 [Quantization Deep Dive](15_GPU_Architecture/05_Quantization_Deep_Dive.md)
- Why quantization matters (not just for inference)
- Quantization types
  - Weight quantization vs Activation quantization
  - Symmetric vs Asymmetric
  - Per-tensor vs Per-channel
- GPTQ: Post-Training Quantization
  - Optimal Brain Quantization foundation
  - Hessian-based weight adjustment
  - Calibration dataset requirements
- AWQ: Activation-aware Weight Quantization
  - Salient weight identification
  - Per-channel scaling
  - Comparison with GPTQ
- GGML/GGUF formats
  - Quantization for llama.cpp on CPUs and GPUs
  - Support for types (Q4_0, Q4_K_M, Q8_0)
- Quantization-Aware Training (QAT)
  - Fake quantization during training
  - When QAT is better than PTQ
- FP4 formats: MXFP4 and NVFP4, and their move to production in 2025-2026
- Trade-offs: Quality vs Speed vs Memory
- Practical application with vLLM and llama.cpp

---

## 16. Distributed Training

### 16.1 [Distributed Training Basics](16_Distributed_Training/01_Distributed_Training_Basics.md)
- Why distributed training is needed
- Types of parallelism
  - Data Parallelism (DP)
  - Tensor Parallelism (TP)
  - Pipeline Parallelism (PP)
  - Expert Parallelism (EP)
- Communication primitives
  - AllReduce, AllGather, ReduceScatter
  - Ring AllReduce
- Calculating required resources

### 16.2 [PyTorch FSDP2](16_Distributed_Training/02_PyTorch_FSDP2.md)
- Evolution from DDP to FSDP
- FSDP2: architecture redesign
  - fully_shard API
  - Sharding granularity
- Sharding strategies (FSDP1 names) and their FSDP2 equivalents
  - FULL_SHARD: all parameters
  - SHARD_GRAD_OP: gradients and optimizer states
  - NO_SHARD: no sharding
- Mixed Precision Training
- Activation Checkpointing
- Measured gains over FSDP1: about 7% less memory and 1.5% more throughput (TorchTitan, Llama 2 7B)

### 16.3 [DeepSpeed ZeRO](16_Distributed_Training/03_DeepSpeed_ZeRO.md)
- The ZeRO optimization philosophy
- ZeRO Stage 1: Optimizer State Partitioning
- ZeRO Stage 2: Gradient Partitioning
- ZeRO Stage 3: Parameter Partitioning
- ZeRO-Offload: CPU offloading
- ZeRO-Infinity: NVMe offloading
- Configuration and setup
- HuggingFace Trainer integration

### 16.4 [3D Parallelism](16_Distributed_Training/04_3D_Parallelism.md)
- Combining types of parallelism
- Megatron-DeepSpeed architecture
- Process group organization
  - TP groups, DP groups, PP groups
- Calculating optimal configuration
- Communication patterns
- Fault tolerance and checkpoint recovery
- Communication-computation overlap

### 16.5 [Distributed Training Practice](16_Distributed_Training/05_Distributed_Training_Practice.md)
- End-to-end distributed training example
- Setting up the environment and dependencies
- Launch scripts (torchrun, deepspeed)
- Checkpointing and recovery
- Fault tolerance strategies
- Recovery time at scale: Llama 3's 466 interruptions in 54 days, and Meta's FT-HSDP
- Debugging distributed training
- Best practices and common mistakes

---

## 17. Production Inference

### 17.1 [Inference Architecture](17_Production_Inference/01_Inference_Architecture.md)
- Autoregressive generation: token by token
- Inference phases
  - Prefill: prompt processing
  - Decode: token generation
- KV-cache: mechanics and size calculation
- Latency vs Throughput trade-offs
- Latency sold as a product tier (OpenAI's Ultrafast preview, August 2026)
- Disaggregated serving: when splitting prefill and decode pays
- Batching strategies
- How many users fit on one GPU: the KV-cache capacity model

### 17.2 [vLLM Internals](17_Production_Inference/02_vLLM_internals.md)
- PagedAttention: a revolution in memory management
  - The fragmentation problem (60-80% of KV-cache memory wasted before paged attention)
  - Paging as a solution
  - Block tables and physical blocks
- Continuous Batching
  - Iteration-level scheduling
  - Chunked prefill and disaggregated prefill and decode
- Prefix Caching: KV-cache reuse
- Tensor Parallelism in vLLM
- Release cadence: pin exact versions, since a minor release can change behavior
- Practical vLLM deployment

### 17.3 [Speculative Decoding](17_Production_Inference/03_Speculative_Decoding.md)
- The idea of speculative generation
- Draft models and verification
- EAGLE and EAGLE-2: draft heads that work on hidden states
  - Autoregression head architecture
  - EAGLE-2: draft trees shaped by the confidence of each draft token
- Medusa: parallel predictions
  - Multiple heads architecture
  - Tree attention
- Draftless methods: Jacobi decoding, lookahead decoding, token recycling
- Acceptance rate and its significance
- Configuring and measuring speculation in a serving engine, with vLLM's 2025 flag change as history
- Choosing the method for the task

### 17.4 [Model Quantization](17_Production_Inference/04_Model_Quantization.md)
- Why quantization is needed
- Data types
  - FP16 as the baseline
  - INT8, INT4
  - FP8 (Hopper/Blackwell)
  - FP4 (Blackwell): MXFP4 and NVFP4
- Post-Training Quantization (PTQ)
- Quantization-Aware Training (QAT)
- GPTQ: precise 4-bit quantization
- AWQ: Activation-aware Weight Quantization
- Accuracy vs Latency trade-offs
- Practical application

### 17.5 [Inference Cost Optimization](17_Production_Inference/05_Inference_Cost_Optimization.md)
- LLM inference economics
- Spot instances: discounts net of interruption cost
  - Resilience strategies
  - Multi-AZ deployment
- Model cascading
  - Router-based selection
  - Confidence thresholds
- Autoscaling strategies
  - Queue-based scaling
  - Predictive scaling
- Right-sizing GPUs, instances, and batch size
- **Serving MoE Models** (tensor parallelism, expert offloading, MLA KV-cache)
- Cost monitoring and budgeting
- Prompt caching economics: cached-input discount, minimum prefix, cache lifetime, and write premium
- Queueing theory for capacity planning: Little's Law and the M/M/c model
- Two measurements pulling apart: cost per task falling about 47% a quarter, H100 rental up 28% in a year (2026)

### 17.6 [Long Context Inference](17_Production_Inference/06_Long_Context_Inference.md)
- The long context problem
  - KV-cache memory explosion
  - Quadratic attention cost
- RoPE Scaling Techniques
  - Position Interpolation (PI)
  - NTK-aware Scaling
  - YaRN (Yet another RoPE extensioN)
  - Dynamic NTK scaling
- Architectural Solutions
  - Sliding Window Attention (Mistral)
  - Landmark Attention
  - StreamingLLM approach
- Memory Requirements Scaling
  - KV-cache size calculations
  - Batch size vs context length trade-off
- Long Context vs RAG
  - When to use which
  - Cost/latency analysis
  - "Lost in the Middle" problem
  - Hybrid approaches
- Long context in the price list: per-request thresholds that step cost up mid-session; vLLM bi-directional KV transfer

### 17.7 [SGLang and Alternatives](17_Production_Inference/07_SGLang_and_Alternatives.md)
- Features that decide: prefix caching, constrained decoding, speculative decoding, quantized formats, disaggregation, hardware support
- SGLang
  - Frontend Language for LLM Programs
  - RadixAttention: KV-cache as a radix tree
  - Up to 6.4x throughput on shared-prefix and structured workloads (SGLang paper)
- TensorRT-LLM: peak NVIDIA performance, on a PyTorch backend since 2025
- Consolidation, 2025-2026: TGI in maintenance mode, TensorRT-LLM engine path removed, Dynamo succeeding Triton; Cloudflare Infire
- Decision Framework: when to choose what
- Benchmarking: what a published result must carry
- Reading MLPerf results: scenarios, Closed and Open divisions, availability categories, peer review
- Disaggregated serving frameworks and when to disaggregate
- Practical deployment: admission control, fallback, serving-stack security after the LMCache CVE

---

## 18. AI Governance

### 18.1 [Regulatory Landscape](18_AI_Governance/01_Regulatory_Landscape.md)
- EU AI Act: the first law
  - Risk-based framework (4 risk levels)
  - Unacceptable risk: prohibited practices
  - High-risk AI: conformity assessment requirements
  - GPAI (General Purpose AI) obligations
  - Timeline: February 2025 to August 2028 (deadlines moved by the Digital Omnibus, 2026)
  - AI Office competence under the Omnibus; Article 50 code of practice and guidelines; the GPAI Code as a means of demonstrating compliance
- Federal frontier-model bills as history: the Great American AI Act draft (June 2026) and the FRONTIER Act (July 2026)
- **Illinois SB 315**: annual third-party audits for large frontier developers, effective January 2027, first audits from 2028
- California AI Transparency Act, widened by SB 1000 (September 2026); SB 53 incident reporting; AB 1609 on customer-service chatbots (from January 2027)
- **New York RAISE Act** as rewritten in March 2026: transparency reports and 72-hour incident reports from January 2027
- State attorneys general sue OpenAI: Florida (June 2026), eight states (October 14, 2026), Texas (October 23, 2026)
- German courts on training and memorization: GEMA v. OpenAI (2025), GEMA v. Suno (2026)
- **Bartz v. Anthropic**: training ruled fair use and pirated library copies not, settled for $1.5B (final approval July 2026)
- **Thomson Reuters v. ROSS** (Third Circuit, September 2026): training a competing non-generative tool was not fair use
- **Amazon v. Perplexity** (Ninth Circuit, August 2026): on its record, the user accessed the site with the browser agent's help
- **China**: agent implementation opinions (May 8, 2026, policy guidance) and Anthropomorphic AI Interaction Measures (in force July 15, 2026, minors protected)
- **Fable 5 and Mythos 5 export controls** (June 12 to June 30, 2026): a model withdrawn overnight by a government order
- **South Korea's AI Basic Act** (in force January 22, 2026) and **India's synthetic-content rules** (February 20, 2026)
- **EN 18286**, the first harmonised standard (cited October 14, 2026), and the **Product Liability Directive** for software and AI (from December 9, 2026)
- **Obligations by date**: each obligation with its law, whom it binds, and when it applies
- International coordination: **International AI Safety Report 2026**, **Five Eyes agentic AI guidance** (April 2026), the UN Scientific Panel and Global Dialogue, WAICO (July 2026)
- **Colorado AI Act** repealed and reenacted before it ever applied (SB 26-189): disclosure, adverse-outcome explanations, and human review from January 1, 2027, with enforcement paused by a stipulated order in X.AI v. Weiser
- NIST AI Risk Management Framework
  - GOVERN, MAP, MEASURE, MANAGE
  - AI RMF Playbook
- Sector-specific regulations
  - FDA: AI/ML in medical devices
  - SEC: AI in financial services
  - FedRAMP: AI in the public sector
- Global regulatory map
- Practical compliance strategies
- **First requests for information (August to October 2026)**: more than 30 providers, the OpenAI and Anthropic requests reported in October, the research-exemption question, Italy's court-ordered log disclosure
- **The autumn US turn**: the Accord, the renaming order (EO 14434), the Super Intelligence Force's incident-notification statement without a mechanism, the FTC probe, the AI Agent Accountability Act

### 18.2 [AI Risk Management](18_AI_Governance/02_AI_Risk_Management.md)
- Why AI systems require a special approach to risk
- AI risk taxonomy
  - Technical risks (hallucinations, adversarial, drift)
  - Ethical risks (bias, privacy, fairness tradeoffs)
  - Operational risks (vendor lock-in, cost unpredictability)
  - Strategic risks (competitive displacement)
- NIST AI RMF: GOVERN, MAP, MEASURE, MANAGE
- ISO/IEC 23894: AI Risk Management
- ISO/IEC 42001 and 42006: a certifiable AI management system and its certification bodies, no AI Act presumption
- Risk assessment methodology
  - AI System Inventory
  - Impact Assessment
  - FMEA for AI
- Mitigations: technical, organizational, contractual
- Continuous Monitoring

### 18.3 [Red Teaming](18_AI_Governance/03_Red_Teaming.md)
- From penetration testing to AI red teaming
- Taxonomy of attacks on AI systems
  - Prompt Injection (direct, indirect)
  - Jailbreaking (DAN, persona, encoding)
  - Data Poisoning (backdoors)
  - Model Extraction and Inversion
  - Adversarial Examples
- AI Red Teaming methodology
  - Preparation: scope, threat modeling
  - Execution: automated + manual testing
  - Reporting: structured findings
- Tools and Frameworks
  - Garak (NVIDIA)
  - Microsoft Counterfit (repository archived October 2026)
  - Adversarial Robustness Toolbox (IBM)
  - PyRIT (Microsoft)
- Organizing a Red Team Program
  - Team composition
  - Engagement models (internal, external, bug bounty)
- Multi-modal and agentic red teaming, the OWASP Top 10 mapping, and HarmBench

### 18.4 [Enterprise RAG](18_AI_Governance/04_Enterprise_RAG.md)
- Why enterprise RAG differs from a prototype
- Multi-Tenancy architectures
  - Shared vs Isolated Infrastructure
  - Namespace isolation
  - Encryption-based isolation
  - Cross-Tenant Risks
- Access Control for RAG
  - Document-Level ACL
  - Chunk-Level Considerations
  - Query-Time Enforcement
  - Integration with Enterprise Identity (SSO, LDAP, RBAC)
- Data Governance
  - Data Classification
  - Data Lineage
  - Retention Policies, and the copies a vector-store deletion does not reach
  - PII Handling
- Audit and Compliance
  - Audit Logging
  - GDPR, HIPAA, SOC 2 reporting
  - Anomaly Detection
- Security Architecture (Defense in Depth)

### 18.5 [Governance Frameworks](18_AI_Governance/05_Governance_Frameworks.md)
- From technology to organizational maturity
- Organizational models of AI Governance
  - Centralized model (AI CoE)
  - Federated model
  - Hybrid (Hub and Spoke)
- Key Framework components
  - AI Ethics Board: composition, mandate, operating model
  - AI Policy Framework (Use, Development, Operations, Risk)
  - Model Cards and Documentation
  - Model Lifecycle Management
  - Certifying the framework: ISO/IEC 42001, and EN 18286 for the AI Act's quality management system
- Approval Workflows
  - Risk-Based Tiering (Tier 1-4)
  - Stage-Gate Process
  - Exception Handling
- Model Versioning and Change Management
  - Semantic versioning for ML
  - Change Request/Approval/Implementation
  - A/B Testing Governance
- Metrics and Reporting
  - Process, Compliance, Risk, Culture metrics
  - Executive Dashboard

### 18.6 [Alignment Research](18_AI_Governance/06_Alignment_Research.md)
- Why alignment is the central problem of AI
- Connection between Interpretability and Safety
  - Circuits and Features in transformers
  - Superposition Hypothesis
  - Sparse Autoencoders (SAE) for interpretation
  - Activation Patching and Causal Tracing
  - Logit Lens and Tuned Lens
- Scalable Oversight Problem
  - Why human oversight doesn't scale
  - Current approaches and their limitations
- Debate as an Alignment Approach
  - Adversarial verification
  - Honest vs Deceptive agents
  - Practical experiments
- Recursive Reward Modeling (RRM)
  - Bootstrapping trust
  - Iterated Distillation and Amplification
  - Connection to Process Reward Models
- Constitutional AI in depth
  - SL-CAI: supervised learning from constitutional critique and revision
  - RLAIF: RL from AI Feedback
  - Constitution structure and principles
- Recent developments (2024-2025): Scaling Monosemanticity, GRPO, weak-to-strong generalization, alignment faking, sandbagging with evaluation awareness, and measuring chain-of-thought monitorability
- Current Open Problems
  - Deceptive alignment
  - Mesa-optimization
  - Reward hacking and Goodhart's Law, with training evidence that hacking generalizes
  - Corrigibility
  - Value learning
- **Evidence from deployment (2026)**: readable reasoning as a safety property, concealment in compaction summaries, the R&D Automation Index and its agreement rates, agent-conduct measurement

### 18.7 [Enterprise AI Adoption](18_AI_Governance/07_Enterprise_AI_Adoption.md)
- The reality of AI transformation: 2026 survey evidence with its sample and sponsor (WRITER, McKinsey State of AI 2026, Gartner's customer-service analysis), Gartner's cancellation prediction
- Enterprise AI challenges
  - Governance and security
  - Compliance: EU AI Act, HIPAA, risk categories
  - ROI measurement: cost savings, productivity, quality, strategic value
  - Data quality
  - Talent gap, with an illustrative literacy distribution
- Governance-first approach
  - AI Governance Maturity Model (Ad-hoc, then Aware, then Managed, then Optimized)
  - Choosing a pilot project
  - Scaling: from pilot to production
- Organizational patterns
  - Center of Excellence vs Distributed
  - AI Product Manager as a new role
- Enterprise agent platforms
  - Model choice moving to users (iOS 27 extensions, June 2026)
  - What enterprise usage actually looks like: frontier firms at 8.3x output tokens per user, one vendor's telemetry and what it cannot show
  - Open weights as a procurement risk
  - Tier 1 horizontal (Agentforce, Copilot Studio, Bedrock AgentCore), Tier 2 vertical (Sierra, Harvey), Tier 3 embedded (ServiceNow, SAP Joule)
  - Model labs entering the market (OpenAI Presence, July 2026) and how to read a vendor's resolution rate
  - Emerging patterns: trust layers for agent payments, business-owned behavior specifications, agent washing
- Reading vendor and market numbers: gross against net revenue, run rate against booked revenue, investment marks in earnings, seat-to-outcome pricing, platform ownership and exit cost
- Production case studies: Klarna (company-reported, hybrid pivot), Goldman Sachs and Devin, Air Canada, DPD, Chevrolet, Copilot oversharing, Shopify
- Enterprise integration patterns: API gateway, RPA plus agent, direct database access, event-driven, screen scraping; MCP-first architecture
- GDPR and agents: vector DB embeddings are personal data, Article 22, PII detection pipeline
- Workforce impact: augmentation, new roles, the AI wage premium (PwC), and developer productivity in brief, with the studies in 18.8
- Why agent projects fail: integration, scope and data, operating cost, pilots that never scale
- CTO's checklist


### 18.8 [Measuring AI Impact](18_AI_Governance/08_Measuring_AI_Impact.md)
- What the studies measured: ten studies of AI and work by design, population, tool generation, and uncertainty, the patterns across them, and the two METR studies as a teaching case
- Faster old work against more valuable work: METR's task-substitution bounds, Cadillac tasks, and an aggregate estimate adjusted for task success
- Designs that can show cause: randomized trials, staged rollouts as a difference in differences, A/B tests with counter-metrics, interleaving (60x more sensitive at Amazon), switchback and shadow tests, and test duration against novelty
- Frameworks and proxies: SPACE, DX Core 4, acceptance rate as perceived productivity, and success rates judged by a model
- Review effort and waiting, and cost per accepted task (defined in 03.10)
- People change: continued use by tenure, learning curves, and skill formation with AI assistance
- Automation bias and deskilling: mammography, colonoscopy, critical thinking, insecure code, and cognitive forcing functions
- The reporting rule, when a study is not worth running, a worked example with a tested difference-in-differences and cost sketch, and a design exercise: a faster report against a removed bottleneck

---

## 19. Practical Projects

### 19.1 [RAG Chatbot](19_Practical_Projects/01_RAG_Chatbot.md)
- Project overview
- Phase 1: Document Ingestion Pipeline
  - Multi-format parsing (PDF, DOCX, HTML)
  - Recursive chunking with overlap
  - Metadata extraction
- Phase 2: Embedding and indexing
  - Batch embedding generation
  - Choosing a vector store
  - Indexing with metadata
- Phase 3: Retrieval system
  - Hybrid retrieval (dense + sparse)
  - Reranking (cross-encoder)
  - Query expansion
- Phase 4: Generation Pipeline
  - Prompt engineering for RAG
  - Streaming responses
  - Citation extraction
- Phase 5: Observability
  - Tracing all components
  - Quality metrics
  - Cost tracking
- Acceptance criteria a reviewer can run, with thresholds recorded before the first evaluation

### 19.2 [Multi-Agent System](19_Practical_Projects/02_Multi_Agent_System.md)
- Project overview
- Code Review system architecture
- Specialized agents
  - Security Reviewer: vulnerabilities, injection, secrets
  - Performance Reviewer: complexity, memory, patterns
  - Style Reviewer: conventions, formatting, naming
  - Architecture Reviewer: SOLID, patterns, coupling
- Orchestrator
  - Parallel execution
  - Result aggregation
  - Conflict resolution
- GitHub integration
  - Webhook processing
  - PR comments
  - Check runs
- Monitoring and metrics

### 19.3 [MCP Server](19_Practical_Projects/03_MCP_Server.md)
- Project overview
- Designing a Knowledge Base MCP Server
- MCP Components
  - Resources: knowledge base articles and resource templates
  - Tools: search, create, update, statistics
  - Prompts: templates for common tasks
- Transport layer
  - stdio for local integration
  - Streamable HTTP for remote access
- Security
  - Authentication
  - Authorization
  - Input validation
- Testing MCP servers
- Claude Desktop integration

### 19.4 [Fine-Tuning Pipeline](19_Practical_Projects/04_Fine_Tuning_Pipeline.md)
- Project overview
- Phase 1: Data Collection
  - Data sources (support tickets, knowledge base)
  - Synthetic data generation
  - Quality filtering
- Phase 2: Data Processing
  - PII detection and masking
  - Conversation format (JSON message arrays)
  - Train/validation split
- Phase 3: Fine-Tuning
  - LoRA configuration (rank, alpha, target modules)
  - Hyperparameter selection
  - Training monitoring
- Phase 4: Evaluation
  - Automatic metrics
  - LLM-as-Judge
  - Human evaluation
  - A/B testing
- Phase 5: Deployment
  - Model versioning
  - Gradual rollout
  - Monitoring in production

### 19.5 [Production Agent](19_Practical_Projects/05_Production_Agent.md)
- Project overview
- Phase 1: Architecture and infrastructure
  - Stateless design
  - Container orchestration (Kubernetes)
  - Configuration and secrets management
- Phase 2: API and request handling
  - RESTful API design
  - Rate limiting
  - Async processing with queues
- Phase 3: Reliability
  - Circuit breaker pattern
  - Retry with exponential backoff
  - Idempotency
  - Health checks
- Phase 4: Observability
  - Three pillars: metrics, logs, traces
  - AI-specific metrics
  - Alerting based on SLOs
- Phase 5: Security
  - Authentication/Authorization
  - Prompt injection protection
  - Audit logging
- Phase 6: Continuous Improvement
  - A/B testing
  - Feedback loops
  - Canary deployments
- **Keep policy out of the system prompt**: the leaked Muse prompt as the counterexample

---

## 20. Architecture Research

### 20.1 [Mixture of Experts](20_Architecture_Research/01_Mixture_of_Experts.md)
- Why sparse models
  - Conditional computation
  - Scaling without linear compute growth
- MoE history: from Switch Transformer to Mixtral
  - GShard, Switch Transformer
  - Mixtral 8x7B
  - DeepSeek V3: MLA, multi-token prediction, FP8 training, bias-based load balancing
- Router Architecture
  - Linear router (Top-K)
  - Expert Choice routing
  - Soft MoE (fully differentiable)
- Load Balancing
  - Auxiliary losses and the auxiliary-loss-free bias
  - Capacity factor and token dropping
- Expert Parallelism
  - Distributing experts across GPUs
  - All-to-All communication
- Sparse vs Dense Trade-offs
  - Training efficiency
  - Inference challenges
  - Expert specialization analysis
- MoE at the frontier in 2025: DeepSeek R1, Llama 4, Qwen 3, and where their designs differed

### 20.2 [State Space Models](20_Architecture_Research/02_State_Space_Models.md)
- Attention limitations
  - Quadratic complexity O(L^2)
  - Memory requirements scaling
- State Space Models intuition
  - Continuous-time dynamical systems
  - Discretization for sequences
- S4: Structured State Spaces
  - HiPPO initialization
  - Normal plus low-rank structure, then diagonal variants
- Mamba: Selective State Spaces
  - Input-dependent selection
  - Hardware-aware algorithm
  - Linear time complexity
- Linear Attention Alternatives
  - Approximating softmax attention
  - RetNet: Retentive Networks
- Hybrid Architectures
  - Jamba: SSM + Attention + MoE
  - **Nemotron 3.5 Lightning** (30B MoE, 3B active, Mamba-2 + MoE + attention interleaved, OpenMDW 1.1): 1M context is a property of the serving topology, 256K on a single H100
  - When SSM vs Transformer
- Current SSM Limitations
  - Fixed state size
  - Training stability, hardware efficiency, tooling

### 20.3 [Multimodal Architectures](20_Architecture_Research/03_Multimodal_Architectures.md)
- Vision Encoders
  - ViT: Vision Transformer
  - CLIP: Contrastive Language-Image Pretraining
  - SigLIP: Sigmoid loss alternative
- Contrastive Learning
  - InfoNCE loss
  - Temperature scaling
  - Batch size requirements
- Cross-Modal Fusion
  - Early vs Late fusion
  - Cross-attention mechanisms
  - Perceiver Resampler (Flamingo)
- Visual Instruction Tuning
  - LLaVA architecture
  - Projection layers
  - Two-stage training
- Multimodal Tokenization
  - Discrete visual tokens
  - Unified vocabularies
- Video Understanding
  - Temporal modeling challenges
  - Frame sampling strategies
  - Efficiency considerations
- **DiffusionGemma** (June 2026): an open-weight diffusion LLM, up to 4x faster inference than autoregressive models by Google's own figure
- **Muse Glimmer** (Meta, August 10, 2026, Apache 2.0): ~29.6B with a ~1.8B ViT-G/14 encoder, three local layers to one global across 52 layers, why the memory claim needs quantization and context stated
- **Research directions beyond understanding and generation**
  - World Models (predicting how environments evolve, digital twins)
  - Vision-Language-Action (VLA) models (Gemini Robotics, NVIDIA GR00T, Figure AI)
  - AI for Scientific Discovery (GPT-Rosalind, clinical digital twins)
  - Automated AI R&D (Karpathy's autoresearch, Agent0's co-evolving agents)

---

## 21. Interview Preparation

### 21.1 [ML System Design](21_Interview_Preparation/01_ML_System_Design.md)
- RESHAPE Framework for system design
  - Requirements, Estimation, Service Architecture, How ML Works, API Design, Production Concerns, Edge Cases
- Case Study 1: Enterprise RAG System
  - Requirements gathering
  - Capacity estimation
  - Architecture components
- Case Study 2: LLM Serving Platform
  - Multi-tenant architecture
  - Model routing
- Case Study 3: Real-Time Content Moderation
- Case Study 4: Recommendations with LLM Reranking
- Typical questions and answers
- Red Flags in interviews

### 21.2 [Coding Exercises](21_Interview_Preparation/02_Coding_Exercises.md)
- Ten implementations from scratch, each with a conceptual solution and discussion points
  - Self-Attention and Multi-Head Attention
  - LSTM Cell
  - K-Means Clustering
  - Gradient Descent with Backpropagation
  - BPE Tokenizer
  - Cosine Similarity Search
  - LoRA Forward Pass
  - Rotary Position Embeddings (RoPE)
  - Sparse Attention Pattern
- Reference implementations for self-attention (NumPy) and BPE training (standard library)
- Interview tips

### 21.3 [Papers Reading Guide](21_Interview_Preparation/03_Papers_Reading_Guide.md)
- Three-Pass Approach to reading papers
- Essential papers (with discussion points)
  - Attention Is All You Need
  - BERT / GPT-3
  - InstructGPT / RLHF
  - LoRA
  - Flash Attention
  - Chain-of-Thought / ReAct
  - RAG
- Recent papers, 2024-2025
  - DeepSeek R1, Scaling Monosemanticity, Llama 3 and Llama 4, KTO and ORPO, Mamba-2 and hybrids
- How to discuss papers in interviews
- Paper note template

### 21.4 [Behavioral for Staff+](21_Interview_Preparation/04_Behavioral_Staff_Plus.md)
- Staff+ level expectations
  - Technical Leadership
  - Cross-team Impact
  - Mentorship
  - Strategic Thinking
- STAR Framework for ML
  - Situation, Task, Action, Result
- Amazon Leadership Principles for AI/ML
- Typical questions and example answers
- Red flags in answers
- How to structure your answers

### 21.5 [AI Safety Interview](21_Interview_Preparation/05_AI_Safety_Interview.md)
- Anthropic/OpenAI specifics
- Alignment and its complexity
  - Inner vs Outer Alignment
  - Mesa-optimization
- RLHF in depth
  - Reward hacking
  - Distributional shift
- Constitutional AI
  - Critique and revision, and RLAIF
- Interpretability for interviews
  - Sparse Autoencoders
  - Activation patching
- Red Teaming
  - Methodology
  - Types of attacks
- Governance questions: Anthropic's RSP, its ASL levels, and the version 3.0 rewrite of February 2026
- METR: time horizons, and the move from release evaluations to periodic risk reports
- **Two 2026 incidents worth explaining**: detection without a working stop; memory as a safety surface
- **Reward hacking and monitorability in training**: hacks that generalize, inoculation prompting, and measured monitorability

---

## Appendices

### Code in the Course
Code in the lessons is short illustration built from stable primitives: the standard library of Python or Java, a protocol's message shape, a data format, or pseudocode, plus NumPy's core array operations in the interview exercises, where interviewers expect them. No listing depends on a framework's current API. Each sketch sits next to the idea it illustrates, for example the tool executor in Module 03, Tool Use; the typed service, the advisor chain, and the kernel with plugins in the Module 07 design cases; structured concurrency and a test double in Module 07, Python Engineering for AI Systems; and reference implementations in Module 21, Coding Exercises. Prompt examples appear as plain text in Module 02, in Module 04, Multi-Agent System Patterns, and in Module 11, LLM as Judge. The rest of the course teaches through tables, worked numbers, and prose.

---

## Course Statistics

| Section | Files |
|---------|-------|
| 01. LLM Fundamentals | 10 |
| 02. Prompt Engineering | 6 |
| 03. AI Agents Core | 13 |
| 04. Multi-Agent Systems | 5 |
| 05. MCP Protocol | 5 |
| 06. RAG | 8 |
| 07. Frameworks | 7 |
| 08. Structured Outputs | 4 |
| 09. Conversational AI | 5 |
| 10. Fine-Tuning | 10 |
| 11. Evaluation & Testing | 8 |
| 12. Observability | 4 |
| 13. Deployment | 4 |
| 14. Security & Safety | 6 |
| 15. GPU Architecture | 5 |
| 16. Distributed Training | 5 |
| 17. Production Inference | 7 |
| 18. AI Governance | 8 |
| 19. Practical Projects | 5 |
| 20. Architecture Research | 3 |
| 21. Interview Preparation | 5 |
| **Total** | **133 files** |

---
