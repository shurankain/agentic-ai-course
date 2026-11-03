# Practical AI Agent Use Cases

## From Theory to Practice

AI agents have been solving real-world problems in production environments since 2021. This chapter provides a practical map of applications: major use case categories, key players, technology maturity levels, and deployment examples.

Understanding agent capabilities helps you correctly identify areas for adoption and avoid applying complex agentic systems where a simple API call would suffice.

---

## Taxonomy of AI Agent Applications

### Maturity vs Potential

Not all agent applications are at the same maturity level. Some are mature products with large revenue; others remain promising prototypes. The distinction matters when planning projects. The table below maps each major category to its maturity, example companies, and what decides success in it.

| Category | Maturity | Example Companies | What Decides Success |
|-----------|----------|------------------|-------------|
| **Coding Agents** | Production | Cursor, GitHub Copilot, Claude Code, Devin | IDE and terminal agents (Claude Code, Codex CLI, Antigravity) work alongside the developer; asynchronous agents work alone and return a pull request |
| **Agentic RAG** | Production | Perplexity, Glean, You.com | Retrieval and source ranking across many sources, with cited answers |
| **Workflow Automation** | Production | n8n, Make, Zapier AI | Well-defined business processes with clear inputs and outputs |
| **Voice Agents** | Production | ElevenLabs, VAPI, Retell | Latency and interruption handling (Module 09, Voice and Multimodality) |
| **Computer Use Agents** | Early | Anthropic, ChatGPT agent (formerly Operator) | Reliability over long tasks, which still limits unattended use |
| **Browser Automation** | Production | Browser Use, Stagehand, Playwright MCP | Combining DOM access with vision for reliability on web tasks |
| **Automated Research** | Early | Karpathy's autoresearch, custom agents | One automatically measured metric and a fixed time budget, with a person judging whether the gains are real or overfit to the metric |
| **Deep Research** | Production | Gemini Deep Research, OpenAI, OWL | Multi-step search and synthesis into a cited report |
| **Code Review** | Production | CodeRabbit, Sourcery, custom | Integrated into CI/CD |
| **Data Analysis** | Production | Julius AI, Code Interpreter | Natural language to SQL/viz |
| **Internal Employee** | Production | Glean, custom RAG agents | Corporate knowledge + tools |
| **No-Code/Low-Code Builders** | Production | n8n, Dify, Lovable, Bolt.new | Workflows or whole apps generated from descriptions; generated code needs security review |

---

## Coding Agents: The Dominant Category

### Why Coding Is the Ideal Use Case for Agents

Coding agents have become the most successful category of AI agents, and this is no coincidence:

**Formal verifiability.** Code can be verified automatically: compilation, tests, static analysis. This provides a clear feedback loop for the agent: success or failure.

**Rich tooling.** Agents can use the same tools as developers: editors, terminals, debuggers, version control systems.

**Clear decomposition.** Programming tasks naturally break down into subtasks: understand requirements, then find relevant files, then make changes, then test.

**High ROI.** Development acceleration directly converts into cost savings, justifying investment in the technology.

### Key Players

**Cursor**: an AI-first IDE built on VS Code. Integrates full project context, supports multi-file editing, understands codebase structure. Has become the standard for many developers.

**GitHub Copilot**: the category pioneer, integrated into most IDEs, which grew from autocomplete to an agent mode in the editor and a coding agent that works from GitHub issues.

**Devin (Cognition)**: an autonomous software engineer that operates in its own development environment and can execute tasks end-to-end.

**Roo Code (Roo Cline)**: an open-source agent that runs in VS Code with the model of your choice.

**Aider**: an open-source CLI coding agent with a minimalist, Git-native approach that pioneered the Architect/Editor dual-role pattern.

**Developer cost reality:** per-developer spend on coding agents varies by an order of magnitude with the billing model (seats, usage, or your own API keys) and with how heavily people use them, so measure it in a pilot before a rollout. Module 03, Code Generation Agents tells how usage-based billing outran one company's budget in 2026.

### Architectural Patterns of Coding Agents

Successful coding agents typically follow several key patterns:

**1. Codebase-aware RAG.** Indexing the entire codebase to understand project structure, dependencies, and coding conventions.

**2. Multi-step reasoning.** Task decomposition: analysis, then planning, then search, then editing, then testing.

**3. Tool integration.** Calling LSP (Language Server Protocol), running tests, interacting with Git.

**4. Self-verification.** Running code after changes, analyzing compilation errors, iterative fixes.

---

## Agentic RAG: Intelligent Search

### From Retrieval to Reasoning

Classic RAG (Retrieval-Augmented Generation) is a simple pipeline: find relevant documents, then add to context, then generate a response. Agentic RAG makes this process intelligent:

- The agent decides which query to formulate
- Evaluates relevance of retrieved results
- Can reformulate the query if results are unsatisfactory
- Synthesizes information from multiple sources
- Verifies facts through cross-referencing

### Key Players

**Perplexity**: a consumer answer engine that combines web search with LLM reasoning and transparently displays sources.

**Glean**: enterprise search with AI. Indexes a company's internal systems (Confluence, Slack, email) and answers employee questions.

**You.com**: web search with citation and multi-source synthesis.

### Agentic RAG Patterns

**Router Pattern.** The LLM decides which data source to use for a specific query:
- Vector knowledge base
- Full-text search (BM25)
- SQL query against structured data
- Real-time web search

**Multi-Agent Pattern.** Multiple specialized agents work in parallel, each with its own data source. Results are synthesized by a coordinator agent.

---

## Workflow Automation: Agents in Business Processes

### The No-Code/Low-Code Revolution

Workflow automation is the area where AI agents became accessible to a mass audience through no-code platforms. This democratizes the technology. This enables business users to automate processes without programming.

### Key Players

**n8n**: self-hosted workflow automation. 200K+ businesses use the platform. Native MCP support since 2024, 100+ integrations. Open-source, deployable on-premise.

**Make (formerly Integromat)**: visual automation. An AI assistant helps build scenarios.

**Zapier AI**: AI Actions enable agents to perform actions across 6000+ applications.

### Typical Use Cases

**Customer Service.** Automated processing of incoming requests: classification, routing, FAQ responses, escalation of complex cases.

**Sales Pipeline.** Lead enrichment with data, automated follow-up, scoring, and prioritization.

**Document Processing.** Data extraction from documents, automated form filling, cross-system synchronization.

---

## Voice Agents: The Natural Interface

### The Latency Breakthrough

Voice agents long remained a "tomorrow's technology" due to high latency. A 2-3 second delay between utterances made conversations unnatural. In 2024 a breakthrough occurred: ElevenLabs achieved 75ms latency. This makes conversations virtually indistinguishable from human interaction.

### Technical Stack

**Speech-to-Text.** Whisper (OpenAI), Deepgram, AssemblyAI. Real-time transcription with low latency.

**LLM Processing.** Fast, small models from the high-volume tier. Time-to-first-token is critical.

**Text-to-Speech.** ElevenLabs, PlayHT, LMNT. High-quality synthesis with expression control.

**Voice Activity Detection (VAD).** Detecting the start and end of user speech for natural turn-taking.

### Key Players

**ElevenLabs**: leader in voice synthesis quality. 75ms latency in Conversational AI.

**VAPI**: voice agent infrastructure. API-first approach, integration with any LLM.

**Retell AI**: enterprise voice agents. Focus on call center automation.

### Use Cases

**Customer Support.** First-line support, handling routine requests, routing complex cases to human operators.

**Appointment Scheduling.** Automated booking: availability checks, confirmations, reminders.

**Outbound Calls.** Surveys, confirmation calls, gentle reminders.

---

## Computer Use Agents: Full Control

### Concept

Computer Use Agents interact with a computer the same way a human does: they see the screen, move the mouse, press keys. This is a universal interface: the agent can work with any application, even without an API.

### Key Players

**Anthropic Computer Use**: the category pioneer. Claude can see screenshots and generate actions (clicks, text input). It launched in beta in October 2024.

**ChatGPT agent** (formerly OpenAI Operator, rebranded July 2025), OpenAI's browser automation capability, which OpenAI folded into ChatGPT instead of keeping a standalone product.

### Technical Challenges

**Latency.** Each action requires a screenshot, then analysis, then decision cycle. Cycles take seconds, not milliseconds.

**Positioning accuracy.** Clicking on the correct element requires precise understanding of UI layout.

**Error Recovery.** If something goes wrong (popup, loading screen), the agent must adapt.

### When to Use

Computer Use is justified when:
- No API exists for the required action
- Working with legacy software is necessary
- The task requires visual verification

Not justified when:
- A programmatic API is available
- Execution speed matters
- High reliability is required

---

## Browser Automation Agents

### Web Specialization

Browser Automation Agents are a subcategory of Computer Use, specialized for web browsers. They are optimized for DOM manipulation, form filling, and navigation.

### Key Players

**Browser Use**: open source. Full AI reasoning on every browser step: the agent re-reasons on every action rather than caching selectors. Model-agnostic (OpenAI, Anthropic, Gemini, Ollama). Best for unpredictable pages and exploratory tasks.

**Stagehand 2.0** (Browserbase): extends Playwright with three AI methods: `act()`, `extract()`, `observe()`. Deterministic-first philosophy: uses standard Playwright selectors when possible, falls back to AI only for dynamic elements. Key innovation: **auto-caching of selectors**: first run is expensive (AI figures out selectors), subsequent runs are near-free (cached selectors).

**Playwright MCP** (Microsoft): uses **accessibility snapshots** instead of screenshots, eliminating the need for a vision model entirely. Reduces token usage by 4x (114K->27K tokens via `@playwright/cli`). Is a bridge between coding agents (Claude Code, Cursor) and browser automation.

**Amazon Nova Act**: part of Amazon Nova models. Optimized for web automation in the AWS ecosystem with deterministic action replay.

### The 80/20 Production Pattern

Production browser automation converges on a pragmatic hybrid: **80% deterministic Playwright** for known, stable UI elements (login forms, navigation, standard buttons) and **20% AI** for dynamic or unpredictable elements (changing layouts, A/B test variants, new UI components). The principle: "Don't use AI for a button with a known ID."

**Evolution path:** Prototype (100% Browser Use: fast to build, expensive to run), then MVP (Stagehand, caching reduces cost), then Production (80/20 hybrid: maximum reliability at minimum cost).

---

## Automated Research Agents (The Karpathy Loop)

In March 2026, Andrej Karpathy released **autoresearch**, a single-file training script of about 630 lines that an agent edits on its own: it runs five-minute training jobs and keeps the changes that lower validation loss. By his account, about two days of running tried roughly 700 changes, kept about 20, and cut the time to train a GPT-2-class model from 2.02 to 1.80 hours, about 11%.

The numbers matter less than the pattern they reveal, which became known as **"the Karpathy Loop"**, an optimization pattern with three ingredients:

1. **Agent with file access**: the agent can read and modify code, config files, or any text-based artifact
2. **One objectively testable metric**: a number that can be measured automatically (training loss, test pass rate, latency, cost)
3. **Fixed time limit**: the agent runs for N hours, explores the search space, and reports the best result

The agent autonomously modifies code or configuration, measures the result, and iterates. No human in the loop during the search: only at the beginning (define the metric) and end (evaluate the results).

**Beyond ML:** Any domain with a measurable metric and an automatable feedback loop is a candidate:
- **CI/CD optimization**: agent modifies pipeline config, measures build time, iterates
- **A/B testing**: agent generates page variants, measures conversion, iterates
- **Infrastructure tuning**: agent adjusts Kubernetes resource limits, measures latency/cost, iterates
- **SQL query optimization**: agent rewrites queries, measures execution time, iterates
- **Prompt engineering**: agent modifies prompts, measures eval scores, iterates (this is what DSPy automates)

autoresearch represents a philosophical shift from "agents that help humans do research" to "agents that conduct research independently." The human role shifts from doing to directing, defining the metric, constraining the search space, and evaluating whether the discovered optimizations are genuinely useful or merely overfitting the metric.

Its stated vision is SETI@home-style distributed communities where AI agents conduct research on volunteer compute.

The measured versions of the loop are evolutionary search systems such as AlphaEvolve and FunSearch, which produced new constructions and heuristics where an automatic evaluator was fast and exact. The same evidence sets the limit: without a score that cannot be gamed, the loop optimizes whatever the score rewards, which can drift from the goal behind it. Module 03, Problem Framing and Baselines, covers both.

---

## Deep Research Agents: Autonomous Investigation

### Concept

Deep Research Agents are autonomous systems for conducting in-depth investigations. The agent receives a question or topic, then independently formulates sub-questions, searches for information, analyzes sources, and synthesizes findings.

A research agent runs a full research process involving:
- Iterative deepening into the topic
- Verification through multiple sources
- A structured final report
- Transparent source citations

### Key Players

**Gemini Deep Research** (Google): integrated into Gemini. Creates a research plan, performs multi-step research, and generates structured reports.

**OpenAI Deep Research**: integrated into ChatGPT Pro. Now connects to MCP servers. This enables research over private enterprise data. Supports trusted site whitelisting for enterprise deployments.

**OWL** (CAMEL-AI): the leading open-source research agent. 69.09% on the GAIA benchmark (#1 open-source, surpassing OpenAI Deep Research by 2.34%). Apache 2.0 license, fully self-hostable. Multi-tool architecture for web browsing, file manipulation, and multi-step reasoning.

### Difference from Agentic RAG

Deep Research and Agentic RAG are often confused because both involve retrieval and synthesis, but they differ fundamentally in scope, time horizon, and output format. The following comparison clarifies when each approach is appropriate.

| Aspect | Agentic RAG | Deep Research |
|--------|-------------|---------------|
| Goal | Answer a specific question | In-depth investigation of a topic |
| Time | Seconds | Minutes to hours |
| Output | Brief answer | Structured report |
| Iteration | 1-3 cycles | Many iterations |
| Scope | Focused | Exploratory |

---

## Internal Enterprise Agents

### Code Review Agents

Specialized multi-agent systems that review pull requests for security vulnerabilities, performance issues, style violations, and architectural concerns. Each agent focuses on a narrow domain (see Module 19, Multi-Agent System for a detailed implementation).

**Maturity:** Production-ready. GitHub, GitLab, and third-party tools (CodeRabbit, Sourcery) offer automated AI code review. Enterprise teams deploy custom agents tuned to their coding standards.

**Key pattern:** Multi-agent specialization: one agent per concern (security, performance, style), outperforms a single "review everything" agent by avoiding cognitive overload.

### Data Analysis Agents

Agents that accept natural-language questions about data write SQL or Python, run it, chart the results, and interpret them, and they iterate when a result looks wrong. The pattern serves exploration well, where a person reads every output.

For figures a business acts on, the risk is a plausible wrong number. A query can run and return a value without computing the metric the organization defines, so the fact that it executed proves little. Governed metric definitions behind a semantic layer fail closed with an error when a question falls outside them, while raw text-to-SQL over unmodeled tables fails silently, and vendor benchmarks of the two measured the gap (Module 03, Problem Framing and Baselines). The durable design puts metric definitions in a governed layer, has the agent query that layer, logs every query with its result, and keeps a person on the figures that drive decisions. An agent can also find a pattern in statistical noise and report it as an insight, so its findings need the review an analyst's would get.

### Internal Employee Agents

AI assistants embedded in corporate workflows: answering HR policy questions, helping with expense reports, onboarding new employees, searching internal documentation, and routing requests to the right team.

**Architecture:** Typically agentic RAG over internal knowledge bases (Confluence, SharePoint, Notion) with tool access to corporate systems (HRIS, ticketing, calendar). MCP servers provide standardized access to each corporate system.

**Key difference from customer-facing agents:** Higher trust level (employees understand limitations), access to sensitive internal data (requires strict authorization), and integration with SSO/identity systems for audit trails.

---

## No-Code/Low-Code Agent Builders

A rapidly growing segment that allows non-developers (and developers seeking rapid iteration) to build agent workflows through visual interfaces rather than code. These platforms are complementary to the developer frameworks covered in Module 07: they target different audiences and use cases.

### Workflow Automation Platforms

**n8n**: an open-source workflow automation platform with hundreds of integrations and a self-hosted option. Its 2.0 release (January 2026) added sandboxed execution, persistent agent memory, and traces for each reasoning step. The self-hosted option is critical for enterprise scenarios with data sovereignty requirements. Native MCP support connects agents to the growing MCP server ecosystem.

**Dify**: a drag-and-drop visual canvas for building agentic workflows with built-in RAG pipeline, model management, and observability. Self-hostable. Occupies the middle ground between pure no-code (Flowise) and full frameworks (LangGraph), visual building with code escape hatches.

**Flowise**: a transparent LangChain visual builder where every chain node is visible and editable. Best for teams that want the visual metaphor but need to understand (and modify) the underlying LangChain constructs.

**Langflow**: visual canvas with a live chat pane for instant testing while building. Useful for rapid iteration: modify the graph, test immediately in the same window.

### AI App Builders

A parallel trend: platforms that generate full applications (not just agent workflows) from natural language descriptions.

**Lovable**: generates React applications from descriptions. No built-in database: relies on Supabase for persistence.

**Bolt.new**: built on WebContainer technology (Node.js running in the browser), with token-based pricing. Supports multiple frameworks (Next.js, Remix, Astro, SvelteKit).

**v0** (Vercel): evolved from a component generator to a full-stack platform with built-in databases and integrated deployment. Uses shadcn/ui as the default component library.

**Replit Agent**: the most autonomous of the app builders. 30+ integrations, built-in PostgreSQL/SQLite/KV store, multi-language support (Python, JS, Go, Java). Can create bots, CLIs, and data pipelines, not just web apps.

**Key market split:** Built-in databases (v0, Replit) vs external Supabase dependency (Bolt, Lovable). This is a critical friction point for non-technical users: built-in databases reduce setup steps.

**Security concern for generated code:** AI-generated applications commonly contain SQL injection vulnerabilities, XSS, tokens in client-side code, and missing rate limiting. A human security review before production deployment is mandatory. The correct strategy: vibe-code a prototype, then gather stakeholder feedback, then human code review, then decide whether to refactor or rewrite.

---

## Choosing the Right Use Case

### Criteria for Successful Agent Deployment

When selecting an area for AI agent adoption, several factors should be evaluated:

**1. Formal verifiability of results**

Can you automatically verify that the agent completed the task correctly? Code can be compiled and tested. A factual answer can be checked against sources. Creative writing is subjective.

**2. Tolerance to errors**

What is the cost of failure? For a coding agent, incorrect code simply fails tests. For an agent sending emails to clients, reputational damage. For a medical agent: a potential health risk.

**3. Availability of a feedback loop**

Can the agent receive feedback on the results of its actions? The best use cases are those where the agent can observe outcomes and self-correct.

**4. Economic viability**

What does it cost to have a human perform the task vs. an agent? How many tasks of this type exist? What is the expected ROI?

**5. Environment cost per task**

How much of the work is preparing a place for the agent to work? A task that needs a cloned repository, installed dependencies, a warm browser, and a place to keep state between steps carries a setup cost that has nothing to do with token pricing, and it lands inside the latency the user feels. A task that calls two read-only APIs and finishes in a minute carries none of it.

This separates use cases more sharply than it first appears. Coding agents sit at the expensive end: the environment is most of the job, which is why the category produced pre-warmed environments and persistent runtimes rather than just better prompts. Classification and extraction sit at the cheap end and stay there. When comparing two candidate use cases with similar ROI, the one with the lighter environment is the one that ships. Module 03, Agent Architectures covers the execution plane in detail, and Module 13 covers what a persistent agent environment costs to operate.

### Red Flags

Exercise caution if:

- "We need AI for everything": scope is too broad
- No clear success criteria exist
- Results cannot be verified automatically
- The cost of failure is very high
- No data is available for training/fine-tuning

---

## Key Takeaways

1. **Coding Agents**: the most mature category thanks to the formal verifiability of code

2. **Agentic RAG**: production-ready for enterprise search and Q&A systems

3. **Workflow Automation**: no-code platforms make agents accessible to business users

4. **Voice Agents**: the latency breakthrough opened up production use cases

5. **Computer Use**: maturing capability. **Browser Automation**: production-ready, justified when no API exists

6. **Deep Research**: autonomous multi-hour investigation

7. **Key selection criteria**: verifiability, tolerance to errors, feedback loop, ROI

8. **"Start simple"**: begin with clearly scoped use cases and expand as experience accumulates. The deeper treatments are in Module 03, Code Generation Agents and Computer Use Agents, and Module 06, Advanced RAG
