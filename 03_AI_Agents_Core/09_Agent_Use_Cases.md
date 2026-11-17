# Practical AI Agent Use Cases

## From Theory to Practice

Language models first reached production as code completion in 2021, and agents that plan and act in a loop followed in 2024 and 2025. This chapter provides a practical map of applications: major use case categories, example products, technology maturity levels, and deployment examples.

Understanding agent capabilities helps you correctly identify areas for adoption and avoid applying complex agentic systems where a simple API call would suffice.

---

## Taxonomy of AI Agent Applications

### Maturity vs Potential

Not all agent applications are at the same maturity level. Some are mature products with large revenue; others remain promising prototypes. The distinction matters when planning projects. The table below maps each major category to its maturity in 2026, with example companies from 2025 and 2026, and to what decides success in it.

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

By 2025 coding was the category in which agents had gone furthest into production, for structural reasons:

**Formal verifiability.** Code can be verified automatically: compilation, tests, static analysis. This provides a clear feedback loop for the agent: success or failure.

**Rich tooling.** Agents can use the same tools as developers: editors, terminals, debuggers, version control systems.

**Clear decomposition.** Programming tasks naturally break down into subtasks: understand requirements, then find relevant files, then make changes, then test.

**High ROI.** Development acceleration directly converts into cost savings, justifying investment in the technology.

### Examples

The products of 2025 and 2026 covered the shapes that Module 03, Code Generation Agents describes. Cursor was an IDE built on VS Code, with project-wide context and multi-file edits. GitHub Copilot, the earliest of them, grew from autocomplete into an agent mode in the editor and a coding agent that worked from GitHub issues. Cognition's Devin ran tasks end to end in its own development environment. Roo Code was an open-source agent inside VS Code that ran on a model of the user's choice, and Aider an open-source, Git-native command-line agent known for its Architect/Editor split. Owners, prices, and features changed often in those two years, so read the names as examples of each shape.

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

### Examples

In 2025 and 2026 the category included Perplexity, a consumer answer engine that combined web search with a language model and showed its sources; Glean, enterprise search that indexed a company's internal systems such as Confluence, Slack, and email and answered employees' questions; and You.com, web search with citations drawn from several sources.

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

### Examples

In 2025 and 2026 the category included n8n, an open-source workflow platform that could run on-premise and connected agents to MCP servers; Make, formerly Integromat, a visual automation tool with an assistant that helped build scenarios; and Zapier, whose AI Actions let agents act in the applications it connected. The section on no-code and low-code builders below returns to n8n.

### Typical Use Cases

**Customer Service.** Automated processing of incoming requests: classification, routing, FAQ responses, escalation of complex cases.

**Sales Pipeline.** Lead enrichment with data, automated follow-up, scoring, and prioritization.

**Document Processing.** Data extraction from documents, automated form filling, cross-system synchronization.

---

## Voice Agents: The Natural Interface

### The Latency Breakthrough

Voice agents long remained a "tomorrow's technology" due to high latency. A 2-3 second delay between utterances made conversations unnatural. Each stage of the pipeline then got faster. In December 2024 ElevenLabs released Flash, a speech model it rated at about 75 ms, a figure for model inference alone that excluded application and network time (ElevenLabs changelog and model documentation). A third-party test by Vapi that included the network measured a median time to first audio of about 226 ms over 50 streaming trials of the same model, and a whole turn also waits for speech recognition and the language model, so the end-to-end time of a turn decides whether a conversation feels natural (Module 09, Voice and Multimodality).

### Technical Stack

**Speech-to-Text.** Real-time transcription with low latency, from models such as OpenAI's Whisper or services such as Deepgram and AssemblyAI in 2025 and 2026.

**LLM Processing.** Fast, small models from the high-volume tier. Time-to-first-token is critical.

**Text-to-Speech.** High-quality synthesis with expression control, from services such as ElevenLabs and LMNT in 2025 and 2026. Vendors here changed hands quickly: Meta acquired PlayAI, maker of PlayHT, in July 2025 and moved its whole team into Meta (TechCrunch, July 13, 2025).

**Voice Activity Detection (VAD).** Detecting the start and end of user speech for natural turn-taking.

### Examples

In 2025 and 2026 the category included ElevenLabs, which added a platform for conversational agents to its speech synthesis; Vapi, API-first voice agent infrastructure that worked with any language model; and Retell AI, which focused on call-center automation.

### Use Cases

**Customer Support.** First-line support, handling routine requests, routing complex cases to human operators.

**Appointment Scheduling.** Automated booking: availability checks, confirmations, reminders.

**Outbound Calls.** Surveys, confirmation calls, gentle reminders.

---

## Computer Use Agents: Full Control

### Concept

Computer Use Agents interact with a computer the same way a human does: they see the screen, move the mouse, press keys. This is a universal interface: the agent can work with any application, even without an API.

### Examples

Anthropic released computer use for Claude as a beta in October 2024, the first such release from a major lab: the model read screenshots and returned clicks and keystrokes. OpenAI launched Operator, a browser agent, in January 2025 and folded it into ChatGPT as ChatGPT agent in July 2025 instead of keeping a standalone product. Module 03, Computer Use Agents covers the environments and how the benchmarks measure them.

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

### Three Designs, with Examples

Browser agents of 2025 and 2026 followed three designs, which trade adaptability against cost.

**Re-reasoning on every step.** The agent calls the model for each action and caches nothing, which suits unpredictable pages and exploratory tasks and spends a model call per click. The open-source Browser Use worked this way, with a model of the user's choice.

**Deterministic first, with cached selectors.** Ordinary Playwright selectors handle what they can, and the model handles only dynamic elements. Browserbase's Stagehand added `act()`, `extract()`, and `observe()` methods to Playwright and cached the selectors the model found, so the first run was expensive and a repeated run cost little.

**Accessibility snapshots instead of screenshots.** The page's accessibility tree goes to the model as text, so no vision model is needed and each step costs fewer tokens. Microsoft's Playwright MCP server worked this way and gave coding agents a browser through MCP. Amazon's Nova Act, a related product, targeted web automation in the AWS ecosystem with action replay.

### Deterministic Steps First, the Model for the Rest

A pragmatic production design runs known, stable steps (login forms, navigation, buttons with known IDs) as ordinary Playwright code and calls the model only for elements that change, such as shifting layouts, A/B test variants, and new components. The split depends on the site, so measure which steps break before moving them to the model. The principle: "Don't use AI for a button with a known ID."

**A common path:** prototype with full re-reasoning, which is fast to build and expensive to run; add selector caching for an MVP; then move every stable step into code for production, which buys reliability and lowers cost.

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
- **Infrastructure tuning**: agent adjusts Kubernetes resource limits, measures latency/cost, iterates
- **SQL query optimization**: agent rewrites queries, measures execution time, iterates
- **Prompt engineering**: agent modifies prompts, measures eval scores, iterates (this is what DSPy automates)

Live A/B tests on conversion fall outside the pattern. Each variant needs days of real traffic, the metric is noisy and easy to game, and a loop with no human in it would ship untested pages to real users.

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

### Examples

Google's Gemini Deep Research (December 2024) and OpenAI's deep research in ChatGPT (February 2025) brought the pattern to consumer products: a research plan, many searches, and a structured report with citations. In June 2025 OpenAI let workspace administrators connect deep research to their own MCP servers, which opened research over private enterprise data. CAMEL-AI's OWL was an open-source, self-hostable multi-agent system for the same work, with tools for web browsing and file handling, and its authors reported its results on the GAIA benchmark.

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

**Maturity:** Production-ready. In 2025 and 2026 GitHub, GitLab, and third-party tools such as CodeRabbit and Sourcery offered automated AI code review, and enterprise teams deployed custom agents tuned to their coding standards.

**Key pattern:** Multi-agent specialization, one agent per concern (security, performance, style). No study cited in this course shows it beating a single reviewer with the same checklist, so compare the two on your own pull requests before paying for several agents, in line with the single-agent-first rule (Module 03, Agent Architectures).

### Data Analysis Agents

Agents that accept natural-language questions about data write SQL or Python, run it, chart the results, and interpret them, and they iterate when a result looks wrong. The pattern serves exploration well, where a person reads every output.

For figures a business acts on, the risk is a plausible wrong number. A query can run and return a value without computing the metric the organization defines, so the fact that it executed proves little. Governed metric definitions behind a semantic layer fail closed with an error when a question falls outside them, while raw text-to-SQL over unmodeled tables fails silently, and vendor benchmarks of the two measured the gap (Module 03, Problem Framing and Baselines). Module 06, Structured Data and Semantic Layers covers the governed path and the controls on SQL an agent writes. The durable design puts metric definitions in a governed layer, has the agent query that layer, logs every query with its result, and keeps a person on the figures that drive decisions. An agent can also find a pattern in statistical noise and report it as an insight, so its findings need the review an analyst's would get.

### Internal Employee Agents

AI assistants embedded in corporate workflows: answering HR policy questions, helping with expense reports, onboarding new employees, searching internal documentation, and routing requests to the right team.

**Architecture:** Typically agentic RAG over internal knowledge bases (Confluence, SharePoint, Notion) with tool access to corporate systems (HRIS, ticketing, calendar). MCP servers provide standardized access to each corporate system.

**Key difference from customer-facing agents:** Higher trust level (employees understand limitations), access to sensitive internal data (requires strict authorization), and integration with SSO/identity systems for audit trails.

---

## No-Code/Low-Code Agent Builders

A rapidly growing segment that allows non-developers (and developers seeking rapid iteration) to build agent workflows through visual interfaces rather than code. These platforms are complementary to the developer frameworks compared in Module 07, AI Frameworks Overview: they target different audiences and use cases.

### Workflow Automation Platforms

Four platforms of 2025 and 2026 show the range.

**n8n**: an open-source workflow automation platform with hundreds of integrations and a self-hosted option. Its 2.0 release (January 2026) added sandboxed execution, persistent agent memory, and traces for each reasoning step. The self-hosted option mattered for enterprise scenarios with data sovereignty requirements, and its MCP support connected agents to MCP servers.

**Dify**: a self-hostable drag-and-drop canvas for agentic workflows, with a built-in RAG pipeline, model management, and observability. It sat between visual builders and full frameworks such as LangGraph, offering visual building with code escape hatches.

**Flowise**: a visual builder over LangChain in which every chain node was visible and editable, for teams that wanted the visual metaphor and still needed to understand and modify the underlying LangChain constructs.

**Langflow**: a visual canvas with a live chat pane for testing while building, so a change to the graph could be tried in the same window.

### AI App Builders

A parallel trend: platforms that generate full applications (not just agent workflows) from natural language descriptions.

In 2025 and 2026 the category included Lovable, which generated React applications from descriptions; Bolt.new, which ran the generated application in the browser on WebContainer technology; Vercel's v0, which grew from a component generator into a full-stack platform with integrated deployment; and Replit Agent, which built and hosted applications, bots, and data pipelines on Replit's own infrastructure.

**Where the data lives.** The builders differed most in the backend: a database built into the platform, or an external service such as Supabase that the user had to set up and connect. For non-technical users the external backend was the main friction point, and the platforms moved toward built-in backends; Lovable added one, Lovable Cloud, in September 2025, running on Supabase underneath. Check which arrangement a builder uses before choosing it, because it decides who owns the database and how hard it is to leave.

**Security concern for generated code:** AI-generated applications commonly contain SQL injection vulnerabilities, XSS, tokens in client-side code, and missing rate limiting. A human security review before production deployment is mandatory. The correct strategy: vibe-code a prototype, then gather stakeholder feedback, then human code review, then decide whether to refactor or rewrite.

---

## Choosing the Right Use Case

### Criteria for Successful Agent Deployment

When selecting an area for AI agent adoption, several factors should be evaluated:

**1. Formal verifiability of results**

Can you automatically verify that the agent completed the task correctly? Code can be compiled and tested. A factual answer can be checked against sources. Creative writing is subjective.

**2. Tolerance to errors**

What is the cost of failure? For a coding agent, incorrect code usually fails tests when the tests cover the requirement, and weak tests let it through: in the SWE-Bench+ study of SWE-Agent with GPT-4, 31.08% of the patches that passed were suspect because the tests were weak (October 2024, arXiv 2410.06992). For an agent sending emails to clients, reputational damage. For a medical agent: a potential health risk.

**3. Availability of a feedback loop**

Can the agent receive feedback on the results of its actions? The best use cases are those where the agent can observe outcomes and self-correct.

**4. Economic viability**

What does it cost to have a human perform the task vs. an agent? How many tasks of this type exist? What is the expected ROI?

**5. Environment cost per task**

How much of the work is preparing a place for the agent to work? A task that needs a cloned repository, installed dependencies, a warm browser, and a place to keep state between steps carries a setup cost that has nothing to do with token pricing, and it lands inside the latency the user feels. A task that calls two read-only APIs and finishes in a minute carries none of it.

This separates use cases more sharply than it first appears. Coding agents sit at the expensive end: the environment is most of the job, which is why the category produced pre-warmed environments and persistent runtimes rather than just better prompts. Classification and extraction sit at the cheap end and stay there. When comparing two candidate use cases with similar ROI, the one with the lighter environment is the one that ships. Module 03, Agent Architectures covers the execution plane in detail, and Module 13, Containerization and Kubernetes covers what a persistent agent environment costs to operate.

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

4. **Voice Agents**: faster speech models opened up production use cases, and the end-to-end time of a turn decides whether a conversation feels natural

5. **Computer Use**: maturing capability. **Browser Automation**: production-ready, justified when no API exists

6. **Deep Research**: autonomous multi-hour investigation

7. **Key selection criteria**: verifiability, tolerance to errors, feedback loop, ROI

8. **"Start simple"**: begin with clearly scoped use cases and expand as experience accumulates. The deeper treatments are in Module 03, Code Generation Agents and Computer Use Agents, and Module 06, Advanced RAG
