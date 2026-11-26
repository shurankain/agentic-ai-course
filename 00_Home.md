# AI Agents & Agentic Systems: Complete Course

This course is for engineers who build AI systems, whatever language those systems are written in. It teaches the decisions, mechanisms, and failure modes that hold across languages and frameworks, including the decision that comes first: whether a task needs a language model, an agent, or neither. Its code examples are in Python or Java, and [Languages and Code](#languages-and-code) below says where each language fits.

This page is the coarse map: seven parts, 21 modules, each link opening that module's first lesson. For the full index, meaning all 133 lessons with the topics inside each one, go to the [Table of Contents](Table_of_Contents.md).

## Course Structure

### Part I: Foundation
- [01. Large Language Model (LLM) Fundamentals](01_LLM_Fundamentals/01_LLM_Basics.md)
- [02. Prompt Engineering](02_Prompt_Engineering/01_Prompting_Basics.md)

### Part II: Agents
- [03. AI Agents: Core Concepts](03_AI_Agents_Core/00_Problem_Framing_and_Baselines.md)
- [04. Multi-Agent Systems](04_Multi_Agent_Systems/01_MAS_Basics.md)

### Part III: Data Infrastructure
- [05. Model Context Protocol (MCP)](05_MCP_Protocol/01_MCP_Basics.md)
- [06. Retrieval-Augmented Generation (RAG)](06_RAG/01_RAG_Basics.md)

### Part IV: Development Tools
- [07. Frameworks and Libraries](07_Frameworks/00_Frameworks_Overview.md)
- [08. Structured Outputs and Data Extraction](08_Structured_Outputs/01_Structured_Output_Techniques.md)

### Part V: Applied Domains
- [09. Conversational AI](09_Conversational_AI/01_Dialog_Management.md)
- [10. Fine-Tuning and Model Customization](10_Fine_Tuning/01_Fine_Tuning_Basics.md)

### Part VI: Production
- [11. Evaluation and Testing](11_Evaluation_Testing/01_Metrics_and_Benchmarks.md)
- [12. Observability and Monitoring](12_Observability/01_Tracing_and_Logging.md)
- [13. Deployment and Infrastructure](13_Deployment/01_Deployment_Strategies.md)
- [14. Security](14_Security_Safety/01_Prompt_Injection.md)

### Part VII: Advanced Topics
- [15. GPU Architecture and Optimization](15_GPU_Architecture/01_GPU_Architecture.md)
- [16. Distributed Training](16_Distributed_Training/01_Distributed_Training_Basics.md)
- [17. Production Inference](17_Production_Inference/01_Inference_Architecture.md)
- [18. AI Governance](18_AI_Governance/01_Regulatory_Landscape.md)
- [19. Practical Projects](19_Practical_Projects/01_RAG_Chatbot.md)
- [20. Architecture Research](20_Architecture_Research/01_Mixture_of_Experts.md)
- [21. Interview Preparation](21_Interview_Preparation/01_ML_System_Design.md)

---

## Depth Tracks

Modules 15, 16, 17, and 20, together with Module 01, Interpretability, are depth tracks. They explain how models are built, trained, served, and studied, for a project that trains or serves its own models and for a reader who wants the mechanism under a behavior. A small application that calls a hosted model needs none of their infrastructure, such as a GPU cluster, distributed training, or a self-hosted inference engine, and it can be designed without reading them first.

## The Research Horizon

The depth tracks are easiest to use as answers to questions a project may meet. Each question below opens an option that a design built around a hosted model would otherwise leave out, and names the evidence that would justify taking it. Without that evidence the simpler design stands, and the question becomes a recorded reason for rejecting the option. None of the questions depends on which models or products exist when the page is read.

| Question | Evidence that would justify the option | Where the course covers it |
|---|---|---|
| Does local or hybrid execution meet the task's quality, privacy, latency, and cost needs? | The local model's quality on the task's own evaluation set beside the hosted one, the privacy or residency requirement in writing, latency at the target percentile on the target hardware, and the full cost with operations and staff | Module 01, LLM Providers and APIs; Module 03, Resource Optimization; Module 17, Inference Architecture; Module 15, GPU Architecture |
| What changes when the system reasons over documents, images, audio, video, or an environment that changes while it works? | A measured gain over a text-only pipeline on the task's own artifacts, answers that point back to the region of the source they came from, and the cost per image or per minute of audio at the resolution the task needs | Module 09, Multimodal Agents; Module 03, Computer Use Agents; Module 20, Multimodal Architectures |
| Should the model, its memory, its tools, or its environment be adapted? | A failure class traced to one of them, a change that fixes it on held-out cases, and no regression elsewhere; for the model itself, also the data and the compute a training run needs | Module 10, Fine-Tuning Basics; Module 03, Memory Systems; Module 16, Distributed Training Basics |
| Does a training or planning approach depend on a simulator or a verifier the project does not have? | A verifier or simulator that exists, can be reset and versioned, has been checked against the real system it stands for, and stays apart from the evaluation tasks | Module 10, RLHF Alternatives; Module 03, Process Reward Models; Module 03, Planning |
| Which constraints appear when software actions reach physical systems? | A safety case under the domain's standard, limits enforced by a deterministic controller outside the model, a stop that works without the model's cooperation, and a simulator validated against the hardware | Module 20, Multimodal Architectures; Module 03, Durable Execution and Side Effects; Module 14, Tool Policy and Information-Flow Enforcement; Module 18, Regulatory Landscape |

---

## Recommended Learning Path

### Level 1: Fundamentals (start here)
1. Model APIs: requests, streaming, tool calls, and cost
2. Prompt Engineering
3. Problem framing and baselines: whether a task needs a model, an agent, or neither
4. Retrieval basics: search, chunking, embeddings, and when a vector store earns its place
5. Tool Use / Function Calling
6. Simple ReAct agent implementation

### Level 2: Core Agent Development
7. Agent architectures (ReAct, Plan-and-Execute)
8. Stateful agents: explicit state, checkpoints, and what a framework in your language adds
9. Multi-agent patterns
10. Advanced RAG techniques
11. Structured outputs
12. Evaluation: metrics, judges, data validity, and context interventions

### Level 3: Production and Scaling
13. MCP protocol
14. Observability: tracing, metrics, and debugging
15. Security and guardrails
16. Deployment patterns
17. Multi-agent system orchestration

---

## Languages and Code

The course teaches architecture and decisions rather than syntax, so most lessons carry tables, worked numbers, and prose walkthroughs instead of listings. Where code earns its place, it is a short sketch in Python or Java built from stable primitives: the language's standard library, a protocol's message shape such as an MCP tool definition, a data format, or pseudocode, and in the interview exercises of Module 21 also NumPy's core array operations. No listing depends on a framework's current API, which can change within months; frameworks appear in Module 07 as design cases, each with its pattern and its dated history. Prompts appear as plain text. The concepts hold in any language, and each language has its own place in the systems the lessons describe.

| Language | Where the course places it | Boundary to keep explicit |
|---|---|---|
| Python | Experimentation, data pipelines, evaluation, AI application services, and training integrations | Prototype code still needs application contracts and production discipline |
| Java | Existing enterprise services, domain transactions, established JVM operations, and integrations | A Python AI component does not justify rewriting a working Java domain system |
| Rust | Resource-sensitive services, runtimes, isolated workers, parsers, and concurrency-sensitive components. Tokenizers, vector-database engines, and some inference engines are written in it, and verifiers such as Verus and Kani check Rust code | Introduced where its benefits justify the implementation and integration cost; the course has no Rust listings |
| TypeScript, as literacy | Tool schemas, browser interfaces, and streaming client events | An interoperability topic unless a project needs a full TypeScript path |

---

*Course version: 2.0*
