# Agentic AI Course

> A course on building production AI agents, for engineers working in any language.
> From Transformer fundamentals to multi-agent orchestration, RLHF, and production deployment.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Who This Is For

- Engineers transitioning to AI/ML agent development
- Backend developers building AI-powered features
- Architects designing enterprise agent systems
- Anyone preparing for AI/ML engineering interviews

The lessons teach concepts that hold in any language. Code examples are short Python or Java sketches built on standard libraries and protocol formats, with NumPy in the interview exercises, and [00_Home](./00_Home.md#languages-and-code) sets out where Python, Java, Rust, and TypeScript fit.

## Why This Course

- **Practical**: architecture, trade-offs, and measured numbers with their setups, with a short Python or Java sketch where a concept needs code and no listing tied to a framework's current API
- **Deep**: From attention mechanism internals to RLHF pipelines and GPU optimization
- **Durable**: the course keeps principles, mechanisms, and dated evidence told as history, and leaves prices, versions, rankings, and product status to the sources that own them. Each fact carries its date where it appears, and the most recent material dates from late 2026
- **Production-focused**: Deployment, observability, security, cost optimization, and governance
- **Enterprise-grade**: Multi-tenant patterns, compliance frameworks, and real-world case studies

## Curriculum

| # | Module | Lessons | Key Topics |
|---|--------|---------|------------|
| 01 | [LLM Fundamentals](./01_LLM_Fundamentals/) | 10 | Transformer, Tokenization, MoE, Mamba, Scaling Laws, Interpretability |
| 02 | [Prompt Engineering](./02_Prompt_Engineering/) | 5 | CoT, ToT, ReAct prompts, Context Engineering |
| 03 | [AI Agents Core](./03_AI_Agents_Core/) | 11 | Problem Framing, Architectures, Memory, Planning, Tool Use, Computer Use |
| 04 | [Multi-Agent Systems](./04_Multi_Agent_Systems/) | 5 | Patterns, Orchestration, Consensus, Reliability |
| 05 | [MCP Protocol](./05_MCP_Protocol/) | 5 | Server Development, Client Integration, A2A Protocol |
| 06 | [RAG](./06_RAG/) | 6 | Chunking, Embeddings, GraphRAG, CAG, Late Interaction |
| 07 | [Frameworks](./07_Frameworks/) | 7 | LangChain4j, Spring AI, Semantic Kernel, JAX, AWS Strands, Python Engineering |
| 08 | [Structured Outputs](./08_Structured_Outputs/) | 3 | Techniques, Data Extraction, Validation |
| 09 | [Conversational AI](./09_Conversational_AI/) | 3 | Dialog Management, Voice, Multimodality |
| 10 | [Fine-Tuning](./10_Fine_Tuning/) | 10 | LoRA, QLoRA, RLHF, DPO, Synthetic Data, DoRA |
| 11 | [Evaluation & Testing](./11_Evaluation_Testing/) | 7 | Benchmarks, LLM-as-Judge, RAG Evaluation, Data Validity, Context Interventions |
| 12 | [Observability](./12_Observability/) | 4 | Tracing, Metrics, LLM Debugging, AgentOps |
| 13 | [Deployment](./13_Deployment/) | 3 | Kubernetes, CI/CD, Self-Hosted Models |
| 14 | [Security & Safety](./14_Security_Safety/) | 5 | Prompt Injection, Guardrails, Compliance |
| 15 | [GPU Architecture](./15_GPU_Architecture/) | 5 | Flash Attention, Triton, Profiling, Quantization |
| 16 | [Distributed Training](./16_Distributed_Training/) | 5 | FSDP2, DeepSpeed ZeRO, 3D Parallelism |
| 17 | [Production Inference](./17_Production_Inference/) | 7 | vLLM, Speculative Decoding, Cost Optimization |
| 18 | [AI Governance](./18_AI_Governance/) | 7 | Regulation, Risk, Red Teaming, Alignment Research |
| 19 | [Practical Projects](./19_Practical_Projects/) | 5 | RAG Chatbot, Multi-Agent System, MCP Server |
| 20 | [Architecture Research](./20_Architecture_Research/) | 3 | MoE, State Space Models, Multimodal |
| 21 | [Interview Preparation](./21_Interview_Preparation/) | 5 | System Design, Coding, Papers, Staff+ Behavioral |
| | **Total** | **121** | |

## Quick Start

Start with [01. LLM Basics](./01_LLM_Fundamentals/01_LLM_Basics.md) and follow the recommended learning path below.

### Recommended Learning Path

**Level 1: Fundamentals**
1. Model APIs: requests, streaming, tool calls, and cost
2. Prompt Engineering
3. Problem framing and baselines: whether a task needs a model, an agent, or neither
4. Retrieval basics: search, chunking, embeddings, and when a vector store earns its place
5. Tool Use / Function Calling
6. Simple ReAct agent implementation

**Level 2: Core Agent Development**
1. Agent architectures (ReAct, Plan-and-Execute)
2. Stateful agents: explicit state, checkpoints, and what a framework in your language adds
3. Multi-agent patterns
4. Advanced RAG techniques
5. Structured outputs
6. Evaluation: metrics, judges, data validity, and context interventions

**Level 3: Production & Scaling**
1. MCP protocol
2. Observability: tracing, metrics, and debugging
3. Security and guardrails
4. Deployment patterns
5. Multi-agent orchestration

## How to Use

Start from [00_Home.md](./00_Home.md) for the seven-part map, or the [Table of Contents](./Table_of_Contents.md), which links to all 121 lessons and lists the topics inside each one.

Lessons are numbered and grouped by module directory, and the learning path above suggests an order by level. Each lesson stands on its own, and where a topic is covered in depth elsewhere the text names the module. Read it on GitHub, in Obsidian, or in any Markdown viewer.

## Using This Course with an AI Assistant

The course has two layers. The lessons are written for people. On top of them sits an agent layer that gives a model working on your project fast, selective access to the same material. Most of it points into the lessons by file and heading instead of repeating them, and the decision principles also cite dated evidence from the claim registry, some of which no lesson discusses yet:

- [llms.txt](./llms.txt), the entry point: one line per lesson with its path, its title, and three to five terms that appear in it
- [context/00_Agent_Bootstrap.md](./context/00_Agent_Bootstrap.md), short working rules for a model, and [context/01_Decision_Principles.md](./context/01_Decision_Principles.md), the course's decision principles
- [context/Decision_Index.yaml](./context/Decision_Index.yaml), an index of every lesson section and what it is for, meant to be searched and never loaded whole
- six decision cards in [context/cards/](./context/cards/) and six reading profiles in [context/profiles/](./context/profiles/), each profile a short reading list for one kind of project
- [context/Claim_Registry.yaml](./context/Claim_Registry.yaml), each registered figure with its setup, its source, and every place the course states it
- [GLOSSARY.md](./GLOSSARY.md), the terms the course uses in a specific sense, shared by both layers

To use it, point your assistant at `llms.txt` or at the bootstrap, and let it open one lesson section at a time when a decision calls for it. The layer is a prototype. In a November 2026 pilot on small projects, adding it changed average scores by less than the noise between reruns of a single task, with a small gain for the smaller model, single decisions moved in both directions, and the models never opened the deeper files. Module 11, Evaluating Context Interventions reports the pilot as a worked case, and the cards stay candidates until a larger evaluation shows where they help.

## Author

**Oleksandr Husiev**, AI Solutions Architect with 14+ years in enterprise engineering.

Building AI agent systems for fintech, enterprise, and Fortune 500 clients. Creator of [Skreaver](https://github.com/shurankain/skreaver), an open-source AI agent orchestration framework in Rust.

- [LinkedIn](https://linkedin.com/in/oleksandr-husiev-90497082)
- [GitHub](https://github.com/shurankain)

## License

MIT. Use freely, attribution appreciated. See [LICENSE](LICENSE) for details.

## Contributing

Contributions are welcome. Feel free to open issues for corrections, suggestions, or submit pull requests with improvements.

If you find this course useful, consider giving it a star: it helps others discover the material.
