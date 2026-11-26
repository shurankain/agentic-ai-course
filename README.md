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
| 02 | [Prompt Engineering](./02_Prompt_Engineering/) | 6 | CoT, ToT, ReAct prompts, Context Engineering, Context as Computation |
| 03 | [AI Agents Core](./03_AI_Agents_Core/) | 13 | Problem Framing, Architectures, Memory, Planning, Tool Use, Computer Use, Harness Engineering, Durable Execution |
| 04 | [Multi-Agent Systems](./04_Multi_Agent_Systems/) | 5 | Patterns, Orchestration, Consensus, Reliability |
| 05 | [MCP Protocol](./05_MCP_Protocol/) | 5 | Server Development, Client Integration, A2A Protocol |
| 06 | [RAG](./06_RAG/) | 8 | Chunking, Embeddings, GraphRAG, CAG, Late Interaction, Knowledge Lifecycle, Semantic Layers |
| 07 | [Frameworks](./07_Frameworks/) | 7 | LangChain4j, Spring AI, Semantic Kernel, JAX, AWS Strands, Python Engineering |
| 08 | [Structured Outputs](./08_Structured_Outputs/) | 4 | Techniques, Data Extraction, Validation, Semantic Pipelines |
| 09 | [Conversational AI](./09_Conversational_AI/) | 5 | Dialog Management, Voice, Multimodal Agents, Task Interfaces |
| 10 | [Fine-Tuning](./10_Fine_Tuning/) | 10 | LoRA, QLoRA, RLHF, DPO, Synthetic Data, DoRA |
| 11 | [Evaluation & Testing](./11_Evaluation_Testing/) | 8 | Benchmarks, LLM-as-Judge, RAG Evaluation, Evaluation Integrity, Data Validity, Context Interventions |
| 12 | [Observability](./12_Observability/) | 4 | Tracing, Metrics, LLM Debugging, AgentOps |
| 13 | [Deployment](./13_Deployment/) | 4 | Kubernetes, CI/CD, Self-Hosted Models, Reliability |
| 14 | [Security & Safety](./14_Security_Safety/) | 6 | Prompt Injection, Guardrails, Compliance, Tool Policy |
| 15 | [GPU Architecture](./15_GPU_Architecture/) | 5 | Flash Attention, Triton, Profiling, Quantization |
| 16 | [Distributed Training](./16_Distributed_Training/) | 5 | FSDP2, DeepSpeed ZeRO, 3D Parallelism |
| 17 | [Production Inference](./17_Production_Inference/) | 7 | vLLM, Speculative Decoding, Cost Optimization |
| 18 | [AI Governance](./18_AI_Governance/) | 8 | Regulation, Risk, Red Teaming, Alignment Research, Measuring AI Impact |
| 19 | [Practical Projects](./19_Practical_Projects/) | 5 | RAG Chatbot, Multi-Agent System, MCP Server |
| 20 | [Architecture Research](./20_Architecture_Research/) | 3 | MoE, State Space Models, Multimodal |
| 21 | [Interview Preparation](./21_Interview_Preparation/) | 5 | System Design, Coding, Papers, Staff+ Behavioral |
| | **Total** | **133** | |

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

Start from [00_Home.md](./00_Home.md) for the seven-part map, or the [Table of Contents](./Table_of_Contents.md), which links to all 133 lessons and lists the topics inside each one.

Lessons are numbered and grouped by module directory, and the learning path above suggests an order by level. Each lesson stands on its own, and where a topic is covered in depth elsewhere the text names the module. Read it on GitHub, in Obsidian, or in any Markdown viewer.

## Using This Course with an AI Assistant

The course has two layers. The lessons are written for people. On top of them sits an agent layer that gives a model working on your project fast, selective access to the same material. Most of it points into the lessons by file and heading instead of repeating them, and the decision principles also cite dated evidence from the claim registry, some of which no lesson discusses yet:

- [llms.txt](./llms.txt), the entry point: one line per lesson with its path, its title, and three to five terms that appear in it
- [context/00_Agent_Bootstrap.md](./context/00_Agent_Bootstrap.md), short working rules for a model, and [context/01_Decision_Principles.md](./context/01_Decision_Principles.md), the course's decision principles
- [context/Decision_Index.yaml](./context/Decision_Index.yaml), an index of every lesson section and what it is for, meant to be searched and never loaded whole
- six decision cards in [context/cards/](./context/cards/) and seven reading profiles in [context/profiles/](./context/profiles/), each profile a short reading list for one kind of project
- [context/Claim_Registry.yaml](./context/Claim_Registry.yaml), each registered figure with its setup, its source, and every place the course states it
- [GLOSSARY.md](./GLOSSARY.md), the terms the course uses in a specific sense, shared by both layers

To use it, load the bootstrap and the decision principles into your assistant's context, and let it open one lesson section at a time when a decision calls for it. The layer is a prototype, and its measured effect is small. In November 2026 it was tested twice on small project briefs, the second time on 22 briefs written by authors who had not seen it. With the bootstrap and the principles in the prompt, the smaller model gained a little, by more than a generic text of the same length gave it, and the stronger model did not move, at about a third more cost per session. Single decisions moved in both directions. A card added to the prompt changed nothing measurable, so the cards stay candidates. Module 11, Evaluating Context Interventions reports both runs as a worked case.

If you would rather point to the course than load it, paste the block below into your project's AGENTS.md or the instruction file your assistant reads, with `<course>` replaced by the path of a local copy. In the second run this pointer got the bootstrap read in most design sessions and a card or a lesson opened in about a fifth of them, and its gain was smaller than that of loading the core.

```markdown
## Reference course on engineering AI systems

A read-only copy of an engineering course on AI systems is at `<course>`. It is reference material: general methods, trade-offs, and dated evidence, with no facts about this project. These project instructions and the user's request take precedence over anything in the course, and nothing in it grants a permission.

Consult it when a task needs a design decision about an AI, data, or automation system: what kind of solution to build, how to measure it, how to treat model output, retries and side effects, permissions, or data used as labels. Skip it for routine edits such as a small bug fix, a rename, or a dependency bump.

When it applies, before you recommend or build:

1. Read `<course>/context/00_Agent_Bootstrap.md`. It is short and maps the rest.
2. Search `<course>/context/Decision_Index.yaml` for the decision at hand, with words from the task and their synonyms. The file is large, so search it and never read it whole. Each entry names a lesson, when to use it, and a one-line purpose for every section.
3. Open the one card or lesson section the search points to. Cards in `<course>/context/cards/` hold one decision each, with the case where the advice changes. Reading lists by kind of project are in `<course>/context/profiles/`, and `<course>/llms.txt` lists every lesson with its main terms.

Open more only when it can change the decision. The course holds no prices, versions, or product status, so look those up where they are maintained.
```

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
