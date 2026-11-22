# Retrieval and knowledge

Load this profile when a project answers questions from documents, builds or repairs a retrieval pipeline, keeps an index in step with sources that change, or chooses between retrieval and long context. Exact identifiers and governed figures are not retrieval problems, and the first sections below say what to use for them instead.

Cards:

- [Examples are not exhaustive coverage](../cards/Examples_Are_Not_Exhaustive_Coverage.md), for questions about every document or about absence
- [A behavioral signal is a hypothesis about quality](../cards/Behavioral_Signal_Is_a_Hypothesis_About_Quality.md), when clicks or ratings judge retrieval quality

Lesson sections:

- [Module 03, Problem Framing and Baselines: Search](../../03_AI_Agents_Core/00_Problem_Framing_and_Baselines.md#search-when-the-answer-already-exists) and [Data Work](../../03_AI_Agents_Core/00_Problem_Framing_and_Baselines.md#data-work-governed-figures-and-judgments-over-many-records)
- [Module 06, RAG Basics: Comparison with Alternative Approaches](../../06_RAG/01_RAG_Basics.md#comparison-with-alternative-approaches)
- [Module 06, Chunking Strategies: Fundamental Considerations](../../06_RAG/02_Chunking_Strategies.md#fundamental-considerations)
- [Module 06, Retrieval Methods: Basic Search Methods](../../06_RAG/04_Retrieval_Methods.md#basic-search-methods), [Reranking](../../06_RAG/04_Retrieval_Methods.md#reranking-refining-results), and [Contextual Retrieval](../../06_RAG/04_Retrieval_Methods.md#contextual-retrieval)
- [Module 06, Advanced RAG: Long Context vs. RAG Trade-offs](../../06_RAG/05_Advanced_RAG.md#long-context-vs-rag-trade-offs) and [Techniques That Target Specific Failures](../../06_RAG/05_Advanced_RAG.md#techniques-that-target-specific-failures)
- [Module 06, Knowledge Ingestion and Lifecycle: Parsing Quality and Retrieval Quality Are Measured Apart](../../06_RAG/07_Knowledge_Ingestion_and_Lifecycle.md#parsing-quality-and-retrieval-quality-are-measured-apart) and [Hard Documents and the Parser for Each](../../06_RAG/07_Knowledge_Ingestion_and_Lifecycle.md#hard-documents-and-the-parser-for-each), before indexing scans, tables, or charts
- [Module 06, Knowledge Ingestion and Lifecycle: What Happens to Every Derived Copy](../../06_RAG/07_Knowledge_Ingestion_and_Lifecycle.md#what-happens-to-every-derived-copy) and [Permission-Sensitive Retrieval](../../06_RAG/07_Knowledge_Ingestion_and_Lifecycle.md#permission-sensitive-retrieval), when sources are revised, withdrawn, or deleted, or users see different documents
- [Module 06, Knowledge Ingestion and Lifecycle: Question Contracts](../../06_RAG/07_Knowledge_Ingestion_and_Lifecycle.md#question-contracts-finding-evidence-does-not-prove-completeness), for complete lists, comparisons, and claims of absence over documents
- [Module 06, Structured Data and Semantic Layers: Routing a Question to Its Authoritative Source](../../06_RAG/08_Structured_Data_and_Semantic_Layers.md#routing-a-question-to-its-authoritative-source), when a table and a document give different figures
- [Module 09, Multimodal Agents: Multimodal Retrieval](../../09_Conversational_AI/04_Multimodal_Agents.md#multimodal-retrieval-what-visual-pipelines-measured) and [Grounding an Answer in the Original Artifact](../../09_Conversational_AI/04_Multimodal_Agents.md#grounding-an-answer-in-the-original-artifact), when the collection holds scans, tables, charts, or slides
- [Module 02, Context Engineering: The Lost-in-the-Middle Problem](../../02_Prompt_Engineering/05_Context_Engineering.md#the-lost-in-the-middle-problem)
- [Module 02, Context as Computation: Four Ways to Reach the Material](../../02_Prompt_Engineering/06_Context_as_Computation.md#four-ways-to-reach-the-material), when an input is too long or too dense for one pass
- [Module 11, RAG Evaluation: RAG Evaluation Dimensions](../../11_Evaluation_Testing/05_RAG_Evaluation.md#rag-evaluation-dimensions) and [8 Scenarios Before Production](../../11_Evaluation_Testing/05_RAG_Evaluation.md#8-scenarios-before-production)
- [Module 18, Enterprise RAG: Access Control for RAG](../../18_AI_Governance/04_Enterprise_RAG.md#access-control-for-rag)

Leave the fine-tuning and serving modules unloaded unless retrieval quality has been measured and found short.
