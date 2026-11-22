# Data Extraction from Unstructured Text

## Turning Chaos into Order

Terabytes of unstructured data are created daily: emails, documents, reports, news, reviews, social media. Humans easily understand this text, but for automated processing it is virtually useless.

Before LLMs, data extraction required specialized systems. Named Entity Recognition (NER) took years of training on annotated corpora. Relationship extraction required complex processing pipelines. Each new entity type meant another round of annotation and training.

LLMs changed the game. A model trained on trillions of tokens already "knows" names, dates, companies, products. It understands context, distinguishes homonyms, and grasps nuances. Extraction that used to take months of ML team effort now takes hours.

However, reliable production use requires understanding patterns, limitations, and best practices.

## Types of Extraction Tasks

**Entity Extraction**: finding mentions of objects: people's names, organizations, locations, dates, amounts, products. LLMs understand semantics: "Apple introduced a new iPhone" contains an organization (Apple) and a product (iPhone), while "I ate an apple" does not. The model extracts even unknown categories: ask it to find spaceship names in a science fiction text: it handles it without special training.

**Relationship Extraction**: understanding connections between entities. "John works at Google": EMPLOYED_BY between PERSON and ORGANIZATION. "Microsoft acquired LinkedIn": ACQUIRED between two ORGANIZATION entities. Relationships transform a list of entities into a knowledge graph: a coherent picture of the world for analytics and reasoning. LLMs easily handle complex sentences, passive constructions, and nested relationships.

**Attribute Extraction**: obtaining characteristics of an entity. Not just "iPhone mentioned," but "iPhone 15 Pro, price $1199, storage 256GB, color titanium." Attributes can be explicit (stated) or implied (requiring inference): "The latest flagship" implicitly indicates top-tier specifications.

**Document Structuring**: converting a document into a structure. A resume becomes an object with experience, education, and skills. A contract becomes an object with parties, terms, dates, and obligations. LLMs work as intelligent parsers that understand document structure, narrative logic, and connections between sections.

## Extraction Strategies

**Direct Extraction**: send text with a description of what is needed: "Extract all mentions of people and companies, return JSON." Works for simple cases: short text, clear categories, straightforward requirements. The model handles it in a single call. Problems arise with complexity: long text: loses focus, misses mentions; many categories: confuses classifications; complex instructions: fails to follow rules.

**Stepwise Extraction**: break the task into steps: find entities, classify by type, extract relationships, form the structure. Each step is simpler and more reliable, quality is controlled independently. The cost: more API calls, longer processing, more complex pipeline. Justified for critical applications.

**Extraction with Verification**: after initial extraction, the model checks for consistency, completeness, and correctness. Feedback: "You extracted that John is CEO of the company. But the text states he founded the company in 2020. Add the FOUNDED relationship." Catches errors, fills in gaps. Useful for complex documents.

**Ensemble Approach**: run extraction multiple times with different prompts or models, then merge results. A fact found by all runs deserves more confidence than one found once, though agreement is not proof: runs that share a prompt, a model, or a misleading passage in the source repeat the same mistake, and agreement counts for more the more the runs differ. A fact from a single run requires verification. Increases recall at the cost of precision; final filtering restores precision. Expensive, since every run is a full extraction.

## Working with Context

Context is the key to high-quality extraction. An isolated sentence is ambiguous; in context, everything is clear.

**Anaphora and Coreference.** "The company introduced a new product. It became a bestseller.": What became a bestseller? "It" refers to "product." LLMs naturally handle coreference thanks to the attention mechanism: they "remember" what is being discussed and correctly resolve pronouns. It is important to provide sufficient context. Cutting out paragraphs and processing them separately is a bad idea: connections will be lost.

**Domain Context.** "The patient takes aspirin": in medicine, "aspirin" is a MEDICATION; in everyday context, it is a PRODUCT. The domain determines interpretation. For domain-specific extraction, add context to the prompt: document type, relevant categories, terminology specifics.

**Temporal Context.** "Sales grew by 20% last quarter.", When exactly? Depends on the document date. For correct date extraction, provide a reference point: document creation date, event date, current date. The model will resolve relative time references.

## Handling Ambiguity

Real-world texts are full of ambiguities. A good system handles them explicitly rather than ignoring them.

**Multiple Interpretations.** "Apple released new chips": semiconductor chips? snack chips? The Apple context suggests semiconductors. But if the context is ambiguous, the system returns options with confidence scores: "85%: semiconductor chips, 15%: snack chips."

**Incomplete Information.** "The meeting will take place next Tuesday": the date is not specified. "The price is several million": the exact amount is unknown. The system returns partial information with incompleteness flags or requests clarification in an interactive scenario.

**Contradictions.** In long documents: "At the beginning of the year, the staff numbered 100 people" and "The company had 150 employees", which number is correct? The system flags contradictions, prioritizes more recent or reliable sources, and requests human resolution.

## Scaling Extraction

**Batching and Parallelism.** Processing documents one at a time is slow. Grouping into batches and sending them to the API in parallel speeds up the process. Considerations: contexts from different documents must not mix, API rate limits require management, errors in one document must not halt the rest.

**Incremental Processing.** When new documents are added, there is no need to reprocess everything. The system processes only what is new, maintaining and updating the overall knowledge graph.

**Deduplication.** Different documents describe the same entities differently: "Apple Inc.," "Apple," "Apple corporation": one entity. "Tim Cook," "Timothy D. Cook," "Apple CEO": one person. Entity resolution is a separate task. LLMs help by comparing descriptions and determining object identity.

When one extraction runs over many documents, the work becomes a pipeline of semantic operators, and Module 08, Semantic Pipelines covers cascades with guarantees, plan rewriting, and the variance between runs.

## Multi-Modal Extraction

Extraction is not limited to text. Vision-language models can extract structured data directly from images, PDFs, and scanned documents.

**The OCR problem:** Traditional document processing pipelines depend on OCR (Optical Character Recognition) to convert images to text before extraction. OCR fails on complex layouts: multi-column documents, tables with merged cells, forms with handwriting, documents with mixed text/diagram content. Each failure propagates downstream, if OCR misreads a number, the entire extraction is wrong.

**The ColPali approach** takes OCR out of retrieval. Instead of converting a document to text, it treats each page as an image and embeds it with a vision-language model, and a vision-language model then reads the retrieved page images to extract the fields. On the original ViDoRe retrieval benchmark, ColPali averaged 81.3 nDCG@5 against 65.5 to 67.0 for OCR-based text pipelines (Faysse et al., ICLR 2025). Retrieval is one step, and extraction still has to read each value correctly. On ViDoRe V3, a later and harder benchmark, a hybrid of visual and text retrieval answered hard queries best, and models asked to box the evidence for their answers agreed with human annotators far less than the annotators agreed with each other (Loison et al., arXiv 2601.08620 v2). Module 09, Multimodal Agents covers how an extracted value stays tied to its page.

**Practical applications:** Invoice processing (extracting line items, totals, vendor info from scanned invoices), form data extraction (insurance claims, government forms), table extraction from PDFs where the table structure is visual rather than semantic. In each case the model reads the layout from the image, and each extracted value still needs a link to its page and region so that a person or a check can confirm it.

**When to use multi-modal extraction:** Documents with complex visual layouts, scanned/photographed documents, forms, tables, and any document where OCR accuracy is insufficient. **When text extraction suffices:** Born-digital documents (Word, HTML) where text is already available programmatically. See Module 06, Late Interaction Retrieval for how ColPali retrieves pages.

---

## Extraction with a Validation Loop

A validation loop runs extraction in three stages, shown here on a contract:

1. **Initial Extraction**: the model receives contract text and returns structured data: effective date, expiration date, list of parties.

2. **Validation**: checking logical relationships. The start date cannot be later than the end date. Discrepancies are collected into an error list.

3. **Self-Correction**: the model receives feedback describing the problems along with the document text again. It analyzes the errors and performs re-extraction taking the feedback into account.

The key pattern is the feedback loop. Instead of simple repetition, the model receives a specific description of what went wrong. This increases the likelihood of successful correction. The approach ensures reliability for critical documents where accuracy of every field matters.

## Key Takeaways

Data extraction is turning chaos into order, prose into data structures.

Task types: entities (find objects), relationships (link objects), attributes (object characteristics), document structuring (full transformation).

LLMs radically simplify extraction through semantic understanding. They grasp meaning, resolve ambiguities, and work with new categories without fine-tuning.

Strategies range from direct approaches to complex pipelines with verification and ensembles. The choice depends on task complexity and reliability requirements.

Context is critically important: anaphora, domain, time. Provide the model with enough information for correct interpretation.

Ambiguities are inevitable. A good system handles them explicitly: returns options with confidence scores, flags incompleteness, detects contradictions.
