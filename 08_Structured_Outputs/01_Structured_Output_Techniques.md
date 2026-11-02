# Structured Output Techniques

## When Text Is Not Enough

Consider an automated resume processing system. A candidate uploads a document, and the system must extract the name, contacts, experience, education, skills, and store them in a database for filtering and analysis. GPT-6 returns a response: "John Smith is an experienced developer with 10 years of experience. He worked at Google and Microsoft..." Excellent text for a human. But how do you structure it for programmatic processing?

This is a fundamental problem of integrating language models into software systems. Models generate natural text: sentences, paragraphs, narratives. Programs operate on structures: objects, arrays, numbers. Structured output is the bridge between these worlds.

## The Problem with Unstructured Text

Free-form text is flexible and expressive but creates serious challenges for machine processing.

**Parsing ambiguity.** The phrase "I started working about five years ago" does not provide an exact date. When exactly: May 2019 or June 2020? "About": how approximate? And if the model writes "I joined the company in twenty nineteen": what regex covers all variants? Free-form text creates a combinatorial explosion of representations. Each field can be expressed in dozens of ways, ordering is arbitrary, delimiters vary. A reliable parser is practically impossible.

**Unpredictable structure.** The model adds introductory sentences, concluding remarks, and breaks information into sub-items. Each request is a format lottery. Even with temperature=0, structure changes depending on context. For database integration, predictability is required: the "age" field must contain a number, not "thirty-two years of youth and enthusiasm."

**Structure hallucinations.** The model hallucinates facts and structure. You requested three fields: it returned five. You expected an array: you got an object. You wanted a number, you got a string with explanations. Code crashes with an exception, or worse, silently accepts incorrect data, breaking downstream processes.

## Levels of Structured Output Guarantees

Structured output methods range on a scale from "hoping for the best" to "guaranteed schema."

**Level 1: Prompt engineering.** You ask the model to return JSON: "Please respond with a JSON object containing fields name, age, and occupation." Modern models understand JSON thanks to training on code and documentation. It works often but without guarantees. The model adds comments, uses single quotes, forgets brackets. This is a request, not a contract.

**Level 2: JSON Mode.** Providers (OpenAI, Anthropic) offer a mode that guarantees valid JSON. The system forcibly closes brackets and fixes syntax. The result always parses. However, only syntactic correctness is guaranteed. It could be {"random": "data"} instead of {"name": "John", "age": 30}. Structure is not controlled.

**Level 3: JSON Schema / Function Calling.** An exact result schema is specified. In OpenAI: via Function Calling, in Anthropic: via Tool Use. It is guaranteed through **constrained decoding**, at each generation step, the model's logit probabilities are masked so that only tokens that are valid continuations of the schema can be sampled. A finite automaton tracks the current position in the schema: after an opening brace, only key tokens or a closing brace are allowed; after a key, a colon; after a colon: the start of a value of the correct type. The model literally cannot produce invalid JSON because invalid tokens have zero probability.

This guarantees **syntactic** correctness but not **semantic** correctness. A JSON object can be perfectly valid structurally: all types correct, all required fields present, yet contain hallucinated values (a fictional address, an invented product name, a wrong date). This distinction matters for validation design: constrained decoding eliminates parsing errors, but business-rule validation (Level 4) is still needed for semantic correctness.

Implementations: Outlines (Python, FSM-based, works with vLLM and HuggingFace Transformers), Guidance (Microsoft, template-based), OpenAI Structured Outputs (built into the API with `strict: true`). Note: OpenAI reports a 200-500ms cold start for schema preprocessing on the first structured output call with a new schema.

You describe a schema: fields, types, required properties. The model returns JSON with the correct structure. Function Calling was originally designed for invoking functions but became a mechanism for structured output: the model "calls a function" with the required arguments, and you intercept them.

**Level 4: Schema + Validation + Retry.** Even with a guaranteed structure, values can be incorrect: negative age, email without @. Business rule validation, range checks, and format verification are added. On errors: feedback to the model requesting corrections. More API calls, but maximum reliability for critical applications.

## Choosing a Method

Different tasks require different levels of guarantees. Excessive complexity creates problems: additional API calls, increased code complexity, higher latency.

**Simple tasks:** 1-3 simple fields, human review, non-critical errors: prompt engineering is sufficient. Add a format example, request "Return only JSON, no other text." For prototypes and internal tools, this is enough.

**Integration tasks:** Results go into code, databases, APIs: Function Calling or JSON Schema is needed. You get type-safe data without parsing and guessing.

**Critical applications:** Finance, healthcare, legal documents: add validation and retry. Three requests with a correct result are better than one with an error that costs millions.

## Frameworks for Java

**LangChain4j AI Services**: a declarative approach through interfaces with methods that return Java objects. The framework automatically generates prompts, parses responses, and handles errors. Type safety at compile time. The most convenient approach for Java developers.

**Spring AI Output Converters**: integration into the Spring ecosystem. BeanOutputConverter generates instructions from Java classes, MapOutputConverter works with dynamic structures. Configuration through beans and configuration files.

**Direct API usage**: full control through OpenAI or Anthropic APIs with manual schema construction and parsing. More code, more flexibility. For non-standard scenarios and optimizations.

## Choosing Between the Five Techniques

**Prompt engineering** asks the model to return JSON with specific fields and a format example. Problems: the model wraps JSON in markdown blocks, adds preambles, uses single quotes, forgets brackets, adds comments. The solution is a response cleaning layer (remove markdown, extract JSON, parse). Works in 80-90% of cases, but the code is fragile. For prototypes and non-critical experiments.

**JSON Mode** guarantees valid JSON: the system monitors brackets, quotes, commas. In OpenAI, this is the responseFormat("json_object") parameter; in Anthropic: a flag in the request. Syntax is guaranteed, but not structure: it could be {"random": "stuff"} instead of {"name": "John"}. For cases with flexible data schemas, such as extracting arbitrary facts.

**Function Calling** describes an exact JSON Schema: fields, types, required properties, descriptions. In LangChain4j, a ToolSpecification with parameters is created. The model "calls a function" with the required arguments, and you intercept them. For example, for an invoice: invoiceNumber (string), vendorName (string), totalAmount (number), currency (string), dueDate (ISO string). The model must return exactly these fields. If information is unavailable. It returns null, but the structure is preserved. For integrations with databases, APIs, and financial systems.

**LangChain4j AI Services** uses a declarative approach through interfaces. A method is annotated with @UserMessage containing a prompt and returns the desired structure. The framework automatically: analyzes the return type, generates JSON Schema, creates a ToolSpecification, sends a request with Function Calling, parses the arguments, creates an object, and returns a type-safe result. Type safety at compile time, IDE autocompletion for fields, safe refactoring. The most convenient approach for Java applications.

**Spring AI** integrates with ChatClient. The.entity(CustomerInfo.class) method automatically analyzes the class structure, generates instructions, converts the response, and handles errors. It supports ParameterizedTypeReference for collections: List<OrderItem>, Map<String, Product>. A natural choice for Spring applications with @Configuration setup and dependency injection.

## Provider Comparison for Structured Outputs

Each major LLM provider offers a different mechanism for producing structured output, and the guarantees vary across the stack. The following table summarizes the available options so architects can choose the approach that matches their reliability requirements and deployment constraints.

| Provider | Mechanism | Schema Format | Guarantee Level | Notes |
|----------|-----------|--------------|-----------------|-------|
| **OpenAI** | Structured Outputs (`strict: true`) | JSON Schema | Syntactic + structural | Constrained decoding built into API. 200-500ms cold start per new schema |
| **Anthropic** | Tool Use with schema | JSON Schema (via tool parameters) | Syntactic + structural | Uses the tool calling mechanism - the model "calls a tool" with structured arguments |
| **Google** | Controlled generation | Pydantic schema or JSON Schema | Syntactic + structural | Available on Gemini via `response_schema` parameter |
| **Open-source (Outlines)** | Constrained decoding via FSM | JSON Schema, regex, CFG | Syntactic + structural | Works with vLLM, HuggingFace Transformers, llama.cpp. No vendor lock-in |
| **Open-source (Guidance)** | Template-based generation | Custom template language | Syntactic + structural | Microsoft-developed. Templates mix text and structured sections |

**Recommendation:** For API-based systems, use the provider's native structured output (OpenAI Structured Outputs, Anthropic Tool Use). For self-hosted models, Outlines with vLLM provides equivalent guarantees without vendor dependency. All approaches guarantee structure; none guarantee semantic correctness: validation remains your responsibility.

---

## Structured Extraction Tooling

Beyond provider APIs, three libraries have emerged as the standard toolkit for structured extraction in production:

**Instructor**: wraps any LLM provider with Pydantic schema validation and automatic retry on validation failure. Define a Pydantic model, call the LLM, get a validated object or an automatic retry with the validation error as feedback. Minimal setup, excellent for prototyping and development. The most popular choice for Python applications.

**BAML** (Boundary AI Markup Language): compile-time contracts for structured output. Schema violations are caught before deployment, not at runtime. Generates client code in multiple languages (Python, TypeScript, Ruby). For production systems where a runtime parsing failure is unacceptable.

**Outlines**: constrained decoding via finite state machine, running directly on the inference server (vLLM, HuggingFace). Guarantees valid output at the token level with zero retry overhead. Best for cost-critical self-hosted inference where every wasted token matters.

**Decision guide:** Instructor for development and rapid iteration. BAML for production systems with strict reliability requirements. Outlines + vLLM for high-volume self-hosted inference where cost optimization decides the design.

**Token overhead awareness:** JSON structural tokens (braces, quotes, colons, commas) and repeated key names add tokens to every object. At scale, this overhead is material: field name compression (e.g., `customer_satisfaction_score` -> `css`) can save 3-5 tokens per field. For internal agent-to-agent communication where human readability is not required, minimal-delimiter formats reduce overhead, see TOON below.

---

## Token-Oriented Object Notation (TOON)

JSON is the standard structured format, but its overhead is real: braces, quotes, colons, commas, and verbose key names consume tokens that carry no semantic information. For high-volume applications processing millions of requests per day, this overhead becomes a cost line of its own.

**TOON** and similar minimal-delimiter approaches cut tokens by declaring field names once and writing records as delimited values. TOON's own benchmark has reported roughly 40% fewer tokens than formatted JSON at similar accuracy, with much smaller savings against compact JSON, and JSON can be smaller for deeply nested data. The table below is illustrative, for one flat record inside a long uniform array.

| Format | Tokens for 10-field record | Relative Cost |
|--------|---------------------------|---------------|
| JSON | ~45 tokens | 1.0x |
| TOON / minimal delimiters | ~14 tokens | 0.31x |

**When to use JSON:** External APIs, persistent storage, human-readable logs, any boundary where interoperability with other systems matters. JSON is the universal interchange format: do not replace it where interoperability is required.

**When to use TOON / minimal formats:** Internal agent-to-agent communication, intermediate tool results consumed by the next LLM call, structured output that will be immediately parsed and never stored in its serialized form. The key criterion: will this data ever leave the agent system? If no: optimize for tokens. If yes: use JSON.

See Module 02, Context Engineering for the broader discussion of token budget management and output format optimization.

---

## Decision Models: Typed Answers Without Text

Every technique above asks a generative model to write a structure. A category that appeared at the end of September 2026 skips the writing. A decision model takes text or an image plus a set of named questions and returns typed answers, meaning probabilities, a selected option, or a score, with no prose to parse.

OpenAI's Decisions API, introduced on October 6, 2026, shows the shape. A request to `POST /v1/decisions` carries the input and a list of questions, each of one of three types:

- **predicate**: a yes-or-no question, answered with a probability between 0 and 1
- **choice**: one option from a supplied set, with a probability for each option and a confidence
- **score**: a rating against ordered levels, answered with a probability-weighted average that can fall between steps

It runs only on `gpt-6-luna`, at $0.10 per million input tokens with no output or cache charges. OpenAI claims about ten times the speed of the same model through the Responses API, without a published benchmark.

Five other vendors shipped the same product within two weeks. Microsoft's Decision-1, a post-trained Qwen 3.5 9B, charges $0.042 per million input tokens with output free. AWS's Strands Decider 2B is open and runs in about 115 ms on an RTX 3090. Cloudflare's Clef is Apache 2.0 at about 39 ms. Liquid released d1, and the vLLM Semantic Router project released five Apache 2.0 decision models from 0.8B to 27B parameters. All prices and latencies are vendor-reported (as of October 2026).

**Where they fit.** An agent loop is full of closed questions: which tool, which route, whether an output passes the guardrail, how an answer ranks against a rubric. Asking a generative model to answer each one in prose and then parsing the prose pays for tokens nobody reads and adds a parsing failure. A decision endpoint answers the branch directly at a fraction of the cost. The first stage of a production router, the complexity classifier described in Module 03, Resource Optimization, has exactly this shape.

**What to check before trusting one.** None of the six vendors published calibration data at launch. A probability is useful against a threshold only if 0.8 means right about 80% of the time on your inputs, and nothing guarantees that across domains. Measure it: label a few hundred real examples, group the returned probabilities into buckets, and compare each bucket's predicted rate with its observed accuracy. Then set the threshold from the cost of each kind of error. The endpoint returns probabilities instead of a verdict so that the application can make that choice.

Two limits in OpenAI's first release are typical of the category and worth designing for: images must be sent inline rather than by URL or file reference, and refusals arrive as a separate case the calling code has to handle.

## Streaming with Structured Output

### The Challenge

Streaming returns tokens one by one. This enables the user to see output as it is generated, reducing perceived latency. Structured output (JSON) is only valid when complete. Partial JSON is unparseable: `{"name": "Jo` is not a valid object. This creates a fundamental tension between low latency (streaming) and reliability (structured output).

In conversational chat, streaming is straightforward, each token extends the visible text. But when the output must be a valid JSON object consumed by downstream code, showing partial results requires special handling.

### Provider Solutions (as of mid-2026)

**OpenAI.** Streaming with `response_format: { type: "json_schema" }` produces valid partial JSON. Each streamed chunk is guaranteed to be a prefix of the final valid JSON object. Developers can parse progressively: field values become available as soon as the closing delimiter for that field is emitted. This works with both Structured Outputs (`strict: true`) and basic JSON Mode.

**Anthropic.** Tool input streams as partial JSON: each `content_block_delta` event carries an `input_json_delta` fragment, and the client concatenates the fragments and parses the result when the `content_block_stop` event arrives. The fragments are not valid JSON on their own, so parse only at the end or use a tolerant incremental parser. For streaming structured data outside of tool use, the recommended pattern is text blocks with explicit JSON formatting instructions followed by post-stream parsing.

**Google Gemini.** Supports streaming with `response_mime_type: "application/json"` and an optional `response_schema`. Behavior is similar to OpenAI, the model streams valid partial JSON that can be progressively parsed.

### Progressive Parsing Pattern

For streaming JSON, use an incremental JSON parser that emits events as key-value pairs arrive. Libraries like `partial-json-parser` (JavaScript) or `ijson` (Python) enable this pattern. The UX benefit is significant: display fields as they arrive. For example, show the title and summary to the user while the detailed body is still streaming. This is particularly effective for structured objects with multiple fields where early fields carry high informational value.

The implementation follows a pipeline: receive streamed token chunks, feed them to the incremental parser, emit field-complete events to the UI, and assemble the final validated object when the stream ends.

### When to Use Which Approach

**Streaming + structured output**: user-facing applications where perceived latency matters and output is JSON (dashboards, search results, form auto-fill). The user sees fields populating progressively.

**Non-streaming structured output**: backend pipelines, tool calls, batch processing, agent-to-agent communication where latency is less critical and the consumer is code, not a human. Simpler to implement and debug.

**Streaming + plain text**: conversational chat where structured output is not needed. The standard approach for chatbots and assistants where the output is natural language.

---

## Key Takeaways

Structured output is the bridge between language model text and program data structures. Without it, LLM integration into enterprise systems is fragile and unreliable.

Guarantee levels: prompt engineering (hope only), JSON Mode (syntax), Function Calling/JSON Schema (structure), Schema + Validation + Retry (maximum reliability with business rule validation).

The choice depends on criticality: prompts for prototypes, Function Calling for integrations, and the full stack with validation for critical systems.

Java ecosystem: LangChain4j AI Services (declarative approach), Spring AI (Spring integration). They hide the complexity of working with JSON Schema and parsing.

Decision models answer closed questions with typed probabilities and no text, at a fraction of a generative call's cost, which suits routing, tool selection, guardrails, and rubric grading. No vendor published calibration data at launch, so measure calibration on your own labelled sample before choosing a threshold.
