# Structured Output Techniques

## When Text Is Not Enough

Consider an automated resume processing system. A candidate uploads a document, and the system must extract the name, contacts, experience, education, skills, and store them in a database for filtering and analysis. The model returns a response: "John Smith is an experienced developer with 10 years of experience. He worked at Google and Microsoft..." Excellent text for a human. But how do you structure it for programmatic processing?

This is a fundamental problem of integrating language models into software systems. Models generate natural text: sentences, paragraphs, narratives. Programs operate on structures: objects, arrays, numbers. Structured output is the bridge between these worlds.

## The Problem with Unstructured Text

Free-form text is flexible and expressive but creates serious challenges for machine processing.

**Parsing ambiguity.** The phrase "I started working about five years ago" does not provide an exact date. When exactly: May 2019 or June 2020? "About": how approximate? And if the model writes "I joined the company in twenty nineteen": what regex covers all variants? Free-form text creates a combinatorial explosion of representations. Each field can be expressed in dozens of ways, ordering is arbitrary, delimiters vary. A reliable parser is practically impossible.

**Unpredictable structure.** The model adds introductory sentences, concluding remarks, and breaks information into sub-items. Each request is a format lottery. Even with temperature=0, structure changes depending on context. For database integration, predictability is required: the "age" field must contain a number, not "thirty-two years of youth and enthusiasm."

**Structure hallucinations.** The model hallucinates facts and structure. You requested three fields: it returned five. You expected an array: you got an object. You wanted a number, you got a string with explanations. Code crashes with an exception, or worse, silently accepts incorrect data, breaking downstream processes.

## Levels of Structured Output Guarantees

Structured output methods range on a scale from "hoping for the best" to "guaranteed schema."

**Level 1: Prompt engineering.** You ask the model to return JSON: "Please respond with a JSON object containing fields name, age, and occupation." Modern models understand JSON thanks to training on code and documentation. It works often but without guarantees. The model adds comments, uses single quotes, forgets brackets. This is a request, not a contract.

**Level 2: JSON Mode.** Some providers offer a mode that guarantees valid JSON; OpenAI's JSON mode, added in November 2023, was the first widely used one. Decoding is constrained to valid JSON, so the result parses unless generation stops at the token limit and cuts the object short; check the response's finish or stop reason before parsing. However, only syntactic correctness is guaranteed. It could be {"random": "data"} instead of {"name": "John", "age": 30}. Structure is not controlled.

**Level 3: JSON Schema / Function Calling.** An exact result schema is specified, through function calling or a native schema mode. Where the provider enforces the schema, as OpenAI's Structured Outputs did from August 2024 and Anthropic's strict tool use from November 2025, the guarantee comes from **constrained decoding**: at each generation step, the model's logit probabilities are masked so that only tokens that are valid continuations of the schema can be sampled. A finite automaton tracks the current position in the schema: after an opening brace, only key tokens or a closing brace are allowed; after a key, a colon; after a colon: the start of a value of the correct type. Invalid tokens get zero probability, so the model cannot produce invalid JSON, except when output stops at the token limit or the model refuses, two cases both providers document. A tool call without strict enforcement carries no such guarantee: Anthropic's documentation warns that without structured outputs Claude can return malformed JSON or tool inputs that break the schema.

This guarantees **syntactic** correctness but not **semantic** correctness. A JSON object can be perfectly valid structurally: all types correct, all required fields present, yet contain hallucinated values (a fictional address, an invented product name, a wrong date). This distinction matters for validation design: constrained decoding eliminates parsing errors, but business-rule validation (Level 4) is still needed for semantic correctness.

Implementations: Outlines (Python, FSM-based, works with vLLM and HuggingFace Transformers), Guidance (Microsoft, template-based), OpenAI Structured Outputs (built into the API with `strict: true`).

You describe a schema: fields, types, required properties. The model returns JSON with the correct structure. Function Calling was originally designed for invoking functions but became a mechanism for structured output: the model "calls a function" with the required arguments, and you intercept them.

**Level 4: Schema + Validation + Retry.** Even with a guaranteed structure, values can be incorrect: negative age, email without @. Business rule validation, range checks, and format verification are added. On errors: feedback to the model requesting corrections. More API calls, but maximum reliability for critical applications.

## Choosing a Method

Different tasks require different levels of guarantees. Excessive complexity creates problems: additional API calls, increased code complexity, higher latency.

**Simple tasks:** 1-3 simple fields, human review, non-critical errors: prompt engineering is sufficient. Add a format example, request "Return only JSON, no other text." For prototypes and internal tools, this is enough.

**Integration tasks:** Results go into code, databases, APIs: Function Calling or JSON Schema is needed. You get type-safe data without parsing and guessing.

**Critical applications:** Finance, healthcare, legal documents: add validation and retry. Three requests with a correct result are better than one with an error that costs millions.

## Typed Mapping in Application Frameworks

Application frameworks add a route on top of these levels: the developer names a type, and the framework derives a JSON Schema from it, sends the request through a mechanism the provider supports, and returns an instance of the type. On the JVM, LangChain4j does this when an AI Service method returns a record or a class, and Spring AI when a chat call asks for an entity of a given class (Module 07, LangChain4j, and Module 07, Spring AI). In Python, libraries such as Instructor and Pydantic AI do the same from a Pydantic model.

The convenience hides two choices that decide the guarantee. One is the mechanism the framework picked for the provider and model: a native structured-output mode, a forced tool call, or format instructions followed by parsing, which give different guarantees (Level 1 against Level 3). The other is what happens when the reply does not fit the type: an exception, a retry with the error sent back, or a partly filled object. Check both in the configuration you deploy. Direct use of the provider's API, with the schema written by hand and the reply parsed in your own code, gives full control at the cost of more code.

## Choosing Between the Techniques

**Prompt engineering** asks the model to return JSON with specific fields and a format example. Problems: the model wraps JSON in markdown blocks, adds preambles, uses single quotes, forgets brackets, adds comments. The solution is a response cleaning layer (remove markdown, extract JSON, parse). How often it succeeds depends on the model and the format, so measure the parse failure rate on your own traffic, and the cleaning code stays fragile. For prototypes and non-critical experiments.

**JSON Mode** guarantees valid JSON unless the reply hits the token limit: decoding keeps brackets, quotes, and commas valid. In OpenAI's API it is a response format setting. Syntax is guaranteed, but not structure: it could be {"random": "stuff"} instead of {"name": "John"}. For cases with flexible data schemas, such as extracting arbitrary facts.

**Function Calling** describes an exact JSON Schema: fields, types, required properties, descriptions. The model "calls a function" with the required arguments, and you intercept them. For example, for an invoice: invoiceNumber (string), vendorName (string), totalAmount (number), currency (string), dueDate (ISO string). The model must return exactly these fields. If information is unavailable, it returns null, and the structure is preserved. For integrations with databases, APIs, and financial systems.

## Provider Comparison for Structured Outputs

Providers and serving stacks produce structured output through four mechanisms, and the guarantee depends on the mechanism more than on the vendor. Providers moved between them quickly: Anthropic, for example, offered only the forced tool call until November 2025, when it added a JSON-schema output mode and strict tool inputs in beta. The table therefore names mechanisms and gives vendors as dated examples, so check the provider's current reference for the mode it offers and the subset of JSON Schema that mode accepts.

| Mechanism | How it works | What it guarantees | Dated examples |
|-----------|--------------|--------------------|----------------|
| **Native structured-output mode** | The provider compiles the JSON Schema and constrains decoding to it | Syntax and schema | OpenAI Structured Outputs (August 2024), Gemini controlled generation through `response_schema`, Anthropic structured outputs (November 2025) |
| **Forced tool call** | The model "calls a tool" whose parameters are the schema | Syntax, and the schema where the provider enforces it strictly | The usual route on Claude models before November 2025 |
| **Constrained decoding in your own serving stack** | A finite-state machine or grammar masks invalid tokens during sampling | Syntax and schema, also regular expressions and grammars | Outlines with vLLM, Hugging Face Transformers, or llama.cpp |
| **Template-based generation** | A template interleaves fixed text with constrained slots | Syntax and the template's structure | Microsoft's Guidance |

A native mode can add latency the first time it sees a schema. OpenAI's launch notes said a new schema was processed on its first request, which took under 10 seconds for typical schemas and up to a minute for complex ones, and that later requests ran without the penalty (OpenAI, "Introducing Structured Outputs in the API", August 6, 2024). Warm up the schemas you use before traffic arrives.

**Recommendation:** For API-based systems, use the provider's native structured-output mode where it exists and a forced tool call where it does not. For self-hosted models, constrained decoding in the serving stack gives the same structural guarantee without vendor dependency, within the subset of JSON Schema the engine supports (Module 07, Python Engineering for AI Systems, gives a benchmark of that coverage). Every mechanism guarantees structure at most and none guarantees semantic correctness, so validation remains your responsibility.

---

## Structured Extraction Tooling

Beyond provider APIs, three open-source libraries show the main approaches to structured extraction:

**Instructor**: wraps any LLM provider with Pydantic schema validation and automatic retry on validation failure. Define a Pydantic model, call the LLM, get a validated object or an automatic retry with the validation error as feedback. Minimal setup, excellent for prototyping and development.

**BAML** (from BoundaryML): a language for declaring LLM functions with typed inputs and outputs, compiled into client code for Python, TypeScript, and other languages. The compiler and the generated types catch contract mismatches in your own code before deployment. The model's reply is still parsed at runtime, by a lenient parser that repairs common JSON defects such as trailing commas and coerces the reply to the declared type, and a reply it cannot coerce raises a validation error the calling code has to handle. For production systems that want typed contracts shared across languages.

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

Every technique above asks a generative model to write a structure. A category that appeared in the autumn of 2026 skips the writing. A decision model takes text or an image plus a set of named questions and returns typed answers, meaning probabilities, a selected option, or a score, with no prose to parse.

OpenAI's Decisions API, introduced on October 6, 2026, shows the shape. A request to `POST /v1/decisions` carries the input and a list of questions, each of one of three types:

- **predicate**: a yes-or-no question, answered with a probability between 0 and 1
- **choice**: one option from a supplied set, with a probability for each option and a confidence
- **score**: a rating against ordered levels, answered with a probability-weighted average that can fall between steps

At launch it ran on one small model and charged for input tokens only, since the output is a handful of numbers. OpenAI claimed about ten times the speed of the same model through the Responses API and published no benchmark.

Within two weeks five other vendors shipped comparable models, three of them under open licenses, with vendor-reported latencies in the tens of milliseconds for the smallest (October 2026). That made the category a component a team can host itself as well as an API to call.

**Where they fit.** An agent loop is full of closed questions: which tool, which route, whether an output passes the guardrail, how an answer ranks against a rubric. Asking a generative model to answer each one in prose and then parsing the prose pays for tokens nobody reads and adds a parsing failure. A decision endpoint answers the branch directly at a fraction of the cost. The first stage of a production router, the complexity classifier described in Module 03, Resource Optimization, has exactly this shape.

**What to check before trusting one.** None of the six vendors published calibration data at launch. A probability is useful against a threshold only if 0.8 means right about 80% of the time on your inputs, and nothing guarantees that across domains. Measure it: label a few hundred real examples, group the returned probabilities into buckets, and compare each bucket's predicted rate with its observed accuracy. Then set the threshold from the cost of each kind of error. The endpoint returns probabilities instead of a verdict so that the application can make that choice.

Two limits in OpenAI's first release are typical of the category and worth designing for: images must be sent inline rather than by URL or file reference, and refusals arrive as a separate case the calling code has to handle.

## Streaming with Structured Output

### The Challenge

Streaming returns tokens one by one. This enables the user to see output as it is generated, reducing perceived latency. Structured output (JSON) is only valid when complete. Partial JSON is unparseable: `{"name": "Jo` is not a valid object. This creates a fundamental tension between low latency (streaming) and reliability (structured output).

In conversational chat, streaming is straightforward, each token extends the visible text. But when the output must be a valid JSON object consumed by downstream code, showing partial results requires special handling.

### How Providers Stream Structured Output

The three large providers took different routes in 2025 and 2026. The patterns below last, and the parameter names are what to check in the current reference.

**OpenAI.** Streaming with `response_format: { type: "json_schema" }` sends the JSON text in order, so the stream so far is always a prefix of the final valid object. Developers can parse progressively: field values become available as soon as the closing delimiter for that field is emitted. This works with both Structured Outputs (`strict: true`) and basic JSON Mode.

**Anthropic.** Tool input streams as partial JSON: each `content_block_delta` event carries an `input_json_delta` fragment, and the client concatenates the fragments and parses the result when the `content_block_stop` event arrives. The fragments are not valid JSON on their own, so parse only at the end or use a tolerant incremental parser. Before Anthropic added its JSON-schema output mode in November 2025, structured data outside tool use came from text with explicit JSON formatting instructions and parsing after the stream ended.

**Google Gemini.** Supports streaming with `response_mime_type: "application/json"` and an optional `response_schema`. Behavior is similar to OpenAI, the model streams valid partial JSON that can be progressively parsed.

### Progressive Parsing Pattern

For streaming JSON, use an incremental JSON parser that emits events as key-value pairs arrive. Libraries like `partial-json-parser` (JavaScript) or `ijson` (Python) enable this pattern. The UX benefit is significant: display fields as they arrive. For example, show the title and summary to the user while the detailed body is still streaming. This is particularly effective for structured objects with multiple fields where early fields carry high informational value.

The implementation follows a pipeline: receive streamed token chunks, feed them to the incremental parser, emit field-complete events to the UI, and assemble the final validated object when the stream ends.

### When to Use Which Approach

**Streaming + structured output**: user-facing applications where perceived latency matters and output is JSON (dashboards, search results, form auto-fill). The user sees fields populating progressively.

**Non-streaming structured output**: backend pipelines, tool calls, batch processing, agent-to-agent communication where latency is less critical and the consumer is code, not a human. Simpler to implement and debug.

**Streaming + plain text**: conversational chat where structured output is not needed. The standard approach for chatbots and assistants where the output is natural language.

---

## Design Exercise: Structured Output for Claim Intake

An insurer's intake service reads a customer's description of a car accident and must produce a claim record: policy number, date, location, parties, damage items with estimates, and a routing decision between fast track and adjuster review. Design the structured output: the guarantee level for the record, from a format request in the prompt to a schema with validation and retries; the typed mapping your framework performs and what it does with a reply that does not fit; whether the routing decision suits a decision model with a typed probability, and how its threshold is calibrated; and how a partial record streams to the screen where a claims handler watches it fill.

A reviewer can tell the design works when the schema guarantees the structure and the business rules are checked after parsing, when the framework's behavior on a reply that does not fit is known and tested, when the routing threshold was set on a labeled sample of past claims, and when streamed fields are shown as provisional until the record validates. The contrasting case is a prototype that drafts a summary a person reads, where asking for a format in the prompt is enough.

---

## Key Takeaways

Structured output is the bridge between language model text and program data structures. Without it, LLM integration into enterprise systems is fragile and unreliable.

Guarantee levels: prompt engineering (hope only), JSON Mode (syntax), Function Calling/JSON Schema (structure), Schema + Validation + Retry (maximum reliability with business rule validation).

The choice depends on criticality: prompts for prototypes, Function Calling for integrations, and the full stack with validation for critical systems.

Application frameworks map a reply to a type the developer names, in Java and Python alike. They hide the JSON Schema and the parsing, and with them the mechanism they chose and their behavior on a reply that does not fit, so check both.

Decision models answer closed questions with typed probabilities and no text, at a fraction of a generative call's cost, which suits routing, tool selection, guardrails, and rubric grading. No vendor published calibration data at launch, so measure calibration on your own labeled sample before choosing a threshold.
