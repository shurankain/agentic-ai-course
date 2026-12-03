# Tool Use

A language model on its own is a scholar locked in an ivory tower. It knows many facts, can reason and generate text, but it is cut off from the real world. Its knowledge is frozen at the time of training. It cannot check the current weather, look up a stock price, or send an email.

Tools are the windows and doors that open this tower to the outside world. Each tool gives the agent a new capability: a search tool enables finding up-to-date information, a calculator enables precise computations, an API client enables interaction with external services.

But tools are not merely "additional features." They fundamentally change the nature of the system. With tools, an LLM stops being a passive source of text and becomes an active agent capable of acting in the world.

---

## The Function Calling Concept

### From Text to Structured Calls

Traditionally, language models generate unstructured text. To the question "What is the weather in Kyiv?" a model might respond: "Unfortunately, I do not have access to current weather data." This is an honest but useless answer.

Function Calling (also known as Tool Use) is a mechanism that allows the model to generate structured function calls instead of plain text. The model is trained to recognize situations where an external tool is needed to answer, and to generate the correct call to that tool with the right parameters.

With Function Calling, given the same weather question, the model generates not a text response but a structured request: "call the function get_weather with parameter city='Kyiv'." The system executes this function, obtains the result, and the model formulates the final answer based on the received data.

### Anatomy of an Interaction

Interaction with tools occurs in several stages. First, the user sends a request. The model analyzes it and decides: can it answer from its own knowledge, or is an external tool needed?

If a tool is needed, the model generates a function call. This is not arbitrary text but a structured object: the tool name and arguments in a specified format. The system intercepts this call and passes it to the tool executor.

The executor validates the call, performs the actual operation, and returns the result. This result is passed back to the model as part of the context. The model analyzes the received data and formulates the final answer for the user.

An important point: the model does not execute tools itself. It only generates instructions for calling them. Actual execution happens in a controlled environment where security and correctness of operations can be managed.

### The Bridge Between Language and Action

Function Calling solves a fundamental problem: how to transition from fuzzy natural language to precise programmatic calls. The user says "find information about the latest Apple news": this is an ambiguous request. What exact search query should be used? How many results are needed? What time range?

A model trained on Function Calling transforms this ambiguity into a specific call with specific parameters. It "understands" the user's intent and translates it into a precise specification.

This works in both directions. A function's result is structured data (JSON, table, text). The model must interpret this data and convert it into a response the user can understand. That means making sense of the raw data and presenting it in the context of the original question.

### How Function Calling Is Implemented in Model Training

To understand the capabilities and limitations of tool use, it helps to know how models are **trained** to use tools.

The ability of models to use tools evolved gradually. Early approaches relied on zero-shot and few-shot prompting: models received tool descriptions in the prompt and "hoped" to understand the format. Quality was low, with many JSON format errors.

The breakthrough came with supervised fine-tuning specifically for tool use. Models were fine-tuned on datasets with examples of correct tool calls. Special tokens were introduced for marking calls and results. This improved accuracy.

Modern models use RLHF (reinforcement learning from human feedback) to optimize tool selection and usage. A reward model evaluates how correctly the model selected a tool and filled in parameters.

**What the model learns to do:**

1. **Tool Selection**: recognize when a tool is needed versus when it can answer directly
2. **Format Compliance**: generate syntactically correct calls in JSON format
3. **Parameter Filling**: extract required arguments from the user's request
4. **Result Interpretation**: understand the execution result and use it in the response

**Practical implications for design:**

Models were predominantly trained on simple, flat tool schemas like `get_weather(city: string)` or `search(query: string, limit: int)`. These schemas therefore work best. Complex nested structures, callbacks, binary data. All of these require more detailed descriptions and examples, since the model saw few such cases in training data.

Training on "good" examples via RLHF makes models conservative, they tend toward safe, proven choices. Unusual use cases require explicit mention in the tool description.

Function calling is a specialized form of instruction following. Models with high instruction-following quality (high IFEval score) typically use tools well, since both abilities are formed through pre-training, supervised fine-tuning, and RLHF.

---

## Anatomy of a Tool

### Four Required Components

Every tool consists of four inseparably linked parts: name, description, parameter schema, and execution function.

**Name**: a unique identifier for the tool. The model uses it when generating a call. The name should be short but informative: `web_search`, `send_email`, `query_database`. Avoid overly generic names (`do_task`) or overly long ones (`search_the_web_for_information`).

A good tool name is self-documenting and reflects its purpose. Use snake_case for compatibility with LLM APIs. The name must be unique within your toolset to avoid confusion during selection. If you have several similar tools, use prefixes for categorization: `db_query`, `db_insert`, `file_read`, `file_write`.

**Description**: a critically important element that is often underestimated. It is an instruction for the model: when to use this tool, what tasks it is designed for, and what tasks it is not designed for. A good description contains examples of appropriate use and explicit limitations.

The tool description is your primary communication channel with the model. Through it you explain what the tool does and when to apply it. A poor description leads to the model either ignoring a useful tool, using it incorrectly, or applying it in situations it was not designed for.

An effective description follows this structure: brief purpose (one sentence), typical use cases (2-3 examples), explicit limitations (what the tool does NOT do), important details (input data format, expected output format). Use language close to user queries. This improves semantic matching during tool selection.

**Parameter schema** defines what arguments the tool accepts. It is a full specification with types, descriptions, default values, and constraints. The more precise the schema, the more correctly the model will fill in parameters.

The parameter schema works as a two-sided contract: it helps the model understand what data to provide and simultaneously is a basis for validation on the execution side. A well-designed schema minimizes the number of validation errors, saving tokens and time on retries.

For each parameter, specify: the exact data type (string, number, boolean, array, object), a semantic description (not just "city" but "City name in English, e.g., 'Kyiv', 'London'"), whether it is required (required: true/false), a default value if applicable, and constraints (enum for fixed values, minimum/maximum for numbers, pattern for strings).

Enum parameters are especially useful: they explicitly restrict the model's choices to predefined options, preventing typos and incorrect values. Instead of "unit: string" use "unit: enum ['celsius', 'fahrenheit']".

**Execution function**: the actual code that does the work. It receives validated arguments and returns a result. Reliability, security, and predictability are key here.

The execution function should be deterministic to the extent possible: identical inputs should produce identical results. This simplifies debugging and makes agent behavior predictable. Handle all expected errors gracefully, returning clear messages instead of exceptions. The model should receive error information in a format that allows it to either correct the call or try an alternative approach.

Set reasonable timeouts for operations that may run for a long time. If a tool makes an external API request, do not wait indefinitely: limit the wait time and return an informative error on timeout. Log all calls for auditing and debugging, but be careful with sensitive data in logs.

### The Art of Tool Descriptions

A tool description is a prompt for the model. Like any prompt, it requires careful crafting. A poor description causes the model to use the tool incorrectly or not use it at all.

An effective description answers three questions. First: what does the tool do? This should be clear from the first sentence. Second: when should it be used? List typical scenarios. Third: when should it NOT be used? This is often more important: the model needs to know the boundaries of applicability.

For example, for a search tool it is insufficient to write "searches the internet." You need to clarify: for current news: yes, for historical facts: no (the model knows those itself). For checking fresh prices: yes, for basic definitions: no.

Parameter descriptions are equally important. The "query" parameter for search: what should go into it? The user's full question or keywords? In what language? With what level of detail? All of this should be explicitly stated.

When writing descriptions, consider the psychology of a language model. Models respond better to specific examples than to abstract rules. Instead of "use for temporal data" write "use for exchange rates, stock prices, weather." Models are sensitive to wording: the phrase "read-only data" may be ignored, while "never modifies data" is received better.

Description length is a balancing act. A description that is too short does not give the model enough context for correct selection. One that is too long dilutes key information and consumes context tokens. Anthropic's tool-use documentation of 2025 and 2026 asked for at least three to four sentences per tool description, more for a complex tool, including what each parameter means. Treat that as a floor and test the length against your own selection accuracy.

Test descriptions empirically. Check how the model behaves with your wording on typical queries. If the model systematically selects the wrong tool, the problem is often in the description, not in the model's capabilities.

### Structured Outputs for Tool Calls: Guaranteed JSON

Traditionally, the model generates tool calls as text, which is then parsed. But what if the text is invalid JSON? Or the parameters do not match the schema? The request must be retried, wasting tokens and time.

**Structured Outputs** solves this problem. It is a generation mode in which the model **guarantees** valid JSON conforming to a given schema. Not "tries to": guarantees.

How does this work under the hood? It uses constrained decoding, a technique where at each generation step the model selects only those tokens that do not violate JSON validity. An automaton of valid JSON strings is constructed, and token selection is constrained by this automaton.

OpenAI introduced this technology in August 2024 for GPT-4o. When the `strict: true` mode is enabled for a tool, the model physically cannot generate invalid JSON or omit required fields.

**Advantages:**
- Zero parsing error rate: JSON is always valid
- Zero schema mismatch rate: every field is present with its declared type, and the values still need checking
- No retry-loop overhead for format errors: works on the first attempt
- Predictable format: the content is still sampled, so the same request can return different values

**Limitations:**
- All fields must be required (or nullable): simplifies constrained decoding
- additionalProperties must be false, strict validation
- Nesting depth restrictions: performance overhead
- Recursive schemas are limited, automaton complexity

Structured Outputs moves the format from "the model tries to generate valid JSON" to "the model cannot generate malformed output." It guarantees structure and nothing more: a valid object can still carry a wrong date, an invented identifier, or a misread amount, so the executor still validates the values (Module 08, Structured Output Techniques).

---

## Types of Tools

### Information Retrieval Tools

The most common category: tools that fetch data from external sources. Web search, database queries, file reading, API calls.

Their distinguishing characteristic is that they do not change the state of the external world. They only read, never write. This makes them the safest category, with one exception that cannot be undone: a read can leak data, and a tool that fetches a URL can carry data out to whoever controls that URL (Module 14, Prompt Injection).

However, they have their own risks. Inefficient queries can overload external systems. Careless data handling can lead to leaks of confidential information. It is important to control what data the tool can extract and how it presents that data.

When designing information retrieval tools, consider: the size of returned data (an overly large response will overflow the model's context), data format (structured JSON is better than unformatted text), caching (repeated requests for the same data are wasteful), and rate limiting (protection against overloading data sources).

Information retrieval tools are the foundation of most agents. They allow overcoming the primary limitation of LLMs: outdated knowledge frozen at the time of training. With properly designed information retrieval tools, the agent always has access to current data.

### Action Execution Tools

The second category: tools that change the state of the world. Sending emails, creating files, publishing posts, executing transactions.

These tools require heightened attention to security. An erroneous call can have irreversible consequences: a deleted file cannot be restored, a sent email cannot be recalled.

The typical practice is to require user confirmation before executing critical actions. The agent plans the action, shows it to the user, and executes it only after explicit approval.

A criticality gradient helps decide what requires confirmation. Reading a file: low criticality, executed automatically. Creating a file: medium criticality, may require confirmation depending on policy. Deleting a file: high criticality, always requires confirmation. Financial transactions: critical operation, requires confirmation and additional authorization.

Idempotency is an important property for action tools. An idempotent operation can be executed multiple times with the same result as a single execution. This simplifies error handling and retries. Creating a file with overwrite: idempotent. Appending a line to a file, not idempotent.

### Computation Tools

The third category: tools that perform precise computations. Calculators, statistical analysis, code execution.

Language models are notoriously error-prone in arithmetic. They can incorrectly multiply numbers or make mistakes in complex calculations. Computation tools solve this problem: the model formulates the task, and specialized code executes it.

A special case is tools for executing arbitrary code. They are powerful but dangerous. Code may contain bugs or be malicious. Such tools require isolation (sandboxing) and strict limitations.

Designing computation tools requires a balance between flexibility and security. A calculator for simple mathematical expressions is safe and flexible enough for most tasks. A Python REPL with full library access is maximally flexible but requires serious isolation. A restricted Python interpreter with a whitelist of allowed modules, a trade-off between flexibility and security.

Computation tools are especially useful for data science agents, financial analysts, scientific research: anywhere computational accuracy is critical and the language model alone is insufficiently reliable.

---

## Tool Selection Strategies

### Theory of Tool Selection: How the Model Makes Decisions

Before discussing practical strategies, it is important to understand: **how does the model decide which tool to use?**

When the model "sees" tool descriptions, it processes them as part of the context. Tool selection is a classification task solved by the attention mechanism. The model determines the semantic match between the user's request and each tool's capabilities, then generates the most probable call.

**Factors influencing selection:**

Position in the list matters: the first and last tools are selected more frequently due to positional bias. Place the most important or frequently used tools at the beginning of the list.

Description length and detail affect selection accuracy. More detailed descriptions help the model better understand the purpose, but overly long descriptions dilute key information. Balance is critical.

Semantic similarity between the query and description is the key factor. Use language in descriptions that is close to actual user queries. If users ask "what's the weather," use the word "weather" in the description rather than "meteorological conditions."

Recent use creates recency bias: tools from recent context are selected more frequently. Account for this during long sessions.

Name uniqueness reduces confusion. Avoid similar names like `search`, `search_web`, `web_search`: the model may get confused.

**Typical selection errors:**

Tool confusion arises when two tools have similar descriptions. Symptom: the model systematically selects the wrong tool from a similar pair. Solution: strengthen the differences in descriptions, explicitly state when to use one versus the other.

Capability overestimation: the model overestimates a tool's capabilities. Symptom: calls with parameters the tool does not support. Solution: explicitly list limitations in the description.

No-tool bias: the model ignores tools and tries to answer from its own knowledge. Symptom: outdated information instead of current data. Solution: strengthen usage triggers in the description, explicitly state "use this tool for..."

### The Scale Problem

When an agent has three tools, the choice is obvious. But what happens when there are thirty? Or three hundred?

As the number of tools grows, two problems arise. First: context size. Descriptions of all tools may not fit in the model's context window. Second: selection quality. The more options there are, the harder it is for the model to choose correctly.

Strategies for filtering and prioritizing tools are needed.

There is also a distribution problem hiding behind the selection problem. Three hundred tools do not arrive as three hundred independent decisions; they arrive as bundles that someone installed. **Agent Plugins 1.0**, announced in August 2026 by AWS, Cursor, Microsoft, OpenAI, Vercel, and Google, standardizes that bundle: a `plugin.json` manifest, `SKILL.md` files carrying instructions and knowledge, and an optional `mcp.json` declaring MCP servers, all versioned as one package.

This matters for tool selection in a way worth planning around. Installing a plugin adds its whole toolset to the agent's surface at once, so the unit that inflates your context and dilutes your selection quality is the package, not the tool. Audit at that granularity. Module 05, MCP Components covers the format, including why a plugin should be treated as a supply-chain dependency.

### Semantic Tool Search

The idea is simple: instead of showing the model all tools, find the most relevant ones for the current request.

Each tool's description is converted into a vector via an embedding model. When a user request arrives, it is also converted into a vector. Then the tools with the closest vectors are found.

This allows efficiently filtering hundreds of tools down to the few most suitable ones. The model works only with relevant options, which improves selection quality and conserves context.

### Categorization and Hierarchy

An alternative approach is to organize tools into a hierarchy. At the top level: categories: data operations, communications, computations, system operations. Within each category: specific tools.

Selection occurs in two stages. First, the model determines the task category. Then it selects a specific tool from that category. This reduces cognitive load: instead of choosing from a hundred options, choosing from five categories, then from twenty tools.

Categorization also helps with permissions. Access to entire categories can be restricted for certain users or scenarios.

### Adaptive Selection

Advanced systems learn to select tools based on experience. If a particular combination of tools successfully solves a class of tasks, the system remembers this pattern.

When a similar task arrives, the system immediately suggests the proven set of tools. This speeds up resolution and reduces errors.

This approach requires feedback mechanisms: how does the system know the selection was successful? Typically, a combination of explicit signals (user approved the result) and implicit signals (task completed without errors) is used. A run can finish without errors and still be wrong, so check a random sample of the runs counted as successes before the system learns from them.

### Forcing a Tool Call

Most APIs let you force the model to call a particular tool, through a `tool_choice` setting or its equivalent. It is the obvious way to guarantee structured output or to make a step deterministic, and it is less portable than it looks. On Claude Opus 5.5, for example, forced tool use returned an error and thinking could no longer be disabled (October 2026), so code that pinned `tool_choice` to a specific tool on an earlier model broke on upgrade before any prompt or schema change. Check forced-tool behavior on every model upgrade.

Two habits avoid the problem. Make the tool the only reasonable choice through its description and the instructions rather than through a flag, and validate the response shape in the executor regardless. And if a step must produce a typed result with no reasoning around it, use a structured-output mode or a dedicated decision endpoint for that step, rather than forcing a tool call on a reasoning model.

### Parallel Tool Calls: When You Can and When You Cannot

Major LLM APIs support **parallel tool calls**: the model can generate multiple tool calls in a single response. This speeds up execution but requires understanding dependencies.

**Types of dependencies between tools:**

Data Dependency, when one tool needs the output of another. For example, `search_user(email)` -> `get_orders(user_id)`. The second call requires user_id from the first; parallel execution is not possible.

Temporal Dependency, when execution order matters for the result. For example, `create_file(path)` -> `write_to_file(path, content)`. The file must exist before writing; sequential execution is required.

Resource Dependency, when tools compete for the same resource. For example, two calls to `update_config(key, value)` can create a race condition. Caution is required.

No Dependency (independent tools), when tools are completely independent. For example, `get_weather("Kyiv")`, `get_stock_price("AAPL")`, `search_news("AI")` access different sources with no overlap. They can be safely executed in parallel.

**How the model decides about parallelism:**

Models are trained to recognize independent requests. For the question "What is the weather in Kyiv and the current Bitcoin price?" the model will generate two parallel calls. For the question "Find the user by email and show their orders," the model will execute sequentially, first the search, then the order query with the obtained user_id.

**Practical recommendations:**

Allow parallelism for obviously independent requests and read-only operations without overlap. Execute write operations on the same resource sequentially. When dependencies are unclear, be conservative: sequential is better than risking a race condition. For high-latency tools (web APIs), maximize parallelism to reduce overall execution time.

---

## Execution and Error Handling

### Executor as a Protective Layer

Between the model and actual tool execution sits a component called the Executor or Tool Runner. Its job is to make each function call safe and predictable.

The Executor verifies that the requested tool exists and is available. It validates arguments against the tool's schema. It sets a timeout: a tool cannot run indefinitely. It catches exceptions and converts them into clear error messages.

The Executor can also log all operations for auditing, check user permissions, and limit call frequency (rate limiting).

The Executor is a circuit breaker for tools. If a particular tool systematically fails, the Executor can temporarily disable it, preventing cascading errors. This is especially important when interacting with external APIs that may be unstable.

**Classify tools by risk, and check policy before the handler runs.** The Executor is the natural place for this because it is the last component that sees a call while the side effect has not yet happened. Sort tools from read-only through write to critical, where critical covers merges, deployments, payments, and deletions, and attach the policy to the class rather than to each tool. Cloudflare's WriteGuard, which entered private beta for its MCP Portal in August 2026, took exactly this shape: risk classification, then policy evaluation, then the handler (Module 14, Tool Policy and Information-Flow Enforcement).

Placement is what makes this work. A permission check written into the tool implementation, or stated in the system prompt, can be bypassed by a model error or a compromised client-side skill. A check in front of the handler cannot, because nothing has executed yet. The same reasoning explains why an approval prompt shown to the user by the model is not a control: the model is the thing being constrained.

**Carry identity into the call, not just arguments.** An Executor that knows only "which tool and which arguments" cannot answer the question an incident review asks. Pass the human who initiated the run, the session, the agent or sub-agent identity, and the delegation chain, and record the policy decision alongside the call. Module 14, Agent Security covers why per-run identity beats a shared service account, and the short version is speed: an agent can repeat a mistaken call thousands of times inside the window a human would need to notice one.

Execution metrics are collected by the Executor automatically: latency of each call, success rate, error types, result sizes. These metrics are critical for monitoring system health and optimizing performance.

The sketch below puts these duties in order for one call, in plain Java 21 with no framework: look up the tool, check the required arguments, decide by risk class and caller before anything runs, record the decision, run the handler under a timeout, and turn every failure into text the model can act on. The timeout branch treats reads and writes differently. A write that timed out is an unknown outcome: it may have happened, so its state is looked up before any retry, and a blind retry can apply it twice (Module 13, Deployment Strategies).

```java
import java.util.*;
import java.util.concurrent.*;
import java.util.function.Function;

enum Risk { READ, WRITE, CRITICAL }

record Tool(String name, Risk risk, Set<String> required, Function<Map<String, Object>, String> handler) {}

record ToolCall(String tool, Map<String, Object> args, String user, String session) {}

interface Policy { Optional<String> deny(Tool tool, ToolCall call); }   // empty means allowed

final class ToolExecutor {
    private final Map<String, Tool> tools;
    private final Policy policy;
    private final ExecutorService pool = Executors.newVirtualThreadPerTaskExecutor();

    ToolExecutor(Map<String, Tool> tools, Policy policy) { this.tools = tools; this.policy = policy; }

    /** Returns text for the model: a result or an error it can act on. A policy check that throws
        propagates, so a broken policy stops the call instead of letting it through. */
    String execute(ToolCall call, long timeoutMs) {
        Tool tool = tools.get(call.tool());
        if (tool == null) return "error: unknown tool " + call.tool();
        for (String field : tool.required())
            if (!call.args().containsKey(field)) return "error: missing argument " + field;
        Optional<String> denied = policy.deny(tool, call);    // decided before anything runs
        audit(call, denied);                                  // who, which tool, which decision
        if (denied.isPresent()) return "error: denied, " + denied.get();
        Future<String> result = pool.submit(() -> tool.handler().apply(call.args()));
        try {
            String text = result.get(timeoutMs, TimeUnit.MILLISECONDS);
            if (text == null) return "error: " + call.tool() + " returned no result";
            return text.length() > 4_000 ? text.substring(0, 4_000) + " [truncated]" : text;
        } catch (TimeoutException e) {
            result.cancel(true);
            return tool.risk() == Risk.READ
                ? "error: timed out; retry once or answer without this result"
                : "error: timed out; the change may or may not have been applied, check before retrying";
        } catch (ExecutionException e) {
            return "error: " + call.tool() + " failed: " + e.getCause().getMessage();
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            return "error: interrupted";
        }
    }

    private void audit(ToolCall call, Optional<String> denied) { /* append-only log entry */ }
}
```

A refund tool registered as `CRITICAL` with a policy that requires an approval is denied before its handler runs, and the denial is in the audit log with the user and session that asked for it.

### Graceful Degradation

Tools can fail. API unavailable, file not found, request exceeded a limit. The agent must be able to handle failures.

The first level of defense: retries. Many errors are temporary: network timeout, overloaded server. Several retries with exponential backoff often resolve the issue for reads and for idempotent writes. A write that timed out is an unknown outcome, as in the executor's timeout branch above, so look up its state before any retry or send it with an idempotency key that the service deduplicates. Module 03, Durable Execution and Side Effects covers how a resumed run settles such a write.

Exponential backoff is critical for avoiding overloading an already struggling service. First attempt immediately, second after 1 second, third after 2 seconds, fourth after 4 seconds. With the addition of jitter (random variation) to prevent the thundering herd problem.

The second level: alternative tools. If one search API is unavailable, try another. If a file cannot be read directly, perhaps a copy exists.

The fallback tool strategy should be explicitly defined in the system configuration. For each critical tool, specify a list of alternatives in order of preference. The model should not decide which alternative to use on its own. This decision is made by the Executor based on predefined rules.

The third level: strategy change. Perhaps the task can be solved without this tool. The model must be able to adapt its approach when resources are unavailable.

Adaptability requires the model to receive an informative error message. Not just "tool unavailable" but "the search tool is temporarily unavailable, try formulating an answer based on your knowledge or suggest the user try again later." Such a message gives the model context for making a reasonable decision.

### Result Formatting

The result of tool execution needs to be passed to the model for further processing. But results vary: JSON object, table, long text, binary data.

The model works best with text of moderate length. If the result is too large, it needs to be trimmed. If too structured, converted into a readable format.

Smart truncation preserves important information. For JSON: structure and key fields. For tables: headers and representative rows. For long text, beginning, end, and an indication of omitted middle content.

Truncation strategies depend on data type. For search result lists: show the first 3-5, add "N more results omitted." For JSON objects: show the first level in full, truncate nested objects. For text: first 500 characters, last 200 characters, indication of omitted middle section.

Some results require format conversion. Tabular data is better presented as a markdown table than CSV. HTML needs to be stripped of tags while preserving structure. XML should be converted to more readable JSON.

It is also important to include meta-information about the result: original data size, how much information was omitted, data retrieval timestamp, and data source. This helps the model correctly interpret the result and formulate an accurate answer for the user.

---

## Tool Security

### Principle of Least Privilege

Each tool should have only the permissions necessary for its operation. A search tool should not have access to the file system. A file-reading tool should not be able to delete files.

This limits damage in case of errors or attacks. Even if an attacker manages to manipulate the agent, they will be limited to the capabilities of available tools.

In practice, this means creating separate tools for different operations instead of a single "super-tool." A database read tool is separated from a database write tool. A file viewing tool is separated from a file modification tool.

The granularity of privilege separation is a critical design decision. Too coarse a separation (one tool for all file operations) leaves broad potential for abuse. Too fine a separation (a separate tool for each operation) complicates the system and makes model selection harder.

A reasonable approach is to group operations by risk level. Read operations can be in a single tool since they do not change state. Write operations are separated by object: creating files, modifying files, deleting files: three different tools with different permission levels.

Use Role-Based Access Control (RBAC) for tools. Define user roles (viewer, editor, admin) and assign each role a permitted set of tools. An agent operating on behalf of a viewer physically does not have access to modification tools, even if the model attempts to call them.

### Sandboxing for Code Execution

Tools that execute arbitrary code require special isolation. Code may contain infinite loops, excessive memory consumption, or attempts to access system resources.

The typical solution is execution in an isolated container with restrictions: CPU and memory limits, disabled networking, read-only file system, and execution timeout.

A container is created for each execution and destroyed afterward. That isolates calls from each other only as far as the setup allows: containers share the host kernel, so a kernel exploit crosses the boundary, and mounted volumes, network egress, and reused images can carry state or data from one call to the next. Write down the threat model, meaning what untrusted code might try and what it must never reach, and choose the isolation layers from it.

Modern approaches to sandboxing include multiple layers of protection. The first layer: containerization (Docker, containerd) isolates the process from the host system. The second layer: a user-space kernel (gVisor) or a microVM (Firecracker) puts a stronger boundary between the code and the host kernel, at some cost in startup time and compatibility. The third layer: kernel-level restrictions (seccomp, AppArmor) block dangerous system calls.

For interpreted languages (Python, JavaScript), libraries exist that restrict available modules and functions. RestrictedPython, for example, can block imports of modules such as os, subprocess, and socket and restrict access to builtins, and its own documentation says it is not a sandbox. Use such restrictions as a guard against mistakes inside a real isolation boundary, never as the boundary.

It is critically important to set resource limits: maximum execution time (typically 30-60 seconds), maximum memory (256-512 MB for typical tasks), maximum output size (prevents memory bombs via stdout), and prohibition on creating child processes.

### Input Validation

The model may generate incorrect or malicious calls: intentionally (during prompt injection) or accidentally. Tools must defend themselves.

A SQL tool must block modifying queries if only reads are permitted. A file tool must verify that the path does not escape the allowed directory (path traversal attack). An email tool must validate recipient addresses.

Validation occurs at the Executor level before passing to the execution function. Any suspicious call is blocked with a clear error message.

Types of validation by priority: schema validation (JSON Schema conformance: this is the minimum, always performed automatically), semantic validation (values make sense: date not in the future, email is valid, number is in a reasonable range), security validation (no SQL injection, path traversal, or command injection patterns), and business validation (user has the right to this operation, limits are not exceeded).

Special attention should be paid to string parameters used in dangerous contexts. File paths must undergo canonicalization and boundary escape checking. SQL parameters must be used via prepared statements, never through string concatenation. Shell commands should not be constructed from user input without strict validation, or better yet, not at all.

### Audit and Monitoring

All tool calls must be logged: who called, when, with what parameters, and what result was received. This is necessary for debugging, incident analysis, and anomaly detection.

A monitoring system can identify suspicious patterns: too many failed calls, unusual parameters, access to sensitive resources. Upon detecting an anomaly, an alert is sent to the security team.

It is also important to log what the model "saw" in the call result. If the tool returned confidential data, this needs to be known for risk assessment.

Structured logging is critical for effective auditing. Each log entry should contain: timestamp with millisecond precision, user/session ID for attribution, tool name and version (for tracking changes), full input parameters (with sensitive data masking), execution result (success/error), execution latency, and correlation ID for linking to the call chain.

Logs should be immutable (write-only, append-only) to prevent tampering. Use a centralized logging system (ELK stack, Splunk, CloudWatch) for aggregation and analysis. Set up automatic alerts for anomalies: spike in error count, unusual access patterns, attempts to call non-existent tools, and repeated validation errors (a sign of prompt injection attempts).

Conduct regular audit reviews of logs. Look for abuse patterns: path traversal attempts, SQL injection in parameters, unusual temporal patterns (calls during off-hours), and anomalous data volumes. Use machine learning for detecting anomalies in tool usage patterns.

---

## How Frameworks Turn Methods into Tools

Frameworks in every language offer the same shortcut: write an ordinary method or function, mark it as a tool, and let the framework build the definition the model sees. On the JVM, LangChain4j and Spring AI both mark tool methods with a `@Tool` annotation and describe parameters with annotations of their own; Python SDKs use a decorator and read the type hints and the docstring (examples from 2025 and 2026). The mechanism underneath is the same. The framework reads the name, the parameter types, and the descriptions, generates a JSON Schema, and sends it with each request. When the model returns a call, the framework parses the JSON arguments into the declared types, invokes the method, and serializes the return value as the tool result.

The shortcut moves part of the tool's contract into generated code, so check four things before relying on it:

- **The generated schema.** Print it, or snapshot it in a test, and review it as you would hand-written JSON: types, required fields, enums, and descriptions. An upgrade that changes how the framework maps a type changes what the model sees with no change in your code.
- **What happens when the method throws.** Some frameworks return the exception message to the model as the tool result, others end the call with an error, and many let you choose. The message the model receives should say what failed and what it can do next, and it must not carry stack traces or secrets.
- **Where validation and policy run.** Schema validation of the arguments is the minimum. The risk and permission checks belong in front of the handler, in the Executor described above, whether the framework offers a hook for them or your code wraps the method.
- **The loop limit.** A framework that runs the tool-call loop for you caps the number of rounds somewhere. Find the cap and set it to what the task needs.

The same contract can live outside any framework: a method, its JSON Schema, and an executor that validates, authorizes, and runs it. An MCP server packages that contract so any MCP host can use it, which keeps the tools when the framework around them changes (Module 07, AI Frameworks Overview).

---

## Model Context Protocol (MCP): Standardized Tool Interface

MCP became the common standard for agent tool integration. It follows a client-server architecture where an MCP Host (IDE, CLI, custom app) connects through MCP Clients to MCP Servers that expose three primitives: **Tools** (executable functions), **Resources** (readable data), and **Prompts** (reusable templates). Transport runs over stdio (local) or Streamable HTTP (remote).

MCP solves the fragmentation problem: before MCP, every framework defined tools differently. An MCP server built once works with every MCP-compatible host, from coding tools and IDEs to custom agents.

**Security:** Tool descriptions from untrusted MCP servers are a prompt injection vector. Apply trust levels (first-party, verified, unverified) and OAuth 2.1 with PKCE for credential delegation. See Module 14, Agent Security for details.

For the full MCP architecture, server development, client integration, and ecosystem details, see Module 05, MCP Basics.

### MCP Tools vs Native Function Calling

MCP tools and native function calling achieve the same end result (the agent calls an external function), but they differ in portability, discovery, and ecosystem integration. The table below highlights the practical trade-offs that determine which approach to use.

| Aspect | Native Function Calling | MCP Tools |
|--------|------------------------|-----------|
| **Definition** | Per-provider JSON schema | Standardized MCP schema |
| **Discovery** | Static, defined at request time | Dynamic, discovered at runtime |
| **Reusability** | Framework-specific | Cross-framework, cross-host |
| **Ecosystem** | Provider-locked | Open ecosystem of servers |
| **Transport** | In-process | Local (stdio) or remote (HTTP) |

## Tool-Integrated Reasoning (2024-2025)

Some reasoning models make **tool use part of the reasoning process**: they call a tool in the middle of their reasoning and keep reasoning over the result. OpenAI presented o3 and o4-mini (April 2025) as its first reasoning models to use and combine tools within their reasoning, and Claude models gained interleaved thinking between tool calls in May 2025. Earlier reasoning models did not work this way, and DeepSeek's API offered no function calling for DeepSeek-R1 when it launched in January 2025.

### Traditional vs Reasoning-Integrated Tool Use

**Traditional agent loop:** Think, then Select tool, then Execute, then Observe, then Think, then... The model alternates between reasoning and tool use in discrete steps.

**Reasoning-integrated tool use:** The model plans multiple tool calls as part of one extended reasoning chain. It reasons about which tools to call, in what order, and how to combine results, and it reasons again after each result before making the next call.

From April 2025, OpenAI's o3 and o4-mini interleaved tool calls within their chain-of-thought reasoning. The model might: reason about the problem, then call a search tool, then reason about the results, then call a calculator, then reason about the combined information, then produce a final answer: all as a single integrated reasoning trace.

### Implications for Tool Design

**Fewer, more powerful tools:** Reasoning models are better at composing simple tools into complex workflows. Instead of creating a specialized `analyze_sales_data` tool, provide `query_database` and `calculate`: the reasoning model will compose them correctly.

**Better error recovery:** When a tool call fails mid-reasoning, the model can adjust its plan within the same reasoning chain rather than requiring a separate retry loop.

**Reduced need for explicit orchestration:** Traditional agents manage complex multi-tool workflows with an orchestration loop, hand-written like the executor above or taken from a framework such as LangGraph or CrewAI. Reasoning models can often handle the orchestration internally through extended thinking.

### When to Use Reasoning-Integrated vs Traditional Tool Use

**Reasoning-integrated tool use works best when:** the task requires combining information from multiple tools in a single coherent analysis, error recovery needs to happen within the reasoning flow, and the number of tool calls is moderate (5-15 per task).

**Traditional ReAct loops work best when:** the task involves many sequential tool calls with unpredictable branching, external state changes between calls matter (e.g., database writes), or fine-grained observability of each step is required for compliance or debugging.

**Token cost comparison:** A traditional ReAct loop over 10 tool calls makes 10 model requests, each re-reading a growing context. A reasoning model calling tools that the application executes also makes one request per call, because each call ends the model's turn and the result arrives in the next request. The difference is that the API can carry the model's reasoning across those requests, and the thinking bills as output tokens. Only tools the provider runs itself, such as a hosted web search, execute inside a single response. Measure tokens per task for both designs before choosing. For tool-heavy workflows with 20+ calls, the traditional approach with a cheaper model may be more economical.

### Tool Schema Design for Reasoning Models

Reasoning models benefit from **descriptive tool schemas**: detailed parameter descriptions, explicit constraints, and examples of valid inputs. The model uses this information during its reasoning phase to plan tool calls more accurately, reducing failed calls and retries. Invest in schema quality over quantity: fewer well-documented tools outperform many poorly described ones.

## Key Takeaways

1. **Tools transform an LLM into an agent** capable of acting in the real world. Without them, the model is a closed system; with them, it is an active participant in external processes.

2. **The tool description is more important than the code**. The model makes decisions based on the description. Poor description = incorrect usage.

3. **The parameter schema is a contract**. The more precise the schema, the fewer errors during calls. Use types, enums, and default values.

4. **Scaling requires a strategy**. With a large number of tools, semantic search, categorization, or hierarchical selection is needed.

5. **The Executor is a protective layer**. It validates calls, sets timeouts, handles errors, and logs operations.

6. **Security is a priority**. Least privilege, sandboxing for code, input validation, and auditing of all operations.

7. **Error handling must be graceful**. Retries, alternative tools, strategy adaptation: the agent must be able to handle failures.

8. **MCP became the standard for tool integration**. Build tools as MCP servers for cross-framework compatibility. Be aware of security implications: tool descriptions from untrusted servers are an attack vector.

9. **Reasoning models change tool use patterns**. Tool-integrated reasoning enables planning and execution within a single thinking chain, reducing the need for explicit orchestration frameworks.

10. **A framework's generated tool schema is part of your contract**. Snapshot it in a test, and find out what the framework does when a tool throws and how many tool rounds it allows.
