# Tool Use

A tool is a capability an agent reaches through a structured call. The model emits a tool name and arguments that match a schema it was given, and the application validates the call, runs it, and returns the result as the model's next input. The model never executes anything itself, and that split is what makes tools safe to offer, since every effect passes through code the team controls.

Three decisions follow, and this lesson takes them in order: how each tool is defined, how the model chooses among the tools it sees, and how the executor runs a call and handles its failure. The baseline is a few tools with flat, precise schemas, descriptions that say when to use each and when not to, and an executor that validates arguments, enforces a timeout, and logs every call. Larger toolsets, forced calls, and parallel execution each add a failure mode the baseline does not have. Permissions, sandboxing, and audit belong to Module 14, Agent Security and Module 14, Tool Policy and Information-Flow Enforcement.

## The Function Calling Concept

Function calling, also called tool use, lets a model answer with a structured call instead of text. Asked for the weather in Kyiv, a model without tools can only say it has no current data. With a `get_weather` tool in its context, it returns a call with `city: "Kyiv"`, the application runs the function, and the model writes its answer from the result. The call is a translation in both directions: an ambiguous request becomes a specific operation with specific parameters, and a structured result becomes an answer in the context of the question.

Models learned this in stages. Early systems described the tools in the prompt and hoped the model would follow the format, with frequent JSON errors. Supervised fine-tuning on examples of correct calls, with special tokens marking calls and results, made the format reliable, and reinforcement learning then tuned when to call a tool and how to fill its parameters. A model learns four things: whether a tool is needed at all, the call format, the parameters taken from the request, and how to use the result.

Two design consequences follow from that training. Models saw mostly flat schemas such as `get_weather(city: string)` or `search(query: string, limit: int)`, so flat schemas work best, and nested structures, callbacks, and binary data need fuller descriptions and examples. And function calling is a form of instruction following, so a model that follows instructions well, as measured by benchmarks such as IFEval, usually calls tools well.

Structured outputs remove format errors. Under constrained decoding the model can choose at each step only tokens that keep the output valid against the schema, so a call in strict mode always parses and carries every required field with its declared type. OpenAI introduced the mode for tool calls in August 2024. The guarantee covers structure and nothing else. A valid object can still carry a wrong date, an invented identifier, or a misread amount, so the executor validates values as before, and strict schemas come with limits such as every field required or nullable and no additional properties (Module 08, Structured Output Techniques).

## Anatomy of a Tool

A tool has four parts that work only together: a name, a description, a parameter schema, and an execution function.

The name is short, specific, in snake_case, and unique within the toolset: `web_search`, `send_email`, `query_database`, with prefixes such as `db_` and `file_` when several tools share a domain. A name like `do_task` says nothing, and near-duplicates like `search`, `search_web`, and `web_search` blur the choice.

The description is an instruction to the model and the main channel through which a team tells it what a tool is for. Its first sentence says what the tool does. Then it says when to use the tool, with two or three typical cases, and when not to, which often matters more: a search tool is for current news and fresh prices, and not for historical facts or definitions the model already knows. It states the input and output formats and uses the words users use, "weather" rather than "meteorological conditions", since selection works on semantic similarity to the request. Concrete examples work better than abstract rules, and "never modifies data" registers better than "read-only data". Anthropic's tool-use documentation of 2025 and 2026 asked for at least three to four sentences per description, more for a complex tool, including what each parameter means. Treat that as a floor and test the length against selection accuracy.

The parameter schema is a contract in two directions. It tells the model what to supply, and it is the basis of validation on the execution side, so a precise schema saves the tokens and time of failed calls. Each parameter has an exact type, a description with an example ("city name in English, such as Kyiv or London"), whether it is required, a default where one applies, and constraints: an enum for a fixed set of values, such as `unit` limited to celsius or fahrenheit, which rules out typos, a minimum and maximum for numbers, and a pattern for strings.

The execution function does the work on validated arguments. It is as deterministic as the operation allows, so identical inputs give identical results and behavior can be debugged. It catches expected errors and returns a message the model can act on, sets a timeout on anything that waits for an external system, and logs every call with sensitive values masked.

## Kinds of Tools: Reads, Writes, and Computation

Retrieval tools read: web search, database queries, file reads, API lookups. They change nothing in the world, which makes them the safest kind, with one exception that cannot be undone: a read can leak data, and a tool that fetches a URL can carry data out to whoever controls that URL (Module 14, Prompt Injection). Their design questions are the size of what they return, since an oversized result overflows the context, structured formats over free text, caching of repeated requests, and rate limits that protect the source.

Action tools write: they send mail, create files, publish posts, and move money, and an erroneous call can be irreversible. A gradient of criticality decides what needs a person's confirmation. Reading a file runs automatically, creating one may need confirmation by policy, deleting one always does, and a financial transaction needs confirmation and further authorization (Module 14, Agent Security sets out the criteria for approval). Idempotency matters most here. An idempotent operation, such as writing a file with overwrite, has the same effect however many times it runs, while appending a line does not, and the difference decides what a retry may do.

Computation tools do what models do badly, exact arithmetic and statistics: the model states the problem and code computes it. A calculator for expressions is safe and covers most needs. Running arbitrary code is the most flexible and the most dangerous, and it needs a real isolation boundary with limits on time, memory, and output (Module 14, Agent Security covers the options). Restricting the modules an interpreter may import guards against mistakes inside that boundary, and RestrictedPython's own documentation says it is not a sandbox.

## Tool Selection Strategies

The model chooses a tool by matching the request against the descriptions in its context, and several factors bias the choice. Tools first and last in the list are reportedly chosen more often, semantic similarity between the request and a description matters most, tools used recently in a long session are favored, and similar names blur the choice. These effects come from practice, so measure them on the team's own requests before designing around them.

Three errors recur. Tool confusion picks the wrong one of two similar tools, and the fix is descriptions that say when to use each instead of the other. Capability overestimation calls a tool with parameters it does not support, and the fix is listing the limits. No-tool bias answers from the model's own knowledge with stale information, and the fix is an explicit trigger such as "use this tool for current prices".

Scale makes each of these worse, since thirty or three hundred tools overflow the context and dilute the choice. Semantic tool search embeds each description and shows the model only the tools closest to the request. A hierarchy lets the model pick a category first, such as data, communication, or computation, and then a tool within it, which also lets permissions apply to a whole category. Adaptive selection remembers which tool combinations solved a class of task, and since a run can finish without errors and still be wrong, a random sample of the runs counted as successes is checked before the system learns from them. Tools also arrive as installed bundles. The Agent Plugins format announced in August 2026 packaged instructions, skill files, and MCP server declarations as one versioned plugin, so the unit that inflates the toolset, and the one to audit, is the package (Module 05, MCP Components).

Forcing a call through a `tool_choice` setting makes a step deterministic and is less portable than it looks. On Claude Opus 5.5 forced tool use returned an error and thinking could no longer be disabled (October 2026), so code that pinned a tool on an earlier model broke on upgrade before any prompt changed. Make the tool the only reasonable choice through its description, validate the response shape in the executor, check forced-tool behavior on every model upgrade, and use a structured-output mode for a step that must return a typed result with no reasoning around it.

Reasoning models change how calls are planned. OpenAI presented o3 and o4-mini (April 2025) as its first reasoning models to call and combine tools within their reasoning, and Claude models gained thinking interleaved between tool calls in May 2025. Such a model reasons over each result before its next call, recovers from a failed call within the same chain, and composes simple tools well, so `query_database` and `calculate` can replace a special-purpose `analyze_sales_data`, and descriptive schemas pay off most because the model plans calls from them. Each call the application executes still ends the model's turn and costs a request, with the thinking billed as output tokens. Only tools the provider runs itself, such as a hosted web search, execute inside one response, so measure tokens per task for both designs, and expect a chain of 20 or more calls to be cheaper on a traditional loop with a smaller model.

## Parallel Tool Calls

Most model APIs let the model return several tool calls in one response, which shortens a task when the calls are independent. Four kinds of dependency decide whether they are. A data dependency, as in `search_user(email)` before `get_orders(user_id)`, needs the first result. A temporal dependency, as in `create_file` before `write_to_file`, needs an order. A resource dependency, as in two `update_config` calls on one key, risks a race. Calls with no dependency, such as the weather in Kyiv and a stock price, can run at once. Models are trained to split independent requests into parallel calls and to chain dependent ones, and the executor enforces the rest: parallel reads that do not overlap, sequential writes to one resource, sequential execution whenever the dependency is unclear, and as much parallelism as possible for slow web calls.

## Execution and Error Handling

The executor sits between the model and the tools and makes each call safe and predictable. It checks that the tool exists, validates the arguments against the schema, decides whether the caller may make this call, sets a timeout, catches exceptions and turns them into messages, limits call rates, and records latency, outcome, error type, and result size for every call. A circuit breaker disables a tool that keeps failing for a while, so that its failures do not cascade.

Validation goes beyond the schema. Schema validation is the minimum and always runs. Semantic validation checks that values make sense: a valid email address, a number in range, a date on the right side of today. Security validation catches injection: file paths are canonicalized and checked against the allowed directory, SQL runs through prepared statements and never through string concatenation, and shell commands are not built from model output at all. Business validation checks that the user may perform this operation within the limits.

The executor is where policy belongs, because it is the last component that sees a call before the side effect happens. Tools are classified by risk, from read-only through write to critical, where critical covers merges, deployments, payments, and deletions, and the policy attaches to the class (Module 14, Tool Policy and Information-Flow Enforcement). A check written into the tool's own code, or stated in the system prompt, can be bypassed by a model error or a compromised client-side skill, while a check in front of the handler cannot, because nothing has run yet. For the same reason an approval prompt that the model shows the user is no control, since the model is the thing being constrained. The executor also carries identity into the call: the person who started the run, the session, the agent or sub-agent, and the delegation chain, recorded with the policy decision. Module 14, Agent Security covers why per-run identity beats a shared service account, and the short version is speed: an agent can repeat a mistaken call thousands of times inside the window a person would need to notice one.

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

Failures are handled at three levels. Retries with exponential backoff and jitter, immediately and then after 1, 2, and 4 seconds, resolve most temporary failures of reads and idempotent writes. A write that timed out is an unknown outcome, as in the sketch's timeout branch, so its state is looked up before any retry, or it is sent with an idempotency key that the service deduplicates (Module 03, Durable Execution and Side Effects covers how a resumed run settles it). The second level is an alternative tool, such as another search API, chosen by the executor from a configured list in order of preference instead of by the model. The third is a change of strategy by the model, which needs an informative error: "the search tool is temporarily unavailable; answer from what you know or suggest trying again later" gives the model something to decide with, where "tool unavailable" does not.

Results are shaped before the model sees them. An oversized result is cut with its structure kept: the top level of a JSON object in full with nested objects truncated, the headers and representative rows of a table, the first three to five search results with a count of the rest, and the beginning and end of a long text with a marker for the omitted middle. Tables read better as Markdown than as CSV, HTML loses its tags and keeps its structure, and every result carries its original size, how much was cut, when it was retrieved, and where it came from.

## How Frameworks Turn Methods into Tools

Frameworks in every language offer the same shortcut: write an ordinary method or function, mark it as a tool, and let the framework build the definition the model sees. On the JVM, LangChain4j and Spring AI both mark tool methods with a `@Tool` annotation and describe parameters with annotations of their own; Python SDKs use a decorator and read the type hints and the docstring (examples from 2025 and 2026). The mechanism underneath is the same. The framework reads the name, the parameter types, and the descriptions, generates a JSON Schema, and sends it with each request. When the model returns a call, the framework parses the JSON arguments into the declared types, invokes the method, and serializes the return value as the tool result.

The shortcut moves part of the tool's contract into generated code, so check four things before relying on it:

- **The generated schema.** Print it, or snapshot it in a test, and review it as you would hand-written JSON: types, required fields, enums, and descriptions. An upgrade that changes how the framework maps a type changes what the model sees with no change in your code.
- **What happens when the method throws.** Some frameworks return the exception message to the model as the tool result, others end the call with an error, and many let you choose. The message the model receives should say what failed and what it can do next, and it must not carry stack traces or secrets.
- **Where validation and policy run.** Schema validation of the arguments is the minimum. The risk and permission checks belong in front of the handler, in the Executor described above, whether the framework offers a hook for them or your code wraps the method.
- **The loop limit.** A framework that runs the tool-call loop for you caps the number of rounds somewhere. Find the cap and set it to what the task needs.

The same contract can live outside any framework: a method, its JSON Schema, and an executor that validates, authorizes, and runs it. An MCP server packages that contract so any MCP host can use it, which keeps the tools when the framework around them changes (Module 07, AI Frameworks Overview).

## MCP: A Standard Tool Interface

MCP became the common standard for agent tool integration. A host, such as an IDE, a CLI, or a custom application, connects through MCP clients to MCP servers that expose three primitives: tools, which are executable functions; resources, which are readable data; and prompts, which are reusable templates. Transport runs over stdio locally or Streamable HTTP remotely. A server built once works with every compatible host, which ended the fragmentation in which every framework defined tools its own way.

| Aspect | Native function calling | MCP tools |
|---|---|---|
| Definition | A provider's JSON schema | The MCP schema |
| Discovery | Static, set at request time | Dynamic, at run time |
| Reuse | Within one framework | Across frameworks and hosts |
| Transport | In process | Local (stdio) or remote (HTTP) |

Native function calling suits a few tools specific to one application, and MCP suits tools that several applications reuse. Tool descriptions from an MCP server the team does not control are an injection vector, so servers get trust levels (first-party, verified, unverified), and credentials reach them through OAuth 2.1 with PKCE (Module 14, Agent Security). Module 05, MCP Basics covers the protocol.

## Worked Example: A Tool the Model Keeps Confusing

The example is illustrative. An order-support agent has 14 tools, among them `cancel_order(order_id)` and `refund_order(order_id, amount, reason)`. Their descriptions read "Cancels or refunds an order" and "Refunds an order", and in the support logs the agent sometimes refunds an order that the customer only wanted to stop.

The team labels 50 logged requests with the tool a person would have chosen and replays them against the current descriptions: 41 of 50 are right, and 7 of the 9 errors are refunds chosen for cancellation requests. The descriptions are rewritten to separate the cases. `cancel_order` stops an order that has not shipped, with no money movement, and is not for orders already delivered. `refund_order` returns money for an order that has shipped or been delivered, needs an amount no larger than the amount paid and a reason from a fixed list, and is never the first step for an order that has not shipped. The `reason` parameter becomes an enum, and the executor checks `amount` against the amount paid.

On a replay of the same 50 requests, 48 are right. Since that set was used to write the fix, the team labels 50 fresh requests, and 47 are right, which is the figure it reports. `refund_order` is also classed as critical, so a refund above the approval threshold waits for a person whatever the model chooses, and a timed-out refund is looked up by its idempotency key before any retry.

The contrasting case is a confusion between two read-only tools, such as `order_status` and `shipment_tracking`. A wrong choice there costs one extra call and is corrected at the next step, so a description fix is worth making, and a labeled replay set is more measurement than the error deserves.

## Design Exercise: Tools for a Calendar Assistant

Design the tools for an assistant that manages one person's calendar: finding free time, creating events, moving them, and cancelling them. For each tool, write the name, the description with when to use it and when not to, the parameter schema with types, enums, and constraints, the risk class, and what the executor returns on a timeout. Then write ten requests a person would route to each tool, and the selection accuracy you would accept before release.

A reviewer can tell the design works when no two descriptions could fit the same request, when time parameters carry a time zone and a format the executor validates, when moving or cancelling an event with other attendees is classed above creating a private one, and when a timed-out create is looked up before it is retried, so the calendar gets no duplicate. The contrasting case is a single `calendar_api(method, path, body)` tool that passes requests through to the provider. It is quick to build, and it gives the model no description to choose by, the executor no schema to validate, and the policy no risk class to act on.

## Key Takeaways

1. **The model proposes a call and the application runs it.** Every effect passes through an executor the team controls.
2. **A tool is a name, a description, a schema, and a function.** The description says when to use the tool and when not to, and the schema is a contract that validation enforces.
3. **Flat, precise schemas work best.** Models were trained mostly on them, and enums, ranges, and patterns prevent bad arguments.
4. **Structured outputs guarantee the shape and nothing else.** A valid object can carry a wrong value, so the executor still validates values.
5. **Selection degrades as the toolset grows.** Separate similar tools in their descriptions, filter by semantic search or categories, audit plugins as packages, and test descriptions against labeled requests.
6. **Do not depend on forced tool calls across models.** Validate the shape in the executor and recheck forced-call behavior on each upgrade.
7. **Policy runs in front of the handler.** Classify tools by risk, check the caller and the class before anything runs, and record the decision with the identity of the run.
8. **A timed-out write is an unknown outcome.** Look it up, or deduplicate it by idempotency key, before any retry, and retry reads with backoff.
9. **Errors and results are written for the model.** An error says what failed and what to try next, and a large result is cut with its structure and size kept.
10. **Check what a framework generates.** Snapshot the schema it builds, learn what it does when a tool throws, and find its loop limit.
