# LangChain4j: Typed AI Services on the JVM

LangChain4j is an open-source Java library for model calls, tools, memory, and retrieval. Dmytro Liubarskyi started it in early 2023 under the name ai4j, and version 1.0 of its core modules came out in May 2025. Its central idea, the typed AI service, is a pattern worth knowing in any typed language: the application declares an interface, and the framework implements it by calling a model. This lesson studies LangChain4j as a design case: the problem it addressed, the pattern, what the pattern hides, how to evaluate the library, and how to leave it. Class names and signatures change between releases, so the project's documentation is the reference for them.

## The Problem: Model Calls in a Typed Codebase

A Java service works with types: requests, domain objects, enums, and records. A model API works with text and JSON. Code written straight against the API builds a message list, adds a system message, appends the conversation so far, attaches tool definitions, sends the request, runs the tool calls the model returns and sends their results back, parses the final reply, and stores the exchange for the next turn. Each call site repeats part of that work, and the parts a reviewer should read together, the instructions, the memory policy, and the tool set, end up spread over the service layer. Testing such code means faking HTTP responses.

LangChain4j's answer was to let the developer state what a call means and to generate the code that performs it.

## The Pattern: An Interface the Framework Implements

The developer declares an interface. Annotations on a method carry the system instructions and a template for the user message, filled from the method's arguments, and the return type states what comes back: a string, an enum, a record, or a list. At startup the framework creates an implementation of the interface, which LangChain4j builds as a JDK dynamic proxy. On each call the implementation renders the messages, adds the conversation history kept under the call's memory id, attaches the definitions of the tools registered with the service, sends the request, runs the tool calls the model asks for until it answers, and maps the reply onto the return type, generating a JSON Schema when the type is a record or a class.

The sketch below builds the core of the pattern with the Java standard library alone, for a support queue that needs routing. Two annotations of its own carry the instructions and the template, a dynamic proxy implements the interface, and the reply is checked against the enum, so a label outside the contract fails loudly before it reaches the routing code.

```java
import java.lang.annotation.*;
import java.lang.reflect.*;
import java.text.MessageFormat;
import java.util.Locale;

@Retention(RetentionPolicy.RUNTIME) @Target(ElementType.METHOD)
@interface Instructions { String value(); }

@Retention(RetentionPolicy.RUNTIME) @Target(ElementType.METHOD)
@interface Prompt { String value(); }                    // {0}, {1}: the method's arguments

interface ChatModel { String complete(String system, String user); }

enum Queue { BILLING, TECHNICAL, ACCOUNT, OTHER }

interface TicketRouter {                                 // the contract the application sees
    @Instructions("You route support tickets. Answer with one word: BILLING, TECHNICAL, ACCOUNT, or OTHER.")
    @Prompt("Ticket: {0}")
    Queue route(String ticketText);
}

final class TypedServices {
    @SuppressWarnings({"unchecked", "rawtypes"})
    static <T> T create(Class<T> contract, ChatModel model) {
        InvocationHandler handler = (proxy, method, args) -> {
            String system = method.getAnnotation(Instructions.class).value();
            String user = MessageFormat.format(method.getAnnotation(Prompt.class).value(), args);
            // A framework adds memory by session id, tool definitions and the tool-call loop,
            // retrieved context, and a JSON Schema for record return types at this point.
            String reply = model.complete(system, user).strip();
            Class<?> type = method.getReturnType();
            if (type == String.class) return reply;
            if (type.isEnum()) {
                try {
                    return Enum.valueOf((Class<? extends Enum>) type, reply.toUpperCase(Locale.ROOT));
                } catch (IllegalArgumentException e) {        // a label outside the contract
                    throw new IllegalStateException("model returned an unknown label: " + reply);
                }
            }
            throw new UnsupportedOperationException("no mapping for " + type);
        };
        return (T) Proxy.newProxyInstance(contract.getClassLoader(), new Class<?>[] {contract}, handler);
    }
}
```

`TypedServices.create(TicketRouter.class, model).route("I was charged twice")` returns `Queue.BILLING` when the model answers "billing", and throws when it answers "SHIPPING", which is not in the enum. The rest of the application sees only `TicketRouter`, so a test can pass a stub model or implement the interface by hand, and a reviewer reads the instructions next to the contract they serve.

The pattern pays off in three ways. Each call's intent is stated in one place. Callers depend on an interface the application owns, which is dependency inversion applied to a model. And the cross-cutting work, memory, tools, retrieval, and parsing, is configured once per service instead of at every call site.

## Memory, Tools, and Retrieval Behind the Interface

**Memory** answers "what were we just discussing?". A chat memory keeps the messages of one conversation and adds them to each request. A window by message count or by tokens bounds it, and summarizing older turns keeps more of the conversation in fewer tokens. Memory is keyed by an id, usually the user or the session, and stored wherever the application chooses. Long-term memory, "what has this user told us before?", is a different mechanism: retrieval over a store of facts, independent of any one session.

**Tools** are methods on ordinary classes, marked as tools, with descriptions of the method and its parameters. The framework derives each tool's schema, offers the tools with every request, and routes the model's calls to the methods; Module 03, Tool Use covers what to check in such generated definitions. The tool set can also be chosen per request, so a user without the right permission never has a destructive tool offered on their behalf.

**Retrieval** attaches a content retriever to the service: before the model call, the framework searches an embedding store and adds what it finds to the prompt. Adapters cover the common vector stores, and document splitters prepare content for indexing (Module 06, RAG Basics).

**Guardrails** run before and after the model call: an input guardrail can reject or rewrite a request, and an output guardrail can check a reply and ask the model for a corrected one. LangChain4j added both in version 1.1.0 (June 2025), backported from its Quarkus extension, and still marked them experimental in late 2026.

**Decision models** give closed questions a lighter path: a decision model returns typed probabilities instead of generated JSON. A routing or guardrail step that only needs "which category" or "pass or fail" can call one instead of a full AI service. LangChain4j added clients for OpenAI's Decisions API in October 2026. Module 08, Structured Output Techniques covers the category and its calibration caveat.

**Spring Boot** integration turns all of this into configuration: a starter creates the model and store beans from application properties, and an AI service is injected like any other bean.

## What the Pattern Hides

The convenience moves decisions out of sight, and four of them cause most surprises.

- **The request.** The interface shows the instructions and the template, and the model receives more: the history, the retrieved text, and the tool definitions. Log the assembled request in development and review it like any other generated artifact.
- **The tool loop.** It runs inside a single method call. LangChain4j caps the number of model responses that contain tool calls and ends the call with an exception past the cap, so set the cap explicitly to what the task needs. Set timeouts on the tools, and decide what the model should see when a tool throws. Through 2026 LangChain4j's default sent the exception message back to the model as the tool result and let the call continue, and in October 2026 its documentation announced that the default would change, so set the behavior explicitly.
- **The reply that does not fit.** When the model returns something the return type cannot hold, the call fails. Decide whether to retry with the error, fall back, or route the case to a person, and test that path with a stub model that returns a malformed reply.
- **The memory id.** A service built with one shared memory, where it needed a memory per id, mixes every user's conversation into one history, and nothing fails until two users talk at the same time.

## How to Evaluate It

Apply the criteria of Module 07, AI Frameworks Overview, with these checks for a typed-service library:

- Whether you can see the exact request it sends, with the history, retrieved text, and tool definitions.
- Whether a service runs against a stub model, so unit tests need no network.
- Which structured-output mechanism it uses for your provider and model: a native schema mode, a forced tool call, or instructions plus parsing (Module 08, Structured Output Techniques).
- Where memory lives, and whether you can export it.
- How often the API changes. LangChain4j published five minor releases between mid-August and late October 2026, so pin the version and read the release notes before an upgrade.

## How to Leave It

The contract is an interface the application owns, which makes leaving cheaper than with most frameworks: a replacement implements the same interface by hand or with another library, and callers do not change. Four habits keep it that way. Keep framework types out of the interface signatures, so that only the implementation depends on the library. Keep prompts in resource files the application owns, with the annotations pointing at them. Keep memory in a store you control. Expose tools as plain classes, or as MCP servers that any framework can call (Module 05, MCP Basics).

## How LangChain4j Changed, 2023 to 2026

LangChain4j began in early 2023 as a project called ai4j and took its current name with release 0.4.0 in June 2023. Version 1.0.0 came out on May 14, 2025, for the core modules only, with the other integrations still in beta, and around it the main chat interface was renamed from ChatLanguageModel to ChatModel, a change every application had to follow. Input and output guardrails arrived in 1.1.0 in June 2025, and the setting that caps tool calling was renamed in 1.15.0 in May 2026. Between mid-August and late October 2026 the project published five minor releases, 1.19 through 1.23: an MCP client for the protocol's July 2026 revision, non-blocking AI services, reworked handling of tool errors, and decision models, with clients for OpenAI's Decisions API in 1.22.0 on October 8 (LangChain4j release notes on GitHub).

Each of these changes touched the implementation side of the pattern. An application whose callers depend only on its own interfaces absorbs them in the module that builds the services.

## Key Takeaways

A typed AI service is an interface the framework implements by calling a model: annotations carry the instructions and the template, and the return type states what comes back.

The pattern keeps each call's intent in one place, gives callers an interface the application owns, and configures memory, tools, retrieval, and parsing once per service.

It hides the assembled request, the tool loop, the handling of a reply that does not fit, and the memory id. Log the request, bound the loop, test the failure path with a stub model, and keep one memory per user.

With framework types kept out of the interface and prompts, memory, and tools kept where the application owns them, leaving costs a new implementation behind an unchanged interface.

The library releases often, as its 2026 history shows, so pin the version and read the release notes before every upgrade.
