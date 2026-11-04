# Spring AI: Portable Model Interfaces and the Advisor Chain

Spring AI is the Spring project for calling language models from Spring applications. It declared its API stable with version 1.0 in May 2025, and its 2.0 release in June 2026 required the next generation of Spring Boot and Spring Framework, so a Spring AI upgrade can mean a platform upgrade. This lesson studies it as a design case for two patterns: model and store interfaces chosen by configuration, and an interceptor chain, which Spring AI calls advisors, wrapped around every model call. Class names and requirements change between releases, so the project's reference documentation and release notes are the source for them.

## The Problem: AI Calls in a Spring Application

Spring teams expect every dependency to behave like the rest of the platform: configured through properties and profiles, created as beans, observed through Micrometer, and tested with Spring's test support. Provider SDKs each bring their own client, configuration, retries, and error types, and cross-cutting work such as conversation memory, retrieval, and request logging has no natural home in them. Spring AI applies the platform's existing answers to that problem, much as Spring Data did for data access and Spring Integration for messaging.

## Portable Interfaces Chosen by Configuration

Spring AI defines one interface per kind of model, for chat, embeddings, and images, and one for vector stores, with an implementation per provider or database. Business logic depends on the interface, and Spring injects the implementation that the configuration selects. Auto-configuration creates the beans conditionally: when a provider's module is on the classpath and its key is configured, that provider's chat model appears. Profiles then choose a provider per environment, for example a local model through Ollama for development, Azure OpenAI in staging, and a direct provider API in production, with no code change between them. Several providers can coexist under qualifiers, and a bean the team defines itself replaces the auto-configured one.

Prompts are typed objects rather than strings: templates with placeholders, kept in resource files and filled from parameters, plus an options object for generation settings. Structured output follows the same portable shape. An output converter can use the provider's native structured-output mode, the arguments of a forced tool call, or format instructions in the prompt followed by parsing, and which one Spring AI uses depends on the provider, the model, and the options set (Module 08, Structured Output Techniques).

Portability covers the call shape and stops short of behavior. A configuration switch to another provider can change the structured-output mechanism, the tool-calling quality, the context limit, and the meaning of the generation options, so rerun the evaluation set after any switch, and keep validation and a retry path for providers without a native schema mode.

## The Advisor Chain: An Interceptor Around Each Call

Advisors are interceptors around the whole chat call, modeled on Spring AOP's around advice and Spring Security's filter chain. Each advisor in the chain receives the request, can change it, passes it to the next advisor, and sees the response on the way back. The last link, added by the framework, calls the model. An advisor can also stop the chain by answering itself without calling the next link.

The sketch below builds the mechanism with plain Java and no framework. A list of advisors becomes a chain of links, the last of which calls the model, and two advisors show the two moves: a budget check that answers without calling the model, and a memory advisor that adds history on the way in and records the exchange on the way out.

```java
import java.util.*;
import java.util.function.Function;

record ChatRequest(String user, List<String> messages) {}
record ChatResponse(String text) {}

interface Chain { ChatResponse next(ChatRequest request); }
interface Advisor { ChatResponse around(ChatRequest request, Chain chain); }

final class AdvisedClient {
    private final List<Advisor> advisors;       // the first sees the request first and the response last
    private final Function<ChatRequest, ChatResponse> model;

    AdvisedClient(List<Advisor> advisors, Function<ChatRequest, ChatResponse> model) {
        this.advisors = List.copyOf(advisors);
        this.model = model;
    }

    ChatResponse call(ChatRequest request) { return link(0).next(request); }

    private Chain link(int i) {
        if (i == advisors.size()) return model::apply;          // the last link calls the model
        return request -> advisors.get(i).around(request, link(i + 1));
    }
}

class Advisors {
    static Advisor budget(Set<String> overLimit) {
        return (request, chain) -> overLimit.contains(request.user())
            ? new ChatResponse("Daily limit reached.")          // answers without calling the model
            : chain.next(request);
    }

    static Advisor memory(Map<String, List<String>> history) {
        return (request, chain) -> {
            List<String> past = history.computeIfAbsent(request.user(), u -> new ArrayList<>());
            List<String> all = new ArrayList<>(past);
            all.addAll(request.messages());
            ChatResponse response = chain.next(new ChatRequest(request.user(), all));
            past.addAll(request.messages());                    // record the exchange on the way back
            past.add(response.text());
            return response;
        };
    }
}
```

With `List.of(Advisors.budget(limits), Advisors.memory(store), logger)`, a user over the limit gets an answer without a model call, and the logger, placed last, records the request as the model will receive it, history included.

Order is the main design decision. In Spring AI, advisors with lower order values run first on the request and last on the response. A memory advisor that runs before a retrieval advisor lets the search use the conversation so far, and a logger near the end of the chain records the final request.

The built-in advisors show the kinds of work that fit this position. Chat memory advisors add conversation history to the prompt. Retrieval advisors add context from a vector store. A logging advisor records requests and responses. SafeGuardAdvisor blocks requests that contain listed sensitive words; it is a word filter, far short of a defense against prompt injection (Module 14, Prompt Injection: Attacks and Defense). Progressive tool disclosure fits the same slot: an advisor can index every registered tool, give the model only a search tool, and add the definitions it finds to later requests.

Some concerns belong outside the chain. Retrying transient provider failures is configured on the model client, so one retry layer sits below the advisors. Where that layer lives changed in Spring AI 2.0: its OpenAI and Anthropic clients moved onto the vendors' own SDKs, which retry under a per-provider max-retries setting, while the shared `spring.ai.retry` properties kept governing the clients built on Spring's HTTP client (Spring AI 2.0.2 source, November 2026). Prompt caching is a provider feature set through the model's options. Retrieval has no counterpart in classic AOP, which is why it needed an interceptor of its own.

## Tools, Retrieval, and MCP

Tools are methods on ordinary components, annotated with a description for the model and descriptions of their parameters. The model sends arguments as JSON, and Spring AI deserializes them and calls the method. Registration is explicit: tools attached to the client builder go with every request, tools passed to one call go only with that call, and defining the class as a bean is not enough on its own. That keeps destructive tools out of requests that should not see them, and a call can also be returned to the application unexecuted when a person or a policy has to approve it.

Retrieval is a pipeline of document readers, transformers, and splitters, an embedding model, and a vector store, joined to the chat call by a retrieval advisor. The vector store interface supports similarity search, hybrid search where the store offers it, and metadata filters.

MCP support runs in both directions. As a client, a Spring AI application connects to MCP servers and their tools become available to the chat client. As a server, a Spring Boot application publishes its annotated tool methods, resources, and prompts as an MCP server over stdio or Streamable HTTP (Module 05, MCP Basics).

## A Metadata Filter Is a Query Language

Spring AI's vulnerability history in 2026 carries a lesson for any RAG system. The project fixed at least four injection flaws in vector store filtering that year, among them CVE-2026-40967 (April), where filter expression converters did not escape keys and values, and CVE-2026-47835 (June, CVSS 8.6), where special characters in metadata filters could force arbitrary queries against Elasticsearch, OpenSearch, and GemFire stores (Spring security advisories). When user input reaches a filter expression, treat it like user input in SQL: validate it against an allowed set of fields and values, and keep the vector store client patched.

## Observability

Model calls report through Micrometer like the rest of a Spring application: request counts, latency, token usage, and errors, exported to whatever backend the application already uses, and spans in the distributed trace for each call. Logging at debug level can include prompts and responses, which helps debugging and puts user data in the logs, so mask it or keep that level out of production.

## How to Evaluate It

Apply the criteria of Module 07, AI Frameworks Overview, with these checks for an interface-and-interceptor framework:

- For the provider and model you deploy, which features work through the portable interfaces: native structured output, tool calling, streaming, and the generation options you rely on.
- The advisor order you configured, read as the order of operations on the request and on the response.
- Where retries happen for each provider client, so that a retry in the vendor SDK, another in your own code, and a third in an HTTP library do not multiply (Module 07, Python Engineering for AI Systems makes the same point for Python).
- The platform coupling: whether the next Spring AI release requires a Spring Boot or Spring Framework upgrade, as 2.0 did.
- The project's security advisories, read for the components you use, especially vector store filtering.

## How to Leave It

Business logic that calls an interface of the application's own, with Spring AI behind it, needs only a new implementation of that interface. Advisors map onto interceptors or middleware in any other client, so keep each one small and its order documented. Prompts kept as resource files move unchanged. The vector index can be the costliest part to move, because a new embedding model means re-embedding the corpus, so record which model built each index. Tools published as MCP servers keep working for any MCP-capable host, whatever framework replaces Spring AI.

## Key Takeaways

Spring AI applies Spring's own answers to model calls: interfaces per kind of model and store, implementations chosen by auto-configuration and profiles, and the platform's metrics, tracing, and testing.

Portability covers the call shape and stops short of behavior. Rerun the evaluation set after a provider switch, because structured output, tool calling, and option semantics change with the provider.

The advisor chain is an interceptor around the whole chat call. Memory, retrieval, logging, and request filtering fit there, and order decides what each one sees; retries belong to the model client, and caching to the provider's options.

A vector store metadata filter is a query language. Validate any user input that reaches a filter expression, as Spring AI's 2026 filter-injection fixes showed.

Keep business logic behind an interface of your own, prompts in files, and tools behind MCP, and leaving the framework means a new implementation behind a contract you already own.
