# Semantic Kernel: A Kernel with Plugins

Semantic Kernel is Microsoft's open-source SDK for building model calls into applications, with SDKs for .NET, Python, and Java. Its central design is a kernel: one object that holds the model services and the plugins, so that every function call, whether written in code or chosen by the model, runs through the same place. This lesson studies it as a design case: the problem it addressed, the kernel-with-plugins pattern, the planners it retired, how to evaluate it, and how to leave it. Class names and signatures differ between the three SDKs and change between releases, so the project's documentation is the reference for them.

Its status is history worth knowing before adopting it. Microsoft launched Microsoft Agent Framework on October 1, 2025, saying that most investment would now go to it. A week later it named Agent Framework the successor to Semantic Kernel for building AI agents and committed to critical bug and security fixes for Semantic Kernel for at least a year after Agent Framework's general availability (Microsoft's Agent Framework blog, "Semantic Kernel and Microsoft Agent Framework", October 7, 2025); the AutoGen repository named it AutoGen's successor as well. Agent Framework reached version 1.0 for .NET and Python in April 2026. Plugins and functions, the core abstractions of Semantic Kernel, carried into Agent Framework and remain worth learning; new projects in the Microsoft stack start on Agent Framework.

## The Problem: Prompts and Code in One Application

An application that uses a model mixes two kinds of work. Some steps are language work that a model does: summarize a ticket, classify its sentiment, extract its topics. Others are ordinary code: look up an order, compute a refund, call an internal API. Written ad hoc, the two live apart, with prompts as strings scattered through the code and integrations as services, and nothing lets the model call the code or lets one prompt's output feed the next step in a uniform way. Semantic Kernel's answer was to give both kinds of work one shape and one place to run.

## The Pattern: A Kernel That Holds Services and Plugins

The kernel is configured once, at creation time. It registers the model services, such as a chat model on Azure OpenAI, OpenAI, or a local runtime, and an embedding model, and it receives plugins. A plugin is a named group of functions, and a function comes in two kinds. A semantic function is a prompt template with execution settings and a description, often kept in a file next to its configuration so that the prompt can be edited, versioned, and tested apart from the code. A native function is an ordinary method, annotated with a description of what it does and of each parameter, which is what the model reads when it decides whether to call it.

Because both kinds share one shape, a name, a description, typed parameters, and an invocation, composition is uniform. Code can call functions explicitly in sequence, passing the result of one as an argument to the next. Or the kernel can offer every registered function to the model as a tool, run the one the model picks, and repeat.

The sketch below shows the pattern in plain Python with no framework. A prompt function and a native function present the same interface, the kernel holds them in plugins, and the same registry serves an explicit call from code and the list of tools offered to the model.

```python
from typing import Callable, Protocol

class KernelFunction(Protocol):
    description: str
    def __call__(self, **args: str) -> str: ...

class PromptFunction:
    """A semantic function: a prompt template that the model runs."""
    def __init__(self, template: str, description: str, model: Callable[..., str]) -> None:
        self.template, self.description, self.model = template, description, model

    def __call__(self, **args: str) -> str:
        return self.model(self.template.format(**args))

class NativeFunction:
    """A native function: ordinary code with a description the model reads."""
    def __init__(self, fn: Callable[..., str], description: str) -> None:
        self.fn, self.description = fn, description

    def __call__(self, **args: str) -> str:
        return self.fn(**args)

class Kernel:
    """Holds the plugins; every call, written in code or chosen by the model, goes through it."""
    def __init__(self) -> None:
        self.plugins: dict[str, dict[str, KernelFunction]] = {}

    def add_plugin(self, name: str, functions: dict[str, KernelFunction]) -> None:
        self.plugins[name] = functions

    def invoke(self, plugin: str, function: str, **args: str) -> str:
        return self.plugins[plugin][function](**args)

    def tool_definitions(self) -> list[dict]:
        """What automatic function calling offers the model (a real one adds argument schemas)."""
        return [{"name": f"{p}-{f}", "description": fn.description}
                for p, fns in self.plugins.items() for f, fn in fns.items()]
```

A support plugin with a `summarize` prompt function and an `order_status` native function can then be called from code, `kernel.invoke("support", "summarize", ticket=text)`, or offered to the model, which may call `support-order_status` on its own when a customer asks where a parcel is. The kernel is also the natural place for what every call needs: telemetry, filters that inspect or block a call, and the services the functions use.

## Planners, a Retired Feature

Semantic Kernel's planners were its first answer to multi-step goals: a planner analyzed the user's goal and composed a plan to achieve it from the available functions. The planners were retired in favor of plain function calling, as described at the end of this section, and the ideas behind them still explain how LLM planning relates to classical AI planning.

**Connection to classical AI planning:**

The idea of automatic planning is not new: it dates back to the 1970s. STRIPS (1971) modeled the world as a set of predicates like on(A,B) for blocks, defined operators with preconditions and effects, and performed planning through state-space search. PDDL (1998) standardized the domain description language, separating domain (what is possible) and problem (the specific goal), using planners such as GraphPlan and FastDownward.

Semantic Kernel adapted these ideas for LLMs. Instead of explicitly modeling the world through predicates, the "world" was understood implicitly by the LLM. Operators were functions with textual descriptions, and planning happened through LLM reasoning and prompt engineering. The advantage was the ability to work with natural language goals without formal modeling. The disadvantage was a less formal approach, which made correctness harder to guarantee.

**Types of planners:**

Sequential Planner created the entire plan upfront as a linear sequence of steps, for predictable tasks. Stepwise Planner worked iteratively, deciding at each step what to do next with reflection, for tasks with uncertainty. Handlebars Planner generated a plan as a template, for repeating patterns.

**Why they were retired.** Once models could call functions reliably on their own, a separate planning step added tokens and gave less control. Microsoft announced in July 2024 that it would retire the function-calling stepwise planner in favor of plain function calling, in which the model chooses the next function at each step and the application runs it, and it later removed the Stepwise and Handlebars planners from Semantic Kernel (Microsoft's Semantic Kernel blog, "The future of Planners in Semantic Kernel", July 23, 2024; Semantic Kernel planning documentation). A framework feature that works around a model's weakness lasts only until the models improve, which makes such features a poor foundation for a long-lived design.

## Automatic Function Calling: The Loop That Replaced the Planners

For multi-step goals, the kernel exposes the registered functions to the model as tools and turns on automatic invocation. At each step the model decides which function to call with which arguments, the kernel runs the call and returns the result, and the loop continues until the model answers. A limit on automatic calls keeps a confused model from looping, and the application can restrict which functions a given request may see.

The loop does the planner's old work, evaluating the state, choosing an action, invoking a function, and adjusting, with no separate planning prompt. It spends fewer tokens and gives the application a decision point at every step, where a filter can log the call, check a permission, or ask a person before a function with side effects runs (Module 03, Tool Use covers the checks that belong at that point).

## Memory, Connectors, and Telemetry

Conversation history is an object the application keeps per conversation and passes with each call. Long-term memory is retrieval: documents and facts are embedded into a vector store, and before a question goes to the model, a search finds the relevant entries and the kernel adds them to the prompt, which grounds the answer in the application's own data (Module 06, RAG Basics). The original memory-store abstraction gave way to vector store connectors built on Microsoft.Extensions.VectorData. A documentation page dated October 2024 described the new abstractions as the replacement, the .NET SDK marked its memory store implementations obsolete in April 2025 and removed them the following month, and the Python SDK deprecated its memory abstractions in June 2025 (Semantic Kernel documentation, "Legacy Semantic Kernel Memory Stores"; Semantic Kernel release history).

Connectors are the extension points. An AI connector adapts a model provider, a vector store connector adapts a database, and implementing the connector interface is all a new service needs. The built-in integrations lean toward Microsoft's stack, such as Azure AI Search and Microsoft Graph. On Azure OpenAI the configuration names a deployment, and the deployment selects the model, so the code does not change when the deployment moves to a newer model.

Every function call and model request emits OpenTelemetry traces and metrics, and structured logs can include prompts, responses, and errors. Prompts and responses in logs carry user data, so mask them or keep that log level out of production.

## How to Evaluate It

For a system that already runs on Semantic Kernel, the questions are about time and features. Microsoft's October 2025 commitment covered critical fixes for at least a year after Agent Framework's general availability in April 2026, so plan the migration inside that window and check Microsoft's current support statement before counting on more. A feature that exists only in Agent Framework, such as its multi-agent workflows, is a reason to move sooner. Within Semantic Kernel itself, check the general criteria of Module 07, AI Frameworks Overview: whether functions can be tested against a stub model service, whether traces show each function call with its arguments, and how much of your code calls kernel APIs directly instead of your own interfaces.

## How to Leave It

The pattern travels further than the framework. Microsoft's migration guide keeps the function model: in Python an existing kernel function converts to an Agent Framework tool with one method call, and in C# the same methods are registered as tools again, without the kernel's attributes ("Semantic Kernel to Microsoft Agent Framework Migration Guide", Microsoft Learn, updated August 2026). Agent Framework adds workflows that orchestrate several agents. Plan the move gradually: new agent features on Agent Framework, existing Semantic Kernel integrations left in place until a natural migration point inside the support window.

The same habits lower the cost of leaving in any direction. Keep prompt templates in files the application owns, keep native functions as plain methods that do not depend on kernel types, keep vector data in a store you control, and expose tools as MCP servers that any framework can call (Module 05, MCP Basics).

## Key Takeaways

Semantic Kernel centers an application on a kernel that holds the model services and the plugins. Semantic functions, prompt templates with settings, and native functions, annotated methods, share one shape, so code and the model compose them the same way.

Plain function calling replaced the planners: the model picks the next function and the kernel runs it. The planners were a layer built around a weakness of earlier models, and they disappeared once models closed the gap.

Long-term memory is retrieval through vector store connectors; conversation history is passed with each call.

Microsoft named Agent Framework the successor in October 2025 and promised critical fixes for Semantic Kernel for at least a year after Agent Framework's general availability, which came with version 1.0 in April 2026. Functions carry into Agent Framework as tools, so the plugin model is the part worth keeping.

Keep prompts in files, functions free of kernel types, data in your own store, and tools behind MCP, and a framework change replaces the kernel without rewriting the work it ran.
