# Model Context Protocol (MCP) Basics

## A New Standard for AI Interaction

Every application, service, and database uses its own API. Integrating an AI assistant with a calendar requires one integration code, email requires another, and the file system requires a third. Developers create unique adapters for each tool.

Model Context Protocol (MCP) is an open protocol that defines one way for AI applications to connect to external systems. Anthropic released it in November 2024 and in December 2025 donated it to the Agentic AI Foundation (AAIF), a fund under the Linux Foundation, so no single vendor controls the specification. Instead of NxM integrations (N applications x M services), only N + M implementations are needed (N clients + M servers).

Adoption followed quickly. Within months of the release the major model providers, IDEs, and agent frameworks supported MCP, so a server written once reached most clients. The section "Why MCP Spread" below draws the lessons.

**Pin the specification revision and the SDK version.** MCP is revised in dated releases, and a revision can remove features a server relies on. When the 2026-07-28 revision was published, the Python SDK's v2 line renamed FastMCP to `MCPServer` and dropped the handshake and session pinning, which made migrating a project of its own. Record the revision your system implements, pin the dependency, and upgrade deliberately.

## The Problem MCP Solves

To appreciate the significance of MCP, it is important to understand the problem that existed before it.

### Integration Chaos

A modern AI assistant must be capable of many things: searching the internet, working with files, querying databases, managing calendars, sending emails, and interacting with APIs of services. Each of these capabilities requires an integration.

The traditional approach, function calling or tool use, only partially solves this problem. Yes, the model can call functions. But each function is implemented individually. A Slack integration looks different from a Discord integration. Working with PostgreSQL differs from working with MongoDB. Every new tool requires new code.

This creates scaling problems. If you have ten AI applications and fifty tools, you potentially need five hundred integrations. Each one must be written, tested, documented, and maintained.

### Duplicated Effort

Even worse, different teams solve the same problems in parallel. One team writes a Claude integration with GitHub. Another team writes the same integration for GPT. A third does it for Gemini. The code is nearly identical, but it gets written three times because there is no common standard.

The open-source community suffers from fragmentation. Dozens of libraries do roughly the same thing but in slightly different ways. Developers must choose between them, learn the specifics of each, and switch when changing tools.

### Security and Control

Without a standard, it is difficult to ensure uniform security. Each integration implements authentication and authorization differently. Auditing becomes a nightmare. Each adapter must be reviewed separately. A vulnerability in one integration does not imply a vulnerability in others, which seems positive, but it also means that fixing one vulnerability does not fix similar ones elsewhere.

## What MCP Is

Model Context Protocol is an open standard that defines how AI applications (clients) interact with external data sources and tools (servers).

### The USB Analogy

A useful analogy is USB. Before USB, every device required its own unique connector and driver. A printer used one cable, a scanner another, a camera a third. USB unified the physical interface and the communication protocol. Now any USB device works with any USB port.

MCP does the same for AI. Any MCP client can work with any MCP server. By writing a GitHub integration once as an MCP server, you automatically gain compatibility with all MCP clients: Claude Desktop, VS Code with AI extensions, and any custom applications that support the protocol.

### Relationship with Language Server Protocol (LSP)

It is interesting to compare MCP with another successful standardization protocol: LSP (Language Server Protocol) from Microsoft. Both systems solve a similar MxN integration problem by introducing a middleware layer that decouples clients from providers. The architectural parallels are striking, though the domains differ: LSP targets language tooling while MCP targets AI-service integration. The following table highlights the key structural similarities and differences.

| Aspect | LSP | MCP |
|--------|-----|-----|
| **Problem** | Each IDE x each language | Each AI client x each service |
| **Solution** | Language Server as middleware | MCP Server as middleware |
| **Transport** | JSON-RPC over stdio/TCP | JSON-RPC over stdio/Streamable HTTP |
| **Initialization** | Capability negotiation | Capability negotiation |
| **Dynamics** | Workspace events, file changes | Resource subscriptions |

**Principles borrowed from LSP:**
- Client/server separation with clearly defined roles
- Explicit capability negotiation
- Support for multiple transports
- Notifications for push updates

**Differences between MCP and LSP:**
- MCP is oriented toward AI interaction (tools, resources, prompts)
- LSP focuses on language semantics (completions, diagnostics, symbols)
- MCP had Sampling, a callback from the server to the client's model, until the 2026-07-28 revision deprecated it
- LSP dates from 2016 and MCP from November 2024

### Protocol Design Principles

MCP's designers followed five principles that shaped the protocol's architecture:

**Loose Coupling Principle.** The client and server know about each other only through the abstract protocol interface. The server does not know which model runs on the client side. The client does not know the server's implementation details. This allows either side to be replaced without affecting the other.

**Explicit Declaration Principle.** All capabilities are declared explicitly through capabilities, tools, resources, and prompts. There are no hidden functions or implicit agreements. This ensures predictability and simplifies debugging.

**Safe Failure Principle.** The protocol is designed so that failures are explicit and recoverable. If a client does not understand a capability, it ignores it. If a server does not support a method, it returns an error. The system degrades gracefully.

**Extensibility Principle.** The protocol supports experimental capabilities and custom extensions. New features can be added without breaking compatibility with existing implementations.

**Symmetry Principle Where Appropriate.** Although MCP follows the client-server model, some aspects are symmetric: both sides can send notifications. Sampling used to reverse the roles outright, letting the server initiate a call back into the client. The 2026-07-28 specification deprecated Sampling and replaced server-initiated requests with MRTR, where the server asks for what it needs in its result and the client retries. The symmetry is now in the message shapes rather than in who may call whom.

These principles reflect lessons learned from other protocols: LSP, gRPC, GraphQL. MCP does not reinvent the wheel but applies proven patterns to a new challenge, integrating AI with the external world.

### Core Concepts

MCP is built around four concepts.

**Client**: the AI application that needs access to external data and functions. Typical clients include chat interfaces (Claude Desktop), IDEs with AI capabilities (Cursor), and autonomous agents.

**Server**: the service that provides data and functionality. A server can expose access to the file system, a database, an API, or any other resource. A single server typically focuses on one domain: there are servers for GitHub, for Slack, for PostgreSQL.

**Host**: the application in which the client runs. The host manages the client's lifecycle and can define security policies. For example, Claude Desktop is the host for an MCP client.

**Transport**: the mechanism for transmitting messages between client and server. MCP defines two standard transports: stdio (standard input/output, for local servers) and Streamable HTTP (for remote servers). The earlier SSE-based HTTP transport was deprecated in March 2025 in favor of Streamable HTTP. The reason: SSE is unidirectional (server to client only), so the old transport needed a separate HTTP endpoint for client-to-server messages. Streamable HTTP carries both directions over a single HTTP endpoint, which simplifies deployment. It originally carried server-initiated requests such as Sampling and Elicitation. Since the 2026-07-28 specification those travel as MRTR results on ordinary responses.

**A STDIO server definition is a command line.** In April 2026 OX Security showed that the official SDKs execute whatever command a STDIO configuration names, so any product that lets user input reach that configuration turns into a remote-code-execution path. It counted more than 7,000 publicly reachable servers and extrapolated to as many as 200,000 vulnerable instances. The CVEs went to downstream products, LiteLLM and Windsurf among them, and Anthropic declined to change the protocol, calling the behavior expected. The specification's own position is that the stdio transport is not inherently vulnerable. Treat MCP configuration as code: never build it from user input, review it like a script, and sandbox servers you did not write. A separate flaw a few weeks earlier showed the other common failure. nginx-ui exposed an MCP endpoint without the authentication check its sibling endpoint had, and an empty IP allowlist admitted everyone by default (CVE-2026-33032, CVSS 9.8). See Module 14, Agent Security for MCP security in depth.

## MCP Architecture

MCP architecture is designed with flexibility and extensibility in mind. It follows the separation of concerns principle: each component does one thing well.

### Three-Tier Model

At the top level are AI applications: chatbots, agents, IDE assistants. They formulate natural language requests and interpret results.

The middle level consists of MCP clients. They translate high-level requests into specific protocol calls, manage connections to servers, and handle security and caching.

The bottom level consists of MCP servers. They interact directly with external systems: reading files, executing SQL queries, and calling APIs.

### Message Protocol

MCP uses JSON-RPC 2.0 for message exchange. This is a mature, well-understood protocol with clear semantics for requests, responses, and notifications.

Each message has a standard structure. A request contains a method (what to do), parameters (with what data), and an identifier (for matching with the response). A response contains either a result or an error. Notifications are one-way messages that do not require a response.

This structure ensures reliability: it is always clear what was requested and what was received in response. Errors are handled explicitly rather than silently ignored.

### Capability Negotiation

Until the 2026-07-28 specification, connecting meant a three-phase handshake: the client sent `initialize` with its protocol version and capabilities, the server answered with its own, and the client confirmed with an `initialized` notification. That handshake is gone.

Capabilities now travel inline. Every request carries the protocol version and the client's capabilities in its `_meta` field, and every result carries the server's identity in the same place. A server must also implement `server/discover`, which a client may call once for up-front version selection, though it is not required to.

Negotiation still works on the intersection principle: a feature is active only if both sides support it, and unknown capabilities are ignored so that older clients and newer servers keep working. What changed is where the agreement lives. It used to be connection state held by both parties. It is now a property of each individual message, which is precisely what allows any request to reach any server instance.

## Benefits of MCP

Adopting a standardized protocol brings benefits.

### Universality and Reusability

An MCP server, once written, works with all MCP clients. A Jira integration implemented as an MCP server is automatically available in Claude, in Cursor, and in any other MCP-compatible application. There is no need to write three different plugins for three different tools.

This radically reduces the total cost for the ecosystem. Instead of NxM integrations (N applications x M services), only N + M implementations are needed (N clients + M servers). At large scale, the savings are enormous.

### Standardized Security

MCP defines one authorization framework, based on OAuth 2.1, for servers on HTTP transports, so remote servers that implement it can be audited against a single pattern. Authorization is optional in the specification, and a stdio server takes its credentials from the environment instead. A fix in an official SDK protects only the servers and clients that upgrade to it, and a flaw in how products use the protocol is fixed one product at a time: after OX Security's April 2026 STDIO findings, the CVEs and the fixes went to downstream products while the SDK behavior stayed.

A host can apply one policy to every connected server, such as asking the user to confirm any tool call outside an allowlist. The policy covers only the calls that pass through the host. A stdio server runs with the user's privileges, so keeping it from writing to the file system takes a sandbox.

### Ecosystem and Community

The standard creates a foundation for an ecosystem. Catalogs of MCP servers emerge, along with tools for developing and testing them and ready-made solutions for common tasks. Developers can focus on unique business logic while using ready-made components for standard functions.

The openness of the standard encourages community contributions. Anyone can create an MCP server for a needed service and share it with the world.

## MCP in the Context of Agentic Systems

MCP is particularly important for AI agents. Agents by definition must interact with the external world, reading data, executing actions, and verifying results. MCP provides a standard way to do so.

### Data Access

An agent often needs information that is not in its training data: current news, the contents of specific documents, database states. MCP server resources provide this data in a unified format.

The agent queries the MCP client for a list of available resources, selects the ones it needs, and reads their contents. All through a standard protocol, regardless of where the data physically originates: a file, a database, or an external API.

### Action Execution

An agent must be able to read and act: creating files, sending messages, placing orders. MCP server tools provide these capabilities.

Each tool is described by a schema: what parameters it accepts, what it returns, and what errors are possible. The agent can analyze available tools, select the appropriate ones for the task, and call them with the correct parameters.

### Coordinating Multiple Sources

A real-world task often requires data from multiple sources and actions across multiple systems. You might need to read a task from Jira, find related code in GitHub, analyze logs in Elasticsearch, and create a pull request.

MCP allows connecting multiple servers simultaneously. The agent sees a combined set of resources and tools from all servers and can combine them to solve complex tasks.

## MCP Apps: Interactive Results

In January 2026 MCP Apps became the first official MCP extension. A tool can point to an HTML resource with a `ui://` address, which the host renders in a sandboxed frame inline in the conversation: forms, charts, filtered tables, maps, approval buttons. The app and the host talk JSON-RPC over the browser's message channel.

This blurs the line between a tool call and an application. An MCP server for a database is no longer limited to returning query results as text. It can return an interactive table with sorting, filtering, and pagination. A monitoring MCP server can return a live chart. A workflow MCP server can return an approval form with Accept/Reject buttons.

A server can then ship its own interface along with its data, and a host gains interactive results without custom frontend work for each integration. The sandbox is not optional: the HTML comes from the server, so the host has to treat it as untrusted content. An approval form drawn by a server is untrusted for the same reason, since the server decides what the form says, so the host describes the action a person approves from the call it will execute (Module 09, Agent Task Interfaces).

## MCP Server Cards and Discovery

As the number of MCP servers grew, finding the right one for a task became a problem of its own. **MCP Server Cards**, an official extension, describe a server in a structured document: the tools it provides, the resources it exposes, and the authentication it requires, readable by a browser, crawler, or registry without opening a session. The final design places the card under the server's own address (`<server-url>/server-card`), and domain-wide discovery goes through a catalog at `/.well-known/ai-catalog.json`.

This is analogous to OpenAPI documents for REST APIs: a machine-readable description of capabilities that enables automated discovery and cataloging. The official **MCP Registry**, launched in preview in September 2025, holds metadata about public servers and lets organizations run private sub-registries. It hosts metadata only and leaves security scanning and curation to the package registries and downstream aggregators, so a listing is not a security review.

## MCP Tasks: Long-Running Operations

**MCP Tasks** provide support for long-running asynchronous operations, needed wherever a tool call takes minutes or hours rather than milliseconds. As of the 2026-07-28 specification, Tasks live in the official `io.modelcontextprotocol/tasks` extension rather than in the core protocol, so a simple synchronous server stays lightweight and does not implement them at all.

A task moves through a small set of statuses: `working`, then `input_required` when it needs something from the client, and finally `completed`, `failed`, or `cancelled`. The client polls with `tasks/get` rather than blocking on a `tasks/result` call, sends input back through `tasks/update`, and cancels with `tasks/cancel`. Servers may hand back a task handle unsolicited, without the client opting in per request. There is no `tasks/list`: enumeration was removed, so a client tracks the handles it holds.

**Why this matters for agents:** Without Tasks, an agent calling a long-running tool (generating a report, running a CI pipeline, processing a large document set) must either block (wasting context window time) or implement custom polling logic. Tasks make this a protocol-level concern, the agent issues a tool call, receives a task ID, and can continue other work while monitoring progress asynchronously.

## MCP 2026-07-28: the stateless specification

The 2026-07-28 revision, published on **July 28, 2026** to replace 2025-11-25, was the largest since MCP launched. This section records what that revision changed, which is the list of what breaks when a server or client written for an earlier revision moves to it. Each later revision publishes its own changelog, so read every changelog between the revision you pin and the one you move to.

**Stateless core.** The `initialize` and `notifications/initialized` handshake is gone. Every request now carries its own protocol version and client capabilities in `_meta`, under `io.modelcontextprotocol/protocolVersion` and `io.modelcontextprotocol/clientCapabilities`. Clients should identify themselves on each request, servers should identify themselves in each result's `_meta`, and a version mismatch returns `UnsupportedProtocolVersionError`.

**Sessions removed.** The `Mcp-Session-Id` header is retired and list endpoints no longer vary per connection. A server that needs state across calls now mints an explicit handle and passes it back as an ordinary tool argument. That is the migration path, and it is where most existing servers break: state that used to live implicitly in a session must become an explicit value the client carries.

**`server/discover`.** Servers **must** implement this RPC, advertising supported protocol versions, capabilities, and identity. Clients **may** call it before anything else for version selection, or use it as a backward-compatibility probe on stdio. Mandatory server-side, optional client-side.

**Subscriptions redesigned.** The HTTP GET endpoint and the `resources/subscribe` and `resources/unsubscribe` methods are replaced by `subscriptions/listen`, a single long-lived POST-response stream. Clients opt into specific notification types (`toolsListChanged`, `promptsListChanged`, `resourcesListChanged`, `resourceSubscriptions`) and the server tags notifications with `io.modelcontextprotocol/subscriptionId`. Request-scoped notifications such as `notifications/progress` still flow on the response stream of the request they belong to.

**Removed outright:** `ping`, `logging/setLevel`, and `notifications/roots/list_changed`. Log level is now set per request through `io.modelcontextprotocol/logLevel` in `_meta`, and a server must not emit `notifications/message` for a request that omitted that field.

**Tasks moved to an extension.** Tasks left the core protocol and became the official `io.modelcontextprotocol/tasks` extension. The blocking `tasks/result` method is replaced by polling through `tasks/get`, `tasks/update` was added for client-to-server input, `tasks/list` was removed, and servers may now return task handles unsolicited rather than requiring per-request opt-in.

**MRTR replaces server-initiated requests.** Multi Round-Trip Requests remove the need for a server to call back into the client. Instead of `roots/list`, `sampling/createMessage`, or `elicitation/create`, the server returns an `InputRequiredResult` with `resultType: "input_required"` whose `inputRequests` field lists what it needs. The client retries the original request with `inputResponses` attached. Every result now carries a required `resultType`, either `"complete"` or `"input_required"`, and clients must treat a missing field from an older server as `"complete"`.

**SSE resumability removed.** `Last-Event-ID` and SSE event IDs are gone from Streamable HTTP. A broken response stream loses the in-flight request, and the client must re-issue it as a new request with a new request ID.

That last change has a consequence worth stating plainly, because the specification will not state it for you. **Retry safety is now entirely your application's problem.** A re-issued `create_invoice`, payment, or merge will execute twice unless you prevent it. Statelessness at the protocol layer removes session bookkeeping; it does not remove the need for idempotency keys, deduplication, and transaction boundaries above it. A protocol that makes retries easy makes idempotency mandatory.

**Caching becomes mandatory.** Results from `tools/list`, `prompts/list`, `resources/list`, `resources/read`, and `resources/templates/list` must carry `ttlMs` (a freshness hint in milliseconds) and `cacheScope` (`"public"` or `"private"`, controlling whether shared intermediaries may cache the response).

**Routing headers.** `Mcp-Method` and `Mcp-Name` are now required on Streamable HTTP POSTs, so a proxy, firewall, or rate limiter can classify a call without parsing the request body. Combined with the stateless core, this is what lets MCP sit behind a plain round-robin load balancer.

**OpenTelemetry trace context.** Conventions for `traceparent`, `tracestate`, and `baggage` in `_meta` are now documented. This is the first standardized way to propagate trace context across an MCP boundary, and Module 12 covers what to do with it.

**Deprecated with a twelve-month minimum window.** Roots, Sampling, and Logging are deprecated with documented migrations. Pass directories through tool parameters, resource URIs, or server configuration instead of Roots, integrate directly with a provider API instead of Sampling, and log to `stderr` or use OpenTelemetry instead of Logging. Also deprecated: the HTTP+SSE transport, the `includeContext` values `"thisServer"` and `"allServers"`, and OAuth 2.0 Dynamic Client Registration in favor of Client ID Metadata Documents.

**A formal feature lifecycle.** The specification now defines Active, Deprecated, and Removed states, a minimum twelve-month deprecation window, and a public registry of deprecated features. For a protocol carrying production traffic, the deprecation policy matters more than any single feature in this list, because it tells implementers how long they have to migrate.

**MCP Apps and Enterprise Managed Authorization**, both extensions before the revision, now sit beside Tasks under the same official framework, outside the core protocol.

**Tracking revisions.** Record the specification revision a system implements, test against it, and read the registry of deprecated features before upgrading. In October 2026 the maintainers set a fixed cadence of two specification releases a year, in March and September, which turns an upgrade into a calendar item. Because the 2026-07-28 revision moved Tasks out of the core and made extensions, where MCP Apps and Enterprise Managed Authorization already lived, an official part of the protocol, a team can adopt one of them without waiting for a core revision, and the core revision is the event that needs a migration plan.

---

## Why MCP Spread: Lessons for Protocol Adoption

MCP's spread was not inevitable. When Anthropic released it in November 2024, tool integration already came in many shapes, from OpenAI's function calling to each framework's own tool interface. Within about six months OpenAI, Google, and Microsoft had announced support, and in December 2025 the protocol moved to a neutral foundation. Four conditions explain it, and they are the questions to ask of any protocol you are deciding whether to depend on.

**A shared pain.** By late 2024 every team building agents wrote integration code for each framework's tool format, and the same GitHub integration existed in dozens of slightly different versions. MCP offered one server for many clients, and the value was obvious to anyone who had written the second copy.

**Neutral governance.** The specification and reference SDKs were open-source from the start, and governance moved to the AAIF, which Anthropic co-founded with Block and OpenAI and whose members include Google, Microsoft, and Amazon. A protocol that no single competitor controls is safer for rivals to adopt.

**A two-sided network.** Each new server makes the protocol more valuable for every client, and each new client makes servers more worth writing. Once the major clients supported it, a new tool without an MCP server started at a disadvantage.

**A published lifecycle.** The 2026-07-28 revision added formal deprecation states and a minimum twelve-month window, which lets implementers plan a migration instead of discovering a breakage.

## MCP vs Function Calling vs A2A: When to Use Which

Three mechanisms for connecting AI to the outside world serve different purposes. Choosing correctly avoids overengineering.

**Function calling (provider-native tool use)**: the simplest option. The model receives JSON Schema descriptions of available functions, decides when to call one, and generates structured arguments. The application code executes the function and returns results. No protocol, no server process, no transport: just a function in your codebase. Use when: the tools are application-specific (not reusable across projects), the number of tools is small (<10), and there is no need for tool discovery or sharing. Example: a chatbot that queries its own database and sends emails.

**MCP**: the standardized tool integration protocol. Tools are defined once as MCP servers and work with any MCP-compatible client. Use when: tools should be reusable across applications (a GitHub integration used by Claude Code, Cursor, and your custom agent), the tool ecosystem is large or growing, tools are developed by different teams or third parties, or you need standardized security (OAuth 2.1), discovery, and lifecycle management. Example: enterprise tool platform where 50+ integrations serve multiple AI applications.

**A2A**: agent-to-agent coordination protocol. Enables agents built on different frameworks to discover each other and delegate tasks. Use when: agents from different organizations or frameworks need to coordinate, cross-organizational delegation is required (your travel agent talks to an airline's booking agent), or you need long-running task management across agent boundaries. Example: an enterprise orchestration platform where Salesforce agents coordinate with custom internal agents.

**Decision shortcut:** If the tool is a function in your code, then function calling. If the tool should be reusable across AI applications, then MCP. If agents need to find and delegate to other agents, then A2A. Most production systems use function calling for simple cases AND MCP for the tool ecosystem. They are not mutually exclusive.

## Protocols at Different Layers: MCP, A2A, and ANP

MCP sits beside two protocols at other layers of agent communication. Each addresses a different boundary, and placing an integration problem at the right layer prevents overengineering.

| Layer | Protocol | Purpose | Analogy | Adopt when |
|-------|----------|---------|---------|------------|
| **Agent to tool** | **MCP** | An agent reaches external data and actions | USB | Tools should be reusable across AI applications |
| **Agent to agent** | **A2A** | Agents coordinate across teams, frameworks, and organizations | LAN | You must delegate to an agent you do not run |
| **Agent to open network** | **ANP** | Agents find and trust each other on the open internet | Internet | The counterparts you need actually speak it |

**A2A (Agent2Agent protocol)**: created by Google in April 2025, donated to the Linux Foundation in June 2025, and part of the AAIF since August 2026. Agents describe themselves in Agent Cards, JSON documents published at a well-known URL, and A2A supports long-running tasks that last hours or days. Module 05, Agent-to-Agent Protocol (A2A) covers it in full.

**ANP (Agent Network Protocol)**: a protocol for peer-to-peer agent communication in open, untrusted networks, using W3C Decentralized Identifiers (DIDs) for identity and discovery. It addresses how agents might find and trust each other on the open internet, and its adoption is the test: build on it when the counterparts you need speak it.

The three protocols are complementary: MCP for what an agent can do, A2A for which agents it can work with, ANP for how agents might discover each other in an open network. Most agent systems need MCP, add A2A when they coordinate across organizational or framework boundaries, and can leave ANP until a counterpart requires it.

---

## Design Exercise: Where MCP Fits

A company's assistant must reach a ticket system, a document store, and a payments API. Next quarter a coding tool and a sales assistant will need the ticket system and the document store too, and a partner's booking agent will ask the assistant to file tickets on its behalf. Design the integration layer: which connections become MCP servers, which stay function calls inside one application, and where an agent-to-agent protocol fits; what each server exposes as resources and what as tools; where state lives now that the protocol core is stateless; and the specification revision each component pins, with the four adoption questions answered for every protocol you depend on.

A reviewer can tell the design works when reuse across applications decides which integrations become servers, when an integration that one application uses stays a function call, when every server carries state in explicit handles instead of sessions, and when the pinned revision has a migration plan. The contrasting case is one internal script that calls one API from one application, where a function call is simpler than any server.

---

## Key Takeaways

Model Context Protocol replaces one-off integrations with a common protocol between AI applications and external services. Within months of its November 2024 release the major platforms supported it, and since December 2025 a neutral foundation, the AAIF, has governed it.

MCP architecture follows proven principles: separation of clients and servers, a standard message protocol (JSON-RPC 2.0), and capability declaration. The 2026-07-28 specification made the core stateless, removing the handshake and sessions so that any request can be served by any instance. The trade is explicit: the protocol stopped carrying state, and the application now carries it, including the idempotency that retries demand. Capability declaration keeps clients and servers of different versions compatible.

Standardization cuts integration work from N x M to N + M, gives remote servers one authorization pattern to implement and audit, and lets reusable servers accumulate.

For agentic systems, MCP is particularly valuable. This gives unified access to data (resources) and the ability to execute actions (tools) through a standard interface.

MCP spread because it met a shared pain, came under neutral governance, built a two-sided network, and published a deprecation policy. Ask the same four questions of any protocol before depending on it, and record the specification revision your system implements.
