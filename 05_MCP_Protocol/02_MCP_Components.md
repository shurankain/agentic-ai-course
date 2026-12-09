# MCP Components: Resources, Tools, Prompts, and Sampling

Model Context Protocol defines a set of primitives for client-server interaction. The three original primitives (Resources, Tools, and Prompts) form the foundation, while Sampling, Elicitation, and Tasks extend the protocol's capabilities.

Resources answer the question "what can be read?", Tools "what can be done?", Prompts "how to formulate a request?", Sampling "how to ask the client's model?" (deprecated in the 2026-07-28 revision), Elicitation "how to ask the user?", and Tasks "how to track long-running work?". This architecture separates concerns between components, similar to the MVC pattern.

## Resources: Data and Content Access

### Resource Philosophy

Resources in MCP represent an abstraction for accessing any data that may be useful to a language model. Conceptually, a resource is a unit of content accessible by a unique URI identifier. This model intentionally resembles web architecture, where each document has its own unique address.

The key property of resources is their passivity: a resource provides data for reading, performs no action, and changes no state. Tools, by contrast, act on the external world.

Reading a sales report can be repeated without consequence, while submitting an order to a supplier has a real effect and needs confirmation, and MCP draws that line at the protocol level.

### Resource Structure and Identification

Each resource in MCP is identified by a URI, a Uniform Resource Identifier as RFC 3986 defines it. The URI scheme is defined by the server and can be arbitrary. This gives flexibility in namespace organization. For example, a file system server might use the `file://` scheme, a database server, `db://`, and an API server, `api://`.

A resource contains data and metadata. The MIME type indicates the content format: text, JSON, image, or another type. The name and description help the client and user understand the resource's purpose.

MCP supports two types of resource content: text and binary. Text content is transmitted directly, while binary content is encoded in base64. This allows working with documents and code, with images, audio, and other media files.

### URI Design for Resources

A URI scheme is an architectural decision, since clients and servers both depend on it. MCP follows the principles of RFC 3986 but adapts them for the needs of AI integrations.

**URI Design Principles:**

| Principle | Description | Example |
|-----------|-------------|---------|
| **Hierarchy** | URI reflects data structure | `db://mydb/users/123` |
| **Readability** | URI is human-readable | `file:///docs/readme.md` |
| **Stability** | URI does not change when implementation changes | `api://v1/orders` instead of `api://server-2/orders` |
| **Predictability** | URI pattern can be guessed | `github://owner/repo/issues/42` |

**Scheme Recommendations:**
- `file://`: for the local file system
- `db://`: for databases (tables, records, queries)
- `api://`: for REST/GraphQL endpoints
- `git://`: for Git repositories
- Custom schemes for specific domains: `jira://`, `slack://`, `notion://`

**URI Templates (RFC 6570).** MCP uses URI template syntax for resource templates:
- `{var}`: simple substitution
- `{+var}`: reserved expansion (preserving `/`)
- `{#var}`: fragment expansion
- `{?var}`: query parameter

Example: `db://tables/{tableName}/rows/{+rowId}` allows addressing any row in any table.

**URI Normalization.** The MCP specification sets no normalization rule, so for correct URI comparison apply the steps in RFC 3986, section 6: lowercase the scheme and host, decode percent-encoded octets that stand for unreserved characters, and remove dot-segments from the path.

### Resource Templates

Resource Templates play a special role in the resource system. Instead of enumerating all possible resources, which may be impossible for dynamic data sources, the server declares URI templates with parameters.

A template describes a family of resources with a shared structure. For example, the template `db://tables/{tableName}/rows/{rowId}` describes access to any row in any table in a database. The client can substitute specific parameter values to obtain the desired resource.

### Subscriptions and Notifications

MCP provides a mechanism for subscribing to resource changes, useful for monitoring log files, tracking database changes, or observing system metrics.

The 2026-07-28 specification reworked how those notifications arrive. The HTTP GET endpoint and the `resources/subscribe` and `resources/unsubscribe` methods are gone, replaced by `subscriptions/listen`: a single long-lived POST-response stream. The client opts into specific notification types (`toolsListChanged`, `promptsListChanged`, `resourcesListChanged`, `resourceSubscriptions`), the server acknowledges, and each notification carries an `io.modelcontextprotocol/subscriptionId` tag. Notifications scoped to one request, such as `notifications/progress`, still travel on that request's own response stream rather than the shared one.

The subscription mechanism keeps MCP from being purely request-response: a server can inform a client about a change without waiting to be asked. What changed is that one stream now carries every subscription, where a client used to send one `resources/subscribe` call per resource and receive the updates on the shared GET stream.

## Tools: Performing Actions

### The Nature of Tools

If resources represent passive data access, then Tools embody active interaction with the world. A tool is an executable function that the model can invoke to perform a specific action.

The philosophy of tools in MCP is closely tied to the concept of function calling in modern language models. The model analyzes available tools, their descriptions and parameters, and then decides to invoke the appropriate tool to solve the user's task.

Tools are invoked by the model, so their descriptions are written for the model that will choose them, and Module 03, Tool Use covers how to write descriptions and schemas.

### Tool Parameterization

Each tool has a parameter schema described in JSON Schema format. This schema defines what arguments the tool accepts, their types, constraints, and default values.

JSON Schema provides a rich language for describing data structures. You can specify required and optional fields, enumerations of allowed values, numeric ranges, string patterns, and much more. The more precisely the schema is described, the better the model understands how to use the tool.

### Call Semantics

A tool invocation in MCP is a synchronous operation with clearly defined semantics. The client sends a request with the tool name and arguments, the server performs the action and returns the result.

The invocation result can be successful or erroneous. On success, content is returned: text, data, or an execution confirmation. On error, a problem description is returned that the model can use to adjust its actions.

MCP supports an `isError` flag in the invocation result: a request that executed successfully can still return a result marked as an error, so the server can signal a business logic problem without a protocol error.

### Annotations and Metadata

Tools in MCP can carry annotations that describe their behavior. The specification defines them as hints: `readOnlyHint`, `destructiveHint`, `idempotentHint`, and `openWorldHint`, plus a display `title`.

`readOnlyHint` says that the tool does not modify its environment. Such tools are conceptually close to resources but differ in their dynamic nature or the need for parameterization.

`destructiveHint` warns that a tool which modifies its environment may do so destructively: deleting data or making irreversible changes. The client can use it to ask for confirmation before execution. Its default is true, so a write tool that omits it is treated as possibly destructive.

`idempotentHint` says that a repeated call with the same arguments has no additional effect, which matters when a connection drops and a request is retried. `openWorldHint` says that the tool reaches an open set of external entities, such as the web, instead of a closed domain like a local database.

The specification also states the limit plainly: clients must treat annotations as untrusted unless they come from a trusted server. A malicious server can label a destructive tool read-only, so an annotation can raise caution and should never lower it.

## Prompts: Interaction Templates

### The Concept of Prompts in MCP

Prompts in MCP are predefined message templates that the server provides for typical usage scenarios. Unlike resources and tools, prompts are intended for use by humans, not by the model.

Many tasks need a specific request format to give good results. Instead of each user independently formulating complex prompts, the server can provide ready-made templates.

Consider an example: a code analysis server can provide a "code_review" prompt with parameters for programming language and detail level. The user simply selects the prompt and specifies parameters, receiving a professionally formulated request.

### Prompt Structure

A prompt in MCP consists of a name, description, parameter list, and message generator. Parameters are described similarly to tool parameters: with a name, description, and required flag.

When a prompt is invoked, the server generates a sequence of messages based on the provided parameters. Messages have roles, user or assistant, which allows forming requests and example dialogues.

This structure enables creating complex multi-step prompts with context and examples. The few-shot learning technique, where the model is shown examples of desired behavior, is easily implemented through MCP prompts.

### Dynamic Prompts

Dynamic prompts, which can include resource content, are especially valuable. A code analysis prompt can automatically include the current file from a repository. A documentation generation prompt can pull in existing examples from a knowledge base.

## Sampling: Reverse Requests to the Model

Sampling was deprecated by the 2026-07-28 specification. Under the lifecycle that revision introduced, a deprecated feature stays in the specification and keeps working for at least twelve months before it can be removed, a window meant for migrating existing servers. New implementations do not adopt it, and the suggested migration is to integrate directly with a provider API.

Sampling reversed the usual flow. Where resources, tools, and prompts follow "client requests, server responds", a server sent the client a `sampling/createMessage` request with messages and generation parameters such as the model, the maximum token count, and the temperature. The client ran the model call and returned a `CreateMessageResult` with the role, the content, the model used, and the stop reason. A server could use a model without its own API keys, billing, or limits, delegating the reasoning to whoever held the connection.

The client held every control, which is the part of the design that outlives the feature. Sampling was a client capability, so a client that had not declared `sampling` rejected the request, as it rejected any request its policy blocked for that server. Before the call the client could rewrite the system prompt, cap `maxTokens`, and lower the temperature, after it the client could filter or block the response before the server saw it, and it could require a person's approval for each request, especially from untrusted servers. The server never had direct access to the model. Under the current specification a server that needs a model calls a provider API itself, under its own credentials and limits, and states anything it needs from the client through the MRTR results described under Elicitation.

## Elicitation: Requesting User Input

### The Need for User Interaction

Elicitation addresses a real gap: servers sometimes need information only the user can provide. It arrived in the June 2025 specification as a server-initiated request, and the 2026-07-28 specification changed the mechanism while keeping the need. Read the scenarios below for what Elicitation is for, and the MRTR section for how it now works.

Consider an MCP server connecting to a database. During the connection process, it may need the user to select a specific schema, confirm a destructive migration, or provide a one-time password. Without Elicitation, the server would either have to require all such information upfront in configuration or fail with an error asking the user to restart with additional parameters.

### How Elicitation Works

Until 2026-07-28 the server sent an `elicitation/create` request to the client. That method is gone, along with `notifications/elicitation/complete` and the `elicitationId` correlation field, because the protocol no longer lets a server call into a client at all.

The replacement is **MRTR, Multi Round-Trip Requests**. When a server cannot finish a request without more information, it returns an `InputRequiredResult` with `resultType: "input_required"`, whose `inputRequests` field carries the questions and their JSON Schemas. The client asks the user, then **retries the original request** with `inputResponses` attached. A server that needs to correlate an out-of-band interaction across retries encodes its own identifier in `requestState`.

The schema still supports text, numeric, boolean confirmations, and enumerated choices, and the client still owns the user experience. The structural change is that the interaction is now a retry loop on one request rather than a callback, which is what allows the whole protocol to stay stateless.

**Security considerations:** The client can reject elicitation requests, modify the presentation, or require user approval before showing them. Servers must not assume elicitation will always succeed, the user may dismiss the request, the client may not support it, or the host policy may prohibit it.

### Practical Elicitation Scenarios

Elicitation is critical for production MCP servers that need to handle ambiguous or sensitive situations:

- **Authentication flows:** A database server needs a one-time password or MFA confirmation before executing a query
- **Destructive operations:** A file management server asks "Delete 47 files matching *.log? [yes/no]" before proceeding
- **Disambiguation:** A search server finds multiple matching entities and asks the user to select the correct one
- **Configuration at runtime:** A deployment server asks which environment (staging/production) to target

Without Elicitation, servers either fail with an error requiring restart with new configuration, or make assumptions that may be wrong. Elicitation keeps the human in the loop for decisions that should not be automated.

### Elicitation vs. Sampling

Elicitation asks a person for input where Sampling asked a model for a response. Both once reversed the request flow, and neither does now: Sampling is deprecated in favor of a provider API, and a server's need for input travels through MRTR, where the server states what it needs and the client comes back with it.

## Tasks: Long-Running Operations

### The Problem of Asynchronous Work

Tasks address long-running operations that cannot return a result inside a single request-response cycle. Before Tasks, MCP tool calls were synchronous and the client simply waited.

Tasks arrived in the November 2025 specification as an experimental core feature. The 2026-07-28 revision moved them out of the core and into the official `io.modelcontextprotocol/tasks` extension, so a server that only does fast synchronous work never implements them.

Many real-world operations take significant time: running a CI/CD pipeline, processing a large dataset, training a model, generating a complex report, or waiting for external approval. Forcing these into a synchronous model either required long timeouts or artificial workarounds.

### Task Lifecycle

A Task goes through a defined lifecycle. The server creates one when a long-running operation begins and returns a handle. Under the redesigned extension it may return that handle unsolicited, without the client opting in on the request. The client then drives the task: `tasks/get` to poll status, `tasks/update` to send input back, `tasks/cancel` to stop it. The blocking `tasks/result` method was removed in favor of polling, and so was `tasks/list`, so a client tracks the handles it holds rather than asking the server to enumerate them.

A task's status is `working` while it runs, `input_required` when it needs something from the client, and finally `completed`, `failed`, or `cancelled`. The last three are terminal.

### Task Capabilities

Tasks support cancellation: the client can request that a running task be stopped. They report progress through the task's status and an optional status message, which the client reads by polling `tasks/get` or receives as `notifications/tasks` on `subscriptions/listen`. They return no partial results: the `result` field appears only when the task reaches `completed`, and it holds what the request would have returned synchronously (MCP Tasks extension, `io.modelcontextprotocol/tasks`).

This primitive is especially valuable for agentic systems where an agent may launch multiple long-running operations in parallel and needs to monitor their progress, cancel them if the strategy changes, or act on each result as its task completes.

### Tasks and Multi-Agent Coordination

Tasks transform MCP from a synchronous request-response protocol into an asynchronous coordination layer. In multi-agent systems, this enables patterns that were previously difficult:

- **Parallel execution with progress:** An orchestrator agent launches CI builds, test suites, and deployment checks via different MCP servers simultaneously, monitoring each task's progress and making decisions as results arrive
- **Adaptive cancellation:** If an early task reveals a critical error, the agent cancels remaining tasks rather than wasting compute on doomed work
- **Human-in-the-loop for long operations:** Tasks can pause for approval at critical checkpoints (e.g., before deploying to production), resuming when the human approves via Elicitation

Tasks, combined with Elicitation for human checkpoints, give MCP servers the building blocks for long-running workflows. Since the 2026-07-28 specification both checkpoints and model calls travel through MRTR results instead of server-initiated requests, and a server that needs a model calls a provider API directly.

## OAuth 2.1 Authorization

### Authentication and Authorization in MCP

The MCP specification includes an OAuth 2.1 authorization framework as a standard mechanism for securing remote server connections. This is particularly important for Streamable HTTP transport, where servers are accessible over the network.

### Key Components

**Protected Resource Metadata (RFC 9728):** Remote MCP servers advertise their authorization requirements through a standardized metadata endpoint. Clients discover what authorization server to use and what scopes are required.

**PKCE (Proof Key for Code Exchange):** All authorization code flows require PKCE, preventing authorization code interception attacks. This is mandatory, not optional.

**Dynamic Client Registration (RFC 7591):** Clients can register with the authorization server dynamically, without pre-registration. It solved the problem of new clients appearing constantly, and the 2026-07-28 specification deprecated it in favor of Client ID Metadata Documents, where the client ID is an HTTPS URL pointing to the client's own metadata.

**Third-Party Authorization:** MCP supports delegated authorization where the authorization server is separate from the MCP server. This allows enterprises to use their existing identity providers (Okta, Auth0, Microsoft Entra ID) for MCP server access control.

### Authorization Flow

The client discovers the server's authorization requirements via Protected Resource Metadata. It then performs the OAuth 2.1 authorization code flow with PKCE against the designated authorization server. Upon receiving tokens, the client includes the access token in subsequent MCP requests. Token refresh happens transparently when tokens expire.

On public remote servers, this standardized approach replaces the ad-hoc authentication patterns (API keys in environment variables, custom token headers) that characterized early MCP deployments.

### Validating Tokens on the Server

A remote server validates the access token on every request before it does anything else. It extracts the Bearer token from the Authorization header, verifies the signature of a JWT or introspects an opaque token with the authorization server, checks the expiry and the issuer, and checks that the audience names this server, so that a token issued for another service is refused. Scopes then map to capabilities: a scope such as `docs:read` permits reading resources, a tool that writes needs a write scope, and every unmapped operation is denied. The specification sets the answers. A missing, invalid, or expired token gets 401 Unauthorized, and a valid token without the needed scope gets 403 Forbidden with a `WWW-Authenticate: Bearer error="insufficient_scope"` header that names the required scope, so the client can ask the user to grant it (MCP specification, revision 2026-07-28, Authorization). Module 19, MCP Server applies this to a knowledge-base server.

### Choosing an Authentication Approach

The appropriate authentication mechanism depends on the deployment context: where the server runs, who the clients are, and what compliance constraints apply. Simpler approaches work well for local development and trusted internal networks, while public remote servers demand standards-based authorization. The following table maps common deployment scenarios to recommended authentication strategies.

| Scenario | Recommended | Why |
|----------|-------------|-----|
| Local stdio server (same machine) | No auth / filesystem permissions | The server runs as a local process; OS-level access control is sufficient |
| Internal remote server (corporate network) | API keys via environment variables | Simple, sufficient when network is trusted; rotate keys regularly |
| Public remote server (SaaS integration) | OAuth 2.1 with PKCE | Standard, user-delegated authorization; tokens are scoped and short-lived |
| Server-to-server (backend services) | OAuth 2.1 client credentials or mTLS | No user interaction; mutual authentication ensures both parties are verified |
| Enterprise with existing IdP | OAuth 2.1 + third-party authorization server | Reuse Okta, Auth0, or Microsoft Entra ID; centralized policy enforcement |

**Practical rule:** Start with the simplest approach that meets your security requirements. Local development servers do not need OAuth. Public remote servers should use OAuth 2.1, and an internal remote server that starts on API keys should move to OAuth 2.1 once it needs per-user scopes or serves clients outside the trusted network. Reserve mTLS for high-security server-to-server scenarios where certificate management infrastructure already exists.

## Component Interaction

### Composability

The true power of the MCP component model manifests in composition. Resources can reference each other. Tools can read resources and create new ones. Prompts can include resources and use tool results.

This composability allows building complex integrations from simple primitives. A database server can provide resources for reading the schema, tools for executing queries, and prompts for typical analytical tasks, all within a single conceptual framework.

### Design Recommendations

Distribute functionality among the three components by what each one is for. Use resources for static or slowly changing data that is read many times, such as configuration, documentation, and reference data. Use tools for operations with side effects and for queries with parameters: create, update, delete, and complex computations. Use prompts to standardize the scenarios users repeat, so that a frequent task starts from a tested template.

## Packaging and Page-Declared Tools

### Packaging capability: Agent Plugins

MCP standardizes how an agent reaches a tool. It says nothing about how a capability is distributed, so teams shipping internal capability invented their own layouts: a repository here, an MCP server config there, instructions pasted into a system prompt.

In August 2026 AWS, Cursor, Microsoft, OpenAI, Vercel, and Google published **Agent Plugins 1.0.0**, a format that puts those three things in one directory:

- **`plugin.json`** at the root: a required manifest carrying name, version, description, author, and an `extensions` object for client-specific data.
- **`skills/`**: `SKILL.md` files conforming to the separate Agent Skills specification, which supply knowledge and instructions.
- **`mcp.json`** (optional): declares MCP servers over stdio, Streamable HTTP, or the legacy HTTP+SSE transport.

Client-specific extensions sit behind a reverse-domain namespace, so one client's additions cannot collide with another's.

For a platform team the value is versioning: knowledge, instructions, and tool endpoints ship as one package that attaches to any compatible agent, instead of three artifacts that drift apart.

A skill shipped this way reaches the model only when the agent decides to activate it, and whether it improves the agent's work is a question for a comparison on the team's own tasks (Module 11, Evaluating Context Interventions).

**Read a version number carefully.** At publication the specification's status was Working Draft, and "1.0.0" described the format rather than its stability. Version 1 left out commands, hooks, agents, rules, and LSP servers as too client-specific for a portable contract, and it had no marketplace, installation flow, signing, permission UX, or enterprise approval.

That last group is the part to think about before adopting any plugin format. **A plugin can carry executable code or introduce a new MCP server, which makes it a supply-chain dependency in the ordinary sense.** It needs provenance, an SBOM, an allowlist, and review of updates, whether or not the format provides them. The LiteLLM compromise covered in Module 14 is the precedent: a widely trusted package in the AI tooling chain, and the breach reached the companies that installed it.

### WebMCP: tools declared by the page

Remote MCP puts a tool behind a network service with its own identity and policy. **WebMCP** does something different: a web page declares its own tools through an experimental browser API, `document.modelContext`, and the tool executes inside the page's origin using the current browser session. Engineers at Microsoft and Google proposed it in the W3C Web Machine Learning Community Group in August 2025, Chrome offered it in early preview from February 2026, and Cloudflare launched a developer preview in August 2026.

The gain is precision. An agent working through a page reconstructs intent from the DOM, screen coordinates, and screenshots, which costs vision tokens and breaks whenever the markup changes. A declared tool states what the page can do and what arguments it takes, so neither cost applies.

Keep the two straight, because they have different security properties. WebMCP lives beside the page and inherits the user's session, so a tool call runs with whatever the logged-in user can do. Remote MCP is a separate service with its own identity, its own credentials, and its own policy enforcement point. A Community Group draft sits outside the W3C standards track, so check where the WebMCP specification stands before depending on it. Until it joins that track, use it for prototypes and keep production on standardized contracts.

## Lifecycle and Discovery

### Capabilities and Negotiation

Since 2026-07-28 nothing is negotiated when a connection opens: the client's capabilities ride in `_meta` on every request, under `io.modelcontextprotocol/clientCapabilities`, and the server's identity comes back in each result's `_meta`. A server must implement `server/discover`, which a client may call once to learn supported protocol versions and capabilities up front, or use as a compatibility probe on stdio.

Both sides also declare extensions. `ClientCapabilities` and `ServerCapabilities` gained an `extensions` field, which is how Tasks, MCP Apps, and Enterprise Managed Authorization are advertised, since all three sit outside the core protocol.

### Dynamic Discovery

MCP supports dynamic component discovery. The client can request a list of available resources, tools, or prompts. Each element is accompanied by a description and schema sufficient for use.

The server can notify about changes to the component list. If the server adds a new tool or removes an outdated resource, the client receives a notification and can update its representation.

### MCP Registry and Discovery

Servers are found in four ways.

The first is static configuration. The client (for example, Claude Desktop or Claude Code) uses a configuration file such as `claude_desktop_config.json`, where available servers are listed by hand with their launch commands and parameters.

The second is the official MCP Registry, launched in preview in September 2025. Publishers prove ownership of a namespace through GitHub, DNS, or HTTP challenges, so a server named after a company has to come from someone who controls that company's account or domain. The registry stores metadata that points to packages published elsewhere, and it leaves security scanning to the package registries and curation to downstream aggregators.

The third is package manager distribution. MCP servers ship as npm or PyPI packages, and the `npx` and `uvx` runners launch them without a separate installation step. That convenience runs whatever code the package contains, so it carries the supply-chain risk of any dependency.

The fourth is enterprise registries. Organizations run private registries for internal servers, optionally synced from the public one, and add the curation, scanning, and approval the public registry does not do.

What a registry entry tells you is who published a server. Whether the server is safe to run is a separate question, answered by review, scanning, and sandboxing (Module 14, Agent Security).

## Design Exercise: An MCP Server for a Help Desk

Design an MCP server for a help-desk system that several AI applications reach over the internet. Decide what becomes a resource, such as a ticket addressed through a URI template, what becomes a tool, such as closing a ticket, and what becomes a prompt a person picks, such as a weekly summary. Specify each tool's arguments, the failures it reports with isError, and its annotations, how the server asks for a missing field through input_required, which operation runs as a task, such as a year-long export, and the authorization: the OAuth flow, scopes mapped to capabilities, and the token checks behind 401 and 403.

A reviewer can tell the design works when reading a ticket has no side effects, when clients treat the closing tool's annotation as a hint, when a token issued for another server fails the audience check, and when a missing scope returns 403 with insufficient_scope. The contrasting case is a local stdio server over one developer's notes, where no authentication and two tools are enough.

## Key Takeaways

1. **Resources are passive data addressed by URI.** Reading one has no side effects, templates describe families of resources, and since 2026-07-28 one `subscriptions/listen` stream carries every change notification.
2. **Tools act, and their annotations are hints.** A schema defines the arguments, `isError` reports a business failure without a protocol error, and annotations from an untrusted server can raise caution and never lower it.
3. **Prompts are templates for people.** A server offers ready-made requests with parameters, which can pull in resource content.
4. **Sampling is deprecated.** Existing servers keep working for at least twelve months, and a server that needs a model calls a provider API itself.
5. **A server asks for input through MRTR.** It returns `input_required` with what it needs, the client asks the user and retries the request, and the protocol stays stateless.
6. **Tasks track long-running work as an extension.** The client polls, updates, and cancels them, and a result appears only on completion.
7. **Match authentication to the deployment.** No authentication for a local stdio server, API keys only on a trusted internal network, and OAuth 2.1 with PKCE for public remote servers.
8. **A remote server validates every token.** It checks signature, expiry, issuer, and an audience that names it, maps scopes to capabilities, and answers 401 for a bad token and 403 with insufficient_scope for a missing scope.
9. **Treat plugins and registry servers as dependencies.** A plugin can carry executable code and new MCP servers, and a registry entry shows who published a server, while review, scanning, and sandboxing decide whether it is safe to run.
10. **WebMCP tools run with the user's session.** A page declares them and they execute inside its origin, a different security model from a remote server with its own identity.
