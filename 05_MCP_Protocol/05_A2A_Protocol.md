# Agent-to-Agent Protocol (A2A)

## Inter-Agent Communication

MCP enables agents to connect to tools and data. The Agent2Agent protocol (A2A), which Google introduced in April 2025, addresses the problem of interaction between agents.

Example: a travel planning agent coordinates with hotel booking, flight booking, and restaurant recommendation agents. A2A defines a standard protocol for such interactions.

## Why A2A When MCP Exists?

### Different Levels of Abstraction

MCP and A2A operate at different levels. MCP defines how an agent accesses resources: reads files, executes database queries, calls APIs. This is vertical integration, the agent reaches "down" to data.

A2A defines how agents interact with each other. This is horizontal integration: an agent reaches "sideways" to other agents. The hotel booking agent does not need to know the implementation details of the flight booking agent. It simply sends a request "find a flight from London to Paris on January 15" and receives a structured response.

### Complementary Layers

MCP and A2A work at different layers and are used together. In a multi-agent system, agents use the A2A protocol for horizontal communication with each other, delegating tasks and coordinating actions. Simultaneously, each agent uses MCP for vertical integration with tools and data. For example, a travel planning agent coordinates with hotel and flight agents via A2A, while each of these agents accesses their specialized APIs and databases through MCP. This creates a clean separation: A2A for inter-agent coordination, MCP for resource access.

### When to Use Which

**MCP: for resource access:**
- Reading/writing files
- Database queries
- REST/GraphQL API calls
- Managing local tools

**A2A: for agent coordination:**
- Delegating tasks to specialized agents
- Parallel execution of independent subtasks
- Complex workflows involving multiple agents
- Integrating agents from different providers

## A2A Architecture

### Core Concepts

**Agent**: an autonomous unit with defined capabilities. An agent can be built on any platform (LangChain, CrewAI, Google ADK, custom code) and use any LLM. A2A treats a remote agent as opaque: the caller sees its Agent Card and its responses, never its prompts, tools, or memory.

**Agent Card**: a JSON document in which an agent describes itself: name, description, provider, and version, the interfaces where it can be reached, the protocol features it supports, its authentication requirements, and its skills.

**Task**: a unit of work with an identifier and a lifecycle. A client starts work by sending a message, and the agent either answers directly or creates a task it can work on for minutes, hours, or days.

**Message**: one turn of communication between client and agent, made of parts: text, files, or structured data.

**Artifact**: an output the agent produces for a task, such as a document, an image, or structured data. Artifacts are made of parts too and can arrive in pieces.

### Identity and Trust

A2A builds identity from ordinary web security and adds no identity system of its own. A client verifies the server through its TLS certificate, as with any HTTPS service. The Agent Card declares which authentication schemes the agent accepts, and the client obtains credentials for them outside the protocol. Since version 0.3 (July 2025) a card can carry JSON Web Signatures (RFC 7515), so a client can check who published the card before trusting what it says.

What the specification leaves out matters as much. It defines no layered agent identity, no registry of trusted agents, and no delegation chain from the person who started a workflow to the last agent in it. Those belong to the deployment, and Module 14, Agent Security covers agent identity and authorization inside organizations.

### Agent Cards: Discovery and Capabilities

The Agent Card solves the discovery problem: how one agent finds another and learns what it can do. An agent publishes its card at a well-known URL, `/.well-known/agent-card.json` since version 0.3 and `/.well-known/agent.json` before it. An orchestrator can fetch the cards of known domains and build a catalog of available agents, much as an OpenAPI document describes a REST API, with asynchronous work and streaming added.

The card's main fields:

**Identity and metadata:** name, description, provider, version, and a documentation link. The version lets clients notice when an agent's capabilities change.

**Interfaces:** the URLs where the agent can be reached, the protocol binding each one speaks (JSON-RPC 2.0 over HTTP, gRPC, or HTTP+JSON), and the A2A version each supports.

**Capabilities:** the optional protocol features the agent implements, such as streaming, push notifications to a webhook, extensions, and an extended card for authenticated clients.

**Authentication:** the security schemes the agent accepts (API key, HTTP authentication, OAuth 2.0, OpenID Connect, or mutual TLS) and which of them a request must satisfy.

**Skills:** what the agent can do, each with an identifier, name, description, tags, examples, and the media types it accepts and returns. A skill declares media types and no JSON Schema for its inputs, so a caller learns a skill's contract from its description and examples and should validate whatever comes back.

**Extended card:** an agent can serve a more detailed card to authenticated clients, for example with skills or limits it does not publish openly, and the specification requires authentication to fetch it.

### Long-Running Tasks

One of A2A's main features is support for long-running tasks. Unlike synchronous API calls, agent tasks can take minutes, hours, or even days.

**Task lifecycle:** In version 1.0 a task is SUBMITTED, then WORKING, and it ends COMPLETED, FAILED, CANCELED, or REJECTED. Two interrupted states hand control back to the client: INPUT_REQUIRED, when the agent needs more information such as a payment confirmation, and AUTH_REQUIRED, when it needs further authentication. The client answers with another message on the same task, and work resumes.

**Three ways to follow a task:** The client can poll the task by its identifier. It can open a stream and receive status and artifact updates as they happen. Or it can register a webhook and receive push notifications, which suits work that runs for hours with no connection held open.

### Streaming and Progressive Results

For tasks with intermediate results, A2A streams updates as Server-Sent Events on its HTTP bindings and as a server stream on gRPC. The agent sends status updates as the task moves between states and artifact updates as parts of the output become ready, for example the first documents a research task found.

**Note on SSE vs Streamable HTTP:** A2A uses SSE for server-to-client streaming, which is distinct from MCP's transport evolution. MCP deprecated its HTTP+SSE *transport* (separate POST and SSE endpoints) in favor of Streamable HTTP (single endpoint). A2A's use of SSE is for *streaming task results* within its own HTTP-based protocol: a different architectural layer. A2A does not use MCP's transport mechanism, and the two remain complementary: MCP for tool and resource access, A2A for coordination between agents.

Streaming matters for user experience in agent systems: the user sees progress, receives intermediate results, and can cancel the task if the direction is wrong. A research agent can stream articles as it finds them instead of making the user wait for the whole analysis.

## Multi-Agent Orchestration Patterns

### Hub and Spoke

A central orchestrator agent coordinates specialized agents (Flight Agent, Hotel Agent, Car Agent). The orchestrator receives a task from the user, breaks it into subtasks, delegates them to the corresponding agents, collects results, and forms the final response.

**Advantages:** Simple coordination, single point of control, easy to add new agents.

**Disadvantages:** Single point of failure, bottleneck when scaling, the orchestrator must understand all domains.

### Mesh / Peer-to-Peer

Agents communicate directly with each other without a central coordinator. Flight Agent can directly query Hotel Agent, which in turn coordinates with Car Agent. Each agent decides on its own whom to contact to fulfill its task.

**Advantages:** No single point of failure, parallel communication, better scalability.

**Disadvantages:** Harder to track state, potential cycles and deadlocks, requires a discovery mechanism.

### Hierarchical

A multi-level structure with delegation. Travel Planner Agent coordinates domain managers (Transport Manager, Lodging Manager, Activity Manager), each of which manages specialized agents (Flight + Train, Hotel + Airbnb, Tour Guide). Tasks are delegated down the hierarchy, results are aggregated upward.

**Advantages:** Scalability, separation of responsibility, specialization at each level.

**Disadvantages:** Latency increases with depth, harder to debug, requires clear domain separation.

## Adoption and Governance

### Version and Governance History

Google announced A2A on April 9, 2025 with more than 50 technology partners and donated it to the Linux Foundation as the Agent2Agent project on June 23, 2025. Version 0.3 (July 2025) added gRPC, signed Agent Cards, and the new well-known path. Version 1.0.0 (March 12, 2026) was the first stable release: it renamed the RPC methods in PascalCase (`SendMessage`, `GetTask`), removed fields nobody had implemented, and moved the agent's endpoints into a list of supported interfaces. In August 2026 A2A joined the Agentic AI Foundation (AAIF), the Linux Foundation fund that has hosted MCP since December 2025, so the two protocols share a governance home.

Two habits follow for anyone building on it. Record the A2A version each agent speaks, since 1.0 changed method names that 0.x clients called. And read partner lists as announcements of intent: a name in an announcement says that a company plans support, and only a deployment you can test shows that its agents answer.

### Where A2A Fits in Practice

Most coordination between agents happens inside one framework or one orchestrator, through framework-native patterns such as LangGraph handoffs, CrewAI delegation, or the handoffs of the OpenAI Agents SDK. A2A's value is at the boundaries: between frameworks, between teams that deploy independently, and between organizations. That value grows with the number of independently deployed agents a system has to reach, so the first question is whether yours has any.

### A2A Compared to Alternatives

A2A is not the only approach to communication between agents. The table compares it with an earlier REST specification for agents, the classic academic standard, and a custom gRPC interface.

| Aspect | A2A | Agent Protocol | FIPA-ACL (classic) | Custom gRPC |
|--------|-----|----------------|--------------------|-------------|
| **Origin** | Google, 2025; Linux Foundation, then AAIF | E2B, 2023; later the AI Engineer Foundation | FIPA, 1990s | Your team |
| **Transport** | JSON-RPC over HTTP, gRPC, HTTP+JSON | HTTP (REST) | IIOP/HTTP | gRPC |
| **Discovery** | Agent Card at a well-known URL | Not defined | DF (Directory Facilitator) | Service mesh |
| **Task model** | Long-running tasks, streaming, webhooks | Tasks divided into steps, with artifacts | Performatives | Depends |
| **Schema** | JSON data model, with a gRPC binding | OpenAPI | FIPA-SL | Protobuf |
| **LLM focus** | Native | Yes | No | No |

**Why a new protocol:** The reasons usually given are that FIPA-ACL was complex and saw little use outside research, that Agent Protocol's REST interface covered one agent's tasks and steps without discovery or streaming, and that plain gRPC or REST leaves every pair of teams to invent their own coordination conventions.

**Open questions:** centralized or federated agent registries, the versioning of Agent Cards, and the path to a formal standard.

### A Third Layer: Agents Signing In to Businesses

MCP connects an agent to tools and A2A connects agents to each other. Neither says how a person's own agent gets into a business it does not control, such as a retailer, a bank, or an airline, and acts there with the person's authority. Until October 2026 the working answer was for the agent to drive the website as if it were the person, which businesses blocked and could not audit.

The **Personal Agent Protocol**, code name Poppy, is the first serious attempt at that layer. Sierra and Meta announced it on October 6, 2026 and published draft 0.1 under Apache 2.0 on October 9, adding 35 design partners that include OpenAI, Visa, Mastercard, PayPal, Bank of America, Shopify, Stripe, Walmart, Okta, and Cloudflare. Anthropic was not among them.

Mechanically it is OAuth applied to agents:

1. **Discovery.** A business publishes a file at `/.well-known/poppy.json` describing how agents may start a session, how customers sign in, and which APIs or company agents it exposes.
2. **Identification.** The agent identifies itself with an HTTPS client identifier and a public key, and may begin as a guest, for example to check stock or a returns policy.
3. **Consent.** When the task needs the customer's account, the customer signs in through standard OAuth 2.0 on the business's own page and approves scopes, such as `poppy:read`, `poppy:write`, or scopes the business defines.
4. **Continuity.** The resulting token works across the business's website, its APIs, and its own customer-service agent, so a session can move between channels without re-authenticating.

It builds on OAuth 2.0, JSON Web Tokens, OpenAPI, and MCP rather than replacing any of them. The gaps are as instructive as the design. Payments, push notifications, and fine-grained permissions are not in the draft. In the draft's first weeks Sierra's promised reference implementation was not yet public, and only third-party implementations existed. And the decisive question is commercial: a front door helps only if businesses outside the founding coalition choose to build one.

For an architect the useful reading is that agent identity has two halves. Module 14, Agent Security covers the enterprise half, meaning who inside an organization authorized an agent and for how long. Poppy addresses the customer half, meaning which outside service lets an agent in and with what scope. A design that handles only one of them leaves the other to whoever builds it next.

### Integration with MCP

In a typical system, Agent A and Agent B, built on different models and frameworks, communicate through A2A, and each uses MCP to reach its own tools: Agent A a GitHub server, Agent B a Jira server.

A typical scenario: Agent A receives a task via A2A from Agent B, uses MCP to access GitHub (e.g., reads code or creates a PR), and returns the result via A2A back to Agent B. This demonstrates a clean separation: A2A for coordination between agents, MCP for accessing data and tools.

## Security and Trust

### Authentication

A2A has no identity provider of its own. Each agent declares in its Agent Card the schemes it accepts, the client obtains credentials out of band through an OAuth flow, an API key, or a client certificate, and the server authenticates every request. When a task needs more authority partway through, the agent can move it to AUTH_REQUIRED and wait for the client to supply it. Version 1.0 dropped the OAuth implicit and password flows and added the device code flow and PKCE.

### Least Privilege Belongs to the Deployment

The specification lets a skill declare its own security requirements and leaves authorization decisions to the server. Least privilege therefore comes from how you scope the credentials each client agent holds.

Take a flight-booking delegation. Give the booking agent credentials that allow searching and booking, keep payment with the caller, and have the agent move the task to INPUT_REQUIRED when it needs a payment confirmation. The caller remains the only party that can pay, and the boundary holds because the booking agent never received the credentials to cross it.

### Audit Trail

The specification asks agents to provide audit trails for sensitive operations and leaves the format to the implementer. Task and context identifiers are the keys to correlate on. For each task, log the calling agent's identity, the skill invoked, the state transitions, and the artifacts returned, with a correlation identifier that follows the call chain across agents (Module 12, Tracing and Logging).

Enterprise deployments with compliance requirements need this: it shows which agent did what, at whose request, and with what data. The same trail helps debug multi-agent workflows, where the order of events usually explains the failure.

## MCP vs. A2A Comparison

MCP and A2A serve different integration layers: MCP connects an agent to tools and data sources, and A2A connects agents to each other. The table shows the architectural differences, which is why production systems often use both.

| Aspect | MCP | A2A |
|--------|-----|-----|
| **Purpose** | Agent to tools and data | Agent to agent |
| **Pattern** | Client-server | Peer-to-peer or orchestration |
| **Tasks** | Synchronous, plus asynchronous through the Tasks extension | Synchronous, asynchronous, streaming, and webhooks |
| **Discovery** | Client configuration and registries | Agent Cards at well-known URLs |
| **State** | Stateless core since the 2026-07-28 revision | Stateful task lifecycle |
| **Transport** | stdio, Streamable HTTP | JSON-RPC over HTTP, gRPC, HTTP+JSON |
| **Origin** | Anthropic, November 2024 | Google, April 2025 |
| **Governance** | AAIF since December 2025 | Linux Foundation from June 2025, AAIF since August 2026 |
| **Focus** | Tools | Coordination |

**When both are needed:**
- Multi-agent systems with access to external data
- Enterprise workflows with specialized agents
- Integrations between different AI platforms

## Key Takeaways

A2A solves coordination between autonomous agents and complements MCP. If MCP is "how an agent gets data," then A2A is "how agents work together." Its value lies at the boundaries between frameworks, teams, and organizations, and inside one framework native handoffs usually suffice.

Agent Cards are JSON documents at a well-known URL that describe an agent's interfaces, capabilities, authentication, and skills. Skills declare media types and no input schema, so validate what a remote agent returns.

A task moves from submitted and working to completed, failed, canceled, or rejected, with input-required and auth-required as interruptions the client answers. A client follows a task by polling, by streaming over Server-Sent Events, or through webhooks.

Security rests on ordinary web mechanisms: TLS, declared authentication schemes, and signed Agent Cards since version 0.3. Agent identity across an organization, least privilege, and the audit trail are the deployment's responsibility.

Orchestration architectural patterns (Hub-and-Spoke, Mesh, and Hierarchical) address different challenges. Hub-and-Spoke provides centralized control, Mesh delivers fault tolerance through peer-to-peer communication, and Hierarchical enables scaling complex systems through delegation.

A2A has changed in ways that break clients, as when version 1.0 renamed its methods, and in August 2026 it moved under the AAIF next to MCP. Record the version each agent speaks, and read partner lists as statements of intent.

With protocols in place for agents to use tools (MCP) and coordinate with each other (A2A), Module 6 addresses the most common data pattern these protocols serve: Retrieval-Augmented Generation (RAG).
