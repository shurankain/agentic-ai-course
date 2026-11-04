# AWS Strands Agents: A Model-Driven Loop and a Tool Gateway

Strands Agents is an open-source SDK from AWS for building agents, released under the Apache 2.0 license on May 16, 2025 (AWS Open Source Blog, "Introducing Strands Agents, an Open Source AI Agents SDK"). Several AWS teams, among them Amazon Q Developer and AWS Glue, already ran agents on it in production when it was released. Version 1.0 followed on July 15, 2025, with multi-agent primitives, and a TypeScript SDK joined the Python one, in preview from December 2025 and at version 1.0 in April 2026.

This lesson studies two patterns through it. Strands is a clear example of a model-driven agent, in which the model chooses each next step in a loop and the developer supplies tools, instructions, and limits. Amazon Bedrock AgentCore, the managed agent platform AWS offers beside it, shows the second pattern: a gateway between agents and their tools that exposes the tools over MCP and checks a policy on every call before the tool runs. Class names and parameters change between releases, so the projects' documentation is the reference for them.

## The Problem: How Much of the Flow to Write Down

Every agent design decides who owns the control flow. In a graph-driven design, LangGraph being the common example, the developer defines the states, the transitions between them, and the conditions on each transition, and the model works inside the nodes. The flow is explicit, predictable, and easy to debug and audit, and it costs code and resists situations the graph did not anticipate. In a model-driven design the developer defines the tools and the instructions, and the model decides at each step which tool to call, in what order, and when to stop. The code is short and the agent adapts to unexpected requests, at the price of less predictable runs, harder debugging, and a result that depends on the model's quality.

Neither is better in general. Customer support, research, and internal tooling, where requests vary and an occasional detour is cheap, suit the model-driven style. Regulated or audited workflows, where every run must follow the same steps, suit a graph, and a model-driven agent can still serve inside one of its nodes.

## The Pattern: A Model-Driven Agent Loop

A Strands agent combines a model, a system prompt, and a list of tools, each tool a typed function with a description the model reads. The loop around them is short: send the conversation and the tool definitions to the model; if the reply calls tools, run them and append the results; if it answers, return the answer. The sketch below writes that loop in plain Python with no framework. Everything an SDK adds, such as streaming, retries, tracing, and session storage, wraps this core.

```python
from dataclasses import dataclass, field

@dataclass
class ToolCall:
    id: str
    name: str
    args: dict

@dataclass
class Reply:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)

def run_agent(model, tools, system_prompt, task, max_steps=20):
    """A model-driven loop: the model picks every next step; the code only runs it and bounds it."""
    messages = [{"role": "user", "content": task}]
    definitions = [tool.definition for tool in tools.values()]
    for _ in range(max_steps):
        reply = model(system_prompt, messages, definitions)
        messages.append({"role": "assistant", "content": reply.text, "tool_calls": reply.tool_calls})
        if not reply.tool_calls:
            return reply.text                              # the model chose to answer
        for call in reply.tool_calls:                      # the model chose the next actions
            tool = tools.get(call.name)
            result = tool.run(**call.args) if tool else f"error: unknown tool {call.name}"
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
    raise RuntimeError(f"no answer after {max_steps} steps")   # every such loop needs a bound
```

The developer's levers are all outside the loop: the tool descriptions, the system prompt, the step limit, timeouts on each tool, and what a tool returns when it fails. A production executor runs each call through validation and a policy check first (Module 03, Tool Use). The failure modes follow from the design: a model that never stops calling tools, a wrong tool chosen because two descriptions overlap, and a cost that grows with every step, since each round sends the whole conversation again.

## Multi-Agent Patterns in Strands

Version 1.0 introduced four multi-agent primitives (AWS Open Source Blog, "Introducing Strands Agents 1.0: Production-Ready Multi-Agent Orchestration Made Simple", July 15, 2025), and they map onto the general patterns of Module 04, Multi-Agent System Patterns.

**Agents as tools.** A specialist agent is wrapped as a tool of an orchestrator agent, which decides when to delegate. Control stays central and the hierarchy is clear.

**Swarm.** Peer agents share context and hand work to one another without a central orchestrator. In the Python SDK the swarm gives each member a handoff tool; the receiving agent sees the original task, the chain of agents so far, and what earlier agents contributed. Because nothing central stops a swarm, its limits are part of its definition: a cap on handoffs and on iterations, a timeout for the whole run and for each agent, and an optional check for agents passing work back and forth.

**Graph.** Nodes are agents, custom functions, or nested swarms and graphs; edges carry output from one node to the next, and an edge condition, written as a function over a node's result, decides which path runs. Cycles are allowed under a cap on node executions. This is the graph-driven design available inside the same SDK.

**Handoff to a person.** A tool pauses the agent with a question for a human and resumes with the answer, which is how a model-driven run reaches an approval or a clarification.

A workflow, a fixed graph of tasks in which independent tasks run in parallel, completes the set as a pattern written in code. The trade-off runs across them: agents as tools and graphs give the most control, a swarm the most flexibility and the hardest debugging.

## MCP and Deployment

Agents use MCP servers as tool sources: an MCP client goes into the agent's tool list, and the agent discovers the server's tools at runtime (Module 05, MCP Basics). Deployment to AgentCore keeps the agent code unchanged. A thin wrapper serves the agent over the runtime's HTTP contract, an invocation endpoint and a health check, and the session identifier that ties a user's requests together travels in the platform's invocation API, outside the agent's own code.

## The Gateway Pattern: Tools and Policy Outside the Agent

AgentCore Gateway gives agents one endpoint for their tools. It turns Lambda functions, REST APIs described by OpenAPI or Smithy, and existing MCP servers into MCP tools behind a single virtual MCP server. It authenticates the agent on the way in, through OAuth or IAM, and holds the credentials each target needs on the way out, so the agent never sees them. For agents with large tool sets it offers a search tool that finds the relevant tools by meaning (AgentCore Developer Guide, Gateway).

AgentCore Policy adds the second half of the pattern. A policy engine attached to the gateway checks every agent-to-tool request before the tool runs, against policies written in Cedar, an open-source policy language from AWS that denies by default and lets an explicit forbid override any permit. Policies can also be drafted in natural language, from which the service generates Cedar and validates it against the tools' schemas, and every decision is logged. The Developer Guide describes Policy as integrating with the Gateway "to intercept every tool call before execution" (AgentCore Developer Guide, "What is Amazon Bedrock AgentCore?").

The design point is the placement, the same one Module 03, Tool Use makes for the executor. A check that runs outside the agent's process, in front of the tool, applies to every call whatever the model was persuaded to do. A prompt injection can still lead the agent to request a call the policy permits, so the policies have to be narrow. The check also covers agents built with any framework: AWS documents AgentCore as working with Strands, LangGraph, CrewAI, LlamaIndex, Google ADK, and the OpenAI Agents SDK, and with models inside or outside Bedrock. The gateway has limits too. It adds a network hop and a dependency, and its policies see tool calls only; what the model writes in its answer and what a tool returns need their own checks (Module 14, Agent Security).

AgentCore entered preview on July 16, 2025, with seven services (Runtime, Memory, Gateway, Browser, Code Interpreter, Observability, and Identity), and became generally available on October 13, 2025. Policy and Evaluations were announced in preview on December 2, 2025; Policy became generally available on March 3, 2026, and Evaluations on March 31, 2026. On August 6, 2026 AWS released Dogwood, an open-source superset of Cedar that adds conditions on session history (AWS What's New and AWS Open Source Blog posts of those dates).

## How to Evaluate It

Apply the criteria of Module 07, AI Frameworks Overview, with these checks for a model-driven SDK and a managed gateway:

- Whether the task's flow can be left to the model, or needs the explicit control of a graph because runs must be reproducible or audited.
- The limits on every loop and swarm: steps, handoffs, timeouts, and repeated handoffs, set to values the task can justify.
- Traces that show each model call and each tool call with its arguments, exported in a format your observability stack reads.
- Where tool permissions are enforced. A policy at a gateway or in an executor in front of the tools holds when the model misbehaves; a rule in the system prompt does not.
- The AWS coupling: IAM, the managed runtime, and hosted memory are convenient on AWS and become migration work elsewhere.

## How to Leave It

The model-driven core is small: a model, a prompt, tools, and limits, which any SDK or a hand-written loop like the sketch above can host. The tools are the larger asset, and exposing them over MCP, whether through the gateway or as standalone servers, keeps them usable from any framework. Policies written in Cedar move with an open language and an open evaluator, though the gateway that enforces them would need a replacement. Keep conversation and agent state in a store you control or export it on a schedule, since a hosted memory service holds it in the vendor's format.

## Key Takeaways

Strands is a model-driven agent SDK, open-sourced by AWS in May 2025: an agent is a model, a system prompt, and typed tools, and the loop lets the model choose each next step until it answers or hits a limit.

Model-driven and graph-driven designs trade adaptability for predictability. Varied requests where a detour is cheap suit the first; audited workflows that must follow fixed steps suit the second.

Strands 1.0 added agents as tools, swarms that hand work between peer agents under explicit limits, graphs with conditional edges, and handoff to a person.

AgentCore Gateway and Policy put tools and permissions outside the agent: one MCP endpoint for many tools, and a Cedar policy checked on every tool call before it runs, for agents built with any framework.

Keep the loop small, the tools behind MCP, the policies in an open language, and the state in your own store, and leaving costs little beyond the gateway itself.
