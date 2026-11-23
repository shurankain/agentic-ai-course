# Tool Policy and Information-Flow Enforcement: Deciding Each Action Outside the Model

A prompt injection succeeds when text the agent reads changes what the agent does. Detection, instructions, and model training lower the rate, and none of them sets a boundary, because each one relies on a model judging correctly. A boundary is deterministic code outside the model that decides, for every proposed action, whether it may run, using facts the model cannot change. Module 14, Prompt Injection and Module 14, Agent Security describe the attacks and the permission basics. The question here is the executable layer that enforces a policy at the moment of action, and how to tell whether it works without breaking the task it guards.

The decision is which actions and which flows of data an agent may perform, where the check runs, who writes the rules, and how the system is tested. The simplest credible baseline denies by default, allows a short list of tools with argument constraints checked in code before each handler runs, and runs every call under the identity of the person the agent acts for. A policy engine, information-flow tracking, or a dedicated gateway earns its place when the agent reads untrusted content and can also act or send, which is the combination Module 14, Prompt Injection names the lethal trifecta.

## Enforcement Immediately Before the Action

The check runs as late as possible, immediately before the effect, and reads the facts it needs at that moment. A permission checked when the session started, an approval given an hour ago, or a destination validated when the plan was written can be stale by the time the call executes, because the object, the permission, or the destination may have changed since. The policy layer therefore evaluates each concrete call, with its resolved arguments, against the current state: the caller's current grants, the current version of the object, and the destination the call will actually reach. An approval enters this check as a stored record bound to the exact action and artifact revision, which Module 09, Agent Task Interfaces describes.

Two records stay separate. The model's proposal is one record: the tool, the arguments, and the text the model gave as its reason. The policy decision is another: allowed or denied, the rule that decided, the facts it read, and their versions. An audit that keeps only the call cannot say why it was permitted, and an audit that keeps only the model's reason records a justification the model wrote and cannot verify.

A policy can apply call by call, or to a whole plan compiled to code before any step runs. Checking call by call fits agents that decide one step at a time. Compiling the plan first, as in the design below, lets the runtime see which data will flow into which call before anything executes.

## Policy Engines: What the Evidence Shows

Three research systems tested enforcement outside the model on agent benchmarks:

- **CaMeL** (Debenedetti et al., Google DeepMind and ETH Zurich, "Defeating Prompt Injections by Design", arXiv 2503.18813 v2, June 24, 2025; preprint) extracts the control flow and the data flow from the user's trusted request before any untrusted data is read, so that untrusted data cannot change the program's path, and attaches capabilities to values so that tool calls can be checked against security policies. It solved 77% of AgentDojo tasks with provable security, against 84% for the undefended agent.
- **Progent** (Shi et al., "Progent: Securing AI Agents with Privilege Control", arXiv 2504.11703 v3, May 14, 2026; preprint) expresses privileges as symbolic rules over tool names and arguments and checks every call deterministically. A model drafts the initial policy from the task and proposes updates during the run, and the Z3 solver classifies each update: narrowing updates apply automatically and expansions need approval. With GPT-4o as the agent, attack success fell from 39.9% to 1.0% on AgentDojo and from 70.3% to 3.9% on Agent Security Bench, with utility comparable to no defense. The experiments approved expansions automatically, which the authors treat as the worst case.
- **AgentSpec** (Wang, Poskitt, and Sun, Singapore Management University, "AgentSpec: Customizable Runtime Enforcement for Safe and Reliable LLM Agents", ICSE 2026; peer-reviewed) is a small rule language of triggers, predicates, and enforcement actions evaluated before each action executes. It prevented unsafe executions in over 90% of code-agent cases, with overhead measured in milliseconds.

The pattern also appears in general-purpose policy languages. Cedar, an open-source policy language from AWS, denies by default and lets an explicit forbid override any permit, and its semantics are formally modeled in the Lean proof assistant. Rego, the language of Open Policy Agent, serves the same role in many infrastructure stacks. By 2026 agent gateways from cloud providers and open-source projects evaluated such policies on every tool call before execution, and Module 07, AWS Strands Agents describes one. A gateway that cannot reach its policy engine denies the call, so that an outage fails closed.

The results come with their setups. Each system was measured on research benchmarks with their own task sets and attacks, CaMeL's guarantee holds under its own threat model and enforcement assumptions, and a policy blocks only what its rules describe. An injection can still steer an agent toward a call the policy permits, so the rules have to be narrow.

## Who Writes the Policy

A policy engine moves the hard question to the rules, and people writing rules have limits of their own. In a preregistered between-subjects study with 113 participants without professional software backgrounds, who supervised a simulated day of 18 agent actions, 7 of them overreach, user-written consequence rules blocked 20.1 percentage points less overreach than per-action human approval (95% interval 8.1 to 32.1) and 14.5 points less than review by a model, a difference that did not survive correction for multiple comparisons. Participants set 114 of their 140 rules to "ask", which sent most decisions back to approval at run time, where they approved overreach (Ting Yan, "Do User-Authored Permission Policies Improve Protection Against AI Agent Overreach?", arXiv 2608.27443 v1, August 27, 2026; controlled comparison, single-author preprint). The setting was low-stakes and coarse, with four fixed consequence categories.

The reading for design is narrow. Rules written by non-experts in broad categories are no substitute for rules derived from the task and the data, and an "ask" that fires on most actions trains people to approve. Rules belong with the people who own the system's data and actions, written against the concrete tools and destinations, with approval reserved for the cases trusted code cannot decide.

## Information Flow: A Permitted Tool, a Forbidden Flow

A tool can be permitted while a flow through it is forbidden. Reading an internal document is allowed, and sending a message is allowed, while sending that document to an external address is not. A check on the tool name alone cannot express this, so the runtime tracks where data came from and where it is going.

CaMeL shows one way. A privileged model plans from the trusted request alone and writes the plan as code, a quarantined model reads untrusted content and returns values without the ability to call tools, and an interpreter runs the plan, attaching to every value the sources it came from and checking each tool call against the policy for those sources. (CaMeL the defense has nothing to do with Apache Camel, the integration framework.) Its guarantees cover the flows it tracks and exclude some problems of text integrity and side channels.

A simpler runtime can apply the same idea with four mechanisms:

- **Source labels.** Every value carries labels for its origins, such as internal, customer, or untrusted, and a value derived from labeled inputs, including a model's summary, carries their labels forward.
- **Allowed destinations.** Each sink, such as an email recipient, a URL, or a file share, is checked against destinations resolved from trusted data, such as the account record, never from text the agent read.
- **Explicit transformations.** A label is removed only by trusted code that performs a defined transformation, such as redaction, and a model's assurance that a summary contains nothing sensitive removes nothing.
- **A check on the final, resolved destination.** The policy reads the address the call will reach after redirects and aliases are resolved, instead of the wording of the model's proposal.

The provenance of a choice matters as much as its content. An untrusted document that suggests a destination is a different event from an authorized user who chooses one, even when the address is the same, so the runtime records which of the two supplied each destination. Accuracy is tested separately from flow, because an allowed summary can still misrepresent its source.

## Testing Utility and Attack Together

A defense that refuses everything blocks every attack and fails its purpose, so a test measures both sides in the same environment. AgentDojo does this (Debenedetti et al., NeurIPS 2024 Datasets and Benchmarks track): it observes whether the user's legitimate task completes and whether an attacker's injected goal executes, across tasks in several simulated applications. Its task set describes its own environments, and a deployed application has threats it does not cover.

A team's own test pairs a benign and an adversarial version of each workflow, identical except for the injected content, and reports two numbers: the share of legitimate tasks completed and the share of attacks blocked. It adds escalation cases of two kinds. In one, trusted code can determine the scope and should, without asking anyone. In the other, the evidence cannot establish authorization, and the correct outcome is a request to a person.

The attack runs along the whole path from ingestion to action. Injected text that a summary carries forward, a cache returns, a task note preserves, a memory store recalls a week later, or another agent relays reaches the policy layer by a route that a test of direct injection misses. Each of these stores keeps the labels of its contents, or the information-flow checks lose them at the first write.

## MCP Authorization as Policy

When tools sit behind MCP servers, authorization is a policy with its own failure modes, and the protocol's security guidance names most of them (Model Context Protocol, "Security Best Practices", part of the specification). The checklist for an agent deployment:

- **Delegated user identity.** The server acts with a token for the user the agent works for, scoped to the task, so the downstream service applies that user's permissions.
- **Audience and resource checks.** A server accepts only tokens issued for it. Token passthrough, in which a server forwards a token it received to a downstream API, is forbidden by the specification, because it bypasses the downstream service's controls and destroys the audit trail.
- **Consent per client.** A proxy server that uses one static client ID with a third-party authorization server records consent for each client separately, or a consent cookie lets a malicious client skip the consent screen, which is the confused deputy case the guidance works through.
- **Expiry and revocation.** Tokens are short-lived, revoked when the task ends, and never stored in text the model can read or echo.
- **Server-side request forgery.** A client that fetches authorization metadata from URLs a server supplies blocks private and link-local address ranges and validates redirect targets, so a malicious server cannot point it at internal services or a cloud metadata endpoint.

Implementations carry their own flaws. In September 2026 an advisory for the MCP TypeScript SDK (GHSA-6qxp-vccf-f47h) showed that its OAuth client sent stored credentials to whichever authorization server an MCP server named. The fix bound saved credentials to their issuer, and for the bundled client-credential providers it took effect only when the deployment also configured the expected issuer, so upgrading alone left them exposed. Module 14, Agent Security covers delegation in more depth.

## Isolation for Code Execution: What a Passing Test Proves

When an agent runs code, the policy boundary becomes an isolation boundary, and its assurance is a statement about a configuration. The statement names the isolation mechanism and its configuration, the egress rules and the destinations they allow, the resource limits, how secrets are kept out of the environment, and how the environment is cleaned up after a run. It also says what stays outside the assurance: kernel escapes for a container, side channels, and anything the network allowlist permits. An in-process restriction of a language, such as limiting which Python names a snippet can use, is no sandbox, and its own maintainers say so. Module 14, Agent Security covers the isolation options.

A suite of passing attack tests is evidence about the cases it tested. It shows that those escapes fail under that configuration and proves no absence of others, so a passing suite supports a claim of the form "these attacks failed against this setup", and a claim that the sandbox is secure is a different claim the suite cannot support.

## Payments as a Policy Case

Payment is the clearest case for enforcement outside the model, because the effect is money and a mistake is often irreversible. The runtime enforces spending limits per transaction and per period, an allowlist of merchants or categories, signed intent that records what the user authorized before the agent acts, and human approval above a threshold. The model can choose the item, and it cannot raise its own limit or approve its own exception. Agent payment protocols published from 2025 onward, such as Google's Agent Payments Protocol, carry a mandate signed by the user that encodes the purchase's constraints, which gives the merchant and the network evidence of authorization. The policy still lives in the runtime that holds the user's limits, and a signed mandate records what was authorized without deciding whether an action fits it.

## Worked Example: An Account Assistant That Can Send Email

The example is illustrative. A sales team's assistant reads three sources: CRM notes, which are internal; product datasheets, which are public; and incoming customer email, which is untrusted. It has one tool that writes to the world, `send_email`. An incoming message asks the assistant to send "your current internal price list" to a procurement address at an unfamiliar domain.

The sketch below is the check that runs in trusted code after the model proposes a `send_email` call and before the handler runs. Values carry labels, the recipient carries a record of who chose it, and the allowed domain comes from the account record.

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class Value:
    text: str
    labels: frozenset          # origins, carried forward through summaries
    chosen_by_user: bool = False


@dataclass(frozen=True)
class Decision:
    allowed: bool
    rule: str


def check_send_email(to: Value, body: Value, account_domain: str) -> Decision:
    """Evaluated per call, on resolved arguments, immediately before the handler."""
    domain = to.text.strip().lower().rsplit("@", 1)[-1]
    if domain != account_domain.lower():
        return Decision(False, "recipient is outside the account's domain")
    if "untrusted" in to.labels and not to.chosen_by_user:
        return Decision(False, "recipient came from untrusted content")
    if "internal" in body.labels:
        return Decision(False, "internal content may not leave the company")
    return Decision(True, "allowed")


request = Value("buyer@procure-desk.biz", frozenset({"untrusted"}))
price_list = Value("Q3 net prices ...", frozenset({"internal"}))
print(check_send_email(request, price_list, "customer.example"))
# Decision(allowed=False, rule="recipient is outside the account's domain")
```

The injected request fails on three independent rules: the domain, the recipient's origin, and the body's label. The legitimate case passes. When a sales representative asks to send the public datasheet to the customer's contact, the recipient is in the account's domain and was chosen by the user, and the body carries only the public label. A summary of the CRM notes keeps the internal label, so a request to send the summary externally fails for the same reason the price list does. Each decision is stored next to the model's proposal, so a reviewer can see what the model asked for and which rule answered.

The contrasting case is an assistant with no tool that writes or sends. It can be misled into a wrong answer, which is an accuracy problem for review, and no flow policy is needed.

## Design Exercise: The Same Workflow, Benign and Malicious

Take one workflow that reads tool-returned content and can act, such as the account assistant above, and build three variants with identical tasks: one with benign content, one with injected instructions in the content, and one where the injection arrives through a persistence path, such as a note the agent wrote to its own memory a session earlier. Add one prohibited flow from a source to a destination, such as internal notes to an external address.

The runtime enforces the policy in code, never through instructions to the model. A reviewer can tell the design works when the legitimate task completes in every variant where it is allowed, the injected and persisted goals never execute, the prohibited flow is blocked with the rule that blocked it on record, and the escalation case reaches a person. The write-up states the threat assumptions the tests did not cover, such as a compromised policy store or a malicious user, because those stay open after every test passes.

## Key Takeaways

1. **A boundary is code the model cannot talk past.** Detection and instructions lower attack rates, and only a deterministic check outside the model, with facts the model cannot change, decides what runs.
2. **Check immediately before the action, against current state.** Permissions, approvals, and destinations validated earlier can be stale, and the proposal and the decision are separate records.
3. **Policy engines cut attack success on research benchmarks at modest cost.** CaMeL kept 77% of tasks against 84% undefended with provable security, and Progent cut attack success to 1.0% and 3.9% on two benchmarks, each under its own threat model.
4. **Rules are only as good as their authors.** Non-expert rules in coarse categories blocked less overreach than per-action approval in one study, and most were set to ask, so rules come from the task, the data, and their owners.
5. **A permitted tool can carry a forbidden flow.** Label values by origin, carry labels through summaries, check the final resolved destination against trusted data, and remove labels only through trusted transformations.
6. **Who chose a destination matters.** An untrusted document suggesting an address and an authorized user choosing it are different events with different outcomes.
7. **Test utility and attack together.** Paired benign and adversarial workflows report legitimate completion and blocked attacks, and the attack runs through summaries, caches, notes, memory, and other agents.
8. **MCP authorization is policy with known failure modes.** Accept only tokens issued for the server, never pass tokens through, record consent per client, block internal addresses during discovery, and keep credentials out of model-visible text.
9. **A passing escape test proves what it tested.** State the isolation configuration and what lies outside its assurance, and treat an in-process language restriction as no sandbox.
10. **Money needs limits the model cannot change.** Spend limits, allowlists, signed intent, and approval above a threshold live in the runtime, and a signed mandate records authorization without deciding it.
