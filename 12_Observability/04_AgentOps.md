# AgentOps: Operations for AI Agents

## What is AgentOps

AgentOps is a maturing discipline that combines DevOps and MLOps practices for AI agent systems. It addresses the unique challenges of operationalizing systems where behavior is determined by code and by the model, prompts, tools, and dynamic context.

**Evolution:** DevOps in the 2000s took code to deployment, MLOps in the 2010s took models to production, LLMOps in the early 2020s took LLM APIs into applications, and AgentOps from 2024 takes agents into autonomous systems.

**How AgentOps differs from MLOps.** The unit being operated changes from a model file to a model wrapped in prompts and tools, and every practice downstream changes with it.

| Aspect | MLOps | AgentOps |
|---|---|---|
| Artifact | Trained model | Agent (model + prompt + tools) |
| Behavior | Deterministic inference | Stochastic reasoning loops |
| Debugging | Single input and output | Multi-step traces |
| Metrics | Accuracy, latency | Session success, task completion |
| Rollback | Model version | Prompt + tools + guardrails |

## Agent Lifecycle

**Plan:** Defining scope (tasks, tools, guardrails), architectural decisions (Single vs Multi-Agent, model selection, tool design, memory strategy).

**Build:** Prompt engineering and iterations, tool implementation, integration testing, safety testing. Version control: prompts as code (git-versioned), tool configurations, guardrail rules.

**Evaluate:** Pre-production evaluation (benchmark datasets, red teaming, edge case testing, regression testing). Evaluation dimensions: task success rate, safety compliance, response quality, tool usage accuracy.

**Deploy:** Deployment strategies (canary releases, A/B testing, shadow mode, gradual rollout). Infrastructure: scaling configuration, rate limiting, failover setup.

**Monitor:** Real-time observability (session tracking, error detection, anomaly detection, cost monitoring). Alerting: guardrail violations, error rate spikes, latency degradation, cost overruns.

## Key Metrics for AgentOps

**Session-Level:** Session Success Rate, Session Duration, Turns per Session, Abandonment Rate. None of them has a universal target. A short session can be a fast answer or a user who gave up, and a long one can be a hard task going well, so baseline each metric per intent from your own traffic and alert on movement against that baseline. Abandonment needs the most care, since a user who got the answer and left looks the same in the logs as one who gave up: audit a random sample of abandoned sessions to estimate the share that were successes before setting an alert threshold. Session success needs a written definition checked against a sample of human-reviewed sessions, because "no complaint" and "task done" produce different rates. Module 11, Data Validity and Uncertainty, gives the audit procedure for behavioral signals.

**Token & Cost:** Tokens per Task (optimize through prompt optimization), Cost per Task (model selection, caching), Token Efficiency (useful/total), Cache Hit Rate (semantic caching).

**Tool Usage:** Tool Call Accuracy, Tool Failure Rate, Tool Relevance, Unused Tools. Set thresholds per tool from a baseline: a 5% failure rate is alarming for a database lookup and ordinary for a flaky external API.

**Safety & Guardrail:** Guardrail Trigger Rate, False Positive Rate, Safety Violation Rate, PII Leak Rate. Violations and PII leaks have a target of zero, and each one is an incident. Trigger and false-positive rates depend on the traffic and the policy, so baseline them per policy.

**Agent-Specific Quality:** **Loop Detection Rate**, how often agents get stuck in repetitive cycles (same tool, same args, same error), baselined per intent like the session metrics. **Decision Quality**: correctness of intermediate steps, not just the final output (did the agent choose the right tool, formulate the right query, interpret the result correctly?). **Planning Efficiency**: ratio of useful actions to total actions (an agent that reaches the goal in 5 steps is more efficient than one that takes 15 with 10 wasted steps; target varies by task complexity). These three metrics complement Session Success Rate: a session can "succeed" through an inefficient or fragile path that will not generalize.

## Agent Tracing

Agent trace includes: Session metadata (ID, user, timestamp, context), LLM calls (each request with input/output), Tool calls (tools with parameters), Retrieval events (what was retrieved for RAG), Guardrail checks (which checks triggered), Timing data (latency of each step).

**Structured Logging:**

Required fields: session_id, trace_id, span_id, agent_id, timestamp, event_type.

Contextual fields: user_id, task_type, model, tokens_in, tokens_out, latency_ms, success.

## Tool Categories

Agent observability tools fall into four categories. The products named are dated examples, because this market saw acquisitions, license changes, and maintenance-mode announcements through 2025 and 2026 (Module 12, Tracing and Logging).

**Tracing and evaluation platforms** record multi-step traces, manage datasets, and run evaluations. Framework-native platforms such as LangSmith integrate most deeply with their own framework. Open-source platforms such as Langfuse and Arize Phoenix can be self-hosted for data-residency and budget reasons. Evaluation-centered platforms such as Braintrust add **merge-blocking quality gates**: a pull request is blocked when evaluation quality drops below a threshold, which puts evaluation directly into CI/CD.

**Evaluation frameworks for agents** score the reasoning process as well as the output. DeepEval, an open-source framework, offers plan-quality and plan-adherence metrics: is the agent's plan reasonable, and did the agent follow it? These catch agents that reach correct results through unreliable paths.

**Framework-native debuggers** show one framework's execution in its own terms. LangGraph Studio visualizes graph execution, with state inspection at each node and time-travel replay from any checkpoint. CrewAI's built-in traces show delegation between agents, tasks completed, tools used, and tokens consumed. AG2, the fork that original AutoGen developers started in November 2024, continued the AutoGen 0.2 line and kept its runtime logging, which records each model call with its request, response, and cost in SQLite or a log file (AG2 documentation, "Runtime Logging with AG2"). Microsoft's AutoGen 0.4 was a separate rewrite, and Microsoft archived AutoGen in October 2026.

**Session replay tools** such as AgentOps.ai record whole agent sessions with tool calls, cost, and multi-agent tracking, and attach to an application with a few lines of setup.

### Choosing an Observability Tool

The right tool depends on the agent framework, the deployment model, and whether self-hosting is required. Prefer tools that ingest OpenTelemetry, so the instrumentation survives a change of tool.

| Need | Kind of tool | Dated examples |
|------|--------------|----------------|
| LangChain or LangGraph users | Framework-native platform and debugger | LangSmith, LangGraph Studio |
| Data residency or a limited budget | Self-hosted open-source platform | Langfuse, Phoenix |
| Visibility into delegation between agents | Framework-native traces exported to a platform | CrewAI traces, AG2 logging |
| RAG-heavy systems | Platform that traces and scores retrieval steps | Phoenix |
| Quick agent debugging | Session replay | AgentOps.ai |
| Evaluation gates in CI | Evaluation-centered platform | Braintrust |

## Automation Pipeline

**CI/CD for Agents:**

Prompt Testing: prompt syntax, injection vulnerability scan, regression tests.

Tool Testing: unit tests for each tool, integration tests, error handling tests.

Agent Testing: end-to-end scenarios, benchmark datasets, red team tests.

Deployment: canary deployment, shadow mode verification, gradual rollout.

**Continuous Evaluation:**

Scheduled evaluations: daily regression tests, weekly benchmark runs, monthly red team exercises.

Triggered evaluations: after each prompt change, after tool updates, after model updates.

## Incident Response for Agents

**Typical incidents.** Each common agent incident has a default first response that buys time before the root cause is known.

| Incident | First response |
|---|---|
| Prompt leak (system prompt in responses) | Immediate rollback |
| Tool abuse (anomalous tool usage) | Rate limit and investigate |
| Safety violation (harmful content) | Block and review |
| Cost spike (10x+ cost increase) | Throttle and audit |
| Hallucination surge (grounding score decline) | Shadow mode, then fix |

**Runbook structure:** Detection (how to detect), Triage (severity assessment), Mitigation (immediate actions), Resolution (long-term fix), Post-mortem (root cause analysis). Module 13, Reliability Engineering for Agents adds the reproducibility bundle, the owners to name before an incident, and runbooks for provider failure, credential expiry, data leakage, runaway cost, and incompatible upgrades.

## Multi-Agent Observability

Single-agent tracing is straightforward, one trace, one span tree. Multi-agent systems produce trace forests: multiple interleaved traces where causality crosses agent boundaries. Debugging "why did the system give a wrong answer?" requires understanding which agent made the wrong decision and what information it had when it decided.

**Cross-agent communication traces.** Each inter-agent message (handoff, delegation, result return) should be a span that links the sender's trace to the receiver's trace. The parent-child span relationship crosses agent boundaries: Agent A's "delegate_to_B" span is the parent of Agent B's root span. This creates a unified trace tree across agents. LangSmith and Langfuse support this through trace correlation IDs.

**Delegation chain visualization.** In a hierarchical multi-agent system, a task may be delegated through 3-4 levels: Orchestrator, then Research Manager, then Web Search Agent, then URL Fetcher. Each level adds latency and token cost. Visualizing the delegation chain reveals: which agent consumed the most time (bottleneck identification), which agent consumed the most tokens (cost optimization target), where errors originated and how they propagated (root cause analysis). CrewAI's built-in delegation tracking provides this natively; for LangGraph and custom systems, implement explicit delegation logging.

**Agent-level metrics comparison dashboard.** A side-by-side view of all agents in the system: success rate per agent, average latency per agent, average token cost per agent, error rate per agent. This immediately reveals imbalances: if the security review agent takes 30 seconds while the style review agent takes 2 seconds, you know where to optimize. If one agent's error rate spikes, you know which agent to debug first.

## Knowledge Base Freshness Monitoring

RAG systems degrade silently when the knowledge base becomes stale. If the product pricing changed last week but the indexed documents still show old prices, the agent confidently gives wrong answers, and no error is logged.

**Document staleness detection.** A document's age says little, since a stable policy can stay correct for years. The useful signal is the gap between the source's current revision and the revision in the index, per document class, compared with a freshness objective: the longest acceptable delay between a change at the source and its visibility in answers. Canary edits made at the source and timed until answers reflect them measure that delay end to end. Alert when a class's lag exceeds its objective, when documents removed at the source still appear in the index, and when new documents arrive more slowly than the source produces them, which usually means a broken ingestion pipeline. Module 06, Knowledge Ingestion and Lifecycle sets out the objective and the reconciliation that repairs drift.

**Retrieval coverage metrics.** Track the share of user queries for which retrieval returns nothing relevant, which points to topics users ask about that the knowledge base does not address. Similarity scores make a weak proxy, because their scale depends on the embedding model and the query, so a fixed score threshold flags some answerable queries and passes some unanswerable ones. Calibrate the threshold on a labeled sample of production queries, each judged answerable from the knowledge base or not by a person or a judge whose error was measured, and set the alert level from that sample's history rather than from a fixed percentage. Log these "no-good-result" queries and review them weekly to identify content gaps.

**Knowledge gap identification.** Cluster the "no-good-result" queries by topic. If 50 users asked about "return policy for electronics" and the knowledge base has no document covering this, that is a content gap that directly impacts agent quality. Automated gap detection: embed the "no-result" queries, cluster them, and generate a weekly report of topic clusters ranked by query volume. This transforms observability data into specific content fixes.

## Agent Health Scoring

As agent fleets grow, individual agent monitoring becomes impractical. An aggregate health score, a single number that captures whether an agent is performing well, enables fleet-level management.

**Composite health metric.** Combine four dimensions into a 0-100 score: success rate (weight 40%, the agent completes tasks successfully), efficiency (weight 20%: tasks completed within expected token/time budgets), cost (weight 20%: cost per task relative to baseline), safety (weight 20%: guardrail violations, PII leaks, policy breaches). Each dimension is normalized to 0-100, then weighted. Safety also works as a gate outside the average: any guardrail violation, PII leak, or policy breach turns the agent red and opens an incident whatever its score, because at a 20% weight an agent with perfect scores elsewhere and a PII leak would still score 80. The cut-off scores for investigation are a team's convention, set from each agent's own history, and paging works better on how fast an agent spends the error budget of a service level objective than on a fixed score (Module 13, Reliability Engineering for Agents). Failover belongs to conditions a backup was tested for, because a backup that cannot call the same tools under the same policy cannot take over the work.

**Traffic-light dashboard for agent fleets.** Green means healthy with no open safety incident, yellow means degrading and due for investigation within a working day, and red means failing and investigated at once, with the score bands set from the fleet's own history. For a fleet of 20 agents, a single dashboard with 20 traffic lights provides instant operational awareness. Drill-down into any red/yellow agent shows the contributing factors (which dimension is pulling the score down).

**Health score trends.** A declining health score over time (e.g., 85, then 75, then 65 over 3 weeks) signals gradual degradation: perhaps the model provider's behavior changed, or the knowledge base became stale, or the user query distribution shifted. Trend alerts catch slow degradation that point-in-time metrics miss.

## Instrumentation and Alert Thresholds

**Basic Observability Integration:**

Tools attach in one of three ways. An SDK can patch the model client and intercept every call, as AgentOps.ai's two-line setup does. A framework can send events to a callback, as LangChain does for LangSmith. Or decorators on your own functions can open spans, as Langfuse's `observe` decorator does. Whichever you choose, the result should be one trace per session that records model calls, tool calls with parameters and results, errors, and cost, and that can reproduce the run.

**What to record per session:**

The session is the right unit, not the individual call, because an agent that solves a task in three calls and one that thrashes for twenty both look fine at call granularity. Record the session identifier, start and end time, a success flag, the count of model calls and tool calls separately, input and output tokens, and cost derived from the last two.

Aggregate that into five figures: success rate, mean duration, mean calls per session, total cost, and how often a guardrail fired. Mean calls per session is the leading indicator of a regression that has not yet become a failure, since an agent usually starts looping before it starts erroring.

**Where to set the thresholds:**

Three alerts are worth the noise they generate. A success rate that falls below its per-intent baseline by more than its normal variation means the agent is failing more often than it used to. A guardrail trigger rate well above its per-policy baseline means the agent is routinely attempting things it should not, which is a prompt or permission problem rather than a guardrail success. And a budget overrun on the session cost catches infinite loops before the invoice does. Route them to a channel a human reads, not only to a log.

**Continuous Evaluation Pipeline:**

Test cases define input data, expected results, and success criteria. The evaluator runs the agent on each case and collects results: actual output, invoked tools, iteration count, success flag, errors, and execution time. The summary aggregates results: total count, passed/failed, pass rate, average time, and error list. CI/CD integration runs evaluation automatically on changes. If the pass rate falls below the previous release's on the same cases by more than the gap between two runs of an unchanged configuration, deployment is blocked and manual review is required.

## Key Takeaways

- **AgentOps is a distinct discipline from MLOps.** The artifact is an agent (model + prompt + tools), behavior is stochastic, debugging requires multi-step traces, and rollback involves prompt + tools + guardrails, not just a model version.

- **Session-level metrics matter more than request-level metrics.** Session success rate, turns per session, abandonment rate, and loop detection rate capture the user experience that per-call metrics miss. None has a universal target: baseline each per intent from your own traffic, and audit a sample of abandoned sessions, because users who leave with their answer look like users who gave up.

- **Multi-agent observability requires cross-agent trace linking.** Each inter-agent message should be a span connecting sender and receiver traces, creating a unified trace tree that reveals bottlenecks, cost distribution, and error propagation across agent boundaries.

- **Knowledge base freshness degrades RAG agents silently.** Revision lag measured against a freshness objective, retrieval coverage calibrated on labeled queries, and automated knowledge gap identification shorten the time an agent serves outdated or missing information with no error logged.

- **Agent health scoring enables fleet-level management.** A composite 0-100 score combining success rate (40%), efficiency (20%), cost (20%), and safety (20%) gives a traffic-light dashboard for an agent fleet, with bands set from the fleet's own history, and any safety violation turns an agent red whatever its score.

- **Incident response for agents requires specialized runbooks.** Prompt leaks, tool abuse, safety violations, cost spikes, and hallucination surges each demand specific detection, triage, and mitigation steps beyond traditional DevOps playbooks.
