# Resource-Aware Optimization

AI agents consume significant resources: tokens, compute, time. In a production environment, uncontrolled consumption leads to:
- Unpredictable costs
- Quality degradation under load
- Poor user experience (latency)
- Rate limit exhaustion

Resource-aware optimization is a set of techniques for efficient resource utilization without sacrificing quality.

---

## Cost-Aware Routing

### Principle

Not all requests require the most powerful model. Smart routing directs requests to the optimal model based on the cost/quality ratio.

### Model Hierarchy

Production AI systems typically serve requests spanning a wide complexity range. The following hierarchy guides routing decisions, matching task complexity to the appropriate model tier minimizes costs while preserving quality where it matters.

| Tier | Use Case | Relative price, October 2026 |
|------|----------|------------------------------|
| Tier 1 (Economy, high-volume) | Simple tasks, classification, routing | About a twentieth of the standard tier |
| Tier 2 (Standard, balanced) | Most tasks | Baseline |
| Tier 3 (Premium, frontier) | Complex reasoning | About five times the standard tier |

The ratios held longer than any price, and the names change with every model generation, so look them up in the providers' current lineups. The tiers also overlap: in October 2026 Gemini 4 Argon, a frontier model, carried a standard-tier introductory price, exactly the kind of case a router keyed on price alone misclassifies.

### Routing Strategies

**Rule-based Routing:** Simple heuristics on query length and detected intent provide a fast, interpretable first pass. These rules handle the bulk of traffic and require no ML infrastructure.

| Condition | Route |
|-----------|-------|
| Query < 50 tokens | Tier 1 |
| Simple Q&A detected | Tier 1 |
| Code generation | Tier 2 |
| Multi-step reasoning | Tier 3 |
| User = Premium | Tier 2-3 |

**Classifier-based Routing:**
A trained classifier determines query complexity:
- Input: query text, user context
- Output: recommended tier
- Trained on historical data (quality vs model used)

**Cascade Routing:**
1. Try Tier 1
2. If confidence < threshold, retry with Tier 2
3. Escalate to Tier 3 if necessary

### What a production router actually looks like

The three strategies above are the textbook forms. In August 2026 Cursor published the design of the router it runs on live traffic, which is the first detailed public account of one, and it differs from the textbook in ways worth studying.

**It has two stages, not one.** The first is a complexity predictor called Compass, which scores each turn from 0 to 1 by predicting user satisfaction and keeps simple turns on a price-efficient path. Only complex turns reach the second stage, which classifies the turn against a taxonomy of **domains** (backend, database schemas, frontend), **tasks** (bug fixing, commands, testing), and **modifiers** (bounded edits, product questions, visual changes), then picks from a frontier pool using the current request, recent tool calls, and session context.

Splitting the decision matters because the two questions are different. The first stage is a closed question with a probability as its answer, which is the shape of the typed decision endpoints that six vendors shipped in October 2026; Module 08, Structured Output Techniques covers them and how to check their calibration before trusting a threshold. "Is this hard?" is cheap to answer and applies to everything. "Which model is best at this specific kind of hard?" is expensive and only worth asking for the minority of turns where it changes the answer.

**The training label comes from what the user did next.** Cursor derives the performance signal from the user's following action: moving on to a new task counts positive, correcting the agent counts negative. That label is combined with actual cost, computed from API pricing and observed token usage. The dataset spans hundreds of thousands of production turns. On calibration, turns in Compass's top range produced a positive signal 96% of the time against 71% in the bottom range. Both rates are measured against the signal Compass was trained on, so they show that the predictor tracks the proxy and leave open how well the proxy tracks correct work.

**Model switching is itself a cost.** Changing models mid-session can invalidate the prompt cache, so Cursor counts that in the cost function rather than treating models as free to swap. A router that ignores this will happily trade a cache hit worth more than the model-price difference it was optimizing for.

**Selection is a budgeted optimization, not a rule.** A model enters the candidate set when its observed uplift clears a one-sided threshold at roughly 75% confidence. An optimizer then chooses the traffic-weighted mix expected to deliver the largest gain while keeping average cost per turn inside the mode's budget.

Reported results: Auto Intelligence exceeded Fable-level satisfaction at **68% lower cost**, and Auto Balance beat Opus 4.8 at **41% lower cost** with satisfaction up 3% since launch. These are Cursor's own numbers with no independent replication, and satisfaction in them is the same next-action signal the router was trained to predict.

**The durable finding is that no single model won everywhere.** In Cursor's August 2026 per-task breakdown, Grok won on Git operations and routine database work, GPT-5.6 Sol on planning and codebase comprehension, Claude Opus on execution-heavy DevOps and performance work, and Claude Fable 5 on debugging and visual implementation, and the next model release can reorder that list. A leaderboard cannot show the pattern, because it reports one number per model across a task mix that is not yours.

### Reading these numbers honestly

The label is the weak point, and it is worth naming precisely. "The user moved on" measures the absence of immediate objection. It does not detect a latent defect, a security regression, or a wrong decision the human accepted without checking, and moving on can also mean the user gave up or finished the task by hand. A router trained on that signal optimizes for answers that look right at a glance, which is not the same target as answers that are right.

Cursor does track a delayed measure: its launch post lists keep rate, the share of agent-written code still in the codebase over time, among the metrics it has used to evaluate model launches and harness changes. The published router results report satisfaction alone. As of November 2026 this course found no published study that validates the inference behind the label, that a user who moves on without objecting was satisfied, against explicit ratings for LLM assistants.

The logs have a second gap. They hold an outcome only for the model the router chose, so an accepted answer from the cheap model says nothing about whether the expensive model would have done better on that turn, or worse. Comparing routes needs a small share of traffic routed at random with the choice probabilities logged, or an off-policy estimate computed from such logs. Li, Chu, Langford, and Wang showed the method on Yahoo front-page news recommendation (WSDM 2011, arXiv 1003.5956): replaying logs collected under uniformly random selection gave a provably unbiased offline estimate of a new policy, and the estimates agreed closely with online bucket tests of the same algorithms.

Cursor's task mix, prompts, tools, cache policy, and audience are also specific to a coding product, and the underlying data is not independently accessible. Treat the method as transferable and the percentages as theirs. Module 11, Data Validity and Uncertainty, gives the five steps that turn a proxy like this one into a checked label.

### The routing layer is changing hands

If you buy routing rather than build it, note who owns it. One routing layer was sold and another agreed to a sale in one quarter of 2026: SpaceX closed its acquisition of Cursor on August 14, and Stripe agreed on August 19 to acquire OpenRouter, which at the time routed more than 10 trillion tokens a day across over 400 models. Stripe's stated rationale, that tokens are "the central currency" of AI builders, turns routing into a metering and payments business. Both buyers pledged neutrality, and within two weeks of the Cursor close OpenAI announced it would cut Cursor off from its models. A router's model menu is therefore partly a function of its owner's contracts. Keep the routing policy, the taxonomy, and the evaluation data that drive it in your own hands, so that moving to another router, or to your own, is a configuration change.

### Building one: the parts you need

1. A taxonomy of the tasks your users actually bring, not a generic difficulty scale.
2. A versioned binding of model, prompt, tools, and harness. Changing any one of them invalidates the measurements.
3. An outcome label tied to an accepted result, with a stated understanding of what it fails to capture, audited on a random sample against explicit judgments or delayed outcomes such as reverts and reopened tasks.
4. Full cost, including retries, cache misses, tool latency, and human review time.
5. An exploration budget with the choice probabilities logged, because a router that only exploits will never discover that a new model is better, and its logs cannot compare routes it never took.
6. A decision log and a verified fallback path, so a routing failure is diagnosable and recoverable.

### The test that decides whether it pays

Take one task set and run it three ways: through a static frontier default, through a cheap default, and through the router. Compare success@1, review time, and cost per accepted result.

If routing does not move the quality-cost frontier once cache behavior and retries are accounted for, a separate control plane is not worth its complexity. This is the honest version of the question, and it is answerable in an afternoon. NVIDIA's NeMo Switchyard, an open router pairing a frontier planner with a smaller model for repetitive execution steps, deserves the same test: a cheap model that needs two extra retries loses on total cost, so the routing decision log matters as much as the routing policy.

---

## Token Budgeting

### Why a Token Budget Is Needed

Without controls, an agent can spend an unlimited number of tokens:
- Infinite reasoning loops
- Excessive context
- Repeated failed attempts

### Images in the Budget

Screenshots and page images can dominate an agent's budget. One 1920 by 1080 screenshot cost from 280 to 2,691 tokens across the major providers' documented settings in November 2026, so a 50-step computer-use run that keeps every screenshot carries tens of thousands of image tokens before any text. Count images with the provider's token-counting API, choose the resolution per task, and drop screenshots the agent has already acted on. Module 09, Multimodal Agents gives the figures by provider and setting.

### Budget Allocation Strategy

**Per-Call Context Budget (illustrative):**

| Category | Budget | Allocation |
|-----------|--------|------------|
| System prompt | Fixed | 500-1000 tokens |
| Retrieved context | Dynamic | 2000-4000 tokens |
| History | Sliding | Last N turns, max 2000 tokens |
| Generation | Capped | Max 1000 tokens of answer |
| Tool responses | Limited | 500 tokens per tool |

These allocations add up to roughly 6,000 to 9,000 tokens for one model call. A session multiplies that by its number of calls, 10 to 20 for a typical agent task and 50 to 100 for a refactoring session (see Agent Billing below), so cap the session separately in tokens or cost. A reasoning model's thinking counts toward its output limit, so a 1,000-token generation cap leaves it little or no room to think: give thinking its own budget.

**Adaptive Budgeting:**
- Start with a minimal budget
- Increase as needed
- Hard cap to protect against runaway

### Token Budget Enforcement

**Pre-generation:**
- Check: is there enough budget for the request?
- Truncate context if it exceeds the limit
- Warn or block if critical

**Post-generation:**
- Track actual consumption
- Update remaining budget
- Alert when approaching the limit

---

## Caching Strategies

### Semantic Caching

Traditional exact-match caching is inefficient for LLMs: identical queries are rare. Semantic caching uses embeddings to find similar queries.

**How it works:**
1. Receive query
2. Compute embedding
3. Search cache for close embeddings (cosine > threshold)
4. If found: return cached response
5. Otherwise: call the LLM, store in cache

**When effective:**
- FAQ-style queries
- Repeated patterns
- Stable knowledge base

**When NOT effective:**
- Highly personalized responses
- Time-sensitive data
- Creative tasks

### Response Caching Tiers

Not all cached data has the same freshness requirements. A tiered strategy assigns different time-to-live (TTL) values based on data stability, balancing cache efficiency against staleness risk.

| Tier | TTL | Invalidation | Use Case |
|------|-----|--------------|----------|
| Hot | 1 hour | On update | Frequent queries |
| Warm | 24 hours | Daily | Stable data |
| Cold | 7 days | Manual | Reference data |

### Prompt Caching (Provider Feature)

Major providers cache a repeated prompt prefix, such as the system prompt, the tool descriptions, and the shared context, and bill the cached tokens at a fraction of the normal input price. Some apply caching automatically to long prompts and others need explicit cache markers, and the discounts, minimum lengths, and cache lifetimes differ by provider and change between releases.

### KV-Cache Management for Multi-Turn Agents

Prompt caching becomes especially powerful in multi-turn agent sessions where the same system prompt, tool descriptions, and base context repeat across every LLM call. The key architectural principle: **place static content at the start of the context, dynamic content at the end.**

**Why order matters:** Providers cache the KV-cache for the prefix of the prompt (the identical initial portion). If the first 10K tokens are the same system prompt + tool descriptions across all calls in a session, that prefix is computed once and reused. Dynamic content (user message, tool results, conversation turns) goes after the cached prefix.

**What it is worth.** Cached input is discounted heavily rather than marginally, which is why prompt order is an architectural decision and not a micro-optimization. Anthropic and OpenAI both publish substantial cache discounts. Module 17, Inference Cost Optimization explains how the discount, the minimum prefix length, the cache lifetime, and the write premium decide whether caching pays on a session, and the current values live on each provider's pricing page. Those values move, and the rule that static content goes first does not.

**Agent identity stability:** Beyond cost savings, this pattern ensures that the agent's "identity" (system prompt, role, constraints) is always processed identically, reducing behavioral variance across turns. The static prefix is a stable foundation, while dynamic content varies naturally.

**Implementation:** Structure every LLM call as: `[system prompt] + [tool descriptions] + [memory/context] + [conversation history] + [current message]`. The first two blocks are fully cacheable. See Module 02, Context Engineering for the broader WSCI framework.

---

## Exception Handling

### Graceful Degradation

When errors occur, the system should degrade gracefully rather than fail completely.

**Degradation Levels:** A well-designed system defines explicit levels so the team knows exactly what happens at each failure severity and the system degrades predictably rather than failing unpredictably.

| Level | Trigger | Behavior |
|-------|---------|-----------|
| Normal | Everything operational | Full functionality |
| Degraded | Model timeout | Fallback model |
| Limited | API unavailable | Cached responses only |
| Minimal | Critical failure | Static responses |

### Retry Strategies

Different error types call for different retry approaches. Aggressive retries on rate limits waste quota, while a single retry on a transient timeout may recover a read quickly. A timed-out write is different: it may already have taken effect, so check its outcome before any retry (Module 03, Tool Use). The strategy should match the error's likely cause and expected duration.

| Error Type | Strategy | Max Retries |
|------------|----------|-------------|
| Rate limit | Exponential backoff | 5 |
| Timeout on a read or idempotent call | Immediate retry | 2 |
| Timeout on a write | Check the outcome, retry only if it did not apply | 1 |
| Server error | Backoff + fallback | 3 |
| Invalid response | Re-prompt | 2 |

**Exponential Backoff:**
- Retry 1: wait 1s
- Retry 2: wait 2s
- Retry 3: wait 4s
- Retry 4: wait 8s
- Give up or fallback

### Circuit Breaker

A pattern for protection against cascading failures:

| State | Behavior |
|-------|-----------|
| Closed | Normal operation |
| Open | Fail fast, no calls |
| Half-Open | Test calls to check recovery |

**Transition rules:**
- Closed to Open: N failures in M seconds
- Open to Half-Open: After cooldown period
- Half-Open to Closed: Success in test call
- Half-Open to Open: Failure in test call

---

## Prioritization in Multi-Agent Systems

### Resource Contention

When multiple agents compete for resources:
- API rate limits
- GPU compute
- Memory
- Token budget

### Priority Queue

When multiple agents compete for limited resources, a priority system ensures that critical user-facing work is never starved by background processing. The following tiers provide a practical starting point: tune the boundaries based on actual workload distribution.

| Priority | Criteria | Resources |
|----------|----------|-----------|
| Critical | User-facing, real-time | Guaranteed allocation |
| High | Important workflows | Preemptive access |
| Normal | Background tasks | Fair share |
| Low | Batch processing | Best effort |

### Fair Scheduling

**Round Robin:**
- Each agent receives an equal slice
- Simple, but does not account for importance

**Weighted Fair Queuing:**
- Agents have weights
- Distribution proportional to weights

**Priority + Fair Share:**
- Guaranteed minimum for all
- Excess capacity allocated by priority

---

## Rate Limiting

### Token-based Rate Limiting

Rate limits prevent runaway costs and ensure fair resource distribution. Three complementary limits (per-call, per-minute, and daily budget) provide defense in depth against both burst traffic and sustained over-consumption. The illustrative values below fit together: the per-minute token limit matches 60 calls at about the per-call budget of the table above, and the daily cap is what bounds spend, since at an illustrative $0.05 a call it allows about 2,000 calls, roughly half an hour at the peak rate.

| Resource | Limit | Window |
|----------|-------|--------|
| Tokens per call | 9,000 | Per request |
| API calls | 60/min | Rolling |
| Tokens | 500K/min | Rolling |
| Cost | $100/day | Daily reset |

### User-level Limits

Different user tiers warrant different resource allocations, aligned with the business model and SLA commitments. These limits should be tuned based on actual usage patterns and adjusted as pricing evolves.

| User Tier | Requests/min | Tokens/day |
|-----------|--------------|------------|
| Free | 10 | 10K |
| Basic | 60 | 100K |
| Pro | 300 | 1M |
| Enterprise | Custom | Custom |

### Graceful Rate Limit Handling

When approaching the limit:
1. Warning at 80%
2. Throttling at 90%
3. Queue at 95%
4. Reject at 100%

---

## Monitoring Cost

### Key Cost Metrics

Effective cost monitoring requires a small set of metrics you can act on. The four below cover cost per interaction, cost per user, token efficiency, and cache utilization: a minimum viable dashboard for any LLM-powered service.

| Metric | Formula | Alert Threshold |
|--------|---------|-----------------|
| Cost per query | Total cost / Queries | >$0.10 |
| Cost per user | Total cost / Users | >$1/day |
| Token efficiency | Output value / Tokens | <0.5 |
| Cache hit rate | Cached / Total | <30% |

### Cost Attribution

Tracking expenses by:
- User / Account
- Feature / Use case
- Agent / Model
- Time period

### Budget Alerts

Progressive alert thresholds give the team time to react before budget exhaustion causes a service outage. Each level escalates the response, from passive logging to active request throttling and eventual blocking.

| Level | Threshold | Action |
|-------|-----------|--------|
| Info | 50% daily budget | Log |
| Warning | 80% daily budget | Alert team |
| Critical | 95% daily budget | Throttle |
| Emergency | 100% budget | Block new requests |

---

## Cost per Accepted Task

The unit cost that decides whether an agent pays for itself is the cost per accepted task:

```text
cost per accepted task = total operating cost for the measured workload / tasks meeting the acceptance criteria
```

The numerator counts everything the workload consumed: provider calls with their billed reasoning tokens, retrieval, parsing, tool services, execution environments, failed and retried attempts, storage, observability, and the human time spent reviewing and reworking the output. The denominator counts tasks that passed the same acceptance check used in evaluation (Module 03, Agent Harness Engineering covers completion evidence), never tasks attempted or responses returned. Report it beside three rates, rejected, escalated to a person, and left unresolved, because a system can lower its apparent cost by refusing or deflecting hard work.

A cost per query or per token can fall while the cost per accepted task rises, as when a cheaper model needs more retries or its drafts need more review. Where people check every output, review is often the largest term, and a change that cuts rework moves the figure more than a change of model. Module 18, Measuring AI Impact works an example with review time and a counter-metric.

---

## Agent Distillation: From Expensive Prototype to Cheap Production

A deployment strategy that connects cost optimization with fine-tuning: use an expensive model to build and validate an agent, then distill its behavior into a cheaper model.

### The Pattern

1. **Prototype with a premium model** (a frontier model): build the agent, iterate on prompts and tool use until quality is satisfactory
2. **Collect successful traces**: log every successful agent run: input, chain-of-thought, tool calls, outputs. These traces become training data
3. **Fine-tune a smaller model** (a hosted high-volume model or an open-weight model) on the collected traces, the smaller model learns the agent's behavior patterns
4. **Deploy the distilled model**: same agent logic at the student's cost per request. The ratio follows from the sizes and the hosting: a small self-hosted student replacing a frontier API teacher can cost an order of magnitude less, while a student close to its teacher's size saves proportionally less

### Why This Works

Premium models excel at learning complex behaviors from instructions (zero/few-shot). But once the behavior is well-defined through examples, a fine-tuned smaller model can replicate it at a fraction of the cost. The premium model's role shifts from runtime engine to training data generator.

### Budget Control in Agentic Loops

When agents make 10-20 LLM calls per task, costs with reasoning models spiral quickly. Providers expose the reasoning control in one of two styles, and the names change between model generations (Module 01, Generation Parameters records the 2025-2026 examples):

**A token budget** sets an explicit cap on thinking tokens. In agentic loops, use lower budgets for routine steps (tool selection, formatting) and higher budgets only for genuinely complex reasoning steps.

**An effort level** (low, medium, high) gives coarse control over how much the model thinks. Set it low for simple agent steps and high only for decisions where a mistake is expensive.

**Pattern:** Wrap each agent step with cost-appropriate settings rather than using the same expensive configuration for every LLM call in the loop.

### When to Distill

- Agent behavior is stable and well-understood (not still iterating on design)
- Volume justifies fine-tuning cost (hundreds of requests/day+)
- Quality requirements can be validated automatically (test suites, eval metrics)
- Latency matters: smaller models are faster

See Module 10, Fine-Tuning Basics for the technical details of distillation training.

---

## Agent Project Economics

The techniques above (routing, budgeting, caching, distillation) optimize model-level costs. But model costs are only one dimension of what an agent project actually costs. Understanding the full economic picture is essential for project planning and stakeholder communication.

### Development Cost by Complexity

The bands below are illustrative. Figures like them appeared in software agencies' price guides in 2025 and 2026, which disagreed with one another for the same kind of agent, and no study stands behind them, so use the table to frame a first conversation and replace it with your own estimate. Team rates, region, scope, and integration and compliance work move the development cost. Operations cost follows traffic more than complexity: estimate it as expected interactions a month times the measured cost of one.

| Complexity | Development Cost | Timeline | Monthly Operations | Examples |
|------------|-----------------|----------|-------------------|----------|
| **Simple agent** | $30-80K | 4-8 weeks | $3,200-5,000 | FAQ bot, document classifier, simple RAG |
| **Multi-step workflow** | $80-250K | 2-4 months | $5,000-8,000 | Customer service agent, code review pipeline |
| **Complex multi-agent** | $250K-1M+ | 4-9 months | $8,000-13,000 | Research agents, orchestrated workflows |
| **Enterprise platform** | $1-5M+ | 6-18 months | $13,000+ | Full agent infrastructure, multi-tenant |

Maintenance, meaning model updates, prompt drift, evaluation suite maintenance, and infrastructure upgrades, is often budgeted at 15-25% of the initial development cost a year, a rule of thumb with no study behind it. Carried over three years at that rate, the rows put development at anywhere from about an eighth of the total, for a small build with heavy traffic, to more than half, for a large build with light traffic. The heuristic below sits inside that range, and a project's own traffic decides where it falls.

### The TCO Reality

**Development is often a minority of three-year total cost of ownership.** Operations (inference costs, monitoring, maintenance, incident response, model retraining, the evaluation pipeline) consume the rest, and a budget that covers only the build misses most of the total.

**Rule of thumb:** A common planning heuristic, with no published study behind the exact figures, puts development at 25-35% of three-year cost. That means multiplying the initial development estimate by about 3 to 4: a $200K development project implies a three-year TCO of $570-800K. Replace the heuristic with your own operating data once you have it.

**The Jevons Paradox in AI:** unit prices keep falling and enterprise bills keep rising. Both are true at once, and the second follows from the first: cheaper tokens make longer contexts, more agent iterations, and wider deployment affordable, so consumption grows faster than price falls.

The headline multipliers compare an expensive model at the start of a window against a much cheaper model that reaches the same benchmark score at the end. Stanford's AI Index 2025 reported that the cost of a model performing at GPT-3.5's level on MMLU fell more than 280-fold between November 2022 and October 2024, and Epoch AI measured the cost per task of a fixed capability level falling about 47% per quarter since 2023 (Module 17, Inference Cost Optimization). Both are real, and both hold the benchmark score fixed while users' expectations move past it. A cleaner anchor for planning is a single model in a single generation: OpenAI cut the GPT-5.6 Luna tier by 80%, from $1.00 to $0.20 per million input tokens, on July 30, 2026, three weeks after the family reached general availability. That is the pace to plan against: a cost model built on last quarter's rate card is already out of date.

Two consequences for capacity planning. Re-verify rates before every planning cycle rather than every budget year. And prefer a cost model expressed in ratios, meaning how much more the frontier tier costs than the high-volume tier, since the ratio survives a price cut while the absolute figure does not.

### Build vs Buy Thresholds

The decision between building custom agents and buying platform solutions depends primarily on interaction volume. The bands below are a planning heuristic with no published study behind the exact figures, so compute your own crossover: the volume at which a platform's per-interaction fees exceed your build cost spread over its life plus your running cost.

| Monthly Interactions | Recommendation | Reasoning |
|---------------------|---------------|-----------|
| **<10K** | Buy (SaaS/platform) | Development cost cannot be amortized |
| **10-50K** | Gray zone | Evaluate switching costs, customization needs, data sensitivity |
| **50-200K** | Custom starts winning | Platform per-unit pricing exceeds infrastructure + development cost |
| **>200K** | Custom wins decisively | Amortization is favorable; full control over quality and cost |

A common pattern by 2026 was hybrid: **buy** compliance, security, infrastructure, and connectors (these are commodity), and **build** domain-specific logic and proprietary workflows (these are differentiation). Enterprise agent platforms such as Salesforce Agentforce and Amazon Bedrock AgentCore were designed for this split: they provided the infrastructure and left room for custom agent logic. See Module 18, Enterprise AI Adoption for platform choices.

### The 70/30 Hybrid Model Strategy

A cost optimization pattern used in production: route most inference volume, **70%** in the usual framing, to open-weight models for routine tasks, and the remaining **30%** to proprietary frontier models for complex reasoning where errors cost the most.

This works because many agent interactions are routine (classification, simple retrieval, formatting, tool selection), where a capable open-weight model performs adequately, while the rest (complex reasoning, nuanced generation, multi-step planning) benefit from frontier model capability. The routine share is a property of your traffic, and 70% is an example.

**Implementation:** The cost-aware routing described earlier in this chapter provides the mechanism. The 70/30 split is not fixed: monitor quality metrics by tier and adjust. Some deployments run 80/20 or 60/40 depending on the task distribution.

**Why this works economically:** In October 2026 a frontier tier (Claude Opus 5.5) cost about 30 to 70 times more per token than a cheap open-weight tier (DeepSeek V4-Flash). At a gap that wide, the saving is close to the share of volume routed to the cheap tier: about 68% when 70% of requests go there and about 48% at 50%, before counting misrouted requests that fail and have to be retried on the frontier tier.

The 70/30 framing hides one change from the autumn of 2026: the cheap tier stopped being only open-weight. Hosted high-volume models from OpenAI and Anthropic listed at $0.10 per million input tokens, below DeepSeek V4-Flash, so for routine traffic the choice between self-hosted open weights and a hosted high-volume tier turned on data residency, latency, and operations cost more than on the per-token rate.

---

## Agent Billing: Usage Over Seats

Agent workloads have different economics from chat. A chat turn is one model call. An agent run is a loop of calls, tool results, and verification cycles that can run for minutes. Anthropic measured its agents at about 4 times the tokens of a chat interaction and its multi-agent research system at about 15 times (June 2025). Flat-rate pricing designed for chat does not survive that, and through 2026 providers moved agent workloads to usage-based billing.

**Dated examples, 2026.** GitHub Copilot moved from flat seats to usage-based billing with prepaid credits on June 1. Cursor kept seat plans but metered its cloud agents on top of them, so running agents in parallel multiplied the bill. Anthropic planned to separate Agent SDK credits from subscription limits on June 15 and then paused the change. Google moved its consumer AI plans toward compute-based limits.

### What This Means for Architects and PMs

**Budget for agent execution separately from model API costs.** A developer using a coding agent for a refactoring task may trigger 50-100 model calls in one session, and an automated pipeline that runs an agent on every pull request can generate thousands of calls a day.

**Practical guidance:** Track agent token consumption separately in your monitoring dashboards. Set per-agent and per-workflow budget caps (see the Token Budgeting section above). When evaluating agent platforms, compare the total cost of a typical workflow, including all intermediate model calls, and not only the per-token price of the underlying model.

---

## Key Takeaways

1. **Cost-Aware Routing**: route simple tasks to cheaper models. In production this is a trained system rather than a rule table: Cursor's router predicts complexity first, then matches task type to model, learns from what the user did next, and counts prompt-cache loss as part of the switching cost. It reports 41% to 68% lower cost at equal or better satisfaction on its own traffic, where satisfaction is the same next-action proxy the router learned from. That proxy needs an audit against explicit judgments or delayed outcomes before it is trusted, and comparing routes needs exploration data, because the logs record an outcome only for the route that was taken.

2. **No single model wins everywhere, and that is the argument for routing.** Measured per task type, different frontier models led on Git operations, planning, DevOps, and debugging respectively. A leaderboard reports one number across a task mix that is not yours.

3. **Measure cost per accepted result.** A cheaper model that needs two more retries is not cheaper, and a model switch that drops the prompt cache can cost more than the price difference it was chasing. If routing does not move the quality-cost frontier once cache and retries are counted, the control plane is not worth its complexity.

4. **Token Budgeting**: set limits for each component:
   - System prompt: fixed
   - Context: dynamic with cap
   - Generation: capped
   - History: sliding window

5. **Caching:**
   - Semantic cache for similar queries
   - Prompt caching from providers
   - TTL tiers based on data stability

6. **Exception Handling:**
   - Graceful degradation levels
   - Exponential backoff for retries
   - Circuit breaker for protection

7. **Prioritization:**
   - Priority queues for multi-agent
   - Fair scheduling + priority
   - Rate limiting by user tiers

8. **Agent Distillation:**
   - Prototype with expensive model, collect traces, fine-tune cheap model
   - Use the reasoning budget or effort level to control per-step costs in agentic loops

9. **Agent Project Economics:**
   - Development is usually a minority of 3-year TCO: the common 25-35% heuristic means multiplying build estimates by about 3 to 4
   - Build vs Buy: a heuristic of buying below about 10K interactions a month and building above about 200K, with a gray zone between, until your own crossover calculation replaces it
   - 70/30 hybrid strategy: a cheap tier for volume, open-weight or hosted since autumn 2026, and a frontier tier for complex reasoning

10. **Agent billing moved from seats to usage:**
   - Through 2026 providers moved agent workloads from flat-rate plans to usage-based billing
   - Budget for agent execution separately from model API costs: Anthropic measured its agents at about 4 times the tokens of a chat interaction and its multi-agent system at about 15 times (June 2025)
   - Track per-agent and per-workflow token consumption in monitoring dashboards
