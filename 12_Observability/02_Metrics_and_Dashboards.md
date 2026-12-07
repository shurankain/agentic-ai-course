# Metrics and Dashboards for LLM Systems

Response time, request count, and error rate still matter for an LLM system, and they miss what matters most. A system that answers quickly and never crashes while giving wrong answers does more harm than one with a high error rate, so quality metrics come first, and token cost, a dimension ordinary services never had, comes close behind.

The decisions are which numbers to track at which level, how to turn them into dashboards and alerts that someone acts on, and how to attribute cost to the agents, features, and customers that cause it. The baseline is a minimal metrics layer that records four fields per model call, latency percentiles, a quality score from a sample of responses, and cost split by feature. SLAs, multi-agent attribution, and per-language cost models each answer a question the baseline leaves open.

## Metrics Hierarchy

Metrics sit on four levels, and each answers different questions. Infrastructure metrics, such as GPU, network, and memory use, plan capacity and say little about quality. LLM operational metrics cover token counts, time to first token, total latency, and the cost of each call: a long time to first token makes a system feel slow, and excess tokens raise cost without raising quality. Quality metrics cover answer accuracy, hallucination rate, the relevance of retrieved documents, and adherence to instructions, measured by human evaluation, a model judge, or automated checks. Business metrics cover conversion, customer satisfaction, resolution time, and support cost saved.

A dashboard that stops at the second level reports a healthy system while users receive wrong answers, and one that shows only the fourth cannot say why a number moved. Each level is read with the one below it: a fall in resolution rate is explained by a quality score, and a quality score by the token counts, latency, and retrieval behind it.

## Tokens and Cost

Cost per call is input tokens times the input price plus output tokens times the output price, with prices usually quoted per million tokens. Providers price an output token above an input token, at a ratio that differs by provider and model (Module 01, LLM Providers and APIs), so a token cut from the answer saves more than one cut from the prompt, and limiting output length protects against cost spikes. Caching repeated parts of the prompt bills them at a fraction of the input price, and routing simple requests to a cheaper model saves close to the share of traffic routed when the price gap is wide (Module 03, Resource Optimization covers both).

Token counts depend on the language. English text averages about 4 characters, or 0.75 words, per token, and code is denser at about 3 characters. Other scripts take more tokens for the same content with tokenizers trained mostly on English. The multipliers below are rough ranges that shift with each tokenizer generation, so they are measured with the tokenizer of the deployed model.

| Language | Tokens against English | Reason |
|---|---|---|
| English | 1.0x | Majority of the tokenizer's training corpus |
| German | 1.2-1.3x | Compound words |
| Ukrainian | 1.7-1.8x | Cyrillic script, less training data |
| Arabic | 1.5-2.0x | Connected script |
| Chinese | 1.8-2.5x | A character may be a token of its own |
| Japanese | 2.0-3.0x | CJK characters and mixed scripts |

In an illustrative support system handling 100K queries a day that would average 500 tokens in English, Japanese at 2 to 3 times the tokens adds 50 to 100 million tokens a day, which at an illustrative 5 dollars per million tokens comes to 90K to 180K dollars a year. System prompts, which repeat on every request, can stay in English and benefit from caching, while responses go out in the user's language. Token metrics then include the count per request and its distribution, the ratio of input to output, the cost by model, tokens per semantic unit by language, and, for retrieval, tokens per relevant document. Growing input tokens often mean duplicated context, and unusually long responses often mean a loop.

## Latency

Total latency is the sum of request processing, retrieval, prompt construction, time to first token, generation, and postprocessing. Time to first token is set by the prefill phase, so long prompts raise it, and for interactive applications it decides whether the system feels slow. Generation time depends on the number of output tokens and the speed of decoding, and streamed output should arrive smoothly. Latency is read in percentiles, never as an average: P50 shows the typical experience, P95 the unlucky users, and P99 the worst case, and an average hides a tail of slow requests that some users meet every day. A reasoning query and a short lookup have different budgets, so percentiles are tracked by query type. Under load, time spent queued for a rate-limited provider and retries after its errors land in the tail first, so the tail is also split by provider and by whether a retry occurred.

## Quality Metrics

Quality is measured on a sample, since judging every response costs too much. For retrieval, the metrics are precision, the share of retrieved documents that are relevant, recall, the share of relevant documents retrieved, faithfulness of the answer to the context, and relevance of the answer to the question (Module 11, RAG Evaluation). The hallucination rate, the share of responses with factually wrong content, needs ground truth, consistency checks, or validation against external sources, and the compliance rate measures adherence to the requested format, constraints, and style. User ratings are linked to these numbers so the team learns which technical changes users notice, and drift detection watches for gradual decline, which no single day's sample shows. Module 11, Continuous Evaluation covers the sampling, the quality gates before a release, and shadow testing on live traffic.

## Business Metrics and ROI

Cost per conversation is the full cost of serving one user, with model calls, infrastructure, retrieval, and overhead. Resolution rate is the share of requests handled without escalation, and it ties to staff cost saved. Vendors count a resolution differently, some treating a customer who leaves without asking for more help as resolved, so the definition is stated next to the number, and platforms are compared only under one definition. Satisfaction scores such as CSAT and NPS give direct feedback, and retention and engagement show whether the feature keeps its users.

Every business metric needs a counter-metric that would move if the gain were bought somewhere else: resolution rate beside the share of conversations reopened or repeated within a week, deflection beside the satisfaction of customers who escalated anyway, and cost per conversation beside the escalation rate. A rise in the first with a fall in the second is a trade, and a dashboard shows both side by side. Module 18, Measuring AI Impact covers the designs that tell an effect of the AI from a change in the traffic, and Module 03, Resource Optimization defines cost per accepted task.

## Collection and the Minimal Metrics Layer

The smallest useful version records four things per model call: the model, the input token count, the output token count, and the cost derived from them against a pricing table. Input and output stay separate, since output is priced higher per token and a total hides which side drives the bill. They aggregate into six numbers: calls, total tokens, mean input tokens, mean output tokens, total cost, and mean cost per call. Mean input tokens moves first when a prompt template changes or context injection grows, so it is worth watching even when the total looks flat.

Production systems extend this in four directions: thread-safe counters, histograms instead of means so the tail is visible, export to a time-series system such as Prometheus with Grafana dashboards, and separate metrics for retrieval quality and answer scoring. Collection runs at three levels, the application, the model integration, and the infrastructure. A pull model suits long-lived services, and a push model suits serverless and short-lived workers. Aggregation keeps the last few minutes for detection, hours and days for trends, and longer for capacity planning, and labels such as user or request identifiers stay off metrics, since each distinct value creates a time series and exhausts the monitoring system.

## Dashboards and Alerting

A dashboard is a decision tool, so each panel answers a question someone asks. The structure follows the hierarchy. An executive dashboard shows cost, quality, and satisfaction, an operations dashboard shows latency, errors, and throughput, and a technical dashboard shows token distributions and component performance. Useful views include a histogram of request and response lengths, a heatmap of latency over time, cost by model, feature, and segment, and comparisons across models, prompts, and A/B variants.

LLM metrics vary more than service metrics, so fixed thresholds need careful calibration, and anomaly detection that learns normal behavior suits metrics with complex seasonality (Module 12, LLM Debugging covers the detectors). Composite alerts carry more information than separate ones, as "high latency and low quality" says more than either alone, and every alert comes with a runbook: which metrics to check, the typical causes, and the actions, which for an LLM system include checking recent prompt changes, the token distributions, and the provider's status.

## SLA Monitoring for AI Systems

An SLA for a system that answers on a quality spectrum has two independent dimensions. A quality SLA reads, for example, "95% of responses score above 4.0 on our 1 to 5 rubric, measured by a weekly judge evaluation", and a latency SLA reads "P95 under 10 seconds for standard queries and under 60 seconds for reasoning queries". A fast wrong answer violates the first and a slow right one the second, so they are monitored separately.

Quality is measured on a rolling sample of 1 to 5% of responses, stratified by query type, since stratification shows more than random sampling, and an alert fires when the sampled quality stays below the threshold for 3 consecutive evaluation windows. The executive view is a traffic light: green when the SLA is met, yellow within 10% of the threshold, red when violated, and the drill-down shows quality and latency trends and compliance by query type, model, and feature, with paging when a breach lasts more than a set number of minutes. Module 13, Reliability Engineering for Agents turns a quality target into an error budget that decides when changes wait, alerts on how fast the budget burns, and measures the judge's own error first.

## Cost Monitoring and Attribution

Cost is tracked against the budget in real time, with a forecast that gives time to react. Budget alerts at 50%, 75%, and 90% warn in steps, and automatic actions at the top, such as switching to a cheaper model or rate limiting, protect against runaway spending, which can also be an attack or an agent stuck in a loop (Module 14, Agent Security).

Cost attribution splits the spend by model, feature, customer segment, and query type, and in a multi-agent system by agent. Each agent invocation records its model, input, output, and thinking tokens, and its cost from the pricing table, so the roles can be compared. In an illustrative system a research agent costs 0.08 dollars per session and a summary agent 0.005, sixteen times less, which shows where optimization pays. Attribution by feature answers whether a feature's AI spend is justified, for example a feature that costs 50K dollars a month and brings in 10K. Where several teams or tenants share the system, chargeback passes each its own token cost, allocates budgets with charges for overages, or splits shared costs by usage, and direct pass-through aligns incentives best, since a team that wastes tokens pays for them.

## Worked Example: A Cost Spike Traced to Its Cause

The example is illustrative. On a Tuesday the daily model spend of a support product is 60% above its 30-day average while traffic is flat, and the 75% budget alert fires two days into the week. Calls per day have not changed, and neither has mean output tokens. Mean input tokens per call has risen from 2,100 to 5,000.

The split by feature puts almost all of the rise in one feature, answers about orders, whose mean input tokens went from 1,800 to 6,200 on Monday afternoon. A retrieval change deployed then had raised the number of chunks injected into each prompt from 4 to 12. Tokens per relevant document show why the spend bought nothing: the quality sample scored the feature 4.3 before the change and 4.3 after, and the retrieval metrics show that the extra 8 chunks were rarely relevant. The counter-metric, the share of questions repeated within a week, did not move either.

The team rolls the chunk count back to 4, and spend returns to its average by Wednesday. A panel for mean input tokens by feature, with an alert at 30% above its weekly baseline, now catches such a change on the day it ships.

The contrasting case is a spike that comes with a rise in calls and stable tokens per call, such as a marketing campaign that doubles traffic. Each call costs what it did before, and the question becomes whether the budget should grow with the traffic.

## Design Exercise: Metrics for a Multilingual Support Assistant

A support assistant answers in English, German, Ukrainian, and Japanese and runs on two models, a cheap one for simple questions and a stronger one for complex questions. Design its metrics: the four levels with one or two numbers each, the token and cost metrics by language and model, the latency percentiles by query type, the quality sample and its stratification, the business metrics with their counter-metrics, the SLA, and the budget alerts with their automatic actions.

A reviewer can tell the design works when cost is attributed by language as well as by model and feature, when the token multipliers were measured with the deployed tokenizer, when the quality sample covers every language in proportion or better, when resolution rate is shown beside repeated questions, and when the alert on the stronger model's share of traffic fires before the budget alert. The contrasting case is an English-only internal tool on one model, where the minimal metrics layer and a latency panel cover most of what anyone asks.

## Key Takeaways

1. **Quality metrics come first.** A fast system that gives wrong answers does more harm than a slow one with errors.
2. **Read each level with the one below it.** Business metrics are explained by quality, and quality by tokens, latency, and retrieval.
3. **Keep input and output tokens apart.** Output costs more per token, and mean input tokens moves first when a prompt or its context grows.
4. **Measure token cost per language with the deployed tokenizer.** Some scripts take two to three times the tokens of English for the same content.
5. **Read latency in percentiles by query type.** An average hides the tail that some users meet every day.
6. **Measure quality on a stratified sample.** Retrieval metrics, hallucination rate, and compliance rate need ground truth, checks, or a judge.
7. **Pair every business metric with a counter-metric.** A gain on one with a loss on the other is a trade, and both appear on the dashboard.
8. **Monitor quality and latency SLAs separately.** Alert when sampled quality stays below its threshold for several windows.
9. **Attribute cost by model, feature, customer, and agent.** Without attribution nobody knows which part to optimize or whether a feature pays.
10. **Give every alert a runbook, and prefer composite alerts.** High latency with low quality says more than either alone.
