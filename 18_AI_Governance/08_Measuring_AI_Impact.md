# Measuring AI Impact: Designs, Proxies, and Counter-Metrics

Published estimates of what AI tools do to work ran from a 19% slowdown to about a quarter more output, and most of that spread came from what each study measured, on whom, with which tools, and with what design. A team that rolls out an assistant and reports 40% more pull requests has measured one proxy in one setting, usually with no comparison group, no check on quality, and no count of the review time the extra output created. The same number can mean faster valuable work, more work nobody needed, or work that moved from writing to checking.

The decision here is how to tell whether an AI system improved the work it was meant to improve, and what to report. The simplest credible baseline has five parts. Name the decision or outcome the work serves before choosing a metric. Compare against a group without the tool, by randomizing people, teams, or time, or by rolling out in stages and comparing the teams that have the tool with the teams still waiting. Pair every speed or volume metric with a counter-metric that would move if the gain were bought with quality, stability, or someone else's time. Count review, rework, and waiting time along with the model bill, and divide by accepted work. Report the effect with its population, task type, tool generation, and design. Heavier designs earn their place when the decision is large or the effect is small: interleaving for ranked outputs, switchback designs for systems whose units share state, and long holdouts when learning and novelty both take months to settle.

## What the Studies Measured

The table lists the main studies of AI and work published up to July 2026, with their design, population, tool generation, and uncertainty. A randomized trial that times a fixed task answers a different question from a field experiment that counts pull requests, and both differ from a survey that asks people how much faster they feel. Read each row as a measurement of one setup.

| Study | Design and population | Tool generation | Result |
|---|---|---|---|
| METR (Becker, Rush, Barnes, Rein; arXiv 2507.09089, July 2025) | Randomized trial, 16 experienced open-source developers, 246 tasks in mature repositories they knew well | Early 2025: Cursor Pro with Claude 3.5 and 3.7 Sonnet | Tasks took 19% longer with AI allowed (95% CI +2% to +39%); developers had forecast 24% faster and afterwards believed they had been 20% faster |
| METR follow-up (blog post, February 24, 2026) | Same design, 57 developers, 800+ tasks | Late 2025, including agents | Estimates of 18% and 4% faster, both intervals including zero; METR called the data unreliable, because developers declined to join without AI and 30% to 50% withheld tasks they did not want to do without it |
| Cui, Demirer, Jaffe, Musolff, Peng, Salz (working paper, 2024-2025) | Three randomized field experiments at Microsoft, Accenture, and a Fortune 100 manufacturer, 4,867 developers | GitHub Copilot code completion, 2022-2023 | Weekly completed pull requests up 26.08% (SE 10.3%); short-tenure developers up 27% to 39%, long-tenure 8% to 13% |
| Paradis et al., Google (arXiv 2410.12944, 2024) | Randomized trial, 96 Google engineers, one complex enterprise task | Three internal AI features, summer 2024 | About 21% less time on the task, with a wide confidence interval |
| Brynjolfsson, Li, Raymond (Quarterly Journal of Economics, 2025) | Staggered rollout, 5,172 customer-support agents | A GPT-based chat assistant, 2020-2021 | Issues resolved per hour up 15% on average and 36% in the lowest-skill quintile; no speed gain for the most skilled, whose quality measures dipped slightly |
| Dell'Acqua et al. (Organization Science, 2026; working paper 2023) | Randomized experiment, 758 BCG consultants | GPT-4, 2023 | Inside the model's competence: 12.2% more tasks, 25.1% faster, quality up 32% on average; on a task chosen to fall outside it, correct answers dropped from 84.5% to 60% and 70.6% |
| Murphy-Hill, Butler, Savelieva, Microsoft (arXiv 2607.01418, July 2026) | Observational, tens of thousands of engineers | Claude Code and GitHub Copilot CLI, early 2026 | Adopters merged about 24% more pull requests than estimated without the tools, sustained over four months; the authors note that a merged pull request is a proxy for output |
| He, Miller, Agarwal, Kästner, Vasilescu, Carnegie Mellon (MSR 2026, arXiv 2511.04427) | Difference-in-differences, Cursor-adopting open-source projects against matched controls | Cursor, 2024-2025 | A large velocity gain that faded, with lasting rises in static-analysis warnings and code complexity that slowed later work |
| DORA (Google Cloud, State of AI-assisted Software Development, September 2025) | Survey, nearly 5,000 technology professionals | Whatever respondents used, 2025 | Over 80% believed AI had raised their productivity; AI adoption correlated with higher delivery throughput and with lower delivery stability |
| Anthropic, internal study (December 2, 2025) | Survey of 132 engineers and researchers, interviews, usage logs | Claude Code, 2025 | Self-reported use in 59% of work and a 50% productivity gain; only 0% to 20% of work could be fully delegated; 27% of AI-assisted work would not have been done otherwise |

Four patterns run through the table. Gains were largest for less experienced workers and for tasks inside the model's competence, and they turned negative outside it. Self-reports ran ahead of measurements. Output volume rose in some studies while quality and stability fell. And the tools changed faster than the studies could follow: the earliest field experiments here used code completion, and the studies from 2026 used command-line agents.

The two METR studies make a teaching case. The 2025 trial randomized tasks for experienced developers in repositories they knew and found them slower with the tools of early 2025, a result that belongs to those tools, those developers, and that kind of task. The 2026 follow-up repeated the design with later tools, and METR itself called its data unreliable, since the developers who joined and the tasks they submitted were selected by their wish to keep using AI. The follow-up is weak evidence about the size of the change and does not reverse the 2025 result. Read together, the pair separates five things a headline merges: observed performance, perceived speed, the causal design, who selected into the study, and which tools were in use.

## Faster Old Work and More Valuable Work

A speedup on the tasks people did before the tool and a gain in the value of their work are different quantities. METR's task-substitution analysis showed that, under its stated assumptions, the speedup measured on the pre-AI task mix is at most the gain in value produced, which in turn is at most the speedup measured on the post-AI mix (Cunningham and Whitfill, METR, "Task Substitution and Uplift", May 8, 2026; a conceptual analysis). People move their time toward the tasks the tool speeds up most, so timing the old tasks understates the gain in value and counting the new output overstates it. In the post's illustrative software example the uplift was +33% on the old tasks and +50% on the new ones, with the gain in value between the two, depending on how substitutable the tasks were. The authors call the extreme case a Cadillac task: work a person does only because AI made it cheap, where output rises and value barely moves. They also warn that people allocate time by the speedups they perceive, which can be wrong, so the ordering can fail in practice.

Aggregate estimates inherit the problem. Anthropic estimated from Claude conversations that Claude cut the time of individual tasks by about 80% and that, under universal adoption of the models then current, US labor productivity growth could rise by 1.8 percentage points a year for a decade; its authors called this no forecast, and it counted no time spent outside the conversation, such as checking the output (Tamkin and McCrory, Anthropic, November 2025; vendor-run). A later report multiplied each task's time saving by a success rate that Claude itself judged, and the estimate fell to 1.2 points for Claude.ai traffic and 1.0 for the API (Anthropic Economic Index, "Economic primitives", January 15, 2026). METR's analysis argued that estimates of this kind are likely too high, because people shift toward the tasks inside each category with the largest time savings, which a speedup averaged over the category does not capture.

The unit of success therefore includes the value and quality of the work. A report produced in a tenth of the time is a gain only if someone needed it, and an agent that ships more analysis, code, or components than a small requirement called for has added cost, since someone reads, reviews, and maintains the extra. A project agent checks that its artifact serves the decision it was asked to support (Module 03, Problem Framing and Baselines covers writing that decision down first).

## Designs That Can Show Cause

A before-and-after comparison of one team mixes the tool's effect with everything else that changed: the season, the backlog, a reorganization, the novelty of the tool itself. A design needs a comparison group that shares those changes.

| Design | What it compares | Fits when | Watch for |
|---|---|---|---|
| Randomized trial | People, teams, or tasks assigned to the tool at random | The decision is large and the population can be enrolled | Who agrees to take part, and what the control group does instead |
| Staged rollout, analyzed as a difference in differences | Teams that have the tool against teams still waiting, before and after | A rollout happens anyway and its order can be set | Different trends before the rollout, and teams that learn from each other |
| A/B test with guardrail and counter-metrics | Users or sessions split between variants | A product feature with many users | Novelty, a randomization unit that leaks, and a gain bought with a counter-metric |
| Interleaving | Results from two rankers merged into one list for the same user | Ranked outputs such as search or recommendations | It ranks the two systems and needs a model to translate its result into an A/B effect size |
| Switchback | The whole system alternating between variants over time | Units share state, as drivers and riders do in a marketplace | Effects that carry over from one period into the next |
| Shadow or dark test | The new system running on real inputs with its output hidden | Checking cost, latency, and agreement before exposure | It measures no effect on people or outcomes |

A staged rollout is analyzed as a difference in differences: the change in the teams that got the tool minus the change in the teams still waiting. The estimate assumes the two groups would have moved in parallel without the tool, an assumption the weeks before the rollout can check, and the staggered rollout of Brynjolfsson, Li, and Raymond and the matched comparison of He et al. in the table are examples. Module 11, Continuous Evaluation covers randomization units, power, and guardrail metrics for A/B tests.

Interleaving trades generality for sensitivity. Amazon reported a 60x sensitivity gain over A/B tests across 10 online experiments in e-commerce search (Bi et al., "Debiased Balanced Interleaving at Amazon Search", CIKM 2022), and a follow-up estimated A/B effect sizes from as many as 75 interleaving results (Bi et al., "Interleaved Online Testing in Large-Scale Systems", WWW 2023 companion). Switchback designs fit when treating one unit changes what happens to others, and Bojinov, Simchi-Levi, and Zhao derived optimal designs for a given length of carryover, with exact randomization tests (arXiv 2009.00148).

Duration decides what a test can see. Microsoft's experimentation team recommends segmenting every A/B analysis by date and reading a rapid decline of the estimated effect across the days as a novelty effect; in one Microsoft News test, a button change lifted clicks by 28% at first, and the lift fell day over day (Machmouchi, Gupta, Zhang, Microsoft Experimentation Platform, January 25, 2021). The team's typical test ran for 7 days, short for an AI tool whose users keep learning for months, as the evidence on tenure below shows. An evaluation of such a tool runs for weeks, reports the effect week by week, and tracks who keeps using the tool.

Every speed or volume metric gets a counter-metric that would move if the gain came from somewhere else: pull requests per engineer with change failure rate and review time, tickets resolved per hour with the share reopened, deflected conversations with the satisfaction of customers who escalated, drafts produced with the share used without heavy editing. A gain on the primary metric with a loss on its counter-metric is a trade, and the report states both sides.

## Frameworks and Proxies

Frameworks for measuring engineering work pair a throughput measure with measures that push back. SPACE names five dimensions (satisfaction and well-being, performance, activity, communication and collaboration, and efficiency and flow) and recommends metrics from at least three of them with at least one perceptual measure such as a survey; it warns that activity metrics alone should never be used to reward or penalize developers (Forsgren, Storey, Maddila, Zimmermann, Houck, Butler, "The SPACE of Developer Productivity", ACM Queue, 2021). DX Core 4, a vendor framework, picks one key metric per dimension: diffs per engineer for speed, an index built from 14 survey items for effectiveness, change failure rate for quality, and the share of time spent on new capabilities for impact, and it says the throughput metric must never be used at the individual level or tied to performance evaluations (DX, "Introducing the DX Core 4", December 10, 2024; vendor). DORA's correlation of AI adoption with higher throughput and lower stability, in the table above, is the pattern such pairs exist to catch.

Proxies answer narrower questions than they appear to. For code completion, the share of shown suggestions that developers accepted predicted how productive they felt better than measures of how long completions persisted in the code (Ziegler et al., GitHub, "Productivity Assessment of Neural Code Completion", MAPS 2022). An acceptance rate therefore tracks perceived productivity, and the METR developers show how far perception can drift from measured time. Pull request counts ignore what the changes were worth and rise when an agent writes the diffs. Indices built from model judgments are estimates with errors of their own: the success rate behind Anthropic's adjustment was Claude's assessment of whether Claude had completed the task. Module 11, Data Validity and Uncertainty covers when a behavioral signal can stand for quality.

## Review Effort and Waiting

Human time moved from producing work to checking it is still a cost. For an illustrative workload, review and rework time is estimated as

```text
N * (p_review * t_review + p_rework * t_rework)
```

where N is the number of attempted tasks, p_review and p_rework are the shares reviewed and reworked, and t_review and t_rework are their average times. The formula leaves out setup, coordination, and incident costs, and each minute goes into one term only, so rework that includes a second review is not counted twice.

Waiting is measured apart from active effort. A three-minute approval that waits two days in a queue sets the task's completion time, and a tool that shortens writing while lengthening the review queue can make delivery slower. Record the time each task spends waiting for a person as well as the time a person spends on it (Module 09, Agent Task Interfaces covers the operating models of review). Moving the burden from implementation to reconstruction, where a reviewer rebuilds the reasoning to check the output, is no automatic gain.

## Cost per Accepted Task

The cost that decides whether automation pays is the cost per accepted task: the total operating cost of the measured workload divided by the tasks that met the acceptance criteria. It counts provider calls with their billed reasoning tokens, retrieval, parsing, tool services, execution environments, failed attempts, storage, observability, and human review. It is reported beside the rejection, escalation, and unresolved rates, because a system can lower its apparent cost by refusing hard work. Module 03, Resource Optimization gives the definition in full, and in the worked example below human review is most of the cost.

## People Change, and So Does the Effect

Users learn, drop the tool, or change how they use it, so an effect measured in the first month is a snapshot of one stage. In Cui et al.'s field experiments, short-tenure developers were more likely to keep using Copilot after adopting it, and the authors warned that the estimates for long-tenure developers may be attenuated by more of them abandoning the tool after a trial; higher-tenure developers also accepted about 4.3% fewer of the suggestions they were shown (working paper, February 2025 version). In Anthropic's data, people who had signed up at least six months earlier had a 10% higher success rate in their conversations, about 4 percentage points with full controls, with success again judged by Claude (Anthropic Economic Index, "Learning curves", March 24, 2026; vendor-run).

Learning can run the other way. In a randomized trial with 52 developers learning a new asynchronous programming library, those with AI assistance scored 50% on a quiz afterwards against 67% for those who coded by hand, with the largest gap in debugging, and their speed gain was not statistically significant. Three of the six ways of working with the AI that the authors identified, the ones that kept the developer thinking, preserved learning (Shen and Tamkin, Anthropic, "How AI Impacts Skill Formation", arXiv 2601.20245, January 2026; vendor-run).

## Automation Bias and Deskilling

An AI tool changes the person using it, and the change shows only when the tool is wrong or absent. In a study of 27 radiologists reading mammograms with a purported AI that suggested a category, inexperienced readers were correct 79.7% of the time when the suggestion was right and 19.8% when it was wrong, and very experienced readers fell from 82.3% to 45.5% (Dratsch et al., "Automation Bias in Mammography: The Impact of Artificial Intelligence BI-RADS Suggestions on Reader Performance", Radiology, 2023). At four centres in Poland, the adenoma detection rate of 19 experienced endoscopists in colonoscopies done without AI fell from 28.4% before AI assistance became routine to 22.4% after, in an observational study whose authors noted that other factors may have contributed (Budzyń et al., Lancet Gastroenterology and Hepatology, August 2025). In a survey of 319 knowledge workers, higher confidence in generative AI went with less self-reported critical thinking (Lee et al., CHI 2025). In a user study, participants with a code assistant wrote less secure code and were more likely to believe it was secure (Perry, Srivastava, Kumar, Boneh, CCS 2023).

Interface design can push back, at a price. In an experiment with 199 participants, cognitive forcing functions, such as asking people to decide before they see the AI's recommendation, reduced overreliance compared with simple explanations, and participants rated the designs that reduced it most the lowest (Buçinca, Malaya, Gajos, CSCW 2021). A measurement plan therefore includes the cases where the tool is wrong: errors planted where a miss is harmless (Module 09, Agent Task Interfaces), unaided performance measured before and after a long period of use, and new users tested apart from experienced ones.

## Reporting an Effect

Report a productivity effect with its population, task type, tool generation, and study design, and pair it with a quality or stability counter-metric. A single multiplier for "productivity" carries none of these. Add the cost per accepted task where the effect is claimed as a saving, review and waiting time where people check the output, and the duration of the measurement where learning or novelty can move the result.

## When a Study Is Not Worth Running

A small team adopting an inexpensive assistant for low-stakes work needs no trial: the decision is cheap to reverse, and adoption, cost, and a periodic look at quality settle it. A study earns its cost when the decision is expensive or hard to reverse, such as a staffing plan, a platform contract, or a change to how a regulated decision is made, or when the expected effect is too small for a before-and-after comparison to see. The nearby case where the advice reverses is a tool that supports a high-stakes judgment, a diagnosis or a credit decision, where a small error rate matters more than speed. There the measurement starts with the cases the tool gets wrong, whatever its effect on throughput.

## Worked Example: A Staged Rollout With a Counter-Metric

The example is illustrative. A support organization rolls out an assistant that drafts replies, to teams A and B in week 5 and to teams C and D in week 9. Over weeks 1 to 8, C and D serve as the comparison. Every draft is read before it is sent, and a ticket counts as accepted when it is resolved and not reopened within seven days. The sketch computes the difference in differences for the primary metric and its counter-metric, then the review time and the cost per accepted ticket for the treated teams after the rollout.

```python
from statistics import mean


def did(rows, metric):
    """Change in the teams that got the tool minus the change in the teams still waiting."""
    def avg(treated, post):
        return mean(r[metric] for r in rows if r["treated"] == treated and r["post"] == post)
    return (avg(True, True) - avg(True, False)) - (avg(False, True) - avg(False, False))


def review_hours(n, p_review, t_review, p_rework, t_rework):
    """N * (p_review * t_review + p_rework * t_rework), with times in minutes."""
    return n * (p_review * t_review + p_rework * t_rework) / 60


rows = [  # team averages over the four weeks before week 5 and the four weeks after it
    {"team": "A", "treated": True,  "post": False, "per_hour": 2.0, "reopened": 0.08},
    {"team": "A", "treated": True,  "post": True,  "per_hour": 2.6, "reopened": 0.12},
    {"team": "B", "treated": True,  "post": False, "per_hour": 1.8, "reopened": 0.09},
    {"team": "B", "treated": True,  "post": True,  "per_hour": 2.3, "reopened": 0.12},
    {"team": "C", "treated": False, "post": False, "per_hour": 1.9, "reopened": 0.08},
    {"team": "C", "treated": False, "post": True,  "per_hour": 2.0, "reopened": 0.08},
    {"team": "D", "treated": False, "post": False, "per_hour": 2.1, "reopened": 0.07},
    {"team": "D", "treated": False, "post": True,  "per_hour": 2.2, "reopened": 0.08},
]
print(f"tickets resolved per agent-hour: {did(rows, 'per_hour'):+.2f}")   # +0.45
print(f"share reopened within 7 days: {did(rows, 'reopened'):+.3f}")      # +0.030

drafts = 10_000  # replies drafted for teams A and B after the rollout
hours = review_hours(drafts, p_review=1.0, t_review=1.5, p_rework=0.2, t_rework=6)
costs = {"model calls": 1_900, "retrieval and tools": 400, "review at 40 an hour": hours * 40}
accepted = drafts * (1 - 0.12)  # resolved and not reopened
print(f"review hours: {hours:.0f}")                                              # 450
print(f"cost per accepted ticket: {sum(costs.values()) / accepted:.2f}")         # 2.31
```

Against the teams still waiting, the rollout raised tickets resolved per agent-hour by 0.45, about 24% over the treated teams' baseline of 1.9, and raised the share reopened within a week by 3 points. Reported alone, the first number would describe a clean gain. Reported with its counter-metric, it describes a trade the organization has to price, since each reopened ticket costs a second contact and some of the customer's patience. Human review took 450 hours and made up about 89% of the cost per accepted ticket, so a cheaper model would barely move that cost, while drafts that needed less rework would. The estimate assumes the two pairs of teams would have moved in parallel without the tool, which the weekly figures before week 5 can check, and a report by week would show whether the gain was holding or fading.

## Design Exercise: A Faster Report Against a Removed Bottleneck

Two teams adopt the same assistant. The first produces weekly status reports: time per report falls by 80%, and the number of reports produced triples, because reports nobody requested before cost little to produce. The second prepares evidence packages for credit decisions, and the assistant removes the wait for a specialist to assemble them, so the lead time of a decision falls from five days to two. Design the measurement for both, so that the one worth expanding is chosen on evidence.

A correct design names the decision each artifact serves and counts value there: decisions made, their time to decision, and their error rate, with reports that nobody reads counted as zero value plus the time spent reading them. It compares each team with a group that does not yet have the tool, by a staged rollout or by randomizing weeks, and pairs each speed metric with a counter-metric, such as reversals of credit decisions or the share of reports opened by anyone. It recognizes the extra reports as Cadillac tasks, whose output rose while value barely moved. It counts review and waiting time and reports the cost per accepted decision.

A reviewer can tell the design works when the first team's headline, three times as many reports, does not reach the recommendation, when the second team's gain is stated with its error rate and its waiting time before and after, and when the report gives each effect with its population, task type, tool generation, design, and counter-metric.

## Key Takeaways

**Every productivity number has a setting.** Studies ran from a 19% slowdown for experienced developers in their own mature codebases to about 26% more completed pull requests in field experiments, so report the population, task type, tool generation, design, and a quality or stability counter-metric.

**Faster old work and more valuable work are different quantities.** Under METR's assumptions, the speedup on the old task mix is at most the gain in value, which is at most the speedup on the new mix, and Cadillac tasks raise output without raising value.

**Compare against a group without the tool.** Randomize people, teams, or time, or roll out in stages and take the difference in differences, and check the trends before the rollout.

**Pair every throughput metric with a counter-metric.** SPACE asks for at least three dimensions and a perceptual measure, and DX Core 4 pairs diffs per engineer with change failure rate and a survey index.

**Proxies measure narrower things.** An acceptance rate predicted how productive developers felt, and success rates judged by a model are estimates.

**Count review and waiting time, and divide by accepted work.** Human review can dwarf the model bill, and a queue can set the completion time even when the review itself is short.

**People change, and so does the effect.** Long-tenure developers abandoned a tool more often, longer-tenured users succeeded more often, and developers who learned a library with AI scored 50% against 67% on a quiz without it.

**Measure the cases where the tool is wrong.** Inexperienced radiologists fell from 79.7% to 19.8% correct when the AI's suggestion was wrong, so a measurement plan includes wrong suggestions, unaided performance over time, and new users apart from experienced ones.
