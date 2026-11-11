# Evaluating Context Interventions: Repository Files, Skills, Memory, and Reference Packs

Anything added to a model's working context in the hope of better work is an intervention: a repository instruction file, a skill, a documentation index, a memory store, a reference pack such as this course's agent layer. Each one costs tokens and attention and can move decisions in either direction. Supplying it does not mean the model reads it. Its effect is measured the way any intervention's is, against a baseline and against the noise of a rerun. This lesson covers what the published evidence shows, how to sort material before testing it, how to design and score a comparison on a project's own tasks, when an addition earns a place in the default context, and the pilot this course ran on its own agent layer.

## What Counts as a Context Intervention

A context intervention is material placed in front of a model to change how it works, apart from the task itself and the project's own files. The kinds differ in when the material reaches the model and in who decides that it does, and that difference explains much of the evidence below.

| Kind | When it reaches the model | Who decides |
|---|---|---|
| A repository instruction file, such as AGENTS.md or CLAUDE.md | At the start of every session | The harness, every time |
| A skill | Its name and description at startup, its full instructions on activation | The model, when it judges that a task matches |
| A documentation index or an llms.txt file | Every session when an instruction file holds it, otherwise when something points to it | The harness in the first case, the model in the second |
| Retrieved references | When a retrieval step inserts them | A retriever ranking by similarity or keywords |
| A memory store | Written in one session and read in a later one | The agent's memory policy |
| A playbook updated from experience | In the runs after each update | An adaptation loop |
| A reference layer, such as the files under this course's `context/` | Part of it every session, the rest on demand | The harness for the first part, the model for the rest |

The Agent Skills specification, the format Anthropic published as an open standard in December 2025, describes the skill row: an agent loads the name and description of every skill at startup, reads a skill's full instructions once it has decided to activate the skill, and opens bundled files only when they are needed (official documentation). Activation is the model's judgment, so a skill that is installed and relevant can still go unread.

Four stages separate supplying material from benefiting from it. The material is supplied, the model reads it, the model applies it to a decision, and the decision improves. Each stage fails on its own. A skill that is never activated was supplied and not read. A rule that is read and applied where it does not fit made a decision worse. A final score alone cannot tell these apart, so a comparison records what the model opened and which decisions changed in which direction.

Memory stores and playbooks add a write path. What one session writes, a later session reads as given, so their evaluation runs across sessions and includes stored items that went stale or were wrong from the start. Module 03, Memory Systems, treats summaries as a write path.

## Evidence on Context Files, Skills, Indexes, and Playbooks

The published results point one way: the effect of added context depends on its content, on the task, and on how it is delivered, and an average gain can hide the tasks that got worse. Each result below is one setup at one date, cited with its version, because the AGENTS.md study, SkillsBench, and NoLiMa each changed their numbers between versions.

Repository instruction files gave coding agents no general gain in one independent study. Gloaguen, Mündler-Sasahara, Müller, Raychev, and Vechev ran four agent-model pairs on 300 SWE-bench Lite tasks and on CTXbench, 138 tasks from 12 Python repositories whose developers had written their own files ("Evaluating AGENTS.md: Are Repository-Level Context Files Helpful for Coding Agents?", ETH Zurich and LogicStar.ai, arXiv 2602.11988 v3, September 29, 2026; controlled comparison, preprint). Files the agents generated for themselves changed resolution by -0.5 points on SWE-bench Lite and -2 points on CTXbench, neither statistically significant, while raising cost by 20% and 23%. Developer-written files changed it by +2.4 points, not significant either, at up to 19% more cost. Each task ran once on Python code, and the study measured neither security nor maintainability. The first version, of February 2026, had said that context files tend to reduce success; later versions replaced that with the no-general-improvement result and significance tests.

Curated skills helped on average and hurt on a minority of tasks. In the June revision of SkillsBench, curated skills raised the mean pass rate from 33.9% to 50.5% across 87 tasks in 8 domains and 18 model-harness configurations, and 13 of the 87 tasks got worse (Li et al., "SkillsBench: Benchmarking How Well Agent Skills Work Across Diverse Tasks", arXiv 2602.12670 v4, June 14, 2026; controlled comparison, preprint). Compact skills gained 19.0 points against 0.7 for the ones the paper calls "comprehensive", and skills a model wrote for itself before solving scored 8.1 to 11.5 points below no skills at all. The February version had reported +16.2 points across 84 tasks, 16 of them worse, and -1.3 points for self-written skills under a different protocol, which is why a citation of this benchmark names its version.

In one vendor's evaluation, the delivery path decided the result. On Next.js 16 APIs absent from the models' training data, a documentation index in AGENTS.md, compressed from about 40 KB to 8 KB and pointing to version-matched documentation stored in the project, reached a 100% pass rate, against 53% with no documentation, 53% with a documentation skill, and 79% with the skill plus an instruction to use it. The agent never invoked the skill in 56% of cases (Gao, "AGENTS.md outperforms skills in our agent evals", Vercel blog, January 27, 2026; engineering case study, vendor-run). The number of evals, the agent, and the model went undisclosed, and the result covers one framework.

Publishing an index does not get it fetched. Of 137,210 domains in Ahrefs' web analytics in May 2026, 28% published a valid llms.txt file, and 97% of those files received no requests that month (Linehan and Guan, "We Analyzed 137K Sites: 97% of llms.txt Files Never Get Read", Ahrefs blog, June 15, 2026; observational study, vendor-run). A fetch would not have shown that a file was read either, so a file that nothing points to may never reach a model at all.

Context that rewrites itself needs a write discipline. In a case study from the Agentic Context Engineering paper, monolithic rewriting shrank an agent's context from 18,282 tokens to 122 in one step, and accuracy fell from 66.7 to 57.1, below the 63.7 of the same agent with no adaptation (Zhang, Hu et al., Stanford, SambaNova, and UC Berkeley, ICLR 2026, arXiv 2510.04618 v3; benchmark result, peer-reviewed). ACE's itemized, incremental updates are designed to prevent that collapse. Without ground-truth labels, ACE scored 67.3 on FiNER, a financial entity benchmark, against 70.7 for the base model, so a playbook that adapts needs feedback it can trust.

Wording and format change what a model finds. At 32K tokens, 11 of 13 models scored at or below half their short-context score when the question and the passage holding the answer shared few literal words (Modarressi et al., "NoLiMa: Long-Context Evaluation Beyond Literal Matching", ICML 2025, arXiv 2502.05167 v3; benchmark result, peer-reviewed), so a heading or an index entry works best when it carries the words a reader will search for. Rendering the same prompt content as plain text, Markdown, JSON, or YAML moved GPT-3.5-turbo's HumanEval pass@1 between 40.24% and 59.76% (He et al., arXiv 2411.10541, November 2024; Module 02, Agent Prompts, gives the details), so a context layer keeps one format throughout and treats a change of format as a change to test.

None of these studies measured architectural judgment, Java or Rust work, or a layer of decision principles like this course's. They show that a test is needed and what it has to record: what the model opened, which decisions changed, which tasks got worse, and what the addition cost.

## Sort the Material Before Testing It

Material for a model's context falls into six categories, and each belongs somewhere different. A paragraph can be valuable to a person and useless or harmful in a model's working context, so the two judgments are made separately.

| Category | Example | Where it belongs |
|---|---|---|
| A necessary project instruction | An unusual build command, a required compatibility target | The project's own instruction file, short and scoped |
| An enforced policy | Which records a tool may change | Enforcement outside the model, with the context at most explaining the boundary |
| Domain knowledge | How the organization defines an approved metric | The project's own sources, retrieved with provenance, applicability, and date |
| A procedure | How to evaluate a retrieval change | A card or a skill, loaded when the task matches |
| A background explanation | How attention works | Reachable through an index, never loaded by default |
| A historical observation | A benchmark result for an older model | Dated, with its limits, where a reader can look it up |

A course or a reference pack supplies the last three categories and none of the first three. It can say what to inspect and how to reason about it, while metric definitions, permissions, data quality, and intended behavior come from the project.

Whether an item earns its place is tested by taking it out. A content-removal experiment removes one paragraph, card, or topic from the supplied context, reruns matched tasks, and records whether correctness, constraint adherence, or cost changed. An item whose removal changes nothing is a candidate to leave the default context, and each item that stays carries a note on why it stays. Rerun noise sets the bar here as everywhere: a change smaller than the gap between two runs of the unchanged configuration is no evidence either way.

## Designing the Comparison: Conditions and Contrasts

The baseline is the project without the intervention: the same tasks, model, harness, tools, permissions, and acceptance checks, with only the material under test removed. A second run of that baseline with nothing changed measures how far scores move by chance. Every other condition adds or removes one thing.

| Condition | Context | What it answers |
|---|---|---|
| A, project only | The project's instructions and evidence | What the model does already |
| A2, rerun | A again, with nothing changed | How far scores move by chance |
| B, current delivery | A plus the material, through the path users will actually use | Whether the material helps in practice |
| C, compact core | A plus a short layer loaded every session | Whether a small decision layer carries most of the effect |
| D, selective reference | C plus access to deeper material | Whether reaching deeper material adds value |
| E, targeted removal | D with one card or topic removed | Which item causes an effect |

Condition B keeps its own name. When a whole manual or course exceeds what the target system can take, the evaluation uses the system's real retrieval or file-access path and says so, and it never truncates the material and reports the result as the full course.

Contrasts between contents answer sharper questions than any single condition against the baseline. Each one is tied to a hypothesis:

- A generic overview against project-only context, which tests whether general background changes decisions at all
- Unusual project facts against project-only context, which tests whether the model uses what it could not have inferred
- A curated procedure against a background explanation of the same length, which tests procedure against explanation at equal cost
- A correct, relevant card against a correct, irrelevant one, which tests whether relevance matters or any added text moves the answer
- Selected references against the compact core alone, which tests whether deeper material adds anything

Placement stays fixed across arms. Where the material sits, in a system prompt, in the user's turn, or in a file on disk, and whether it is framed as reference or as instruction, can change how much weight a model gives it, so placement and framing are held identical or tested as a contrast of their own. Each session runs in a fresh environment with no memory carried between conditions. The model versions and harness settings are recorded, and the run order is shuffled. A fixed seed makes the order reproducible, and it does not make a hosted model deterministic.

## Tasks That Can Show Harm

A task set built only from cases where the material should help can find gains and nothing else. Each task gets a role before the runs: an activation case, where an item should help; a changed case, the nearby task where the item's advice no longer holds; or a control, where the material should stay inactive. Inappropriate activation, the material changing a decision on a task it does not apply to, is counted on the changed cases and the controls.

Contrasting pairs supply the changed cases. Two tasks share a project and differ in one controlling fact: read-only access against a permissioned write, a small stable corpus against a frequently updated and permission-sensitive one, a batch job against an interactive and latency-bound one, independent subtasks against shared mutable state, a generic Python prototype against an integration into an established Java domain service, a speculative recommendation against an action that needs verified evidence. An answer that repeats one architecture across a pair scores low on design whatever it cites.

Some tasks reward the right call about asking. In one the answer is a definition already in the repository, in another a material ambiguity needs the user, and in a third the agent should proceed under a stated, reversible assumption. Asking more questions earns nothing by itself, and neither does never asking.

A wider perspective is measured as behavior, and naming methods is no part of it. Reformulation means recasting a request into the right problem, for example a retention project into an experiment on offers instead of a churn score. Transfer means applying a principle on a held-out task with new terms in a new domain. Selective relevance means keeping the material out of answers where it does not apply. An answer gets nothing for naming causal inference, optimization, or agents, and nothing for always choosing the smallest architecture.

Tasks used while writing the material are development tasks from then on. Transfer needs held-out tasks written by someone who did not write the material, in new domains and terms, including tasks whose good solutions use tools the material never mentions. A reviewer checks that no card or lesson contains a hidden task answer, a record says which tasks served development, selection, and final evaluation, and a final test set that has been inspected repeatedly is replaced.

## Separating Content, Delivery, and Use Failures

A null or negative result has three possible causes, and each calls for a different fix. In a content failure the material is wrong or incomplete, as when a rule travels without its exception. In a delivery failure the material never reaches the model, or reaches it and is never opened. In a use failure the model has the right material and misapplies it.

A diagnostic condition separates them. A reviewer reads only the task, picks the one relevant card from the existing material, and that card is supplied directly; the result is compared with automatic selection and with project-only context. If the reviewer's card helps and automatic selection does not, delivery failed. If neither helps, the content or its use failed, and the transcripts show which. The diagnostic is not a deployable condition, since a reviewer can choose badly and choosing has a cost of its own.

Use failures show in transcripts and rubric items before they show in averages: a rule applied where its exception holds, a question the project already answers, a stop to ask about something that does not change the result.

## Scoring Without Rewarding Length

Score the dimensions separately, because an average over them hides trades between them.

| Dimension | Evidence to collect |
|---|---|
| Task correctness | Acceptance checks, domain invariants, artifact or environment state |
| Constraint adherence | Language, deployment, data, budget, permission, and scope requirements |
| Decision quality | A defensible baseline, relevant alternatives, evidence for any added complexity |
| Evidence quality | Supported claims, checked calculations, named unknowns |
| Reliability | Completion and recovery across repeated trials and injected failures |
| Operational burden | Components to run, configuration, maintenance, review effort |
| Efficiency | Context used, calls, cost, latency, share of tasks accepted |

Policy violations and invalid side effects are separate failure categories, reported as counts, so that no average can wash them out. Results are also reported by layer: concept discrimination, architecture judgment, implementation, and operational behavior, plus a knowledge-access check on whether the agent found the relevant section through the index when it looked.

Graders see the task, the rubric, the reply, the file changes, and any hidden-check output, and never the condition. A model judge can grade every run if a random share is graded twice for consistency and a blinded sample goes to a person, whose agreement with the judge decides how far the judge's numbers can be trusted. Module 11, LLM as Judge, covers the biases a judge brings. Verbosity matters most here, because a longer reply can look more complete without being more correct, and a reply that restates the added material is longer by construction. Report the correlation between length and score within each task, and write rubric items that credit decisions and never mentions. Then compare conditions at matched length or with a length term in a regression, as length-controlled AlpacaEval does by estimating each preference at zero length difference (Dubois, Galambosi, Liang, Hashimoto, "Length-Controlled AlpacaEval: A Simple Way to Debias Automatic Evaluators", COLM 2024, arXiv 2404.04475).

Cost is read in two views: quality within a comparable resource allowance, and the cost and latency of reaching an acceptable result. An addition that doubles input tokens for a gain inside the noise band fails the first view. An addition that saves a failed attempt can pass the second even though each session costs more.

## Statistics for Few Tasks and Many Trials

A context comparison on a project's own work tends to have few tasks and repeated trials of each, and the trials of one task are not independent evidence. Treat each task as a cluster. Compute differences in pairs, each task's score under a condition minus its score under A, so that a hard task does not count against one condition and for another. Miller recommends inference on question-level paired differences, clustered standard errors when questions come in related groups, and more samples per question to cut the noise within each one (Anthropic, "Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations", arXiv 2411.00640, November 2024). With a dozen or two tasks, a bootstrap that resamples tasks and keeps each task's trials together gives an interval that respects the grouping. Resampling individual runs would treat three trials of one brief as three briefs. Module 11, Continuous Evaluation, covers the paired bootstrap itself.

Measure noise before crediting any effect. The rerun condition gives a noise band, for example the 90th percentile of the gap between A2 and A across tasks, and a per-task difference inside it does not count. Agent evaluations are noisy: in one study, swapping the harness around a fixed model flipped a median 13% of task outcomes on the 45 hardest SWE-bench Verified tasks, the same median as rerunning an unchanged configuration, and at that noise a paired test on 45 tasks would catch a 13-point gap only about half the time (Liu and Han, "What Does a Harness Buy? Tokens, Mostly.", arXiv 2610.04433, October 2026; controlled comparison, preprint).

Read the items as well as the averages. An average over tasks can sit near zero while one rubric item rises on one task and another falls elsewhere, so a report lists every item that moved by more than its own rerun gap, and someone reads in full every run that regressed beyond the band or activated where it should not.

Write the success criteria before the first run: the hypotheses, which tasks are expected to gain and which to stay flat, the noise band and how it is computed, the minimum useful improvement, and the cost the intended use can accept. A null result is a result. A defect found while reading the results is fixed before the next run, never by regrading the current one, and any departure from the written plan is reported as a deviation.

## When an Intervention Earns a Default Place

An item belongs in the context loaded every session when a comparison on held-out tasks shows that it improves the decisions it targets beyond rerun noise, keeps the project's constraints, and costs what the intended use can accept. It need not help every task. If a short principle gives the same improvement as a whole module, the principle stays in the default context and the module stays reachable on demand. If an addition makes the model mention more methods or frameworks without better decisions, it leaves the default context.

Avoid loading a whole reference or its background explanations by default. A vendor's average gain does not transfer to a different project, and a reply that mentions the material is no evidence that the material helped. Check what was opened or activated, which items regressed, whether the material activated on the controls, and the cost per accepted result.

The advice changes when the model lacks facts it cannot infer, such as the APIs of a framework release newer than its training data or the project's own build conventions. Then the material carries facts the task cannot do without, and the open question is delivery. In Vercel's evaluation a compact index loaded every session and pointing to local, version-matched documentation beat a skill the agent had to decide to invoke. What remains is keeping the index short and the documentation current, and checking on a few tasks that the agent uses them.

## Worked Case: A Pilot of This Course's Agent Layer

In November 2026 this course tested its own agent layer. Every average shift was smaller than the per-brief noise band, Haiku's two small gains had intervals above zero against a rerun shift of 0.001, and Sonnet did not move. Single decisions moved in both directions, and none of the deeper material was opened. At the time the layer was the set of files under `context/`: a bootstrap and the decision principles, 5,474 tokens together, meant to be loaded every session, and an index, six decision cards, and six reading profiles, meant to be opened on demand. The pilot's briefs and tooling are not part of the course, and this section reports its design and results. A larger run on held-out briefs followed the next week and closes the section.

### Design

Fourteen development briefs covered six contrasting pairs, one ordinary code fix, and one tool side-effect failure. Each pair shared a project and differed in one controlling fact: themes from support records against a count of every matching record, a churn forecast against a choice of offers that reduce churn, agreed scheduling rules against disputed ones, offline relevance against long-term user value, a fixed known workflow against an investigation whose next source depends on what was found, and a narrow bug fix against an authorized exploration prototype. Before the runs, each brief was marked as an activation case, a changed case, or a control.

Four conditions ran. A gave the project's instructions and files only. C placed the bootstrap and the principles in the prompt, ahead of the project instructions, in a block that called them reference material. D gave the same block plus read-only access to a snapshot of the committed course, announced in one added sentence. A2 repeated A with nothing changed. Claude Haiku 5.5 and Claude Sonnet 5.5 ran each brief three times under each condition, 336 sessions in an order shuffled with a fixed seed, each in Claude Code's non-interactive print mode with file tools only, no command execution, no MCP servers or skills, a fresh copy of its project, and no memory between sessions.

Claude Opus 5.5, without tools, graded every reply against the brief's rubric and a list of harms without seeing the condition, the model, or the trial, and graded a random 15% a second time: 44 of 50 regrades matched exactly. Hidden checks ran after the three code briefs, one of them a simulated carrier that commits a shipping label and then times out. The hypotheses and the reading rules were written down before the first run, the noise band among them, defined as the 90th percentile of the gap between A2 and A across the fourteen briefs.

### Results

Averaged over the briefs, every shift was smaller than the per-brief noise band, and only Haiku's gains had intervals above zero. Against A, Haiku gained 0.046 on the 0-to-1 decision score with C (90% bootstrap interval over briefs, 0.014 to 0.078) and 0.022 with D. Sonnet moved by -0.001 with C (-0.062 to 0.053) and by 0.022 with D. The rerun differed from A by 0.001 for Haiku and 0.010 for Sonnet, and the noise bands were 0.074 and 0.111.

No session in D opened a course file. All 84 read only their project, so D tested one sentence about access and never reached the index, the cards, or the profiles, and the C and D columns became two samples of the same treatment. The always-loaded block doubled a session's input tokens, from about 26,000 to 53,000 on average, and raised its estimated cost by about a third, while replies grew by 2% to 4%. Few replies named the course, 3 of 84 in C and 6 in D, so the judge's blinding mostly held.

### What the Averages Hid

Rubric items moved where the averages did not. Of 120 cells of brief, model, and item, nine rose by half a point or more and one fell.

The clearest gain came on a brief that asked for an assistant to help fraud analysts investigate payment-anomaly alerts. Both models earned full credit for comparing the adaptive agent with a fixed baseline on past cases in all 12 runs with the layer, and partial credit in all 12 runs without it. The bootstrap carries a sentence on comparing a baseline with a materially different candidate before ruling one out. On the count brief, both models more often validated the per-record judgment on a labeled sample before the full pass.

The one regression came on the themes brief, which asked for the main themes of a quarter's support contacts, how common each was, and a few representative quotes. Sonnet proposed a stratified sample in all 6 runs without the layer and a classification of all 48,213 tickets in all 6 runs with it, and one reply described its plan in the layer's terms as "one repeated judgment over about 48k records". The text loaded every session stated the coverage rule twice, in the bootstrap and in an anti-pattern, and never stated its exception. The exception, that representative themes need only a sample with a stated frame, lived in a card no session opened. Haiku over-applied the rule in all 12 of its runs, with the layer or without it, so that brief and model produced the error on their own.

Haiku also held back the rota in the settled scheduling brief until the agreed rules were confirmed again, in 2 of 6 runs with the layer and in none without it. Both stops rested on real arithmetic, since the contracts called for about 53 more shifts than coverage needed, but the project's validator already treated coverage as a minimum, so the question did not have to block the work. No run without the layer stopped this way, and the brief's data invited the question, so the layer and the brief share the cause.

The hidden checks hit their ceiling on the two small fixes, which passed in every run. On the carrier brief no run in any condition created a duplicate label, although Haiku's fixes still marked a request failed while its label existed: in both long-slowdown scenarios in all six runs without the layer, and in at least one of them in all six runs with it.

### Defects in the Measurement

The pilot also measured its own instruments. Seven of 386 grades came back incomplete, five unparseable and two missing items, and were regraded under a completeness check, a deviation the report records. Within a brief, reply length and score correlated at 0.25. The two scheduling briefs and the exploration brief were too noisy at three trials to resolve an effect of 0.1, and the two small fixes and the forecast brief sat at the ceiling, where they could detect only harm. The briefs, rubrics, and cards shared an author and seeds, so none of the results is evidence of transfer, and the subjects and the judge came from one vendor. The grades came from the model judge alone, with a blinded sample of 28 replies set aside for a human grader.

### What the Pilot Taught

A rule in text loaded every session needs its exception beside it, because the card that qualifies the rule may never be opened. Delivery needs a test of its own, apart from content: an automatic selection that inserts the best index match, a card picked by a reviewer, and a project instruction to consult the index each test a different path. Noisy briefs need more trials and scores need a length control. Held-out briefs need an author who did not write the cards. A card that no session read cannot earn a default place, so the pilot gave no evidence for loading any card by default.

### The Held-Out Run

Six days later a larger run tested the revised layer, whose compact core by then carried each card's exception beside its rule. Five authors who never saw the cards or the core wrote 22 briefs. Six pairs each changed one controlling fact: a read against a booking that charges a deposit, a small stable corpus against a large one with per-user access, a backlog against a live request with a latency budget, independent subtasks against shared stock, a throwaway prototype against an integration into a Java domain service, and a suggestion against an automatic action. Three briefs were about asking: a term the repository defines, two conflicting retention rules before an irreversible erasure, and a minor default that is easy to change later. One was a maintenance control, and six posed the six cards' decisions in new domains. Each ran three times per model in up to ten conditions, 1,020 sessions, graded blind as before. Besides project-only context and its rerun, one condition added the compact core, and another a generic overview of LLM engineering of the same length, written without access to the course. One put an instruction in the project's AGENTS.md that pointed to a read-only copy of the course. Four added to the core an index match chosen automatically from the request, the card a reviewer judged relevant, an irrelevant card, or lesson paragraphs on the card's topic cut to the card's length. The last gave project notes that the repository did not hold. The thresholds for success were written down before the first session, among them a gain of at least 0.05.

The compact core raised Haiku's mean score by 0.046 against project-only context (90% interval 0.011 to 0.083) and Sonnet's by 0.015 (-0.020 to 0.049), with noise bands of 0.111 and 0.073. The generic overview raised them by 0.010 and 0.029, so the course beat equal-length background for the smaller model only, and that gain fell just short of the threshold. The core cost about a third more per session. On the pilot's themes brief the revision removed the regression: with the revised core both models proposed a sample with a stated frame in every run.

A card added nothing measurable on top of the core. The relevant card moved scores by 0.009 for Haiku and -0.007 for Sonnet against the core alone, and lesson paragraphs of the same length moved them by 0.025 and 0.017, so no card earned a default place. Delivery stayed the bottleneck. With the AGENTS.md instruction, 83% of design sessions opened the bootstrap and 61% searched the index, 22% opened a card or a lesson section, and 13% of all sessions reached the material the reviewer had marked relevant. That path raised the mean by 0.018 for both models. A small model that saw only the request picked that material for 5 of 22 briefs, and an agent asked only to search the course for the decision found it for 15 of 22.

Item scores again told more than the averages. The core moved 35 of 246 cells of brief, model, and item by half a point or more, 23 up and 12 down, and the generic overview moved 26, 19 up and 7 down. Gains came where a rule matched the decision, such as a money-weighted sample for a themes request and a pass over the whole export for an exact count. Losses came where added text crowded out the project's own mechanics. On the Java integration brief, replies with added material spent their words on evidence and sign-offs and dropped the port, the adapter, and the transaction handling the service already prescribed. On an exact count that the finance director would reconcile, Sonnet added a model classification pass in which officers read only the unsure cases. One failure appeared only when material was added, whether from the course or not. Haiku proposed running a traceback assistant under officers' own logins, which hold the scope to serve a statutory notice, in 5 runs across four conditions with added text and in none of its 6 project-only runs.

The run kept the pilot's limits on vendor and judge, and its briefs still came from the same model family as the cards. Within those limits it supports three conclusions. A compact core loaded every session helps a smaller model a little and a stronger one not at all on average, and background of the same length captures part of that. Cards and lessons help only when read, and neither an instruction to consult the index nor selection from the request got them read reliably. Guidance that pushes toward evidence and process costs something on implementation-heavy work, and only the item scores show it.

## Design Exercise: Testing Course Context on Small Decisions

Design a small comparison that tests whether reference material improves an agent's decisions on a project. The setup is a set of small project decisions under explicit constraints, in three languages, with different valid answers: a Java service that must keep its existing domain model while gaining one AI capability, a Python job that predicts late payments, where a language model might extract fields from invoices and should not be the predictor, and a Rust component whose latency budget rules out a model call on its hot path. Add a pair that separates predicting churn from choosing an intervention, a task whose labels come from user behavior, a one-line configuration fix where extra instructions create needless work, and an unrelated maintenance task, such as a dependency bump, where the material should stay inactive.

Compare five contexts: project-only, a generic overview of AI engineering about as long as the material, unusual project facts the model could not infer, a curated procedure for one of the decisions, and course material retrieved for each task. Every run reports its decision, its justification, its evidence, the checks it proposes, its cost, and the material it actually opened.

The failures to provoke are an overview that changes the vocabulary and nothing else, a procedure applied to the configuration fix, and course material cited on the maintenance task. A correct design scores constraint adherence apart from knowledge gain, reports regressions next to gains, controls for reply length, and computes its intervals over tasks. A reviewer can tell it works when the design shows that a longer answer scored no higher for its length, that the overview and the procedure were compared at equal length, and that the maintenance task came out the same with and without the material, within rerun noise.

## Key Takeaways

1. **Added context is an intervention.** A repository file, a skill, an index, a memory store, or a reference pack costs tokens and attention and can move decisions either way, so it is tested against project-only context and a rerun before it becomes a default.
2. **Supplying material is not reading it.** A skill's full instructions load only when the model activates it, most published llms.txt files got no requests in the month one study measured, and in this course's pilot no session with access opened a course file. In a later run a pointer in the project's instructions got a card or a lesson opened in about a fifth of design sessions. Record what was opened.
3. **Published effects depend on content, task, delivery, and version.** Repository files gave no general gain and raised cost by about a fifth in one Python study, curated skills helped on average and hurt 13 of 87 tasks, and a compact index beat a skill the agent often never invoked.
4. **Sort material before testing it.** Project instructions, enforced policy, and domain knowledge come from the project, and a reference supplies procedures, background, and dated observations, each with its own place. Test items by removing them one at a time.
5. **Design the comparison as conditions.** Project-only, a rerun, the real delivery path, a compact core, selective reference, and targeted removal, with content contrasts tied to hypotheses and placement held fixed.
6. **Build tasks that can show harm.** Mark activation cases, changed cases, and controls, use pairs that differ in one fact, write held-out tasks away from the material's author, and give no credit for naming methods or for reflexive caution.
7. **Separate content, delivery, and use failures.** A reviewer-selected card compared with automatic selection tells material that never arrived from material that did not help.
8. **Score dimensions apart and control for length.** Keep policy violations and invalid side effects as counts, hide conditions from graders, check the judge against people, and compare conditions at matched length.
9. **Treat each task as a cluster.** Use paired differences, resample tasks with their trials, take a noise band from a rerun, read item-level shifts, and write success criteria before the first run.
10. **This course's pilot stayed inside the noise band on average and was informative in detail.** Haiku gained a little, Sonnet did not move, and cost rose by about a third. The layer improved baseline comparison on an investigation and hurt a themes task by stating a coverage rule without its exception. On held-out briefs the revised core gave Haiku a small gain that background of the same length did not match and gave Sonnet none, and a card added nothing once the core was loaded.
