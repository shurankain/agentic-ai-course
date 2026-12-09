# Evaluating Context Interventions: Repository Files, Skills, Memory, and Reference Packs

Anything added to a model's working context in the hope of better work is an intervention: a repository instruction file, a skill, a documentation index, a memory store, a reference pack such as this course's agent layer. Each one costs tokens and attention and can move decisions in either direction. Supplying it does not mean the model reads it. Its effect is measured the way any intervention's is, against a baseline and against the noise of a rerun.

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

The skill row follows the Agent Skills specification, which Anthropic published as an open standard in December 2025: an agent loads every skill's name and description at startup and reads a skill's full instructions only after deciding to activate it (Module 03, Agent Harness Engineering, covers the format). Activation is the model's judgment, so a skill that is installed and relevant can still go unread.

Four stages separate supplying material from benefiting from it. The material is supplied, the model reads it, the model applies it to a decision, and the decision improves. Each stage fails on its own. A skill that is never activated was supplied and not read. A rule that is read and applied where it does not fit made a decision worse. A final score alone cannot tell these apart, so a comparison records what the model opened and which decisions changed in which direction.

Memory stores and playbooks add a write path. What one session writes, a later session reads as given, so their evaluation runs across sessions and includes stored items that went stale or were wrong from the start. Module 03, Memory Systems, treats summaries as a write path.

## Evidence on Context Files, Skills, Indexes, and Playbooks

The published results point one way: the effect of added context depends on its content, on the task, and on how it is delivered, and an average gain can hide the tasks that got worse. Each result below is one setup at one date, cited with its version, because the AGENTS.md study and SkillsBench each changed their numbers between versions.

Repository instruction files gave coding agents no general gain in one independent study. Gloaguen, Mündler-Sasahara, Müller, Raychev, and Vechev ran four agent-model pairs on 300 SWE-bench Lite tasks and on CTXbench, 138 tasks from 12 Python repositories whose developers had written their own files ("Evaluating AGENTS.md: Are Repository-Level Context Files Helpful for Coding Agents?", ETH Zurich and LogicStar.ai, arXiv 2602.11988 v3, September 29, 2026; controlled comparison, preprint). Files the agents generated for themselves changed resolution by -0.5 points on SWE-bench Lite and -2 points on CTXbench, neither statistically significant, while raising cost by 20% and 23%. Developer-written files changed it by +2.4 points, not significant either, at up to 19% more cost. Each task ran once on Python code, and the study measured neither security nor maintainability.

Curated skills helped on average and hurt on a minority of tasks. In the June revision of SkillsBench, curated skills raised the mean pass rate from 33.9% to 50.5% across 87 tasks in 8 domains and 18 model-harness configurations, and 13 of the 87 tasks got worse (Li et al., "SkillsBench: Benchmarking How Well Agent Skills Work Across Diverse Tasks", arXiv 2602.12670 v4, June 14, 2026; controlled comparison, preprint). Compact skills gained 19.0 points against 0.7 for the ones the paper calls "comprehensive", and skills a model wrote for itself before solving scored 8.1 to 11.5 points below no skills at all. The February version had reported +16.2 points across 84 tasks, 16 of them worse, and -1.3 points for self-written skills under a different protocol, which is why a citation of this benchmark names its version.

In one vendor's evaluation, the delivery path decided the result. On Next.js 16 APIs absent from the models' training data, a documentation index in AGENTS.md, compressed from about 40 KB to 8 KB and pointing to version-matched documentation stored in the project, reached a 100% pass rate, against 53% with no documentation, 53% with a documentation skill, and 79% with the skill plus an instruction to use it. The agent never invoked the skill in 56% of cases (Gao, "AGENTS.md outperforms skills in our agent evals", Vercel blog, January 27, 2026; engineering case study, vendor-run). The number of evals, the agent, and the model went undisclosed, and the result covers one framework.

Publishing an index does not get it fetched. Of 137,210 domains in Ahrefs' web analytics in May 2026, 28% published a valid llms.txt file, and 97% of those files received no requests that month (Linehan and Guan, "We Analyzed 137K Sites: 97% of llms.txt Files Never Get Read", Ahrefs blog, June 15, 2026; observational study, vendor-run). A fetch would not have shown that a file was read either, so a file that nothing points to may never reach a model at all.

Context that rewrites itself needs a write discipline. In a case study from the Agentic Context Engineering paper, monolithic rewriting shrank an agent's context from 18,282 tokens to 122 in one step, and accuracy fell from 66.7 to 57.1, below the 63.7 of the same agent with no adaptation (Zhang, Hu et al., Stanford, SambaNova, and UC Berkeley, ICLR 2026, arXiv 2510.04618 v3; benchmark result, peer-reviewed). ACE's itemized, incremental updates are designed to prevent that collapse. Without ground-truth labels, ACE scored 67.3 on FiNER, a financial entity benchmark, against 70.7 for the base model, so a playbook that adapts needs feedback it can trust.

Wording and format change what a model finds as well. A heading or an index entry works best when it carries the words a reader will search for, since long-context accuracy falls when a question and the passage holding its answer share few literal words, and a change of format is a change to test, since rendering the same prompt as plain text, Markdown, JSON, or YAML moved one model's coding scores widely (Module 02, Context as Computation, and Module 02, Agent Prompts, give both studies).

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

Contrasting pairs supply the changed cases. Two tasks share a project and differ in one controlling fact: read-only access against a permissioned write, a small stable corpus against a frequently updated and permission-sensitive one, a generic Python prototype against an integration into an established Java domain service, a speculative recommendation against an action that needs verified evidence. An answer that repeats one architecture across a pair scores low on design whatever it cites.

Some tasks reward the right call about asking. In one the answer is a definition already in the repository, in another a material ambiguity needs the user, and in a third the agent should proceed under a stated, reversible assumption. Asking more questions earns nothing by itself, and neither does never asking.

A wider perspective is measured as behavior: reformulating a request into the right problem, such as a retention project into an experiment on offers instead of a churn score, transferring a principle to a held-out task with new terms in a new domain, and keeping the material out of answers where it does not apply. An answer gets nothing for naming causal inference, optimization, or agents, and nothing for always choosing the smallest architecture.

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

Policy violations and invalid side effects are separate failure categories, reported as counts, so that no average can wash them out.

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

The advice changes when the model lacks facts it cannot infer, such as the APIs of a framework release newer than its training data or the project's own build conventions. Then the material carries facts the task cannot do without, and the open question is delivery. The Vercel result above is that case: an index loaded every session beat a skill the agent had to decide to invoke. What remains is keeping the index short and the documentation current, and checking on a few tasks that the agent uses them.

## Worked Case: A Pilot of This Course's Agent Layer

In November 2026 this course tested its own agent layer, the files under `context/`: a bootstrap and the decision principles, 5,474 tokens together, meant to be loaded every session, and an index, six decision cards, and six reading profiles, meant to be opened on demand. A pilot on development briefs came first, and a run on held-out briefs followed the next week. The briefs and tooling are not part of the course.

### The Pilot

Fourteen development briefs, most of them contrasting pairs that differed in one controlling fact, ran under four conditions: A, the project only; C, the bootstrap and the principles placed ahead of the project's instructions as reference material; D, C plus read-only access to the committed course, announced in one sentence; and A2, a rerun of A. Claude Haiku 5.5 and Claude Sonnet 5.5 ran each brief three times per condition. Claude Opus 5.5 graded every reply blind to the condition, the model, and the trial, and 44 of 50 regrades matched exactly. The hypotheses and the noise band were written down before the first run.

Every average shift stayed inside the per-brief noise band. Against A, Haiku gained 0.046 on the 0-to-1 decision score with C (90% bootstrap interval over briefs, 0.014 to 0.078) and 0.022 with D. Sonnet moved by -0.001 with C (-0.062 to 0.053) and by 0.022 with D. The rerun differed from A by 0.001 for Haiku and 0.010 for Sonnet, and the noise bands were 0.074 and 0.111. No session in D opened a course file. All 84 read only their project. The always-loaded block doubled a session's input tokens, from about 26,000 to 53,000 on average, and raised its estimated cost by about a third.

Rubric items moved where the averages did not. Of 120 cells of brief, model, and item, nine rose by half a point or more and one fell. On a brief about an assistant for fraud analysts, both models earned full credit for comparing the adaptive agent with a fixed baseline on past cases in all 12 runs with the layer, and partial credit in all 12 runs without it. The one regression came on a request for the main themes of a quarter's support contacts. Sonnet proposed a stratified sample in all 6 runs without the layer and a classification of all 48,213 tickets in all 6 runs with it, because the text loaded every session stated a coverage rule without its exception, that representative themes need only a sample with a stated frame. The exception lived in a card no session opened.

The pilot's lessons shaped the next run: a rule loaded every session needs its exception beside it, delivery needs a test of its own, and held-out briefs need an author who did not write the cards, since the pilot's briefs, rubrics, and cards shared one.

### The Held-Out Run

The revised core carried each card's exception beside its rule. Five authors who never saw the cards or the core wrote 22 briefs. Each ran three times per model in up to ten conditions, 1,020 sessions, graded blind as before. Besides project-only context and its rerun, the conditions included the compact core, a generic overview of the same length written without access to the course, an AGENTS.md instruction pointing to the course, and the core plus the card a reviewer judged relevant, an irrelevant card, or lesson paragraphs of a card's length. The thresholds for success, fixed in advance, included a gain of at least 0.05.

The compact core raised Haiku's mean score by 0.046 against project-only context (90% interval 0.011 to 0.083) and Sonnet's by 0.015 (-0.020 to 0.049), with noise bands of 0.111 and 0.073. The generic overview raised them by 0.010 and 0.029, so the course beat equal-length background for the smaller model only, and that gain fell just short of the threshold. On the pilot's themes brief both models now proposed a sample with a stated frame in every run.

A card added nothing measurable on top of the core. The relevant card moved scores by 0.009 for Haiku and -0.007 for Sonnet against the core alone, and lesson paragraphs of the same length moved them by 0.025 and 0.017. Delivery stayed the bottleneck. With the AGENTS.md instruction, 83% of design sessions opened the bootstrap and 61% searched the index, 22% opened a card or a lesson section, and 13% of all sessions reached the material the reviewer had marked relevant. A small model that saw only the request picked that material for 5 of 22 briefs, and an agent asked only to search the course for the decision found it for 15 of 22.

The averages also hid a cost. The core moved 35 of 246 cells of brief, model, and item by half a point or more, 23 up and 12 down, and the generic overview moved 26, 19 up and 7 down. Losses came where added text crowded out the project's own mechanics: on a brief to add a capability to a Java domain service, replies with added material dropped the port, the adapter, and the transaction handling the service already prescribed.

With subjects and judge from one vendor, the run supports three conclusions: a compact core helps a smaller model a little and a stronger one not at all, cards and lessons help only when read, and guidance toward evidence and process costs something on implementation-heavy work.

## Design Exercise: Testing Course Context on Small Decisions

Design a small comparison that tests whether reference material improves an agent's decisions on a project. The setup is a set of small project decisions under explicit constraints, in three languages, with different valid answers: a Java service that must keep its existing domain model while gaining one AI capability, a Python job that predicts late payments, where a language model might extract fields from invoices and should not be the predictor, and a Rust component whose latency budget rules out a model call on its hot path. Add a pair that separates predicting churn from choosing an intervention, a task whose labels come from user behavior, a one-line configuration fix where extra instructions create needless work, and an unrelated maintenance task, such as a dependency bump, where the material should stay inactive.

Compare five contexts: project-only, a generic overview of AI engineering about as long as the material, unusual project facts the model could not infer, a curated procedure for one of the decisions, and course material retrieved for each task. Every run reports its decision, its justification, its evidence, the checks it proposes, its cost, and the material it actually opened.

The failures to provoke are an overview that changes the vocabulary and nothing else, a procedure applied to the configuration fix, and course material cited on the maintenance task. A correct design scores constraint adherence apart from knowledge gain, reports regressions next to gains, controls for reply length, and computes its intervals over tasks. A reviewer can tell it works when the design shows that a longer answer scored no higher for its length, that the overview and the procedure were compared at equal length, and that the maintenance task came out the same with and without the material, within rerun noise.

## Key Takeaways

1. **Added context is an intervention.** Any added file, skill, index, memory, or reference pack costs tokens and attention and can move decisions either way, so test it against project-only context and a rerun before it becomes a default.
2. **Supplying material is not reading it.** A skill loads only when the model activates it, most published llms.txt files went unrequested for a month, and in this course's pilot no session with access opened a course file. Record what was opened.
3. **Published effects depend on content, task, delivery, and version.** Repository files gave no general gain at higher cost in one study, curated skills helped on average and hurt 13 of 87 tasks, and a compact index beat a skill the agent often never invoked.
4. **Sort material before testing it.** Instructions, policy, and domain knowledge come from the project, and a reference supplies procedures, background, and dated observations, each tested by removing it.
5. **Design the comparison as conditions.** Compare project-only context, a rerun, the real delivery path, and targeted removals, with contrasts tied to hypotheses and placement held fixed.
6. **Build tasks that can show harm.** Mark activation, changed, and control cases, pair tasks that differ in one fact, and get held-out tasks from someone other than the material's author.
7. **Separate content, delivery, and use failures.** A reviewer-selected card against automatic selection tells material that never arrived from material that did not help.
8. **Score dimensions apart and control for length.** Count policy violations and invalid side effects, hide conditions from graders, check the judge against people, and compare at matched length.
9. **Treat each task as a cluster.** Use paired differences, resample tasks with their trials, take a noise band from a rerun, read item shifts, and fix success criteria first.
10. **This course's own test found small effects and a delivery gap.** The compact core gave the smaller model a gain just short of the threshold and the stronger model none, at a third more cost. A rule without its exception caused a regression, and cards added nothing once the core was loaded.
