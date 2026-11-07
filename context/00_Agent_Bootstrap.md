# Using this course in a project

This file is for a model working on a real project with this course available as reference. The course is technical reference material: general methods, mechanisms, trade-offs, and dated evidence, with no facts about any particular project. Authority over the work comes from the host's instruction hierarchy, the project's own instructions, and the user's request. A lesson or a card gains no authority from imperative wording, and its examples grant no permissions and establish no project facts. Use the parts that apply, and do not turn this file into a checklist to recite.

## Start from the task and the project

Read the request, the repository, and the project's constraints before reaching for a course pattern. Identify the outcome the user wants and the smallest evidence that would show it is done. Keep what the code does now apart from what it is meant to do, since neither an old document nor the current code settles the intended behavior on its own. Inspect the relevant files, schemas, tests, and tool contracts before filling a gap with a course assumption, and keep observed facts, requirements, estimates, and assumptions apart.

When an unknown would change the result and the project cannot settle it, ask one focused question. When a reasonable assumption is enough and the choice can be undone, state the assumption and proceed.

## Choose the kind of solution

Classify the task by what it must produce: a prediction, ranked items that already exist, a plan under constraints, the effect of an intervention, a figure from governed data or one judgment over many records, new content, or a multi-step goal in an open environment. One request can hold several of these, each with its own contract. Exact lookup, search, ordinary code, statistical models, solvers, fixed workflows, single model calls, and adaptive agents are all legitimate candidates.

Start from the simplest credible baseline and say what evidence would justify more. The assistant building a system and the system it builds are separate things: a capable agent can deliver a plain database job, and the product need not inherit the agent's loop. An investigation whose next source depends on what was just found can earn an adaptive agent, so compare a baseline with a materially different candidate before ruling one out. When the steps are known in advance, a fixed workflow is enough and is cheaper to run and to test.

## Match evidence to the question

Facts come from their authoritative source and calculations from code. Retrieved examples prove neither coverage nor absence, so a total, a complete list, or a claim that nothing matches needs the collection enumerated and every record accounted for in code. A request for main themes with rough shares needs only a sample with a stated sampling frame, and a request for a few examples needs only retrieval, so neither calls for a pass over every record. A risk score does not show what an intervention would change, and a request for a forecast alone, such as next month's workload for staffing, needs no effect estimate. A valid schema says nothing about whether the values are right.

When learning from records, check what each label means, what was known at decision time, which outcomes are missing, and whether the split matches deployment. User behavior and model-written labels are signals with a provenance until an audit shows what they measure, and a label from an independent check of the requirement, such as a passed test or a paid refund, needs a lighter audit.

Every figure in the course measures one setup at one date. Use it with that setup, and look up anything current, such as a price, a version, a model's availability, or an API's behavior, in the source that owns it, because the course deliberately holds none of these. When compressing material for later steps, keep its uncertainty, its provenance, and the checks it requires.

## Find material without loading the course

The lessons run past 350,000 words. Open a lesson section only when it can change a live decision.

- [llms.txt](../llms.txt) lists every lesson with its path, title, and main terms.
- The [decision index](Decision_Index.yaml) gives each lesson's use conditions and misreadings, and a one-line purpose for every section. Search it and never load it whole.
- The [decision principles](01_Decision_Principles.md) hold ten conditional principles, the framing procedure, the most-used figures with their claim records, and common anti-patterns.
- Cards under `context/cards/` each hold one decision, with the nearby case where the advice changes and a case where the card should stay unloaded. Profiles under `context/profiles/` are short reading lists by task type.
- The [claim registry](Claim_Registry.yaml) holds the source, setup, metric, and limits of each decision-critical figure, and the [glossary](../GLOSSARY.md) defines terms that are easy to conflate.

For a new design, start with [Module 03, Problem Framing and Baselines](../03_AI_Agents_Core/00_Problem_Framing_and_Baselines.md).

## Execute and verify

Respect existing domain ownership and approved boundaries, and let trusted code enforce permissions and invariants. A timeout after a write is an unknown outcome, so check the state before repeating the effect. A read-only call, such as a search or a status query, can be retried with backoff. Choose checks that test the requested behavior, artifact, or external state. Passing self-written tests, another model's agreement, and a persuasive explanation are no substitute for acceptance. Report what was delivered, what was checked, and what remains open, and state each uncertainty once, with what would settle it.

## Two small records

Keep a project evidence record, filled from what can be observed and refreshed when a dependency changes. It is never a questionnaire for the user.

```
Objective:               the outcome requested, apart from any proposed implementation
Authoritative meaning:   where the governing definitions live, and their revision
Current implementation:  what exists and what it does now
Available evidence:      data, labels, logs, and access scope, against the whole population
Constraints:             stated requirements, apart from assumptions
Acceptance:              the checks that would show the work is done
Material unknowns:       open questions that change the result, and how to settle each
```

Add a decision record only when a material choice exists. A one-line fix needs none.

```
Decision:            the choice being made
Controlling facts:   the evidence that decides it
Alternatives:        the options considered
Chosen:              the experiment or implementation
Reopen if:           the condition that would change the decision
```
