# A solver status is a claim about the search

**Decision.** How to produce and report a plan or an allocation under constraints, such as a roster, a route, a timetable, or a budget split, and what the language model does around the solver.

**Inputs needed.** The constraints as the stakeholders state them, with their source, the objective, small instances with known answers, and, after each solve, the solver's status, the objective value, the bound or gap, and the limit that stopped it.

**Options.** The model writes the formulation and a solver solves it. A heuristic with a measured gap, when an exact solve is too slow. A direct model answer only for toy sizes, checked by a validator. Constraint elicitation first, when the rules are disputed.

**Starting experiment.** Test the formulation on small instances with known answers, and check each constraint against the source rule it encodes, before solving the full instance.

**Evidence that justifies more machinery.** Decomposition, a stronger solver, or a custom heuristic earns its place when representative instances hit the time limit or the gap stays above what the decision tolerates.

**Failure modes.** UNKNOWN after a time limit is reported as infeasible. FEASIBLE is reported as optimal. The certified optimum of a wrong formulation is accepted because the solver certified it. A validator accepts a plan against a translated model that misread the request.

**Required checks.** Every report gives the status word, the objective, the bound or gap, and the limit. The formulation is tested apart from the solve. The report says that a certified result certifies the model as written, and who reviewed the model against the rules.

**Where the advice changes.** While stakeholders still dispute the constraints, the work is eliciting and recording them, and a solve run first gives a precise answer to an unsettled question.

**Activation.** Load it for staff rosters, delivery routes under vehicle capacity, exam timetables, or a budget split across campaigns. The contrasting case is a scheduling request whose rules the stakeholders still argue about. Leave it unloaded for ranking search results.

**Sources.** [Module 03, Problem Framing and Baselines: Optimization](../../03_AI_Agents_Core/00_Problem_Framing_and_Baselines.md#optimization-the-model-formulates-and-the-solver-solves). [Module 03, Planning: Classical AI Planning](../../03_AI_Agents_Core/04_Planning.md#classical-ai-planning-theoretical-foundations). Claims `cp-sat-solver-statuses`, `llm-direct-optimization-feasibility`, `optimization-benchmark-errors`, `pddl-translation-solvable-not-correct`, `frontier-llm-planning-with-validator`.
