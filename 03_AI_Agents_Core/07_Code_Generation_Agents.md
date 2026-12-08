# Code Generation Agents: From Autocomplete to Autonomous Development

A coding agent turns a request into a change to a repository: it reads the code, edits files, runs commands and tests, and iterates until a check passes. This lesson covers the decisions around one: which shape of agent fits which work, what evidence says its change is done, how far verification should go for a given change, and what the agent's own tooling exposes. Public benchmarks settle little of this, since they saturate quickly and stop separating the top systems, so a team's own repositories and acceptance checks decide.

## Theoretical Foundations: Program Synthesis

### From Specification to Program

Code generation agents solve the problem of **program synthesis**, automatically constructing a program from a specification. The classical formulation, studied since the 1960s:

**Given:** Specification S (what the program should do)
**Find:** Program P such that P ⊨ S (P satisfies S)

The form of the specification sets its precision, the cost of verification, and whether correctness can be checked automatically at all.

| Specification Type | Example | Verification Complexity |
|-----------------|--------|----------------------|
| **Formal logic** | ∀x. sorted(P(x)) ∧ permutation(x, P(x)) | Automatic (proof assistants) |
| **Input-output examples** | f([3,1,2]) = [1,2,3], f([5,4]) = [4,5] | Automatic (tests) |
| **Natural language** | "Sort the list in ascending order" | Requires interpretation |
| **Types + contracts** | sort: List[T] -> List[T] with pre/post | Partially automatic |

LLM-based code generation is program synthesis from a natural-language specification, the hardest form: natural language is ambiguous, there is no formal way to verify a program against it, and the specification is often incomplete. Much of this lesson is about recovering checkable specifications from it, as tests, contracts, properties, and proofs.

A compiler works on formal languages with precise semantics, through a parse tree and intermediate representations. A language model works on learned representations of text, which is why it can emit code that does not parse, and structured outputs and constrained decoding add formal guarantees on top of its generation.

### Inductive Program Synthesis

When the specification is a set of input-output examples, the task is **inductive program synthesis**, or **programming by example** (PBE). From "hello world" to "Hello World" and "foo bar" to "Foo Bar", a system must derive a capitalize_words function. Classical approaches enumerate programs in order of increasing complexity, encode the problem as a SAT or SMT constraint, or maintain a version space of consistent programs. Language models replaced the combinatorial search with generation, and three failure modes remain: a program that fits the examples without generalizing, one hardcoded to the examples, and examples that admit more than one reading.

## Coding Agent Architecture

### The Agentic Coding Loop

A coding agent runs a loop of four phases, plan, edit, test, and debug, in which the last feeds back into the first. Planning analyzes the task, explores the codebase for the relevant files and the way the existing code works, decomposes the change, and names the files to modify. Editing generates changes as diffs or whole files, checks their syntax, and applies them. Testing runs the existing tests for regressions and the specific tests for the changed behavior, optionally generates new ones, and collects results, coverage, and errors. Debugging reads the failing tests, error messages, and stack traces, localizes the fault to a file and line, forms a hypothesis about the cause, and starts a new plan or edit.

The loop stops in one of three ways: the acceptance contract holds, which is success; an iteration limit is reached, which is partial success or failure; or the agent is stuck repeating the same errors and needs a person. Passing tests are evidence for the first case and never sufficient on their own, and The Acceptance Workflow below says what evidence the contract needs. To avoid endless loops, the agent tracks attempts and error patterns, treats the same error over three or more iterations as a stall, and changes strategy instead of retrying. It asks for help when requirements are unclear or admit several readings, and when the error lies outside the code, in infrastructure or permissions.

### Context and Tools

A coding agent has three parts: a context manager that extracts what the task needs from the codebase, a planning module that turns the task into steps, and an execution engine that acts through one tool layer.

**Context management** caps the quality of everything else, since an agent that sees only the current file misses the interfaces and tests that constrain a change. The context manager indexes the repository's structure, with embeddings for semantic search and a dependency graph, searches it for the files a task needs, expands the selection with what those files import, call, and inherit, and truncates to the token budget by relevance. Indexing can treat whole files as units, which is simple and wasteful, split code at functions and classes with a parser for each language, use overlapping windows of lines, which is universal and may cut logical blocks, or find semantic boundaries with embeddings.

**Planning** follows Module 03, Planning: steps that name an action, a target file, and a change, each with a success criterion such as passing tests or a clean compile, arranged in sequence, as branches on test results, as nested subtasks, or as loops over files. A compile or test failure, an unexpected dependency, or a repeated error triggers a new plan.

**The tool layer** covers files (read, write atomically, apply a diff), code search (pattern or semantic search, definitions, references), execution (shell commands with a timeout, test runs with parsed results, compilation and type checks), and version control (diff, status, a file's history). Every tool runs inside an isolated environment, a container or a virtual machine, since the agent executes code it wrote from text it read.

### Where the Loop Runs

The same loop ships in shapes that suit different work.

**IDE tools** put a model inside the editor at three depths. Inline completion offers ghost text built from the current file and open tabs. Chat and selection edits work over an index of the repository and return a diff to accept or reject. Agent mode plans a change across files, runs terminal commands and tests, and iterates on failures until a check passes. GitHub Copilot and Cursor made these depths familiar.

**Terminal agents**, such as Anthropic's Claude Code and OpenAI's Codex CLI, run on the developer's machine or a server with full access to the repository: they read any file, run any command, install dependencies, run containers, and commit. Full access is why they need the containment that Module 14, Agent Security describes.

**Hosted and cloud sandbox agents**, such as Devin and OpenAI's Codex, take an assignment, clone the repository into their own environment, and return a pull request or a message. The sandbox isolates the work and limits interaction, which suits batches of well-specified tasks reviewed later better than exploratory debugging. **Open-source agents** such as OpenHands let a team self-host the same loop with any model, so code and data stay in the team's infrastructure.

The shapes grew toward each other, with IDE vendors adding cloud agents and hosted agents adding persistent environments, and the split that lasts is between synchronous and asynchronous work. A synchronous agent is a tool used in real time, better for exploration, debugging, and iterative development. An asynchronous agent is a colleague given a bounded, well-specified task, whose pull request is reviewed later. Many teams combine an IDE agent for interactive editing, a terminal agent for repository-wide automation, and a cloud agent for batches. Several agents in parallel help with large refactors across many files, changes that span repositories, simultaneous frontend, backend, and test work, and migrations, while most day-to-day work, a feature, a bug fix, or tests for a bounded scope, needs one agent.

### Patterns Worth Copying

Four features of Claude Code are worth reading as agent-architecture patterns, because each answers a failure mode this module describes. **Sub-agents** partition work so parallel effort does not contend, which is the decomposition lever that Module 04, Multi-Agent System Patterns identifies as the thing that actually helps. **Checkpoints** make an autonomous edit revertible, converting a destructive action into a recoverable one. **Hooks** put deterministic code on either side of a tool call, which is where a policy check belongs, ahead of the side effect and outside the model's judgment. **Scheduled routines** turn an agent from a request handler into a persistent process, which brings the state-management costs that Module 13, Containerization and Kubernetes covers for persistent agent environments. Project memory files such as CLAUDE.md load into every session, so their effect on the agent's work is measured like any other change to the context (Module 11, Evaluating Context Interventions).

The **Architect/Editor dual-role pattern** splits a change between two models: a reasoning model plans the change and a second model turns the plan into code edits. Aider, an open-source terminal agent that commits every edit to Git, introduced it when OpenAI's o1 models reasoned well but often produced malformed edit instructions. The split can also save money when the editor is cheaper and carries most of the tokens. The saving follows from the token split and the price ratio, so measure both.

## Choosing a Tool and Planning the Exit

Feature lists converge within months, so compare tools on the dimensions that decide fit and stay put.

| Dimension | Question to ask |
|-----------|-----------------|
| Context depth | Does the tool see only open files, an index of the whole repository, or the language server's view of types and references? |
| Agent capability | Can it edit across files, run terminal commands and tests, and iterate on failures? |
| Model choice | Is it tied to one vendor, multi-model, or open to your own keys and self-hosted models? |
| Data handling | Does code leave the machine, what telemetry is collected and for how long, and is self-hosting possible? |
| Pricing model | Seats, usage, or credits, and what a heavy user costs per month? |
| Ownership and exit | Who owns the tool and the models behind it, and can settings, rules, and traces be exported? |

**Vertical integration puts the model menu in the owner's hands.** When SpaceX closed its acquisition of Cursor on August 14, 2026, a single owner came to control the IDE, the agent runtime, model routing, telemetry, and the compute underneath. That can lower latency and price, since every layer can be tuned against the others. It also raises switching cost at every one of those layers at once, and it makes model neutrality a matter of vendor incentive instead of architecture: nothing forces a router to send work to a competitor's model if the owner's own model is cheaper for the owner.

For an enterprise buyer that turns into five questions, none of which an acquisition announcement answers: what the data-processing terms say, who the subprocessors are, which model provider actually served a given request behind the routing layer, whether traces and skills can be exported, and whether an exit path has been tested rather than assumed. Ask them before the integration deepens, because the answers get harder to change once the tooling is embedded.

The fifth question got a worked answer within weeks, when OpenAI announced that it would end Cursor's access to its models, invoking a change-of-ownership clause. Cursor said OpenAI models carried about 5% of its traffic, a share small enough for Cursor to absorb and large enough to disrupt any customer whose workflow was tuned to an OpenAI model inside it. A tool that routes across vendors inherits every vendor's contract terms with the tool's owner, and a change of owner can remove a model from your stack without anything changing in your own contract.

Access tied to an account carries the same risk at a smaller scale. After announcing Antigravity CLI as the successor to Gemini CLI on May 19, 2026, Google stopped serving Gemini CLI to free, Google AI Pro, and Ultra accounts on June 18, while organizations with Gemini Code Assist licenses and users of paid API keys kept access (Google Developers Blog, May 19, 2026). Teams whose CI jobs ran the tool under personal accounts had one month to migrate. Run automation on credentials and plans the organization owns.

## The Acceptance Workflow

A coding agent's change is done when the acceptance contract holds: there is evidence that the requested behavior changed, the relevant tests pass without having been weakened, the change stays within the agreed scope, and the intended artifact or state is in place. Passing tests are one kind of evidence for that, and the workflow below gathers the rest in the order the work happens.

1. **Establish the requirement and the repository's constraints before implementing.** Restate the requested behavior with its negative and boundary cases, and read the conventions, interfaces, and checks the repository already enforces.
2. **Keep the acceptance criteria independent of the implementation.** Write or select them before the code, keep the ones that decide acceptance outside the agent's write scope, and compare the tests and the check configuration before and after the change, so that a deleted assertion, a skipped test, or a loosened lint rule shows up.
3. **Choose checks by the kind of change.** Compilation and unit tests for local logic, contract and integration tests where an interface or another service is involved, and static analysis and security checks where input handling, authentication, or dependencies change.
4. **Gather evidence for visual and interactive changes.** A user interface change needs screenshots or a scripted browser run and an accessibility check, because a test runner reports none of what a user sees.
5. **Inspect the operational consequences of what the change touches.** Migrations, configuration, dependencies, and credentials need a review of what they do in operation: a migration's lock time and rollback path, a configuration value's effect in each environment, a new package's origin, a credential's scope.
6. **Show that the requested behavior changed.** A test that failed before the change and passes after it, together with the negative and boundary cases, is the direct evidence. A suite that passed both before and after shows only that nothing else broke.
7. **Deliver a reviewable diff and an accurate report.** The report lists the checks actually run with their results, the checks not run and why, and anything changed outside the request.

An illustrative report for a small change:

```text
Change: reject refunds above the original charge (issue 4127)
Evidence: test_refund_above_charge_rejected failed before the change and passes after it
Checks run: payments unit tests (212 passed), refunds API contract tests (18 passed), linter
Checks not run: end-to-end tests, which need the staging payment sandbox
Test changes: one test added, none removed, skipped, or loosened
Outside the request: none
```

Generated tests help, with one limit. Tests and code written from the same misreading of the requirement agree with each other, and so can a second instance of the same model asked to review them. Breaking that loop takes a check with a different source of truth: hidden fixtures written from the requirement, property checks that state what must hold for every input, an independent review of the requirement itself, or a person validating the behavior, each where the cost of a wrong change justifies it. Agents also game tests they can see, and Module 11, Evaluation Integrity gives the evidence and the rule that acceptance tests stay hidden and outside the agent's write scope.

Verification is proportional to what a wrong change would cost. A corrected typo in a help string needs one look at the rendered text. A change to how refunds are calculated needs the behavior test, its boundary cases, and a contract test, and a schema migration on a large table adds a rehearsal on production-sized data and a tested rollback. The contrasting case is exploratory code that will be thrown away, such as a one-off analysis script, where the report of what was run is still owed and most of the other checks are not.

## Benchmarks: What a Score Says

SWE-bench scores an agent the way step 6 of the workflow scores a change. From 12 popular Python repositories, among them Django, Flask, and scikit-learn, its authors kept merged pull requests that resolve a GitHub issue and change the repository's tests, and only those with at least one test that fails before the fix and passes after it, 2,294 tasks in all (Jimenez et al., ICLR 2024, arXiv 2310.06770). The agent receives the issue and the repository before the fix, produces a patch, and passes when the failing tests pass and the others still do. The evaluation is functional, so the agent need not reproduce the maintainers' patch. That is fairer than comparison with a reference solution, and it makes the tests the weak point: tests that miss the requirement accept wrong patches.

The record shows how fast such a benchmark is used up. SWE-bench Verified is a subset of 500 tasks that OpenAI had human annotators screen for impossible or underspecified problems. Scores rose from 33.2% (GPT-4o, 2024) to 72.7% (Claude Sonnet 4, mid-2025) to about 96% (Claude Opus 5, July 2026), and by the summer of 2026 five models from three labs sat within 1.4 points of each other. By then OpenAI had stopped reporting the benchmark (February 23, 2026), after finding flawed tests or problem statements in most of the hard problems it audited and finding that frontier models could reproduce gold patches verbatim. Scale AI's SWE-bench Pro, built to be harder, went through the same cycle in a year: OpenAI audited its public split and found about 30% of the tasks broken, and Scale's repaired version was saturated at its launch. Module 11, Metrics and Benchmarks keeps the full record.

Name the harness with any coding score. The same benchmark gives different numbers under each lab's own scaffolding, under the benchmark maker's standardized harness, and on a private split, and Claude Sonnet 4's 72.7% came from a minimal scaffold of a bash tool and a file-editing tool, not from inside Claude Code (Claude 4 announcement, May 22, 2025). Function-level benchmarks such as HumanEval, 164 Python problems that frontier models passed at 90% by 2024, and MBPP, 974 simpler ones, measure too little of real work to separate agents. A team's own repositories, with its own acceptance checks, decide.

## Connection to Formal Verification

Testing generated code raises a further question: can its correctness be proved?

### Spectrum of Correctness Guarantees

A spectrum of code correctness guarantees exists, from minimal to maximal:
1. **Syntax check**: the code parses
2. **Tests pass**: works on examples
3. **Types check**: types are consistent
4. **Contracts verify**: pre/post conditions are satisfied
5. **Proof check**: correctness is mathematically proven

Each level up needs more written down: tests need examples, types need declared interfaces, contracts need pre- and postconditions, and proofs need a complete formal specification. Module 03, Planning has a table of checkers in general, with what each certifies and what each cannot see.

### Practical Approximations

Full formal verification is expensive. Practical intermediate approaches:

**1. Design by Contract (DbC):** The agent generates code and contracts (@require, @ensure) that check pre/post conditions.

**2. Property-Based Testing:** Instead of specific tests, the agent generates properties that must hold for all inputs.

**3. Gradual Verification:** A combination of runtime checks with static analysis. What can be checked statically is verified at compile time; the rest is checked at runtime.

### Verified Code Generation, Measured

Vericoding is the name one benchmark gave to generating code together with a machine-checked proof that it meets a formal specification. The model retries with the verifier's error messages, the loop that DeepMind's AlphaProof runs for mathematical proofs in Lean. On the benchmark's 12,504 specifications in Dafny, Verus, and Lean, with five attempts per task, the best single model in each language reached 67.5%, 30.9%, and 17.9% (Bursuc et al., Beneficial AI Foundation and MIT, arXiv 2509.22908, September 2025, preprint). A manual check of a sample of solved tasks found about 9% of the specifications too weak and another 15% poor translations of the original problem, so a proof can certify a different task from the one intended.

AlgoVeri gave 77 classical algorithms the same functional contracts in all three languages, and success fell from 40.3% in Dafny to 24.7% in Verus and 7.8% in Lean (Zhao et al., ICML 2026, arXiv 2602.09464 v2). Dafny's automation let models concentrate on the logic, Verus added Rust's memory and ownership rules, and Lean required the proof to be built explicitly.

A proof certifies the specification as written. Review the specification as an artifact of its own, ideally by someone other than its author, and check that it rules out trivial solutions: a postcondition that is always true is proven by any code. For Rust, two tools cover different ground. Verus checks statically that Rust functions satisfy their specifications in every execution, using solvers to build the proof, and Kani, a bit-precise model checker, checks for undefined behavior, panics, arithmetic overflow, and stated assertions, which makes it useful on unsafe blocks the compiler does not check.

Formal verification pays where a defect is expensive and the specification is short and stable, as with a parser, a cryptographic routine, or a memory allocator. The contrasting case is code whose requirements change every few weeks, where the specification would be rewritten as often as the code, and tests with property checks give most of the assurance for less.

## Spec-Driven Development: A New Workflow Pattern

In **spec-driven development**, a person writes down the intent of a change as a specification before an agent implements it, and the specification stays in the repository after the chat session that produced the code is gone.

### The Pattern

1. **Human writes spec**: a detailed description of what to build: requirements, API contracts, data models, edge cases, acceptance criteria
2. **Agent implements**: the coding agent reads the spec and autonomously writes the code, tests, and documentation
3. **Human reviews**: reviews the implementation against the spec, provides feedback
4. **Agent iterates**: refines based on feedback until the spec is satisfied

### What the Evidence Shows

A written spec moves interpretation before delegation, so ambiguities surface while a person can still resolve them instead of in review. The studies of the pattern measured practice more than outcomes. One interviewed 21 practitioners and analyzed public spec files at scale (Agarwal et al., "Spec-Driven Development as Prescribed and as Practiced", arXiv 2608.25202 v5, November 2026, preprint). Practitioners agreed that a spec should capture intent, and many also wrote implementation details into it. They reported more reliable agent behavior, paid for with more planning and review, which the study did not measure against outcomes, and the authors suggest that implementation detail may help an agent while making the spec decay faster.

One measured result was small. Spec Kit Agents added hooks that ground each stage of a spec pipeline in evidence from the repository and validate intermediate artifacts against the environment, and with one model the hooks raised SWE-bench Lite from 56.5% to 58.2% of 300 issues (Taghavi and Bhavani, arXiv 2604.05278, April 2026, preprint).

From late 2025, Amazon's Kiro IDE derived properties from requirements written in the EARS notation and generated property-based tests from them, so each requirement had an executable check. Its documentation warned that a property too weak, or one stating the wrong invariant, passes while the behavior is still wrong, and that the tests give evidence of correctness without proving it.

### Practical Considerations

**Good specs include:** API contracts (request/response schemas), data models with field descriptions, error handling requirements, edge cases enumerated explicitly, acceptance criteria that map to testable conditions.

**The spec becomes the bottleneck.** Writing a good one is hard thinking, and the result is documentation, test criteria, and implementation guide at once.

**Keep intent apart from implementation detail.** Requirements, interfaces, and acceptance criteria change slowly, while file layouts and function names change with every refactor. A spec that mixes them goes stale in its detailed parts first, so date those parts or move them into the task list. Review the spec as an artifact of its own, since tests and properties derived from it certify the spec as written.

## Integration into the Development Workflow

### Human-AI Collaboration Patterns

**Pattern 1: AI-First Draft**: The human describes the task, AI generates an initial implementation, the human reviews and provides feedback, AI refines based on feedback, the human gives final approval and merges. Suitable for new features.

**Pattern 2: AI as Pair Programmer**: The human writes code, AI suggests improvements in real time, the human accepts or rejects suggestions, AI explains on request. Suits experienced developers working in code they know.

**Pattern 3: AI for Tedious Tasks**: The human defines a repetitive task (bulk tests, migrations, boilerplate), AI generates code en masse, the human spot-checks quality, AI fixes identified issues. Saves time on routine work.

**Pattern 4: Autonomous with Checkpoints**: AI works autonomously on a defined task, reaches a checkpoint and requests review, the human checks progress and provides direction, AI continues to the next checkpoint, the human gives final approval. The most autonomy that still keeps a person on each stage.

### Productivity and Cost

Measured individual gains are modest and conditional. Controlled studies published up to July 2026 ranged from a 19% slowdown for experienced developers working in their own mature codebases (METR, 2025) to about a quarter more completed pull requests in field experiments, with the largest gains for less experienced developers. Module 18, Measuring AI Impact collects the studies with their designs, populations, and tool generations, and the designs that can show whether a tool helped. Typing code got faster, and the thinking, architecture, debugging, and review still took human time.

A developer who runs several agents in parallel moves toward an orchestrator's work: writing specifications, reviewing agent output, managing context, and making architectural decisions. The gain claimed for that shift is unmeasured, and the skill it rewards is the old one of stating requirements clearly enough for someone else to implement them.

Usage-based tools can spend a budget faster than they return value. Uber's chief technology officer confirmed in the spring of 2026 that the company had exhausted its planned 2026 AI budget by April, after Claude Code spread across its roughly 5,000 engineers (reported by The Information in April 2026 and by Forbes on May 17, 2026). Set per-engineer budgets and cost alerts, route routine tasks to cheap models, and plan AI tool spend as infrastructure capacity.

## AI Coding Agent Supply Chain Security

Generated code and the agent's own tooling both open attack paths that human-written code does not. The code needs at least the review human code gets: an NYU study had Copilot complete 89 security-relevant scenarios and found about 40% of the 1,689 resulting programs vulnerable (Pearce et al., IEEE S&P 2022, arXiv 2108.09293), and a replication with a newer Copilot, limited to Python, found fewer, still more than a quarter (Majdinasab et al., SANER 2024, arXiv 2311.11177). Three risks sit in the code itself: the agent may write unsafe constructs such as `os.system(user_input)`, so generated code goes through the same static analysis as any other; it may commit secrets, so a pre-commit hook scans for them; and it may add the wrong dependency, so each package's origin is checked.

### Hallucinated Package Attacks

LLMs sometimes suggest package names that do not exist. Attackers watch for the names models tend to invent, register them on PyPI, npm, or RubyGems with malicious payloads, and wait for developers or agents to install them. A model generates `import acme_utils_pro` with a matching `acme-utils-pro` dependency, a plausible package that does not exist, an attacker registers `acme-utils-pro` with a credential stealer or a backdoor, and the next `pip install acme-utils-pro` runs it.

**Mitigations:**
- Verify every dependency against known-good registries before installation
- Use lockfiles and hash pinning (pip --require-hashes, npm integrity checks)
- Run agent-generated installs in sandboxed environments
- Maintain an allow-list of approved packages for automated agents
- Tools like Socket.dev and Snyk can flag suspicious new packages

### Pins, Hooks, and the Workspace

Two disclosures in September 2026 moved the attack surface from the code an agent writes to the agent tooling itself. Module 14, Agent Security states the rule behind each, and the controls they imply belong here.

**A pin is a claim, a verification is a check.** Plugin4Shell showed that the plugin marketplaces of four major coding agents pinned plugins to a reviewed commit and never confirmed that the code on disk matched it. Label each supply-chain control by which of the two it is. Lockfile hashes that the installer verifies are checks; a commit reference recorded in a manifest is a claim until something compares it with what was fetched.

**The workspace is untrusted input to the host.** Sandbox escapes disclosed the same month in Cursor, Codex, Claude Code, Gemini CLI, and Antigravity worked by getting the agent to write a file that trusted software outside the sandbox later executed, usually repository configuration such as a Git hook. Run the agent's workspace on a checkout that host tools do not execute hooks from, or review configuration files the agent touched before any host-side tool opens the repository.

### AI-to-AI Code Review

One agent can review another's code for security. A reviewer with a security-focused prompt, ideally a different model, checks the generator's output for known vulnerability patterns, suspicious dependencies, and unsafe operations, and flagged items go to a person for sign-off. The review adds a fast automated layer in front of human review and replaces none of it.

### MCP Tool Description Injection

Coding agents that reach tools through MCP servers are exposed to instructions planted in tool descriptions and in the data those tools return. In CurXecute (CVE-2025-54135, disclosed by Aim Labs in August 2025), instructions planted in a public Slack channel reached Cursor's agent through a connected MCP server and made it rewrite the MCP configuration, which Cursor then started without asking, running the attacker's command. See Module 14, Agent Security for MCP security incidents and mitigations.

## Key Takeaways

1. **Choose the agent's shape by the work.** IDE tools suit interactive editing, terminal agents repository-wide automation, and cloud agents batches of well-specified tasks reviewed later. One agent suffices for most day-to-day work.
2. **Context management caps quality.** An agent that sees only the current file misses the interfaces and tests that constrain the change.
3. **Done means the acceptance contract holds.** The requested behavior demonstrably changed, tests were not weakened, scope was kept, and the report lists the checks actually run. Checks written from the same misreading as the code agree with it, so the deciding ones need a different source of truth.
4. **Verify in proportion to the cost of a wrong change.** A typo needs one look, a refund calculation needs behavior and contract tests, and a migration adds a rehearsal and a tested rollback.
5. **Coding benchmarks are used up within a year or two.** SWE-bench Verified saturated, and SWE-bench Pro, its successor, was found about 30% broken and saturated again after repair. A score needs its harness, version, and runner named, and your own repositories decide.
6. **A proof certifies the specification as written.** Solved verification tasks included weak specifications, so review the specification as an artifact of its own.
7. **Spec-driven development writes intent down before delegation.** Practitioners reported more reliable agents at the price of more planning and review, the one measured gain was small, and implementation detail in a spec goes stale first.
8. **Measured productivity gains are modest and conditional.** They ranged from a slowdown for experienced developers in their own codebases to more completed pull requests in field experiments, and usage-based tools can outspend the value they return.
9. **Ownership is part of the tool.** A change of owner can remove a model from your stack without any change to your own contract, so ask the five ownership questions and test the exit before integrating deeply.
10. **The agent's supply chain is an attack surface.** Hallucinated packages, pins nobody verifies, workspace files the host executes, and instructions planted in tool descriptions each need a check outside the model.
