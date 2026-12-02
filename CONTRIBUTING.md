# Contributing

Thanks for your interest in improving the AI Agents Course. Typo fixes, corrections, new evidence, and new lessons are all welcome.

## Ways to Contribute

### Report Issues
- Factual errors
- A price, a version, a ranking, or a product's status presented as current (the course keeps none of these; see "Write for Durability")
- Broken links in `README.md`, `00_Home.md`, `Table_of_Contents.md`, `llms.txt`, `GLOSSARY.md`, or the files under `context/`
- Unclear explanations
- Missing topics you'd like to see covered

Open an [issue](https://github.com/shurankain/agentic-ai-course/issues) with a clear description of the problem and which lesson it affects.

### Fix Errors
- Typos, grammar, formatting
- Incorrect code examples
- Cross-references that name the wrong module or a lesson that no longer exists
- Numbers stated without the setup that produced them

### Improve Existing Content
- Clarify complex explanations
- Replace a perishable snapshot with the principle it was illustrating
- Add diagrams or visual aids
- Add newer evidence: a study that supersedes or qualifies one the course cites

### Add New Content
- New lessons within existing modules
- Design exercises with acceptance criteria
- Practical projects, written as design walkthroughs
- Translations

## How to Submit Changes

1. Fork the repository
2. Create a branch: `git checkout -b fix/description` or `git checkout -b add/description`
3. Make your changes
4. Submit a pull request with a clear description of what you changed and why

## Content Guidelines

- **Teach what lasts.** A lesson's substance is a principle, a mechanism, a trade-off, or a failure mode that will still hold next year. Concrete material illustrates it: a worked calculation, a dated case from the field, a short code sketch, or a design exercise.
- **Be concise.** Respect the reader's time. Say it once, say it clearly.
- **Follow existing structure.** A lesson opens on its H1 and its first real sentence, with no Introduction header, and closes with Key Takeaways. Do not add navigation blocks, Previous and Next lines, or `[[wiki-links]]`: GitHub does not render them and they break on every rename. Point at another lesson in plain prose, for example "see Module 14, Prompt Injection". Only `README.md`, `00_Home.md`, `Table_of_Contents.md`, `llms.txt`, `GLOSSARY.md`, and the files under `context/` carry Markdown links.

## Write for Durability

The course stores nothing that ages within a month or two. Apply one test to every sentence you add or edit: would it need editing two months from now if nothing had changed but the calendar? If so, it takes one of three forms.

1. The durable principle it was illustrating. "A reasoning model bills its hidden reasoning as output tokens, so cost grows with how long it thinks" stays true across price changes. A table of per-model prices does not.
2. Dated history that supports a principle, told in the past tense with its date and source. "OpenAI stopped reporting SWE-bench Verified on February 23, 2026, after finding flawed tests or specifications in most of the hardest problems it audited" supports the point that benchmarks decay, and it never needs updating.
3. Nothing. Delete it.

This rules out price tables, model catalogues, version numbers, leaderboard positions, status labels such as GA, beta, or deprecated, funding and valuation figures, and announced future product dates. Where a reader needs a current fact, the lesson says where to find it, for example a provider's pricing page or a project's release notes, and leaves the fact itself to that source.

Dated history earns its place one case at a time. A dated case sits inside the section that teaches the principle it supports, with one case per principle. A section heading names its subject, and a date appears in it only when the date is part of that name, as in a protocol revision. The full figures of a study belong in its record in `context/Claim_Registry.yaml`, and the lesson keeps the direction of the result, the source, and the one figure a decision needs. A figure that cannot be traced to a primary source goes.

New evidence enters a lesson when it changes what the lesson tells the reader to do: a recommendation, a threshold, a warning, or the case where the advice reverses. Say in the pull request which sentence it replaces or corrects. A result that agrees with what the lesson already says needs no new paragraph, and news that changes no recommendation stays out.

## Evidence and Sources

- **Describe sources instead of linking them.** Cite a source where the claim is made, by author or organization, title, venue or publisher, date, version, and a persistent identifier where one exists: an arXiv number, a DOI, an RFC number, or an ISBN. Lessons contain no external URLs, because links break when sites reorganize and a description stays searchable.
- **Name the kind of evidence.** A controlled comparison, an observational study of deployed systems, a benchmark result, an engineering case study, a position or design paper, or official documentation each supports a different kind of claim. Say which one you cite and who ran it, for example "vendor-run benchmark" or "independent randomized trial, peer-reviewed".
- **Keep the version.** A number carries its paper revision, benchmark version, denominator, and date. Papers and benchmarks change between versions, and two versions of one study can report different task counts.
- **Give every number its setup.** State the value, the setup that produced it, the baseline, and the source. A range names the condition that moves it, and an effect that can reverse names when it reverses: "speculative decoding speeds up generation at low batch sizes with high draft acceptance, and the gain shrinks or disappears at high batch". Label an invented calculation as illustrative.
- **Handle sourceless numbers with care.** A number without a source loses its authority: it becomes "for example", a range with its condition, or it goes. A missing source does not prove a claim false, so look for the source first.

## Lesson Structure

- **Make each section stand on its own.** A section heading names its subject in the words a reader would search for, and the section opens with its claim, so it makes sense when someone lands on it from search or an index.
- **Give decisions a contrasting case.** Where a lesson recommends something, it says when to use it, when to avoid it, what to check, and one nearby case where the recommendation changes.
- **Teach each topic in one place.** A topic that several lessons need gets one teaching section, and the other lessons point to it by module and lesson title, for example "see Module 14, Tool Policy and Information-Flow Enforcement". Two explanations of one topic drift apart the next time either is edited.
- **Keep a lesson in proportion.** A lesson stays under 6,000 words, and past that it is trimmed or split. A section that cannot teach its subject in about 130 words merges into the section next to it. Key Takeaways holds at most ten items in about 350 words, one line for each rule a reader should be able to recall.
- **Revise a lesson as a whole.** New material goes into the section it belongs to. When a change needs more than a paragraph, rewrite the lesson as one piece in the order the next item sets out, and keep what still holds. A section added after the existing ones leaves the reader to meet the lesson in the order it was written.
- **Follow one order of content in new applied lessons and in any lesson rewritten as a whole.** The decision or failure addressed; the inputs and constraints it needs; the simplest credible baseline; alternatives and their trade-offs; the evidence that justifies escalation; a contrasting case and the failure modes; a worked example, labelled illustrative when it is invented; verification criteria and a design exercise; the sources, described. Headings are free. Research lessons keep established results apart from open questions, and mark observations that depend on one implementation.

## Code

Code in a lesson illustrates a durable concept with stable primitives: the language's standard library, a protocol's message shape, a data format, or pseudocode, plus NumPy's core array operations in the interview exercises of Module 21. It never depends on a framework's current API, which can change within months. Keep examples short, write them in Python or Java, and base them on a realistic case, such as a refund call that times out or a support queue that needs routing. The repository holds no runnable projects. A practical project is a design walkthrough with its acceptance criteria. Credentials come from environment variables (for example `OPENAI_API_KEY`), never from placeholder keys.

## The Agent Layer

`llms.txt`, `GLOSSARY.md`, and the files under `context/` give a model working on a project fast access to the course: a bootstrap, decision principles, a decision index, cards, profiles, and the claim registry. Every item is written by hand from the lessons and the claim registry and checked against its sources, and none is a generated summary. A card holds one decision: the inputs it needs, the options, a starting experiment, the evidence that justifies more machinery, failure modes, required checks, the nearby case where the advice changes, the cases where it should and should not be loaded, and its sources as lesson sections and claim records. The index stores a hash of every lesson section, so a maintainer can find the cards, profiles, and glossary entries that cite a changed section and review them. A new card starts as a candidate and is loaded by default only after an evaluation shows that it helps the decision it targets.

## File Naming

- Modules: `XX_Module_Name/` (e.g., `03_AI_Agents_Core/`)
- Lessons: `XX_Lesson_Name.md` (e.g., `02_Agent_Architectures.md`)
- Use underscores, not spaces or hyphens
- A new or renamed lesson also needs its entries in `Table_of_Contents.md`, `llms.txt`, and `context/Decision_Index.yaml`, the lesson counts in `README.md` and `00_Home.md`, its link in the core path of `00_Home.md` when it is on that path, and an update to every link or course location that names it in `GLOSSARY.md`, the cards, the profiles, and `context/Claim_Registry.yaml`. Its line in `llms.txt` gives the path, the title, and three to five terms that appear in the lesson, so a search for those terms finds it

## Questions

Ask in an [issue](https://github.com/shurankain/agentic-ai-course/issues), and name the lesson the question is about.
