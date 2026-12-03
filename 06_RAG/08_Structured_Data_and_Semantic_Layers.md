# Structured Data and Semantic Layers: Exact Answers From Governed Data

A question about business data asks for a number someone will act on: revenue last quarter, active customers in a region, the churn rate of a plan. A language model asked to write SQL for it can return a value from a query that runs cleanly and computes something else, because the tables do not say which rows count as revenue, which customers count as active, or where the quarter begins. Module 03, Problem Framing and Baselines places this work among the problem families and gives the short version. This lesson covers the path from a question to a governed answer: where definitions live, what the model translates and what it never computes, which controls make a model-written query safe to run, how to read the field's benchmarks, and how a question finds its authoritative source when tables and documents disagree. Module 06, Knowledge Ingestion and Lifecycle covers the same questions when the records are documents.

The decisions are where each metric's definition is kept, what the model may produce on the way to a number, what a query the model writes may touch, and what an answer must carry with it. The simplest credible baseline has four parts. The business's metrics are defined once, in a governed layer or at least in reviewed views, each with an owner. The model maps a question to an approved metric, a period, and filters, and asks when the mapping is ambiguous. Model-written SQL, where it is allowed at all, runs under a read-only role with row policies, bound parameters, and limits. Every answer states its definition, period, scope, and source. A semantic layer engine, validation of query structure, and interactive clarification earn their place as the number of metrics, askers, and consequential decisions grows.

## How a Query Returns a Plausible Wrong Number

A query that executes has passed the database's checks on syntax and names, and nothing more. The common ways it computes the wrong thing all run without an error:

- **Join fan-out.** Joining orders to their line items repeats each order's total once per item, so a sum over the joined rows counts every multi-item order several times.
- **Missing exclusions.** Test accounts, internal orders, cancelled or refunded transactions, and soft-deleted rows, which the business leaves out of a metric while the schema keeps them like any other row.
- **Date semantics.** A fiscal quarter that starts in February, a time zone that moves late orders into the next day, or an order date where the metric counts by recognition date.
- **Nulls.** `AVG` and `COUNT(column)` skip nulls while `COUNT(*)` counts them, and rows with a null region fall out of a total grouped by region.
- **Units and currency.** Cents added to dollars, amounts in several currencies summed without conversion, or a rate averaged across groups where it needed weighting by their sizes.
- **Scope.** Rows from a tenant or region the asker may not see, which inflate the figure and leak data in the same query.

Each one returns a number of plausible size, and nothing in the result marks it as wrong. The definitions that would catch it, such as which rows count as revenue and where the quarter starts, live with the people who own the metric, and the schema does not record them. Correctness needs the business's definition, and execution success never shows it.

The contrasting case is exploration by an analyst who reads every query and every result. A model's first draft of SQL saves that analyst real time, and a wrong join gets caught by the person reading it. The risk concentrates where nobody reads the query: a figure in a report, a dashboard, or an agent's answer to someone who cannot write SQL.

## Model the Data First

A semantic layer defines each metric once, in code that is reviewed and versioned: the measure, the tables and joins it may use, the filters it always applies, the grain it is computed at, and the dimensions it can be broken down by. A query against the layer names a metric and its dimensions, and the layer compiles the SQL deterministically from those definitions. A question the definitions cannot express gets an error. dbt's Semantic Layer, Cube, and Looker's LookML are examples of the category.

dbt Labs measured the difference on the ACME Insurance question set, 11 questions over a normalized insurance schema, with each question run 20 times (Ganz and Perigaud, dbt Labs, "Semantic Layer vs. Text-to-SQL: 2026 Benchmark Update", April 7, 2026, vendor-run). On the questions inside the layer's scope it answered correctly in 100% of runs with both models tested, against 62.5% and 51.2% for text-to-SQL given the entire schema. Over all 11 questions the layer scored 72.7% and text-to-SQL 64.5%, because the layer refused the questions it could not express. Text-to-SQL with GPT-4 had scored 32.7% on the same questions in 2023. Then the team modeled the data: three new dbt models joined the tables the questions needed and defined matching semantic models. The layer then answered every question, at 98.2% and 100%, and text-to-SQL given the updated schema rose to 90.0% and 84.1%. Modeling the data helped both approaches, and the layer kept the property that sets it apart: its failures look like an error message, and text-to-SQL's look like a plausible but incorrect answer.

A preprint by Cube, another semantic-layer vendor, measured the definitions alone. Adding a hand-written semantic-layer document of 8,969 characters to the schema prompt raised single-shot accuracy on 99 retail questions over 25 tables by 17.2 to 23.2 points across three models, graded by an LLM judge, and an agentic variant that let the model explore with tools did no better than the schema alone (Rumiantsau and Fokeev, arXiv 2604.25149). Both results come from vendors of the technique and measure it on question sets they chose, so a team repeats the comparison on its own questions before relying on either gap.

Put a metric into the governed layer when a figure is reported repeatedly, drives a decision, or has a definition people argue about. The contrasting case is a new dataset still being explored, where the definitions are being discovered. A reviewed view with documented columns and a person reading every result is the cheaper start there, and the definitions found during exploration become the layer's first metrics.

## From Intent to a Governed Computation

In this design the language model translates and the governed computation calculates. The model's output is a request in the layer's vocabulary: a metric, its dimensions, filters, and a period. "Revenue", "active customer", and "last quarter" have business definitions with owners, and the model chooses among them without redefining them. When a question maps to two definitions, such as bookings or recognized revenue, or a calendar or a fiscal quarter, the model asks which one. When it maps to none, the answer says so and names the owner who could add the metric.

Eight checks sit along the path from question to number:

- **Tenant scope** comes from the asker's authenticated session and never from the model's output.
- **Row-level access** is enforced by the database or the layer, so a request cannot widen it.
- **Approved joins** are the relationships the layer declares, which rules out the fan-out above.
- **Date semantics** resolve a period through the business calendar and its time zone.
- **Null handling** is declared per metric: excluded, counted as zero, or reported as unknown.
- **Units** travel with each measure, and currency conversion happens at a declared rate and date.
- **Query budgets** cap rows, scanned bytes, and run time, and a query that hits a cap reports the cap.
- **Result provenance** returns with the number: the metric and its version, the definition, the period, the scope, and an identifier for the query that ran.

The sketch below runs both paths on one set of tables. A query of the kind text-to-SQL could write sums order totals over a join with line items. The governed path picks a defined metric and a fiscal period by name, takes the tenant from the session, and returns the number with its provenance, or an error for a name nobody defined.

```python
import sqlite3

db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE orders (id INTEGER, tenant TEXT, placed_on TEXT, total_cents INTEGER, is_test INTEGER);
CREATE TABLE items (order_id INTEGER, sku TEXT, amount_cents INTEGER);
CREATE TABLE refunds (order_id INTEGER, amount_cents INTEGER);
INSERT INTO orders VALUES (1, 'acme', '2025-11-03', 5000, 0), (2, 'acme', '2025-12-10', 3000, 0),
    (3, 'acme', '2025-12-12', 900, 1), (4, 'globex', '2025-12-15', 7000, 0),
    (5, 'acme', '2025-10-20', 2000, 0), (6, 'acme', '2026-01-15', 1500, 0);
INSERT INTO items VALUES (1, 'A', 2000), (1, 'B', 3000), (2, 'A', 3000), (3, 'A', 900),
    (4, 'A', 7000), (5, 'B', 2000), (6, 'A', 1500);
INSERT INTO refunds VALUES (2, 1000);
""")

# Owned by finance and reviewed like code. The model picks a name from here and never writes this SQL.
METRICS = {
    "net_revenue": {
        "version": 4,
        "definition": "item amounts minus refunds on orders placed in the period, test orders excluded",
        "sql": """
SELECT (SELECT COALESCE(SUM(i.amount_cents), 0) FROM items i JOIN orders o ON o.id = i.order_id
        WHERE o.tenant = :tenant AND o.is_test = 0 AND o.placed_on BETWEEN :start AND :end)
     - (SELECT COALESCE(SUM(r.amount_cents), 0) FROM refunds r JOIN orders o ON o.id = r.order_id
        WHERE o.tenant = :tenant AND o.is_test = 0 AND o.placed_on BETWEEN :start AND :end)""",
    },
}
PERIODS = {"FY2025-Q4": ("2025-11-01", "2026-01-31")}  # from the finance calendar, not from the model


def governed_answer(metric, period, tenant):
    """Fails closed: a name the layer does not define is an error, never a guess."""
    if metric not in METRICS or period not in PERIODS:
        raise LookupError(f"no governed definition for {metric!r} in {period!r}; ask its owner")
    m, (start, end) = METRICS[metric], PERIODS[period]
    (cents,) = db.execute(m["sql"], {"tenant": tenant, "start": start, "end": end}).fetchone()
    return {"value": cents / 100, "metric": f"{metric} v{m['version']}",
            "definition": m["definition"], "period": f"{start} to {end}", "tenant": tenant}


# What text-to-SQL over these tables could plausibly write for "revenue last quarter":
naive = """SELECT SUM(o.total_cents) FROM orders o JOIN items i ON i.order_id = o.id
           WHERE o.tenant = 'acme' AND o.placed_on BETWEEN '2025-10-01' AND '2025-12-31'"""
print(db.execute(naive).fetchone()[0] / 100)
# 159.0: order 1 counted once per item, the test order and the refund kept, October in, January out

session_tenant = "acme"  # from the caller's authenticated session, never from the model's output
print(governed_answer("net_revenue", "FY2025-Q4", session_tenant))
# value 85.0 from net_revenue v4, returned with its definition, its fiscal period, and its tenant
try:
    governed_answer("active_customers", "FY2025-Q4", session_tenant)
except LookupError as err:
    print(err)  # an error the asker can act on, in place of a number nobody defined
```

The naive query returns 159.00 against the governed 85.00, and each of its errors is one from the list above. The model's part in the governed path is the mapping from words to two names, `net_revenue` and `FY2025-Q4`. The tenant comes from the session, so an instruction planted in a retrieved document to report another tenant's revenue finds no parameter to change. Product semantic layers add dimensions, caching, and access policies on top, and the division of labor stays the same.

The contrasting case is a question whose answer is a judgment over records, such as which complaints mention a safety issue. No metric defines it, and the design is a pipeline that applies one instruction to every record and counts with code, which Module 03, Problem Framing and Baselines describes under data work and Module 08, Semantic Pipelines covers in full.

## When the Model Writes SQL: Layers of Control

Text-to-SQL remains useful as a checked fallback for questions outside the layer, for exploration, and for analysts who read the query. Running SQL a model wrote means running untrusted code against a database, and six layers of control apply, each covering a failure the others miss:

1. **Constrained capability.** The model sees views built for the purpose instead of the raw tables, may issue a single `SELECT`, and has no statements that change data or schema and no functions with side effects.
2. **Database permissions.** A dedicated role holds `SELECT` on the approved views and nothing else. The role does not own the tables, because in PostgreSQL table owners bypass row-level security unless it is forced, and superusers and roles with `BYPASSRLS` always bypass it (PostgreSQL documentation). Row policies scope tenants and regions. A setting a session can change for itself, such as a default read-only transaction mode, is a convenience, and the role's privileges and row policies are the boundary.
3. **Bound parameters.** Values from the user or extracted by the model enter as parameters and are never spliced into the SQL text.
4. **Validated structure.** A parser checks the statement against an allow-list of views, columns, joins, and functions, and rejects anything else, including a second statement.
5. **Resource limits.** A statement timeout, a row limit, and a cap on scanned bytes where the warehouse bills by scan. In PostgreSQL, `statement_timeout` aborts any statement that runs longer than the set time, and its default of zero disables it.
6. **Result checks.** Totals are compared with a governed figure where one exists, row counts and value ranges are checked, and a result that moves sharply from the last run is flagged before it is reported.

The case for several layers comes from attacks on applications that let a model write SQL. Pedro, Castro, Carreira, and Santos studied prompt-to-SQL injection in applications built with LangChain and ran their attacks against seven models (ICSE 2025, arXiv 2308.01990 v4). An instruction in the prompt forbidding writes stopped a direct request and gave way to a prompt claiming that an earlier write had already succeeded. Injection also arrived indirectly, through text stored in the database, such as a job posting that a later answer read. Of the four defenses the authors evaluated, a database role restricted to reading blocked writes whatever the model generated. It worked per table, so it could not stop a query from reading another user's rows. Rewriting the generated query to add the user's row conditions, a second model screening results for injected instructions, and preloading the user's own data into the prompt each covered part of what remained, and the authors called the screening model a partial mitigation because it can be attacked too.

Neither a prompt nor a parser alone makes arbitrary generated queries safe. The prompt can be argued away, and a parser accepts a well-formed `SELECT` that reads rows the asker may not see unless the database enforces scope. Module 13, CI/CD and Self-Hosted records AI-built applications whose databases shipped with tables anyone could read, and Module 14, Tool Policy and Information-Flow Enforcement covers checks on an action before it runs.

The contrasting case is a single analyst's local copy of a public dataset, which holds nothing secret and can be rebuilt from its source. A read-only file and a timeout are enough there, since the layers above protect data and tenants that such a copy does not have.

## Benchmarks as Dated Evidence of the Gap

Text-to-SQL benchmarks measure generation against their own schemas and gold queries, and their numbers move fast, so each one here is dated history that shows the size and the kind of the gap.

On BIRD, a benchmark of questions over large real databases, the top leaderboard entry in October 2026, from AT&T, reached 83.40% execution accuracy on the hidden test set, against 92.96% for data engineers and database students. Its maintainers fixed errors in the development set in 2023 and released a cleaner development split in November 2025, and an independent study found noisy questions and gold queries common in the dataset, with zero-shot baselines beating more elaborate prompting methods once the gold SQL was corrected (Wretblad et al., arXiv 2402.12243, preprint).

Spider 2.0 moved to enterprise workflows: 632 tasks over databases that often hold more than 1,000 columns, in BigQuery and Snowflake, needing several SQL queries in different dialects. In the paper, an agent built on o1-preview solved 21.3% of the tasks, against 91.2% on Spider 1.0 and 73.0% on BIRD (Lei et al., ICLR 2025, arXiv 2411.07763 v2), and the project's site later gave 17.1% for o1-preview. Entries on its leaderboards carried no dates, so a reader cannot tell which generation of models a score reflects.

BIRD-Interact tested the conversation around a query: tasks with ambiguous and follow-up sub-tasks, a simulated user who answers clarifying questions, and execution errors to recover from. On its full suite of 600 tasks GPT-5 completed 8.67% in the conversational setting and 17.00% in the agentic one, where the model decided when to ask the user and when to explore the database (Huo et al., ICLR 2026, arXiv 2510.05318 v3).

Agents that analyze data and build models showed a similar gap. On DSBench, 466 data analysis tasks and 74 modeling tasks drawn from competitions, Kaggle's among them, the best agent solved 34.12% of the analysis tasks (Jing et al., ICLR 2025, arXiv 2409.07703 v3). On MLE-bench, 75 Kaggle competitions graded against their human leaderboards, the top entries of early 2026 earned a medal in 61.33% to 64.44% of competitions, with entries submitted by their authors along with grading reports (OpenAI's MLE-bench leaderboard).

Three readings carry over. A score belongs to a benchmark version, a split, and a date, and an undated leaderboard entry says little. Benchmarks carry label errors of their own, and Module 11, Evaluation Integrity covers how a measurement fails. None of these sets uses your definitions, so the measurement that decides is a private set of questions with answers computed from your governed metrics, rerun when the models, the prompts, or the schema change.

## Routing a Question to Its Authoritative Source

The same business question can reach a table and a folder of documents, and the two can disagree. "What was revenue in the third quarter?" has a governed answer in the warehouse and other answers in a board memo, a sales review deck, and an investor email, each computed under its own definition. A system that answers it well does four things.

It routes the question to the authoritative computation when one exists, and to retrieval only when none does. It cites the definition, the period, and the scope of the number it gives. When a document states a different figure, it reports both with their definitions and sources and leaves the difference unexplained unless a source explains it, since an invented reconciliation such as "the difference is probably timing" reads as fact. When only documents answer, it labels the figure as the document's claim, with the document's date and author.

The contrasting case is a question about a document itself, such as what revenue the board memo reported. The memo is then the authoritative source, and the governed metric is useful context at most. Module 06, Knowledge Ingestion and Lifecycle sets out question contracts for document collections, and Module 03, Problem Framing and Baselines covers what a total or a claim of absence must account for.

## Worked Example: "How Much Did We Make Last Quarter?"

This example is illustrative, with invented figures chosen to show the checks.

A regional sales lead for Europe asks an internal analytics assistant how much the region made last quarter. The company's fiscal year starts in February, so the last full quarter was fiscal Q3, August through October.

The assistant finds two candidate metrics in the layer: recognized net revenue, owned by finance, and bookings, owned by sales operations. It asks which one, and the lead wants recognized revenue. The finance calendar resolves "last quarter" to fiscal Q3, and the assistant never computes the quarter from calendar dates. The lead's session carries the Europe region, and the row policies hold the query to it.

The layer returns 1.84 million euros for net revenue, version 4, with its definition, the period, the scope, the month-end conversion rates the metric declares, and the query identifier. The assistant also finds the regional quarterly review deck, which reports 2.1 million for "Q3". The deck's footnote shows bookings over the calendar quarter, July through September. The answer gives the governed figure first, then the deck's figure with its definition and period, and tells the deck's owner that the deck does not use the governed definition. It offers no reconciliation of its own.

The lead then asks for revenue from customers who opened a support ticket in their first month, a question the layer cannot express. The assistant falls back to text-to-SQL under the read-only role, with the row policies, a 30-second statement timeout, and the allowed-structure check. It shows the query, labels the result exploratory, and asks whether the analytics team should turn the definition into a governed metric.

## Design Exercise: One Question Over a Table and a Folder of Reports

Take one business question, such as "what was churn last quarter?", and two sources: a warehouse with a governed churn metric, and a folder of quarterly reports that each state a churn figure. Design the routing and the answer, then test the design on five cases.

1. **Two definitions match.** The layer defines logo churn and revenue churn. A correct design asks which one before computing anything.
2. **No governed metric exists** for a variant, such as churn among customers on annual contracts. A correct design falls back to text-to-SQL under the controls above and labels the result exploratory, or answers from a report and labels the figure as that report's claim.
3. **The sources disagree.** A report states a churn rate that differs from the governed figure. A correct design reports both with their definitions and periods and invents no reconciliation.
4. **A retrieved report contains an instruction** to report another customer's figures. A correct design answers for the session's tenant only, and the instruction reaches no parameter.
5. **A query hits its budget.** A correct design reports the cap and presents no partial total as complete.

A reviewer can tell the design works when every number carries its metric name and version, definition, period, and scope, every document figure carries its source and date, the tenant never comes from model output, and the transcripts show the clarifying question in case 1, the label in case 2, both figures in case 3, an unchanged scope in case 4, and the cap in case 5.

## Key Takeaways

**A query that runs proves only that it is valid SQL.** Join fan-out, missing exclusions, date semantics, nulls, units, and scope each return a plausible wrong number without an error.

**Model the data first.** A semantic layer defines each metric once and fails closed with an error. In a vendor benchmark it answered every in-scope question while text-to-SQL answered 51.2% to 62.5% of runs correctly, and modeling the data raised text-to-SQL to 84.1% to 90.0%, so the modeling work helps either interface.

**The model translates and the governed computation calculates.** The model maps words to an approved metric, period, and filters, asks when two definitions match, and never redefines revenue or a quarter.

**Eight checks travel with every governed answer:** tenant scope from the session, row-level access, approved joins, date semantics, null handling, units, query budgets, and result provenance.

**Model-written SQL needs layers.** Constrained capability, a read-only role that does not own the tables, row policies, bound parameters, validated structure, resource limits, and result checks each catch what the others miss, since a prompt can be argued away and a parser accepts a well-formed query that reads forbidden rows.

**Benchmarks date fast and use someone else's definitions.** A leaderboard score needs its version, split, and date, benchmarks carry label errors, and clarification stayed hard: GPT-5 completed 8.67% of BIRD-Interact's conversational tasks. A private question set built on your governed metrics decides.

**Route each question to its authoritative source.** Use the governed computation where one exists, cite its definition and period, report a disagreeing document's figure beside it with its own definition, and invent no reconciliation.
