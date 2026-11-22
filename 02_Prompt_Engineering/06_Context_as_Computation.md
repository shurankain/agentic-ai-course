# Context as Computation: How a Model Reaches Its Input

A model works only with what reaches its context, and the task decides how material should get there. Some tasks have one large static input, such as a codebase, a contract archive, or a year of support transcripts. Some build their input as they run, since every tool result and every step an agent takes lands in its history. Some should improve from one episode to the next, which Module 03, Memory Systems covers. This lesson covers the first two: four ways a model can reach its input, the evidence on when each one works, recursive language models and code as action as two ways of treating context as something code computes over, and the techniques that keep a long agent run inside a usable context. Module 02, Context Engineering sets out the general strategies, and Module 06, Knowledge Ingestion and Lifecycle states what an answer over a whole collection must cover.

The decisions are which access mode a task starts with, when code or recursive calls earn their cost, and how an agent's history is kept bounded. The simplest credible baseline follows the task. If the material fits and the task looks something up, put it in the context and measure accuracy at that length. If it does not fit, retrieve, or store the material as files the model can search. When every item matters, count and filter with code. For a long run, drop old tool observations before reaching for summaries. Recursive sub-calls, code-mode tool use, and trained context management earn their place when measurements on the team's own tasks show the simpler mode failing.

## Three Problems, Three Different Fixes

Long input is one task whose static input is too large or too dense to read in one pass: a repository, an archive, a log. A long horizon is an agent's own history piling up over many steps, mostly tool observations it no longer needs. Cross-episode learning is what carries from one task to the next, and it belongs to memory and adaptation, which Module 03, Memory Systems covers.

The first two look alike, a context grown too large, and they take different fixes. Long input calls for a way to reach the parts the task needs without reading everything at once. A long horizon calls for a policy on what the agent keeps, drops, or condenses as it works. Code as action and subagents help with both, because they keep intermediate material out of the context that makes the decisions.

## Why a Larger Window Does Not Settle It

A context window states how much a model accepts, and the evidence shows how much of it the model uses well. Chroma tested 18 models in 2025 and found that performance changed markedly with input length even on simple tasks held at fixed difficulty. A single distractor, a passage on the topic that does not answer the question, lowered accuracy, and lower similarity between the question and the relevant passage made the decline with length steeper. Models also did worse on coherent text than on the same sentences shuffled, a result the authors could not explain (Hong, Troynikov, and Huber, "Context Rot", Chroma technical report, July 14, 2025). NoLiMa removed the literal overlap between question and answer, and at 32K tokens, 11 of 13 models scored at or below half their short-context score, with GPT-4o falling from 99.3 to 69.7 (Modarressi et al., ICML 2025, arXiv 2502.05167 v3). Position matters as well, which Module 02, Context Engineering covers under lost in the middle.

An agent's own history decays the same way. Xia and colleagues studied search agents and found that under a long context the models gave up or returned uncertain wrong answers well before the window was full, failures they called inconclusive searches. For one model on BrowseComp, summarizing the history whenever it passed a length threshold cut those failures from 58.2% of trajectories to 1.4% and raised accuracy from 33.8% to 49.0%, while tool calls rose from 27.7 to 62.8 per task and 41.6% of trajectories ended without an answer. For another model, a 32K threshold beat a 64K one on accuracy, 46.6% against 45.0%, and on inconclusive searches, with more tool calls and more unfinished runs (Xia, Wang, Huang, and Liu, "Diagnosing and Mitigating Context Rot in Long-horizon Search", arXiv 2606.29718 v3, October 2026, preprint). Monitors that read long transcripts miss more as the transcripts grow, which Module 14, Agent Security covers.

Measure accuracy at the lengths your task produces, with distractors like the ones your data holds. The contrasting case is a short, clean input, such as one contract and a pointed question about it, where the plain context is the strongest and cheapest option.

## Four Ways to Reach the Material

| Access mode | Question to ask first | Failure to test |
|---|---|---|
| Direct context | Does the material fit, and does the model use it at this length? | Missed details and interference from distractors |
| Search and retrieval | Can a targeted search find what the question needs? | Retrieval misses, and completeness claimed without coverage |
| Programmatic inspection | Can code filter, count, join, or locate the parts reliably? | Parser errors and wrong transformations |
| Recursive semantic processing | Does the task need semantic work on many parts that search and code cannot do? | Lost dependencies between parts, inconsistent subresults, and runaway work |

The modes combine. A model can search a file, read three matches into its context, and call a sub-model on one passage it cannot judge from a skim. The order is what matters: the cheaper mode first, and the next one when a measurement shows the cheaper one failing.

| Situation | Start with | Evidence, as dated history |
|---|---|---|
| The input fits, and the task looks something up | Plain context | Recursion lowered a needle-in-a-haystack score from 100 to 85 for DeepSeek v3.2 in a reproduction |
| The input exceeds the window, and few parts matter | Retrieval, or the input stored as files that the model searches | Coding agents searching the input as files scored 94.0 and 84.0 on BrowseComp-Plus |
| Every item matters, as in counting or pairing | Code over the items, with recursive calls for the semantic part | A recursive model raised OOLONG-Pairs from 0.1 to 58.0, where the same file-searching agents scored 4.8 and 6.5 |
| Many tool calls or large tool results | Code as action | 37% to 38% fewer tokens in vendor evaluations |
| A short sequential tool chain | Direct structured tool calls | About 8% higher cost with code on tau2-bench, vendor-run |
| A long agent run | Mask old observations, then summarize, then fold with a trained model | Masking matched summaries at about half the raw cost |

## Recursive Language Models

A recursive language model keeps the prompt outside the model. The input sits as a variable in a Python REPL, the root model sees metadata such as its type and length, and it writes code to peek at the input, search it, and partition it, calls sub-models on the pieces it selects, and returns its answer by calling `FINAL`. The model's attention window does not grow. The input lives in an environment the model inspects through code (Zhang, Kraska, and Khattab, MIT CSAIL, "Recursive Language Models", arXiv 2512.24601 v3, May 2026, with GPT-5 as the root model and GPT-5-mini for sub-calls).

On BrowseComp-Plus with 1,000 documents, 6 to 11 million tokens, base GPT-5 scored 0.0, often because the input exceeded its limits, while the recursive model scored 91.3, at about 1.7 times the mean cost of an agent that compacted its context and scored 70.5. OOLONG rose from 44.0 to 56.0 and CodeQA from 24.0 to 62.0. On OOLONG-Pairs, which needs nearly every pair of entries, base GPT-5 scored 0.1 F1 at 32K tokens and the recursive model 58.0 at depth 1. Coding agents that searched the input as files did well on retrieval and badly on aggregation: OpenCode with GPT-5 scored 94.0 on BrowseComp-Plus and 4.8 on OOLONG-Pairs, and Claude Code with Claude Opus 4.1 scored 84.0 and 6.5.

Two replications marked the limits. Wang reproduced the method with open models. At depth 1, DeepSeek v3.2 rose on OOLONG from 0.0 to 42.1 while Kimi K2 fell from 86.6 to 60.0, and depth 2 scored below depth 1 for both. On a needle-in-a-haystack lookup, DeepSeek v3.2 fell from 100 to 85 at depth 1 and to 70 at depth 2, and its time per query rose from 3.6 seconds to 89.3 and 344.5 (Wang, "Think, But Don't Overthink", arXiv 2603.02615, March 2026, single-author preprint). Alizadeh and colleagues at Apple found that within the model's window, below about 131K tokens, recursion often scored below the base model, and that under GPT-5 adding sub-calls to the REPL lowered CodeQA from 65.2 to 59.5 and BrowseComp-Plus from 89.7 to 86.0. Sampling eight candidate programs in parallel and choosing among them by self-consistency and stated confidence beat a single recursive run by up to 22.6 points for one model at similar wall-clock time (arXiv 2603.15653, March 2026, preprint).

The original paper lists the costs. Calls ran sequentially and blocked, which made runs slow. Costs had a long tail: the median run was cheaper than the base model's, and the mean was higher because of outlier trajectories. Without a warning line in its prompt, one model tried to sub-call on everything, thousands of sub-calls for basic tasks. More depth hurt Qwen3-Coder on OOLONG, from 48.0 at depth 1 to 26.0 at depth 2, mostly through syntax errors that propagated into sub-calls. Telling a final answer from an intermediate thought was brittle, and the authors called guardrails against exploding sub-call costs under-explored. DSPy implemented the pattern as a module, which Module 07, AI Frameworks Overview mentions. A local REPL is no sandbox, since the code the root model writes runs with the permissions of its process, so it belongs in an isolated environment (Module 14, Tool Policy and Information-Flow Enforcement).

The sketch below adds the guards the method leaves to its user, on a fixed decomposition: a shared call budget, limits on depth and fan-out, the identifiers each subresult covered, and a check that the parts add up to the input. A limit stops the whole run with its reason and never turns into a partial answer.

```python
class Budget:
    def __init__(self, calls):
        self.calls_left = calls

    def spend(self):
        if self.calls_left == 0:
            raise RuntimeError("call budget exhausted")  # stops the whole tree, not one branch
        self.calls_left -= 1


def find_all(doc_ids, read, judge, budget, depth=0, max_depth=3, leaf=25, fan_out=8):
    """Every document the judge marks relevant, with the ids each result covered.
    Code splits and merges; the model only ever judges a piece of at most `leaf` documents."""
    if len(doc_ids) <= leaf:
        budget.spend()
        verdicts = judge([read(d) for d in doc_ids])  # one model call on one small piece
        return {"hits": [d for d, v in zip(doc_ids, verdicts) if v], "covered": list(doc_ids)}
    if depth == max_depth:
        raise RuntimeError(f"{len(doc_ids)} documents left at depth {depth}")
    size = -(-len(doc_ids) // fan_out)  # ceiling division
    parts = [doc_ids[i:i + size] for i in range(0, len(doc_ids), size)]
    results = [find_all(p, read, judge, budget, depth + 1, max_depth, leaf, fan_out) for p in parts]
    merged = {"hits": [h for r in results for h in r["hits"]],
              "covered": [c for r in results for c in r["covered"]]}
    if sorted(merged["covered"]) != sorted(doc_ids):
        raise RuntimeError("a part was lost or counted twice")  # the aggregation check
    return merged


docs = {i: "brake failure reported" if i % 97 == 0 else "routine service" for i in range(10_000)}


def judge(texts):  # stands in for one model call that returns a verdict per text
    return ["failure" in t for t in texts]


budget = Budget(calls=1000)
result = find_all(list(docs), docs.get, judge, budget)
print(len(result["hits"]), "hits,", 1000 - budget.calls_left, "model calls,",
      len(result["covered"]), "documents covered")   # 104 hits, 512 model calls, 10000 covered
for limits in ({"budget": Budget(calls=1000), "max_depth": 2}, {"budget": Budget(calls=300)}):
    try:
        find_all(list(docs), docs.get, judge, **limits)
    except RuntimeError as err:
        print("stopped:", err)  # a limit is reported, never turned into a partial answer
```

The judge stands in for one model call per piece. With 10,000 documents, pieces of at most 25, and a fan-out of 8, the tree reaches depth 3 and makes 512 calls, and a depth limit of 2 or a budget of 300 calls stops it with the reason.

Justify each nested call by a semantic subproblem that search and code cannot settle, and treat a framework that permits recursion as no reason to recurse. The contrasting case is a count over structured records, where code computes the answer exactly and a recursive model adds cost and variance.

## Code as Action

With code as action, the model writes a program whose function calls reach the tools. Loops, filters, joins, and fan-out run in an interpreter, and only the program's output enters the model's context, where direct tool calling passes every intermediate result through it. CodeAct reported up to 20% higher success than JSON or text actions across 17 models on API-Bank and a benchmark of its own, in the models and tasks it tested (Wang et al., ICML 2024, arXiv 2402.01030).

Vendor evaluations measured the token side. Anthropic reported that programmatic tool calling lowered average usage from 43,588 to 27,297 tokens on complex research tasks, a 37% reduction, with accuracy on internal knowledge retrieval rising from 25.6% to 28.5% (Anthropic, "Introducing advanced tool use on the Claude Developer Platform", November 24, 2025). Its documentation reported roughly 38% fewer billed input tokens with unchanged accuracy on a 75-tool benchmark, and roughly 8% higher cost with unchanged scores on tau2-bench, where each turn makes one or two sequential calls (Claude Platform documentation, vendor-run). The same post reported that loading tool definitions on demand raised accuracy on MCP evaluations from 49% to 74% for one model and from 79.5% to 88.1% for another.

Independent work agrees on the direction. Across 14 models on BFCL v4, programmatic calling matched or beat native JSON calling in 11, and in 13 under parallel fan-out (Patel, Sen, Lumer, and Subbiah, "The Bitter Lesson of Tool Calling", arXiv 2608.06370, August 2026, preprint). An ablation that restricted Claude Code and Codex CLI to a single code-execution tool found pass rates statistically tied with the tool-rich setups, and the code-only arm cheaper than or tied with its cheapest rival in three of four cells, with the fourth directionally 14.4% costlier and not significant (Yang, Yu, and Desell, arXiv 2607.10569, KDD 2026 workshop).

The limits are practical. The interpreter needs a sandbox, which has its own cost and latency. A weak coder writes buggy programs, and a bug inside a loop repeats on every item. A program that retries a call repeats its effects: Anthropic's documentation described the model's code retrying a tool call whose result had not arrived within about four minutes, which for a write is the unknown outcome that Module 03, Durable Execution and Side Effects handles. Some tools were excluded, and in Anthropic's implementation tools provided through its MCP connector could not be called programmatically (Claude Platform documentation, read November 2026). A narrowly scoped tool stays the better interface for a sensitive write, where the policy check belongs on one call with known arguments (Module 14, Tool Policy and Information-Flow Enforcement).

Use code as action when a task makes many calls, fans out over items, or filters large results the model does not need to read. The contrasting case is a short sequential chain of one or two calls, where direct structured calls cost less.

## Managing a Long Agent Run

An agent's history grows with every observation it receives, and most of that history stops mattering a few steps later. Three techniques bound it, in rising order of cost and risk.

**Observation masking** replaces old tool outputs with a placeholder and keeps the agent's reasoning and actions. On SWE-bench Verified with Qwen3-Coder 480B, masking all but the last 10 observations solved 54.8% of tasks at about half the raw agent's cost, against 53.4% for the raw agent and 53.8% for LLM summarization, which cost slightly more than masking. With Gemini 2.5 Flash, both techniques lowered the solve rate (Lindenbauer et al., JetBrains Research, DL4C workshop at NeurIPS 2025, arXiv 2508.21433 v3).

**Summarization** condenses the history into text the model writes. It keeps facts that masking drops and adds a risk masking does not have: the summary becomes a write path into every later step, so an error or a planted instruction in it carries forward, which Module 03, Memory Systems covers. Rewriting a whole context at once can also collapse it. In one case study, monolithic rewriting shrank an agent's context from 18,282 tokens to 122 in one step, and accuracy fell from 66.7 to 57.1, below the 63.7 baseline (Zhang, Hu et al., "Agentic Context Engineering", ICLR 2026, arXiv 2510.04618 v3).

**Context folding** lets the agent branch into a sub-trajectory for a subtask and fold it back into a short summary when the subtask ends. With a 32K active context, a 36B model trained with reinforcement learning to fold solved 62.0% of 150 BrowseComp-Plus tasks and 58.0% of 500 SWE-bench Verified tasks, against 54.0% and 57.4% for the same model trained as a ReAct agent with a 327K context, while the folding agent before training scored 42.0% and 49.2% (Sun et al., "Scaling Long-Horizon LLM Agent via Context-Folding", arXiv 2510.11967, October 2025, preprint). Context management worked best in a model trained for it, and AgentFold, ReSum, and MEM1 are related trained approaches.

Providers built these techniques into their platforms. Anthropic reported that context editing, which clears stale tool calls and results as the context nears its limit, improved an internal agentic-search evaluation by 29%, and by 39% together with a memory tool, and cut token use by 84% over a 100-turn web search evaluation (Anthropic, "Managing context on the Claude Developer Platform", September 29, 2025, vendor-run). Subagents isolate in the same way: a subagent explores with its own context and returns a condensed summary, often 1,000 to 2,000 tokens, which Module 04, Multi-Agent System Patterns covers under subagent briefs. Module 03, Agent Harness Engineering covers handoffs and resets for runs that span sessions.

Start with masking, which is cheap and keeps the agent's reasoning. Add summaries where masking drops facts the agent needs, and review what they keep. Folding in a model trained for it earns its place on runs long enough to outgrow both. The contrasting case is a run of a few dozen steps that fits comfortably, where any of the three adds a failure mode and saves little.

## Design Exercises: Typed Calls Against Code, and One Corpus Four Ways

**Typed calls against code.** Take a record transformation, such as normalizing 2,000 supplier addresses through a lookup tool, and a read-only composition, such as finding every open order whose customer moved region this quarter across three tools. Build each as typed tool calls and as sandboxed code. Compare the number of calls, the context volume, the execution failures, the cost, and the wall-clock time. Then add one write, tagging the matched orders, and inject a timeout after the write succeeds. A correct comparison reports all five measures for both builds, shows the tag applied once after the retry, and names the task shape on which the typed calls won.

**One corpus four ways.** Take one collection of 5,000 documents and a question that needs every unit, such as which contracts allow assignment without consent. Answer it four ways: direct context over what fits, retrieval, programmatic inspection, and bounded recursion with limits on depth and fan-out, a shared budget, the provenance of every subresult, cancellation, and an aggregation check. Use the programmatic answer as the non-recursive baseline. A correct design accounts for every document as processed, failed, or skipped in each mode, reports cost and time per mode, and keeps a nested call only where a subproblem needed semantic judgment. Module 06, Knowledge Ingestion and Lifecycle sets out the contract such a question must meet.

## Key Takeaways

**A larger window does not settle long input.** Accuracy fell with input length at fixed difficulty across 18 models, fell faster with distractors and with little overlap between question and answer, and long agent histories produced searches that gave up before the window was full.

**Choose the access mode by the task.** Plain context for lookups that fit, retrieval or file search when few parts matter, code when every item matters, and recursive calls only for semantic work across many parts, each tried after the cheaper mode fails a measurement.

**Recursion helped aggregation and hurt lookups.** A recursive model raised OOLONG-Pairs from 0.1 to 58.0, while a reproduction saw a lookup fall from 100 to 85 and time per query multiply. The budget, depth and fan-out limits, provenance, and the aggregation check are the user's job.

**Code as action cuts tokens on tasks with many calls.** Vendor evaluations reported 37% to 38% fewer tokens, and independent work found code matching or beating JSON calls in 11 of 14 models, while a short sequential chain cost more with code and a retried program repeats its writes.

**Bound a long run in rising order of risk.** Masking matched summaries at about half the raw cost, summaries are a write path into later steps, and folding worked best in a model trained for it.

**Measure at your own lengths, distractors, and task shapes.** Published gains came from specific models, benchmarks, and scaffolds, and several reversed on another model or on inputs that fit.
