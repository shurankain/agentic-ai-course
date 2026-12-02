# Debugging LLM Applications

A failure in an LLM application rarely repeats on demand. The same request can pass nine times and fail on the tenth, the failure is often a judgment about quality with no exception thrown, and the cause can sit in the prompt, the retrieved documents, or the model, with no stack trace and no line of code to blame. The usual shortcut, rerunning the request and editing the prompt until one output looks right, proves nothing, because one clean output is what an intermittent failure produces most of the time.

This lesson's procedure is the one an engineer uses for a flaky test, adjusted for those facts: classify the symptom, reproduce it from the logged request, change one thing, and measure the failure rate over repeated runs. Retrieval failures get a workflow of their own, and two production checks, hallucination detection and anomaly detection, are where many symptoms first appear. Debugging model training, such as tensor shapes and gradients, is a different procedure, in Module 21, ML System Design.

## Step 1: Classify the Symptom

"Bad response" is not a diagnosis. Name the defect in terms a test can check, such as a wrong figure, an ignored format, an answer that runs too long, a fact from earlier in the conversation left out, or eleven seconds of latency. Then place it in one of five layers, each with its own first check.

| Layer | Typical symptom | First check |
|---|---|---|
| Infrastructure | Timeouts, rate limits, network or authentication errors | Status codes and provider errors in the logs, since these failures are deterministic |
| Integration | A parse that fails some of the time, context lost between calls, a value serialized wrongly | The raw model output beside the parser's input, since the intermittency comes from variation in the output format |
| Prompt | The model runs and does something other than what was asked, such as a wrong format or a missed fact | The full prompt as sent: unclear or conflicting instructions, a format described where an example would work better, and facts truncated by the token budget or lost in the middle of a long context (Module 01, Context Windows) |
| Retrieved data | A wrong fact read faithfully from the wrong context | The passages retrieved for the failing request, through the RAG workflow below |
| Model behavior | Hallucination, ignored instructions, wrong tone, too much or too little detail | Repeated runs, then another model, and the remedy may be a model change or an accepted limit |

A wrong fact in a system with retrieval usually traces to the retrieved text, so check what came back before blaming the model. Slowness and cost are symptoms too. Split the latency by stage, with prefill and generation timed separately inside the model call, count the tokens that add cost and no quality, check that repeated queries hit the cache, and under load look for rate limits, contention, and head-of-line blocking.

In a chain of calls or an agent's loop, find the failing step before the layer. Read each step's output in order, since a parse that went wrong at step 2 makes every later step meaningless, and soft errors, values that are slightly wrong, pass each check and accumulate until the final step fails. For an agent, a log of why it chose each tool shows the decision points, and a choice a person would not make points to a vague tool description or to context the agent lacked. A trace viewer, which shows each stage of a request with its input, output, latency, and metadata, is the tool for this step (Module 12, Tracing and Logging, and for agents Module 12, AgentOps).

## Step 2: Reproduce the Failure from the Logged Request

A failure that cannot be reproduced cannot be shown fixed, and identical settings do not give identical outputs. A fixed seed repeats the sampler's random draws, and temperature 0 removes sampling by taking the most likely token at each step, but neither makes hosted output repeatable: serving systems batch requests together, and kernels that are not batch-invariant change the numerics of a request with the load on the server (Thinking Machines Lab, "Defeating Nondeterminism in LLM Inference", September 2025). Reproduction is therefore a rate. Replay the logged request a fixed number of times and count the failures. A failure in 6 of 20 replays is reproduced, and one absent from 20 is either rare or depends on state the log missed.

The replay needs everything the model saw: the system message, the few-shot examples, the retrieved context, the user's message, and every parameter. A state snapshot adds what shaped the request from outside, which is the model version, the prompt version, the retrieval configuration, and the state of the vector store. Prompts go under version control as strictly as code, since a replay against an edited prompt tests a different system.

Production adds its own aids. Extended logging on a random sample of traffic gives a statistical picture without logging everything. A debug flag turns on full logging for one user who reported a problem. A replay of a logged production request in a test environment, with its full context, turns a complaint into a test case.

## Step 3: Change One Thing, Stated as a Hypothesis

Write the suspected cause as a hypothesis that a test can decide. "The model responds poorly" decides nothing. "The model ignores the system prompt when the user message exceeds 500 tokens" names a condition and a behavior, so it can be linked to test cases on both sides of the condition. Keep it open until the cases decide: confirmed when more than 90% of the matching cases reproduce the behavior, rejected below 10%, and open in between, with each rate taken from replays as in step 2.

Then change one variable. A new wording, a retrieval parameter, a model version, and a temperature each move the failure rate, and two changes at once hide which one did it. A prompt playground speeds up iteration on wording and misleads when a variant is judged by one output, so run each variant on the same cases several times and compare rates. Match the change to the layer found in step 1. A retrieval fault patched with a prompt instruction returns with the next query that retrieves the same document.

## Step 4: Measure the Fix over Repeated Runs

A fix is a change in the failure rate on the same cases, and comparison tools run the old and new versions side by side on the same inputs, whether they differ in prompt, model, or parameters. The arithmetic says how many runs are enough. A failure seen in 6 of 20 replays before and 0 of 20 after has improved, but with no failures in n runs the 95% upper bound on the rate is about 3 divided by n. Twenty clean runs bound it only below 15%, and a claim under 2% takes about 150. Module 03, What is an AI Agent applies the same bound to autonomy thresholds.

Each fixed failure joins the regression set, the stored cases with expected results that run on every change of prompt, model, or configuration. The set also holds the inputs that break systems: unusual formats with emoji, special characters, or injected code, very short and very long queries, ambiguous questions that need a clarifying reply, and adversarial prompts. A model answers these with the same confidence as easy ones, so the system needs a defined way to degrade, saying it cannot answer instead of answering badly in a confident tone. In production, a canary runs the fix on a small share of traffic beside the stable version, and a quality drop in the canary stops the rollout (Module 13, Deployment Strategies).

## RAG Debugging Workflow

A wrong answer from a retrieval-augmented system has its cause in one of four stages, and the workflow finds the stage before anything changes. Module 06, RAG Basics describes the pipeline itself.

Retrieval is checked first, for whether the right documents were found at all. Inspect the query that reached the vector store, since a model sometimes reformulates the user's question badly, and look for the relevant documents in the top k. If they are missing, the cause is the embedding, the chunking, or a document absent from the index. The red flags are top-k similarity scores that are low against the scores known-good queries get from the same embedding model, and a reformulation that lost the question. Absolute cosine ranges differ between embedding models, so a fixed cutoff such as 0.5 does not carry from one model to another.

Ranking decides whether the right documents reached the top. A relevant document can be retrieved and still rank below irrelevant ones, and a cross-encoder reranker occasionally demotes relevant results that have unusual formatting. The red flags are a relevant document in the top 20 that drops out of the top 5 after reranking, and flat reranker scores that do not separate relevant results from the rest.

Context assembly decides whether the prompt was built well from what was found. Check for truncation to fit the token budget, chunks from unrelated documents interleaved, and an answer split across a chunk boundary, where chunk size and overlap are the settings to inspect (Module 06, Chunking Strategies). Context above 80% of the model's effective window is a red flag.

Generation decides whether the model used the context or answered from its own knowledge. The red flags are a grounding ratio below 0.3, claims absent from the context, and phrases such as "based on my knowledge", and the change to test is an instruction to answer only from the context and to say when the context lacks the answer.

The shortcut works backward from generation. A high grounding ratio with a wrong answer means the model used bad context faithfully, so the cause sits upstream. A low ratio with good documents in the index puts it in generation. A small analyzer that runs these checks and labels each failure with its cause and a next step keeps the triage the same every time.

## Hallucination Detection in Production

A single hallucination rate says that hallucinations happen and not where. Detection works in layers that differ in what they catch and in what they cost.

Consistency across runs catches invented claims. Run a high-stakes query several times, three runs being a reasonable balance of cost and coverage, extract the factual claims from each response, and flag disagreements: when one run says revenue was 50 million and another says 75 million, at least one figure is invented. The check multiplies the query's cost by the number of runs.

The grounding ratio catches answers that drift from the retrieved context. It is the share of response tokens that match or paraphrase the context, and below 0.3 most of the answer came from somewhere else. Word overlap is the cheap version, and a natural language inference (NLI) model, which judges whether the context entails a claim, is the stronger one.

Contradiction tracking catches a model that disagrees with itself within a session: an NLI model checks each new response against a store of the claims made so far, and "the deadline is Friday" followed by "the deadline is next Wednesday" means one of them is wrong.

Validation against a source of truth catches the rest wherever such a source exists. "Your order shipped on Tuesday" can be checked against the order database. This is the most reliable layer, and it needs integration work for each domain.

A production pipeline combines them: the grounding ratio on every response, consistency checks on a 5% random sample, contradiction tracking within sessions, and fact validation where ground truth exists. Alert when the grounding ratio stays below its threshold for more than a set number of consecutive responses, when consistency checks diverge on more than 20% of sampled claims, or when any fact validation fails.

## Anomaly Detection for LLMs

Many failures reach the team as an alert before any user reports them. Four statistical detectors cover the common shapes of change, and each misses something another one catches.

A z-score catches a sudden jump. Compute z = (x - μ_baseline) / σ_baseline for latency, token counts, or error rates, and alert at |z| > 2.5 (about 98.8% of normal values fall inside) or |z| > 3.0 (99.7%). It misses gradual drift.

CUSUM, the cumulative sum, catches a slow trend. The upper statistic, U_n = max(0, U_{n-1} + (x_n - μ - k)), accumulates deviations above the target and catches rising latency, token counts, or error rates. The lower statistic, L_n = max(0, L_{n-1} + (μ - k - x_n)), catches a falling value, which is how gradual quality degradation shows on a score where higher is better. Here k is the allowed deviation, typically 0.5σ, and an alert fires when either statistic exceeds h, typically 4 to 5σ (NIST/SEMATECH e-Handbook of Statistical Methods, CUSUM control charts).

An exponentially weighted moving average (EWMA) tracks the recent level with less noise: `EWMA_t = lambda * x_t + (1 - lambda) * EWMA_{t-1}`, where lambda is the weight on the newest value, usually set between 0.2 and 0.3 in process control (NIST/SEMATECH e-Handbook of Statistical Methods, EWMA control charts). A larger lambda reacts faster and smooths out less noise.

The population stability index (PSI) catches a shift in the inputs. Over bins i, PSI is the sum of (Actual_i - Expected_i) x ln(Actual_i / Expected_i). A value below 0.1 means no meaningful change, 0.1 to 0.2 a moderate change worth investigating, and 0.2 or more a significant change that needs action. It matters most for retrieval systems, where drift in the queries says the knowledge base needs updating.

## Worked Example: A Wrong Answer Traced to Its Cause

The example is illustrative. An internal assistant answers employees' questions from the HR policy documents. An employee asks how many weeks of parental leave the company gives and is told 12. The current policy says 16. The previous version, which said 12, was superseded a quarter ago and never removed from the index.

Classify. The answer states a wrong figure in a system that retrieves documents, so the retrieved data and the model's use of it are the first suspects. The trace shows two passages in the context: the superseded policy at rank 1 and the current one at rank 3.

Reproduce. The logged request, replayed 20 times with its parameters and the index as it stood, gives the wrong figure 13 times. The wrong answers have a grounding ratio of 0.8, so the model is answering from the context, and the variation comes from which of two conflicting passages it follows.

Hypothesize and change one thing. The first fix proposed was a prompt line telling the model to prefer the most recent policy. On 20 replays it cut the failures from 13 to 5 and left the cause in place: the index still offered both versions, and the next question about a revised policy would meet the same conflict. The hypothesis that fits the evidence is that the answer goes wrong when a superseded version is retrieved beside the current one. The change that tests it removes superseded versions from retrieval and keeps them as history, the treatment Module 06, Knowledge Ingestion and Lifecycle gives every derived copy of a revised document. The prompt line is reverted, so that only one thing changes.

Measure. After the change, the request fails 0 times in 20 replays, which bounds its failure rate below about 15%. The 30 policy questions in the regression set, each replayed 5 times, fail 0 times in 150 runs, which bounds the rate on policy questions below about 2%. The question then joins the regression set.

The contrasting path starts from the same symptom with a grounding ratio of 0.2. Then the model answered from its own knowledge with the current policy in its context, the cause sits in generation, and removing a document would change nothing. The instruction to answer only from the context, measured the same way, is the change to test.

## Design Exercise: An Intermittent Parse Failure

An extraction service returns invoice fields as JSON, and the parser downstream rejects about one response in 15. Write the four steps for this failure: the layer you suspect first and the check that confirms it, what the replay needs from the logs and how many replays you would run, one hypothesis with the cases that would confirm or reject it, and the measurement that would show the fix worked. Then name the contrasting case, the evidence in the logs that would move the cause from integration to the model, so that a schema-constrained output (Module 08, Structured Output Techniques) is the fix instead of a parser change.

A reviewer can tell the plan works when the first suspect is integration, since a parse that fails some of the time usually comes from variation in the output format. The replays use the logged prompt version and parameters and number at least 45, enough to expect three failures at the observed rate. The hypothesis names a condition, such as responses that wrap the JSON in prose. The measurement asks for about 300 clean runs before claiming a failure rate under 1%.

## Key Takeaways

1. **Debug by procedure: classify, reproduce, change one thing, measure.** One clean output after a prompt edit proves nothing about an intermittent failure.
2. **Name the defect, then the layer.** Infrastructure, integration, prompt, retrieved data, and model behavior each have a first check, and in a chain the failing step comes before the layer.
3. **Reproduction is a rate.** A fixed seed or temperature 0 does not make hosted output repeatable, so replay the logged request many times and count the failures.
4. **Log everything the model saw.** Keep the full prompt with its system message, examples, and retrieved context, and the versions of the model, the prompt, and the retrieval configuration.
5. **State the cause as a testable hypothesis and change one variable at a time.** Confirm above 90% of matching cases, reject below 10%, and match the fix to the layer.
6. **Measure a fix on the same cases over repeated runs.** With no failures in n runs, the 95% upper bound is about 3 divided by n, so 20 clean replays bound the rate only below 15%.
7. **Every fixed failure joins the regression set.** The set also holds edge cases and adversarial inputs, and a system that cannot answer well says so.
8. **Locate RAG failures stage by stage, starting from generation.** A high grounding ratio with a wrong answer points upstream to retrieval, ranking, or assembly, and a low one points to generation.
9. **Detect hallucinations in layers.** Use the grounding ratio on every response, consistency checks on a sample, contradiction tracking in sessions, and validation against a source of truth where one exists.
10. **Match the detector to the change.** A z-score catches jumps, CUSUM slow trends, EWMA the recent level, and PSI drift in the inputs.
