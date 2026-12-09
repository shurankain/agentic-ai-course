# Generation Parameters: Controlling Model Behavior

Generation parameters decide how a model picks each token from its probability distribution: temperature, top-p, top-k, and min-p shape the choice, and max_tokens, stop sequences, and penalties bound the output. The decision is which setting each step of an application needs, precise for a tool call and freer for a reply a person reads, and what changes when a reasoning model fixes or rejects those parameters.

---

## How LLMs Generate Text

Before diving into parameters, it is important to understand the generation process itself. An LLM operates autoregressively, generating text token by token, where each subsequent token depends on all preceding ones.

At each step, the model does the following:

1. **Receives context**: all tokens generated up to this point (plus the original prompt)

2. **Computes logits**: for each token in the vocabulary, the model produces a number (logit) reflecting its "confidence" that this particular token should come next

3. **Converts logits to probabilities**: through the softmax function, logits are transformed into a probability distribution where all values are positive and sum to 1

4. **Selects the next token**: this is where generation parameters come into play

The process repeats until a special end-of-sequence token is generated or the token limit is reached.

---

## Temperature: Degree of Randomness

### What Is Temperature

Temperature is the primary parameter controlling the "randomness" of token selection. Technically, temperature divides the logits before applying softmax: each logit is divided by the temperature value, then softmax is applied to the result to obtain probabilities.

What happens at different temperature values?

**Temperature = 0 (or close to zero)**: The distribution becomes "sharp": virtually all probability concentrates on the token with the maximum logit. At 0 the model always selects the most probable token, which is greedy decoding. Sampling randomness is gone, yet a hosted model can still return different responses to the same prompt, for reasons covered under Combining Parameters below.

**Temperature = 1**: The original distribution as the model "sees" it after training. A balance between probable and less probable tokens.

**Temperature > 1**: The distribution "flattens": even unlikely tokens get a chance of being selected. The model becomes unpredictable, sometimes creative, sometimes nonsensical.

### Visualizing the Effect

Suppose the model predicted the following logits for four tokens:
- "the": logit 2.0
- "a": logit 1.5
- "an": logit 1.0
- "this": logit 0.5

At different temperatures, the probabilities distribute as follows:

| Temperature | "the" | "a" | "an" | "this" |
|-------------|-------|-----|------|--------|
| 0.1 | 99.3% | 0.7% | 0.0% | 0.0% |
| 0.5 | 64.4% | 23.7% | 8.7% | 3.2% |
| 1.0 | 45.5% | 27.6% | 16.7% | 10.2% |
| 1.5 | 38.5% | 27.6% | 19.8% | 14.2% |
| 2.0 | 35.0% | 27.3% | 21.2% | 16.5% |

At temperature 0.1, the choice almost always falls on "the". At temperature 2.0, the distribution flattens toward uniform: even "this" is picked about one time in six.

### When to Use Which Temperature

The bands below are common starting points with no study behind the exact numbers. Tune them per task against your own outputs, and note that many reasoning models fix or ignore temperature (see Reasoning Model Parameters below).

**Temperature 0 (greedy decoding)**:
- Code generation where syntax must be exact
- Mathematical computations
- Data extraction from text
- Classification
- Tool selection in an agent

**Temperature 0.3-0.5 (low variability)**:
- Document summarization
- Translation
- Answering factual questions
- Generating tool arguments

**Temperature 0.7-0.8 (moderate variability)**:
- User-facing conversation
- Writing emails
- Explaining concepts
- Most assistant tasks

**Temperature 0.9-1.2 (high creativity)**:
- Creative writing
- Brainstorming ideas
- Generating alternatives
- Poetry and literary texts

### Relationship Between Temperature and Information Theory

Temperature has a deep connection to the concepts of entropy and perplexity:

**Entropy** of a probability distribution measures the uncertainty of selection. The entropy formula sums the product of each token's probability and the logarithm of that probability (with a negative sign). At temperature=0, all probability is on a single token, so entropy equals zero (no uncertainty). At high temperature, the distribution approaches uniform, and entropy is maximal.

**Perplexity** is the exponential of entropy (2 raised to the power H). Intuitively, perplexity indicates how many equally probable options the model is "choosing" from on average. A perplexity of 10 means the choice is equivalent to randomly selecting from 10 equally probable tokens.

Temperature directly controls the perplexity of generation: low temperature, then low perplexity (confident selection), high temperature, then high perplexity (many alternatives).

### Sampling vs Greedy: Exploration vs Exploitation

Why use sampling (random selection) at all, rather than always picking the most probable token (greedy)?

This is the classic **exploration vs exploitation** dilemma:

**Greedy (exploitation)**: Always take the best option according to the current estimate. Pros: stable, reproducible. Cons: gets stuck in local optima, generates monotonous text.

**Sampling (exploration)**: Sometimes select less probable options. Pros: discovers unexpectedly good solutions, produces diverse text. Cons: may select a poor token.

In practice:
- For **deterministic tasks** (code, data): greedy: we need the single correct answer
- For **creative tasks**, sampling: diversity matters more than stability
- For **dialogue**: moderate sampling: lively language without absurdity

---

## Top-p (Nucleus Sampling): Adaptive Selection

### The Problem with Fixed Temperature

Temperature has a drawback: it affects all situations equally. But sometimes the model is highly confident about the next token (99% probability), and sometimes it is not (the distribution is uniform).

Consider the sentence: "Paris is the capital of ___". The model is nearly certain the next word is "France". Here, a temperature of 0.7 can already cause problems: why give less probable tokens a chance?

But in the sentence "My favorite ___ is..." there are many reasonable continuations: "dish", "activity", "place", "season". Here, a temperature of 0.7 may be too conservative.

### How Top-p Works

Top-p (also known as nucleus sampling) solves this problem adaptively. Instead of temperature, we specify a cumulative probability, and consider only the tokens whose combined probability reaches this threshold.

Algorithm:
1. Sort tokens by descending probability
2. Accumulate probabilities until the sum reaches top_p
3. Sample randomly from the resulting set (nucleus)

With top_p = 0.9, we consider the minimal set of tokens covering 90% of the probability mass.

### Adaptiveness of Top-p

Here is why top-p is "smarter" than temperature:

**Model is confident** (one token with probability 0.95):
- With top-p = 0.9, only 1 token is considered
- Randomness is minimal, as it should be

**Model is uncertain** (five tokens at 0.18-0.20 each):
- With top-p = 0.9, all 5 tokens are considered
- Randomness is high, reflecting the actual uncertainty

Top-p automatically adapts to the model's confidence, whereas temperature operates the same way in all situations.

### Recommended Top-p Values

- **Top-p = 0.5**: Very conservative, little variability
- **Top-p = 0.9**: Standard value, good balance
- **Top-p = 0.95**: More diversity
- **Top-p = 1.0**: All tokens are considered (effectively disabled)

---

## Top-k: Hard Limit

### How Top-k Works

Top-k is the simplest of the three parameters. It simply restricts the selection to the k tokens with the highest probability.

With top_k = 5, the model selects the next token only from the five most probable, ignoring all others.

### Drawback: Inflexibility

Top-k has a significant drawback. It does not adapt to the situation:

**Problem 1: top_k is too small**

When the model is uncertain, many tokens have similar probabilities. With top_k = 5, we may cut off good options.

Example: 10 tokens at about 9-10% each. Top_k = 5 cuts off half the reasonable options.

**Problem 2: top_k is too large**

When the model is confident, considering many tokens is pointless.

Example: one token with 95% probability, the rest at 0.1% each. Top_k = 50 includes a bunch of unlikely tokens, but they will rarely be selected anyway.

### When to Use Top-k

Top-k is useful as an additional "safety valve" in combination with other parameters. A value of top_k = 40-50 prevents selection of extremely unlikely tokens without overly restricting the choice.

---

## Min-P: Adaptive Threshold (2024)

### The Problem with Top-p and Top-k

Both classic methods have a drawback: they do not account for the **absolute** probability of tokens, only their rank or cumulative share.

Consider the following situation:
- Token A: 40% probability
- Token B: 30%
- Token C: 15%
- Tokens D-Z: 0.5% each

With top_p = 0.95, we include tokens A, B, C, and several from D-Z. But why include a token with 0.5% probability when the best one has 40%?

### How Min-P Works

**Min-P** sets a **relative probability threshold**: a token is included for consideration only if its probability is greater than or equal to min_p multiplied by the probability of the best token.

With min_p = 0.1 and the best token at 40% probability:
- Threshold = 0.1 x 0.4 = 4%
- Tokens with probability < 4% are discarded

This is **adaptive**: when the model is confident (best token at 90%), the threshold is high (9%). When uncertain (best at 20%), the threshold is low (2%).

### Advantages of Min-P

The following table compares the four main sampling methods across two dimensions: whether they adapt to the model's confidence level and whether they account for absolute token probabilities. Min-P is the only one of the four that scores positively on both.

| Method | Adapts to confidence? | Accounts for absolute probabilities? |
|--------|----------------------|--------------------------------------|
| Temperature | No | Yes (via scaling) |
| Top-k | No | No |
| Top-p | Partially | No |
| **Min-p** | **Yes** | **Yes** |

Min-P is available in local runtimes such as llama.cpp and Ollama. Its authors reported better results than top-p on creative writing (Nguyen et al., "Turning Up the Heat: Min-p Sampling for Creative and Coherent LLM Outputs", arXiv 2407.01082, 2024), and a re-analysis reported flaws in each line of evidence behind that claim (Schaeffer, Kazdan, and Denisov-Blanch, "Min-p, Max Exaggeration: A Critical Analysis of Min-p Sampling in Language Models", arXiv 2506.13681, 2025). Compare it with top-p on your own task before switching.

**Recommended values:** min_p = 0.05-0.1

---

## Combining Parameters

In practice, parameters are often used together. The typical order of application:

1. **Temperature** is applied to logits
2. **Softmax** converts to probabilities
3. **Top-k** removes all tokens except the top k
4. **Top-p** removes tokens outside the nucleus
5. **Selection** from the remaining set

Three details in that pipeline decide whether your settings do what you think. Top-k finds the k-th largest probability and zeroes everything below it, then renormalizes, so the surviving probabilities are not the ones you saw before the cut. Top-p sorts descending and accumulates until the running sum reaches the threshold, which means the nucleus is a different size on every token: wide where the model is unsure, one or two tokens where it is confident. Selection is a roulette wheel over what is left, drawing a random number and walking the tokens until the cumulative probability passes it.

At temperature 0 the rest of the pipeline stops mattering. The implementation takes the highest logit directly, so top-k and top-p are ignored and sampling randomness is gone. Repeated calls can still differ, because serving systems batch requests together and many kernels change their reduction order with batch size, which can flip a near tie between two tokens. Thinking Machines Lab traced most of this nondeterminism to that missing batch invariance ("Defeating Nondeterminism in LLM Inference", September 2025). Do not promise identical outputs from temperature 0 alone. Setting `temperature=0, top_p=0.9` and expecting the top_p to do something is a common misreading.

### Recommended Combinations

These combinations are starting points to tune in the same way.

**For precise tasks (code, data)**: temperature = 0, top_p = 1.0 (irrelevant at temp=0), top_k = 1 (greedy decoding).

**For factual responses**: temperature = 0.3, top_p = 0.9, top_k = 40.

**For a chat assistant**: temperature = 0.7, top_p = 0.95, top_k = 50.

**For creative tasks**: temperature = 1.0, top_p = 0.98, top_k = 100.

---

## Other Important Parameters

### Reasoning Model Parameters

Reasoning models (OpenAI's o-series from 2024, Claude with extended thinking, Gemini with thinking mode, DeepSeek R1, and by 2026 most frontier models) introduce parameter constraints and controls that override the standard generation parameters.

**Temperature constraints:**

Reasoning models do not honor sampling controls the way standard models do. OpenAI's o-series models (o1, o3, o4-mini) ran at a fixed temperature of 1, with no user control over sampling. Anthropic went further: from Claude Opus 4.7 (April 2026), a non-default `temperature`, `top_p`, or `top_k` returned a 400 error, and the guidance was to leave them out and steer the model through instructions and its effort setting. Anthropic's API version 2026-10-21 then removed all three parameters for every model, so requests that set them returned a 400 error (Anthropic, "Model deprecations", Claude Platform documentation). Frontier APIs have been removing the sampling dial from reasoning models, so the rest of this lesson describes the parameters on models that still accept them, which includes most open-weight models served locally. Temperature 0 never guaranteed identical outputs either. DeepSeek R1 recommended temperature 0.6 for reasoning tasks, noting that lower values could cause repetitive loops in the thinking process.

**Thinking budget parameter:**

A parameter specific to reasoning models, controlling how much compute the model spends on reasoning before producing a final answer. Providers expose it in one of two styles, a token budget or an effort level, and the names change between model generations. In 2025 and 2026, for example, OpenAI used `reasoning_effort` with `low`, `medium`, and `high`. Anthropic moved from a `budget_tokens` value inside the `thinking` block to effort levels, and from Claude Opus 4.7 its API rejected `budget_tokens`. Google moved from `thinkingBudget` on Gemini 2.5 to `thinkingLevel` on Gemini 3. DeepSeek's 2025 models switched thinking on or off with no effort level, and its V4 models in 2026 accepted a `reasoning_effort` value. Names, value types, and defaults are not interchangeable, so systems that target more than one provider should wrap the control in their own abstraction and map it per provider, checking each provider's current reference.

A low effort level or a small token budget produces faster, cheaper responses with less thorough reasoning, suitable for simple tasks. A high effort level or a large budget enables deep multi-step reasoning for complex math, code, and analysis tasks.

**Practical implications:** For agentic systems, the thinking budget is a new optimization lever. Simple tool-selection decisions need minimal reasoning budget, while complex planning steps benefit from maximum budget. This creates a new dimension of cost-latency-quality trade-off beyond traditional temperature tuning.

### max_tokens

The maximum number of tokens in a response. A critically important parameter:

- Too small a value: the response gets cut off
- Too large: a runaway response runs longer before it stops. Unused tokens are not billed, since providers charge for the tokens generated, but some providers count the full max_tokens against the rate limit

Recommendations by task:
- Classification: 5-20 tokens
- Short answer: 50-100 tokens
- Explanation: 200-500 tokens
- Function code: 500-1000 tokens
- Article: 1000-2000 tokens

### stop sequences

Character sequences that cause generation to stop when encountered. Useful for structured responses:

- `"\n"`: stop after the first line
- `"```"`: stop at the closing fence of a code block. This works only when the prompt or a prefilled reply has already opened the block, because otherwise the opening fence triggers it and the reply comes back empty
- `"\nObservation:"`: stop before the next step in an agent
- `"</answer>"`: stop after the closing tag

### presence_penalty and frequency_penalty

Penalties for repetition:

**presence_penalty**: A penalty for using a token that has already appeared in the text. The penalty is the same regardless of the number of repetitions. Helps avoid fixating on the same words.

**frequency_penalty**: A penalty proportional to the number of occurrences. The more often a token has been used, the lower its probability of being selected again.

### Mathematics of Repetition Penalties

Both penalties work by modifying logits **before** applying softmax. Each logit has two penalty terms subtracted: presence_penalty multiplied by a token appearance indicator (1 if the token has appeared, 0 otherwise), plus frequency_penalty multiplied by the number of token occurrences.

**Presence penalty** subtracts a fixed value from the logit if the token has appeared at least once. This is a "one-time" penalty. It does not matter whether the token appeared 1 time or 100 times, the penalty is the same.

**Frequency penalty** subtracts a value proportional to the number of occurrences. Each repetition increases the penalty.

| Scenario | Presence | Frequency | Effect |
|----------|----------|-----------|--------|
| Token appeared 1 time | -0.5 | -0.5 | -1.0 to logit |
| Token appeared 5 times | -0.5 | -2.5 | -3.0 to logit |
| Token appeared 10 times | -0.5 | -5.0 | -5.5 to logit |

### Repetition penalty (alternative)

Some frameworks (especially Hugging Face) use **repetition_penalty**: a multiplicative penalty instead of an additive one. If a token has already appeared, its logit is modified depending on its sign: positive logits are divided by repetition_penalty, negative logits are multiplied by it.

With repetition_penalty = 1.2, positive logits decrease (divided by 1.2), while negative logits become even more negative (multiplied by 1.2). This prevents repetition regardless of the logit's sign.

**Key difference:** Additive penalties (presence/frequency) operate in logit space, while the multiplicative penalty (repetition) scales them. At high values, the multiplicative penalty can be more aggressive.

Recommendations:
- To avoid looping: presence = 0.5, frequency = 0.5
- For technical text (term repetition is OK): presence = 0, frequency = 0.2
- For creative text: presence = 1.0, frequency = 0.8

---

## Generation Parameters in AI Agents

In agentic systems, different components require different generation settings.

### Tool Selection

When an agent decides which tool to use, this is a critical juncture where errors are costly. Calling the wrong API or querying the wrong database has real consequences.

Optimal settings: temperature = 0, max_tokens = 50-100, stop_sequences = ["\n"]. Consistency here matters more than diversity.

### Argument Generation

Tool arguments must be precise, correct JSON syntax, valid parameter values. Use temperature = 0 and max_tokens = 200-500. A stop sequence of ["```"] helps only after a prefilled opening fence. Without one, prefer the provider's tool calling or schema-constrained output (Module 01, LLM Providers and APIs).

### Reasoning (Chain of Thought)

When an agent "thinks" about a problem, a small amount of variability can help find unconventional solutions. Recommended parameters: temperature = 0.5, top_p = 0.9, max_tokens = 500-1000, stop_sequences = ["Action:", "Final Answer:"].

### Response to User

The final response should be lively and natural, but not overly creative. Optimal configuration: temperature = 0.7, top_p = 0.95, max_tokens = 500-2000, presence_penalty = 0.5, frequency_penalty = 0.3.

---

## Impact on Cost and Performance

Generation parameters affect quality and economics:

**max_tokens**: Caps what one call can spend on output. A reasonable limit bounds the cost of a runaway response, while a response that stops on its own costs the same under any limit.

**stop_sequences**: Proper stop sequences prevent generation of unnecessary text. If the model tends to append "Have questions? Feel free to ask!": a stop sequence can cut that off.

**Caching**: Provider prompt caching reuses a repeated prompt prefix at any temperature and bills the cached input at a reduced rate (Module 01, LLM Providers and APIs). Caching whole responses is the application's own choice, covered in Module 01, Integration Patterns.

---

## Design Exercise: Settings for Each Step of an Agent

An order-support agent takes four kinds of step: choosing a tool, filling the tool's JSON arguments, reasoning about whether a refund rule applies, and writing the reply the customer reads. The reasoning step runs on a reasoning model and the others on a standard one. Design the generation settings for each step: temperature and top-p, whether top-k or min-p adds anything, max_tokens and the truncation it can cause, stop sequences, and repetition penalties. For the reasoning step, state which sampling parameters the provider fixes or rejects and how your code sets the reasoning budget or effort level behind an abstraction of its own, and describe the test on logged requests that confirms each choice.

A reviewer can tell the design works when tool choice and arguments run at temperature 0 with a token limit that fits the largest valid argument, when the customer reply has a setting chosen by testing, when no sampling parameter goes to a model that rejects it, and when a renamed reasoning control changes one adapter and nothing else. The contrasting case is a tagline generator for a marketing team, where a higher temperature and several sampled candidates are the purpose.

---

## Key Takeaways

1. **Temperature** is the primary parameter for controlling randomness. 0 for precision, 0.7 for balance, 1+ for creativity.

2. **Top-p (nucleus sampling)** adaptively selects the number of tokens under consideration based on the model's confidence. Generally preferable to top-k.

3. **Top-k** strictly limits the number of candidates. Useful as an additional filter but less flexible.

4. **Combining parameters** provides better control. A typical combination: temperature + top_p + a reasonable top_k.

5. **Different stages of agent operation require different settings**. Tool selection: temperature=0, user response: temperature=0.7.

6. **Reasoning models override standard parameters**. Providers have fixed temperature for reasoning models or rejected sampling parameters outright, and a reasoning control, a token budget or an effort level depending on the provider and generation, sets the depth of reasoning as a cost-latency-quality lever. Wrap it in your own abstraction, since the names change.

7. **Experimentation is essential**. Optimal parameters depend on the specific model, task, and user expectations.
