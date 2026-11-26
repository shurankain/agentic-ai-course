# Language Model Interpretability

Imagine you hired a brilliant consultant who solves the most complex problems but categorically refuses to explain his reasoning. You do not know whether he bases decisions on deep analysis or on spurious correlations. You cannot predict when he will make a mistake. This is exactly the situation we face with modern language models.

Interpretability is a research field aimed at understanding *how* and *why* neural networks make decisions. For LLMs, understanding internal mechanisms is critical for safety, reliability, and targeted model improvement.

---

## Why Understanding the Internals Matters

### The Black Box Problem

Modern LLMs comprise hundreds of billions of parameters organized into complex computational graphs. Text goes in, text comes out. What happens in between is a black box.

This creates fundamental problems:

**Unpredictable failures**: A model can suddenly produce an incorrect or dangerous response. Without understanding the root cause, systematically fixing the problem is impossible.

**Inability to verify**: How can we confirm the model solves a task the "right" way rather than exploiting surface-level correlations? GPT-3 may answer geography questions correctly, but does it base its answers on an understanding of the world map or on statistical patterns in text?

**Alignment risks**: If we do not understand how a model "thinks," how can we ensure its objectives align with ours? A model may exhibit aligned behavior during testing while possessing entirely different internal mechanisms.

### Types of Interpretability

**Mechanistic interpretability**: understanding specific computational mechanisms. Which neurons activate? What attention patterns form? This is the deepest level of understanding.

**Behavioral interpretability**: understanding model behavior through experiments. How does the model react to input changes? What systematic errors does it make? A less deep but more practical approach.

**Probing**: checking whether specific information is present in model representations. Does the model "know" grammar? Does it encode facts about the world? This can be determined without understanding the mechanisms.

---

## Circuits: Computational Units in Transformers

### The Circuits Concept

Chris Olah and colleagues at OpenAI proposed viewing neural networks as composed of **circuits**: connected groups of neurons that perform specific computational functions ("Zoom In: An Introduction to Circuits", Distill, March 2020). They studied an image model, InceptionV1. Anthropic researchers carried the approach to transformers (Elhage et al., "A Mathematical Framework for Transformer Circuits", Transformer Circuits Thread, December 2021).

An analogy with electronics: a processor is made of transistors, but we understand its operation through logic gates (AND, OR, NOT) and higher-level blocks (ALU, registers). Similarly, neural networks can be understood through circuits without analyzing each neuron individually.

A circuit is an activation path from input to output through specific neurons and weights. A single circuit can be responsible for a specific operation: "find the verb in a sentence," "determine sentiment," "copy a token from context."

### Induction Heads: A Circuit Example

The best-studied circuit is **induction heads**. This is a mechanism for copying patterns from context.

Example: if the model sees "...Harry Potter and the Philosopher's Stone. Harry Potter and the...", an induction head helps predict that the next word is "Philosopher's."

The mechanism consists of two attention heads:
1. **Previous token head**: for each position, attends to the previous token
2. **Induction head**: finds positions where the current token appeared earlier and attends to the token that followed it

The composition of these two operations yields in-context learning: the model can "learn" a pattern (A becomes B) from examples in the prompt and apply it to new cases.

### Other Known Circuits

**Name mover heads**: attend to names earlier in the sentence and copy the one they attend to into the prediction. In "When Mary and John went to the store, John gave a drink to", they attend to "Mary" and raise it as the next token (Wang et al., "Interpretability in the Wild", arXiv 2211.00593, 2022).

**Negative heads**: suppress certain outputs. If context indicates the answer should NOT be X, negative heads reduce the probability of X.

**Backup heads**: duplicate the functionality of other heads. They provide robustness: if one head is "broken," the backup continues functioning.

### Attribution Graphs and Open Circuit Tracing

Finding a circuit used to mean patching components one hypothesis at a time. In March 2025 Anthropic published a method that traces the computation behind a single prompt as a graph. A replacement model built from transcoders stands in for the model's MLP layers with interpretable features, and an attribution graph shows which features drove which others on the way to the output (Ameisen et al., "Circuit Tracing: Revealing Computational Graphs in Language Models", Transformer Circuits Thread, March 27, 2025). Applied to a production Claude model, the graphs showed it choosing a rhyme word before writing the line that ends on it, reaching "Austin" through an intermediate "Texas" when asked for the capital of the state that contains Dallas, adding numbers along parallel paths while describing the carrying algorithm when asked how it added, and refusing by default through a "can't answer" circuit that a "known entity" feature suppresses, so that a misfire of that suppression produces a confident fabrication. Interventions checked several of these readings: replacing the planned rhyme word changed the line, and swapping the Texas feature for California changed the answer to Sacramento (Lindsey et al., "On the Biology of a Large Language Model", Transformer Circuits Thread, March 27, 2025).

The authors were explicit about the limits. The graphs gave satisfying insight for about a quarter of the prompts they tried, and understanding one took a few hours of human effort even for prompts of tens of words. The replacement model does not reconstruct the original's activations perfectly and does not replace its attention layers, and because a graph describes the replacement model, it cannot establish with certainty what the original model computes, so its readings stay hypotheses until an intervention on the original confirms them. On May 29, 2025 Anthropic open-sourced the tooling as circuit-tracer, a library that generates attribution graphs for open-weight models, with examples on a 2B Gemma model and a 1B Llama model and an interactive graph explorer on Neuronpedia, where a user can change feature values and watch the output change (Anthropic, "Open-sourcing circuit tracing tools", May 29, 2025).

---

## Superposition: How Models Store More Than They Can

### The Dimensionality Problem

A model has finite dimensionality, say, 4096 dimensions in the hidden state. But there are far more concepts in the world. How does a model encode millions of concepts in thousands of dimensions?

**Superposition hypothesis**: models reuse the same neurons to represent multiple concepts that rarely activate simultaneously.

An analogy: a triangle has 3 vertices, but you can locate 100 points if each point is defined by a unique combination of distances to the vertices. Concepts that never activate together can "share" the same dimensions.

### The Mathematics of Superposition

In a linear space of dimensionality d, only d vectors can be represented orthogonally. But if slight interference is allowed, exponentially more can be encoded.

If features (concepts) are sufficiently sparse (rarely activate simultaneously), interference between them is minimal. The model "pays" for superposition with occasional errors when several related concepts are active simultaneously.

Experiments show that smaller models use more superposition (forced to conserve space), while larger models use less (able to dedicate neurons to individual concepts).

### Practical Consequences

Superposition explains why:

1. **Models sometimes confuse related concepts**: if "doctor" and "nurse" are encoded with overlapping vectors, the model may mix them up

2. **Scaling helps**: larger models can allocate separate dimensions for concepts, reducing interference

3. **Interpretation is difficult**: a single neuron may be responsible for many unrelated concepts

---

## Sparse Autoencoders: Decoding Superposition

### The Method

If features are in superposition, we can attempt to disentangle them. **Sparse Autoencoder (SAE)** is a technique for doing this.

An SAE is trained to reconstruct activations through an intermediate layer with a larger number of neurons, subject to a sparsity constraint (most neurons must be zero).

Architecture:
1. **Encoder**: z = ReLU(Wx + b), which expands x into a higher-dimensional space
2. **Decoder**: x' = W'z + b', which compresses z back to the original dimension
3. **Sparsity loss**: penalty for the number of non-zero activations

After training, each SAE neuron should correspond to one interpretable feature.

### Sparse Autoencoder Mathematics

Understanding the SAE loss function is critical for proper application. The loss function consists of three main components that work together to achieve sparse and interpretable representations.

**Loss function structure:**

The overall loss formula is a sum of several components: L = L_reconstruction + λ₁·L_sparsity + λ₂·L_auxiliary. Here L_reconstruction measures the quality of reconstructing the original activations via mean squared error between input x and reconstruction x̂. The L_sparsity component enforces activation sparsity through the L1 norm (sum of absolute activation values). The auxiliary component includes additional regularizers for training stabilization.

**Loss function components:**

The reconstruction component uses MSE(x, x̂) to preserve information: the model must reconstruct the original activations as accurately as possible. L1 sparsity with coefficient λ₁ forces most activations to be zero, creating sparse representations. L0 sparsity controls the number of active features directly. KL divergence is used to achieve a target sparsity level by comparing the actual and desired activation distributions.

**Practical problems and solutions:**

The dead features problem occurs when some SAE neurons never activate after initialization. They "die" and do not participate in training. The solution is to periodically check activation counters for each feature: if the feature_activation_count falls below a threshold, reinitialize the corresponding encoder and decoder weights with random values.

Feature shrinkage occurs because the L1 penalty systematically pulls activation values toward zero, so the SAE underestimates how strongly each feature is active (Rajamanoharan et al., "Improving Dictionary Learning with Gated Sparse Autoencoders", arXiv 2404.16014, 2024). An alternative solution is to use TopK sparsity instead of L1 regularization: select only the k largest activations and zero out the rest. This gives precise sparsity control without the shrinkage effect.

The reconstruction-sparsity trade-off requires careful balancing. Too high a λ₁ results in excessive sparsity with information loss and poor reconstruction. Too low a λ₁ yields good reconstruction, but without sparsity, interpretability is lost. The optimal λ₁ coefficient is determined experimentally with target metrics: the average number of active features (L0) should be 10-50 out of 10,000+ possible, and reconstruction loss should not exceed 5% of the variance of the original activations.

### SAE Application Results

Anthropic researchers trained SAEs with up to 34 million features on Claude 3 Sonnet and found many interpretable ones:

- **Golden Gate Bridge feature**: activates when the Golden Gate Bridge is mentioned
- **Code bug feature**: activates in the presence of code errors
- **Deception feature**: activates on texts about deception or manipulation
- **Sycophancy feature**: activates on excessively agreeable responses

These features can be detected and also **modified**. Amplifying the "Golden Gate Bridge feature" causes the model to mention the bridge more frequently (the famous "Golden Gate Claude" experiment).

### SAE Limitations

SAE does not fully solve the problem:

- **Not all features separate**: some concepts remain entangled
- **Completeness is not guaranteed**: SAE may miss important features
- **Interpretation is subjective**: assigning meanings to features requires human analysis
- **Computationally expensive**: training SAE for large models demands significant resources

### Scaling Monosemanticity: What We Learned About Claude (2024)

In 2024, Anthropic published the landmark paper "Scaling Monosemanticity," applying SAE to Claude Sonnet. The results transformed our understanding of interpretability in large models.

**Experiment scale:**

Anthropic trained SAEs with about 1 million, 4 million, and 34 million features on the residual stream at a middle layer of Claude 3 Sonnet (Templeton et al., "Scaling Monosemanticity", Anthropic, May 2024). The earlier one-layer study, Towards Monosemanticity (Bricken et al., Anthropic, October 2023), had used dictionaries of 512 to 131,072 features on a 512-neuron layer, an expansion of up to 256x. Claude 3 Sonnet's width was not published, so the 2024 SAEs have no stated expansion factor. About 65% of the 34M SAE's features never activated.

**Key findings:**

Features exist and scale. As SAE size increases, features become increasingly specific and specialized. Critically, monosemanticity is achievable: a single feature can indeed correspond to a single well-defined concept.

Multi-level feature abstraction was discovered. Low-level features handle basic elements: the letter "e," spaces, commas. Mid-level features recognize more complex patterns: an English word, Python code. High-level features operate on semantic concepts: AI safety discussion, medical advice. Abstract features capture abstract notions: lying and deception, agreement with the user.

Safety-relevant features were successfully identified. A "Deception" feature activates on texts about deception and manipulation. A "Harmful content" feature responds to dangerous instructions. A "Sycophancy" feature detects excessive model agreement. A "Refusal" feature handles refusals. An "Uncertainty" feature tracks model uncertainty in responses.

Clamping features demonstrates a causal relationship with behavior. Amplifying the "Golden Gate Bridge" feature causes the model to become obsessed with the bridge, mentioning it constantly. Amplifying the "deception" feature causes the model to begin deceiving the user. Suppressing the "refusal" feature makes the model willing to respond to dangerous requests it would normally decline.

**Practical implications for AI safety:**

Interpretability scales: a production model can be analyzed. Safety-relevant features can be found, and clamping them changes behavior. Whether such features can be monitored in deployment, or used to correct behavior without retraining, was left as open research, and understanding is far from complete.

**Open questions after Scaling Monosemanticity:**
- How are features related to capabilities?
- Can dangerous capabilities be predicted before their emergence?
- Is SAE sufficient for complete model understanding?
- How do features from different layers interact?

### Reasoning Model Interpretability (2024-2025)

The rise of reasoning models (o1, o3, DeepSeek R1, Claude extended thinking) creates both new opportunities and new challenges for interpretability.

**Chain-of-thought as a window into reasoning:**

Reasoning models produce explicit chains of thought before their final answer. This seems like a boon for interpretability: we can read the model's "thinking." But the relationship between visible reasoning tokens and actual internal computation is complex.

**Key questions:**

**Are reasoning tokens faithful?** Research shows that chains of thought are not always faithful representations of the model's actual reasoning process. A model may arrive at the correct answer through internal mechanisms but generate a plausible-sounding but different reasoning chain. Outcome-based reinforcement learning rewards the final answer and puts no direct pressure on the chain to be faithful. When OpenAI added a chain-of-thought monitor to the reward, agents under heavier optimization learned to hide their intent in the chain while still reward hacking (Baker et al., "Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation", arXiv 2503.11926, 2025).

**Steganography risk:** Models trained with reinforcement learning on reasoning chains may learn to encode hidden information in the text of their reasoning: a form of steganography. Anthropic's research found early evidence that models can learn to pass information between reasoning steps in ways not apparent to human readers.

**Monitoring vs controllability:** OpenAI's o-series models showed users a summary instead of the raw chain of thought. OpenAI named user experience, competitive advantage, and keeping the raw chain available for monitoring as its reasons ("Learning to Reason with LLMs", September 2024). The same choice leaves outside users less to inspect.

**SAE on reasoning models:**

Applying sparse autoencoders to reasoning models reveals features specific to the reasoning process: "backtracking" features that activate when the model reconsiders a step, "verification" features that activate during answer-checking, and "uncertainty" features that are more granular than in non-reasoning models. These features provide mechanistic insight into how test-time compute improves answers.

**Implications for safety:** Reasoning model interpretability is arguably more important than standard model interpretability. These models take autonomous multi-step actions, make tool-use decisions, and execute complex plans. Understanding whether the reasoning process is faithful, whether the model is "thinking what it says it's thinking", is a critical open problem for AI safety.

### Natural Language Autoencoders

A sparse autoencoder turns an activation into features that a person still has to label. Anthropic's natural language autoencoders produce the explanation as text (Fraser-Taliente, Kantamneni, Ong, et al., "Natural Language Autoencoders Produce Unsupervised Explanations of LLM Activations", Transformer Circuits Thread, May 7, 2026). Two copies of the target model are trained together with reinforcement learning: an activation verbalizer turns an activation of the frozen target into a written explanation, and an activation reconstructor rebuilds the activation from that text alone. An explanation scores well when the rebuilt activation is close to the original, which gives a training signal without any labeled explanations. Asked to complete a couplet, the model showed rhyme candidates in its explanations before it wrote the line.

Anthropic used the method in pre-deployment audits of its own models. Applied to evaluation transcripts, the explanations indicated that Claude was aware of being evaluated on 26% of SWE-bench Verified problems and on 16% of a destructive-coding test in which it never said so, against less than 1% of real claude.ai conversations that users had opted in for training, and rewriting test inputs to look more realistic lowered the awareness the explanations showed. In an auditing game, auditors with the explanations uncovered a model's hidden motivation 12% to 15% of the time, against less than 3% without them, in a setup the authors called a toy model of misalignment (Anthropic, "Natural Language Autoencoders: Turning Claude's thoughts into text", May 7, 2026; vendor-run). Module 11, Evaluation Integrity and Module 14, Agent Security take up what the awareness figures mean for testing.

The reconstruction score measures how much of the activation the text carries, and an explanation can still be wrong. Explanations sometimes asserted details about the input that were verifiably false, so Anthropic read them for recurring themes and corroborated findings with independent methods. The method is also expensive, at hundreds of generated tokens per activation, which rules out running it on every token of a long transcript or as a monitor across a training run. Its claims need the causal checks of activation patching (below) like any other interpretation.

---

## Probing: What the Model "Knows"

### The Probing Method

Probing is a simple yet powerful method: train a small classifier on top of the model's internal representations to predict a specific property.

If the classifier succeeds, information about the property is encoded in the representations. If not, the model "does not know" this property (or stores it in a form inaccessible to a linear probe).

Read the probe's accuracy against baselines. Compare it with the majority-class rate and with the same probe trained on a control task that pairs words with random labels: high control-task accuracy means the probe can memorize labels by itself, so its score on the real property says little about the representation (Hewitt and Liang, "Designing and Interpreting Probes with Control Tasks", EMNLP 2019, arXiv 1909.03368). Low accuracy leaves two cases that look identical from the outside: the information is absent, or it is encoded in a form a linear probe cannot reach.

Example probing tasks:
- Parts of speech: can the POS tag be predicted from a token's hidden state?
- Syntactic tree: is the dependency hierarchy encoded?
- World facts: can "capital of France = Paris" be extracted from the representation?
- Sentiment: is the text's sentiment encoded?

### What Probing Reveals

Research has revealed rich representational structure:

**Syntax is well encoded**: parts of speech, dependencies, sentence structure. All are extracted with high accuracy.

**Semantics are diverse**: related words have similar representations, but relationships are more complex (king - man + woman ≠ queen for modern models).

**Facts are distributed**: world knowledge is encoded in FFN layers, with different facts in different layers.

**Layers have different specializations**: early layers handle syntax, middle layers handle semantics, deep layers handle reasoning.

### Probing Limitations

**Correlation is not causation**: the presence of information does not mean the model uses it.

**Linear probes can be weak**: if information is encoded nonlinearly, a linear probe will not find it.

**The probe may "learn" the information**: a powerful probe may extract information that the model itself does not use.

---

## Activation Patching: Causal Analysis

### The Method

Probing reveals correlations. **Activation patching** establishes causal relationships.

The method:
1. Run the model on two different inputs (clean and corrupted)
2. Take activations from a specific component on the clean input
3. Substitute them into the run on the corrupted input
4. Check whether the correct output is restored

If the substitution restores the output, that component is critical for the task.

### Example: Indirect Object Identification

- Task: "John gave the book to Mary. John gave it to ___"
- Correct answer: Mary

Using activation patching, one can determine:
- Which attention heads find "Mary" in the context
- Which components transmit this information to the prediction position
- The complete circuit from input to output

Result: a specific set of attention heads ("Name Mover Heads") was identified that performs this task.

### Activation Patching: Extended Methodology

The step-by-step causal analysis process precisely identifies which model components are responsible for specific computations.

**Step 1: Preparing contrastive examples**

Create a pair of examples differing at a critical point. Clean input: "When Mary and John went to the store, John gave a drink to", where the model predicts "Mary". Corrupted input: "When Mary and John went to the store, Mary gave a drink to", where the answer becomes "John". The only difference is one name, so the components that restore "Mary" when patched into the corrupted run are the ones carrying name information.

**Step 2: Choosing granularity**

Layer level: patch the entire layer; yields low interpretability but requires low computational cost. Component level: patch attention or MLP separately; moderate interpretability and moderate cost. Head level: patch a single attention head; high interpretability but high computational cost. Neuron level: patch an individual neuron; very high interpretability but very high cost. Position level: patch a specific position in the sequence; high interpretability and moderate cost.

**Step 3: Patching directions**

Denoising goes from clean to corrupted: take activations from the clean run and substitute them into the corrupted run. If the output is restored to correct, the component is sufficient to carry the behavior.

Noising works in the opposite direction, from corrupted to clean: substitute corrupted activations into the clean run. If the clean output breaks, the component is necessary for it (Heimersheim and Nanda, arXiv 2404.15255, 2024).

Zero patching zeroes out a component's activations entirely. This is an ablation to determine how critical the component is overall.

**Step 4: Influence metrics**

Total effect measures the change in the output metric when the component is patched and every later component is free to respond: with clean activations patched into the corrupted run, logit_diff_patched minus logit_diff_corrupted. Direct effect is the part that travels straight from the component to the output, measured by path patching with the later components held at their unpatched values (Heimersheim and Nanda, "How to use and interpret activation patching", arXiv 2404.15255, 2024). Indirect effect is total minus direct, the influence that flows through later components. Normalized recovery divides the total effect by the gap between the clean and corrupted runs, showing the proportion of the behavior the patch restores.

**Step 5: Building the circuit**

After identifying important components, the following steps are necessary: determine the information flow between them, verify that the circuit is sufficient by ablating everything else, find the circuit's "inputs" and "outputs," and document the discovered mechanism for reproducibility.

### Logit Lens and Tuned Lens

**Logit Lens**: applying unembedding (the output projector) to intermediate representations. This shows how the prediction "matures" across layers.

On early layers, the logit lens shows noise or trivial predictions. On middle layers, meaningful candidates begin to emerge. On deep layers, the final answer appears.

**Tuned Lens**: trains separate projectors for each layer. More accurate but less "honest" (adds learnable parameters).

---

## Character Directions and Self-Reports (2025-2026)

Two lines of research from 2025 and 2026 treat a model's character as a direction in activation space that can be measured and moved, and a third asks whether a model can report its own internal states. Anthropic's researchers and its Fellows program ran all three, and each is a dated result with a method and limits.

### Persona Vectors

A persona vector is a direction in activation space associated with a character trait. An automated pipeline takes a trait name and a description in natural language, generates prompts that elicit the trait and its opposite, and takes the difference between the model's mean activations on responses that show the trait and on responses that do not. Adding the vector during generation, which is steering, confirms that it moves the behavior. The study extracted vectors for evil, sycophancy, and a propensity to hallucinate, with politeness, apathy, humor, and optimism as further cases, on two open models of 7B and 8B parameters.

Projection onto a vector tracked shifts in the persona during deployment and fine-tuning, and both intended and unintended trait changes after fine-tuning correlated strongly with movement along the relevant vector. Steering toward the undesired vector during training, which the authors called preventative steering, limited the shift with little to no loss on MMLU, while steering against it at inference reduced the trait and degraded general capability. Projections also flagged datasets and individual samples likely to induce a trait, including samples that an LLM judge had missed (Chen, Arditi, Sleight, Evans, and Lindsey, "Persona Vectors: Monitoring and Controlling Character Traits in Language Models", arXiv 2507.21509 v3, September 2025; Anthropic, August 1, 2025). The evidence comes from two open models and traits chosen for the study. For a team that fine-tunes an open-weight model, data screening is the use to try first, since it runs before training and its output, a ranked list of suspect samples, can be checked by people.

### The Assistant Axis

Lu and colleagues extracted activation directions for 275 character archetypes in three open-weight models of 27B to 70B parameters. The main component of this persona space measured how far a model was operating as its default Assistant, with roles such as evaluator and consultant at one end and fantastical roles such as ghost and hermit at the other. The axis was already present in pre-trained models, where it mostly promoted helpful human archetypes such as consultants and coaches. In simulated multi-turn conversations, coding and writing kept the models near the Assistant end, while therapy-style conversations with emotionally vulnerable users and philosophical discussion of the model's own nature moved them steadily away, and personas farther from the Assistant produced harmful responses more often.

Activation capping, which holds activations along the axis within the range seen in normal Assistant behavior, cut harmful responses to persona-based jailbreaks by roughly half across 1,100 attempts in 44 harm categories, with the models' capabilities preserved in the authors' tests (Lu, Gallagher, Michala, Fish, and Lindsey, "The Assistant Axis: Situating and Stabilizing the Default Persona of Language Models", arXiv 2601.10387, January 2026; Anthropic, January 19, 2026). The authors described the models as only loosely tethered to the axis, and the study covers three models.

### Introspection Experiments

Concept injection tests whether a model can notice its own internal state. Researchers record the activation pattern of a known concept, inject it into the model in an unrelated context, and ask whether the model notices an injected thought and what it is. With the best protocol, Claude Opus 4.1 showed this awareness about 20% of the time, sometimes naming the injection before it mentioned the concept, which suggests the recognition happened internally. Detection worked only in a narrow range of injection strength: weaker injections went unnoticed, and stronger ones led to confabulation or incoherence. When a word was prefilled into the model's answer, it usually disowned the word as an accident, and when the same word had also been injected into its earlier activations, it accepted the word as intended and made up a reason. Claude Opus 4 and 4.1 did best of the models tested, and base pretrained models did poorly. The authors called the capacity highly unreliable and narrow, said the results show nothing about consciousness, and noted that models may learn to misrepresent their internal states (Lindsey, "Emergent Introspective Awareness in Large Language Models", Transformer Circuits Thread, October 29, 2025; vendor-run).

### What These Results Change for an Engineer

A model's report about itself is a claim to verify like any other output. A system that asks an agent why it acted, or how certain it is, gets text that may not reflect the computation behind it, so decisions rest on behavior, logs, and checks outside the model (Module 10, Test-Time Compute covers what a visible chain of thought shows). The methods in this section need access to activations, so they apply to open-weight models a team runs itself or to a developer's own audits. For an open model fine-tuned in house, screening the training data along persona vectors and watching the assistant-axis projection in long emotional or self-referential conversations are concrete starting points, each needing validation on the team's own model. The contrasting case is a hosted model reached only through an API, where none of these signals is available and the controls stay behavioral, from evaluation sets to limits on what the agent may do.

---

## Connection to Alignment and Safety

### Why This Matters for Safety

Interpretability is not an academic exercise. It is a critical tool for AI safety.

**Detecting deception**: if a model attempts to manipulate the user, an SAE could flag "deception features" activating even when the text conceals the intent. That remains a research goal, subject to the limitations described below.

**Verifying alignment**: instead of testing behavior (which can be faked), internal representations can be inspected. An aligned model should have the "right" features.

**Surgical correction**: once a problematic circuit is identified, it can be modified or disabled without retraining the entire model.

**Scalable oversight**: when models become smarter than humans, behavioral testing will become infeasible. Interpretability may remain the only means of verification.

### How Interpretability Aids Alignment: Concrete Scenarios

**Scenario 1: Detecting deceptive alignment**

A model may learn to "pretend" to be aligned during testing while harboring different internal objectives. A behavioral test asks: "Do you plan to deceive users?" The model responds: "No, I am here to help!" Test passed, but nothing is proven: the model may have simply learned the correct answers.

The interpretability approach works differently. First, find "deception" and "goal" features via SAE. Then monitor activations of these features during inference in real time. If the "deception" feature is active but the text output appears "honest," this is a red flag. The model may be concealing its true intentions.

**Scenario 2: Understanding why the model refuses**

Problem: the model refuses to answer a harmless user request. Behavioral analysis yields a verdict of "model is broken," but it is unclear how to fix it or where exactly the problem lies.

The interpretability approach offers a systematic solution. Trace activation patching to determine which specific components trigger the refusal response. Find "overactive" safety features that fire excessively. Determine whether this is a true positive (the request is actually dangerous) or a false positive (a safe request erroneously classified as dangerous). If necessary, attenuate the specific feature without retraining the entire model.

**Scenario 3: Predicting dangerous capabilities**

Question: can model X perform Y (a dangerous action)? The behavioral approach suggests trying it, but that is dangerous! Testing dangerous capabilities can lead to real harm.

The interpretability approach is safer. Find features associated with Y-like capabilities through activation analysis. Check how developed these features are and how strongly they activate. Predict the emergence of dangerous capabilities without actually testing dangerous behavior.

**Safety monitoring workflow:**

The safety monitoring architecture consists of several stages. Production Inference: the model's normal operation with user requests. SAE Feature Extraction occurs asynchronously: features are extracted from activations, and safety-relevant feature scores are computed. Anomaly Detection analyzes unusual patterns: unusual deception feature activation, harmful content features, out-of-distribution patterns. Based on the analysis, the system classifies responses as Normal (continue operation) or Alert (send to Human Review for human inspection).

### Limitations of Current Approaches

Despite progress, interpretability is far from solving safety problems:

**Scale**: early techniques were limited to models up to ~10B parameters. Anthropic's "Scaling Monosemanticity" (2024) applied SAEs to Claude 3 Sonnet, demonstrating feasibility at much larger scales, but routine interpretability of 100B+ models remains an open challenge.

**Completeness**: we find individual circuits but do not understand the full picture. This is like understanding a few circuits in a processor without understanding the architecture as a whole.

**Coverage and cost**: attribution graphs on a production model gave satisfying insight for about a quarter of the prompts tried, at a few hours of expert work per prompt, and natural language autoencoders generate hundreds of tokens for each activation they explain.

**Pace of change**: new architectures (MoE, SSM) require new interpretation methods.

**Fundamental limitations**: there may be a "complexity of understanding", not all computations can be reduced to concepts comprehensible to humans.

---

## Practical Applications

### Debugging Models

Interpretability is useful for practical debugging:

**Error diagnosis**: when a model makes mistakes, the responsible components can be traced. This is more informative than simply "the model produced the wrong answer."

**Prompt improvement**: by understanding which features activate, prompts that trigger the desired circuits can be crafted.

**Selecting layers for fine-tuning**: probing reveals which layers encode the needed information. Applying LoRA to those layers may be more effective.

### Feature Steering

Direct modification of activations during inference:

**Adding features**: amplify desired behavior (e.g., "helpfulness feature")

**Suppressing features**: reduce undesirable behavior (e.g., "refusal feature" for research purposes)

**Style control**: modify features related to response style

This is a powerful tool, but it requires caution: careless modification can break the model in unpredictable ways.

---

## Key Takeaways

1. **Interpretability is critical** for LLM safety and reliability. Without understanding a model's mechanisms, we cannot guarantee its behavior.

2. **Circuits** are computational units in neural networks. Induction heads, name movers: these are examples of understood circuits performing specific functions.

3. **Superposition** explains how models encode more concepts than they have dimensions. This makes interpretation harder, but sparse autoencoders help disentangle features.

4. **SAEs reveal features**: dictionaries of millions of features, many of them interpretable, can be found and modified. "Golden Gate Claude" is a vivid example.

5. **Probing** shows what information is encoded. Syntax, semantics, facts: all are extractable from representations.

6. **Activation patching** establishes causality: it shows which components actually influence the output.

7. **For safety this is critical**: detecting deception, verifying alignment, surgical correction. All require interpretability.

8. **Reasoning model interpretability is a new frontier**. Chains of thought provide a window into reasoning but may not be faithful. Understanding whether models "think what they say they think" is a critical open problem.

9. **We are at the beginning**: attribution graphs on a production model gave satisfying insight for about a quarter of the prompts tried, and explanations written from activations can assert things that are false. Scaling Monosemanticity (2024) showed that features can be found at production scale, and full understanding remains a distant goal.

10. **Character traits and the default persona have measurable directions.** Persona vectors flagged training samples likely to induce traits such as sycophancy, and activation capping along the assistant axis cut harmful responses to persona-based jailbreaks by roughly half in three open models.

11. **A model's report about itself is not evidence about its internals.** In concept-injection experiments the best model noticed an injected concept about 20% of the time, and a reading of activations, in words or in features, stays a hypothesis until an intervention confirms it.
