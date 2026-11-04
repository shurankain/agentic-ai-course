# A behavioral signal is a hypothesis about quality

**Decision.** Whether a signal inferred from user behavior can train, route, rank, or evaluate a system: a click, a thumbs rating, a follow-up turn, an accepted suggestion, a closed ticket, or the user moving on.

**Inputs needed.** What the signal should mean and what else produces it, which outcomes exist only for the route the system chose, and an independent check for a sample: an explicit judgment, a revert within a fixed window, a reopened ticket.

**Options.** Use the signal as a label after an audit. Use it only for monitoring, beside an independent counter-metric. Collect explicit labels on a sample. Route a small share of traffic at random, with the choice probabilities logged, to compare routes.

**Starting experiment.** Audit a random sample of positive and negative signals against explicit judgments or delayed outcomes, by task type, before any training run uses the signal.

**Evidence that justifies more machinery.** A reward model or router trained on the signal earns its place when the audit shows enough agreement for the decision and a labeled holdout confirms that gains on the proxy carry over.

**Failure modes.** Optimizing approval moves a model toward what users like on sight, sycophancy included. Abandonment is read as failure when the answer was already on the screen. A router's calibration against its own proxy is read as quality. Missing feedback counts as a positive.

**Required checks.** Agreement between the signal and the audit, by task type, rechecked after any model or interface change. A labeled holdout that the system did not optimize. A counter-metric beside every approval signal. Each label records the signal it rests on.

**Where the advice changes.** When an independent outcome is observed directly, such as a test suite that passed or a refund that was paid, the label needs a lighter audit, as long as the check measures the requirement.

**Activation.** Load it for training a router on "the user moved on", building a reward model from thumbs ratings, or ranking by clicks. The contrasting case is a label from an acceptance test. Leave it unloaded for a deterministic transformation such as converting date formats.

**Sources.** [Module 11, Data Validity and Uncertainty: Behavioral Signals as Proxies for Quality](../../11_Evaluation_Testing/07_Data_Validity_and_Uncertainty.md#behavioral-signals-as-proxies-for-quality). [Module 03, Resource Optimization: Reading These Numbers Honestly](../../03_AI_Agents_Core/10_Resource_Optimization.md#reading-these-numbers-honestly). Claims `good-abandonment-search`, `thumbs-feedback-selection-bias`, `gpt4o-sycophancy-rollback`, `mined-feedback-content-training`, `cursor-router-next-action-calibration`, `replay-evaluation-random-logging`.
