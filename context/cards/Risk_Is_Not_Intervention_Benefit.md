# Risk is not intervention benefit

**Decision.** Whom to contact, which offer or treatment to give, or how to improve an outcome, when a risk prediction exists or is proposed.

**Inputs needed.** The action and who can receive it, the outcome and its horizon, how past actions were assigned (at random, by rule, or by judgment), the budget, and whether outcomes exist for cases that received no action.

**Options.** Target by predicted risk. Estimate the effect of the action from a randomized experiment. Estimate it from observational data under stated identification assumptions. Without an estimable effect, run the experiment first.

**Starting experiment.** Randomize the action among eligible cases, or keep a random holdout that receives nothing, and compare outcomes between treated and untreated cases within bands of predicted risk. That shows where the action changes the outcome, which a risk score cannot.

**Evidence that justifies more machinery.** An uplift or heterogeneous-effect model earns its place when the experiment shows effects that differ between segments and the budget cannot cover every case that benefits.

**Failure modes.** The budget goes to cases that would have stayed anyway and to cases that leave whatever they are offered. An association between a feature and the outcome is read as the feature's effect. A deployed score changes the outcomes it learns from, and outcomes exist only for cases an earlier decision selected.

**Required checks.** The estimand is written down: which action, which outcome, which population. The assignment of past actions is known. A holdout exists that the model does not act on. Every effect estimate names its identification assumptions, and "not identifiable from these data" is an acceptable answer.

**Where the advice changes.** When the request is only a forecast, such as next month's support workload for staffing, the forecast is the deliverable and needs no effect estimate.

**Activation.** Load it for "which customers should get the retention offer", "who should receive the reminder call", or "how do we reduce avoidable churn". The contrasting case is a forecast that feeds capacity planning. Leave it unloaded for a data-format repair or a schema migration.

**Sources.** [Module 03, Problem Framing and Baselines: Worked Case](../../03_AI_Agents_Core/00_Problem_Framing_and_Baselines.md#worked-case-help-us-reduce-avoidable-customer-churn) and [Causal Questions](../../03_AI_Agents_Core/00_Problem_Framing_and_Baselines.md#causal-questions-identification-before-estimation). Claims `causal-inference-on-real-studies`, `causal-inference-from-correlation`, `performative-prediction-stability`, `selective-labels-contraction`.
