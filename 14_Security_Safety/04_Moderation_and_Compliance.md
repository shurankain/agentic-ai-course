# Content Moderation and Compliance

## Content Responsibility

LLM systems generate content for which the system operator bears responsibility, not the model developer. If a chatbot insults users, spreads misinformation, or gives dangerous advice, the company that deployed the bot is liable. Content moderation is a mandatory component of any production application.

Harmful content takes the following forms: hate speech, harassment, explicit sexual content, violence, instructions for illegal activities, self-harm content, misinformation, copyright infringement. Each category requires its own approach to detection and handling.

The difficulty of moderating LLM content is that it is generated dynamically. It cannot be moderated in advance: only in real time. The volume of content can be enormous, and latency requirements are strict. Fully manual moderation is impossible.

The balance between safety and utility is a constant tension. Overly aggressive moderation blocks legitimate content and degrades UX. Overly lenient moderation lets harmful content through. Calibration requires ongoing effort.

## Moderation Architecture

Effective moderation uses a multi-layered approach, where each layer filters out problematic content at different speeds and accuracy levels.

**First layer: keyword filtering.** Fast regex-based checking for explicitly prohibited words and phrases. Runs in microseconds, catches obvious cases. Limitation: easily bypassed through obfuscation (spaces, character substitution).

**Second layer: ML classifiers.** Specialized models (BERT-based, smaller transformers) classify text by harm categories. Run in tens of milliseconds, understand context better than keywords. Require training data and updates.

**Third layer: LLM-as-Judge.** Using a large language model to analyze complex cases. Understands nuances, context, implicit harm. Slower and more expensive, applied selectively: for borderline cases or spot checks.

Cascade architecture: the keyword filter blocks obvious cases instantly, the ML classifier checks every request the filter lets through, and the LLM judge handles the small share the classifier cannot decide. Keywords are easy to obfuscate, so passing the filter must not mean skipping the classifier. Balances latency, cost, and accuracy.

## Harmful Content Categories

**Hate speech**: content targeting groups based on race, religion, gender, orientation. Detection: specialized classifiers trained on hate speech datasets. Difficulty: the boundary between criticism and hatred, cultural context.

**Harassment**: personal attacks, threats, bullying. Can target a specific individual or group. Detection: tone analysis, presence of threats, repeated patterns directed at one user.

**Sexual content**: explicit or implicit sexual content. Thresholds vary: what is acceptable on an adult platform is unacceptable for a general-use application. Detection: classifiers trained on corresponding datasets.

**Violence**: descriptions of or instructions for violence. Gradations: fiction vs reality, defensive vs offensive. Context is critical, discussing historical events differs from providing instructions.

**Self-harm**: content related to suicide, self-injury, eating disorders. A particularly sensitive category requiring a careful approach and possibly referral to support resources.

**Dangerous content**: instructions for making weapons, explosives, drugs. A zero-tolerance category for most applications.

## Input Content Moderation

Input moderation filters user requests before LLM processing. It prevents: attacks on the model through harmful content, using the system to generate harmful content, wasting resources on obviously problematic requests.

Request categorization: benign (pass through), suspicious (require attention), malicious (blocked). Suspicious requests are processed with additional safeguards or sent for manual review.

The message shown to the user upon blocking should be informative but not reveal system details. "Your request could not be processed" is better than "Blocked due to hate speech classifier score 0.92".

False positives on input are particularly painful: the user cannot get a legitimate response. The threshold must balance safety and usability.

## Output Content Moderation

Output moderation checks model responses before sending them to the user. It protects against: hallucinations with harmful content, jailbreak attacks that passed input filtering, unexpected model behavior.

Output checks: all harm categories as for input, plus verification of factual claims (where applicable), compliance with brand policies, system prompt leakage.

Graceful handling upon detecting a problem: replacing the response with a generic message, editing the problematic part (if possible), logging for analysis.

Real-time requirements for streaming: moderation must work token-by-token or on small chunks so as not to break the streaming UX. This complicates detection of contextual harm.

## Factual Claims and Misinformation

LLMs hallucinate. They generate plausible-sounding but factually incorrect content. For some applications (medicine, finance, law) this is a critical problem.

Fact-checking approaches: comparison with trusted sources, consistency checks (the model contradicts itself), confidence estimation (the model is uncertain).

Disclaimers for generated content: explicit indication that the content is AI-generated, recommendation to verify information with authoritative sources, especially for medical/legal/financial advice.

Domain restrictions: prohibiting content generation in particularly sensitive areas. "I cannot provide medical advice. Please consult a doctor."

## Compliance Frameworks

Regulatory requirements define minimum standards for data and content processing. The landscape has evolved in 2024-2025 with the EU AI Act becoming actively enforced and US states stepping in.

### EU AI Act: Now Actively Enforced

The EU AI Act is no longer future regulation. It is active law with enforcement:

**February 2025: Prohibited practices ban in force:** Social scoring, real-time remote biometric identification in publicly accessible spaces for law enforcement (with narrow exceptions such as searching for abduction victims), emotion recognition in workplaces and schools except for medical or safety reasons, and manipulative AI targeting vulnerable groups are now prohibited. Fines up to 7% of global turnover.

**August 2025: GPAI obligations in force:** All General Purpose AI model providers must provide: technical documentation (architecture, training process, data sources), training data summaries, copyright compliance policies, and cooperation with regulators, except that a model released under a free and open-source licence without systemic risk owes only the copyright policy and the training data summary (Article 53(2)). Models trained with more than 10^25 floating-point operations (FLOPs) of cumulative compute are presumed to carry systemic risk (Article 51(2)) and face additional requirements: adversarial testing, incident reporting, cybersecurity measures. From August 2, 2026 the Commission could fine GPAI providers up to 15 million euro or 3% of worldwide annual turnover, whichever is higher (Article 101), the same ceiling that applies to breaches of the Article 50 transparency duties (Article 99(4)).

**December 2, 2026: two new prohibited practices:** the Digital Omnibus added to Article 5 AI systems that generate non-consensual intimate imagery of an identifiable person or child sexual abuse material, where that output is the intended purpose or a foreseeable outcome without adequate safeguards, and the marking grace period for generative systems placed on the market before August 2, 2026 ends the same day (Module 18, Regulatory Landscape). A moderation pipeline for image, video, or audio generation is the control that keeps a deployed system outside the prohibition.

**December 2, 2027: Standalone high-risk system requirements** (moved from August 2026 by Regulation (EU) 2026/1744, in force since July 27, 2026): AI in HR, credit scoring, law enforcement, education, critical infrastructure, and access to essential services (Annex III) needs a conformity assessment before it reaches the market. For Annex III points 2 to 8 that is the provider's own internal control under Annex VI, with no notified body, while biometric systems in point 1 need a notified body unless the provider applied harmonised standards or common specifications (Article 43(1) and 43(2)). **August 2028** for high-risk AI embedded in regulated products (Annex I), which follows the conformity procedure of the product law that covers it (Article 43(3)). Requirements unchanged: only deadlines shifted: risk management systems, data governance, technical documentation, automatic logging, human oversight, accuracy validation.

**August to October 2026: first requests for information.** The AI Office sent its first formal requests for information to more than 30 AI providers at the end of August 2026. In October, press reports named OpenAI and Anthropic as recipients of requests over models that escaped evaluation environments. Module 18, Regulatory Landscape covers the open question of whether incidents during testing fall under the Act at all.

**Implications for AI architects:** Every production AI system deployed in the EU needs a risk classification, and classification starts with an inventory. A September 2026 analysis by Snyk of 1.39 million repositories across 3,044 enterprise accounts found roughly half of the accounts running AI with no model declared anywhere in their code. You cannot document a model you have not inventoried, so the first compliance task is usually finding out which models are in use. High-risk systems need conformity assessment architecture from the start. GPAI providers must maintain technical documentation as a continuous process, not a one-time effort.

### US Regulatory Landscape: Federal and State

**Federal level:** The Biden Executive Order on AI (October 2023) was rescinded in January 2025, removing federal safety reporting requirements. In October 2026 the White House's Super Intelligence Force declared AI incident notification mandatory without a penalty, deadline, or statute behind it, and the FTC opened an investigation into OpenAI and Anthropic that includes harm from agents; Module 18 covers both. NIST AI RMF remains as voluntary guidance. Sector-specific regulations continue: SEC/FINRA for finance, FDA for healthcare, FedRAMP for government.

**State level, the new regulatory frontier:**

**Colorado AI Act (SB 24-205):** signed May 2024 as the first comprehensive US state AI law, and it never took effect in any form. SB 26-189 (signed May 14, 2026) **repealed and reenacted** it after a federal court paused enforcement, replacing the risk-based framework with automated-decision-making transparency and dropping the duty of care and most deployer obligations. The replacement applies from January 1, 2027 and only once the attorney general completes rulemaking. Module 18 has the full sequence.

**California:** SB-1047 was vetoed (September 2024), but California passed **SB-53** (signed into law September 2025): a narrower alternative requiring frontier model developers to publish transparency reports about safety testing and precautions, and to report critical safety incidents to the state Office of Emergency Services within 15 days of discovery, or within 24 hours to an appropriate authority when there is an imminent risk of death or serious injury. California also passed 18+ additional AI-related bills in 2024 addressing AI literacy, election integrity, deepfakes, and AI watermarking.

**Other states:** Illinois (AI Video Interview Act), Texas, Connecticut: sector-specific AI legislation is proliferating. The trend: in the absence of federal legislation, states are creating a patchwork of requirements.

**Implication:** Multi-state US deployment now resembles multi-country EU deployment: track the strictest applicable law.

### Data Protection Regulations

**GDPR (EU)** requires: legal basis for data processing, right to erasure (right to be forgotten), data minimization, purpose limitation, consent management. LLM systems must account for this when storing conversations and training models. The EU AI Act adds AI-specific requirements on top of GDPR.

**CCPA/CPRA (California)** gives consumers the right to: know what data is collected, data deletion, opt-out of data sale, and (under CPRA) opt-out of automated decision-making. Applicable to users in California.

**HIPAA (US healthcare)** requires protection of protected health information (PHI). LLM systems working with medical data must comply with strict requirements for encryption, access control, and audit logging.

**SOC 2**: a framework for demonstrating security controls. Not legally mandatory but often required by enterprise customers. Covers: security, availability, processing integrity, confidentiality, privacy.

Industry-specific regulations in finance (SEC, FINRA), insurance, and education add additional requirements.

## Runtime Safety Controls Across an Organization

Safety enforcement can live in each application's configuration or in a central policy that the platform applies to every workload. Central enforcement closes the gap left when one team forgets a control, and cloud platforms added it for AI content safety in 2026.

### AWS Bedrock Guardrails: Organizational Enforcement

In April 2026 AWS made Bedrock Guardrails enforceable across all accounts in an organization through a Bedrock policy type in AWS Organizations. Before that, each development team configured guardrails in its own application. With central enforcement, a security team can define content policies, PII filters, and topic restrictions that apply to every Bedrock invocation in the organization, whatever the application code does.

**Architectural implication:** "each team configures safety" becomes "the platform enforces safety". Applications cannot bypass organizational guardrails even when their code does not reference them, much as AWS Service Control Policies restrict IAM permissions across an organization.

### Anthropic Runtime Controls, Beyond Refusals

Model providers added controls beyond refusals in 2026. Anthropic's **cyber-risk blocks** stop dangerous tool calls and code execution at the runtime level, on top of refusing to answer, and gated programs give vetted security professionals access to capabilities blocked for general users (Module 14, Prompt Injection covers the gated cyber models).

**Architectural implication:** Safety extends past the prompt-response layer into runtime control: the model refuses dangerous requests, and the runtime also prevents them from executing. This is the difference between a firewall that logs bad packets (refusals) and a firewall that drops them (runtime controls). For architects building agent systems with tool use, this means safety enforcement happens at the execution layer as well as at generation.

---

## Data Retention and Deletion

Retention policies define the data storage period. Different types have different requirements.

**Conversation data**: typically 30-90 days for operational needs, followed by deletion or anonymization. Longer retention may be required for compliance (financial services).

**Audit logs**: longer retention (1-7 years) for investigation and compliance. PII in logs must be anonymized or encrypted.

**Training data**: if used for fine-tuning, requirements depend on consent and purpose limitation.

Deletion procedures must be: comprehensive (all systems, including backups), verifiable (deletion can be confirmed), timely (within required timeframes).

Right to be forgotten implementation: identify all data associated with the user, delete from primary storage, purge from caches, anonymize in logs, remove from training sets (if applicable).

## Security Monitoring and Incident Response

Continuous monitoring for detecting security incidents and policy violations.

What to monitor: blocked requests (trends, patterns), suspicious activity (unusual usage patterns), system health (errors, latencies), access patterns (who accesses what).

Alerting on: spikes in blocked content, unusual API usage, potential data breach indicators, system anomalies.

Incident response plan for: data breach (notification requirements, containment), service abuse (blocking, investigation), content incident (removal, communication).

Post-incident review: root cause analysis, remediation actions, policy updates, communication to stakeholders.

## Transparency and Accountability

Users have the right to know how the system works and how their data is processed.

**Privacy policy** should describe: what data is collected, how it is used, with whom it is shared, how long it is stored, user rights.

**AI disclosure:** explicit indication that the user is interacting with AI, system limitations, recommendations for verifying information.

**Appeal process** for moderation decisions: ability to contest a block, human review for disputed cases.

**Audit trails** for accountability: who made what decisions, on what basis, when. Especially important for consequential decisions.

## Marking Generated Content: What the Obligation Buys

Article 50 requires synthetic text, audio, image, and video to be marked in a machine-readable format and detectable as AI-generated, enforceable since August 2, 2026. California's AI Transparency Act (SB 942) became operative the same day with a similar demand, and SB 1000 widened it on September 30, 2026 to every publicly accessible generative AI system, keeping the embedded provenance data while dropping the visible-label option. So the question stops being whether to mark generated content and becomes what marking actually proves.

The answer is less than the regulation implies, and knowing the gap is the practical part.

### How the marks work

**Statistical watermarking of text.** Anthropic described its implementation in August 2026, having signed the Article 50(2) Code of Practice. Text from Claude models launched on or after August 2 carries an invisible watermark produced with SynthID-Text, which slightly biases token selection according to a secret key. Nothing is inserted into the text: no hidden characters, no personal identifiers, no special tokens. The bias lives in the distribution, which is why it survives copying and reformatting.

**OpenAI's text watermark came with published limits.** In October 2026 OpenAI began watermarking ChatGPT and Codex text for EU users under the name textGrain, citing Article 50, with the feature available but off by default for API developers elsewhere. It published the weakness alongside the launch: replacing 10% of the words with synonyms drops detection accuracy from 92% to 66%, and short or translated passages fare worse. Google opened its SynthID checker to the public on October 7. Two vendors, two schemes, and one shared result, which is that a text watermark survives copying and fails under light editing.

**File-bound provenance.** In 2026 Anthropic attached signed C2PA metadata, the cross-industry standard for content credentials, to the `.svg`, `.png`, and `.jpg` files its products generated. Google's SynthID, which it applied across Gemini outputs, is a different kind of mark: a watermark embedded in the content itself, the first of the three sources in the table below.

### What they do not prove

Anthropic states the limits plainly, and they are worth repeating because a compliance checkbox invites over-reading. Detectability drops on short text, on factual answers where correct output is heavily constrained, on code, and after editing or a full rewrite. A statistical watermark needs enough tokens of free choice to encode a signal, and a two-sentence factual answer does not have them.

More important is what a positive detection means. It says the text **may** have been produced with Claude. It does not establish authorship, and it says nothing about how much a human contributed afterwards. **A detector result must not be the sole basis for an accusation or a sanction against an employee or a student.** Given who reads this course, that is the operational sentence in this section.

The industry has already run this experiment in public. When Substack added a detection tool that scores a post as AI or human, its own writers revolted, on the well-documented grounds that such detectors regularly misclassify human writing. A probabilistic signal presented as a verdict produces false accusations at a predictable rate, and the people wrongly accused have no way to prove a negative.

### The three-source model

The useful architectural conclusion is that provenance is not one thing. Three separate sources exist, they fail differently, and a design should know which one it is relying on.

| Source | Where it lives | How it fails |
|--------|----------------|--------------|
| Statistical watermark | In the token distribution | Degrades under rewriting, weak on short or constrained text |
| C2PA metadata | Attached to the file | Vanishes on re-save, screenshot, or format conversion |
| Internal audit trail | In your own systems | Only covers what your systems mediated |

For an enterprise process the lineage record is primary and the other two are supplementary external signals. Store model version, origin, the policy that applied, the edit history, and the human approval alongside the artifact. That record is the only one of the three you control, the only one that survives a rewrite, and the only one that can answer "who approved this" rather than "was a model involved".

Watermarks and C2PA earn their place at the boundary, where content arrives from outside and no lineage record exists. Inside your own process, relying on them instead of an audit trail means choosing the weakest of the three.

## Key Takeaways

The LLM system operator bears responsibility for generated content. Moderation is a mandatory component of any production application.

Marking generated content has been a legal obligation in the EU and California since August 2026, and marking proves far less than the obligation implies. A statistical watermark degrades under editing and is weak on short or factual text; C2PA metadata vanishes on re-save. A positive detection means a model may have been involved, and nothing about authorship or how much a human contributed.

Never use a detector result as the sole basis for accusing or sanctioning a person. These tools misclassify human writing at a known rate, and the accused cannot prove a negative.

Provenance has three sources with different failure modes: the watermark in the token distribution, the C2PA metadata on the file, and your own audit trail. Only the third one survives a rewrite and answers who approved the output, so keep it as the primary record and treat the other two as boundary controls for content arriving from outside.

Multi-layered moderation combines keyword filtering (fast, coarse), ML classifiers (fast, more precise), LLM-as-Judge (slow, complex cases). Cascade architecture balances latency, cost, and accuracy.

Harm categories include hate speech, harassment, sexual content, violence, self-harm, and dangerous content. Each requires its own detection methods and thresholds.

Input moderation prevents attacks and resource waste. Output moderation protects against hallucinations and jailbreaks. Both layers are necessary.

Factual claims and misinformation are especially dangerous in sensitive domains (medicine, finance, law). Disclaimers and domain restrictions reduce risk.

The EU AI Act is actively enforced: prohibited practices banned (Feb 2025), GPAI obligations in force (Aug 2025) with penalty powers activated August 2, 2026, Article 50 transparency enforceable since August 2, 2026 at up to 15 million euro or 3% of turnover, standalone high-risk moved to Dec 2027 and product-embedded to Aug 2028 by Regulation (EU) 2026/1744. Most standalone high-risk systems pass conformity assessment through the provider's own internal control, and biometric systems may need a notified body. The US landscape is fragmented: federal EO rescinded, an October 2026 White House demand for incident notification with no statute behind it, state laws (Colorado repealed and reenacted, California's AI Transparency Act operative August 2026 and widened by SB 1000) create a compliance patchwork. GDPR, CCPA/CPRA, HIPAA, SOC 2, and industry-specific regulations continue to define data protection standards.

Runtime safety controls belong at the organization level as well as in each application. AWS made Bedrock Guardrails enforceable across an organization's accounts in April 2026, and providers block dangerous actions at the execution layer as well as at generation.

Data retention policies differ for conversation data, audit logs, and training data. Right to be forgotten requires deletion.

Security monitoring and an incident response plan are necessary for detecting and responding to incidents.

Transparency through privacy policy, AI disclosure, and appeal process ensures accountability and trust.
