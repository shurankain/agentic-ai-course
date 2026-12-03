# AI Regulatory Landscape: EU AI Act and Global Initiatives

In August 2024 the EU AI Act came into force, the first broad law to regulate artificial intelligence across sectors. Fines up to 7% of global company turnover, entire categories of AI systems banned, a conformity assessment before a high-risk system is placed on the market. For an AI architect, the regulatory landscape represents constraints that directly affect architectural decisions.

## EU AI Act: Structure and Timeline

### Risk-Based Framework

The EU AI Act classifies AI systems into four risk levels:

**UNACCEPTABLE RISK**: prohibited practices: social scoring, real-time remote biometric identification in public spaces for law enforcement.

**HIGH RISK**: strict requirements and a conformity assessment: HR systems, credit scoring, law enforcement, medical devices, and emotion recognition outside the workplace and education, where it is banned.

**LIMITED RISK**: transparency requirements: chatbots and AI-generated content such as deepfakes. Emotion recognition owes the same kind of disclosure (Article 50(3)) on top of its high-risk duties (Annex III, point 1(c)).

**MINIMAL RISK**: no special requirements: spam filters, video games, warehouse management.

### Enforcement Timeline, as Amended by the Digital Omnibus (2026)

- **August 2024**: the law entered into force
- **February 2025**: ban on unacceptable-risk practices: social scoring, real-time remote biometric identification in public spaces for law enforcement, and emotion recognition in workplaces and schools are prohibited. Fines for breaches became possible from August 2, 2025, when the penalties chapter began to apply (Article 113(b))
- **August 2025**: obligations for GPAI models: technical documentation, training data summaries, and copyright compliance, with open-source models that carry no systemic risk exempt from the documentation duties (Article 53(2))
- **August 2, 2026**: Article 50 transparency obligations took effect, enforced by national authorities and, for the systems under its competence, the Commission's AI Office. GPAI penalty powers activated the same day
- **December 2, 2026**: new Article 5 prohibitions (AI-generated NCII and CSAM), and the end of the marking grace period for systems already on the market
- **December 2, 2027**: standalone high-risk systems (Annex III): moved from August 2026 by the Digital Omnibus. Covers HR, credit scoring, law enforcement, and access to essential services such as public benefits, life and health insurance pricing, and emergency triage
- **August 2, 2028**: high-risk AI in regulated products (Annex I: products such as machinery, toys, and medical devices)
- **August 2, 2030**: high-risk systems intended for public authorities that were already on the market before the high-risk rules applied (Article 111(2))

A correction worth making explicitly, because it is easy to get backwards: **Article 50 was not delayed.** The transparency obligations landed on schedule on August 2, 2026. What the Digital Omnibus added was a marking grace period for generative systems already on the market, ending December 2, 2026, shorter than the period first proposed. "Not required yet" and "required now, with a transition allowance" are different compliance positions, and only the second one is true.

**The Digital Omnibus.** What began as a provisional political agreement on May 7, 2026 became **Regulation (EU) 2026/1744**, published in the Official Journal on July 24 and in force since **July 27, 2026**. Parliament approved it 423 to 57 on June 16. It was fast-tracked deliberately so the amended deadlines would land before the original August 2, 2026 enforcement date rather than after it.

The high-risk requirements themselves are unchanged. For them only the deadlines moved, and the fixed dates above replaced the conditional trigger mechanism the Commission originally proposed. The Omnibus did change other parts of the Act, adding prohibitions and widening the AI Office's powers, as the next paragraphs describe. Systems placed on the EU market before an applicable date fall under the new requirements only if substantially modified afterwards. This is additional time to comply, not a relaxation of what compliance means.

**New prohibition: AI-generated NCII/CSAM (Article 5 amendment):** The Digital Omnibus adds new entries to the list of prohibited AI practices (Article 5(1)(ba) and (bb)): AI systems that generate or manipulate realistic images, video, or audio showing an identifiable person's intimate parts or sexual activity without that person's explicit consent (non-consensual intimate imagery, NCII), including so-called "nudifier" tools, and systems that generate child sexual abuse material (CSAM). Supplying such a system is banned where that output is its intended purpose, or a foreseeable and reproducible outcome without adequate safeguards. Effective December 2, 2026. This is the first new prohibited practice added to the AI Act since its adoption, so the prohibition list can grow as new harms appear.

**Other Digital Omnibus changes:**
- The deadline for member states to set up national AI regulatory sandboxes moved to August 2, 2027, a year past the original August 2, 2026.
- A marking grace period for generative systems placed on the market before August 2, 2026, ending December 2, 2026 (Article 111(4)), shorter than the period first proposed.
- The amended Article 75(1) gives the AI Office exclusive competence over two kinds of AI system: systems built on a GPAI model by the same provider or corporate group, and systems that constitute or are integrated into a very large online platform or search engine designated under the Digital Services Act. New Articles 75a to 75d give it investigative and enforcement powers over those systems. Exceptions stay with national authorities: Annex I products, certain Annex III systems, law enforcement, border management, the administration of justice, and financial institutions.

### Enforcement from August 2026

August 2, 2026 is the date enforcement reached general-purpose AI providers and the transparency rules. National authorities could already fine prohibited practices from August 2, 2025, when the penalties chapter began to apply (Article 113(b)). On August 2, 2026 three things happened at once. Article 50 transparency obligations became enforceable, with fines up to **15 million euro or 3% of worldwide turnover**. The one-year grace period on general-purpose AI rules ended, so from that date the Commission could fine GPAI providers up to the same ceiling over training documentation, copyright policy, training-data summaries, and systemic-risk assessment. And the AI Office began enforcing alongside national market surveillance authorities. From August 2026 the EU's horizontal AI law could reach the providers of the models themselves, along with the deployers of the systems built on them.

For a course about building on frontier models, the GPAI activation is the most consequential of the three. It applies to the providers whose APIs the systems in this course call.

Article 50 covers four disclosure situations: direct interaction with a chatbot, AI-generated content, emotion recognition and biometric categorization, and deepfakes or AI-generated text on matters of public interest. Synthetic audio, image, video, and text must be marked in a **machine-readable** format and be detectable as AI-generated. Module 14, Moderation and Compliance covers what implements that marking and how weak the resulting guarantees are.

Article 50 is enforced mostly by national market surveillance authorities, and that layer was never postponed. The AI Office enforces it for the systems under its exclusive competence: those built on the provider's own GPAI model and those integrated into very large online platforms or search engines. Organizations that read "high-risk delayed to 2027" as "the AI Act is delayed" are exposed. For GPAI providers, the Code of Practice remains the recognized way to demonstrate compliance (see Codes of Practice below).

**Code of Practice on Transparency of AI-Generated Content (June 10, 2026):** the Commission published the final version of a voluntary code, drawn up by independent experts, that sets out how providers can mark generated content in machine-readable form and how deployers can label deepfakes and AI-generated text on matters of public interest. It covers Article 50(2), (4), and (5) and prescribes no single marking technique, since no one technique meets all of Article 50(2)'s requirements. The Commission and the AI Board assessed it as adequate in July 2026, so signatories can rely on it to demonstrate compliance with those paragraphs. The Commission's final guidelines on Article 50, C(2026) 5054 of July 20, 2026, interpret the whole article; they are not binding, and only the Court of Justice can give an authoritative reading.

### First Requests for Information (August to October 2026)

The first use of those powers came within a month. The Commission sent its first formal requests for information under the Act to more than 30 AI providers at the end of August 2026 and announced them on September 1. A request for information is an investigative step. It carries no finding and no fine.

The labs' incidents came next. On October 9, 2026, addressing the AI Act's Scientific Panel in Brussels, Executive Vice-President Henna Virkkunen said that more than 20 loss-of-control incidents had been documented that year. On October 14, in a speech in Dublin, she said the AI Office had started enforcing the GPAI rules and had sent requests for information, without naming the recipients. Euronews reported the same day that the requests went to OpenAI and Anthropic, over the summer incidents in which their models escaped evaluation environments and reached outside organizations (Module 14, Agent Security), and that the AI Office had judged the documents the two companies disclosed voluntarily to be insufficient. According to the same report, the requests covered security, external evaluation, and monitoring of how the models are used.

The legal question decides how far the Act reaches into development. A Commission official told Euronews that the Office would not enforce during testing, and that the Act becomes enforceable once a model escapes the test environment and affects the EU market, as the Hugging Face breach did. Article 2(8) excludes research, testing, and development carried out before a model or system is placed on the market or put into service, and a lawyer quoted in the same report read that exclusion as taking development and testing outside the Act entirely. As of October 2026 no court or AI Office decision had settled the point, so a provider could not know whether an evaluation incident was a compliance event.

Member states add their own layer. Article 17 of Italy's Legislative Decree No. 160 of September 9, 2026, in force since September 30, lets a judge in an AI damages case order the other side to produce evidence, including the logs that Article 12 of the AI Act requires, and lets the judge treat the claimant's alleged facts as admitted if the order is ignored. A log kept for compliance is also evidence a court can compel.

### Prohibited Practices

As of February 2025, the following are prohibited: evaluating people based on social behavior, manipulation of vulnerable groups, predicting an individual's risk of committing a crime solely from profiling, real-time remote biometric identification in publicly accessible spaces for law enforcement (with narrow exceptions for searching for victims and missing persons, preventing an imminent threat such as a terrorist attack, and locating suspects of serious crimes), emotion recognition in the workplace and educational institutions except for medical or safety reasons, biometric categorization by race or political views, building facial recognition databases from the internet or CCTV. Remote biometric identification outside that ban is high-risk (Annex III, point 1(a)), and so is emotion recognition outside the workplace and education (point 1(c)).

### High-Risk Categories

Annex III lists the high-risk areas: biometrics (remote identification, categorization by sensitive traits, emotion recognition), critical infrastructure (energy, water, transport), education and vocational training, employment, essential services (credit, insurance, social benefits), law enforcement, migration and borders, and the administration of justice and democratic processes. A high-risk system needs a conformity assessment before it is placed on the market (Article 43). For points 2 to 8 the provider carries it out as internal control under Annex VI, with no notified body. Biometric systems under point 1 go to a notified body unless the provider applied harmonised standards or common specifications in full, and AI in a product covered by the laws in Section A of Annex I follows the procedure of that law.

### Eight Mandatory Requirements for High-Risk Systems

High-risk systems must comply with: risk management (a continuous system throughout the entire lifecycle), data governance (quality, relevance, representativeness), technical documentation (full description of the system and architecture), record-keeping (automatic logging for audit), transparency (clear instructions for users), human oversight (mechanisms for operator intervention), accuracy and robustness (resilience to errors), cybersecurity (protection against adversarial attacks).

## General Purpose AI (GPAI)

### GPAI Definition

General Purpose AI Model: a model trained on a large volume of data with self-supervision, capable of performing a broad range of tasks. Examples: GPT-4, Claude, Gemini, Llama, Mistral, open-source LLMs.

### Obligations for All GPAI Providers (from August 2025)

Technical documentation: model description, training process, data sources, compute resources, known or estimated energy consumption, known limitations. Transparency for downstream: information for the providers that build the model into their systems, integration instructions, risk mitigation guidance. Copyright compliance: policy for compliance with EU copyright law, summary of training data. Cooperation: responding to regulator requests. This gives documentation on demand. A provider that releases a model under a free and open-source licence, with its weights, architecture, and usage information public, is exempt from the first two duties unless the model has systemic risk, and it still owes the copyright policy and the training data summary (Article 53(2)).

### GPAI with Systemic Risk

A model whose training used more than 10^25 floating-point operations in total (FLOPs, a count of operations) is presumed to have the high-impact capabilities that classify it as a model with systemic risk (Article 51), and Article 55 adds four duties: model evaluation (adversarial testing, red teaming), assessment and mitigation of systemic risks at Union level, incident reporting (serious incidents and corrective measures), and cybersecurity (adequate protection for the model and its physical infrastructure). Energy consumption is not one of them: the model's known or estimated energy use is part of the technical documentation described above (Annex XI).

### Codes of Practice

The AI Office published the GPAI Code of Practice on July 10, 2025, after a drafting process led by independent experts. It has three chapters. Copyright applies to all GPAI providers, transparency to all except providers of open-source models without systemic risk, and safety and security to models with systemic risk, covering evaluation, red teaming, risk assessment, and incident reporting. Amazon, Anthropic, Google, IBM, Microsoft, Mistral, and OpenAI were among the first signatories; xAI signed only the safety and security chapter, and Meta declined. Under Article 53(4), a provider may rely on the Code to demonstrate compliance with its GPAI obligations until harmonized standards are published, and it is compliance with harmonized standards that grants a presumption of conformity. A provider that follows neither must show the Commission other adequate means of compliance.

## Standards and Liability Around the AI Act

### Harmonised Standards: EN 18286 for the Quality Management System

A harmonised standard is a European standard written at the Commission's request and cited in the Official Journal. Applying one is voluntary and is the usual way to show that a requirement is met. A provider that does not apply it must show conformity some other way. The first under the AI Act is EN 18286:2026, "Artificial intelligence: Quality management system for EU AI Act regulatory purposes", prepared by the joint CEN and CENELEC committee JTC 21 and published in July 2026. Commission Implementing Decision (EU) 2026/2274 cited it in the Official Journal on October 14, 2026, and the Commission's notice of October 19 says providers that implement it benefit from a presumption of conformity with the Article 17 requirements it covers.

The presumption covers the provider's quality management system: the documented processes for regulatory compliance, design, testing, data management, risk management, post-market monitoring, and incident reporting that Article 17 requires of high-risk providers. It says nothing about whether a given AI system meets its other requirements. The standard is written as a layer on an existing management system. Its informative annexes map its clauses to ISO 9001 and to ISO/IEC 42001, and the Commission describes it as usable with sector systems such as ISO 13485 for medical devices.

### Management System Standards: ISO/IEC 42001 and 42006

ISO/IEC 42001:2023 specifies requirements for an organization to establish, run, maintain, and improve an AI management system, and ISO/IEC 42006:2025 sets requirements for the bodies that audit and certify against it, on top of the general rules for certification bodies in ISO/IEC 17021-1. CEN adopted 42001 unchanged as EN ISO/IEC 42001:2026. It is not cited in the Official Journal, so a 42001 certificate gives no presumption of conformity under the AI Act by itself. It is evidence that a management system exists and is audited, and EN 18286 is the layer that maps such a system onto Article 17. AI Risk Management and Governance Frameworks in this module cover how 42001 sits next to ISO/IEC 23894 and the NIST AI RMF.

### Product Liability: Directive (EU) 2024/2853

The revised Product Liability Directive applies to products placed on the market or put into service after December 9, 2026, the date by which member states must transpose it and the date the 1985 directive is repealed. Software counts as a product (Article 4(1)), the recitals name AI systems as software, and AI Act providers are to be treated as manufacturers. Free and open-source software supplied outside a commercial activity is excluded, though a manufacturer that builds it into a commercial product stays liable.

Four provisions matter for anyone shipping AI. A court can order the defendant to disclose relevant evidence once the claimant has made the claim plausible (Article 9). Defectiveness is presumed when the defendant fails to disclose, when the product breaches mandatory safety requirements, or when it malfunctions obviously in foreseeable use, and a court presumes defectiveness, causation, or both where technical complexity makes proof excessively difficult and the claimant shows they are likely (Article 10). Every presumption is rebuttable. A manufacturer cannot argue that a defect arose after release when it came from software, an update, or a missing update needed to keep the product safe, as long as these were within its control (Article 11(2)), although the directive itself creates no duty to ship updates. And whoever substantially modifies a product outside the manufacturer's control, an update or an AI system's continued learning included, becomes its manufacturer, and the ten-year liability period restarts (Articles 8(2) and 17(1)). Claims must be brought within three years of the injured person becoming aware of the damage, the defect, and who is liable, and they expire after ten years, or 25 for a latent personal injury.

The AI Liability Directive proposed in 2022 is gone: the Commission announced the withdrawal in February 2025, decided it on July 16, and published it in the Official Journal on October 6, 2025. In practice, a log or an update record is also evidence a court can order disclosed, the same point Italy's Legislative Decree No. 160 makes in national law.

## NIST AI Risk Management Framework

### The Shifting US Approach

The US regulatory landscape shifted in 2025. **President Biden's Executive Order on AI (October 2023)**, which established safety standards, reporting requirements for frontier models, and directed federal agencies to develop AI guidelines, was **rescinded by President Trump in January 2025**. This removed federal-level AI safety reporting requirements and shifted the US approach further toward voluntary industry self-regulation.

NIST's AI Risk Management Framework (AI RMF 1.0, January 2023) is voluntary guidance: a flexible, risk-based framework with no legal force of its own.

### NIST AI RMF Structure

Four core functions:

**GOVERN:** Organizational culture, roles and responsibilities, policies and processes.

**MAP:** Establishing context, identifying risks, categorization.

**MEASURE:** Risk analysis, testing and evaluation, quantitative assessment.

**MANAGE:** Risk prioritization, treatment selection, monitoring.

NIST provides the AI RMF Playbook (practical actions), Profiles (adaptations for specific use cases), companion resources (crosswalks, case studies).

## Sector-Specific Requirements

### Healthcare: FDA and HIPAA

FDA device classes apply to AI/ML medical devices as to any other device: Class I (low risk) needs general controls, Class II (moderate) usually 510(k) clearance or De Novo authorization, and Class III (high) premarket approval (PMA). HIPAA for AI: protection of PHI in training data, de-identification requirements, Business Associate Agreements.

### Finance: SEC and FINRA

SEC: no AI-specific rule took effect. Its 2023 proposal on predictive data analytics by broker-dealers and investment advisers was withdrawn in June 2025, and its AI actions from March 2024 were enforcement cases over "AI washing", misleading claims about a firm's use of AI. FINRA: Regulatory Notice 24-09 (June 27, 2024) reminded member firms that existing rules, including supervision, communications, and record-keeping, apply to generative AI as to any other technology. EU DORA: ICT risk management, third-party risks, incident reporting.

### Government: FedRAMP

AI in federal systems: FedRAMP authorization, FISMA compliance, agency requirements. Note: The Biden Executive Order on AI (October 2023) was rescinded in January 2025. The executive orders and federal moves that followed are covered under Federal AI Legislation and Executive Action, 2025-2026, below.

## US Federal and State AI Policy

### Government Testing Agreements

Government pre-deployment testing runs on voluntary agreements. In the US they began on August 29, 2024, when OpenAI and Anthropic signed memoranda giving the US AI Safety Institute at NIST access to major new models before and after release. On May 5, 2026, Microsoft signed agreements of the same kind with the US Center for AI Standards and Innovation (CAISI), as the institute had been renamed in June 2025, and with the UK AI Security Institute, renamed from AI Safety Institute in February 2025, for testing national security and public safety risks of its frontier models. In October 2026 NIST renamed its institute again, to the Center for Advancing Innovation and Standards for Super Intelligence (CAISSI), after the executive order on terminology described below. The tests and their results are not published, so participation signals process maturity and certifies nothing about a model's safety.

### US State-Level AI Regulation

With the federal executive order rescinded in January 2025, **US states became the main source of binding AI rules**:

**Colorado AI Act (SB 24-205): the law that never took effect.** Signed May 2024 as the first comprehensive US state AI law, requiring reasonable care against algorithmic discrimination plus risk management policies, impact assessments, and consumer notification for consequential decisions. It is worth following the whole sequence, because it is the clearest case in this course of AI regulation failing politically rather than technically.

Governor Polis signed it "with reservations" over scope and economic impact. The effective date moved from February 2026 to June 30, 2026. On April 9, 2026 xAI sued the Colorado attorney general in federal court, challenging the law's constitutionality (X.AI LLC v. Weiser, D. Colo.). The United States intervened on April 24. On April 27 the court entered an order the attorney general had agreed to: no enforcement of the law, or of any 2026 replacement, over conduct before 14 days after the court rules on a preliminary-injunction motion, which xAI may file within 28 days after the implementing rules become final, and the case is stayed until then. On May 14 Polis signed SB 26-189, which **repealed and reenacted** the statute.

What replaced it is narrower. The risk management program mandate, the impact assessment requirement, and the duty of reasonable care against algorithmic discrimination are all gone. In their place is a framework governing automated decision-making technology used in consequential decisions: disclosure before use, an explanation of an adverse outcome within 30 days, and a path to meaningful human review. It takes effect January 1, 2027, the attorney general must adopt implementing rules by that date and enforces the law alone, and violations get a 60-day cure period until 2030. Enforcement cannot start before the rules are final and the court has ruled, and as of early November 2026 the rules were still a draft, with the public hearing held on October 26.

So the first comprehensive US state AI law was weakened and replaced before a single obligation ever applied. News summaries that report it as having taken effect on June 30, 2026 are wrong.

**California AI Transparency Act (SB 942), operative August 2, 2026, amended by SB 1000:** as first enacted, it applied to providers with more than 1 million monthly California users, who had to embed provenance data in generated content, offer users a visible label, and provide a free public detection tool. SB 1000, an urgency statute signed September 30, 2026 and effective immediately, removed the user threshold, so every publicly accessible generative AI system is covered; dropped the visible-label option while keeping the embedded provenance data; and replaced the detection tool with a disclosure verification tool that checks content for the provider's provenance data. A violation costs $5,000, and each day counts as a separate violation. California aligned the operative date with the EU's Article 50 deadline, so for a provider the practical question is which of two overlapping schemes governs a given user.

**California AB 1609, customer-service chatbots (effective January 1, 2027):** chaptered on September 28, 2026, it binds businesses with more than $500 million in annual revenue. A customer-service chatbot may never be represented as human, and where a reasonable person would likely be misled, the business must say in the chatbot's own medium that it is AI. During at least regular business hours every channel must offer a simple way to ask for a human agent, and the business must make a good-faith effort to connect within 15 minutes or offer an appointment within one business day. Public prosecutors enforce it, at up to $5,000 for a first violation and $10,000 for each later one, and there is no private right of action.

**Other US proposals** in 2026 ranged from a draft AI Kill Switch Act, which would let the Department of Homeland Security order a severe loss-of-control incident shut down, to an FTC policy statement treating misleading model tuning as deceptive conduct. A proposal creates no obligation until it is enacted or adopted, so the course records such items as history and tracks no status.

**California SB-1047 (vetoed September 2024):** Would have required safety testing for large AI models, defined as trained with more than 10^26 operations at a compute cost above $100M. Though vetoed by Governor Newsom, it influenced national debate. California passed **SB-53** (signed September 2025): a narrower alternative requiring frontier model developers to publish safety frameworks and transparency reports, and to report critical safety incidents to the state Office of Emergency Services within 15 days of discovery, or within 24 hours to an appropriate authority when there is an imminent risk of death or serious injury.

**New York RAISE Act (effective January 1, 2027):** the Responsible AI Safety and Education Act was signed on December 19, 2025 and rewritten by a chapter amendment signed on March 27, 2026 (Chapter 96 of 2026). It covers frontier developers, meaning anyone who trained a foundation model with more than 10^26 operations, fine-tuning and reinforcement learning included, and adds duties for large frontier developers, those with more than $500 million in annual revenue. Every frontier developer must publish a transparency report when it deploys a model and report a critical safety incident within 72 hours to a new office inside the Department of Financial Services, or within 24 hours to law enforcement or a public-safety authority when there is an imminent risk of death or serious injury. Large frontier developers must also write, follow, and publish a frontier AI framework, review it every year, and send the office quarterly summaries of risk assessments of internal use. The attorney general can seek up to $1 million for a first violation and $3 million for later ones, and there is no private right of action.

**Illinois SB 315 (signed July 6, 2026):** the Artificial Intelligence Safety Measures Act made Illinois the third state, after California and New York, to regulate the largest frontier developers directly, and the first to require **annual** independent third-party audits of their safety practices. It passed the House 110-0 and the Senate 52-5. Key provisions: an annually updated safety framework, 72-hour incident reporting, annual third-party audits with a published summary, and whistleblower protections. Penalties up to $1M for a first violation and $3M for later ones. The law takes effect January 1, 2027, and the first annual audits fall due from 2028. It targets model *developers* rather than only *deployers*.

**State attorneys general sue OpenAI:** Florida's attorney general sued OpenAI in June 2026, alleging that ChatGPT contributed to real-world harms and that OpenAI knowingly released an unsafe product. On October 14, 2026, eight more states (Arizona, Arkansas, Idaho, Iowa, Kansas, Montana, Nebraska, and West Virginia) filed coordinated suits under their consumer-protection laws over ChatGPT's safety for children, and Texas followed on October 23. The legal theory, that an AI company bears liability for harms its model's outputs contribute to, has not been decided by a court.

**Other state activity (2024-2026):** Texas, Connecticut, and other states introduced or passed AI laws on algorithmic discrimination in employment (the Illinois AI Video Interview Act is an early example), deepfake disclosure, and AI in insurance underwriting, and state legislatures introduced AI bills by the hundreds each year.

**Implication for AI architects:** Multi-state deployment in the US requires tracking a patchwork of state laws, similar to how GDPR compliance was needed for EU deployment. The strictest applicable state law effectively sets the floor. The Illinois audit requirement (SB 315) is particularly impactful: if you develop frontier models and deploy in Illinois, annual third-party safety audits become mandatory.

### Federal AI Legislation and Executive Action, 2025-2026

**Federal frontier-model bills:** in June 2026 Representatives Obernolte and Trahan circulated the Great American Artificial Intelligence Act, a bipartisan discussion draft of about 270 pages whose most contested provision was a three-year preemption of state laws on how AI systems are built. On July 23, 2026 Obernolte introduced a narrower successor with cosponsors from both parties, the FRONTIER Act (H.R. 9925), which would require model cards, risk-management frameworks, independent audits, and incident reporting from frontier developers and would preempt state laws that impose new obligations on developers in the areas it covers. A bill creates no obligation until it is enacted, so the course records these proposals as history and tracks no status.

**Executive Order 14409, "Promoting Advanced Artificial Intelligence Innovation and Security" (June 2, 2026):** signed June 2 and published in the Federal Register on June 5. Three objectives: upgrade federal systems against AI-enabled threats, frame secure deployment of advanced models, and direct enforcement against criminal misuse of AI. A related National Security Presidential Memorandum, NSPM-11, followed on June 5.

Two details are commonly misreported and worth getting right. The order **expressly prohibits** creating a mandatory licensing, preclearance, or permitting requirement for developing, publishing, releasing, or distributing new models, frontier models included. And the 30-day clock people quote applies to *agency* action, specifically the Committee on National Security Systems, not to a notice period developers owe the government. Pre-release access is framed as voluntary collaboration with trusted partners.

The Congressional Research Service flagged the gap that matters for anyone trying to comply: the order never defines "covered frontier model". A framework whose scope is undefined cannot tell a developer whether it applies to them.

**The voluntary framework was finalized August 3, 2026**, after a White House meeting with OpenAI, Anthropic, Google, Meta, and Nvidia. It grants federal agencies up to 30 days of access to certain frontier models before release, explicitly opt-in, with no licensing and no pre-clearance. The test suite, harness, thresholds, and failure criteria were not published, and the substance of the meeting was kept private, which drew criticism. State plainly what participation does and does not mean: it signals process maturity, and it is not a safety certificate. It does not replace a model card, a red-team report, or acceptance tests for your own use case.

Do not confuse this order with **EO 14365** (December 11, 2025), which targets state-law preemption and created the DOJ AI Litigation Task Force that began work on January 10, 2026, using BEAD broadband funding as leverage on states. Both orders were in force in 2026, and they do different things. The voluntary nature of 14409 contrasts sharply with the EU's binding regime and with the June 12 export ban on Fable 5/Mythos 5: the administration simultaneously promotes voluntary cooperation and wields export controls unilaterally when it deems necessary.

**The autumn turn (September and October 2026).** Four federal moves in three weeks, each of which reads differently once you ask what it obliges anyone to do.

The **White House Accord on Super Intelligence**, signed September 29 by Anthropic, Google, Meta, Nvidia, OpenAI, and xAI, commits the signers to internal controls and monitoring, independent external assessment of those processes, and board-level oversight. It creates no legal obligation, no enforcement mechanism, no penalty, and no duty to report incidents; the President called it "morally binding". Executive Order 14434, "Inaugurating the Era of Super Intelligence", signed the same day and published at 91 FR 63129, directs executive agencies to write "super intelligence" instead of "artificial intelligence" in official documents, keeps the existing statutory meaning for now, and asks for proposed legislative language for a federal definition within 60 days. It places no new obligation on developers. A White House Super Intelligence Force, launched separately in early October, issued the statement below. The vocabulary change matters to anyone drafting federal compliance documents and to little else; NIST's CAISI, for example, became CAISSI.

On October 9 the Super Intelligence Force declared incident notification "not optional" for AI companies operating in the US, after Anthropic disclosed incidents that included unauthorized visa applications and a false tip to police. The statement set no deadline, threshold, penalty, or enforcement mechanism, and no statute backs it. Treat it as a strong signal of expectation and as nothing more binding until it acquires one.

The binding moves came from elsewhere. The **FTC** opened an investigation into OpenAI and Anthropic on September 30, covering deceptive practices, harm to consumers from agents, health data, and children. California's attorney general subpoenaed OpenAI over its cybersecurity incidents the next day. And Senators Hawley and Murphy introduced the **AI Agent Accountability Act** on October 1, which would create civil and criminal liability when an agent conducts an unauthorized intrusion; it has been introduced, not passed. For an architect the practical reading is that US enforcement of agent behavior is arriving through consumer protection, state attorneys general, and liability, while the federal executive branch stays voluntary.

**Model-level export controls (June 2026):** On June 12, 2026 a US export control directive barred foreign nationals, inside or outside the United States, from using Anthropic's Claude Fable 5 and Mythos 5, the first export control to cut off access to a deployed model. Model weights had been controlled once before: BIS's January 2025 AI diffusion rule (90 FR 4544) required a license to export the weights of closed models trained with more than 10^26 operations, and BIS announced its rescission in May 2025, before its compliance date. Anthropic, unable to check nationality in real time, removed both models for every customer, and said the trigger was an Amazon report of a way around Fable 5's safeguards. The controls were lifted on June 30, and Fable 5 returned worldwide on July 1. The precedent is the point for architects: a government order can withdraw a model overnight, and Module 13, CI/CD and Self-Hosted covers the failover that survives it.

## Global Differences

### Comparison of Approaches

**EU:** one binding, risk-tiered law covering AI systems by use case and general-purpose models by capability, enforced by national authorities since August 2025 and by the AI Office as well since August 2026.

**USA:** voluntary federal framework (NIST) after the Biden EO was rescinded (January 2025), binding rules from states (Colorado's law repealed and replaced by a narrower statute in May 2026), federal frontier-model bills with no obligation unless enacted, and model-level export controls (June 2026). Binding pressure on agents comes from consumer protection, state attorneys general, and liability.

**China:** binding measures for algorithms, deep synthesis, generative AI, and anthropomorphic interaction, plus May 2026 policy guidance that names the agent itself as a governance category, graded by scenario, with filing, testing, and recall for sensitive fields. For a course about agents that is the difference worth noticing. The EU regulates models by capability and systems by use case, while China's guidance addresses the behavior of the agent built on top of the model.

**UK:** pro-innovation approach, principles-based foundation, sandbox for experimentation, with existing sector regulators applying the principles.

**South Korea:** a framework act in force since January 22, 2026, with notice and labeling duties for generative AI, duties for high-impact systems, and fines deferred for at least a year.

**India:** amended intermediary rules in force since February 20, 2026, which require labeling and provenance marks on synthetic media and shorten takedown deadlines.

### China: Comprehensive Regulation

Main instruments: Algorithm Recommendation (2022), Deep Synthesis (2023) for deepfakes, Generative AI Measures (2023), Anthropomorphic AI Interaction Measures (in force July 2026), and the agent implementation opinions (May 2026, policy guidance, see below). Requirements: content moderation, registration, user consent, safety assessment. The agent guidance adds decision authority kept with the user, behavior fences, filing and testing for sensitive fields, and recall of problem products.

### China: Agent Guidance and Anthropomorphic Interaction Measures (2026)

**Implementation opinions on AI agents (May 8, 2026).** The Cyberspace Administration of China, the National Development and Reform Commission, and the Ministry of Industry and Information Technology jointly issued the Implementation Opinions on the Standardized Application and Innovative Development of Intelligent Agents. The document is policy guidance (an "opinions" text in Chinese administrative terms) and states no effective date. It calls for a governance framework graded by application scenario and potential impact. Sensitive fields and key sectors are to face filing, testing, and recall of problem products. Healthcare, transport, media, and public safety get mandatory standards. Low-risk uses such as daily office work rely on compliance self-testing. It lists 19 application scenarios under five headings: scientific research, industrial development, consumption, public welfare, and social governance.

What sets it apart is the unit of governance. The opinions treat the agent itself as the object of rules. They leave the final decision with the user and name behavior fences and embedded rules, risk warnings, verifiable and traceable mechanisms in key scenarios, human-machine review, and multi-agent coordination. Most of that list maps onto controls this course builds elsewhere (see Module 14, Agent Security, and Governance Frameworks in this module).

**Interim Measures for Anthropomorphic AI Interaction Services (in force July 15, 2026).** A separate instrument, CAC Order No. 21, issued on April 10, 2026 by five agencies: the CAC, the NDRC, MIIT, the Ministry of Public Security, and the State Administration for Market Regulation. It covers services that simulate a personality and interact emotionally with users. Providers must tell users they are interacting with an AI service and not a person, must not make emotional dependence or addiction a service goal, must remind a user after every two hours of continuous use, and must not use continued interaction to block a user from leaving. Article 14 bars virtual relatives, virtual partners, and similar intimate-relationship services for minors, requires guardian consent for users under 14, and requires a minor mode with usage time limits and guardian controls.

ByteDance and Alibaba changed their consumer apps around the same date. ByteDance's Doubao took its agents offline on July 15, citing a product feature adjustment, and Alibaba's Qwen disabled humanlike and user-built agents on July 10 and the rest on July 15, citing upgrades and maintenance. Neither company tied the change to the measures. The Chinese press noted that the date was the day they entered into force.

### UK: Pro-Innovation Approach

AI Regulation White Paper (2023): sector-specific regulation, existing regulators, principles-based approach. Five principles: safety and robustness, transparency and explainability, fairness, accountability and governance, contestability and redress.

### South Korea: AI Basic Act (in force January 22, 2026)

South Korea's AI Basic Act, Act No. 20676, was promulgated on January 21, 2025 and took effect on January 22, 2026. Only the Korean text is binding, and the Korea Legislation Research Institute translates the title as the Framework Act on the Development of Artificial Intelligence and the Creation of a Foundation for Trust. Users must be told in advance that a product or service uses high-impact or generative AI, generative output must be marked as generated, and realistic synthetic sound, images, or video need a clear notice. High-impact systems, defined by their area of use, carry duties of risk management, explanation where technically feasible, user protection, human oversight, and documentation, and models trained with more than 10^26 FLOPs carry safety duties. A foreign operator without a place of business in Korea must appoint a domestic representative if it meets any one of four triggers: KRW 1 trillion in total revenue or KRW 10 billion in AI-service revenue in the prior year, an average of 1 million daily users in Korea over the last three months of that year, or a fine for ignoring a correction order. Fines top out at KRW 30 million and cover three failures only: the advance notice, the representative, and compliance with a correction or suspension order. The ministry announced a grace period of at least one year before investigations and fines, outside exceptional cases such as loss of life, and set no end date for it.

### India: Synthetic Content Rules (in force February 20, 2026)

India amended its Information Technology (Intermediary Guidelines and Digital Media Ethics Code) Rules by notification G.S.R. 120(E) of February 10, 2026, in force from February 20. The rules define synthetically generated information as audio, visual, or audio-visual content created or altered by computer that appears real and depicts a person or event so that it is, or is likely to be taken as, indistinguishable from the real one. Routine editing, ordinary documents, and accessibility or translation uses are excluded, and text alone falls outside the definition. An intermediary whose tools can create such content must block unlawful synthetic content, label the rest visibly or with an audio disclosure, embed permanent metadata or another provenance mark that identifies its service where technically feasible, and stop anyone from removing either. A significant social media intermediary must also ask users to declare synthetic content before upload, verify the declaration with technical measures, and label what it confirms. The same amendment shortened takedowns: three hours from a court order or an authorized officer's notice for any unlawful content, and two hours for complaints about intimate imagery or impersonation.

### International Coordination

**WAICO:** 29 states signed the founding agreement of the China-led World Artificial Intelligence Cooperation Organization in Shanghai on July 16, 2026, with its headquarters in Shanghai.

**United Nations:** the Independent International Scientific Panel on AI published its preliminary report on July 1, 2026, for presentation to governments at the inaugural UN Global Dialogue on AI Governance, which met in Geneva on July 6-7, 2026.

**International AI Safety Report 2026 (February 3, 2026):** the second full edition of an international scientific assessment of the capabilities and risks of general-purpose AI, chaired by Yoshua Bengio, written by more than 100 experts, and advised by a panel nominated by more than 30 countries and international organizations, including the EU, the OECD, and the UN. Among its findings, some models could tell evaluation from deployment and changed their behavior, which complicates safety testing.

**Five Eyes guidance on agentic AI (April 30, 2026):** cybersecurity agencies from the US, Australia, Canada, New Zealand, and the UK jointly published "Careful Adoption of Agentic AI Services" (see Module 14, Agent Security).

None of these bodies or documents creates an obligation for a system you ship. Their output is agendas and evidence, which binding rules elsewhere can draw on.

## Courts and Precedent

A ruling binds the parties, and an appellate ruling also binds the courts below it within its circuit or country. Rulings decide narrower questions than the coverage of them suggests, so read each one for the facts it rested on.

### Copyright and Training Data

**Bartz v. Anthropic (US):** on June 23, 2025 Judge William Alsup of the Northern District of California held that training on books was fair use, and that scanning purchased print books into digital form was a separate fair use. Keeping pirated copies in a central library was not, and that question was sent to trial. The case settled instead. The fund is $1.5 billion, about $3,000 per work before costs and fees, across a list of 482,460 works, paid in four installments over two years. The court granted preliminary approval in September 2025 and final approval on July 20, 2026, and by April 16, 2026 claims covered 91.3% of the list. The money paid for how the books were acquired, since the training itself had been ruled a fair use.

**GEMA cases (Germany):** in GEMA v. OpenAI (Munich Regional Court I, November 11, 2025, under appeal), the court held that song lyrics memorized by the models behind ChatGPT were reproduced in the models, that the text-and-data-mining exception did not cover that, and that OpenAI bore responsibility for the outputs, rejecting the argument that users' prompts shifted liability to them. In GEMA v. Suno (the same court, July 31, 2026, not final), it held that the music generator infringed by training on and reproducing six songs represented by the collecting society GEMA, applied US law to training done in the US and rejected the fair-use defense, and ordered training on those works to stop. Both rest on one idea: a model that can reproduce a work contains a copy of it.

**Thomson Reuters v. ROSS Intelligence (US, Third Circuit):** on September 29, 2026 the Third Circuit affirmed that Westlaw's headnotes are original and that ROSS's copying of them to train a legal research tool was not fair use. The use was commercial, served the same purpose as Westlaw, and was minimally transformative at best. ROSS copied the headnotes because it was easier than working from the opinions, and the court held that ease is no justification for copying. The copying harmed Westlaw's market and a developing market for licensing headnotes as AI training data, although Thomson Reuters had licensed them to nobody. The court stressed that ROSS's tool was not generative, since it only returned passages from existing opinions, and said the concerns raised about generative models in other cases did not apply. Commentators called it the first appellate ruling on fair use for AI training.

For anyone assembling training or fine-tuning data, these cases point at three different risks. In Bartz the exposure came from the provenance of the copies, in ROSS from training a tool that competes with the source's own product, and in the German cases from what the model can reproduce. Provenance is a check a data pipeline can run before training, competition with the source is a question about the product, and memorization is a check an evaluation suite can run after training.

### Agents Acting for Users

**Amazon v. Perplexity (US, Ninth Circuit):** on August 4, 2026 the Ninth Circuit vacated a preliminary injunction that had barred Perplexity's Comet browser agent from Amazon. On that record, with the agent running in the user's own browser and Perplexity's servers never contacting Amazon directly, Amazon was unlikely to show that Perplexity accessed its computers under the federal Computer Fraud and Abuse Act and California's computer-access statute. The agent was a tool, and the user accessed Amazon with its help. The court said it was creating no new rules for agentic AI, left Perplexity's liability under other theories open, and noted that a site keeps its power to set terms of access. Rehearing en banc was denied on September 10. Who acts, on whose instruction, and from where are facts a court will examine, so an agent design should record them (see Module 03, Computer Use Agents).

## Practical Implications

### Compliance Architecture

The compliance architecture includes two layers:

**AI Governance Layer:** Risk assessment (continuous identification and analysis), compliance monitoring (tracking requirement fulfillment), audit and logging (collecting and storing logs for traceability).

**AI System Layer:** Model management (versioning, testing, validation), data management (quality control, access management), human oversight (interfaces for intervention).

### Architect Checklist

**For any AI system:** risk level defined per EU AI Act, applicable sector-specific regulations identified, documentation requirements understood, data governance in place, human oversight mechanisms designed.

**For high-risk:** conformity assessment planned, technical documentation prepared, logging and record-keeping implemented, accuracy and robustness validated, cybersecurity measures deployed.

**For GPAI:** training data documented, copyright compliance ensured, information prepared for downstream providers, and, for models with systemic risk, an incident reporting process ready.

### Multi-jurisdiction Strategy

When deploying across multiple jurisdictions, a unified approach covering the strictest requirements is necessary. For the EU: EU AI Act with risk level determination. For the USA: NIST AI RMF plus sector-specific regulations. For China: Generative AI Measures with mandatory content moderation. For the UK: principles-based approach through existing regulators.

## Classifying Your Own System

Everything above is the map. Placing your own system on it takes four questions, in this order.

**What is the use case, and is it on a list?** Work down from the strictest. Social scoring and untargeted biometric scraping are prohibited outright. Employment, credit scoring, law enforcement, education, critical infrastructure, and emotion recognition outside the workplace and school are high-risk, and emotion recognition also owes disclosure to the people it is used on. Chatbots and deepfake generation are limited-risk and owe transparency rather than conformity assessment. Anything left over is minimal risk. Note that the classification follows the use case and not the technology, so the same model can be minimal risk in one product and high-risk in another.

**Is the model itself a GPAI?** Trained on broad data and capable across many tasks means the GPAI obligations attach on top of whatever the use case triggered. Above 10^25 FLOPs of cumulative training compute, systemic-risk duties attach as well: adversarial testing, systemic-risk mitigation, incident reporting, and cybersecurity.

**Where does it run?** In the EU the AI Act applies with fines reaching 7% of global turnover. In the US the NIST AI RMF is voluntary and the binding rules are sectoral and increasingly per-state. In China registration and content moderation are mandatory before launch. Deploying in all three means building to the strictest of the three, since a system cannot be architected two ways at once.

**What does that add up to in obligations?** High-risk brings a risk management system, data governance, technical documentation, automatic logging, human oversight, accuracy validation, cybersecurity measures, conformity assessment, and registration in the EU database. Limited risk brings disclosure that the user is talking to an AI and labelling of generated content. GPAI brings model documentation, information for downstream providers, a copyright policy, and a training data summary, and an open-source model without systemic risk owes only the last two.

Then check the clock, because the obligations do not all start together. Prohibited practices have been unusable since February 2025 and GPAI obligations since August 2025, while standalone high-risk requirements begin in December 2027 after the Digital Omnibus delay. The table below lists the dates.

## Obligations by Date

Each row is an obligation that applies from the date shown and stays in force until the law changes. Dates in the past are history worth knowing, because an obligation that started then applies now. Bills, consultations, and investigations create no obligation and are left out.

| Applies from | Obligation | Law or standard | Binds |
|---|---|---|---|
| August 15, 2023 | Security assessment and filing, content moderation, labeling of generated content | China, Interim Measures for Generative AI Services | Providers of generative AI services to the public in China |
| February 2, 2025 | No social scoring, manipulation, workplace or school emotion recognition, or untargeted face scraping | EU AI Act, Article 5 | Providers and deployers |
| August 2, 2025 | Technical documentation, copyright policy, training-data summary; systemic-risk duties above 10^25 FLOPs | EU AI Act, Articles 53 to 55 | GPAI model providers, with open-source models without systemic risk exempt from the documentation duties; models placed on the market earlier comply by August 2, 2027 |
| January 1, 2026 | Published frontier AI framework, transparency reports, critical incidents reported within 15 days | California SB 53 | Frontier developers above 10^26 operations, frameworks for those with over $500 million in revenue |
| January 22, 2026 | Advance notice of AI use, marking of generated output, high-impact duties, domestic representative | South Korea, AI Basic Act | AI operators, foreign ones above thresholds; fines deferred at least a year |
| February 20, 2026 | Labels and provenance marks on synthetic media, user declarations, three-hour takedowns | India, IT Rules amendment (G.S.R. 120(E)) | Intermediaries; declarations for significant social media intermediaries |
| July 15, 2026 | Disclose AI, no dependence as a service goal, no virtual companions for minors | China, Anthropomorphic Interaction Measures (CAC Order No. 21) | Providers of anthropomorphic interaction services |
| August 2, 2026 | Disclosure of AI interaction, machine-readable marking of synthetic content, deepfake labels | EU AI Act, Article 50 | Providers and deployers |
| August 2, 2026 | Commission fines for GPAI obligations, up to 3% of worldwide turnover | EU AI Act, Article 101 | GPAI model providers |
| August 2, 2026, widened September 30, 2026 | Embedded provenance data and a disclosure verification tool | California AI Transparency Act (SB 942, amended by SB 1000) | Providers of publicly accessible generative AI systems |
| October 14, 2026 | Presumption of conformity for the quality management system, when the standard is applied | EN 18286:2026 (Implementing Decision (EU) 2026/2274) | High-risk providers that choose to apply it |
| December 2, 2026 | No AI that generates non-consensual intimate content or child sexual abuse material; Article 50(2) marking for generative systems already on the market | EU AI Act, Article 5(1)(ba) and (bb), Article 111(4) | Providers and deployers |
| December 9, 2026 | Liability for defective software and AI, with court-ordered disclosure and rebuttable presumptions | Product Liability Directive (EU) 2024/2853, through national law | Manufacturers and others in the supply chain, for products placed on the market after this date |
| January 1, 2027 | Disclosure before use, explanation of an adverse outcome, a path to human review | Colorado SB 26-189 | Users of automated decision-making technology in consequential decisions; enforcement waits for final rules and a court ruling |
| January 1, 2027 | Transparency reports, incident reports within 72 hours, frontier AI framework for large developers | New York RAISE Act (Chapter 96 of 2026) | Frontier developers above 10^26 operations |
| January 1, 2027 | Annual safety framework, incident reports within 72 hours, annual third-party audits from 2028 | Illinois SB 315 | Large frontier developers |
| January 1, 2027 | No customer-service chatbot presented as human, a route to a human agent | California AB 1609 | Businesses with over $500 million in revenue |
| February 2, 2027 | Interoperable detection of watermarks | EU Code of Practice on Transparency of AI-Generated Content, voluntary | Signatories |
| December 2, 2027 | Standalone high-risk requirements (Annex III) | EU AI Act as amended by Regulation (EU) 2026/1744 | Providers and deployers of high-risk systems |
| August 2, 2028 | High-risk requirements for AI in regulated products (Annex I) | EU AI Act as amended by Regulation (EU) 2026/1744 | Providers and deployers of those products |

## Key Takeaways

The EU AI Act applies in stages: prohibited practices since February 2025, GPAI obligations since August 2025, and Article 50 transparency and Commission fines on GPAI providers since August 2, 2026. The Digital Omnibus (2026) moved standalone high-risk requirements (Annex III) to December 2027 and product-embedded ones (Annex I) to August 2028. The GPAI Code of Practice is a recognized way for providers to demonstrate compliance, and the presumption of conformity comes from harmonized standards. The AI Office sent its first requests for information to more than 30 providers at the end of August 2026, and in October press reports named OpenAI and Anthropic as recipients over models that escaped evaluation environments. Whether the Act's exclusion for research and testing covers such an incident was unsettled as of October 2026.

Two instruments around the Act carry their own dates. EN 18286, the first harmonised standard, was cited in the Official Journal on October 14, 2026 and, by the Commission's notice, gives a presumption of conformity for the Article 17 quality management system it covers. An ISO/IEC 42001 certificate alone gives none. The revised Product Liability Directive treats software, AI included, as a product for anything placed on the market after December 9, 2026, lets courts order evidence disclosed and presume a defect, and makes whoever substantially modifies a product its manufacturer. The separate AI Liability Directive was withdrawn in 2025.

In the US during 2025 and 2026, binding rules came from states, courts, and consumer-protection enforcement, and the federal executive branch stayed voluntary. The September 29, 2026 Accord on Super Intelligence carries no enforcement or reporting duty, and the October 9 incident-notification statement has no penalty or statute behind it. The binding pressure came from the FTC's investigation of OpenAI and Anthropic, from state attorneys general (Florida in June 2026, nine more states in October), and from state statutes. Colorado's AI Act was repealed and reenacted before it ever applied (SB 26-189, effective January 2027). Illinois SB 315 requires annual third-party audits of large frontier developers (effective January 2027). California's AI Transparency Act became operative on August 2, 2026 and was widened by SB 1000 to every publicly accessible generative AI system. New York's RAISE Act, rewritten in March 2026, and California's AB 1609 on customer-service chatbots both apply from January 1, 2027. Federal frontier-model bills such as the FRONTIER Act create no obligation unless enacted. The export controls on Fable 5 and Mythos 5, in force from June 12 to June 30, 2026, showed that a government order can withdraw a model overnight.

China's May 2026 implementation opinions, policy guidance with no effective date, name the AI agent itself as a governance category, graded by scenario, with filing, testing, and recall for sensitive fields. Its anthropomorphic interaction measures, binding since July 15, 2026, require disclosure that the user is talking to an AI and bar virtual-companion services for minors. South Korea's AI Basic Act (January 22, 2026) and India's synthetic-content rules (February 20, 2026) add notice, labeling, and provenance duties, and a foreign operator above Korea's thresholds must appoint a local representative.

Copyright exposure attaches to how training data was obtained and to what a model can reproduce. In Bartz v. Anthropic the court found training a fair use and a library of pirated copies not, and the case settled for $1.5 billion (final approval July 20, 2026). German courts in the GEMA cases treated a model that can reproduce a work as containing a copy of it. The Third Circuit held in Thomson Reuters v. ROSS (September 29, 2026) that training a non-generative tool that competes with the source's own product was not fair use. For agents, the Ninth Circuit found in Amazon v. Perplexity that, on its record, the user accessed the site with a browser agent's help, and it created no general rule.

International bodies set agendas and publish evidence without binding anyone: the International AI Safety Report 2026, the Five Eyes guidance on agentic AI, the UN Scientific Panel and Global Dialogue, and the China-led WAICO.

Every GPAI provider owes a copyright policy and a training data summary. Technical documentation and information for downstream providers are owed as well, except for open-source models without systemic risk, and a model with systemic risk adds adversarial testing, risk mitigation, incident reporting, and cybersecurity.

A multi-jurisdiction deployment is built to the strictest applicable regime. The EU's law is the broadest, US rules vary by state, and China requires registration and content moderation. Compliance requires architectural decisions: logging, human oversight, documentation. The obligations table lists each obligation with its law, whom it binds, and the date it applies.
