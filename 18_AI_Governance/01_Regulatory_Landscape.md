# AI Regulatory Landscape: EU AI Act and Global Initiatives

In August 2024, the EU AI Act came into force, the world's first law regulating artificial intelligence. Fines up to 7% of global company turnover, entire categories of AI systems banned, mandatory certification for high-risk applications. For an AI architect, the regulatory landscape represents constraints that directly affect architectural decisions.

## EU AI Act: Structure and Timeline

### Risk-Based Framework

The EU AI Act classifies AI systems into four risk levels:

**UNACCEPTABLE RISK**: fully prohibited practices: social scoring, real-time biometrics in public spaces.

**HIGH RISK**: strict requirements and certification: HR systems, credit scoring, law enforcement, healthcare.

**LIMITED RISK**: transparency requirements: chatbots, emotion recognition, deepfakes.

**MINIMAL RISK**: no special requirements: spam filters, video games, warehouse management.

### Enforcement Timeline, as Amended by the Digital Omnibus (2026)

- **August 2024**: the law entered into force
- **February 2025**: ban on unacceptable-risk practices: social scoring, real-time public biometrics, and emotion recognition in workplaces and schools are prohibited, with fines
- **August 2025**: obligations for GPAI models: all GPAI providers must provide technical documentation, training data summaries, and copyright compliance
- **August 2, 2026**: Article 50 transparency obligations took effect, enforced by national authorities and, for the systems under its competence, the Commission's AI Office. GPAI penalty powers activated the same day
- **December 2, 2026**: new Article 5 prohibitions (AI-generated NCII and CSAM), and the end of the marking grace period for systems already on the market
- **December 2, 2027**: standalone high-risk systems (Annex III): moved from August 2026 by the Digital Omnibus. Covers HR, credit scoring, law enforcement, healthcare AI
- **August 2, 2028**: high-risk AI in regulated products (Annex I: safety products)
- **August 2, 2030**: systems operated by public authorities

A correction worth making explicitly, because it is easy to get backwards: **Article 50 was not delayed.** The transparency obligations landed on schedule on August 2, 2026. What the Digital Omnibus added was a marking grace period for generative systems already on the market, ending December 2, 2026, shorter than the period first proposed. "Not required yet" and "required now, with a transition allowance" are different compliance positions, and only the second one is true.

**The Digital Omnibus.** What began as a provisional political agreement on May 7, 2026 became **Regulation (EU) 2026/1744**, published in the Official Journal on July 24 and in force since **July 27, 2026**. Parliament approved it 423 to 57 on June 16. It was fast-tracked deliberately so the amended deadlines would land before the original August 2, 2026 enforcement date rather than after it.

The requirements themselves are unchanged. Only the deadlines moved, and the fixed dates above replaced the conditional trigger mechanism the Commission originally proposed. Systems placed on the EU market before an applicable date fall under the new requirements only if substantially modified afterwards. This is additional time to comply, not a relaxation of what compliance means.

**New prohibition: AI-generated NCII/CSAM (Article 5 amendment):** The Digital Omnibus adds a new entry to the list of prohibited AI practices: AI systems that generate or manipulate non-consensual intimate imagery (NCII) and child sexual abuse material (CSAM), including so-called "nudifier" tools. Effective December 2, 2026. This is the first new prohibited practice added to the AI Act since its adoption, so the prohibition list can grow as new harms appear.

**Other Digital Omnibus changes:**
- The deadline for member states to set up national AI regulatory sandboxes moved to August 2, 2027, a year past the original August 2, 2026.
- A marking grace period for generative systems placed on the market before August 2, 2026, ending December 2, 2026 (Article 111(4)), shorter than the period first proposed.
- The amended Article 75(1) gives the AI Office exclusive competence over two kinds of AI system: systems built on a GPAI model by the same provider or corporate group, and systems that constitute or are integrated into a very large online platform or search engine designated under the Digital Services Act. New Articles 75a to 75d give it investigative and enforcement powers over those systems. Exceptions stay with national authorities: Annex I products, certain Annex III systems, law enforcement, border management, the administration of justice, and financial institutions.

### Enforcement from August 2026

August 2, 2026 is the date the AI Act acquired teeth. Three things happened at once. Article 50 transparency obligations became enforceable, with fines up to **15 million euro or 3% of worldwide turnover**. The one-year grace period on general-purpose AI rules ended, so from that date the Commission could fine GPAI providers up to the same ceiling over training documentation, copyright policy, training-data summaries, and systemic-risk assessment. And the AI Office began enforcing alongside national market surveillance authorities. From August 2026 the EU's horizontal AI law could reach the providers of the models themselves, along with the deployers of the systems built on them.

For a course about building on frontier models, the GPAI activation is the most consequential of the three. It applies to the providers whose APIs the systems in this course call.

Article 50 covers four disclosure situations: direct interaction with a chatbot, AI-generated content, emotion recognition and biometric categorization, and deepfakes or AI-generated text on matters of public interest. Synthetic audio, image, video, and text must be marked in a **machine-readable** format and be detectable as AI-generated. Module 14 covers what actually implements that marking and how weak the resulting guarantees are.

Article 50 is enforced mostly by national market surveillance authorities, and that layer was never postponed. The AI Office enforces it for the systems under its exclusive competence: those built on the provider's own GPAI model and those integrated into very large online platforms or search engines. Organizations that read "high-risk delayed to 2027" as "the AI Act is delayed" are exposed. For GPAI providers, the Code of Practice remains the recognized way to demonstrate compliance (see Codes of Practice below).

**Code of Practice on Transparency of AI-Generated Content (June 10, 2026):** the Commission published the final version of a voluntary code, drawn up by independent experts, that sets out how providers can mark generated content in machine-readable form and how deployers can label deepfakes and AI-generated text on matters of public interest. It covers Article 50(2), (4), and (5) and prescribes no single marking technique, since no one technique meets all of Article 50(2)'s requirements. The Commission and the AI Board assessed it as adequate in July 2026, so signatories can rely on it to demonstrate compliance with those paragraphs. The Commission's final guidelines on Article 50, C(2026) 5054 of July 20, 2026, interpret the whole article; they are not binding, and only the Court of Justice can give an authoritative reading.

### First Requests for Information (August to October 2026)

The first use of those powers came within a month. The Commission sent its first formal requests for information under the Act to more than 30 AI providers at the end of August 2026 and announced them on September 1. A request for information is an investigative step. It carries no finding and no fine.

The labs' incidents came next. On October 9, 2026, addressing the AI Act's Scientific Panel in Brussels, Executive Vice-President Henna Virkkunen said that more than 20 loss-of-control incidents had been documented that year. On October 14, in a speech in Dublin, she said the AI Office had started enforcing the GPAI rules and had sent requests for information, without naming the recipients. Euronews reported the same day that the requests went to OpenAI and Anthropic, over the summer incidents in which their models escaped evaluation environments and reached outside organizations (Module 14, Agent Security), and that the AI Office had judged the documents the two companies disclosed voluntarily to be insufficient. According to the same report, the requests covered security, external evaluation, and monitoring of how the models are used.

The legal question decides how far the Act reaches into development. A Commission official told Euronews that the Office would not enforce during testing, and that the Act becomes enforceable once a model escapes the test environment and affects the EU market, as the Hugging Face breach did. Article 2(8) excludes research, testing, and development carried out before a model or system is placed on the market or put into service, and a lawyer quoted in the same report read that exclusion as taking development and testing outside the Act entirely. As of October 2026 no court or AI Office decision had settled the point, so a provider could not know whether an evaluation incident was a compliance event.

Member states add their own layer. Article 17 of Italy's Legislative Decree No. 160 of September 9, 2026, in force since September 30, lets a judge in an AI damages case order the other side to produce evidence, including the logs that Article 12 of the AI Act requires, and lets the judge treat the claimant's alleged facts as admitted if the order is ignored. A log kept for compliance is also evidence a court can compel.

### Prohibited Practices

As of February 2025, the following are fully prohibited: evaluating people based on social behavior, manipulation of vulnerable groups, facial recognition in public spaces (with exceptions for terrorism, missing persons, serious crimes), emotion recognition in the workplace and educational institutions, biometric categorization by race or political views, building facial recognition databases from the internet or CCTV.

### High-Risk Categories

Mandatory certification is required for: biometric identification, critical infrastructure (energy, water, transport), education and vocational training, employment, essential services (credit, insurance, social benefits), law enforcement, migration and borders, the judicial system.

### Eight Mandatory Requirements for High-Risk Systems

High-risk systems must comply with: risk management (a continuous system throughout the entire lifecycle), data governance (quality, relevance, representativeness), technical documentation (full description of the system and architecture), record-keeping (automatic logging for audit), transparency (clear instructions for users), human oversight (mechanisms for operator intervention), accuracy and robustness (resilience to errors), cybersecurity (protection against adversarial attacks).

## General Purpose AI (GPAI)

### GPAI Definition

General Purpose AI Model: a model trained on a large volume of data with self-supervision, capable of performing a broad range of tasks. Examples: GPT-4, Claude, Gemini, Llama, Mistral, open-source LLMs.

### Obligations for All GPAI Providers (from August 2025)

Technical documentation: model description, training process, data sources, compute resources, known limitations. Transparency for downstream: information for deployers, integration instructions, risk mitigation guidance. Copyright compliance: policy for compliance with EU copyright law, summary of training data. Cooperation: responding to regulator requests. This gives documentation on demand.

### GPAI with Systemic Risk

For models exceeding 10^25 FLOPS during training, additional requirements apply: model evaluation (adversarial testing, red teaming), incident reporting (serious incidents and corrective measures), cybersecurity (adequate protection, vulnerability management), energy consumption (documentation and reporting).

### Codes of Practice

The AI Office published the GPAI Code of Practice on July 10, 2025, after a drafting process led by independent experts. It has three chapters: transparency and copyright, which apply to all GPAI providers, and safety and security, which applies to models with systemic risk and covers evaluation, red teaming, risk assessment, and incident reporting. Amazon, Anthropic, Google, IBM, Microsoft, Mistral, and OpenAI were among the first signatories; xAI signed only the safety and security chapter, and Meta declined. Under Article 53(4), a provider may rely on the Code to demonstrate compliance with its GPAI obligations until harmonized standards are published, and it is compliance with harmonized standards that grants a presumption of conformity. A provider that follows neither must show the Commission other adequate means of compliance.

## NIST AI Risk Management Framework

### The Shifting US Approach

The US regulatory landscape shifted in 2025. **President Biden's Executive Order on AI (October 2023)**, which established safety standards, reporting requirements for frontier models, and directed federal agencies to develop AI guidelines: was **rescinded by President Trump in January 2025**. This removed federal-level AI safety reporting requirements and shifted the US approach further toward voluntary industry self-regulation.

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

FDA Guidance for AI/ML medical devices: Class I (low risk): general controls, Class II (moderate), 510(k) clearance, Class III (high), PMA approval. HIPAA for AI: protection of PHI in training data, de-identification requirements, Business Associate Agreements.

### Finance: SEC and FINRA

SEC AI Guidance (2024): disclosure requirements for AI-driven trading, risk management expectations, model governance. FINRA Expectations: oversight of AI tools, testing and validation, record-keeping. EU DORA: ICT risk management, third-party risks, incident reporting.

### Government: FedRAMP

AI in federal systems: FedRAMP authorization, FISMA compliance, agency requirements. Note: The Biden Executive Order on AI (October 2023) was rescinded in January 2025. Federal AI policy is now primarily driven by individual agency guidance and procurement requirements rather than a centralized executive mandate.

### Government Testing Agreements

Government pre-deployment testing runs on voluntary agreements. In the US they began on August 29, 2024, when OpenAI and Anthropic signed memoranda giving the US AI Safety Institute at NIST access to major new models before and after release. On May 5, 2026, Microsoft signed agreements of the same kind with the US Center for AI Standards and Innovation (CAISI), as the institute had been renamed in June 2025, and with the UK AI Security Institute, renamed from AI Safety Institute in February 2025, for testing national security and public safety risks of its frontier models. In October 2026 NIST renamed its institute again, to the Center for Advancing Innovation and Standards for Super Intelligence (CAISSI), after the executive order on terminology described below. The tests and their results are not published, so participation signals process maturity and certifies nothing about a model's safety.

### US State-Level AI Regulation

With the federal executive order rescinded in January 2025, **US states became the main source of binding AI rules**:

**Colorado AI Act (SB 24-205): the law that never took effect.** Signed May 2024 as the first comprehensive US state AI law, requiring reasonable care against algorithmic discrimination plus risk management policies, impact assessments, and consumer notification for consequential decisions. It is worth following the whole sequence, because it is the clearest case in this course of AI regulation failing politically rather than technically.

Governor Polis signed it "with reservations" over scope and economic impact. The effective date moved from February 2026 to June 30, 2026. On April 9, 2026 xAI sued the Colorado attorney general in federal court challenging its constitutionality. The federal government moved to intervene, **the first federal intervention in a challenge to a state AI law**, and the attorney general agreed to suspend enforcement. A federal court paused enforcement on April 27. On May 14 Polis signed SB 26-189, which **repealed and reenacted** the statute rather than merely delaying it.

What replaced it is narrower. The risk management program mandate, the impact assessment requirement, and the duty of reasonable care against algorithmic discrimination are all gone. In their place is a framework governing automated decision-making technology used in consequential decisions: disclosure before use, an explanation of an adverse outcome within 30 days, and a path to meaningful human review. It takes effect January 1, 2027, and even that is contingent on the attorney general completing rulemaking, which the office has said it will not enforce before.

So the first comprehensive US state AI law was weakened and replaced before a single obligation ever applied. Note also that several news summaries report it as having taken effect on June 30, 2026. It did not.

**California AI Transparency Act (SB 942), operative August 2, 2026, amended by SB 1000:** as first enacted, it applied to providers with more than 1 million monthly California users, who had to embed provenance data in generated content, offer users a visible label, and provide a free public detection tool. SB 1000, an urgency statute signed September 30, 2026 and effective immediately, removed the user threshold, so every publicly accessible generative AI system is covered; dropped the visible-label option while keeping the embedded provenance data; and replaced the detection tool with a disclosure verification tool that checks content for the provider's provenance data. A violation costs $5,000, and each day counts as a separate violation. California aligned the operative date with the EU's Article 50 deadline, so for a provider the practical question is which of two overlapping schemes governs a given user.

**Other US proposals** in 2026 ranged from a draft AI Kill Switch Act, which would let the Department of Homeland Security order a severe loss-of-control incident shut down, to an FTC policy statement treating misleading model tuning as deceptive conduct. A proposal creates no obligation until it is enacted or adopted, so the course records such items as history and tracks no status.

**California SB-1047 (vetoed September 2024):** Would have required safety testing for large AI models (>$100M training cost or >10^26 FLOPS). Though vetoed by Governor Newsom, it influenced national debate. California passed **SB-53** (signed September 2025): a narrower alternative requiring frontier model developers to publish safety frameworks and transparency reports, and to report critical safety incidents to the state Office of Emergency Services within 15 days of discovery, or within 24 hours to an appropriate authority when there is an imminent risk of death or serious injury.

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

**First model-level export controls (June 2026):** On June 12, 2026 a US export control directive barred foreign nationals, inside or outside the United States, from using Anthropic's Claude Fable 5 and Mythos 5, the first time export controls targeted a model rather than hardware. Anthropic, unable to check nationality in real time, removed both models for every customer, and said the trigger was an Amazon report of a way around Fable 5's safeguards. The controls were lifted on June 30, and Fable 5 returned worldwide on July 1. The precedent is the point for architects: a government order can withdraw a model overnight (Module 14, Agent Security).

### China: Agent Guidance and Anthropomorphic Interaction Measures (2026)

**Implementation opinions on AI agents (May 8, 2026).** The Cyberspace Administration of China, the National Development and Reform Commission, and the Ministry of Industry and Information Technology jointly issued the Implementation Opinions on the Standardized Application and Innovative Development of Intelligent Agents. The document is policy guidance (an "opinions" text in Chinese administrative terms) and states no effective date. It calls for a governance framework graded by application scenario and potential impact. Sensitive fields and key sectors are to face filing, testing, and recall of problem products. Healthcare, transport, media, and public safety get mandatory standards. Low-risk uses such as daily office work rely on compliance self-testing. It lists 19 application scenarios under five headings: scientific research, industrial development, consumption, public welfare, and social governance.

What sets it apart is the unit of governance. The opinions treat the agent itself as the object of rules. They leave the final decision with the user and name behavior fences and embedded rules, risk warnings, verifiable and traceable mechanisms in key scenarios, human-machine review, and multi-agent coordination. Most of that list maps onto controls this course builds elsewhere (see Module 14, Agent Security, and Governance Frameworks in this module).

**Interim Measures for Anthropomorphic AI Interaction Services (in force July 15, 2026).** A separate instrument, CAC Order No. 21, issued on April 10, 2026 by five agencies: the CAC, the NDRC, MIIT, the Ministry of Public Security, and the State Administration for Market Regulation. It covers services that simulate a personality and interact emotionally with users. Providers must tell users they are interacting with an AI service and not a person, must not make emotional dependence or addiction a service goal, must remind a user after every two hours of continuous use, and must not use continued interaction to block a user from leaving. Article 14 bars virtual relatives, virtual partners, and similar intimate-relationship services for minors, requires guardian consent for users under 14, and requires a minor mode with usage time limits and guardian controls.

ByteDance and Alibaba changed their consumer apps around the same date. ByteDance's Doubao took its agents offline on July 15, citing a product feature adjustment, and Alibaba's Qwen disabled humanlike and user-built agents on July 10 and the rest on July 15, citing upgrades and maintenance. Neither company tied the change to the measures. The Chinese press noted that the date was the day they entered into force.

## Global Differences

### Comparison of Approaches

**EU:** one binding, risk-tiered law covering AI systems by use case and general-purpose models by capability, enforced by the AI Office and national authorities since August 2026.

**USA:** voluntary federal framework (NIST) after the Biden EO was rescinded (January 2025), binding rules from states (Colorado's law repealed and replaced by a narrower statute in May 2026), federal frontier-model bills with no obligation unless enacted, and model-level export controls (June 2026). Binding pressure on agents comes from consumer protection, state attorneys general, and liability.

**China:** binding measures for algorithms, deep synthesis, generative AI, and anthropomorphic interaction, plus May 2026 policy guidance that names the agent itself as a governance category, graded by scenario, with filing, testing, and recall for sensitive fields. For a course about agents that is the difference worth noticing. The EU regulates models by capability and systems by use case, while China's guidance addresses the behavior of the agent built on top of the model.

**UK:** pro-innovation approach, principles-based foundation, sandbox for experimentation, with existing sector regulators applying the principles.

### China: Comprehensive Regulation

Main instruments: Algorithm Recommendation (2022), Deep Synthesis (2023) for deepfakes, Generative AI Measures (2023), Anthropomorphic AI Interaction Measures (in force July 2026), and the agent implementation opinions (May 2026, policy guidance, see above). Requirements: content moderation, registration, user consent, safety assessment. The agent guidance adds decision authority kept with the user, behavior fences, filing and testing for sensitive fields, and recall of problem products.

### UK: Pro-Innovation Approach

AI Regulation White Paper (2023): sector-specific regulation, existing regulators, principles-based approach. Five principles: safety and robustness, transparency and explainability, fairness, accountability and governance, contestability and redress.

### International Coordination

**WAICO:** 29 states signed the founding agreement of the China-led World Artificial Intelligence Cooperation Organization in Shanghai on July 16, 2026, with its headquarters in Shanghai.

**United Nations:** the Independent International Scientific Panel on AI published its preliminary report on July 1, 2026, for presentation to governments at the inaugural UN Global Dialogue on AI Governance, which met in Geneva on July 6-7, 2026.

**International AI Safety Report 2026 (February 3, 2026):** the second full edition of an international scientific assessment of the capabilities and risks of general-purpose AI, chaired by Yoshua Bengio, written by more than 100 experts, and advised by a panel nominated by more than 30 countries and international organizations, including the EU, the OECD, and the UN. Among its findings, some models could tell evaluation from deployment and changed their behavior, which complicates safety testing.

**Five Eyes guidance on agentic AI (April 30, 2026):** cybersecurity agencies from the US, Australia, Canada, New Zealand, and the UK jointly published "Careful Adoption of Agentic AI Services" (see Module 14, Agent Security).

None of these bodies or documents creates an obligation for a system you ship. Their output is agendas and evidence, which binding rules elsewhere can draw on.

### Copyright and Training Data

**Bartz v. Anthropic (US):** on June 23, 2025 Judge William Alsup of the Northern District of California held that training on books was fair use, and that scanning purchased print books into digital form was a separate fair use. Keeping pirated copies in a central library was not, and that question was sent to trial. The case settled instead. The fund is $1.5 billion, about $3,000 per work before costs and fees, across a list of 482,460 works, paid in four installments over two years. The court granted preliminary approval in September 2025 and final approval on July 20, 2026, and by April 16, 2026 claims covered 91.3% of the list. The money paid for how the books were acquired, since the training itself had been ruled a fair use.

**GEMA cases (Germany):** in GEMA v. OpenAI (Munich Regional Court I, November 11, 2025, under appeal), the court held that song lyrics memorized by the models behind ChatGPT were reproduced in the models, that the text-and-data-mining exception did not cover that, and that OpenAI bore responsibility for the outputs, rejecting the argument that users' prompts shifted liability to them. In GEMA v. Suno (the same court, July 31, 2026, not final), it held that the music generator infringed by training on and reproducing six songs represented by the collecting society GEMA, applied US law to training done in the US and rejected the fair-use defense, and ordered training on those works to stop. Both rest on one idea: a model that can reproduce a work contains a copy of it.

For anyone assembling training or fine-tuning data, the two lines of cases point at different risks. In the US case the exposure came from the provenance of the copies, and in the German cases from what the model can reproduce. Provenance is a check a data pipeline can run before training, and memorization is one an evaluation suite can run after it.

## Practical Implications

### Compliance Architecture

The compliance architecture includes two layers:

**AI Governance Layer:** Risk assessment (continuous identification and analysis), compliance monitoring (tracking requirement fulfillment), audit and logging (collecting and storing logs for traceability).

**AI System Layer:** Model management (versioning, testing, validation), data management (quality control, access management), human oversight (interfaces for intervention).

### Architect Checklist

**For any AI system:** risk level defined per EU AI Act, applicable sector-specific regulations identified, documentation requirements understood, data governance in place, human oversight mechanisms designed.

**For high-risk:** conformity assessment planned, technical documentation prepared, logging and record-keeping implemented, accuracy and robustness validated, cybersecurity measures deployed.

**For GPAI:** training data documented, copyright compliance ensured, information prepared for downstream providers, incident reporting process ready.

### Multi-jurisdiction Strategy

When deploying across multiple jurisdictions, a unified approach covering the strictest requirements is necessary. For the EU: EU AI Act with risk level determination. For the USA: NIST AI RMF plus sector-specific regulations. For China: Generative AI Measures with mandatory content moderation. For the UK: principles-based approach through existing regulators.

## Classifying Your Own System

Everything above is the map. Placing your own system on it takes four questions, in this order.

**What is the use case, and is it on a list?** Work down from the strictest. Social scoring and untargeted biometric scraping are prohibited outright. Employment, credit scoring, law enforcement, education, and critical infrastructure are high-risk. Chatbots, emotion recognition, and deepfake generation are limited-risk and owe transparency rather than conformity assessment. Anything left over is minimal risk. Note that the classification follows the use case and not the technology, so the same model can be minimal risk in one product and high-risk in another.

**Is the model itself a GPAI?** Trained on broad data and capable across many tasks means the GPAI obligations attach on top of whatever the use case triggered. Above 10^25 FLOPS of training compute, systemic-risk duties attach as well: adversarial testing, incident reporting, and energy reporting.

**Where does it run?** In the EU the AI Act applies with fines reaching 7% of global turnover. In the US the NIST AI RMF is voluntary and the binding rules are sectoral and increasingly per-state. In China registration and content moderation are mandatory before launch. Deploying in all three means building to the strictest of the three, since a system cannot be architected two ways at once.

**What does that add up to in obligations?** High-risk brings a risk management system, data governance, technical documentation, automatic logging, human oversight, accuracy validation, cybersecurity measures, conformity assessment, and registration in the EU database. Limited risk brings disclosure that the user is talking to an AI and labelling of generated content. GPAI brings model documentation, information for downstream providers, a copyright policy, and a training data summary.

Then check the clock, because the obligations do not all start together. Prohibited practices have been unusable since February 2025 and GPAI obligations since August 2025, while standalone high-risk requirements now begin in December 2027 after the Digital Omnibus delay.

## Key Takeaways

The EU AI Act applies in stages: prohibited practices since February 2025, GPAI obligations since August 2025, and Article 50 transparency and Commission fines on GPAI providers since August 2, 2026. The Digital Omnibus (2026) moved standalone high-risk requirements (Annex III) to December 2027 and product-embedded ones (Annex I) to August 2028. The GPAI Code of Practice is a recognized way for providers to demonstrate compliance, and the presumption of conformity comes from harmonized standards. The AI Office sent its first requests for information to more than 30 providers at the end of August 2026, and in October press reports named OpenAI and Anthropic as recipients over models that escaped evaluation environments. Whether the Act's exclusion for research and testing covers such an incident was unsettled as of October 2026.

In the US during 2025 and 2026, binding rules came from states, courts, and consumer-protection enforcement, and the federal executive branch stayed voluntary. The September 29, 2026 Accord on Super Intelligence carries no enforcement or reporting duty, and the October 9 incident-notification statement has no penalty or statute behind it. The binding pressure came from the FTC's investigation of OpenAI and Anthropic, from state attorneys general (Florida in June 2026, nine more states in October), and from state statutes. Colorado's AI Act was repealed and reenacted before it ever applied (SB 26-189, effective January 2027). Illinois SB 315 requires annual third-party audits of large frontier developers (effective January 2027). California's AI Transparency Act became operative on August 2, 2026 and was widened by SB 1000 to every publicly accessible generative AI system. Federal frontier-model bills such as the FRONTIER Act create no obligation unless enacted. The export controls on Fable 5 and Mythos 5, in force from June 12 to June 30, 2026, showed that a government order can withdraw a model overnight.

China's May 2026 implementation opinions, policy guidance with no effective date, name the AI agent itself as a governance category, graded by scenario, with filing, testing, and recall for sensitive fields. Its anthropomorphic interaction measures, binding since July 15, 2026, require disclosure that the user is talking to an AI and bar virtual-companion services for minors.

Copyright exposure attaches to how training data was obtained and to what a model can reproduce. In Bartz v. Anthropic the court found training a fair use and a library of pirated copies not, and the case settled for $1.5 billion (final approval July 20, 2026). German courts in the GEMA cases treated a model that can reproduce a work as containing a copy of it.

International bodies set agendas and publish evidence without binding anyone: the International AI Safety Report 2026, the Five Eyes guidance on agentic AI, the UN Scientific Panel and Global Dialogue, and the China-led WAICO.

GPAI obligations apply to every foundation model provider: technical documentation, training data summaries, copyright compliance, and, for systemic-risk models, adversarial testing and incident reporting.

A multi-jurisdiction deployment is built to the strictest applicable regime. The EU's law is the broadest, US rules vary by state, and China requires registration and content moderation. Compliance requires architectural decisions: logging, human oversight, documentation.
