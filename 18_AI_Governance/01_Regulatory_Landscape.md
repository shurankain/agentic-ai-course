# AI Regulatory Landscape: EU AI Act and Global Initiatives

A system owes duties under an AI law when its use case, its model, and the places it runs bring it inside that law, and only from the date each duty applies. The EU AI Act, in force since August 2024 with fines that reach 7% of global turnover, is the broadest of these laws, and US states, China, South Korea, and India add their own. The method this lesson teaches is to classify a system with four questions and then read the table of obligations by date near the end, and the sections between them are the map the questions use.

One rule runs through the map. Statutes, regulations, and court rulings bind. A code of practice is a voluntary way to show compliance, and bills, accords, policy statements, and investigations oblige no one, although they show where binding rules are heading.

## Classifying Your Own System

Placing a system on the map takes four questions, asked in this order, and then a check of the clock.

**What is the use case, and is it on a list?** Work down from the strictest. Social scoring and untargeted biometric scraping are prohibited outright. Employment, credit scoring, law enforcement, education, critical infrastructure, and emotion recognition outside the workplace and school are high-risk, and emotion recognition also owes disclosure to the people it is used on. Chatbots and deepfake generation are limited-risk and owe transparency instead of a conformity assessment. Anything left over is minimal risk. The classification follows the use case, so the same model can be minimal risk in one product and high-risk in another.

**Is the model a general-purpose AI model (GPAI)?** A model trained on broad data and capable across many tasks carries GPAI obligations on top of whatever the use case triggered, and above 10^25 FLOPs of cumulative training compute it carries systemic-risk duties as well. Those duties fall on the model's provider. A team that builds on a provider's API is downstream and receives the documentation and integration information the provider owes it.

**Where does it run?** In the EU the AI Act applies. In the US the NIST AI RMF is voluntary, and the binding rules are sectoral and increasingly per state. In China a public generative service needs a security assessment, filing, and content moderation before launch. A deployment that spans several of them is built to the strictest applicable rule for each duty, since a system cannot be architected two ways at once.

**What does that add up to in obligations?** High-risk brings a risk management system, data governance, technical documentation, automatic logging, human oversight, accuracy validation, cybersecurity measures, a conformity assessment, and registration in the EU database. Limited risk brings disclosure that the user is talking to an AI and marking of generated content. GPAI brings model documentation, information for downstream providers, a copyright policy, and a training data summary, and an open-source model without systemic risk owes only the last two.

Then check the clock, because the obligations do not start together. An obligation whose date has passed applies now, and a deadline that moved for one part of a law moved for that part only. Most of what the four questions produce becomes a component of the system: an automatic log, an interface where a person can intervene, documentation versioned with each model change, a disclosure at the start of an interaction. The log has a second role, since several of the laws below let a court order it disclosed.

## The EU AI Act

The Act sorts AI systems into four tiers by use. Unacceptable-risk practices are prohibited, high-risk systems face strict requirements and a conformity assessment, limited-risk systems such as chatbots and deepfake generators owe transparency, and minimal-risk systems such as spam filters and video games owe nothing special.

### Prohibited Practices

Since February 2025, Article 5 has prohibited evaluating people based on social behavior, manipulation of vulnerable groups, predicting an individual's risk of committing a crime solely from profiling, real-time remote biometric identification in publicly accessible spaces for law enforcement (with narrow exceptions for searching for victims and missing persons, preventing an imminent threat such as a terrorist attack, and locating suspects of serious crimes), emotion recognition in the workplace and educational institutions except for medical or safety reasons, biometric categorization by race or political views, and building facial recognition databases from the internet or CCTV. National authorities could fine breaches from August 2, 2025 (Article 113(b)).

The list can grow. From December 2, 2026 it also bans systems that generate or manipulate realistic intimate images, video, or audio of an identifiable person without that person's explicit consent, nudifier tools included, and systems that generate child sexual abuse material, where that output is the intended purpose or a foreseeable and reproducible outcome without adequate safeguards (Article 5(1)(ba) and (bb)). They were the first entries added since the Act's adoption.

### High-Risk Categories

Annex III lists the high-risk areas: biometrics (remote identification, categorization by sensitive traits, emotion recognition), critical infrastructure (energy, water, transport), education and vocational training, employment, essential services (credit, public benefits, life and health insurance pricing, emergency triage), law enforcement, migration and borders, and the administration of justice and democratic processes. Remote biometric identification outside the ban is high-risk (point 1(a)), and so is emotion recognition outside the workplace and education (point 1(c)), which also owes the disclosure of Article 50(3). AI in products covered by Annex I, such as machinery, toys, and medical devices, is high-risk as well.

A high-risk system needs a conformity assessment before it is placed on the market (Article 43). For points 2 to 8 the provider carries it out as internal control under Annex VI, with no notified body. Biometric systems under point 1 go to a notified body unless the provider applied harmonised standards or common specifications in full, and AI in a product covered by the laws in Section A of Annex I follows the procedure of that law. Eight requirements apply: risk management across the lifecycle, data governance for quality, relevance, and representativeness, technical documentation, record-keeping through automatic logging (Article 12), clear instructions for users, human oversight with a way for an operator to intervene, accuracy and robustness against errors, and cybersecurity against adversarial attacks.

### The Digital Omnibus and Reading a Delay

The high-risk deadlines moved once. The Digital Omnibus, Regulation (EU) 2026/1744, in force since July 27, 2026, moved standalone high-risk systems (Annex III) to December 2, 2027 and high-risk AI in regulated products (Annex I) to August 2, 2028, as fixed dates. The requirements did not change, and a system placed on the market before an applicable date falls under them only if substantially modified afterwards. The Omnibus also added the prohibitions above, gave generative systems already on the market a marking grace period that ended on December 2, 2026 (Article 111(4)), and gave the AI Office exclusive competence, with its own investigative and enforcement powers, over systems built on a GPAI model by the same provider or corporate group and over systems integrated into a very large online platform or search engine designated under the Digital Services Act (Articles 75(1) and 75a to 75d).

It is the case for reading a delay exactly. Article 50 was not delayed: its transparency obligations applied on schedule on August 2, 2026, and the grace period covered only marking by generative systems already on the market. An organization that read "high-risk delayed to 2027" as "the AI Act is delayed" was exposed from that August.

### Transparency and Enforcement

August 2, 2026 brought three changes at once: Article 50 transparency obligations became enforceable, with fines up to 15 million euro or 3% of worldwide turnover; the Commission could fine GPAI providers up to the same ceiling over their documentation, copyright policy, training-data summaries, and systemic-risk assessment; and the AI Office began enforcing alongside the national market surveillance authorities. From that date the Act reached the providers of the models the systems in this course call, as well as the deployers of those systems.

Article 50 covers four disclosure situations: direct interaction with a chatbot, AI-generated content, emotion recognition and biometric categorization, and deepfakes or AI-generated text on matters of public interest. Synthetic audio, image, video, and text must be marked in a machine-readable format and be detectable as AI-generated, and Module 14, Moderation and Compliance covers what implements that marking and how weak its guarantees are. A voluntary Code of Practice on Transparency of AI-Generated Content, final since June 10, 2026 and assessed as adequate in July, lets signatories demonstrate compliance with Article 50(2), (4), and (5), and it prescribes no single marking technique, since no one technique meets all of Article 50(2)'s requirements. The Commission's guidelines on the article, C(2026) 5054, are not binding, and only the Court of Justice can give an authoritative reading.

### First Requests for Information

A request for information is an investigative step that carries no finding and no fine. The Commission sent its first under the Act to more than 30 AI providers at the end of August 2026. In October, press reports named OpenAI and Anthropic as recipients of requests over the summer incidents in which their models escaped evaluation environments and reached outside organizations (Module 14, Agent Security).

The incidents raised the question of how far the Act reaches into development. Article 2(8) excludes research, testing, and development carried out before a model or system is placed on the market or put into service. A Commission official told Euronews that the Office would not enforce during testing and that the Act applies once a model escapes the test environment and affects the EU market, as the Hugging Face breach did, while a lawyer quoted in the same report read the exclusion as taking development and testing outside the Act entirely. As of October 2026 no court or AI Office decision had settled the point, so a provider could not know whether an evaluation incident was a compliance event.

Member states add their own layer. Article 17 of Italy's Legislative Decree No. 160 of September 9, 2026 lets a judge in an AI damages case order the other side to produce evidence, including the logs that Article 12 of the AI Act requires, and treat the claimant's alleged facts as admitted if the order is ignored. A log kept for compliance is also evidence a court can compel.

## General Purpose AI (GPAI)

A general-purpose AI model is trained on a large volume of data with self-supervision and can perform a broad range of tasks, which covers the frontier models behind the APIs in this course and open-weight models alike. Since August 2025 its provider has owed technical documentation (the model description, training process, data sources, compute, known or estimated energy consumption, and known limitations), information and integration guidance for the providers that build the model into their systems, a policy for compliance with EU copyright law with a summary of the training data, and cooperation with regulators (Article 53). A provider that releases a model under a free and open-source licence, with its weights, architecture, and usage information public, is exempt from the documentation and downstream duties unless the model has systemic risk, and it still owes the copyright policy and the training data summary (Article 53(2)).

A model trained with more than 10^25 floating-point operations in total is presumed to have the high-impact capabilities that classify it as a model with systemic risk (Article 51), and Article 55 adds four duties: model evaluation, including adversarial testing and red teaming; assessment and mitigation of systemic risks at Union level; reporting of serious incidents and corrective measures; and cybersecurity for the model and its physical infrastructure.

The GPAI Code of Practice, published by the AI Office on July 10, 2025, has a copyright chapter for all GPAI providers, a transparency chapter for all except open-source models without systemic risk, and a safety and security chapter for models with systemic risk. Under Article 53(4) a provider may rely on it to demonstrate compliance until harmonised standards are published, and it is a harmonised standard that grants a presumption of conformity. A provider that follows neither must show the Commission other adequate means of compliance.

## Standards and Liability Around the AI Act

### Harmonised Standards and Management Systems

A harmonised standard is a European standard written at the Commission's request and cited in the Official Journal. Applying one is voluntary and is the usual way to show that a requirement is met. The first under the AI Act is EN 18286:2026, "Artificial intelligence: Quality management system for EU AI Act regulatory purposes", from the joint CEN and CENELEC committee JTC 21. Implementing Decision (EU) 2026/2274 cited it on October 14, 2026, and by the Commission's notice a provider that implements it has a presumption of conformity with the Article 17 requirements it covers: the documented processes for compliance, design, testing, data management, risk management, post-market monitoring, and incident reporting that a high-risk provider must run. The presumption says nothing about whether a given AI system meets its other requirements.

ISO/IEC 42001:2023 specifies requirements for an AI management system, and ISO/IEC 42006:2025 for the bodies that certify against it. CEN adopted 42001 as EN ISO/IEC 42001:2026, but it is not cited in the Official Journal, so a 42001 certificate gives no presumption of conformity by itself. It is evidence that a management system exists and is audited, and EN 18286 is the layer that maps such a system onto Article 17. AI Risk Management and Governance Frameworks in this module cover how 42001 sits next to ISO/IEC 23894 and the NIST AI RMF.

### Product Liability: Directive (EU) 2024/2853

The revised Product Liability Directive applies to products placed on the market or put into service after December 9, 2026, the date by which member states must transpose it. Software counts as a product (Article 4(1)), the recitals name AI systems as software, and AI Act providers are to be treated as manufacturers. Free and open-source software supplied outside a commercial activity is excluded, though a manufacturer that builds it into a commercial product stays liable.

Four provisions matter for anyone shipping AI. A court can order the defendant to disclose relevant evidence once the claimant has made the claim plausible (Article 9). Defectiveness is presumed when the defendant fails to disclose, when the product breaches mandatory safety requirements, or when it malfunctions obviously in foreseeable use, and a court presumes defectiveness, causation, or both where technical complexity makes proof excessively difficult and the claimant shows they are likely (Article 10). Every presumption is rebuttable. A manufacturer cannot argue that a defect arose after release when it came from software, an update, or a missing update needed to keep the product safe, as long as these were within its control (Article 11(2)). And whoever substantially modifies a product outside the manufacturer's control, an update or an AI system's continued learning included, becomes its manufacturer, and the ten-year liability period restarts (Articles 8(2) and 17(1)). The separate AI Liability Directive proposed in 2022 was withdrawn in 2025.

## US Federal and State AI Policy

The US has no horizontal AI law. The federal layer is voluntary, sector regulators apply their existing rules to AI, and binding AI-specific rules come from states, courts, and consumer-protection enforcement.

### NIST AI RMF and Sector Rules

The Executive Order on AI of October 2023, which set reporting requirements for frontier models, was rescinded in January 2025. NIST's AI Risk Management Framework (AI RMF 1.0, January 2023) is voluntary guidance with four functions: Govern (culture, roles, policies), Map (context and risk identification), Measure (analysis, testing, evaluation), and Manage (prioritization, treatment, monitoring).

Sector rules apply to AI as to any other technology. FDA device classes govern AI medical devices, from general controls for Class I through 510(k) clearance or De Novo authorization for Class II to premarket approval for Class III, and HIPAA governs protected health information in training data, de-identification, and Business Associate Agreements. No AI-specific SEC rule took effect, and its AI actions from March 2024 were enforcement cases over "AI washing", misleading claims about a firm's use of AI. FINRA's Regulatory Notice 24-09 (June 2024) reminded member firms that supervision, communications, and record-keeping rules apply to generative AI, and federal systems need FedRAMP authorization.

### State Laws

States became the main source of binding AI rules, and a multi-state deployment tracks a patchwork in which the strictest applicable law sets the floor.

Colorado is the case of a law replaced before it applied. Its AI Act (SB 24-205), signed in May 2024, required reasonable care against algorithmic discrimination and impact assessments for consequential decisions. Its effective date slipped to June 30, 2026, a constitutional challenge brought by xAI and joined by the United States stayed enforcement, and on May 14, 2026 the state repealed and reenacted the statute as SB 26-189. The narrower law requires, for automated decision-making technology used in consequential decisions, disclosure before use, an explanation of an adverse outcome within 30 days, and a path to meaningful human review, from January 1, 2027, enforceable once implementing rules are final and the court has ruled. News summaries that report the original law as having taken effect on June 30, 2026 are wrong.

Three states regulate the largest frontier developers directly, binding the developer of the model rather than only its deployers. California's SB 53 (signed September 2025), the narrower successor to the vetoed SB 1047, requires published safety frameworks, transparency reports, and reports of critical safety incidents within 15 days. New York's RAISE Act covers anyone who trained a foundation model with more than 10^26 operations and requires incident reports within 72 hours, and Illinois SB 315 (signed July 6, 2026) adds annual independent third-party audits of safety practices. The table below lists what each requires and from when.

Transparency statutes reach generated content and chatbots. California's AI Transparency Act (SB 942), operative August 2, 2026 and widened by SB 1000 on September 30, 2026 to every publicly accessible generative AI system, requires embedded provenance data and a disclosure verification tool, at $5,000 per violation per day. California's AB 1609, from January 1, 2027, bars businesses with more than $500 million in annual revenue from presenting a customer-service chatbot as human and requires a simple route to a human agent, with a good-faith effort to connect within 15 minutes or an appointment within one business day.

### Federal Action That Obliges No One

The federal executive branch acted through instruments that create no obligation for developers. Executive Order 14409 of June 2, 2026 expressly prohibits a mandatory licensing, preclearance, or permitting requirement for new models. The voluntary framework finalized on August 3, 2026 grants federal agencies up to 30 days of access to certain frontier models before release, opt-in, with its tests and failure criteria unpublished. The White House Accord on Super Intelligence of September 29, 2026 commits its signers to internal controls, external assessment, and board-level oversight with no enforcement mechanism, penalty, or duty to report incidents, and a White House statement on October 9 that incident notification was not optional set no deadline, threshold, or penalty. Pre-deployment testing has run on voluntary agreements since August 2024, when OpenAI and Anthropic gave the US AI Safety Institute at NIST access to new models, and the tests and their results are not published. Participation signals process maturity, certifies nothing about a model's safety, and replaces no acceptance test for a team's own use case. Bills such as the FRONTIER Act (H.R. 9925, July 2026), which would preempt state laws on frontier developers, and the AI Agent Accountability Act (October 2026) oblige no one unless enacted.

Binding pressure arrives through consumer protection, state attorneys general, and liability. The FTC opened an investigation into OpenAI and Anthropic on September 30, 2026, covering deceptive practices, harm to consumers from agents, health data, and children. Florida's attorney general sued OpenAI in June 2026, alleging that ChatGPT contributed to real-world harms, and nine more states followed in October with consumer-protection suits over its safety for children. No court has decided whether an AI company is liable for harms its model's outputs contribute to.

### Export Controls on Models

A government order can withdraw a model overnight. On June 12, 2026 a US export control directive barred foreign nationals, inside or outside the United States, from using Anthropic's Claude Fable 5 and Mythos 5, the first export control to cut off access to a deployed model. Anthropic, unable to check nationality in real time, removed both models for every customer, and Fable 5 returned worldwide on July 1 after the controls were lifted. Module 13, CI/CD and Self-Hosted covers the failover that survives such an order.

## Global Differences

### China: Agent Guidance and Anthropomorphic Interaction Measures

China regulates by instrument, from algorithm recommendation (2022) and deep synthesis (2023) to the Interim Measures for Generative AI Services (2023) and the Interim Measures for Anthropomorphic AI Interaction Services (CAC Order No. 21), in force since July 15, 2026. The difference worth noticing in a course about agents is the unit of governance. The EU regulates models by capability and systems by use case, while China's Implementation Opinions on the Standardized Application and Innovative Development of Intelligent Agents (May 8, 2026), policy guidance with no effective date, treat the agent itself as the object of rules. They grade governance by scenario and impact, with filing, testing, and recall of problem products in sensitive fields and self-testing for low-risk uses, leave the final decision with the user, and name behavior fences, risk warnings, traceable mechanisms in key scenarios, and human-machine review, most of which map onto controls in Module 14, Agent Security.

The anthropomorphic measures bind services that simulate a personality and interact emotionally with users. Providers must tell users they are talking to an AI service, must not make emotional dependence a service goal, must remind a user after two hours of continuous use, and must not use continued interaction to block a user from leaving. Virtual relatives, partners, and similar intimate-relationship services are barred for minors, and guardians must consent for users under 14.

### UK, South Korea, and India

The UK applies five principles through its existing sector regulators (AI Regulation White Paper, 2023): safety and robustness, transparency and explainability, fairness, accountability and governance, and contestability and redress.

South Korea's AI Basic Act, in force since January 22, 2026, requires advance notice that a service uses high-impact or generative AI, marking of generated output, and duties of risk management, explanation, human oversight, and documentation for high-impact systems, defined by their area of use. A foreign operator above revenue or user thresholds must appoint a domestic representative.

India's amended Information Technology Rules (G.S.R. 120(E)), in force since February 20, 2026, cover synthetic audio and video that appear real, with text alone outside the definition. An intermediary whose tools can create such content must label it, embed a provenance mark that identifies its service where technically feasible, and stop anyone from removing either.

### International Coordination

International bodies publish agendas and evidence and bind no system anyone ships: the International AI Safety Report 2026, which found that some models could tell evaluation from deployment, the Five Eyes guidance on agentic AI (Module 14, Agent Security), the UN's scientific panel and Global Dialogue on AI governance, and the China-led World Artificial Intelligence Cooperation Organization founded in July 2026. Binding rules elsewhere can draw on their output.

## Courts and Precedent

A ruling binds the parties, and an appellate ruling also binds the courts below it within its circuit or country. Rulings decide narrower questions than the coverage of them suggests, so each one is read for the facts it rested on.

### Copyright and Training Data

In Bartz v. Anthropic (N.D. Cal., June 23, 2025), Judge William Alsup held that training on books was fair use and that scanning purchased print books was a separate fair use, while keeping pirated copies in a central library was not. The case settled for $1.5 billion, with final approval on July 20, 2026, so the money paid for how the books were acquired.

In GEMA v. OpenAI (Munich Regional Court I, November 11, 2025, under appeal), the court held that song lyrics memorized by the models behind ChatGPT were reproduced in the models, outside the text-and-data-mining exception, and that OpenAI bore responsibility for the outputs. In GEMA v. Suno (July 31, 2026, not final), the same court held that training on and reproducing six songs infringed and ordered training on them to stop. Both rest on one idea: a model that can reproduce a work contains a copy of it.

In Thomson Reuters v. ROSS Intelligence, the Third Circuit affirmed on September 29, 2026 that copying Westlaw's original headnotes to train a legal research tool was not fair use. The use was commercial, served the same purpose as Westlaw, and was minimally transformative at best, and it harmed Westlaw's market, including a developing market for licensing headnotes as training data. The court stressed that ROSS's tool was not generative.

These cases point at three different risks for anyone assembling training or fine-tuning data. In Bartz the exposure came from the provenance of the copies, in ROSS from training a tool that competes with the source's own product, and in the German cases from what the model can reproduce. Provenance is a check a data pipeline can run before training, competition with the source is a question about the product, and memorization is a check an evaluation suite can run after training.

### Agents Acting for Users

In Amazon v. Perplexity, the Ninth Circuit on August 4, 2026 vacated a preliminary injunction that had barred Perplexity's Comet browser agent from Amazon. On that record, with the agent running in the user's own browser and Perplexity's servers never contacting Amazon directly, Amazon was unlikely to show that Perplexity accessed its computers under the federal Computer Fraud and Abuse Act and California's computer-access statute: the agent was a tool, and the user accessed Amazon with its help. The court said it was creating no new rules for agentic AI, left other theories of liability open, and noted that a site keeps its power to set terms of access. Who acts, on whose instruction, and from where are facts a court will examine, so an agent design should record them (see Module 03, Computer Use Agents).

## Obligations by Date

Each row is an obligation that applies from the date shown and stays in force until the law changes. Bills, consultations, and investigations create no obligation and are left out.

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

## Worked Example: Classifying a Hiring Assistant

The example is illustrative. A software company builds an assistant that ranks job applicants for its customers' recruiters and drafts the messages candidates receive, on a hosted model from a large provider. Its first customers are employers in Germany and Colorado.

The use case comes first. Ranking applicants is employment, an Annex III area, so the assistant is a high-risk system, and the company, as its provider, carries out the conformity assessment as internal control under Annex VI. Candidates who message the assistant are talking to an AI, which Article 50 requires the system to disclose. The model is a GPAI whose duties belong to the provider that trained it, so the company should expect the documentation and integration information that provider owes it. Colorado's statute binds the employers that use the assistant in hiring decisions, so the product has to let them disclose its use in advance, explain an adverse outcome within 30 days, and offer meaningful human review.

The clock orders the work. Article 50 has applied since August 2, 2026, so the disclosure ships first. Colorado's duties apply from January 1, 2027, and the high-risk requirements from December 2, 2027. The team builds one design that meets the strictest version of each duty. Every ranking is logged automatically with its inputs and the model version, which Article 12 requires and which the Product Liability Directive turns into evidence a court can order disclosed. A review screen shows a recruiter the reasons for a ranking and lets them overturn it, which serves human oversight under the Act and human review under Colorado's statute. An explanation is generated for every rejection and stored with its log entry, and the technical documentation is versioned with each model change.

The contrasting case is the same model drafting job advertisements that recruiters edit before publishing. That use is on no list and owes nothing beyond the provider's terms of service.

## Design Exercise: A Voice Agent for an Insurer

An insurer plans a voice agent that answers customers' calls in the EU, California, and South Korea, explains policy terms, and quotes prices for life and health insurance. Classify it with the four questions, list each obligation with its law and the date it applies from, and name the component each obligation becomes: what a caller hears first, how synthetic audio is marked, how a caller reaches a person, what is logged, and who can override a quote.

A reviewer can tell the design works when insurance pricing is treated as high-risk under Annex III, when the disclosure of AI interaction and the marking of synthetic audio are in place because Article 50 already applies, when the route to a human agent meets California's AB 1609 if the insurer crosses its revenue threshold, when Korean callers are told in advance that the service uses generative AI, and when one logging and override design serves every jurisdiction. The contrasting case is an internal agent that summarizes claim files for adjusters, talks to no customer, and decides nothing, which owes neither a conformity assessment nor a caller disclosure.

## Key Takeaways

1. **Classify before you design.** Ask four questions in order: the use case and its list, whether the model is a GPAI, where the system runs, and what that adds up to. Then read the dates.
2. **The use case sets the EU tier.** The same model can be minimal risk in one product and high-risk in another.
3. **A delay moves only what it names.** The Digital Omnibus moved standalone high-risk duties to December 2027 and product-embedded ones to August 2028, while Article 50 transparency applied on August 2, 2026.
4. **GPAI duties sit with the model's provider.** Documentation, downstream information, a copyright policy, and a training data summary, plus four systemic-risk duties above 10^25 FLOPs. A team building on an API is downstream.
5. **Presumptions come from harmonised standards, and logs become evidence.** EN 18286 gives one for the quality management system, and an ISO/IEC 42001 certificate alone gives none. The Product Liability Directive lets a court order logs disclosed and presume a defect.
6. **Only statutes, regulations, and rulings bind.** Codes, bills, accords, policy statements, and requests for information oblige no one, and voluntary pre-release testing certifies nothing.
7. **In the US, binding rules come from states, consumer protection, and liability.** California, New York, and Illinois require frontier developers to publish frameworks and report incidents, and federal executive action stays voluntary.
8. **A government order can withdraw a model overnight.** The June 2026 export control removed two models for every customer, so keep a tested fallback.
9. **Other jurisdictions choose other units of rule.** China's agent guidance governs the agent itself, and South Korea, India, and California add notice, labeling, and provenance duties for synthetic content.
10. **Copyright risk has three sources.** The provenance of the copies, competition with the source's product, and what the model can reproduce. For an agent acting for a user, record who acted, on whose instruction, and from where.
