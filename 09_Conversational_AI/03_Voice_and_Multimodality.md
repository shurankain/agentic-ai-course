# Voice and Multimodality

Human communication is multimodal: we use voice with intonation, gestures, facial expressions, and show images. Conversational AI systems limited to text miss a vast layer of information. Multimodality refers to a system's ability to perceive and generate information through channels: text, speech, images, and video. This represents a qualitative leap in interaction naturalness.

## Voice Interface: From Sound to Meaning

### Philosophy of Voice Interaction

Voice is the most natural mode of communication. Children learn to speak long before they learn to write. Voice interaction frees the hands and eyes, allows communication during other activities, and makes technology accessible to people with disabilities.

Speech is linear and ephemeral: a spoken word cannot be "re-read." Voice conveys emotional context that text does not express. Speech perception speed is lower than reading speed, but voice does not require visual attention. Responses should be concise and structured. Important information is repeated. The system provides the ability to interrupt a long response. Pauses and intonation aid comprehension.

### Speech-to-Text

Speech recognition (ASR) has evolved from early systems with limited vocabularies to modern models with human-comparable accuracy. Modern systems work end-to-end: they accept an audio signal and generate text directly, without intermediate stages. Whisper by OpenAI is trained on hundreds of thousands of hours of speech and operates under conditions of noise, accents, and non-standard pronunciation.

Key characteristics: low Word Error Rate (WER): for modern systems, 2-5% on clean speech, comparable to human performance. In real-world conditions (noise, multiple speakers, specialized terminology), quality degrades.

Streaming ASR delivers results in real time as words are spoken. This is critically important for interactive systems: latency affects naturalness. Users expect a response immediately after finishing a phrase.

End-of-utterance detection is a non-trivial task. A pause may indicate completion of a thought or a moment of deliberation. Triggering too early interrupts the user. Triggering too late causes unnatural delays. A combination of acoustic features and language models is used.

### Text-to-Speech

Speech synthesis (TTS) is the inverse task: converting text into natural-sounding speech. Modern neural network systems have reached a level where synthesized speech is difficult to distinguish from a human recording.

High-quality synthesis includes:
- **Naturalness**: sounds human, without mechanical artifacts
- **Intelligibility**: words are pronounced clearly and understandably
- **Expressiveness**: conveys emotions and intonation
- **Controllability**: ability to control speed, tone, and style

Voice cloning from a short sample opens opportunities for personalization, the agent speaks in a voice chosen by the user or matching the brand. However, it creates risks of misuse: fraud and deepfakes.

Emotional synthesis conveys coloring: sad news sounds empathetic, happy news sounds upbeat, important warnings sound serious and insistent. This requires emotion markup in the text or automatic detection from context.

Prosody (rhythm, stress, and intonation) is critically important. Incorrect stress changes the meaning of a word; incorrect intonation turns a statement into a question. Modern systems learn from large corpora, but complex cases require manual annotation.

## The Native Speech-to-Speech Paradigm Shift (2024-2025)

### From Pipeline to Native Processing

The traditional voice agent architecture, ASR, then LLM, then TTS, is being disrupted by **native speech-to-speech models** that process and generate audio directly, without text as an intermediary.

**OpenAI Realtime API (launched October 2024, GA August 2025):** The first production API for native speech-to-speech interaction. Originally built on GPT-4o, it evolved into purpose-built audio models: `gpt-realtime` (August 2025) and `gpt-realtime-1.5` (February 2026) with improved instruction following, multilingual support, and tool calling. The model processes audio tokens directly: speech is not transcribed to text before processing. This enables:
- **~200-300ms latency**: no ASR/TTS overhead, the model reasons on audio directly
- **Natural prosody**: the model perceives and generates intonation, emphasis, emotion, and pauses
- **Voice style control**: choose from preset voices or define tone characteristics
- **Interruption handling**: native barge-in detection at the model level
- **WebSocket-based streaming**: persistent bidirectional connection for real-time conversation
- **MCP server support and image input**: added post-launch. This enables richer agent workflows

The API uses a **session-based model**: create a session with configuration (voice, instructions, tools), stream audio in, receive audio back. The model can use tools (function calling) mid-conversation. This enables voice-driven agents that book appointments, look up data, or control systems. Async tool calls allow long-running functions without blocking the conversation.

**GPT-Realtime-2 (May 7, 2026, GA):** The next generation brings GPT-5-class reasoning to voice interactions (as of late May 2026). Key advances: 128K context window (up from 32K), parallel tool calls with narration (the model explains what it is doing while tools execute), preambles during tool calls to maintain conversational flow, native MCP server support for agent tool access, and SIP phone calling for direct enterprise telephony integration. Pricing: $32/M input audio tokens, $64/M output audio tokens. **Case study:** Zillow deployed GPT-Realtime-2 for property inquiry calls: success rate increased from 69% to 95%.

**OpenAI Translate (May 7, 2026, GA):** Real-time speech translation API. 70+ input languages, 13 output languages. Pricing: $0.034/min. Designed for call centers and international business communication.

**Whisper Streaming STT (May 7, 2026, GA):** Streaming speech-to-text with sub-second latency. Pricing: $0.017/min at launch. By October, Microsoft's MAI-Transcribe-2 undercut it about tenfold (see below).

**Pricing (as of late May 2026):** `gpt-realtime-2`: $32/$64 per 1M audio tokens (~$0.04/$0.08 per minute). A cheaper `gpt-4o-mini-realtime-preview` variant existed during the beta period but was deprecated with the Realtime API Beta (May 12, 2026). No waitlist: available to all developers.

**Full duplex and the autumn price cuts (September and October 2026).** Three releases changed both the architecture and the arithmetic of a voice agent.

**GPT-Live-1** reached the API on September 10, 2026. It is full duplex: it listens and speaks at the same time instead of waiting for the end of a turn, which is what makes interruptions and backchannel sounds feel natural. It costs $0.05 per minute, and that price covers only the voice layer: the reasoning model behind it bills separately. A per-minute voice price is now half a cost model, and total cost per call needs both meters.

**Grok Voice 3.0**, released October 14 at $0.08 per minute, took the top of Artificial Analysis's speech-to-speech index at 86.9 against GPT-Live-1 at 83.2 and Gemini 3.8 Live at 82.6, while losing to OpenAI on noisy, accented support calls. A leaderboard lead and a win on your traffic are different questions, and voice has more of the second kind of variation than text.

At the bottom of the market, Alibaba's **Qwen-Audio 3.1** (September 25) cut speech-recognition prices by about 95%, synthesis by about 70%, and realtime by about 85%, and Microsoft's **MAI-Transcribe-2** priced transcription at $0.10 per audio hour (all vendor figures, as of October 2026). Transcription is close to free, which moves the cost of a voice agent almost entirely into reasoning and synthesis.

**Google Gemini Live (December 2024):** Google's real-time conversational API, built on Gemini's native multimodal capabilities. Processes audio, video, and text simultaneously: a user can talk while sharing their screen, and the model understands both streams. **Practical constraints:** The Live API uses a 128K token context window (not Gemini's headline 1M+), supporting roughly 60-85 minutes of audio before filling. Audio-only sessions default to 15 minutes (audio+video: 2 minutes), though context window compression enables longer sessions at the cost of discarding earlier context. Sessions can be resumed via resumption tokens (valid 24 hours). The 1M+ context applies to the standard (non-live) Gemini API for batch audio file processing. Pricing is dramatically lower than OpenAI: ~$0.50/1M audio input tokens on the paid tier.

**Anthropic Claude voice:** Claude processes audio input through transcription but excels at understanding the *content* of conversations, meeting recordings, and spoken instructions. While not natively speech-to-speech, Claude's strength is in deep reasoning about audio-derived content.

**Apple Siri AI (WWDC, June 9, 2026):** The most significant overhaul of Apple's voice assistant in 15 years. Siri AI is rebuilt from the ground up on a custom Google Gemini model under a multi-year deal worth approximately $1 billion per year. The architecture follows a three-tier privacy stack: queries are first processed by on-device Apple Foundation Models, then escalated to Private Cloud Compute (PCC) for more complex tasks, and finally routed to Gemini for the most demanding requests. Siri AI launches as a standalone app (text or voice input) alongside system-wide integration. The deal gives Google distribution across billions of Apple devices: the largest single AI distribution agreement to date.

**iOS 27 Extensions: the BYOAI moment:** iOS 27 introduces Extensions that let users select a third-party AI model as their default assistant. For the first time, Claude, Gemini, and ChatGPT can serve as the primary assistant on iPhone and iPad. This is the "Bring Your Own AI" paradigm: model choice becomes a user preference, not an IT policy decision. For AI providers, Apple's 2+ billion active devices represent the largest potential distribution channel. For architects, it means designing for a multi-model world where the same application may be accessed through different AI frontends. Apple itself is not building a frontier model. It is becoming a multi-model platform, validating the BYOAI approach.

### Impact on Voice Agent Architecture

The native speech-to-speech approach changes the architecture fundamentally:

**Traditional pipeline (still valid for many use cases):**
Audio, then ASR (Whisper), then Text, then LLM, then Text, then TTS, then Audio
- Latency: 600-2000ms total (optimized stacks with Deepgram STT + fast LLM + streaming TTS can approach sub-1s)
- Each stage adds error and latency
- But: transparent, debuggable, each component can be swapped

**Native speech-to-speech (2024+):**
Audio, then Multimodal LLM, then Audio
- Latency: 200-350ms (OpenAI Realtime ~250-300ms, Gemini Live ~280ms)
- Preserves prosody, emotion, speaker characteristics
- But: less transparent, harder to debug, higher API cost

**Hybrid approach (emerging best practice):**
Use native speech-to-speech for real-time conversation. Fall back to the pipeline for complex tasks requiring tool use or structured output. Use transcription in parallel for logging, analytics, and compliance.

## Voice Agent Architecture

### Voice Processing Pipeline (Traditional)

The traditional voice agent remains a pipeline of components, each contributing to latency and quality:

1. **Audio capture**: a microphone converts sound waves into a signal that is digitized. Microphone quality, acoustics, echo cancellation, and noise suppression affect the input signal.

2. **Speech recognition**: a model converts audio to text. Locally (fast, offline, resource-limited) or on a server (powerful models, network latency).

3. **Understanding and response generation**: text is passed to a language model that determines intent, extracts entities, and formulates a response. This is typically the most time-consuming part.

4. **Speech synthesis**: converting the text response to audio. Locally or on a server.

5. **Playback**: audio output to a speaker or headphones.

### Queue Management and Interruptions

In natural conversation, people do not wait for a turn to end before they start listening. The ability to interrupt the system during a response (barge-in) is critically important. This requires simultaneously listening to the microphone and playing the response, with an algorithm to determine whether the signal is user speech or echo. Upon detecting speech, the system stops playback and processes the new input.

Full-duplex communication: both participants speak simultaneously. This requires sophisticated processing to separate voices and understand how utterances relate to each other.

### Latency Optimization

Latency is the primary enemy of natural interaction. Latency exceeding 300-400 ms is perceived as unnatural and irritating. Total latency accumulates: audio capture (10-50 ms), server transmission (20-100 ms), speech recognition (100-500 ms), language model (200-2000 ms), speech synthesis (100-500 ms), transmission and playback (20-100 ms). The language model is often the bottleneck.

Minimization strategies:
- Streaming processing at all stages: begin synthesis without waiting for the complete response
- Caching frequent responses
- Smaller models for simple queries
- Prediction and pre-generation of probable responses
- Edge computing for local stages

## Computer Vision in Conversational Systems

### From Text to Multimodal Understanding

Vision-language models (VLMs) are models that perceive and analyze images and text simultaneously. By mid-2026, GPT-5.5, Claude Opus 4.8 (with high-resolution vision), and Gemini 3.5 Flash all took images as input. Users can describe a problem and show a screenshot of an error, a photo of a broken device, or a diagram. An agent capable of seeing analyzes visual information and provides accurate and relevant answers.

Typical scenarios: screenshot analysis for technical support, document recognition and processing, product identification from photos, chart and diagram analysis, design assistance.

### Understanding Visual Context

VLMs do not merely describe an image: they understand it in the context of the conversation. "What is this error?", the model understands that the screenshot shows an application window with an error message, reads the error text, understands the cause, and suggests a solution.

This requires multiple levels of understanding: low-level object and text recognition, mid-level interpretation of depicted content, and high-level comprehension of meaning in the context of the question. Modern VLMs handle all levels.

Understanding spatial relationships: "the button to the right of the input field," "the chart at the bottom of the screen," "the text above the image": these are natural for humans and are increasingly well understood by VLMs.

### Visual Content Generation

Modern AI systems can generate images. DALL-E, Midjourney, and Stable Diffusion create images from text descriptions. Integration into agents opens new possibilities: an agent describes a solution and draws a diagram; recommends a design and creates a prototype.

Image generation requires caution: models can create unwanted content, violate copyrights, or generate images of real people without consent. Filters and policies are necessary.

## Multimodal Agents

### Modality Integration

Multimodality pays off when the channels are integrated. A user explains a problem with words, then shows a screenshot, then asks by voice "do you see this button on the right?" The agent connects information from different modalities into a unified understanding.

Cross-modal reference resolution is the understanding of references between modalities. "This" refers to an object in the image. "As I already said" refers to text from a previous message. "Right here" refers to a location indicated by a gesture.

Modalities complement and reinforce each other: voice conveys urgency and emotion, an image shows what is difficult to describe in words, text precisely conveys code or a formula. A multimodal agent selects the most appropriate modality for each part of the response.

### Response Modality Selection

An intelligent agent selects the most appropriate modality for the situation. A voice question on the go: the response is voice-based and brief. Working at a computer with code: a text response with formatting.

Context determines the preferred modality: in a car: voice; when working with documents: text with copy capability; when discussing design, visual examples; when explaining a process, step-by-step images.

User preferences play a role. Some prefer reading, others prefer listening. Some perceive information better visually, others verbally. An adaptive agent learns the preferences of a specific user.

### Multimodal Memory and Context

Multimodal context is more complex to store and process. Images consume more memory. Audio requires transcription for search. Video is a combination of images and sound with temporal alignment.

Efficient compression: images are replaced with descriptions, retaining only key visual elements; audio is replaced with transcription annotated with emotions and intonation; video is reduced to key frames and summarization.

Preserving connections between modalities is important. "That photo I showed yesterday": the agent must understand which image is being referenced, even if it has been removed from the immediate context.

## MCP Integration for Voice Agents

Voice agents that perform real-world actions (booking appointments, querying databases, controlling smart devices) need tool access. MCP (Model Context Protocol) provides the standard interface for connecting voice agents to external capabilities.

**Architecture pattern:** The voice model (OpenAI Realtime, Gemini Live) receives audio, determines intent, and invokes MCP tools via function calling. Results flow back as audio responses. OpenAI's Realtime API added MCP server support directly. This enables voice-driven tool use without a separate orchestration layer.

**Voice-specific considerations for MCP tools:**
- **Latency budget:** Tool calls add latency to voice responses. Fast tools (local lookups, cached data) work well; slow tools (multi-step API chains) should use async patterns where the model continues speaking ("Let me look that up...") while the tool executes in the background.
- **Confirmation design:** Destructive actions triggered by voice require explicit spoken confirmation. The MCP tool should return a confirmation prompt rather than executing immediately: "I'll cancel your order for $150. Should I proceed?"
- **Result formatting:** MCP tool responses are typically structured data (JSON). The voice model must convert these into natural speech. Tools should return concise, speech-friendly summaries alongside structured data.
- **Error recovery:** When a tool fails, the voice agent cannot show an error dialog. Design MCP tools to return human-readable error explanations suitable for spoken delivery.

## Voice Interface Design Specifics

### Conversational Design for Voice

Voice interfaces require a distinct approach. What reads naturally may be difficult to perceive by ear.

**Brevity** is the key principle. Voice responses are shorter than text responses. Where text contains five points, voice limits to three. Long lists are broken into parts with confirmation: "Would you like to hear the remaining options?"

**Structure** aids comprehension: "I found three options. First... Second... Third..." Transitional phrases ("moving on," "on another note," "in conclusion") help orient the listener within the speech flow.

**Repeating important information** compensates for the ephemeral nature of speech. A phone number, address, or meeting time should be repeated or offered via text: "Ready to write it down? Your code is: 4-5-2-8. Again: 4-5-2-8."

### Error Handling in Voice Interfaces

Recognition errors are inevitable: unclear speech, background noise, and specialized terms absent from the vocabulary. The system handles uncertainty gracefully.

The re-prompting strategy is unobtrusive: "Did you say 'Moscow'?" for confirming critically important data. "Could you repeat that?" for unintelligible phrases. "If I understood correctly, you want to..." for paraphrasing complex requests.

Graceful degradation: if voice input fails, offer text input; if speech synthesis is unavailable, display text on screen; if the network is unstable, use offline models.

Explicit confirmations for critical actions: "You want to cancel an order totaling $150. Say 'yes' to confirm." Important and irreversible actions require explicit consent, possibly using a specific confirmation word.

### Voice Agent Persona

Voice creates a stronger impression of personality than text. Timbre, speech rate, intonation patterns, and vocabulary shape the perception.

Voice selection should match the tasks and brand: a medical assistant: calm, inspiring trust; a youth-oriented service, energetic and informal; a financial advisor, confident and professional.

Persona consistency matters. An agent should not suddenly change speech style or formality. If it introduced itself with humor, it should not become dry and official. The persona is deliberate and consistent.

Cultural adaptation goes beyond translation: speech rate, acceptable pauses, directness or indirectness of expression, and use of formal address vary between cultures and must be considered during localization.

## Safety and Ethics of Multimodal Systems

### Privacy Protection

Voice and images are biometric data. Voice identifies a person, reveals emotional state and medical conditions. Images contain faces, document numbers, and personal information in the background.

Minimizing data collection is the first principle. Collect only what is necessary, store for the minimum time, delete as early as possible. If a transcription suffices: do not store the audio. If extracted information suffices: do not store the image.

Transparency about data usage. Users must understand whether their voice is being recorded, whether photos are stored, and whether data is used for model training. Consent must be explicit and informed.

On-device processing where possible. Processing voice and images on the device minimizes transmission of sensitive data. Edge AI is becoming more powerful and enables complex tasks to be performed locally.

### Countering Misuse

Voice cloning opens opportunities for fraud: social engineering, spoofing voice authentication, and creating compromising content. The risk is not hypothetical: documented cases of CEO voice cloning for wire transfer fraud have caused millions in losses.

**EU AI Act implications:** two obligations with different dates. Emotion recognition through voice has been prohibited in workplaces and schools since February 2025, under the Article 5 list of prohibited practices. Labeling is newer: **Article 50 transparency took effect on August 2, 2026**, requiring AI-generated audio, including cloned voices, to be marked in a machine-readable format and detectable as AI-generated. Fines reach 15 million euro or 3% of worldwide turnover. This means any production voice agent must include disclosure mechanisms: watermarking, explicit announcement ("This is an AI-generated voice"), and metadata tagging.

**Detection techniques:** Watermarking embeds invisible markers in synthesized audio that allow origin determination and provenance tracking, standards include C2PA (Coalition for Content Provenance and Authenticity) for media authenticity. Read Module 14, Moderation and Compliance before relying on either: a watermark degrades under editing and C2PA metadata disappears on re-encoding, so both are boundary controls rather than a record of what your own system produced. Deepfake audio detectors analyze spectral features, prosody patterns, and artifact signatures that distinguish synthetic speech from natural speech. Production approaches combine both: watermark-based detection (fast, reliable for known generators) and neural classifiers (slower, but detect unknown generators). Liveness detection in voice authentication systems uses challenge-response techniques (asking the user to repeat a random phrase) to defeat replay attacks with cloned audio.

Visual content moderation prevents generation and processing of unwanted material. Input filters block problematic content before processing. Output filters verify generated images.

### Accessibility and Inclusivity

Multimodal interfaces must account for user diversity. A voice interface is useless for deaf users; a visual interface is useless for blind users. A well-designed system offers alternatives.

Alternative text for images, subtitles for audio, and the ability to switch between modalities are elements of accessible design. The agent asks about preferences and adapts to the user's capabilities.

Accounting for speech diversity is especially important. Accents, dialects, speech impairments, and atypical speech rates: recognition systems must work for all users, not only for those who speak "standard" language. Bias in training data leads to bias in the system.

## Voice Agent Market Structure (2026)

The voice agent market has organized into four tiers (as of mid-June 2026): full-stack quality providers, orchestration middleware, developer frameworks, and enterprise telephony. Each serving different needs and price points. The market is growing rapidly: projected $2.4B (2026) to $47.5B (2034).

| Tier | Provider | Pricing | Latency | Best For |
|------|----------|---------|---------|----------|
| **Full-Stack** | ElevenLabs | Premium | <100ms (Flash v2.5) | Highest rated voice quality in blind tests, 70+ languages, custom brand voices, voice cloning |
| **Orchestration** | Vapi, Retell AI | $0.05-0.13/min | ~200ms | **Vapi:** 1B+ cumulative calls, 1-5M/day, $500M valuation (Series B, May 2026). 14+ TTS providers |
| **Developer Framework** | LiveKit | $0.004/min audio | Varies | Open-source core, up to 80% cheaper at scale, on-premise possible |
| **Enterprise Phone** | Bland AI | $0.07-0.12/min | ~200ms | Up to 1M parallel calls, SOC2/GDPR/HIPAA, enterprise telephony |

**Cost comparison across the stack.** Absolute per-minute rates move with every provider release, so read this as a shape rather than a price list, and check the table above against current rate cards before committing.

Take a self-assembled open-source stack, meaning LiveKit with Whisper and an open text-to-speech model, as the unit. An enterprise telephony provider with compliance guarantees runs roughly 2 to 3 times that. A managed orchestration layer such as Vapi runs roughly 2 to 4 times, depending on which speech-to-text and text-to-speech engines you configure underneath it. A native speech-to-speech API ran roughly 4 to 8 times through the summer, and you were paying for the removal of the transcription hop rather than for the audio itself. A premium full-stack voice provider sits at the top and prices on voice quality.

One row of that shape broke in October 2026, which is the reason to write cost models this way: the break is visible. GPT-Live-1's voice layer at $0.05 per minute and Grok Voice 3.0 at $0.08 sit at about 1 to 3 times the self-assembled unit. The catch is the second meter: both bill the reasoning model separately, so the full cost of a native call still lands above the unit once reasoning is added, by an amount that depends on how much the agent thinks per turn. Compare total cost per resolved call, never voice-layer price against a stack whose price already includes the model.

The rest of the range has held at about an order of magnitude across several rounds of price cuts even as every absolute figure in it changed. Three factors decide where you land: voice quality requirements, where premium providers lead in blind tests; volume, where a self-assembled stack wins once you are large enough to operate it; and compliance, where the enterprise telephony vendors earn their premium through certification rather than technology.

**Unit economics comparison, with illustrative inputs:** if a human contact-center agent costs $15-40 per resolution and a voice AI agent $0.50-2.00, the gap is 7.5x to 80x, before counting the cases the AI escalates and the cost of its errors. The hybrid model (AI for routine, human for complex) follows from that arithmetic, consistent with the Klarna case study pattern. See Module 18, Enterprise AI Adoption for production case studies.

**Cost optimization thresholds:** Below 10K minutes/month, use a managed orchestration service (Vapi). Above 50K minutes/month, a custom stack built on LiveKit becomes cost-effective. The crossover point is 30-50K minutes/month: evaluate build effort vs managed pricing.

**Retell AI** deserves special mention for its **emotion detection** capability, detecting frustration, satisfaction, and confusion in real-time from voice signals. This enables automated escalation to human agents based on emotional state, not just explicit requests for help.

---

## Key Takeaways

Multimodality is the natural direction of AI agent evolution. Human communication is inherently multimodal; restricting it to text impoverishes the interaction.

Native speech-to-speech is a paradigm shift. OpenAI Realtime API (now at GPT-Realtime-2 with GPT-5-class reasoning, 128K context, and MCP support) and Gemini Live process audio directly: no ASR/TTS pipeline needed. 200-350ms latency enables truly natural conversation. The traditional pipeline remains valuable for debugging, compliance, and complex workflows.

Voice now has two meters. Full-duplex models such as GPT-Live-1 ($0.05 per minute) and Grok Voice 3.0 ($0.08) price the voice layer separately from the reasoning model behind it, and transcription has fallen close to free, so compare total cost per resolved call rather than per-minute voice prices (as of October 2026).

Voice interfaces require a fundamental rethinking of design. Brevity, structure, error tolerance, and natural interruptions distinguish voice interaction from text interaction. Latency is a critical factor: hundreds of milliseconds determine the difference between a natural conversation and an irritating wait.

Vision-language models open new scenarios. Showing instead of describing, seeing context that cannot be conveyed in words, and combining visual and textual information expand agent capabilities.

Modality integration matters more than modality availability. A multimodal agent connects information from different channels into a unified understanding, selects the appropriate modality for responses, and maintains cross-modal context.

Safety and ethics gain a new dimension. Voice and images are biometric data requiring special protection. Voice cloning and deepfake technologies create risks of misuse. Accessibility and inclusivity require support for alternative modalities.

The platform landscape shifted dramatically in June 2026. Apple's Siri AI rebuild on Gemini and iOS 27 Extensions enabling third-party AI assistants mark the transition to a multi-model world where users choose their AI, not platforms.

Technical challenges: minimizing latency, operating in noisy conditions, adapting to accents and speech styles, and efficiently storing and retrieving multimodal context. Solving these challenges determines the quality of user experience.
