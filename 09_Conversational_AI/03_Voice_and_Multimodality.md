# Voice and Multimodality

Human communication is multimodal: we use voice with intonation, gestures, facial expressions, and show images. Conversational AI systems limited to text miss a vast layer of information. Multimodality refers to a system's ability to perceive and generate information through channels: text, speech, images, and video. Each added channel carries information the others cannot.

## Voice Interface: From Sound to Meaning

### Philosophy of Voice Interaction

Voice is the most natural mode of communication. Children learn to speak long before they learn to write. Voice interaction frees the hands and eyes, allows communication during other activities, and makes technology accessible to people with disabilities.

Speech is linear and ephemeral: a spoken word cannot be "re-read." Voice conveys emotional context that text does not express. Speech perception speed is lower than reading speed, but voice does not require visual attention. Responses should be concise and structured. Important information is repeated. The system provides the ability to interrupt a long response. Pauses and intonation aid comprehension.

### Speech-to-Text

Speech recognition (ASR) has evolved from early systems with limited vocabularies to modern models with human-comparable accuracy. Modern systems work end-to-end: they accept an audio signal and generate text directly, without intermediate stages. OpenAI's Whisper (Radford et al., arXiv 2212.04356, 2022) was trained on 680,000 hours of multilingual speech and copes with noise, accents, and non-standard pronunciation.

On clean read speech the error rates are low: Whisper large-v2 reached a word error rate (WER) of 2.7% on LibriSpeech test-clean without training on that dataset. In real-world conditions, with noise, overlapping speakers, and specialized terminology, quality degrades, so measure WER on recordings from your own domain.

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

## Native Speech-to-Speech Models

### From Pipeline to Native Processing

The traditional voice agent architecture runs ASR, then an LLM, then TTS. **Native speech-to-speech models** process and generate audio directly, with no text in between.

OpenAI's Realtime API was the first widely used example: a public beta in October 2024, built on GPT-4o, and general availability in August 2025 with a purpose-built `gpt-realtime` model, remote MCP server support, image input, and phone calls over SIP. Google's Gemini Live API applied the same idea from December 2024. Processing audio as audio enables:
- **Lower latency**: no transcription and synthesis hops between the user and the model
- **Natural prosody**: the model perceives and produces intonation, emphasis, emotion, and pauses
- **Voice style control**: preset voices or described tone characteristics
- **Interruption handling**: barge-in detection at the model level
- **Persistent streaming connections**: one bidirectional connection for the whole conversation

These APIs use a **session-based model**: create a session with configuration (voice, instructions, tools), stream audio in, receive audio back. The model can call tools mid-conversation, which enables voice-driven agents that book appointments, look up data, or control systems, and asynchronous tool calls let a long-running function finish without blocking the conversation.

### Full Duplex and the Second Meter

Turn-based voice models wait for the end of an utterance before answering. Full-duplex models listen and speak at the same time, which is what makes interruptions and backchannel sounds such as "mm-hm" feel natural. OpenAI's GPT-Live-1, a full-duplex model, reached the API in September 2026 with a per-minute price for the voice layer alone, while the reasoning model behind it and its tool calls were billed separately. A per-minute voice price is therefore half a cost model, and the cost of a call needs both meters (see Buying a Voice Stack below).

Leaderboards for voice models turn over fast and measure something narrower than your traffic. In October 2026 xAI's Grok Voice 3.0 took first place on Artificial Analysis's speech-to-speech index while trailing GPT-Live-1 on a test of support calls with accents, background noise, and interruptions (71.6% against 74.5%, by xAI's own figures), and within weeks another model led the index. Voice varies more across accents, microphones, and line quality than text varies across prompts, so evaluate on recordings of your own calls.

### Session Limits

A realtime session has limits of its own, separate from the model's headline context window. Google's documentation for the Gemini Live API, for example, limited a session without context compression to 15 minutes of audio, or 2 minutes of audio with video. Compression extended a session indefinitely by discarding earlier context, and resumption tokens let a client reconnect within 2 hours. Design for reconnection and for what the agent forgets when its context is compressed, and keep collected slots and commitments outside the session (Module 09, Dialog Management).

### Impact on Voice Agent Architecture

The native speech-to-speech approach changes the architecture:

**Traditional pipeline (still valid for many use cases):**
Audio, then ASR, then Text, then LLM, then Text, then TTS, then Audio
- Each stage adds error and latency, and the end-to-end delay is the sum of the stages (see Latency Optimization below)
- But: transparent, debuggable, each component can be swapped

**Native speech-to-speech:**
Audio, then Multimodal LLM, then Audio
- Removes the transcription and synthesis hops, which brings response delay closer to the gaps of human conversation
- Preserves prosody, emotion, and speaker characteristics
- But: less transparent, harder to debug, and often a higher price per minute

**Hybrid approach:**
Use native speech-to-speech for real-time conversation. Fall back to the pipeline where you need control over each stage, such as a transcription model tuned to a domain vocabulary or a text-level guardrail before anything is spoken. Run transcription in parallel for logging, analytics, and compliance.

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

Latency is the primary enemy of natural interaction. Gaps between turns in human conversation are short: across ten languages, Stivers et al. (PNAS, 2009) measured a mean of about 200 ms, with the most common gap between 0 and 200 ms. For the network alone, ITU-T Recommendation G.114 treats one-way delay below 150 ms as transparent for most applications and advises against exceeding 400 ms in network planning. A voice agent's delay accumulates across audio capture, transmission, speech recognition, the language model, speech synthesis, and playback, and the language model is often the largest share. Illustrative stage budgets: capture 10-50 ms, transmission 20-100 ms, recognition 100-500 ms, model 200-2,000 ms, synthesis 100-500 ms, playback 20-100 ms.

Minimization strategies:
- Streaming processing at all stages: begin synthesis without waiting for the complete response
- Caching frequent responses
- Smaller models for simple queries
- Prediction and pre-generation of probable responses
- Edge computing for local stages

## Computer Vision in Conversational Systems

### From Text to Multimodal Understanding

Vision-language models (VLMs) are models that perceive and analyze images and text simultaneously. By early 2024 the frontier models of OpenAI, Google, and Anthropic all accepted images as input. Users can describe a problem and show a screenshot of an error, a photo of a broken device, or a diagram. An agent capable of seeing analyzes visual information and provides accurate and relevant answers.

Typical scenarios: screenshot analysis for technical support, document recognition and processing, product identification from photos, chart and diagram analysis, design assistance.

### Understanding Visual Context

VLMs do not merely describe an image: they understand it in the context of the conversation. "What is this error?", the model understands that the screenshot shows an application window with an error message, reads the error text, understands the cause, and suggests a solution.

This requires multiple levels of understanding: low-level object and text recognition, mid-level interpretation of depicted content, and high-level comprehension of meaning in the context of the question. A VLM has to get every level right, and an error at a lower level, such as a misread digit, carries into the answer.

Understanding spatial relationships: "the button to the right of the input field," "the chart at the bottom of the screen," "the text above the image": these are natural for humans, and VLMs handle them less reliably than reading text, so test them on your own screenshots.

### Visual Content Generation

Text-to-image models, from the DALL-E, Midjourney, and Stable Diffusion families of 2022 on, create images from text descriptions. Integration into agents opens new possibilities: an agent can describe a solution and draw a diagram, or recommend a design and create a prototype.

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

**Architecture pattern:** The voice model (OpenAI Realtime, Gemini Live) receives audio, determines intent, and invokes MCP tools via function calling. Results flow back as audio responses. OpenAI's Realtime API added remote MCP server support at general availability in August 2025. This enables voice-driven tool use without a separate orchestration layer.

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

On-device processing where possible. Processing voice and images on the device minimizes transmission of sensitive data, and on-device models can handle transcription and simple understanding locally, which keeps raw audio and images off the network.

### Countering Misuse

Voice cloning opens opportunities for fraud: social engineering, spoofing voice authentication, and creating compromising content. The risk is documented. In early 2024 an employee of the engineering firm Arup in Hong Kong made 15 transfers totaling HK$200 million, about US$25 million, after a video conference in which the executives were deepfakes. The Hong Kong government later described the conference as pre-recorded, with no real interaction.

**EU AI Act implications:** two obligations with different dates. Emotion recognition through voice has been prohibited in workplaces and schools since February 2025, under the Article 5 list of prohibited practices. Labeling is newer: **Article 50 transparency took effect on August 2, 2026**, requiring AI-generated audio, including cloned voices, to be marked in a machine-readable format and detectable as AI-generated. The fine ceilings differ by obligation: breaching the Article 5 prohibition costs up to 35 million euro or 7% of worldwide annual turnover, whichever is higher (Article 99(3)), and breaching the Article 50 transparency duties up to 15 million euro or 3% (Article 99(4)). A voice agent offered in the EU therefore needs disclosure mechanisms: an explicit announcement ("This is an AI-generated voice"), machine-readable marking of the audio, and metadata tagging.

**Detection techniques:** Watermarking embeds invisible markers in synthesized audio that allow origin determination and provenance tracking, standards include C2PA (Coalition for Content Provenance and Authenticity) for media authenticity. Read Module 14, Moderation and Compliance before relying on either: a watermark degrades under editing and C2PA metadata disappears on re-encoding, so both are boundary controls rather than a record of what your own system produced. Deepfake audio detectors analyze spectral features, prosody patterns, and artifact signatures that distinguish synthetic speech from natural speech. Production approaches combine both: watermark-based detection (fast, reliable for known generators) and neural classifiers (slower, but detect unknown generators). Liveness detection in voice authentication systems uses challenge-response techniques (asking the user to repeat a random phrase) to defeat replay attacks with cloned audio.

Visual content moderation prevents generation and processing of unwanted material. Input filters block problematic content before processing. Output filters verify generated images.

### Accessibility and Inclusivity

Multimodal interfaces must account for user diversity. A voice interface is useless for deaf users; a visual interface is useless for blind users. A well-designed system offers alternatives.

Alternative text for images, subtitles for audio, and the ability to switch between modalities are elements of accessible design. The agent asks about preferences and adapts to the user's capabilities.

Accounting for speech diversity is especially important. Accents, dialects, speech impairments, and atypical speech rates: recognition systems must work for all users, not only for those who speak "standard" language. Bias in training data leads to bias in the system.

## Buying a Voice Stack

Voice agent providers fall into four kinds, and the names in each kind change faster than the kinds themselves.

| Kind | What you buy | What it costs you | Dated examples (2026) |
|------|--------------|-------------------|-----------------------|
| **Full-stack voice providers** | Premium synthesis, voice cloning, custom brand voices | The highest per-minute price, set by voice quality | ElevenLabs |
| **Orchestration platforms** | A managed pipeline in which you choose the speech-to-text, model, and text-to-speech engines | A platform margin on top of each engine's price | Vapi, Retell AI |
| **Developer frameworks** | Open-source real-time media and agent plumbing that you run | Engineering and operations work, in exchange for the lowest unit cost at volume | LiveKit |
| **Telephony platforms** | Phone-network integration at scale with compliance certifications | A premium paid for certification and scale more than for technology | Bland AI |

**Compare total cost per resolved call.** Per-minute voice prices mislead in two ways. A native speech-to-speech price can cover only the voice layer while the reasoning model bills on its own meter: OpenAI priced GPT-Live-1's voice layer per minute in September 2026 and billed the model behind it separately. A stack assembled from open components has the opposite shape, with low unit prices and an engineering cost that appears in salaries instead of on an invoice. Transcription also fell close to free during 2026: on September 3, 2026, Microsoft launched MAI-Transcribe-2 at $0.10 per audio hour as a limited-time launch price (Microsoft AI, MAI-Transcribe-2 announcement). Cheaper transcription moved most of a voice agent's cost into reasoning and synthesis.

**Unit economics comparison, with illustrative inputs:** if a human contact-center agent costs $15-40 per resolution and a voice AI agent $0.50-2.00, the gap is 7.5x to 80x, before counting the cases the AI escalates and the cost of its errors. The hybrid model (AI for routine, human for complex) follows from that arithmetic, consistent with the Klarna case study pattern. See Module 18, Enterprise AI Adoption for production case studies.

**Build or buy.** The volume at which a self-assembled stack beats a managed platform follows from three numbers: the platform's per-minute margin over the raw engine prices, the monthly cost of the people who build and run the alternative, and your monthly call minutes. As an illustration, if the platform adds $0.05 per minute and running your own stack costs $10,000 a month in engineering time, the crossover sits at 200,000 minutes a month, and below it buying is cheaper. Re-run the calculation whenever a price changes, because the margin is the number that moves.

**Emotion detection.** Some platforms detect frustration or confusion from the voice signal and escalate to a person when they find it. In the EU emotion recognition is a regulated category, prohibited in workplaces and education and treated as high-risk elsewhere (AI Act, Article 5 and Annex III), so check where and on whom such a feature runs before switching it on.

---

## Key Takeaways

Human communication is multimodal, and an agent limited to text misses what voice, images, and video carry.

Native speech-to-speech models process audio directly, with no transcription or synthesis hop, which brings response delay toward the gaps of human conversation. The traditional pipeline remains valuable for control, debugging, and compliance, and a hybrid keeps a transcript in parallel.

Voice has two meters. Full-duplex models such as GPT-Live-1 (September 2026) priced the voice layer separately from the reasoning model behind it, and transcription fell close to free during 2026, so compare total cost per resolved call instead of per-minute voice prices.

Voice interfaces require a fundamental rethinking of design. Brevity, structure, error tolerance, and natural interruptions distinguish voice interaction from text interaction. Latency decides the experience: human turn gaps average about 200 ms, so a few hundred milliseconds separate a natural conversation from an irritating wait.

Vision-language models open new scenarios. Showing instead of describing, seeing context that cannot be conveyed in words, and combining visual and textual information expand agent capabilities.

Modality integration matters more than modality availability. A multimodal agent connects information from different channels into a unified understanding, selects the appropriate modality for responses, and maintains cross-modal context.

Safety and ethics gain a new dimension. Voice and images are biometric data requiring special protection. Voice cloning and deepfake technologies create risks of misuse. Accessibility and inclusivity require support for alternative modalities.

Realtime sessions have their own limits on length and context, so keep conversation state outside the session and design for reconnection.

Technical challenges: minimizing latency, operating in noisy conditions, adapting to accents and speech styles, and efficiently storing and retrieving multimodal context. Solving these challenges determines the quality of user experience.
