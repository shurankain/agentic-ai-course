# Multimodal Architectures: When LLM Sees the World

## Why Text Is Not Enough

Human understanding of the world is multimodal. We read text, see images, hear sounds, and all of this integrates into a unified picture. LLMs trained only on text exist in a "blind" world: they can reason about images but have never seen them.

Frontier models from the major labs can "see" and "hear", and many can also "speak" and "draw". This opens new applications: understanding documents with charts, analyzing medical scans, robot navigation, creative design assistance, real-time voice conversations, and image generation.

The field has shifted from "adapter-based" multimodality (bolting vision onto text models) to **native multimodality** (processing all modalities from the start in a unified architecture). This chapter covers the architectural solutions that make multimodal AI possible, from the foundational adapter approaches to native multimodal designs.

## Vision Encoders: How to Extract Meaning from Pixels

### Vision Transformer (ViT)

ViT (2020) showed that Transformers work for images no worse than CNNs.

Patchification: An image H x W x C is split into patches of size P x P. The number of patches equals H times W divided by P^2. For a 224x224 image with 16x16 patches, this yields 196 patches.

Linear projection: Each patch (flattened into a vector P^2 x C) is projected into an embedding of dimension D. The embedding z_i equals matrix E times flatten of patch i plus positional embedding E_pos for index i.

Transformer: Standard transformer layers process the sequence of patches.

CLS token: A special [CLS] token at the beginning aggregates information for classification.

Advantages of ViT: Scales better than CNNs given sufficient data, global receptive field from the first layer, unified architecture with NLP.

### CLIP: Contrastive Language-Image Pretraining

CLIP (2021) from OpenAI is the foundation for multimodal AI. Key idea: train vision and text encoders on (image, text) pairs through contrastive learning.

Architecture: CLIP consists of two parallel encoders: a vision encoder (typically ViT) and a text encoder (typically Transformer). An image passes through the vision encoder and becomes an image embedding, text passes through the text encoder into a text embedding. Both embeddings have the same dimensionality (typically 512 or 768) and are normalized to unit length.

Contrastive loss: For each image in the batch, its "correct" text description should be closer than all other descriptions (negatives). Loss formula: the negative average over all i of the logarithm of the ratio of the exponential of similarity between I_i and T_i divided by temperature to the sum of exponentials of similarity between I_i and all T_j divided by temperature.

CLIP results: Zero-shot classification on ImageNet without fine-tuning, robust to distribution shift, universal representations for downstream tasks.

### SigLIP: Sigmoid Loss

SigLIP (2023) from Google simplifies CLIP by replacing softmax with sigmoid. Loss is computed as the negative average over all pairs i,j of the sum y_ij times log sigmoid of z_ij plus (1 minus y_ij) times log (1 minus sigmoid of z_ij), where y_ij equals 1 if the pair matches, otherwise 0.

Advantages: Does not require global batch normalization (simpler distributed training), scales better to very large batch sizes, slightly better quality all else being equal.

### EVA-CLIP and DINOv2

EVA-CLIP: Scaling CLIP to 18B parameters with an improved training recipe.

DINOv2: Self-supervised vision encoder without text pairs. Uses self-distillation: a teacher (a moving average of the student) and a student see different crops of the same image, and the loss is a cross-entropy between their output distributions, with no negative pairs. A masked-patch loss from iBOT and a KoLeo regularizer complete the objective (Oquab et al., arXiv 2304.07193). DINOv2 yields richer representations than CLIP for certain tasks (depth estimation, segmentation) without explicit language supervision.

## Contrastive Learning: Deeper into the Mechanics

Contrastive learning creates representations where semantically similar inputs are close in embedding space, semantically different inputs are far apart.

For vision-language: "A dog on the beach" should be close to an image of a dog on the beach and far from "A cat in the garden." This implicitly teaches object recognition (what is in the image), attribute binding (what color, what shape), scene understanding (where it takes place), action recognition (what it is doing).

### Temperature parameter

Temperature controls the "sharpness" of the distribution. Low temperature (0.01): the model is confident, small differences matter. High temperature (1.0): soft distribution, tolerance to inaccuracies.

Trade-off: Low temperature: better fine-grained distinctions, but harder optimization. High temperature: easier training, but less discriminative representations. Typical values: 0.07 for CLIP, 0.1 for SigLIP.

### Batch size importance

Contrastive learning requires large batch sizes. More negatives equals better gradient signal. CLIP was trained with batch 32768. Small batch equals few informative negatives.

Memory-efficient alternatives: MoCo (momentum queue for storing negatives), SwAV (clustering instead of explicit negatives), BYOL (only positives, but works worse for multimodal).

### Hard negatives

Not all negatives are equally useful. "A dog on the beach" vs "A cat in space", easy to distinguish. "A dog on the beach" vs "A dog in the park", harder, more informative.

Hard negative mining: A technique for selecting the most difficult negative examples for training. Instead of random negative pairs, those with the highest similarity to positive examples are selected. Pairwise similarity scores are computed between all images and texts in the batch, then top-k negative pairs with the highest similarity are selected for each positive example.

Advantage: the model learns to distinguish finer semantic differences, which improves representation quality. The model does not waste gradients on "obvious" negative examples, focusing instead on difficult cases.

Caution: overly hard negatives may be false negatives (genuinely similar pairs that happen to be unmatched in the data). This can harm training. Typically a combination is used: part random negatives plus part hard negatives.

## Cross-Modal Attention: How Modalities "Communicate"

The vision encoder and the LLM "speak different languages": Vision: 576 patch tokens x 1024 dimensions (ViT-L), LLM: 32000 vocabulary x 4096 dimensions (LLaMA). A "translation" mechanism between them is needed.

### Projection layers

The simplest approach is linear projection: z_LLM equals W times z_vision plus b. Advantages: minimal overhead, easy to train. Disadvantages: limited expressiveness, does not account for context.

### Cross-Attention

Cross-attention allows the LLM to "query" the needed visual information. CrossAttn of Q_text, K_vision, V_vision equals softmax of Q_text times K_vision transposed times V_vision. Q (Query) from text hidden states, K, V (Key, Value) from visual embeddings.

Advantages: Dynamic extraction of relevant visual information, text "asks", the image "answers," attention weights show what LLM looks at.

Variants: Before every LLM layer, every N layers, at the beginning (resampling).

### Perceiver Resampler

Flamingo (2022) introduced the Perceiver Resampler for compressing visual information. It is an architectural block that takes a large number of visual tokens as input (e.g., 576 patches from high resolution) and compresses them to a fixed smaller number (e.g., 64 learned queries), while preserving the most important information.

Mechanics: Learnable query tokens (fixed count, e.g., 64), Cross-attention (queries attend to visual tokens), Self-attention (queries refine representations), Output (compressed representation).

Advantages: Fixed number of tokens regardless of resolution, less compute for the LLM, queries learn to extract what is relevant.

## Early vs Late Fusion Strategies

### Early Fusion

Modalities are combined at the input: visual and text tokens are concatenated together and fed into a single Transformer, which processes the entire sequence as a unified whole.

LLaVA approach: Visual tokens concatenated with text tokens, single LLM processes everything, visual tokens as "virtual prefix." The term early fusion covers two designs. LLaVA fuses at the input of a pretrained LLM, with a vision encoder trained separately and kept frozen, which is why the native-multimodality section below groups it with adapter designs. Llama 4's early fusion means training on mixed text and image tokens from the start of pre-training.

Advantages: Deep integration of modalities, all layers see both modalities, simple architecture. Disadvantages: Long sequences (many visual tokens), compute grows with image resolution.

### Late Fusion

Modalities are processed separately, combined at the end: the image passes through the vision encoder independently, text through the text encoder independently, and only at the final stage are their features combined through a special fusion layer to produce the output.

Advantages: Pretrained encoders can be used as-is, less compute (each encoder is independent), modular: components can be swapped. Disadvantages: Less deep integration, may miss cross-modal patterns.

### Middle Fusion

A hybrid: partial processing separately, then combination. The image passes through several early vision layers, text through several early LLM layers, then their representations are combined and processed by joint layers to produce the final output. BLIP-2 uses "frozen" vision and language models with a trainable Q-Former between them, which is an adapter-bridge between modalities.

## Visual Instruction Tuning

CLIP provides good representations but cannot "converse" about images. Visual Instruction Tuning teaches the model to answer questions, follow instructions, and conduct dialogue.

Data for instruction tuning: (image, Q&A) pairs: questions about the image and detailed answers, Conversations about images, multi-turn dialogues where the model answers follow-up questions, Image captioning with detailed descriptions, not just "a dog on the beach," but a detailed description of all elements of the scene.

Dialogue format: Human asks a question about the image (with an image position marker), Assistant answers in detail. Follow-up questions then follow, creating a multi-turn dialogue. For example: "What is in the image?": a description of a golden retriever on the beach: "What color is the frisbee?": "bright red."

### LLaVA: Large Language-and-Vision Assistant

LLaVA (2023) is a simple but effective architecture.

Components: CLIP ViT-L/14 (frozen), Linear projection layer, Vicuna LLM (fine-tuned).

Visual tokens as text: H_v equals W times Z_v, X equals concatenation [<image>, H_v, </image>, X_text].

Training: Stage 1 (Pre-training): only the projection layer on image-caption pairs. Stage 2 (Fine-tuning): the projection layer and the LLM on instruction data, with the vision encoder still frozen (Liu et al., arXiv 2304.08485).

LLaVA 1.5 improvements: Higher resolution (336x336 or multiple scales), more training data, better base LLM.

### InstructBLIP

InstructBLIP (2023) extends BLIP-2. Q-Former: Learnable queries with instruction-aware extraction. Q_instr equals Concat of Q_learnable and Embed of instruction. Queries "know" what is being asked and extract what is relevant. Advantage: More efficient extraction, fewer visual tokens.

## Multimodal Tokenization

LLMs work with discrete tokens. Images are continuous. How to reconcile?

Approach 1: Treat visual embeddings as continuous "soft tokens." The projection layer makes visual embeddings compatible in dimension, the LLM processes them as regular tokens.

Approach 2: Discrete visual tokenization. VQ-VAE/VQGAN quantize images into discrete tokens, the image is converted into a sequence of discrete codebook indices, unified vocabulary (text plus visual codes).

### VQ-VAE for Visual Tokenization

VQ-VAE (Vector Quantized VAE) is an architecture for discrete image tokenization. Process: the image passes through an encoder (creates a continuous latent representation), then quantization converts each spatial location to the nearest discrete code from the codebook, and these discrete codes can be decoded back into an image through a decoder.

Codebook: K learned embedding vectors (e.g., K=8192), each spatial position mapped to the nearest codebook entry. For multimodal: the image is tokenized into a sequence of codebook indices, these indices are added to the LLM vocabulary, the LLM can generate images as well. The original DALL-E (2021) and Parti use this approach for image generation.

### Trade-offs

Continuous (soft tokens): Better preserves visual information, simpler training, does not allow the LLM to generate images.

Discrete (VQ tokens): Unified generation (text plus image), lossy compression (loss of detail), harder training (codebook collapse).

## Video Understanding Challenges

Naive approach: process each frame separately. Problems: Enormous number of tokens (30 fps x 60 sec = 1800 frames), temporal redundancy (adjacent frames are similar), long-range dependencies (an action starts here, ends there).

### Temporal Modeling

Frame sampling: The video is sampled into N frames (e.g., 8 or 16), each frame is processed by the vision encoder independently, then features are aggregated through pooling or attention to produce a single video representation. A simple approach, but it loses fine-grained temporal information about motion between frames.

3D convolutions: Extending 2D conv to 3D (H x W x T). Captures local motion patterns.

Temporal attention: Attention between frames: TemporalAttn of Q_t, K_t', V_t'. Global temporal context.

Space-time factorized attention: Spatial and temporal attention are separated into distinct operations. First, spatial attention is applied within each frame (patches within the frame attend to each other), then temporal attention between frames (corresponding positions of different frames attend to each other). This requires less compute than full spatio-temporal attention but preserves modeling of both dimensions.

### Video LLMs

VideoChat, Video-LLaVA, LLaMA-VID:

Common pattern: Extract features for sampled frames, temporal aggregation (pooling, attention), feed to LLM as video tokens.

Challenges: Memory for long videos, temporal grounding (where in the video is the answer to the question), long-form video understanding (movies, lectures).

### Temporal grounding

"At what moment does the dog catch the ball?": requires understanding the question, localizing in time, answering with a timestamp. This is harder than image Q&A, reasoning about time is needed.

## Native Multimodal Architectures (2024-2025)

The field has undergone a fundamental shift from adapter-based to native multimodal models.

### From Adapters to Native Multimodality

**The adapter era (2023-2024):** Models like LLaVA, BLIP-2, and InstructBLIP used a pretrained text LLM as the backbone, added a pretrained vision encoder (CLIP/SigLIP), and connected them with a trainable adapter (projection layer, Q-Former). The LLM itself was primarily a text model with vision "bolted on."

**The native era (2024-2025):** Modern frontier models are trained from the start to process multiple modalities in a unified architecture:

**GPT-4o (May 2024):** The "o" stands for "omni." Processes text, images, and audio natively in a single model. Audio is not transcribed to text first: the model processes raw audio tokens alongside text and image tokens. This enables real-time voice conversations with natural prosody, emotion detection, and voice style control. GPT-4o generates audio responses directly, not through a TTS system.

**Gemini 2.5 (2025):** Natively multimodal from training: text, images, video, and audio are all first-class input modalities. Gemini can process hours of video (using a context of 1M+ tokens), understand audio/speech directly, and reason across modalities simultaneously. Native training lets it relate a spoken question to a visual scene directly.

**Llama 4 Early Fusion (April 2025):** Meta's approach to native multimodality. Text and vision tokens share one backbone from the start of pre-training, where Llama 3.2 had attached vision through adapter layers. The MoE routing operates over unified multimodal tokens: the same experts can specialize in visual or textual patterns. This is a departure from the "frozen encoder + adapter" pattern.

**Claude (2025):** native image input used for documents, charts, and screenshots, with extended thinking applied to images in the same chain of reasoning as text.

### Audio and Speech Capabilities

A major development in 2024-2025 is the integration of audio/speech as a first-class modality:

**Real-time voice conversation:** GPT-4o and Gemini enable real-time spoken dialogue without the traditional pipeline of ASR, then LLM, then TTS. The model processes audio tokens directly. This enables natural turn-taking, emotion understanding, and voice style control.

**Audio understanding:** Models can transcribe, translate, analyze audio content (music, environmental sounds), and reason about audio events. Gemini 2.5 Pro can process hours of audio input.

**Voice generation:** GPT-4o generates speech directly as audio tokens, not through a separate TTS system. This enables natural prosody, emotional expression, and consistent voice identity.

### Image and Video Generation Architectures

The line between "understanding" and "generation" models is blurring:

**Diffusion models (Stable Diffusion, DALL-E 3, Midjourney):** led high-quality image generation from 2022. DALL-E 3 used GPT-4 for prompt understanding: the LLM rewrote user prompts into detailed image descriptions, and the diffusion model generated from the refined prompt.

**Autoregressive generation:** Some models generate images as sequences of discrete tokens (VQ-VAE codes), similar to text generation. This enables unified architectures where the same model can both understand and generate images. Gemini and GPT-4o generate images as part of their multimodal output, and OpenAI described GPT-4o's image generation (March 2025) as an autoregressive model built into the multimodal model, in contrast to the diffusion model behind DALL-E 3.

**Video generation:** Sora (OpenAI, 2024), Veo 2 (Google, 2025), and others demonstrated that diffusion transformer architectures can generate coherent video clips. These models treat video as sequences of spatial-temporal patches processed by transformer layers with temporal attention.

### DiffusionGemma: Diffusion for Text (June 2026)

**DiffusionGemma** (Google DeepMind) is an open-weight diffusion LLM (dLLM), following earlier open dLLMs such as LLaDA and Dream, a 26B MoE model (3.8B active parameters) under Apache 2.0 that generates text through iterative denoising rather than autoregressive token-by-token generation. Instead of producing one token at a time, DiffusionGemma generates 256-token "canvas" blocks in parallel, then iteratively refines them through denoising steps: conceptually similar to how diffusion models generate images.

**Why this matters architecturally.** Autoregressive generation is inherently sequential: each token depends on all previous tokens. DiffusionGemma breaks this constraint by generating blocks of tokens simultaneously. Google reported up to 4x faster inference on dedicated GPUs than autoregressive models such as Gemma 4, strongest at low-to-medium batch sizes on a single accelerator, a vendor figure whose baseline and hardware decide how much of it carries over. Google's launch guide listed vLLM, Hugging Face Transformers, SGLang, and MLX as ways to run it.

**Implications for the field.** If diffusion-based text generation holds up at scale, it offers a real alternative to token-by-token decoding. The trade-off: diffusion models require multiple refinement passes (adding latency per block) but parallelize within each block (reducing latency per token). For long-form generation where the total output is many tokens, the net effect is faster. For short responses where the overhead of denoising dominates, autoregressive models remain faster.

### Architectural Implications

**Unified tokenization:** The trend is toward representing all modalities (text, images, audio, video) as tokens in a shared vocabulary. This simplifies the architecture but requires careful balancing of token budgets across modalities.

**Scaling advantages of native multimodality:** Native multimodal models show emergent cross-modal capabilities that adapter-based models struggle with, such as understanding visual humor, reasoning about the relationship between audio and video, or generating images that precisely match complex textual descriptions.

**Cost implications:** Native multimodal models are more expensive to train (multimodal data is harder to curate, training is more complex) but enable capabilities impossible with the adapter approach.

## A Readable Open-Weight Multimodal: Muse Glimmer

Most of the architectures above are described from papers because the weights are closed. **Muse Glimmer**, released by Meta on August 10, 2026 under Apache 2.0, publishes a full model card for roughly 29.6B parameters, which makes it the practical model to read when you want to see these ideas assembled rather than described.

Its composition maps onto this chapter directly. A **ViT-G/14 perception encoder of about 1.8B parameters** handles vision, so image understanding is a bounded component rather than diffused through the network. The language model runs **52 layers in a repeating `local-local-local-global` pattern**: three layers with sliding-window attention over 2,048 tokens, then one layer attending across the entire context, which exceeds 131K tokens. Attention uses grouped queries with 32 query heads against 2 KV heads, with RoPE for positions.

That local-and-global alternation is the interesting part, and it is a direct answer to the quadratic cost problem. Three cheap local layers cut full-attention compute and KV traffic, then one global layer restores the long-range mixing those layers gave up. The ratio is a tunable knob between cost and reach, and seeing it published with a real number is more instructive than the general claim that hybrid attention exists.

**Be precise about what "runs locally" means.** 4-bit text weights occupy roughly 16.8 to 19.7 GB, which invites the conclusion that a 24 GB card is enough. The vision encoder, the KV cache, activations, and runtime buffers also consume memory, and at 131K context the KV cache is not a rounding error. Any claim that a model fits a given card is incomplete without the quantization, the context length, and the serving stack that produced it. Module 17, Inference Architecture shows how to compute the real figure, starting from the size of the KV cache.

## Research Directions Beyond Understanding and Generation

Research is extending multimodal AI from perceiving and generating content toward predicting, acting in, and discovering new knowledge about the physical world, along four directions. Timelines for any of them are forecasts, so plan around demonstrated capabilities.

### World Models

World models are AI systems that learn to predict how environments evolve over time: given a scene, they simulate what happens next. A world model takes a current state and an action as input and predicts the resulting state. This is fundamentally different from image classification or generation: it requires understanding physics, causality, and temporal dynamics.

Applications include autonomous driving (Wayve's GAIA-2 simulates driving scenes as controllable multi-camera video for developing and testing driving systems, Russell et al., arXiv 2503.20523, March 2025), digital twins (simulating factory layouts, supply chains, or clinical trials before physical execution), AR/VR (predicting how objects will behave in mixed-reality environments), and robotics (planning movements in unstructured environments).

For AI architects, world models matter because they extend what agents can reason about. Agents that work with text and code would, with a world model, also reason about physical spaces, predict the consequences of physical actions, and plan in three-dimensional environments.

### Vision-Language-Action (VLA) Models

VLA models extend the vision-language paradigm into physical action. Where a VLM perceives and reasons, a VLA perceives, reasons, and acts, translating natural language instructions into physical behaviors through robotic actuators.

Key systems: **Gemini Robotics** (Google DeepMind) applies Gemini's multimodal reasoning to robotic manipulation. **NVIDIA GR00T** provides a foundation model for humanoid robots trained in simulation (Isaac Sim) and transferred to physical hardware. **Figure AI** develops general-purpose humanoid robots with integrated VLA capabilities. **Wayve** applies VLAs to autonomous driving, learning driving behaviors from video data.

The architectural pattern: a vision encoder processes the robot's camera feeds, a language model processes the task instruction, and an action decoder generates motor commands: all in a single end-to-end model.

### AI for Scientific Discovery

AI systems are moving beyond assisting researchers to actively generating hypotheses, designing experiments, and interpreting results.

**GPT-Rosalind** (OpenAI, April 2026) is a reasoning model built for research in biology, drug discovery, and translational medicine, released as a research preview through OpenAI's trusted-access program and updated in June 2026. It is an example of a vertical frontier model: a general model specialized for one scientific domain and gated by who may use it.

**Digital twins** appeared in clinical development as pharmaceutical companies piloted AI-driven simulations of drug interactions, patient responses, and trial outcomes before committing to physical trials.

The pattern for scientific AI: the model generates hypotheses from existing literature and data, proposes experimental designs to test them, controls laboratory equipment (through robotic integration), interprets results, and iterates. The aim is to automate much of the scientific loop, with researchers overseeing and guiding instead of executing each step.

### Automated AI R&D

AI systems that improve AI systems are the fourth direction.

**Karpathy's autoresearch** (March 2026) demonstrated the concept on a small scale. An agent edited a stripped-down LLM training script, ran five-minute training jobs, and kept the changes that lowered validation loss. Over about two days it tried roughly 700 changes and kept about 20, cutting the time to train a GPT-2-class model by about 11%, by Karpathy's own account (Module 03, Practical AI Agent Use Cases).

**Agent0** (Xia et al., arXiv 2511.16043, November 2025) takes a different approach: two agents initialized from the same base model co-evolve, a curriculum agent proposing harder tasks and a tool-using executor learning to solve them, with no human-curated training data. The authors reported that it improved a Qwen3-8B base model by 18% on mathematical reasoning and 24% on general reasoning benchmarks. The idea echoes AlphaZero's self-play, applied to general reasoning.

Both systems took part in improving AI systems, and both needed people to set the goal: what to research and which metric counts. The open research question is how far this automation extends before it meets fundamental limits or safety concerns, and whether it leads to rapid capability gains or to diminishing returns.

## Connections to Other Course Topics

Scaling (Module 01, Scaling Laws): multimodal models improve with scale as text models do, and the labs behind the largest closed ones did not disclose their sizes.

RLHF (Module 10, RLHF and Alignment): Multimodal RLHF is harder: visual understanding needs to be evaluated, not just text quality. Human feedback for image descriptions is more subjective.

Inference (Module 17, Long Context Inference): Visual tokens increase context length. KV cache for 576+ visual tokens is substantial. Strategies: visual token compression, caching.

Distributed Training (Module 16, Distributed Training Basics): Multimodal training requires larger batch sizes (contrastive learning), cross-modal synchronization, different parallelism for vision and language.

## Interpretability and Activation Research

**Natural Language Autoencoders (Anthropic, May 2026):** A research direction that translates internal model activations into natural-language explanations and then reconstructs the activations back from those explanations. The encoder converts a hidden-state vector into a human-readable sentence describing what the model "represents" at that layer, and the decoder reconstructs an approximation of the original activation from the text explanation. This creates a more testable bridge between hidden state and human-readable interpretation than sparse autoencoders or probing classifiers: because the intermediate representation is literally natural language, it can be inspected, edited, and verified by humans. Anthropic's early results showed reconstructions faithful enough to preserve downstream model behavior in many cases, which suggests that much of what models compute can be expressed in language, and Anthropic cautions that the explanations can be wrong.

## Key Takeaways

Vision encoders are the foundation. ViT, CLIP, SigLIP provide visual understanding. Contrastive pretraining creates an aligned vision-language space.

Contrastive learning requires scale. Large batch sizes, many negatives, and the right temperature are critical for quality.

Cross-modal alignment is non-trivial. Projection layers, cross-attention, Perceiver: different trade-offs between complexity and expressiveness.

Early fusion is deeper, late fusion is simpler. LLaVA-style concatenation at the LLM input lets every layer see the visual tokens. BLIP-2's middle fusion, a trainable Q-Former between frozen models, is cheaper to train.

Instruction tuning transforms capabilities. Going from CLIP embeddings to a full-fledged vision-language assistant requires instruction fine-tuning.

Discrete vs continuous tokens. Continuous is simpler for understanding, discrete is necessary for unified generation.

Video is exponentially harder. Temporal dimension, memory requirements, long-range reasoning: open problems.

Resolution matters. High resolution equals more detail but more tokens. Trade-off quality vs compute.

Native multimodality replaced modular designs at the frontier. The "frozen encoder + adapter" pattern dominated 2023-2024, and GPT-4o, Gemini 2.5, and Llama 4 moved to training on all modalities from the start, which lets a model relate modalities directly.

Audio became a first-class modality. Real-time voice models, from GPT-4o in 2024 to Gemini Live, process audio tokens directly, without the ASR, then LLM, then TTS pipeline.

Image/video generation is converging with understanding. Unified architectures that both understand and generate images (and video) are emerging, blurring the line between "understanding" and "generation" models.

Research reaches beyond understanding and generation in four directions: world models predict how environments evolve, VLA models turn language into physical actions, scientific AI generates hypotheses and runs experiments, and automated AI research has AI systems improving AI systems. Treat any timeline for them as a forecast.

Multimodal capabilities change with every model generation, so evaluate them on your own documents, images, and audio before relying on them.
