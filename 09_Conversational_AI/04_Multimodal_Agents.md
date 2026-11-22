# Multimodal Agents: Grounding What an Agent Sees

An agent that reads images, documents, screens, video, or audio reports what it found in them, and each report can be wrong in ways a text answer is not: a digit misread on a scan, a total taken from the wrong row, a click on the wrong control, a trend read into the shape of a chart. This lesson covers what changes when the input is visual: what a vision-language model adds to a conversation, how a reported value stays tied to the original artifact, how visual retrieval performed and what it costs, how well models locate controls on a screen, how video understanding is measured, what an image costs in tokens, and the injection paths that images, screens, and audio open. Module 09, Voice and Multimodality covers speech, and Module 06, Knowledge Ingestion and Lifecycle covers parsing documents into an index.

The decisions are whether a task needs the image at all or only text extracted from it, how each reported value links back to its source, which retrieval representation a document collection gets, at what resolution images are sent, and which visual inputs the agent may act on. The simplest credible baseline has five parts. Keep the original artifact and give every extracted value a pointer to its page, region or cell, unit, and revision. Score extraction stages separately on the project's own documents. Compare a text retrieval pipeline with a visual one on labeled queries before choosing. Send images at the lowest resolution that keeps the needed detail legible. Treat any text inside an image, a screen, or audio as untrusted input.

## What a Vision-Language Model Adds to a Conversation

Vision-language models read images and text together, and by early 2024 the frontier models of OpenAI, Google, and Anthropic all accepted images as input. A user can show a screenshot of an error, a photo of a broken device, or a diagram, and the agent reads it in the context of the question: asked "what is this error?", it finds the message in the application window, reads it, and relates it to the cause.

Understanding has levels: recognizing objects and text, interpreting what the picture shows, and relating it to the question. An error at a lower level, such as a misread digit, carries into the answer however good the reasoning above it. Spatial relations, such as "the button to the right of the input field", are handled less reliably than reading text, so test them on your own screenshots. Generating images adds the risks of unwanted content, copyright, and likenesses of real people, which filters and policies address.

## Combining Modalities in One Conversation

A user explains a problem in words, shows a screenshot, and then asks by voice whether the agent sees the button on the right. Cross-modal reference resolution connects "this" to an object in the image and "as I said" to an earlier message. The reply's modality follows the situation: a short spoken answer for a question asked on the move, formatted text for code, a diagram for a layout.

Multimodal context costs more to keep. Images take many tokens, as the section on cost below shows, audio needs a transcript before it can be searched, and video is images and sound aligned in time. Compress by storing a description or a transcript with a link back to the original, and keep the link, since "the photo I showed yesterday" must resolve to the stored image after it has left the context.

## Grounding an Answer in the Original Artifact

An extracted number is only as trustworthy as its link back to where it came from. For every normalized value, keep the document and its revision, the page, the region or table cell, the characters as printed before normalization, and the unit. A chart reading keeps what the chart states apart from what the reader inferred: a value printed at a point is an observation, and a trend drawn from the shape of a line is an inference that needs its own check.

Score the stages separately, since a correct-looking answer can hide an upstream error and a parser's overall score can hide weakness on the project's document type. Text recognition, layout recovery, table structure, semantic extraction, and answer correctness each get their own measure on annotated pages. Module 06, Knowledge Ingestion and Lifecycle measures parsing apart from retrieval and gives the parser paths by document type.

Models pointed at their evidence poorly. ViDoRe V3 asked models to draw boxes around the evidence for their answers. Human annotators agreed with each other at an F1 of 0.602, while the two models tested scored 0.089 and 0.065, marked the same page as the annotators only 16% to 17% of the time, and left 26% to 27% of the pages the annotators had marked without any box (Loison et al., Illuin Technology and NVIDIA, "ViDoRe V3", arXiv 2601.08620 v2, April 2026). A page citation from a model is easier to trust than a box it drew around a value, and either is a claim to check.

Fixtures for a document type cover what breaks numbers: decimal and thousands separators that differ by locale, negative values printed in parentheses, merged cells, rotated pages, labels in two languages, headers repeated on every page of a long table, and a footnote that changes what a column means. The sketch below parses printed amounts by locale and checks every supporting value against the source annotation, so a total that happens to be right over wrong cells still fails.

```python
from decimal import Decimal


def parse_amount(raw, decimal_sep):
    """The printed characters as a number: '1.234,50' with a comma decimal separator is 1234.50,
    and an amount in parentheses, as accounting tables print losses, is negative."""
    s = raw.strip().replace(" ", "")
    negative = (s.startswith("(") and s.endswith(")")) or s.startswith("-")
    s = s.strip("()-")
    thousands = "." if decimal_sep == "," else ","
    value = Decimal(s.replace(thousands, "").replace(decimal_sep, "."))
    return -value if negative else value


def check(extracted, annotated, reported_total):
    """Every supporting value is compared with the source annotation, so a right total built
    from wrong cells still fails. Keys locate a cell: (revision, page, row, column)."""
    errors = [f"{cell}: read {value}, the source says {annotated.get(cell)}"
              for cell, value in extracted.items() if annotated.get(cell) != value]
    if sum(extracted.values()) != reported_total:
        errors.append(f"total {reported_total} differs from the cited cells, {sum(extracted.values())}")
    return errors


# Illustrative: page 14 of revision 2 of a regional report printed with comma decimals.
annotated = {(2, 14, "North", "Q3"): Decimal("1234.50"), (2, 14, "South", "Q3"): Decimal("-310.00")}
printed = {(2, 14, "North", "Q3"): "1.234,50", (2, 14, "South", "Q3"): "(310,00)"}
good = {cell: parse_amount(raw, ",") for cell, raw in printed.items()}
swapped = {(2, 14, "North", "Q3"): Decimal("-310.00"), (2, 14, "South", "Q3"): Decimal("1234.50")}
print(check(good, annotated, Decimal("924.50")))     # []: every value and the total agree
print(check(swapped, annotated, Decimal("924.50")))  # two cell errors, though the total is right
```

Keep the full provenance when values feed decisions or totals that someone signs. The contrasting case is a photo shared in a support chat, where the agent describes what it sees and no value is reused downstream.

## Multimodal Retrieval: What Visual Pipelines Measured

ViDoRe V3 built a multilingual retrieval benchmark from 10 industry corpora: 26,000 pages and 3,099 human-verified queries, each available in 6 languages. Visual retrievers beat textual ones of comparable size, with the best visual retriever at 59.8 NDCG@10 against 51.0 for the best textual one. Queries about tables and images were harder than queries about text, and pages that mixed content types scored lowest. On hard queries a hybrid pipeline answered 54.7% correctly, against 52.1% for the textual pipeline and 54.5% for the visual one, and the best pipeline overall gave the generator page images, at 66.7% against 64.9% for the best text-only configuration (Loison et al., arXiv 2601.08620 v2).

Visual retrieval stores more. ColPali kept about 1,024 patch vectors per page, 257.5 KB in 16-bit floats against 8.60 KB for the dense text model BGE-M3. Pooling neighboring vectors in groups of three removed 66.7% of them while keeping 97.8% of retrieval quality, with text-dense pages losing more. It indexed a page in 0.39 seconds against 7.22 for a parsing pipeline with captioning, since it skipped OCR and layout detection (Faysse et al., ICLR 2025, arXiv 2407.01449 v6). Module 06, Late Interaction Retrieval covers how ColPali scores pages.

Hosted embedding models that put text, images, video, audio, and PDF into one space let a text query retrieve a chart or a clip. Google documented that the embedding space of its multimodal model was incompatible with that of its earlier text-only model, so an upgrade meant re-embedding every stored item (Gemini API documentation, read November 2026). Module 06, Knowledge Ingestion and Lifecycle treats a new embedding model as a lifecycle event for every derived copy.

Compare a text pipeline, a visual one, and a hybrid on labeled queries from your own pages before choosing. The contrasting case is a collection of born-digital text documents, where text extraction is exact and the storage of a visual index buys little.

## Screens: Locating Controls

Locating a control on a screen, called GUI grounding, is a skill of its own, and professional software makes it hard. ScreenSpot-Pro collected high-resolution screenshots from 23 applications across five industries and three operating systems, with small targets in dense interfaces. The best model at the benchmark's release located 18.9% of the targets, and ScreenSeekeR, a cascaded search that used a planner's knowledge of the interface to zoom into likely regions, reached 48.1% without extra training (Li et al., "ScreenSpot-Pro", arXiv 2504.07981, April 2025). Treat any grounding score as a claim about its benchmark until it is reproduced on the applications the agent will drive.

Coordinates need a frame of reference. Anthropic documented that Claude returns pixel coordinates relative to the image it processed after resizing, so a screenshot downscaled from 1920 by 1080 yields coordinates that must be scaled back before a click (Claude Platform documentation, read November 2026). Module 03, Computer Use Agents covers coordinate errors and the alternatives: accessibility trees, numbered marks on detected elements, and checking each click by the change it caused.

Prefer accessibility APIs or labeled elements where the application exposes them, and pixel grounding with a zoom step where it does not. The contrasting case is a web form with stable selectors, where a scripted browser is cheaper and exact.

## Video: Scoring Related Questions Together

Video multiplies the cost of images by the frame rate and adds time. Models sample frames, and a question about when something happened, or what changed between scenes, needs the right frames and a model of their order. Video-MME-v2 scored related questions as a group, giving full credit only when a group was answered consistently and penalizing correct answers that looked like guesses. Gemini-3-Pro averaged 66.1% accuracy per question and 49.4 under group scoring, Gemini-3-Flash 61.1% and 42.5, and human experts 94.9% and 90.7 (Fu et al., "Video-MME-v2", arXiv 2604.05015, April 2026, with 12 annotators, 50 reviewers, and 3,300 hours of annotation). The authors described existing video benchmarks as increasingly saturated, and per-question accuracy overstated the best model's understanding by about 17 points. Module 20, Multimodal Architectures covers how video models sample and encode frames.

Score linked questions about a video together when a decision depends on understanding a sequence. The contrasting case is retrieval of a single moment, such as finding the frame where a part number appears, where per-question accuracy measures what matters.

## What an Image Costs

An image is billed as tokens, and the count depends on the provider, the model generation, and a resolution setting. For one 1920 by 1080 screenshot, the providers' documentation read in November 2026 gave these counts:

| Provider and setting | Tokens for one 1920x1080 screenshot |
|---|---|
| Anthropic, standard tier, resized to 1456x819 | 1,560 |
| Anthropic, high-resolution tier on newer models | 2,691 |
| OpenAI, tile-based models at high detail | 1,105 by the documented rule |
| OpenAI, patch-based models at high detail | about 2,448 by the documented rule |
| Google Gemini, by media resolution setting | 280, 560, 1,120, or 2,240 |

A 50-step computer-use run that keeps every screenshot in its context therefore carries between about 14,000 and 135,000 image tokens before any text. The formulas changed between model generations, so count with the provider's token-counting API, set the resolution deliberately, crop to the region that matters, and drop or downscale old screenshots once the agent has acted on them, which Module 02, Context as Computation covers as observation masking.

The contrasting case is a dense document page whose digits need full resolution, where a sharper image costs less than a misread value.

## Evaluating Multimodal Outputs

Multimodal answers need the evaluation methods of Module 11 with two additions. Score each extraction stage on annotated pages of the project's own document types, as above, and judge answers about images with a judge that sees the image, since a judge reading only text cannot check a claim about a chart. Module 11, LLM as Judge covers pairwise judging, multimodal judges, and their limits.

## Images, Screens, and Audio as Attack Surfaces

A model that reads an image also reads any instructions in it. In VPI-Bench, instructions injected into screen content deceived computer-use agents up to 51% of the time and browser-use agents up to 100% on some platforms, and system-prompt defenses helped little (Cao et al., ICLR 2026, arXiv 2506.02456). Text that appeared only after an image was downscaled on the server, faint text in a screenshot, and instructions carried in audio all reached agents in tested systems. Module 14, Prompt Injection gives the evidence and four design rules, among them that text recognized in an image, a screenshot, or a transcript is untrusted data, and that every modality the agent ingests gets its own tests.

## Design Exercise: Evidence From Scans, Tables, and Charts

Take 200 annotated pages of one document type, a mix of scans, tables, charts, and text pages, with every value an answer may need marked by people. Write 30 questions whose answers need those values, including one total over several cells and one trend read from a chart. Build the pipeline you would deploy and score it in four parts: text recognition, table structure, interpretation, and calculation. Include the fixtures above: a comma decimal separator, a negative value in parentheses, a merged header cell, a rotated page, bilingual labels, a header repeated on every page, and a footnote that changes a column's meaning.

A reviewer can tell the design works when every value in an answer cites its page, cell or region, unit, and revision, printed chart labels are reported apart from inferred trends, every error is attributed to one of the four parts, and an answer whose total is right while a supporting value is wrong fails. Module 06, Knowledge Ingestion and Lifecycle gives the parsing paths to compare.

## Key Takeaways

**An extracted value is only as good as its link to the source.** Keep the page, region or cell, unit, printed characters, and revision for every normalized value, and fail a total whose supporting values are wrong.

**Score each stage separately.** Text recognition, layout, table structure, extraction, and answer correctness fail differently, and a correct-looking answer can hide an upstream error.

**Models pointed at their evidence poorly.** In one benchmark, the boxes models drew agreed with human annotators at an F1 of 0.065 to 0.089, against 0.602 between people.

**Visual retrieval won on visually rich pages and stored far more.** Visual retrievers beat textual ones of comparable size, and a ColPali page took 257.5 KB against 8.60 KB for a dense text vector, with pooling removing two thirds of the vectors at a small loss.

**Grounding on professional screens was hard.** The best model at a benchmark's release located 18.9% of targets and a zoomed search 48.1%, and coordinates come back in the frame of the resized image.

**Score linked video questions together.** Group scoring lowered the best model from 66.1% per question to 49.4, against 90.7 for human experts.

**An image costs hundreds to thousands of tokens.** One 1080p screenshot ranged from 280 to 2,691 tokens across providers and settings, so count with the provider's API and drop old screenshots.

**Text inside images, screens, and audio is untrusted input.** Injected screen content deceived computer-use agents up to 51% of the time, and each modality needs its own tests.
