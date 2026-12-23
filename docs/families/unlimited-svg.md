# Unlimited-SVG

Baidu's Unlimited-SVG redraws a picture as an editable SVG: paths, shapes, gradients and text written as SVG code, which opens in a vector
editor or a browser. It reads drawings, diagrams, charts, icons and photos. The model is a DeepSeek-OCR-style vision-language model: a
SAM ViT-B and a CLIP-L read the picture at 2048 x 2048 (1057 picture tokens) and a 3B DeepSeek-V2 mixture-of-experts decoder writes the SVG.
Pack `graft-core-nodes` (family `unlimited_svg`). The code is ported from the release (MIT);
[SOURCE.md](../../python/plugins/graft-core-nodes/src/graft_core/families/unlimited_svg/SOURCE.md) lists what came from where.

**Licence.** MIT for the weights and the code; the files are not gated.

## Files

| Role | Where | Notes |
|---|---|---|
| Model | `captioner/` | the release's folder (`baidu/Unlimited-SVG`): its one bf16 file (6.67 GB) with the index, `config.json`, the tokenizer and processor files. It is read by its header and config; the download **Unlimited-SVG (bf16)** installs it. The release's Python files are not used. GGUF, MLX and fp8 copies made for other programs, a DeepSeek-OCR folder and folders without the tokenizer are refused with a sentence |

## Nodes

- **Load Unlimited-SVG** (`LoadUnlimitedSVG`): the model folder. On a GPU it runs in bf16 as the release does, on the processor in
  float32.
- **Image to SVG (Unlimited-SVG)** (`UnlimitedSVGImageToSVG`): one picture, with its alpha as an optional mask. Transparent parts become
  white, the picture is padded to a 2048 x 2048 square on grey and the model is asked `<image> SVG:`, as the release's README does. The
  SVG is shown on the node while it is written, with progress, and Cancel stops it. The first `<svg>…</svg>` of the answer comes out as
  text and as an SVG file, checked as XML. An answer that ends before its SVG does (`max_new_tokens` reached) or is not valid XML is an
  error that names the text file in the outputs folder (`unlimited-svg/unfinished_NNNNN.txt`) where the answer was kept.

## Defaults

| What | Value |
|---|---|
| Decoding | greedy (temperature 0), as released; above 0 sampled from the 50 most likely tokens with the seed |
| Longest answer | 30,000 tokens, as released (`max_new_tokens`, advanced) |
| Repetition penalty, n-gram ban | none, as released |

The authors advise temperature 0 to 0.3 for diagrams, charts and drawings and 0.5 to 0.8 for photos, where it avoids repeating loops.
The SVG is a square: the model draws the padded picture, so the picture is in its middle and the padding is left empty.

## Workflows

Template **Unlimited-SVG picture to editable SVG**: a picture (`examples/input/diagram.png`, a diagram of our own) to Image to SVG, then
Preview SVG (zoom, source, Save as SVG or PNG), Save SVG, and SVG to PNG beside the picture in Compare. Its interface has the picture
and the temperature.

## What ran

On a 24 GB card, through the template's nodes:

| Run | Answer | Peak memory of the node | Card limited to 12 GB | Card limited to 8 GB |
|---|---|---|---|---|
| The template's diagram, temperature 0 | 968 tokens, 15 paths and 9 texts | 7.3 GB | – | 7.3 GB, the same SVG |
| A portrait photo (`examples/input/speaker.jpg`), temperature 0.6 | 6,060 tokens, 84 paths | 7.3 GB | 7.3 GB, the same SVG | 7.3 GB, the same SVG |

The peak is the reading of the picture; the answer's cache adds about 60 KB a token (1.8 GB at 30,000). The diagram comes back with
every part in place: the title, the three labelled boxes and arrows, the four bars with their letters and the pie's four slices in their
colours, as text and paths. The photo comes back as a flat vector drawing of the woman at the desk: the bob, the green top, the folded
arms, the bookshelf behind, the mug and the books, in the style of the release's case studies (their animated picture), not traced
pixel for pixel. On the cards limited to 12 and 8 GB (the same card with torch and Graft's model manager held to that much) the whole model stayed on
the card and the SVGs were byte for byte the ones of the full card.

## Limits

- One picture a run; a batch is refused.
- The SVG keeps the square of the padded picture; crop it in a vector editor when the picture is not square.
- A long answer takes long: the decoder writes one token at a time, and a detailed photo can take several thousand.
- Text in the picture is written as SVG text in a font the SVG names (Arial in the runs); a drawing opened where that font is missing
  shows another one.
