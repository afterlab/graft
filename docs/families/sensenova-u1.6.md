# SenseNova U1.6

OpenSenseNova's SenseNova U1.6 (NEO-unify 8B-MoT): one model that reads and writes both text and pictures, with no VAE and no separate
text or vision encoder. It is a Qwen3-8B (42 layers of 4096) built as a mixture of transformers: every layer has understanding weights,
which read the prompt and any pictures given, and generation weights (`*_mot_gen`), which make the picture. Pictures go in through a
NEO patch embedding (16-pixel patches with a 2-D rotary embedding, merged 2 x 2, so one token is 32 x 32 pixels) and come out of a small
convolutional pixel head; sampling is flow matching in pixel space on the model's prediction of the clean picture. Pack `graft-core-nodes`
(family `sensenova_u16`). The code is ported from OpenSenseNova/SenseNova-U1 (Apache-2.0);
[SOURCE.md](../../python/plugins/graft-core-nodes/src/graft_core/families/sensenova_u16/SOURCE.md) lists what came from where.

**Licence.** Apache 2.0 for the weights and the code; none of the files are gated.

## Files

| Role | Where | Notes |
|---|---|---|
| Model | `diffusion_models/` | read by its header, as stored: the ComfyUI single files (`sensenova_u1.6_8b_mot_int8_convrot`, int8 ConvRot, 17.6 GB, the default; `sensenova_u1.6_8b_mot_bf16`, 35.1 GB), the release's Hugging Face folder (`sensenova/SenseNova-U1.6-8B-MoT`: bf16 shards, config and tokenizer) and its GGUF files (`SenseNova-U1.6-8B-MoT-Q4_0` and the others of `sensenova/SenseNova-U1.6-8B-MoT-GGUF`), which stay GGUF. A `diffusion_model.` prefix is taken off. A language model without the picture modules, a SenseNova A3B file or any other file is refused with a sentence |
| Tokenizer | `diffusion_models/sensenova-u1.6-tokenizer/` | the release's tokenizer and config (Qwen3's with the picture tokens). The download **SenseNova U1.6 tokenizer** installs it beside the model files, and each model download fetches it; the release's folder has its own. Without it the loader names the download |
| Step LoRAs | `loras/` | the 8-step LoRA (Comfy-Org) and the 4-step LoRA (`sensenova/SenseNova-U1.6-8B-MoT-LoRAs`, its ComfyUI file). Both ComfyUI names (`layers.N.self_attn.q_proj`) and the release's own (`language_model.model.layers.N.self_attn.q_proj_mot_gen`) are read; both go on the generation weights |

The bf16 single file and the GGUF Q4_0 file are declared downloads; they and the release's folder were checked by their headers (every
tensor name and shape of the network, nothing missing or extra, the config equal to the release's), not run. The runs below used the
int8 file.

## Nodes

- **Load SenseNova U1.6** (`LoadSenseNovaU16`): a single file or the release's folder; weight_dtype keeps a quantised file as it is (bf16
  files can be stored as fp8).
- **SenseNova text to image** (`SenseNovaTextToImage`): prompt, an optional negative (in place of the empty prompt the release guides
  against), the size by pixel budget (1m to 16m, m = 1024 x 1024) and aspect ratio (1:3 to 3:1), or exactly (sides in multiples of 32,
  65,536 to 16,777,216 pixels; other sizes are refused with a sentence), steps, CFG, shift and seed.
- **SenseNova edit** (`SenseNovaEdit`): one to four pictures (more through `more_images`) and an instruction. Each picture is brought to
  at most 2048 x 2048 pixels (more than two share twice that) and read by the model's vision embedding; the instruction may place them
  with `<image>`, else they come first (`Image-1:`, `Image-2:`, ... when there are several). The output has the first picture's aspect
  ratio at about 2048 x 2048 pixels unless width and height are set.
- **SenseNova self-correct** (`SenseNovaSelfCorrect`): the release's interleaved generation with the generation system message and thinking
  off: the model makes a picture, then may write a critique of it with its language head and make a revised picture from the prompt
  and the first one. Outputs the first picture, the critique (streamed to the node while it is written) and the revised picture. When
  the model finds nothing to correct it ends after the first picture: the revised picture is then the first one, the critique is
  empty and the node warns. A picture given to the node is corrected instead of a new one.
- LoRAs go on with **Load LoRA**. The denoising loop runs inside the three generating nodes over the language model's cached prompt; the
  shared Sampler refuses the family.

## Defaults

| What | Steps | CFG | Size |
|---|---|---|---|
| Text to image | 50, timestep shift 3, euler on the clean-picture prediction | 4, against the empty prompt | 4m at 9:16 (1536x2720); the template 4m at 4:3 (2336x1760) |
| Edit | 50 | 4 on the instruction, 1 on the pictures (the release's text and image guidance) | from the first picture |
| Self-correction | 50 for each picture | 4 | 4m at 9:16, or from the given picture |
| 8-step / 4-step LoRA | 8 / 4 | 1, one pass a step | as above |

The noise is Graft's seeded noise, so a seed does not give the release's own picture.

## Workflows

Templates: **SenseNova U1.6 text to image** (the model card's quick-start prompt) and **SenseNova U1.6 edit a picture**. Examples:
`sensenova-u1.6-8-step-lora`, `sensenova-u1.6-4-step-lora` and `sensenova-u1.6-self-correct` (the release's MIDNIGHT JAZZ prompt).

## What ran

On a 24 GB card with the int8 file, the whole model on the card:

| Run | Size | Peak memory of the node |
|---|---|---|
| The model card's quick start (50 steps, CFG 4) | 2336x1760 (4.1 megapixels) | 19.0 GB |
| Editing showcase `portrait-02` (the orchid over the eye to an orange gerbera) | 1760x2368 | 20.4 GB |
| Self-correction, the release's MIDNIGHT JAZZ prompt (seeds 42, 7 and 1) | 1536x2720 | 19.5 GB |
| Self-correction, the release's Shanghai travel-guide prompt (its self-correction showcase) | 1536x2720, two pictures | 21.1 GB |
| 8-step LoRA, 4-step LoRA (CFG 1) | 2336x1760 | 19.1 GB |

The quick start shows the same scene as the release's showcase picture: the freckled woman in the lime plaid suit, low and wide from
below, the red-orange facade, the paper cone of pastries and the glossy pastry in the corner. The edit replaces the orchid with an
orange gerbera and keeps the freckles, the other eye, the lips and the white background, as the release's published result does. The
pictures do not match the published ones pixel for pixel (another noise generator).

Self-correction: on the MIDNIGHT JAZZ prompt the first poster reads "MIDNIGHT JAZZ" and "May 12" as asked, and the model ended
after it without a critique, so the revised picture is the first one (three seeds; at seed 1 the small lines under the date are
illegible and were not corrected either). On the release's Shanghai travel-guide prompt, its own self-correction showcase, the model
wrote a critique in the release's form (boxes on the picture and the text each should read, such as the title line to "行程时间：两天一晚"
and "Day1-Day2") and made a revision in which those labels read as the critique said.

## Assets (@name)

With [assets](../contracts/core-api.md#11-assets-provisional), write `@name` in the prompt instead of wiring files: **SenseNova edit** gets the pictures on `image` to `image_4` and the rest through `more_images`, with `<image>` where each is first mentioned.

## Limits

- The bf16 single file, the release's folder and the GGUF files are checked by their headers only; the runs above used the int8 file.
- Self-correction runs the language head greedily over the whole picture context; a critique of a picture with many text errors is
  long, and `max_new_tokens` (8192, as released) bounds it.
- The prompt enhancer of the release (Qwen3.5-9B PE) is not included.
- Self-correction was trained on infographics; on a picture without errors the model stops after the first picture.
- Thinking mode is not offered: the nodes run the release's no-think paths.
