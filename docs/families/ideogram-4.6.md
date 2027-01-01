# Ideogram 4.6

Ideogram 4.6 dev: a single-stream DiT of 34 blocks (width 4608, 18 heads of 256) over the 32-channel FLUX.2 latent packed
2 x 2 (128 values a token), conditioned by 13 hidden states of Qwen3-VL-8B, decoded by the FLUX.2 VAE with the release's own latent statistics. It
draws text well and edits from reference pictures. Ported from diffusers (Apache-2.0) and the release's reference code
(ideogram-oss, Apache-2.0); [SOURCE.md](../../python/plugins/graft-core-nodes/src/graft_core/families/ideogram46/SOURCE.md) lists what came from where.

**Licence.** The weights are under the [Ideogram 4.6 Non-Commercial License](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev/blob/main/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL)<sup>R</sup>:
the weights are free to use below 1 million USD yearly revenue, and above it you need a licence from Ideogram (not to offer it as a service for others; the licence has the exact terms). The community LoRAs below are made from it and carry the same licence. The files are gated: accept
the terms on the model's Hugging Face page, then save a Hugging Face token in Preferences > Models. The download question
names the gate and the licence. It downloads only when you ask for it.

## Files

| Role | Where | Notes |
|---|---|---|
| Transformer | `diffusion_models/` | the single-file release (ideogram-ai/Ideogram-4.6-dev-Comfy): `ideogram_4.6_int8_convrot` (ConvRot int8, stays int8) or `ideogram_4.6_bf16`, read by their headers, bare or with a `model.diffusion_model.` / `diffusion_model.` prefix. Detected as `ideogram46` by `llm_cond_proj` and `reference_latent_indicator`. A diffusers-layout file and an Ideogram 4 transformer (no reference projection) are refused with a sentence that says so |
| Text encoder | `text_encoders/` | a Qwen3-VL-8B file (any layout and storage Load text encoder reads; the release's `qwen3vl_8b_int8_convrot` is the file Qwen-Image 2.1 uses); `family: ideogram46` |
| VAE | `vae/` | the FLUX.2 VAE (`flux2-vae`); Load VAE with `family: ideogram46` applies the release's latent statistics |
| LoRA | `loras/` | diffusers / PEFT names (`transformer.layers.N.attention.to_q`, split q, k and v land in the fused `qkv`) and ComfyUI names (the network's own, `diffusion_model.layers.N.attention.qkv`) |
| Magic prompt | `loras/` | the release's LoRA for the Qwen3-VL-8B (`qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16`) and its `system_prompts.json` beside it (a download of its own: the system prompts are the release's text and are not shipped with Graft) |

## Nodes

- **Load Ideogram 4.6 model** (`LoadIdeogram46Model`): the transformer; `variant` dev / 2step / 3step sets the schedule's step count for
  the step LoRAs.
- **Load text encoder** with `family: ideogram46`, **Load VAE** (the FLUX.2 VAE) with `family: ideogram46`.
- **Text encode (Ideogram 4.6)** (`TextEncodeIdeogram46`): the release's chat template, hidden states 1, 4, ..., 34 and 36 (the last
  before the final norm) interleaved per token, at most 2048 tokens (a longer prompt is refused with a sentence). The model was trained
  on JSON captions; plain prompts work too.
- **Fit Ideogram 4.6 reference** (`FitIdeogram46Reference`): sizes a reference picture as the release does (sides down to multiples
  of 32, at most 4096 x 4096 pixels, bicubic) and gives the picture and an empty latent of the output size: the size you wire, or the
  first reference's size when width and height are 0.
- **Reference latent** (shared): each encoded reference joins the conditioning; references are packed 4 x 4, at most 20,480 tokens
  in all.
- **Ideogram 4.6 magic prompt** (`Ideogram46MagicPrompt`): rewrites a short prompt into the JSON caption, as the release does: its LoRA
  on the Qwen3-VL-8B only while it writes (two calls, a brief and then the caption; one call with up to four pictures, for an edit
  instruction). Takes the model of **Load LLM** and the LoRA file; `system_prompts.json` must be beside the LoRA.
- **Ideogram 4.6 caption** (`Ideogram46Caption`): writes the JSON caption from fields, in the release's key order.
- **Ideogram 4.6 snapback** (`Ideogram46Snapback`): brings an edit back to the reference picture's size and, where the edit changed
  nothing, back to its own pixels (the release's `diff_snapback`, with scipy). On in the edit template; `enabled` turns it off.
- **Empty latent** (`arch: ideogram46`), **Sampler**, **VAE encode / decode**, **Load LoRA** are the shared nodes.

## Defaults and behaviour

- Flow matching, 12 Euler steps, CFG 1 (no guidance), on the release's resolution-aware logit-normal schedule
  (`ideogram_logit_normal`: mu 1.25 + 0.25 log(pixels / 512^2), std 2.25, logSNR clamped to -15..18).
- Sizes: 256 to 8192 pixels a side, at most 4096 x 4096 pixels in all, at most 6:1. Other sizes are refused with a sentence.
- Edits: the prompt is encoded without the generation suffix when the conditioning has references, as the release does.
  Entries with different reference layouts (a positive with references, a negative without) run one at a time.
- Step LoRAs: the 2-step DMD2 LoRA (variant 2step) and the 3-step eDMD LoRA (variant 3step) run the same schedule at 2 or 3 steps.
- Model patches hook `ideogram46.pre_blocks`, and the blocks run through the shared block runner.

## Workflows

Templates: **Ideogram 4.6 text to image** (2048 x 2048, 12 steps) and **Ideogram 4.6 edit a picture** (the picture as the reference
and the size, snapback on). Examples: `ideogram-4.6-2-step-lora`, `ideogram-4.6-3-step-lora`, `ideogram-4.6-magic-prompt`,
`ideogram-4.6-outpaint-lora` and `ideogram-4.6-upscale-lora`, each with the settings its LoRA's card gives.

## Run for 0.1.2

Each of these ran with the files named above (transformer, text encoder and magic prompt LoRA in their int8 or bf16 release files) and
the result was looked at:

- Text to image at 2048 x 2048 with "a photo of a cat holding a sign that says hello world": the sign reads "hello world".
- Edit a picture: `input/fox.jpg` with "put a red knitted scarf on the fox, keep everything else the same": the scarf is added and
  the rest of the photo is kept; snapback gives the photo's 1280 x 720 back.
- The 2-step and 3-step LoRA examples, the magic prompt (text to image, and an edit instruction from a picture), the outpaint
  example (the gray canvas is filled with more of the scene) and the restore example (640 x 360 to 2656 x 1488).
- The bf16 transformer file was checked by its header only (every tensor has its place and format); it was not run.

## Assets (@name)

With [assets](../contracts/core-api.md#11-assets-provisional), write `@name` in the prompt instead of wiring files: each picture is fitted as the release does (**Fit Ideogram 4.6 reference**), encoded and added as `image 1`, `image 2`.

## Limits

- The licence has a revenue limit: read it before you use the weights for work. See [Gated models](../models.md#gated-models) for the download.
- The 2-step LoRA can misspell words: with seed 42 the sign read "weorld"; the example uses seed 1. The 3-step LoRA and 12 steps
  spelled it right.
- The magic prompt needs the release's `system_prompts.json` beside its LoRA, and the text encoder file as Load LLM's model.
- Snapback works on the reference's size: an edit drawn at another size is brought back to it first.
- No inpainting mask: an outpaint is a gray canvas as the reference, as the outpaint LoRA's card says.
