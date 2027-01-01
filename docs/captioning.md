# Captions, descriptions and prompt enhancers

Text nodes in the `text/llm` category. All of them run in the Python worker and report progress while they work.

| Node | What it does | Model file |
|---|---|---|
| LLM generate | Text from a loaded LLM: a prompt rewrite, a caption, any chat answer. Pictures go in with a VL model file. | Load LLM (Qwen): Qwen3, Qwen3.5, Qwen3-VL, Qwen2.5-VL (bf16, fp16, fp8, int8, GGUF) |
| Describe image | One description per picture (batch in, list of texts out), default preset captions in one paragraph. | A VL file that ships its vision tower (Qwen3-VL, Qwen2.5-VL, Qwen3.5) |
| Caption (Florence-2) | Captions, object detection, region captions, OCR, phrase grounding. Boxes come out as text and as JSON in pixels. | A Florence-2 release (MIT): `model.safetensors`, with `config.json` and the tokenizer files beside it. Graft offers the large one with its files. No remote code is run. |
| Tag image (WD tagger) | Booru-style tags, most likely first, with the rating; threshold per category, exclude list, trigger-word prefix. | The WD EVA02 large tagger v3 (Apache-2.0): `model.safetensors` with `selected_tags.csv` beside it. Graft offers both. |
| Save text | Writes `.txt` files. With Save image's `files` connected, each text goes beside its picture with the same name (`photo_00001.png` to `photo_00001.txt`), the caption sidecar that training tools read. With a `folder`, the texts go there under the pictures' names. Mode `overwrite` (with a `folder`, only files Graft wrote) or `append` (a new line). | none |

## Presets

LLM generate and Describe take a preset: a system text, a wrapper for the prompt, sampling defaults and whether pictures are used.
Anything you set on the node (system, max tokens, temperature, top p, top k, greedy) wins over the preset.

- `generic_caption` and `qwen_image_layered_caption` carry Graft's own wording. The second one writes the prompt the Qwen-Image-Layered
  pipeline wants when you give it no caption (any Qwen VL file works).
- The model-specific enhancers (`qwen_image21_pe_t2i`, `qwen_image21_pe_i2i`, `flux3_upsampler_t2i`, `flux3_upsampler_edit`,
  `h3_image_pe`, `ltx25_enhance_t2v`, `ltx25_enhance_i2v`, `hunyuan15_rewrite`) set the sampling and picture rules of their release, but
  their system texts belong to the model releases and are not shipped. Put the text beside the model file as
  `<model file name>.<preset>.txt` (or `<preset>.txt`, or the file name the release uses); or paste it into the `system` input.
  A preset that cannot run without its text says where it looked.
- Greedy decoding gives the same text every run; the sampled presets follow the seed.

## Fast decoding

On a card, generation keeps a static KV cache sized for the prompt and the new tokens. `fast_decode` replays the one-token decode
step as a CUDA graph (`torch.compile` with the `cudagraphs` backend: the eager step's own kernels, so the text is the same as without
it); it saves kernel launches per token, which helps small models on long outputs, and its capture costs 10-20 s on the first
call (a 9B model already decodes at about the same speed without it). It falls back to the normal path
by itself when the setup refuses it (for example an allocator setting the graph capture does not accept). Pictures keep the dynamic
cache and run eagerly, and so does a model file with a quantised embedding table (w4a8, int8): its table stays in the computer's
memory, and a step that begins there cannot be recorded. Grouped w4a8 / w6a8 weights are decoded to int8 when the model is loaded for a card, so decoding runs on the
int8 matmul instead of unpacking the weights at every token.

Examples: `examples/image-captions.graft`, `examples/prompt-enhancer-qwen-image-21.graft`.
