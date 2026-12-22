# Sources of the Ideogram 4.6 family

| What | From | Licence |
|---|---|---|
| Transformer (`network.py`): the packed [text][references][image] sequence, masked input projections, image and reference indicators, interleaved (t, h, w) MRoPE, adaLN blocks with tanh gates and sandwich RMS norms, SwiGLU, final layer | diffusers (main, commit 64e6f041) `models/transformers/transformer_ideogram4_6.py` (Copyright 2026 Ideogram AI and The HuggingFace Team); `Ideogram4EmbedScalar`, `Ideogram4FinalLayer` and `_rotate_half` imported from diffusers 0.43 `transformer_ideogram4.py` | Apache-2.0 |
| Positions (`network.py`): text (n, n, n), references after the text as Qwen-VL lays out pictures, image (0, h, w) + 65536 | diffusers `pipelines/ideogram4_6/pipeline_ideogram4_6.py` `_prepare_ids`, `_reference_position_ids` | Apache-2.0 |
| Single-file module names (fused `attention.qkv`, `attention.o`, `.comfy_attention.config` hints) | the header of the released files (ideogram-ai/Ideogram-4.6-dev-Comfy) | - |
| Text conditioning (`text.py`): the template, decoder layers 0, 3, ..., 33 and 35 (the last before the final norm), interleaved per token, 2048 tokens; no generation prompt with references | diffusers `Ideogram46Pipeline.encode_prompt` | Apache-2.0 |
| Schedule (`config.py`, `sampling/schedulers.py` `ideogram_logit_normal`): logit-normal quantiles, mu 1.25 + 0.25 log(pixels / 512^2), std 2.25, logSNR -15..18, 12 steps, no guidance | ideogram-oss/ideogram4.6 `scheduler.py`, `sampler_configs.py` | Apache-2.0 |
| Latent statistics (`config.py` `LATENT_SHIFT`, `LATENT_SCALE`; `components/vae/ideogram46.py`) | ideogram-oss/ideogram4.6 `latent_norm.py` | Apache-2.0 |
| Sizes and references (`config.py`, `adapter.py`, `nodes.py` `reference_size`): 256-8192 a side, 4096^2 pixels, 6:1, references on the 32-pixel grid, 4 x 4 packing, 20,480 tokens, the output at the first reference's size (PIL bicubic) | diffusers `Ideogram46Pipeline` (`_check_image_size`, `_snap_reference_size`, `_encode_reference_image`, `_resize_to_output_size`) | Apache-2.0 |
| Snapback (`snapback.py`), rewritten with scipy and numpy | diffusers `pipelines/ideogram4_6/snapback.py` `diff_snapback` | Apache-2.0 |
| Magic prompt (`prompt.py`): the two text-to-image calls, the edit call, reference shrinking, aspect ratios, answer parsing, the hooked LoRA, sampling settings | ideogram-oss/ideogram4.6 `lora_magic_prompt.py`, `magic_prompt.py`; the LoRA's `generation_config.json` | Apache-2.0 |
| JSON caption (`prompt.py` `caption`): key orders, palettes | ideogram-oss/ideogram4.6 `caption_verifier.py`, `docs/prompting.md` | Apache-2.0 |
| LoRA names (`lora_keys.py`): diffusers / PEFT `to_q / to_k / to_v / to_out.0`, ComfyUI names | diffusers `loaders/lora_conversion_utils.py` (`_convert_non_diffusers_ideogram4_lora_to_diffusers`) and the headers of the published LoRAs | Apache-2.0 |

No code of the release is vendored: the diffusers modules named above are imported from the installed package, the rest
is a port. The magic prompt's system prompts are the release's own text and are not shipped with Graft: they are read
from `system_prompts.json` beside the LoRA file (a declared download). The weights (the transformer, the magic prompt
LoRA and the community LoRAs made from it) are under the Ideogram 4.6 Non-Commercial License: free to use below 1 million USD yearly revenue, a licence from Ideogram above it (read the licence for the limit).
