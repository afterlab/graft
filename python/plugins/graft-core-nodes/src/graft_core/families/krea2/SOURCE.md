# Sources of the Krea 2 family

| What | From | Licence |
|---|---|---|
| Transformer (`network.py`): single-stream MMDiT, text fusion, gated GQA attention, zero-centred RMSNorm, time embedding, final layer | diffusers 0.43 `models/transformers/transformer_krea2.py` (Copyright 2026 Krea AI and The HuggingFace Team) | Apache-2.0 |
| Original module names and the diffusers name map (`inspect.py`) | diffusers 0.43 `loaders/single_file_utils.py` `convert_krea2_transformer_checkpoint_to_diffusers` | Apache-2.0 |
| Text conditioning (`text.py`): system prefix, fixed-length layout with the suffix after the padding, cumulative valid-token positions, taps 2, 5, ..., 35 | diffusers 0.43 `pipelines/krea2/pipeline_krea2.py` `Krea2Pipeline.get_text_hidden_states` | Apache-2.0 |
| Schedules (`config.py`): dynamic mu 0.5 at 256 tokens to 1.15 at 6400, fixed mu 1.15 for the distilled Turbo, cond-anchored guidance | diffusers 0.43 `Krea2Pipeline` | Apache-2.0 |
| LoRA names (`lora_keys.py`): original names, `diffusion_model.` and ai-toolkit `base_model.model.` prefixes | diffusers 0.43 `loaders/lora_conversion_utils.py` `_convert_non_diffusers_krea2_lora_to_diffusers` | Apache-2.0 |
| Raw defaults: 52 steps, guidance 3.5 | the Krea 2 Raw model card | - |
| Reference editing (`edit.py`): reference tokens at RoPE frame k + 1 joined to the sequence at the same time, the aligned placement with fractional centre offsets, the fit protocol (`fit_pixels`: the 8 % near-aspect fill, the fit-inside crop onto the 16-pixel grid, bilinear with antialias) and the legacy crop, the grounded instruction encoding (one vision block per picture, 768-pixel grounding cap) | krea2edit-trainer `docs/GEOMETRY.md` and `krea2_edit.py` (`predict_velocity_edit`, `_fit_prep`, `_fit_ref`, `_encode_image_prompt`) | Apache-2.0 |
| The "beside" placement (reference columns shifted past the canvas) | the position shift for conditions that are not spatially aligned, OminiControl (Tan et al., arXiv 2411.15098) | paper |
| The reference boost (`log_boost`: an additive log(boost) on the target-to-reference attention logits) | the additive attention-logit bias of eDiff-I's paint-with-words (Balaji et al., arXiv 2211.01324) | paper |

The diffusers code is read from the installed package; the classes `Krea2RotaryPosEmbed` and `apply_rotary_emb` are
imported from it, the rest is a port with the original parameter names. No watermark is applied upstream. The edit
recipe is written from the Apache-2.0 trainer and the two papers above (no code of theirs is vendored).
