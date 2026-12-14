# Sources of the Wan family

| What | From | Licence |
|---|---|---|
| Transformer (`network.py`): patch embedding, sinusoidal time embedding, 3-axis rotary embedding, self / cross attention with RMS-normed q and k, the CLIP image branch (`k_img`, `v_img`) and FLF2V's `emb_pos`, the modulated blocks and head, unpatchify | Wan-Video/Wan2.1 and Wan-Video/Wan2.2 `wan/modules/model.py` | Apache-2.0 |
| Per-token model time of TI2V 5B (frame 0 at t = 0) | Wan-Video/Wan2.2 `wan/textimage2video.py` | Apache-2.0 |
| Image-to-video conditioning (`nodes.py`): the 4-channel frame mask, gray frames between the pictures, CLIP ViT-H penultimate tokens | Wan-Video/Wan2.1 `wan/image2video.py`, `wan/first_last_frame2video.py`, `wan/modules/clip.py` | Apache-2.0 |
| Schedules and defaults (`config.py`): sigma shifts, steps, guidance per expert, A14B boundaries, fps, the default negative prompt | Wan-Video/Wan2.1 and Wan2.2 `wan/configs/*.py`, `generate.py` | Apache-2.0 |
| diffusers LoRA name map (`lora_keys.py`) and the oracle's weight conversion | diffusers 0.43 `loaders/single_file_utils.py` `convert_wan_transformer_to_diffusers` | Apache-2.0 |

A port with the release's parameter names; attention and the block loop run on the shared call sites. No watermark is
applied upstream.
