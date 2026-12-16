# Sources of Wan MAGREF

| What | From | Licence |
|---|---|---|
| Reference canvas (`compose.py`): the 1 / 2 / 3 / 4 / 6 / 8 block layouts, fit with aspect kept (Lanczos) and white centred padding, RGBA over white, the region mask and its "any pixel" reduction to the latent grid | MAGREF-Video/MAGREF `magref/subject2video.py` (`process_refimg`, `resize_and_pad`) | Apache-2.0 |
| Conditioning (`nodes.py`): the canvas as frame 0 with zero frames after it, the region mask on frame 0 of the I2V frame mask, CLIP ViT-H tokens of the canvas on both prompts; defaults (sigma shift 3, 40 steps, guide 5, 16 fps, the negative prompt with its camera-shake prefix) | MAGREF-Video/MAGREF `magref/subject2video.py` `generate`, `generate.py`, `magref/configs/magref_14B.py` | Apache-2.0 |
| Network | the Wan 2.1 I2V 14B network of `families/wan` (MAGREF's `magref/modules/model.py` is identical to Wan2.1's `wan/modules/model.py`) | Apache-2.0 |

Changes: the pictures keep their order (the release shuffles pictures and blocks at random); the frame mask covers the clip's
own frame count (the release builds it for 81 frames). No watermark is applied upstream.
