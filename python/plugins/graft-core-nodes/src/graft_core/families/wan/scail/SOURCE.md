# Sources of SCAIL-2

| What | From | Licence |
|---|---|---|
| Network (`network.py`): the reference frame and the noisy clip through `patch_embedding` with 4 mask channels (ones / zeros), `patch_embedding_mask` over the 28-channel colour masks, `patch_embedding_pose` over the half-size pose latent, the token order [reference, clip, pose], the RoPE offsets (reference frame 0 / rows +120 when replacing, clip frames from 1 / 0, pose columns +120 with the full grid's rotations averaged 2 x 2), the head on the clip's tokens | zai-org/SCAIL-2 (branch wan-scail2) `wan/modules/model_scail2.py` | Apache-2.0 (code repository licence, checked before porting; the model card says MIT) |
| Conditioning (`nodes.py`, `masks.py`): reference latent, pose video at half size through the VAE, the 7-colour mask compression to 28 latent channels, the reference's CLIP tokens, defaults (UniPC, shift 3, guidance 5, 40 steps, 16 fps, empty negative prompt) | zai-org/SCAIL-2 `wan/scail.py`, `wan/utils/scail_utils.py`, `generate.py`, `wan/configs/*.py`, README (mask semantics) | Apache-2.0 |

The Wan DiT itself is Graft's port (`families/wan/network.py`). Not ported: long-clip segments with clean history
frames, the experimental additional references. No watermark is applied upstream.
