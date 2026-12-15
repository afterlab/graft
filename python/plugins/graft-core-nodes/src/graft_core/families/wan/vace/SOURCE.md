# Sources of Wan VACE

| What | From | Licence |
|---|---|---|
| VACE branch (`network.py`): `vace_patch_embedding` over the 96-channel context, `vace_blocks` as Wan blocks with `before_proj` on block 0 and `after_proj` hints added to the base blocks of the evenly spaced layer list, the hint scale; hint k computed just before base block `layers[k]` (`patch.py`) | ali-vilab/VACE `vace/models/wan/modules/model.py` (`VaceWanAttentionBlock`, `BaseWanAttentionBlock`, `VaceWanModel.forward_vace`); the same layout in Wan-Video/Wan2.1 `wan/modules/vace_model.py` | Apache-2.0 |
| Context (`nodes.py`): inactive / reactive video latents with an all-ones mask (gray inactive video; a control video shorter than the clip continues gray, the reference's empty frame), the 8 x 8 pixel mask folded into 64 channels, reference pictures as one latent frame each before the clip with zero second half and zero mask, fitted on a white canvas, the reference frames dropped after sampling | ali-vilab/VACE `vace/models/wan/wan_vace.py` (`vace_encode_frames`, `vace_encode_masks`, `prepare_source`, `generate`) | Apache-2.0 |
| Defaults: Wan 2.1 VACE UniPC, shift 16, guide 5, 50 steps | Wan-Video/Wan2.1 `generate.py`; ali-vilab/VACE `vace/vace_wan_inference.py` | Apache-2.0 |
| Wan 2.2 VACE Fun A14B: the same branch on each expert (layer list 0, 5 ... 35, 96 context channels: the release's `config.json`), Flow (Euler) at shift 12, guide 5, 50 steps, expert boundary 0.875 | aigc-apps/VideoX-Fun `examples/wan2.2_vace_fun/predict_v2v_control_ref.py`, `config/wan2.2/wan_civitai_t2v.yaml`; alibaba-pai/Wan2.2-VACE-Fun-A14B `high_noise_model/config.json` | Apache-2.0 |

Graft's own network (`families/wan/network.py`) and blocks are reused; only the VACE branch is added, at the network's
patch points (seam SM2). The masked inpaint and outpaint modes of VACE are not exposed (no mask input). No watermark is applied
upstream.
