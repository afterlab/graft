# Sources of families/moss

Written from these Apache-2.0 sources (no code copied verbatim beyond the maths they define; no GPL source was read):

| What | Source |
|---|---|
| DiT (`MOSSImageTransformer`: single stream, shared block modulation, text refiner, situ MLP, RoPE bands, per-item text lengths, skip layers) | OpenMOSS `pipeline_moss_image.py` (MOSS-Image-SFT / -Base Hugging Face repos), Apache-2.0 |
| Prompt encoding (chat template with thinking on, last hidden state, 4096 tokens, one unpadded forward per prompt), sampling (Euler, sigma shift 5, CFG 3, unconditional skip of block 22), latent unpacking | the same file (`MOSSImagePipeline`, `MOSSImageScheduler`) and the release's `USERGUIDE.md` |
| Single-file key layout (fused `proj.qkv`, int8 / ConvRot files), config from shapes | github.com/OpenMOSS/MOSS-Image `comfyui/moss-image/` (Apache-2.0) and the Comfy-Org/MOSS-Image file headers |
| Reference branch of the edit LoRA (references at t = 0, reference queries attending only to reference keys, K/V reused across steps and CFG sides) | the edit LoRA's published model card and its `adapter_config` (`edit_contract: ref-prefix-only-t0__target-text-original-moss-v1`); its project code is GPL-3.0 and was not read |
| Layout prompt format (`summary` / `items`, `abs_centralized` `yxyx` boxes) | the release README / USERGUIDE |

Weights are not part of Graft: MOSS-Image (OpenMOSS-Team, Comfy-Org repackage) and Kromoss (lodestones) are Apache-2.0; the user downloads
them. Differences from the reference: RoPE frequencies are computed once per device (the file's `rope.bands` is ignored), the
reference's scheduler snaps sigmas to its 1000-step training grid and ends its step schedule at sigma 0.024, Graft's shared
`simple` schedule does neither; the reference RoPE of the edit LoRA's references (axis r = reference number, frame axis 0) is an
inference from the published description (UNCONFIRMED until the real-weight run).
