# RelayVSR: sources

Ported (no code vendored as-is) from:

- kopperx/RelayVSR (Apache-2.0), inference code of "RelayVSR: Large-Small Model Collaboration for Efficient Real-World
  Video Super-Resolution":
  - `refvsr_inference/models/wan/transformer.py` (itself diffusers' WanTransformer3DModel, Apache-2.0, with the Wan
    Team's notice) -> `wan.py`: streaming one-frame forward, ring KV cache, fixed-end temporal RoPE, local spatial
    self-attention (`spatial_attention.py`'s Triton kernel and the FlexAttention mask replaced by banded masks through
    Graft's attention call, `local.py`), cached cross-attention to the stored prompt;
  - `refvsr_inference/models/wan/lq_proj.py` -> `wan.LQProj`; `sampling.py` / `flow.py` -> the one Euler step at
    t = 1000 in `pipeline.py`;
  - `refvsr_inference/models/flash/{model,_flashvsr_ops,_local_attention}.py` -> `flash.py` and the centred window rule
    of `local.py`;
  - `refvsr_inference/runtime/streaming.py` -> `pipeline.py` (reference frames every window - 1 frames and at the last,
    decoder history reset per window, overlap frame decoded but not emitted twice).
- ModelTC/LightX2V (Apache-2.0) `lightx2v/models/networks/relayvsr/{geometry,wan_infer,flash_model_infer}.py`: the
  native x2 geometry (the reference model pixel-unshuffles the frame by 8 without the 4x upsample; the decoder's third
  encoder conv has stride 2; the same 16x pixel-shuffle head; inputs padded to 16 px).

Beyond the release: `blend` (node input "Window blend", 4) decodes the frames after a window end also with the references and
history of the window before and fades over, because the release's change of references is visible as a one-frame jump of fine
texture; `blend = 0` gives the release's frames. Changes: original Wan parameter names (the repackaged Comfy-Org/RelayVSR files) with a rename of the release's
diffusers names; RoPE angles in float32 (the release builds the Wan tables in float64 and rounds the rotated result to
the compute dtype); no FlexAttention, Triton or torch.compile; one video per call (batch 1, as the release streams);
frames come in as 0..1 floats instead of uint8, so they are not rounded to 8 bits before the model; the reference noise
comes from Graft's seeded noise source (one draw per reference frame) instead of one CUDA generator.

Weights: Comfy-Org/RelayVSR (repackaged int8 ConvRot reference models and fp32 decoders of kopper/RelayVSR and
lightx2v/RelayVSR_X2, Apache-2.0).
