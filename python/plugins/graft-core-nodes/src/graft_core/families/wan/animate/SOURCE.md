# Sources: Wan 2.2 Animate and Animate-2

| File | Ported from | Licence |
|---|---|---|
| `network.py` | Wan-Video/Wan2.2 `wan/modules/animate/model_animate.py` (WanAnimateModel), `face_blocks.py` (FaceEncoder, FaceAdapter, FaceBlock), `motion_encoder.py` (the LIA Generator: EncoderApp, EqualConv2d / EqualLinear / FusedLeakyReLU, the FIR blur, the QR motion directions), rev 1ea34ff | Apache-2.0 |
| `nodes.py` (Wan animate to video, decode) | Wan-Video/Wan2.2 `wan/animate.py` (segments of 77 frames, the reference latent frame, `get_i2v_mask`, previous-segment frames, replacement background and mask, `inputs_padding`, `padding_resize`) | Apache-2.0 |
| `preprocess.py` | Wan-Video/Wan2.2 `wan/modules/animate/preprocess/` `pose2d.py` (YOLO and ViTPose ONNX inference), `pose2d_utils.py` (bbox, crop, mmpose-derived heatmap decoding), `human_visualization.py` (`draw_aapose_new`, `draw_handpose_new`), `utils.py` (`get_face_bboxes`, `get_aug_mask`, `get_mask_body_img`, `get_frame_indices`), `process_pipepline.py` (non-retarget and replacement modes, `get_mask`) | Apache-2.0 |
| `preprocess.py` (SAM2 key names) | huggingface/transformers `models/sam2_video/convert_sam2_video_to_hf.py` (`replace_keys`, `get_config`); the model is transformers' `Sam2VideoModel` | Apache-2.0 |
| `animate2.py` | huggingface/diffusers `models/transformers/transformer_wan_animate_2.py` (WanAnimate2Transformer3DModel: reference pass, cached in-context attention, its block mask written as per-frame attention), `modular_pipelines/wan_animate_2/` (segment flow, reference prompt, defaults) | Apache-2.0 |

Model weights are not part of the code: the Animate DiT and relight LoRA (Comfy-Org repackaging of Wan-AI/Wan2.2-Animate-14B),
the detector, pose and SAM2 checkpoints of Wan-AI/Wan2.2-Animate-14B `process_checkpoint/`, the Animate-2 DiT of
Wan-AI/Wan2.2-Animate-2-14B. The upstream LIA code the motion encoder comes from is reached only through the Wan2.2 copy
(Apache-2.0); ultralytics, OpenCV and the SAM2 package are not used.

Checked offline (CPU, tiny random weights):

- Animate network vs the official `WanAnimateModel` (flash attention replaced by SDPA): relative max difference 4.2e-7
  (`dev/graft_core_dev/families/wan_animate.py`, `oracle()`).
- Animate-2 network vs diffusers' `WanAnimate2Transformer3DModel` (reference pass, then the cached pass with its flex
  block mask, conditional and unconditional branch): 1.4e-6 and 1.6e-6.
- The SAM2 hiera-large checkpoint's 900 tensor names and shapes (read from the pickle's index, no tensor data) map onto
  `Sam2VideoModel` with no missing, unexpected or mis-shaped keys.

Known differences: the pose skeleton is drawn with Pillow (same geometry, other rasteriser), crops and resizes are
bilinear in torch (OpenCV `INTER_LINEAR` equivalent, small rounding differences), SAM2's small-hole filling
(`fill_hole_area=8`) and point-mask binarisation for its memory are transformers' defaults. The release's pose
retargeting (`retarget_pose.py`, FLUX Kontext edits) is not ported. No watermark is applied upstream.
