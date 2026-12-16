# Sources of Wan Fun (Control, Control-Camera)

| What | From | Licence |
|---|---|---|
| Fun input layout (control latent, frame mask, masked-video latent concatenated to the noisy latent), `ref_conv` reference tokens prepended as one more RoPE frame (their model time = the last token's), `control_adapter` (`network.py`) | aigc-apps/VideoX-Fun `videox_fun/models/wan_transformer3d.py`, `videox_fun/models/wan_camera_adapter.py` | Apache-2.0 |
| Conditioning (`nodes.py`): control video, start / end pictures with gray frames, the 5B start frame kept clean with model time 0, reference picture, zero latents when absent; defaults (Euler at shift 5, guidance 6, 50 steps; A14B boundary 0.9; 16 / 24 fps) | aigc-apps/VideoX-Fun `videox_fun/pipeline/pipeline_wan2_2_fun_control.py`, `videox_fun/utils/utils.py`, `examples/wan2.2_fun/predict_v2v_control*.py`, `config/wan2.2/*.yaml` | Apache-2.0 |
| Camera trajectories (`camera.py`): the RealEstate10K row layout, intrinsics refit, relative poses, Plücker rays, the folding of 4 pixel frames per latent frame, the preset moves | aigc-apps/VideoX-Fun `videox_fun/data/utils.py` (`process_pose_params`, `ray_condition`, `get_relative_pose`; marked there as from CameraCtrl), `comfyui/camera_utils.py` and `comfyui/comfyui_nodes.py` (camera presets) | Apache-2.0 (repository licence) |

The repository root licence of VideoX-Fun is Apache-2.0 (checked before reading its `comfyui/` folder). Graft's own
network (`families/wan/network.py`) is reused; only the Fun inputs are added. No watermark is applied upstream.
