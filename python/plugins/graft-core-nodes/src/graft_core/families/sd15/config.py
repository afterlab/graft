"""The SD 1.x UNet and VAE configs (diffusers' own values for runwayml/stable-diffusion-v1-5, MIT-compatible numbers
only: no file is copied), built in code so no vendored folder is needed."""

from __future__ import annotations

SCALING_FACTOR = 0.18215  # SD 1.x VAE latent scale (SDXL: 0.13025)
CONTEXT_DIM = 768
LATENT_CHANNELS = 4


BASE_CHANNELS = 320


def unet_config(*, linear_projection: bool = False, base_channels: int = BASE_CHANNELS) -> dict:
    """UNet2DConditionModel config of an SD 1.x network. `linear_projection` is read from the file (proj_in is a
    2-D weight in some community checkpoints, a 1x1 convolution in the original ones); `base_channels` is the width of
    the first level (320; the tiny check files use a smaller one)."""
    return {
        "_class_name": "UNet2DConditionModel",
        "act_fn": "silu",
        "attention_head_dim": 8,
        "block_out_channels": [base_channels, base_channels * 2, base_channels * 4, base_channels * 4],
        "center_input_sample": False,
        "cross_attention_dim": CONTEXT_DIM,
        "down_block_types": ["CrossAttnDownBlock2D", "CrossAttnDownBlock2D", "CrossAttnDownBlock2D", "DownBlock2D"],
        "downsample_padding": 1,
        "dual_cross_attention": False,
        "flip_sin_to_cos": True,
        "freq_shift": 0,
        "in_channels": LATENT_CHANNELS,
        "layers_per_block": 2,
        "mid_block_scale_factor": 1,
        "norm_eps": 1e-05,
        "norm_num_groups": 32,
        "only_cross_attention": False,
        "out_channels": LATENT_CHANNELS,
        "sample_size": 64,
        "up_block_types": ["UpBlock2D", "CrossAttnUpBlock2D", "CrossAttnUpBlock2D", "CrossAttnUpBlock2D"],
        "upcast_attention": False,
        "use_linear_projection": linear_projection,
        "class_embed_type": None,
        "num_class_embeds": None,
        "resnet_time_scale_shift": "default",
        "transformer_layers_per_block": 1,
    }
