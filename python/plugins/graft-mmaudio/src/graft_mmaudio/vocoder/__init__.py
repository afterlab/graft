"""The two vocoders: BigVGAN (16 kHz, 80 mel bands) and BigVGAN v2 (44.1 kHz, 128 bands, 512x), built from their published configs."""

from __future__ import annotations

import torch

from graft_mmaudio.vocoder.bigvgan.env import AttrDict

# bigvgan_vocoder.yml of the MMAudio repo (the generator half of the training config).
CONFIG_16K = {
    "resblock": "1", "num_mels": 80, "upsample_rates": [4, 4, 2, 2, 2, 2], "upsample_kernel_sizes": [8, 8, 4, 4, 4, 4],
    "upsample_initial_channel": 1536, "resblock_kernel_sizes": [3, 7, 11], "resblock_dilation_sizes": [[1, 3, 5]] * 3,
    "activation": "snakebeta", "snake_logscale": True,
}
# config.json of nvidia/bigvgan_v2_44khz_128band_512x (inference fields).
CONFIG_44K = {
    "resblock": "1", "num_mels": 128, "upsample_rates": [8, 4, 2, 2, 2, 2], "upsample_kernel_sizes": [16, 8, 4, 4, 4, 4],
    "upsample_initial_channel": 1536, "resblock_kernel_sizes": [3, 7, 11], "resblock_dilation_sizes": [[1, 3, 5]] * 3,
    "activation": "snakebeta", "snake_logscale": True, "use_tanh_at_final": False, "use_bias_at_final": False,
    "sampling_rate": 44100, "num_mels_out": 128,
}


def build(mode: str, config: dict | None = None) -> torch.nn.Module:
    """An uninitialised vocoder with weight norm in place (the checkpoints carry weight-norm parameters)."""
    if mode == "16k":
        from graft_mmaudio.vocoder.bigvgan.models import BigVGANVocoder

        return BigVGANVocoder(AttrDict(config or CONFIG_16K)).eval()
    from graft_mmaudio.vocoder.bigvgan_v2.bigvgan import BigVGAN

    return BigVGAN(AttrDict(config or CONFIG_44K), use_cuda_kernel=False).eval()


def load(mode: str, state: dict[str, torch.Tensor], config: dict | None = None) -> torch.nn.Module:
    """Build, load the generator weights and fold the weight norm away."""
    net = build(mode, config)
    try:
        net.load_state_dict(state)
    except RuntimeError:
        # a checkpoint saved without weight norm (plain conv weights)
        net.remove_weight_norm()
        net.load_state_dict(state)
    else:
        net.remove_weight_norm()
    for p in net.parameters():
        p.requires_grad_(False)
    return net
