"""The step and the output adapters of Marigold v2 as released, for tests/test_tatami.py.

Copied from huawei-bayerlab/marigold-v2 at 9926d93b0780de5f64bee20895b25a56a98ffbf8 (Apache-2.0, Copyright Huawei Bayer Lab and
the Marigold v2 authors): `QwenImageEdit2509Step.__call__` of experiments/20260316_qwen_depth/network_graph.py and
`FolderNormalizeSurfaceNormals`, `FolderRGBAlbedoPrediction` and `FolderDepthPrediction` of validation/folder_steps.py. Changed: the
registry's look-ups are arguments, the network's dtype is one too, and what does not apply here (feature caches) is left out."""

from __future__ import annotations

import torch
from diffusers import QwenImageEditPipeline


def step(diffuser, model_input: torch.Tensor, prompt_embeds: torch.Tensor, prompt_mask: torch.Tensor, *, run_dtype=torch.bfloat16,
         vae_scale_factor: int = 8, vae_dtype=torch.float32) -> torch.Tensor:
    model_input_4d = model_input[:, :, 0]
    B, C, H, W = model_input_4d.shape
    prompt_embeds = prompt_embeds.to(dtype=run_dtype)
    prompt_mask = prompt_mask.to(dtype=torch.bool)
    packed = QwenImageEditPipeline._pack_latents(model_input_4d, batch_size=B, num_channels_latents=C, height=H, width=W).to(run_dtype)
    # Fixed timestep t = 0.499, computed in bf16 exactly as during training.
    timestep = torch.full((B,), 499.0, dtype=torch.bfloat16) / 1000.0
    img_shapes = [[(1, H // 2, W // 2)]] * B
    model_pred = diffuser(hidden_states=packed, timestep=timestep, encoder_hidden_states=prompt_embeds, encoder_hidden_states_mask=prompt_mask,
                          img_shapes=img_shapes, guidance=None, attention_kwargs={}, return_dict=False)[0]
    model_pred = QwenImageEditPipeline._unpack_latents(model_pred, height=H * vae_scale_factor, width=W * vae_scale_factor,
                                                       vae_scale_factor=vae_scale_factor)  # [B, C, 1, H, W]
    return model_input.to(vae_dtype) - model_pred.to(vae_dtype)


def depth(decoded: torch.Tensor) -> torch.Tensor:
    return decoded.mean(dim=1, keepdim=True)


def normals(decoded: torch.Tensor, eps: float = 1.0e-6) -> torch.Tensor:
    decoded_float = decoded.float()
    magnitude = torch.linalg.vector_norm(decoded_float, dim=1, keepdim=True)
    out = decoded_float / magnitude.clamp_min(eps)
    out = torch.where(magnitude > eps, out, torch.zeros_like(out))
    return out.to(dtype=decoded.dtype)


def albedo(decoded: torch.Tensor) -> torch.Tensor:
    """Linear light."""
    return (decoded.float() + 1.0) * 0.5
