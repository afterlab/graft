"""Tiny-weights differential of the HunyuanVideo 1.5 port against diffusers on the CPU (train-plan section 5, 3c).

`python -m graft_hunyuan_video_dev.oracle`: a tiny `HunyuanVideo15Transformer3DModel` (2 blocks of 2 x 32, MeanFlow on and
off) and a tiny `AutoencoderKLHunyuanVideo15` with random weights, renamed to the release's names and loaded into this
pack's modules; T2V (no image tokens, a padded prompt, no glyph tokens) and I2V (image tokens, glyph tokens) calls, and the
VAE encoder / decoder on a 5-frame clip, compared in float32. Prints the largest differences; exit 1 past the tolerance.
"""

from __future__ import annotations

import re
import sys

import torch

TOL = 2e-4


def dit_to_release(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """diffusers HunyuanVideo15Transformer3DModel names -> the release's (q / k / v fused, norm_out halves swapped)."""
    out: dict[str, torch.Tensor] = {}
    fused: dict[str, dict[str, torch.Tensor]] = {}
    simple = [
        (r"^x_embedder\.proj\.", "img_in.proj."),
        (r"^time_embed\.timestep_embedder\.linear_1\.", "time_in.mlp.0."),
        (r"^time_embed\.timestep_embedder\.linear_2\.", "time_in.mlp.2."),
        (r"^time_embed\.timestep_embedder_r\.linear_1\.", "time_r_in.mlp.0."),
        (r"^time_embed\.timestep_embedder_r\.linear_2\.", "time_r_in.mlp.2."),
        (r"^context_embedder\.proj_in\.", "txt_in.input_embedder."),
        (r"^context_embedder\.time_text_embed\.timestep_embedder\.linear_1\.", "txt_in.t_embedder.mlp.0."),
        (r"^context_embedder\.time_text_embed\.timestep_embedder\.linear_2\.", "txt_in.t_embedder.mlp.2."),
        (r"^context_embedder\.time_text_embed\.text_embedder\.linear_1\.", "txt_in.c_embedder.linear_1."),
        (r"^context_embedder\.time_text_embed\.text_embedder\.linear_2\.", "txt_in.c_embedder.linear_2."),
        (r"^context_embedder\.token_refiner\.refiner_blocks\.(\d+)\.norm1\.", r"txt_in.individual_token_refiner.blocks.\1.norm1."),
        (r"^context_embedder\.token_refiner\.refiner_blocks\.(\d+)\.norm2\.", r"txt_in.individual_token_refiner.blocks.\1.norm2."),
        (r"^context_embedder\.token_refiner\.refiner_blocks\.(\d+)\.attn\.to_out\.0\.", r"txt_in.individual_token_refiner.blocks.\1.self_attn_proj."),
        (r"^context_embedder\.token_refiner\.refiner_blocks\.(\d+)\.ff\.net\.0\.proj\.", r"txt_in.individual_token_refiner.blocks.\1.mlp.fc1."),
        (r"^context_embedder\.token_refiner\.refiner_blocks\.(\d+)\.ff\.net\.2\.", r"txt_in.individual_token_refiner.blocks.\1.mlp.fc2."),
        (r"^context_embedder\.token_refiner\.refiner_blocks\.(\d+)\.norm_out\.linear\.", r"txt_in.individual_token_refiner.blocks.\1.adaLN_modulation.1."),
        (r"^context_embedder_2\.norm\.", "byt5_in.layernorm."),
        (r"^context_embedder_2\.linear_(\d)\.", r"byt5_in.fc\1."),
        (r"^image_embedder\.norm_in\.", "vision_in.proj.0."),
        (r"^image_embedder\.linear_1\.", "vision_in.proj.1."),
        (r"^image_embedder\.linear_2\.", "vision_in.proj.3."),
        (r"^image_embedder\.norm_out\.", "vision_in.proj.4."),
        (r"^cond_type_embed\.", "cond_type_embedding."),
        (r"^transformer_blocks\.(\d+)\.norm1\.linear\.", r"double_blocks.\1.img_mod.linear."),
        (r"^transformer_blocks\.(\d+)\.norm1_context\.linear\.", r"double_blocks.\1.txt_mod.linear."),
        (r"^transformer_blocks\.(\d+)\.attn\.norm_q\.", r"double_blocks.\1.img_attn_q_norm."),
        (r"^transformer_blocks\.(\d+)\.attn\.norm_k\.", r"double_blocks.\1.img_attn_k_norm."),
        (r"^transformer_blocks\.(\d+)\.attn\.norm_added_q\.", r"double_blocks.\1.txt_attn_q_norm."),
        (r"^transformer_blocks\.(\d+)\.attn\.norm_added_k\.", r"double_blocks.\1.txt_attn_k_norm."),
        (r"^transformer_blocks\.(\d+)\.attn\.to_out\.0\.", r"double_blocks.\1.img_attn_proj."),
        (r"^transformer_blocks\.(\d+)\.attn\.to_add_out\.", r"double_blocks.\1.txt_attn_proj."),
        (r"^transformer_blocks\.(\d+)\.ff\.net\.0\.proj\.", r"double_blocks.\1.img_mlp.fc1."),
        (r"^transformer_blocks\.(\d+)\.ff\.net\.2\.", r"double_blocks.\1.img_mlp.fc2."),
        (r"^transformer_blocks\.(\d+)\.ff_context\.net\.0\.proj\.", r"double_blocks.\1.txt_mlp.fc1."),
        (r"^transformer_blocks\.(\d+)\.ff_context\.net\.2\.", r"double_blocks.\1.txt_mlp.fc2."),
        (r"^proj_out\.", "final_layer.linear."),
    ]
    split = [
        (r"^transformer_blocks\.(\d+)\.attn\.to_([qkv])\.(weight|bias)$", r"double_blocks.\1.img_attn_qkv.\3"),
        (r"^transformer_blocks\.(\d+)\.attn\.add_([qkv])_proj\.(weight|bias)$", r"double_blocks.\1.txt_attn_qkv.\3"),
        (r"^context_embedder\.token_refiner\.refiner_blocks\.(\d+)\.attn\.to_([qkv])\.(weight|bias)$",
         r"txt_in.individual_token_refiner.blocks.\1.self_attn_qkv.\3"),
    ]
    for key, value in state.items():
        if key.startswith("norm_out.linear."):
            scale, shift = value.chunk(2, dim=0)
            out["final_layer.adaLN_modulation.1." + key.rsplit(".", 1)[1]] = torch.cat([shift, scale])
            continue
        hit = False
        for rx, repl in split:
            m = re.match(rx, key)
            if m:
                fused.setdefault(re.sub(rx, repl, key), {})[m.group(2)] = value
                hit = True
                break
        if hit:
            continue
        for rx, repl in simple:
            if re.match(rx, key):
                out[re.sub(rx, repl, key)] = value
                hit = True
                break
        if not hit:
            raise KeyError(f"no release name for {key}")
    for key, parts in fused.items():
        out[key] = torch.cat([parts["q"], parts["k"], parts["v"]])
    return out


def vae_to_release(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    rules = [(r"\.down_blocks\.(\d+)\.resnets\.(\d+)\.", r".down.\1.block.\2."), (r"\.down_blocks\.(\d+)\.downsamplers\.0\.", r".down.\1.downsample."),
             (r"\.up_blocks\.(\d+)\.resnets\.(\d+)\.", r".up.\1.block.\2."), (r"\.up_blocks\.(\d+)\.upsamplers\.0\.", r".up.\1.upsample."),
             (r"\.mid_block\.resnets\.0\.", ".mid.block_1."), (r"\.mid_block\.resnets\.1\.", ".mid.block_2."),
             (r"\.mid_block\.attentions\.0\.to_([qkv])\.", r".mid.attn_1.\1."), (r"\.mid_block\.attentions\.0\.", ".mid.attn_1."),
             (r"\.conv_shortcut\.", ".nin_shortcut.")]
    out = {}
    for key, value in state.items():
        for rx, repl in rules:
            key = re.sub(rx, repl, key)
        out[key] = value
    return out


def _jitter(module: torch.nn.Module, seed: int) -> None:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for _name, p in module.named_parameters():
            p.copy_(torch.randn(p.shape, generator=gen) * (0.2 if p.ndim > 1 else 0.5) + (1.0 if p.ndim == 1 and _name.endswith(("weight", "gamma")) and "norm" in _name else 0.0))


def _max(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max() / b.float().abs().max().clamp_min(1e-6))


def check_dit(meanflow: bool) -> list[tuple[str, float]]:
    from diffusers import HunyuanVideo15Transformer3DModel

    from graft_hunyuan_video.network import HunyuanVideo15DiT, config_from_shapes, fused_shapes

    torch.manual_seed(0)
    ref = HunyuanVideo15Transformer3DModel(in_channels=65, out_channels=32, num_attention_heads=2, attention_head_dim=32, num_layers=2,
                                           num_refiner_layers=1, text_embed_dim=48, text_embed_2_dim=40, image_embed_dim=24,
                                           rope_axes_dim=(4, 14, 14), use_meanflow=meanflow).eval()
    _jitter(ref, 1)
    state = dit_to_release(ref.state_dict())
    cfg = config_from_shapes(fused_shapes({k: tuple(v.shape) for k, v in state.items()}))
    mine = HunyuanVideo15DiT(cfg).eval()
    missing, unexpected = mine.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise SystemExit(f"DiT names: missing {missing[:5]}, unexpected {unexpected[:5]}")
    gen = torch.Generator().manual_seed(3)
    x = torch.randn(1, 65, 3, 4, 6, generator=gen)
    sigma = torch.tensor([0.7])
    txt = torch.randn(1, 10, 48, generator=gen)
    txt_mask = torch.tensor([[1] * 7 + [0] * 3])
    glyph = torch.randn(1, 6, 40, generator=gen)
    out = []
    r = torch.tensor([0.4 * 1000.0]) if meanflow else None
    for name, vision, gmask in (("t2v", None, torch.zeros(1, 6, dtype=torch.long)), ("i2v+glyph", torch.randn(1, 9, 24, generator=gen),
                                                                                       torch.tensor([[1, 1, 1, 1, 0, 0]]))):
        with torch.no_grad():
            want = ref(hidden_states=x, timestep=sigma * 1000.0, encoder_hidden_states=txt, encoder_attention_mask=txt_mask,
                       timestep_r=r, encoder_hidden_states_2=glyph, encoder_attention_mask_2=gmask,
                       image_embeds=torch.zeros(1, 9, 24) if vision is None else vision, return_dict=False)[0]
            got = mine(x, sigma, txt, txt_mask.bool(), byt5=glyph, byt5_mask=gmask.bool(), vision=vision,
                       timestep_r=None if r is None else r / 1000.0)
        out.append((f"dit {'meanflow ' if meanflow else ''}{name}", _max(got, want)))
    return out


def check_vae() -> list[tuple[str, float]]:
    from diffusers import AutoencoderKLHunyuanVideo15

    from graft_hunyuan_video import vae as V

    torch.manual_seed(0)
    ref = AutoencoderKLHunyuanVideo15(latent_channels=4, block_out_channels=(8, 16, 32, 64, 64)).eval()
    _jitter(ref, 2)
    state = vae_to_release(ref.state_dict())
    mine = V.HunyuanVideo15VAE(V.config_from_shapes({k: tuple(v.shape) for k, v in state.items()})).eval()
    missing, unexpected = mine.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise SystemExit(f"VAE names: missing {missing[:5]}, unexpected {unexpected[:5]}")
    gen = torch.Generator().manual_seed(4)
    x = torch.rand(1, 3, 5, 64, 64, generator=gen)
    z = torch.randn(1, 4, 2, 4, 4, generator=gen)
    with torch.no_grad():
        enc_ref = ref.encoder(x * 2 - 1)
        enc = mine.encoder(x * 2 - 1)
        dec_ref = ref.decoder(z)
        dec = mine.decoder(z)
    return [("vae encoder", _max(enc, enc_ref)), ("vae decoder", _max(dec, dec_ref)),
            ("vae shapes", 0.0 if tuple(enc.shape) == (1, 8, 2, 4, 4) and tuple(dec.shape) == (1, 3, 5, 64, 64) else 1.0)]


def main() -> int:
    rows = check_dit(False) + check_dit(True) + check_vae()
    bad = 0
    for name, err in rows:
        ok = err <= TOL
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name}: max relative difference {err:.2e}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
