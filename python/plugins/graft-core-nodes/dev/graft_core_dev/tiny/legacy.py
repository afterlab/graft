"""Tiny SDXL and FLUX.1 chains: the shared latent, sampling and VAE nodes on tiny random networks (CPU, seconds).

    python -m graft_core_dev.tiny.legacy --save hashes.json      # record
    python -m graft_core_dev.tiny.legacy --compare hashes.json   # same hashes, else exit 1

The networks are diffusers' own classes with tiny configs and seeded weights, registered with the model manager the
way a loader node registers them, so EmptyLatent -> SetLatentNoiseMask -> Sampler / SamplerAdvanced -> LatentUpscale ->
VAEDecode / VAEEncode run their real code (family lookups, sampling specs, adapters, VAE dispatch). A change to those
shared paths that is meant to keep SDXL and FLUX.1 outputs identical keeps these hashes identical.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import graft as g
import torch

PLUGIN = Path(__file__).resolve().parents[3]


def _seeded(module: torch.nn.Module, seed: int) -> torch.nn.Module:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for _, p in sorted(module.named_parameters()):
            p.copy_(torch.randn(p.shape, generator=gen) * 0.05)
    return module.eval()


def tiny_unet() -> torch.nn.Module:
    from diffusers import UNet2DConditionModel

    from graft_core.sdxl.attention import route_through_attention

    return route_through_attention(_seeded(UNet2DConditionModel(
        sample_size=8, in_channels=4, out_channels=4, down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
        up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"), block_out_channels=(32, 64), layers_per_block=1, cross_attention_dim=32,
        attention_head_dim=(2, 4), transformer_layers_per_block=(1, 1), addition_embed_type="text_time", addition_time_embed_dim=8,
        projection_class_embeddings_input_dim=16 + 6 * 8, norm_num_groups=8, use_linear_projection=True), 1).to(torch.float32))


def tiny_flux(guidance: bool) -> torch.nn.Module:
    from diffusers import FluxTransformer2DModel

    return _seeded(FluxTransformer2DModel(patch_size=1, in_channels=64, num_layers=1, num_single_layers=1, attention_head_dim=16,
                                          num_attention_heads=2, joint_attention_dim=32, pooled_projection_dim=16,
                                          guidance_embeds=guidance, axes_dims_rope=(4, 6, 6)), 2).to(torch.bfloat16)


def tiny_vae(channels: int) -> torch.nn.Module:
    from diffusers import AutoencoderKL

    vae = AutoencoderKL(in_channels=3, out_channels=3, down_block_types=("DownEncoderBlock2D",) * 4,
                        up_block_types=("UpDecoderBlock2D",) * 4, block_out_channels=(8, 8, 16, 16), layers_per_block=1,
                        latent_channels=channels, norm_num_groups=4, scaling_factor=0.5, shift_factor=0.1 if channels == 16 else None,
                        use_quant_conv=channels == 4, use_post_quant_conv=channels == 4)
    return _seeded(vae, 3).to(torch.float32)


def _cond(arch: str, seed: int, dim: int = 32, pooled: int = 16, tokens: int = 8) -> tuple[g.ConditioningValue, str]:
    gen = torch.Generator().manual_seed(seed)
    entry = g.CondEntry(cross_attn=torch.randn(1, tokens, dim, generator=gen), pooled=torch.randn(1, pooled, generator=gen))
    return g.ConditioningValue(arch=arch, entries=[entry]), f"Conditioning<{arch}>"


def chains(host) -> dict[str, list[dict]]:
    def model(key: str, arch: str, build, **extra) -> tuple[g.ModelHandle, str]:
        descriptor = {"loader": "tiny", "key": key, "arch": arch, "name": key, "bytes": 1 << 20, **extra}
        return host.model(descriptor, load=build, label=key), f"Model<{arch}>"

    def vae(key: str, arch: str, channels: int) -> tuple[g.ModelHandle, str]:
        descriptor = {"loader": "tiny", "key": key, "arch": arch, "name": key, "bytes": 1 << 20, "can_encode": True,
                      "latent_channels": channels}
        return host.model(descriptor, load=lambda: tiny_vae(channels), label=key), f"Vae<{arch}>"

    gen = torch.Generator().manual_seed(9)
    image = (g.ImageValue(tensor=torch.rand(1, 64, 64, 3, generator=gen)), "Image")
    mask = (g.MaskValue(tensor=(torch.arange(64).float()[None, None, :] > 31).float().expand(1, 64, 64).contiguous()), "Mask")
    out = {}
    for arch, net, ch in (("sdxl", lambda: tiny_unet(), 4), ("flux1.dev", lambda: tiny_flux(True), 16),
                          ("flux1.schnell", lambda: tiny_flux(False), 16)):
        m = model(f"tiny-{arch}", arch, net)
        v = vae(f"tiny-vae-{ch}", "flux1" if ch == 16 else "sdxl", ch)
        pos, neg = _cond(arch, 4), _cond(arch, 5)
        empty_arch = "flux1" if arch.startswith("flux1") else arch
        sampler = {"model": m, "positive": pos, "negative": neg, "latent": {"$from": "empty.latent"}, "seed": 7, "steps": 3, "cfg": 2.0,
                   "sampler": "euler", "scheduler": "normal", "denoise": 1.0}
        out[arch] = [
            {"id": "empty", "node": "EmptyLatent", "inputs": {"arch": empty_arch, "preset": "custom", "width": 64, "height": 64, "batch": 1}},
            {"id": "sample", "node": "Sampler", "inputs": sampler},
            {"id": "adv", "node": "SamplerAdvanced", "inputs": {**sampler, "latent": {"$from": "sample.latent"}, "steps": 4, "add_noise": True,
                                                                "start_step": 1, "end_step": 3, "return_leftover_noise": True}},
            {"id": "up", "node": "LatentUpscale", "inputs": {"latent": {"$from": "sample.latent"}, "method": "bilinear", "mode": "by_factor",
                                                             "factor": 1.5, "width": 96, "height": 96}},
            {"id": "decode", "node": "VAEDecode", "inputs": {"vae": v, "latent": {"$from": "sample.latent"}, "tiled": False,
                                                             "tile_size": 512, "overlap": 64}},
            {"id": "encode", "node": "VAEEncode", "inputs": {"vae": v, "image": image, "tiled": False, "tile_size": 512}},
            {"id": "mask", "node": "SetLatentNoiseMask", "inputs": {"latent": {"$from": "encode.latent"}, "mask": mask}},
            {"id": "inpaint", "node": "Sampler", "inputs": {**sampler, "latent": {"$from": "mask.latent"}, "denoise": 0.6}},
        ]
    return out


def resident(host, steps: list[dict]) -> list[dict]:
    """Tuples (value, type) become resident value descriptors, as an earlier node's outputs would be."""
    return [{**s, "inputs": {k: host.resident(*v) if isinstance(v, tuple) else v for k, v in s["inputs"].items()}} for s in steps]


def run(plugin: Path = PLUGIN) -> dict[str, dict[str, str]]:
    from graft_core_dev.tiny.chain import host_for, run as run_chain

    host = host_for(plugin)
    return {name: run_chain(host, resident(host, steps)).hashes() for name, steps in chains(host).items()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="legacy", description=__doc__.split("\n\n")[0])
    ap.add_argument("--save", type=Path)
    ap.add_argument("--compare", type=Path)
    ap.add_argument("--plugin", type=Path, default=PLUGIN, help="the graft-core-nodes folder whose code runs (default: this one)")
    args = ap.parse_args(argv)
    torch.manual_seed(0)
    hashes = run(args.plugin)
    print(json.dumps(hashes, indent=2))
    if args.save:
        args.save.write_text(json.dumps(hashes, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.compare:
        want = json.loads(args.compare.read_text(encoding="utf-8"))
        diff = [f"{c}.{k}: {want.get(c, {}).get(k)} -> {v}" for c, outs in hashes.items() for k, v in outs.items() if want.get(c, {}).get(k) != v]
        diff += [f"{c}.{k}: missing" for c, outs in want.items() for k in outs if k not in hashes.get(c, {})]
        print("identical" if not diff else "DIFFERENT:\n  " + "\n  ".join(diff))
        return 1 if diff else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
