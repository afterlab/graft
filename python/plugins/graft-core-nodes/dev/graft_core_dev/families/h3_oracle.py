"""Tiny-weights differential check of the MiniMax H3 VAEs against diffusers (oracle-t214, offline, CPU).

    bash dev/oracle-t214.sh --run env PYTHONPATH=<sdk src>:<core src>:<core dev> python -m graft_core_dev.families.h3_oracle

The tiny modules of the family harness (h3.py) are converted to diffusers' names (to_qkv split per head, ff.w1's
[gate; value] reordered to diffusers' [value; gate]) and run through AutoencoderKLMiniMaxH3, ...Image and ...Audio:
encode (posterior mean and the seeded, float16-rounded conditioning sample), decode, temporal chunking with padding,
single frames and spatial tiling. Prints the largest difference per case and exits 1 when one exceeds the tolerance.
"""

from __future__ import annotations

import importlib.util
import math
import re
import sys
from pathlib import Path

import torch

TOL = 2e-4


def _harness():
    path = Path(__file__).with_name("h3.py")
    spec = importlib.util.spec_from_file_location("graft_family_h3", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def to_diffusers(state: dict[str, torch.Tensor], heads: int) -> dict[str, torch.Tensor]:
    out = {}
    for k, v in state.items():
        if k == "decoder.mask_token" or k.startswith("latents_"):
            continue
        k = re.sub(r"^encoder\.down\.(\d+)\.block\.(\d+)\.", r"encoder.down_blocks.\1.resnets.\2.", k)
        k = re.sub(r"^encoder\.down\.(\d+)\.downsample\.", r"encoder.down_blocks.\1.downsamplers.0.", k)
        k = k.replace(".nin_shortcut.", ".conv_shortcut.").replace("decoder.x_embedder.", "decoder.proj_in.")
        k = k.replace(".attn.to_out.", ".attn.to_out.0.").replace(".ff.w2.", ".ff.net.2.")
        if ".attn.to_qkv." in k:
            rows = v.unflatten(0, (heads, 3, -1))
            for i, name in enumerate("qkv"):
                out[k.replace(".to_qkv.", f".to_{name}.")] = rows[:, i].flatten(0, 1)
            continue
        if ".ff.w1." in k:
            gate, value = v.chunk(2, dim=0)
            out[k.replace(".ff.w1.", ".ff.net.0.proj.")] = torch.cat([value, gate])
            continue
        out[k] = v
    return out


def weight_normed(model: torch.nn.Module, state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Plain conv weights -> diffusers' weight_norm pairs (v = W, g = |W| per output slice, so g * v / |v| == W)."""
    want = model.state_dict()
    out = {}
    for k in want:
        if k.endswith(".weight_g") or k.endswith(".weight_v"):
            w = state[k[:-2]]
            out[k] = w if k.endswith("_v") else w.flatten(1).norm(dim=1).view(-1, *([1] * (w.ndim - 1)))
        else:
            out[k] = state[k]
    return out


def report(name: str, a: torch.Tensor, b: torch.Tensor, failures: list[str]) -> None:
    if a.shape != b.shape:
        failures.append(f"{name}: shape {tuple(a.shape)} vs diffusers {tuple(b.shape)}")
        print(f"FAIL {name}: shape {tuple(a.shape)} vs {tuple(b.shape)}")
        return
    d = (a.float() - b.float()).abs().max().item()
    ok = d <= TOL * max(1.0, b.float().abs().max().item())
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {tuple(a.shape)} max |diff| {d:.3g}")
    if not ok:
        failures.append(f"{name}: {d:.3g}")


def main() -> int:
    from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio, AutoencoderKLMiniMaxH3Image

    from graft_core.families.h3 import audio_vae as A
    from graft_core.families.h3 import video_vae as V
    from graft_core.families.h3 import vae_parts as P
    from graft_core.families.h3_image import vae as I

    torch.set_grad_enabled(False)
    h = _harness()
    video, image, audio = (m.float().eval() for m in h.modules(0))
    enc, dv, di = h.ENC, h.DEC_VIDEO, h.DEC_IMAGE
    heads = dv["dim"] // P.HEAD_DIM
    common = dict(latent_channels=dv["latent"], block_out_channels=enc["widths"], layers_per_block=enc["layers"],
                  decoder_num_layers=dv["layers"], decoder_num_attention_heads=heads, decoder_attention_head_dim=P.HEAD_DIM,
                  decoder_ffn_mult=dv["inner"] // dv["dim"], latents_mean=V.LATENTS_MEAN, latents_std=V.LATENTS_STD)
    failures: list[str] = []
    imean, istd = torch.tensor(P.IMAGENET_MEAN), torch.tensor(P.IMAGENET_STD)
    gen = torch.Generator().manual_seed(1)

    # video
    ref = AutoencoderKLMiniMaxH3(**common).eval()
    ref.load_state_dict(to_diffusers(video.state_dict(), heads), strict=True)
    lm, ls = torch.tensor(V.LATENTS_MEAN).view(1, -1, 1, 1, 1), torch.tensor(V.LATENTS_STD).view(1, -1, 1, 1, 1)
    for frames, (hh, ww), tile in ((22, (48, 80), None), (22, (48, 80), (32, 16)), (10, (32, 32), None), (1, (48, 32), None)):
        x = torch.rand(1, 3, frames, hh, ww, generator=gen)
        xn = (x - imean.view(1, 3, 1, 1, 1)) / istd.view(1, 3, 1, 1, 1)
        if tile:
            ref.enable_tiling(tile[0], tile[0], tile[1], tile[1])
        else:
            ref.enable_tiling(256, 256, 64, 64)
        kw = {"tile": tile[0], "overlap": tile[1]} if tile else {}
        tag = f"video {frames}f {hh}x{ww}{' tiled' if tile else ''}"
        post = ref.encode(xn).latent_dist
        report(f"{tag} encode", V.encode(video, x, **kw), (post.mode() - lm) / ls, failures)
        sample = post.sample(generator=torch.Generator().manual_seed(42)).half().float()
        report(f"{tag} encode, seeded sample", V.encode(video, x, seed=42, **kw), (sample - lm) / ls, failures)
        if frames > 1:
            z = torch.randn(1, dv["latent"], 7 if frames == 22 else 5, hh // 16, ww // 16, generator=gen)
            want = (ref.decode(z * ls + lm).sample * istd.view(1, 3, 1, 1, 1) + imean.view(1, 3, 1, 1, 1)).clamp(0, 1)
            got = V.decode(video, z, **kw)
            report(f"{tag} decode {z.shape[2]} latents", got, want, failures)
            if z.shape[2] == 7 and got.shape[2] != V.pixel_frames(7):
                failures.append("pixel_frames(7)")

    # image
    ref = AutoencoderKLMiniMaxH3Image(**{**common, "decoder_attention_head_dim": P.HEAD_DIM}).eval()
    ref.load_state_dict(to_diffusers(image.state_dict(), heads), strict=True)
    lm2, ls2 = lm.view(1, -1, 1, 1), ls.view(1, -1, 1, 1)
    for (hh, ww), tile in (((64, 96), None), ((64, 96), (32, 16))):
        ref.enable_tiling(*((tile[0], tile[0], tile[1], tile[1]) if tile else (256, 256, 64, 64)))
        kw = {"tile": tile[0], "overlap": tile[1]} if tile else {}
        x = torch.rand(2, 3, hh, ww, generator=gen)
        xn = (x - imean.view(1, 3, 1, 1)) / istd.view(1, 3, 1, 1)
        tag = f"image {hh}x{ww}{' tiled' if tile else ''}"
        report(f"{tag} encode", I.encode(image, x, **kw), (ref.encode(xn).latent_dist.mode() - lm2) / ls2, failures)
        z = torch.randn(2, dv["latent"], hh // 16, ww // 16, generator=gen)
        want = (ref.decode(z * ls2 + lm2).sample * istd.view(1, 3, 1, 1) + imean.view(1, 3, 1, 1)).clamp(0, 1)
        report(f"{tag} decode", I.decode(image, z, **kw), want, failures)

    # a larger tile than the release's shows a grid: the request is capped, and VAEDecode picks no size of its own
    from graft_core.components.vae.registry import vae_for

    if [P.tile_geometry(t, 32, 16) for t in (512, 256, 128)] != [(256, 64), (256, 32), (128, 32)]:
        failures.append("tile size")
    if any(vae_for({"vae": name}).tile != P.TILE for name in (V.VAE_ID, I.VAE_ID)):
        failures.append("registered tile")
    # what the allocator held beside the weights in real decodes (MB, 5.6 GB bf16 decoder): the estimate covers it
    held = {(7, 16, 28): 380, (37, 16, 16): 762, (37, 24, 40): 2228, (72, 24, 40): 3866, (37, 48, 84): 8580}
    for (t, lh, lw), mb in held.items():
        if not mb <= vae_for({"vae": V.VAE_ID}).workspace((1, 24, t, lh, lw)) / 1e6 <= mb * 1.6:
            failures.append(f"decode memory of {t}x{lh}x{lw}")

    # audio
    cfg = h.AUDIO
    ref = AutoencoderKLMiniMaxH3Audio(encoder_dim=cfg["encoder_dim"], latent_dim=cfg["latent_dim"], latent_channels=cfg["latent_channels"],
                                      decoder_dim=cfg["decoder_dim"], decoder_kernel_sizes=cfg["decoder_kernels"]).eval()
    ref.load_state_dict(weight_normed(ref, audio.state_dict()), strict=True)
    am, asd = torch.tensor(A.LATENTS_MEAN).view(1, -1, 1), torch.tensor(A.LATENTS_STD).view(1, -1, 1)
    wave = torch.rand(1, 2, 3 * A.HOP + 123, generator=gen) * 2 - 1
    mono = wave.reshape(2, 1, -1)
    want = ((ref.encode(mono).latent_dist.mode() - am) / asd).reshape(1, -1, math.ceil(wave.shape[-1] / A.HOP))
    got = A.encode(audio, wave)
    report("audio encode (stereo, channel-major)", got, want, failures)
    z = torch.randn(1, 2 * cfg["latent_channels"], 4, generator=gen)
    want = ref.decode(z.reshape(2, cfg["latent_channels"], -1) * asd + am).sample.reshape(1, 2, -1)
    report("audio decode", A.decode(audio, z), want, failures)
    report("audio mono upmix", A.encode(audio, wave[:, :1]), A.encode(audio, wave[:, :1].expand(-1, 2, -1)), failures)

    print("passed" if not failures else f"FAILED ({len(failures)}): {', '.join(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
