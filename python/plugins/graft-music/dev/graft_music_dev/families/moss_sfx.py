"""Harness file of the MOSS-SoundEffect family (`python -m graft_core_dev.check_family moss_sfx`).

Tiny files in the published layouts: the audio DiT with the release's diffusers names (dim 128 = one head, 2 blocks, text width 64
instead of 2048), a DAC pickle (`state_dict` with weight_g / weight_v and `metadata.kwargs`, 128 latent channels at 48 kHz, 960 samples
per frame as in the release, 2 channels at the end) and a tiny Qwen3 text encoder (the vendored tokenizer's vocabulary). Chains: the
whole text-to-sound graph on the core pack's Sampler, VAE decode audio and Trim audio (a negative prompt, then without guidance and
another seed). The differentials against the release's code ran on tiny weights in tests/test_moss_sfx.py.
"""

from __future__ import annotations

import json
from pathlib import Path

NAME = "moss_sfx"
PLUGIN = "python/plugins/graft-music"
MODEL_FOLDER = "music"
EXAMPLES: list[str] = []
SECONDS = 1.0
RATE = 48000
TINY = {"dim": 128, "in_dim": 128, "patch": 1, "layers": 2, "heads": 1, "ffn_dim": 192, "text_dim": 64, "freq_dim": 256, "out_dim": 128}
DAC = {"latent_dim": 128, "decoder_dim": 64, "decoder_rates": [8, 5, 4, 3, 2], "sample_rate": RATE, "continuous": True}
SHAPES = {"base": {"decode.audio": (1, 1, 30 * RATE), "trim.audio": (1, 1, int(SECONDS * RATE))}}
DIFFERENT = [("base", "decode.audio", "plain", "decode.audio"), ("base", "decode.audio", "seed", "decode.audio")]
DRY = ("dit",)
NO_REGIONAL = True  # the regional-prompt check masks a picture; this family's latent is sound
SPARSE: dict = {}


def _plugin_src(repo: Path) -> None:
    import sys

    for pack in ("graft-music", "graft-core-nodes", "graft-media"):
        src = str(repo / "python/plugins" / pack / "src")
        if src not in sys.path:
            sys.path.insert(0, src)


def _randomize(module, seed: int):
    import torch

    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in module.named_parameters():
            p.copy_(torch.randn(p.shape, generator=gen) * (0.08 if p.dim() > 1 else 0.05) + (1.0 if "norm" in name and name.endswith("weight") else 0.0))
    return module


def _dac_state(seed: int) -> dict:
    """The decoder's tensors as the release stores them: weight-normalised convolutions as weight_g and weight_v."""
    import torch

    from graft_music.moss_sfx import dac

    net = _randomize(dac.DacDecoder(DAC["latent_dim"], DAC["decoder_dim"], DAC["decoder_rates"], RATE), seed)
    state = {}
    for k, v in net.state_dict().items():
        if k.endswith(".weight") and k != "post_quant_conv.weight" and v.dim() == 3:
            state[k[: -len("weight")] + "weight_v"] = v.clone()
            state[k[: -len("weight")] + "weight_g"] = v.reshape(v.shape[0], -1).norm(dim=1).reshape(-1, 1, 1).clone()
        else:
            state[k] = v.clone()
    state["encoder.block.0.weight_v"] = torch.zeros(2, 1, 7)  # the file also holds the encoder and the quantiser: never read
    state["quantizer.quantizers.0.codebook.weight"] = torch.zeros(4, 8)
    return state


def write(root: Path, seed: int, repo: Path) -> dict[str, Path]:
    import torch

    _plugin_src(repo)
    from graft_core_dev.text_check import tiny_model, write_layouts
    from graft_core_dev.tiny import writers
    from graft_music.moss_sfx import dit

    root.mkdir(parents=True, exist_ok=True)
    net = _randomize(dit.Network(TINY), seed)
    vae = root / "tiny_moss_vae_128d_48k.pth"
    torch.save({"state_dict": _dac_state(seed + 1), "metadata": {"kwargs": DAC, "version": "1.0.0"}}, vae)
    return {"dit": writers.write_safetensors(root / "tiny_moss_dit.safetensors", dict(net.state_dict()), dtype=torch.float32), "vae": vae,
            "te": write_layouts("qwen3", tiny_model("qwen3", seed + 2), root / "te")["hf"]}


def _file(path: Path, kind: str, arch: str | None = "moss_sfx") -> dict:
    return {"path": str(path), "name": path.name, "kind": kind, **({"arch": arch} if arch else {})}


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    def build(tag: str = "", *, seed: int = 7, cfg: float = 4.0, negative: str = "loud noise", prompt: str = "Rain (heavy) on a [tin] roof") -> list[dict]:
        return [
            {"id": "dit", "node": "LoadMossSfxModel", "inputs": {"file": _file(files["dit"], "diffusion_model"), "dtype": "bf16"}},
            {"id": "te", "node": "LoadMossSfxTextEncoder", "inputs": {"file": _file(files["te"], "text_encoder", None), "weight_dtype": "auto",
                                                                      "device": "cpu"}},
            {"id": "vae", "node": "LoadMossSfxVAE", "inputs": {"vae": _file(files["vae"], "vae")}},
            {"id": "empty", "node": "EmptyMossSfxLatent", "inputs": {"seconds": SECONDS, "batch": 1}},
            {"id": "pos", "node": "TextEncodeMossSfx", "inputs": {"clip": {"$from": "te.clip"}, "text": prompt, "seconds": {"$from": "empty.seconds"}}},
            {"id": "neg", "node": "TextEncodeMossSfx", "inputs": {"clip": {"$from": "te.clip"}, "text": negative, "seconds": 0.0}},
            {"id": "sample", "node": "Sampler", "inputs": {"model": {"$from": "dit.model"}, "positive": {"$from": "pos.conditioning"},
                                                             "negative": {"$from": "neg.conditioning"}, "latent": {"$from": "empty.latent"},
                                                             "seed": seed, "steps": 3, "cfg": cfg, "sampler": "euler", "scheduler": "simple",
                                                             "denoise": 1.0}},
            {"id": "decode", "node": "VAEDecodeAudio", "inputs": {"vae": {"$from": "vae.vae"}, "latent": {"$from": "sample.latent"}}},
            {"id": "trim", "node": "TrimAudio", "inputs": {"audio": {"$from": "decode.audio"}, "start": 0.0, "end": {"$from": "empty.seconds"}}},
        ]

    # The first chain runs in a worker process of this pack alone (no Sampler there): the loaders and the prompts.
    return {"encode": build()[:6], "base": build(), "plain": build(cfg=1.0, negative=""), "seed": build(seed=8)}


def dry(header: dict):
    from graft_core_dev.tiny.dry import DryReport, dry_load
    from graft_music.moss_sfx import dit

    shapes = {k: tuple(v.shape) for k, v in header.items()}
    prefix = dit.is_moss_dit(shapes)
    if prefix is None:
        return DryReport(error="not a MOSS-SoundEffect DiT layout")
    return dry_load({k: v for k, v in header.items() if k.startswith(prefix)}, lambda s: dit.Network(dit.config_from_shapes(s)),
                    lambda s: {k[len(prefix):]: v for k, v in s.items()})


def _host_for(plugin_dir: Path):
    """The three packs in one host: the nodes of this family run on the core pack's Sampler and the media pack's audio nodes."""
    from graft_worker import _protocol as p

    from graft_core_dev.tools.node_harness import NodeHost

    repo = Path(__file__).resolve().parents[6]
    host = NodeHost(repo / "python/plugins/graft-core-nodes")
    for pack in (repo / "python/plugins/graft-media", Path(plugin_dir).resolve()):
        manifest = json.loads((pack / "graft-plugin.json").read_text(encoding="utf-8"))
        host.plugins.load(p.PluginLoad(name=manifest["name"], version=manifest["version"], root=str(pack), manifest_hash=manifest["manifest_hash"]))
    return host


def _install_host() -> None:
    from graft_core_dev.tiny import chain

    chain.host_for = _host_for


_install_host()
