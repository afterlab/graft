"""Harness file of the SANA-Video 2.5 family (`python -m graft_core_dev.check_family sana_video25`): a tiny few-step and base transformer
in the release's names (both streams, every pair's cross-attention, the Attention Residuals; 128 wide, 4 layers), its int8 comfy_quant
repack, a tiny 36-layer Qwen3-VL text model as a Hugging Face folder of two shards (the recipe taps layers 6 ... 36), the tiny LTX-2.5 video
VAE of the ltx2 harness and the tiny MiniMax H3 audio VAE of the h3 harness.

Chains: the few-step model at 8 and 4 steps on its saved sigmas (lcm, CFG 1), the int8 repack, the base model on its 30-step grid cut to 6
steps with its two-part guidance (flow_renoise, CFG 6, the empty prompt as the negative), and the prompt node's three sections.
"""

from __future__ import annotations

import json
from pathlib import Path

NAME = "sana_video25"
PLUGIN = "python/plugins/graft-ltx"
MODEL_FOLDER = "sana_video25"
EXAMPLES: list[str] = []  # the examples name the real-size encoder folder, which the header rules alone know
DRY = ("model", "base")
SIZE, SECONDS = 64, 1
TEXT_LAYERS, TEXT_WIDTH = 36, 64

_VIDEO = {"split.video": (1, 128, SECONDS * 24 // 8 + 1, SIZE // 32, SIZE // 32), "split.audio": (1, 64, SECONDS * 40),
          "dec.image": (SECONDS * 24, SIZE, SIZE, 3)}
SHAPES = {name: _VIDEO for name in ("fewstep", "fewstep4", "int8", "base", "prompt")}
SHAPES["loader"] = {"empty.latent": (1, 128, SECONDS * 24 // 8 + 1, SIZE // 32, SIZE // 32)}
DIFFERENT = [("fewstep", "dec.image", "fewstep4", "dec.image"), ("fewstep", "dec.image", "base", "dec.image"),
             ("fewstep", "dec.image", "prompt", "dec.image"), ("fewstep", "adec.audio", "fewstep4", "adec.audio")]
SPARSE = {"model": {"kind": "diffusion_model", "arch": NAME}}
PROMPT = "a red fox runs through snow at dawn"


def _ordered() -> None:
    from graft import manifest

    root = Path(__file__).resolve().parents[3]
    manifest.collect(root.parent / "graft-core-nodes")
    manifest.collect(root)


def tiny_config(fewstep: bool):
    from graft_ltx.sana25.audio import AudioConfig
    from graft_ltx.sana25.network import NetConfig

    text = 6 * TEXT_WIDTH
    return NetConfig(depth=4, hidden_size=128, num_heads=1, in_channels=128, linear_head_dim=32, softmax_head_dim=128, text_channels=text,
                     text_group_channels=TEXT_WIDTH, fewstep=fewstep,
                     audio=AudioConfig(latent_channels=64, hidden_size=32, depth=4, num_heads=4, video_hidden_size=128, text_channels=text))


def tiny_weights(fewstep: bool, seed: int) -> dict:
    import torch

    from graft_ltx.sana25.network import SanaVideo25

    torch.manual_seed(seed)
    out = {}
    gen = torch.Generator().manual_seed(seed)
    for key, value in SanaVideo25(tiny_config(fewstep)).state_dict().items():
        v = torch.randn(value.shape, generator=gen)
        if key.endswith("norm.weight") or key.endswith("q_norm.weight") or key.endswith("k_norm.weight"):
            v = 1.0 + 0.1 * v
        elif value.ndim >= 2:
            v = v * (0.6 / max(1, value[0].numel()) ** 0.5)
        else:
            v = v * 0.05
        out[key] = v
    for key in ("video.final_layer.linear.weight", "audio.proj_out.weight"):
        out[key] = out[key] * 0.1
    return out


def _te_folder(root: Path, seed: int) -> Path:
    from graft_core_dev.families import krea2
    from graft_core_dev.tiny import writers

    enc = krea2.tiny_text_encoder(seed)
    state = {f"model.language_model.{k}": v.detach().clone() for k, v in enc.state_dict().items()}
    import torch

    state["model.visual.patch_embed.proj.weight"] = torch.zeros(8, 3, 2, 16, 16, dtype=torch.bfloat16)
    folder = root / "tiny-sana-video-2.5-qwen3-vl"
    folder.mkdir(parents=True, exist_ok=True)
    keys = sorted(state)
    half = len(keys) // 2
    for i, part in enumerate((keys[:half], keys[half:]), 1):
        writers.write_safetensors(folder / f"model-0000{i}-of-00002.safetensors", {k: state[k] for k in part})
    (folder / "config.json").write_text(json.dumps({"model_type": "qwen3_vl", "text_config": enc.config.to_dict()}), encoding="utf-8")
    (folder / "tokenizer.json").write_text("{}", encoding="utf-8")  # Qwen3-VL's tokenizer is Graft's own copy; the file marks the folder
    return folder


def write(root: Path, seed: int, repo: Path) -> dict[str, Path]:
    import torch

    _ordered()
    from graft_core.families.h3 import audio_vae as h3_audio
    from graft_core_dev.families import h3
    from graft_core_dev.tiny import writers
    from graft_ltx_dev.families import ltx2

    root.mkdir(parents=True, exist_ok=True)
    fewstep = tiny_weights(True, seed)
    blocks = [k[: -len(".weight")] for k, v in fewstep.items() if k.startswith(("video.blocks.", "audio.blocks.")) and k.endswith(".weight")
              and v.ndim == 2]
    _, _, audio = h3.modules(seed + 2)
    astats = {"latents_mean": list(h3_audio.LATENTS_MEAN), "latents_std": list(h3_audio.LATENTS_STD), "sample_rate": 32000}
    return {
        "model": writers.write_safetensors(root / "tiny_sana_video_2.5_fewstep.safetensors", fewstep, dtype=torch.bfloat16),
        "int8": writers.write_quantized(root / "tiny_sana_video_2.5_fewstep_int8.safetensors", fewstep, "int8", layers=blocks),
        "base": writers.write_safetensors(root / "tiny_SANA_Video_2.5.safetensors", tiny_weights(False, seed + 1), dtype=torch.bfloat16),
        "te": _te_folder(root, seed + 3),
        "vae": writers.write_safetensors(root / "tiny-ltx-2.5-video-vae.safetensors", ltx2._vae(seed + 4), dtype=torch.bfloat16),
        "avae": writers.write_safetensors(root / "tiny_h3_audio_vae_fp32.safetensors", audio.state_dict(), dtype=torch.float32,
                                          metadata={h3_audio.META_KEY: json.dumps(astats)}),
    }


def _file(path: Path, kind: str, arch: str | None = None) -> dict:
    out = {"path": str(path), "name": path.name, "kind": kind}
    return {**out, "arch": arch} if arch else out


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    def run(model: str = "model", *, steps: int = 8, sampler: str = "lcm", scheduler: str = "sana_video25_fewstep", cfg: float = 1.0,
            prompt: list[dict] | None = None) -> list[dict]:
        text = prompt or [{"id": "pos", "node": "TextEncodeSanaVideo25", "inputs": {"clip": {"$from": "te.clip"}, "text": PROMPT}}]
        return [
            {"id": "load", "node": "LoadSanaVideo25Model", "inputs": {"file": _file(files[model], "diffusion_model"), "weight_dtype": "auto",
                                                                       "memory_mode": "auto"}},
            {"id": "te", "node": "LoadSanaVideo25TextEncoder", "inputs": {"encoder": _file(files["te"], "text_encoder"), "weight_dtype": "auto",
                                                                           "device": "auto"}},
            {"id": "vae", "node": "LoadVAE", "inputs": {"vae": _file(files["vae"], "vae", "ltx2"), "family": NAME, "dtype": "fp32"}},
            {"id": "avae", "node": "LoadVAE", "inputs": {"vae": _file(files["avae"], "vae", "h3"), "family": NAME, "dtype": "fp32"}},
            *text,
            {"id": "neg", "node": "TextEncodeSanaVideo25", "inputs": {"clip": {"$from": "te.clip"}, "text": ""}},
            {"id": "empty", "node": "EmptySanaVideo25Latent", "inputs": {"width": SIZE, "height": SIZE, "seconds": SECONDS, "batch": 1}},
            {"id": "sample", "node": "Sampler", "inputs": {"model": {"$from": "load.model"}, "positive": {"$from": "pos.conditioning"},
                                                          "negative": {"$from": "neg.conditioning"}, "latent": {"$from": "empty.latent"},
                                                          "seed": 7, "steps": steps, "cfg": cfg, "sampler": sampler, "scheduler": scheduler,
                                                          "denoise": 1.0}},
            {"id": "split", "node": "SplitAVLatent", "inputs": {"latent": {"$from": "sample.latent"}}},
            {"id": "dec", "node": "VAEDecode", "inputs": {"vae": {"$from": "vae.vae"}, "latent": {"$from": "split.video"}, "tiled": False}},
            {"id": "adec", "node": "VAEDecodeAudio", "inputs": {"vae": {"$from": "avae.vae"}, "latent": {"$from": "split.audio"}}},
        ]

    composed = [{"id": "words", "node": "SanaVideoPrompt", "inputs": {"shots": "A fox runs through snow.\n\nThe fox stops and looks back.",
                                                                     "speakers": "a narrator with a calm voice", "lines": "2 S1: Look.",
                                                                     "soundscape": "Wind and crunching snow.", "music": "", "seconds": SECONDS}},
                {"id": "pos", "node": "TextEncodeSanaVideo25", "inputs": {"clip": {"$from": "te.clip"}, "text": {"$from": "words.text"}}}]
    loader = run()[:2] + [run()[4], run()[6]]  # this pack's nodes alone (load, encoder, prompt, empty latent): run through a worker process
    return {
        "loader": loader,
        "fewstep": run(),
        "fewstep4": run(steps=4),
        "int8": run("int8"),
        "base": run("base", steps=6, sampler="flow_renoise", scheduler="uniform", cfg=6.0),
        "prompt": run(prompt=composed),
    }


def dry(header: dict):
    """The transformer on meta, its config from the header's shapes, against the file's names."""
    _ordered()
    from graft_core_dev.tiny.dry import DryReport, dry_load

    from graft_ltx.sana25.loaders import MARKERS
    from graft_ltx.sana25.network import SanaVideo25, config_from

    if any(m not in header for m in MARKERS):
        return DryReport(error="not a SANA-Video 2.5 transformer header")

    def make(shapes):
        return SanaVideo25(config_from({k: tuple(v) for k, v in shapes.items()}))

    return dry_load(header, make)


def _host_for(plugin_dir: Path):
    from graft_worker import _protocol as p

    from graft_core_dev.tools.node_harness import NodeHost

    repo = Path(__file__).resolve().parents[6]
    host = NodeHost(repo / "python/plugins/graft-core-nodes")
    for root in (Path(plugin_dir).resolve(), repo / "python/plugins/graft-media"):  # graft-media: VAE decode audio
        manifest = json.loads((root / "graft-plugin.json").read_text(encoding="utf-8"))
        host.plugins.load(p.PluginLoad(name=manifest["name"], version=manifest["version"], root=str(root), manifest_hash=manifest["manifest_hash"]))
    return host


def _install_host() -> None:
    from graft_core_dev.tiny import chain

    chain.host_for = _host_for


_install_host()
