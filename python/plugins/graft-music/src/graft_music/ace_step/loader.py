"""Loading the ACE-Step 1.5 DiT file: its config from the tensor shapes (2B and XL), the variant (turbo is
CFG-distilled; base and sft sample with guidance), the silence latent next to the file when present."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import graft as g
import torch

from graft_music.ace_step.model import AceConfig, AceStep

DIT_LOADER = "graft_music.ace_step_dit"
VARIANTS = ("turbo", "base", "sft")


def config_from_shapes(shapes: dict[str, tuple[int, ...]]) -> AceConfig:
    """The network config of a DiT file, from its shapes (the 2B and the XL files differ in decoder width, depth,
    heads and MLP width; the condition encoder is 2048 wide in both)."""
    def count(prefix: str) -> int:
        idx = {int(m.group(1)) for k in shapes if (m := re.match(re.escape(prefix) + r"(\d+)\.", k))}
        return max(idx) + 1 if idx else 0

    q = shapes["decoder.layers.0.self_attn.q_proj.weight"]
    k = shapes["decoder.layers.0.self_attn.k_proj.weight"]
    hd = shapes["decoder.layers.0.self_attn.q_norm.weight"][0]
    d = q[1]
    enc_d = shapes["encoder.text_projector.weight"][0]
    eq = shapes["encoder.lyric_encoder.layers.0.self_attn.q_proj.weight"]
    ek = shapes["encoder.lyric_encoder.layers.0.self_attn.k_proj.weight"]
    cfg = AceConfig(
        hidden_size=d, intermediate_size=shapes["decoder.layers.0.mlp.gate_proj.weight"][0], num_hidden_layers=count("decoder.layers."),
        num_attention_heads=q[0] // hd, num_key_value_heads=k[0] // hd, head_dim=hd,
        text_hidden_dim=shapes["encoder.text_projector.weight"][1],
        num_lyric_encoder_hidden_layers=count("encoder.lyric_encoder.layers."),
        num_timbre_encoder_hidden_layers=count("encoder.timbre_encoder.layers."),
        num_attention_pooler_hidden_layers=count("tokenizer.attention_pooler.layers."),
        timbre_hidden_dim=shapes["encoder.timbre_encoder.embed_tokens.weight"][1],
        audio_acoustic_hidden_dim=shapes["decoder.proj_out.1.weight"][1], in_channels=shapes["decoder.proj_in.1.weight"][1],
        patch_size=shapes["decoder.proj_in.1.weight"][2], pool_window_size=shapes["detokenizer.special_tokens"][1],
        fsq_dim=shapes["tokenizer.quantizer.project_out.weight"][0],
    )
    if enc_d != d:
        cfg.encoder_hidden_size = enc_d
        cfg.encoder_intermediate_size = shapes["encoder.lyric_encoder.layers.0.mlp.gate_proj.weight"][0]
        cfg.encoder_num_attention_heads = eq[0] // hd
        cfg.encoder_num_key_value_heads = ek[0] // hd
    return cfg


def variant_of(path: Path, choice: str = "auto") -> str:
    """turbo / base / sft: the choice, else the `config.json` beside the file, else the file name; turbo when nothing
    says otherwise (the published default)."""
    if choice in VARIANTS:
        return choice
    cfg = path.parent / "config.json"
    if cfg.is_file():
        try:
            raw = json.loads(cfg.read_text(encoding="utf-8"))
            if raw.get("model_type") == "acestep":
                if raw.get("is_turbo") or raw.get("model_version") == "turbo":
                    return "turbo"
                return "sft" if "sft" in str(raw.get("auto_map", "")).lower() + path.parent.name.lower() else "base"
        except (OSError, ValueError):
            pass
    name = path.name.lower() + " " + path.parent.name.lower()
    for v in ("turbo", "sft", "base"):
        if v in name:
            return v
    return "turbo"


def silence_file(path: Path) -> Path | None:
    p = path.parent / "silence_latent.pt"
    return p if p.is_file() else None


def load_silence(path: Path | None) -> torch.Tensor | None:
    """`silence_latent.pt` (`[1, 64, L]`, a plain tensor: loaded with weights_only) -> `[1, L, 64]`."""
    if path is None:
        return None
    t = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(t, torch.Tensor) or t.ndim != 3:
        raise g.ModelLoadError(f"{path.name}: not a [1, 64, L] silence latent")
    return t.transpose(1, 2).float().contiguous()


class AceStepModel(torch.nn.Module):
    def __init__(self, net: AceStep, variant: str, silence: torch.Tensor | None) -> None:
        super().__init__()
        self.net = net
        self.variant = variant
        self.silence = silence  # CPU, float32, [1, L, 64]; None: made from the VAE at run time


@g.model_loader(DIT_LOADER)
def load(descriptor: dict[str, Any]) -> AceStepModel:
    from graft_core.loading.state_dict import open_state_dict

    path = Path(descriptor["path"])
    dtype = {"fp32": torch.float32, "fp16": torch.float16}.get(str(descriptor.get("dtype")), torch.bfloat16)
    state = open_state_dict(path)
    state = {k.removeprefix("model."): v for k, v in state.items()} if not any(k.startswith("decoder.") for k in state) else state
    cfg = config_from_shapes({k: tuple(v.shape) for k, v in state.items()})
    with torch.device("meta"):
        net = AceStep(cfg)
    missing, unexpected = net.load_state_dict({k: v.to(dtype) if v.is_floating_point() else v for k, v in state.items()},
                                              strict=False, assign=True)
    if missing or unexpected:
        raise g.ModelLoadError(f"{descriptor.get('name', path.name)}: not an ACE-Step 1.5 DiT layout ({len(missing)} missing, "
                               f"{len(unexpected)} unexpected tensors, e.g. {(missing or unexpected)[:3]})")
    for mod in net.modules():  # non-persistent FSQ buffers were made on the meta device
        if hasattr(mod, "levels") and hasattr(mod, "basis") and mod.basis.is_meta:
            basis = [1]
            for lv in mod.levels[:-1]:
                basis.append(basis[-1] * lv)
            mod.basis = torch.tensor(basis, dtype=torch.int64)
            mod.lv = torch.tensor(mod.levels, dtype=torch.int64)
    silence = load_silence(Path(descriptor["silence"])) if descriptor.get("silence") else None
    return AceStepModel(net.eval().requires_grad_(False), descriptor.get("variant", "turbo"), silence)
