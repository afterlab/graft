"""Reading a RoFormer checkpoint: the layout is worked out from tensor names and shapes (the released safetensors carry no config),
the STFT settings come from defaults per architecture or a Music-Source-Separation-Training YAML next to the weights."""

from __future__ import annotations

import re
from pathlib import Path

import graft as g
import torch
import yaml

from graft_core.loading.pickled import load_pickled

from . import model as rm

_CONFIGS = Path(__file__).parent / "configs"
_ROTARY = re.compile(r"(^|\.)rotary_embed\.freqs$")


def read_state(path: Path) -> dict[str, torch.Tensor]:
    """Tensors of a .safetensors file, or of a torch file read weights-only (a plain tensor dict, optionally under 'state_dict')."""
    if path.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path))
    obj = load_pickled(path)
    if isinstance(obj, dict) and isinstance(obj.get("state_dict"), dict):
        obj = obj["state_dict"]
    if not isinstance(obj, dict) or not all(isinstance(v, torch.Tensor) for v in obj.values()):
        raise g.UserError(f"{path.name} is not a plain weights file (expected a dictionary of tensors)")
    return obj


def _strip(state: dict) -> dict:
    for prefix in ("model.", "module."):
        if state and all(k.startswith(prefix) for k in state):
            state = {k[len(prefix):]: v for k, v in state.items()}
    return state


def detect(state: dict[str, tuple], *, arch_hint: str | None = None) -> rm.Config:
    """The Config a state dict (name -> shape tuple) implies. Raises Unsupported for layouts this port does not cover."""
    keys = list(state)
    if any(k.endswith(".temperature") for k in keys):
        raise g.Unsupported("this checkpoint uses linear-attention transformers (linear_transformer_depth > 0), which are not ported")
    if len({m.group(1) for k in keys if (m := re.match(r"mask_estimators\.(\d+)\.", k))}) != 1:
        raise g.Unsupported("only single-stem RoFormer checkpoints (one mask estimator) are supported")
    if "band_split.to_features.0.1.weight" not in state:
        raise g.UserError("this is not a BS-RoFormer or Mel-Band RoFormer checkpoint (no band_split tensors)")
    arch = "bs_roformer" if "final_norm.gamma" in state else "mel_band_roformer"
    dim = state["band_split.to_features.0.1.weight"][0]
    depth = 1 + max(int(m.group(1)) for k in keys if (m := re.match(r"layers\.(\d+)\.", k)))

    def count(pat: str) -> int:
        return 1 + max(int(m.group(1)) for k in keys if (m := re.match(pat, k)))

    time_depth, freq_depth = count(r"layers\.0\.0\.layers\.(\d+)\."), count(r"layers\.0\.1\.layers\.(\d+)\.")
    qkv = state["layers.0.0.layers.0.0.to_qkv.weight"][0]
    dim_head = 64
    if qkv % (3 * dim_head):
        raise g.Unsupported(f"attention width {qkv} is not three times a multiple of 64 heads' dimension")
    ff = state["layers.0.0.layers.0.1.net.1.weight"][0]
    mlp_keys = [k for k in keys if re.match(r"mask_estimators\.0\.to_freqs\.0\.0\.\d+\.weight$", k)]
    bands = 1 + max(int(m.group(1)) for k in keys if (m := re.match(r"band_split\.to_features\.(\d+)\.", k)))
    cfg = rm.Config(
        arch=arch, dim=dim, depth=depth, heads=qkv // 3 // dim_head, dim_head=dim_head, time_depth=time_depth, freq_depth=freq_depth,
        ff_mult=ff // dim, mask_hidden_layers=len(mlp_keys) - 1, mlp_expansion=state["mask_estimators.0.to_freqs.0.0.0.weight"][0] // dim,
        gated=any(".to_gates." in k for k in keys), norm_output="layers.0.0.norm.gamma" in state, final_norm="final_norm.gamma" in state,
        num_bands=bands,
    )
    dims = tuple(state[f"band_split.to_features.{i}.1.weight"][1] for i in range(bands))
    if arch == "bs_roformer":
        for stereo in (True, False):
            freqs = tuple(d // (2 * (2 if stereo else 1)) for d in dims)
            if sum(freqs) == cfg.n_fft // 2 + 1:
                cfg.stereo, cfg.freqs_per_bands = stereo, freqs
                break
        else:
            raise g.Unsupported(f"band widths {dims} do not add up to {cfg.n_fft // 2 + 1} STFT bins at 2048")
    else:
        for stereo in (True, False):
            cfg.stereo = stereo
            if rm.band_dims(cfg) == dims:
                break
        else:
            raise g.Unsupported(f"{bands} bands of widths {dims} do not match a 44.1 kHz mel filter bank at 2048")
    return cfg


def settings(cfg: rm.Config, weights: Path) -> dict:
    """STFT settings and chunking: defaults of the architecture, then a YAML next to the weights."""
    conf = yaml.safe_load((_CONFIGS / f"{cfg.arch}.yaml").read_text())
    side = weights.with_suffix(".yaml")
    if side.exists():
        user = _safe_yaml(side)
        for sect in ("audio", "inference", "model"):
            conf.setdefault(sect, {}).update(user.get(sect) or {})
        m = user.get("model") or {}
        conf["audio"].update({k[5:]: v for k, v in m.items() if k.startswith("stft_") and k != "stft_normalized"})
    return conf


def _safe_yaml(path: Path) -> dict:
    class Loader(yaml.SafeLoader):
        pass

    Loader.add_constructor("tag:yaml.org,2002:python/tuple", lambda l, n: list(l.construct_sequence(n)))
    return yaml.load(path.read_text(), Loader=Loader) or {}


def build(weights: Path) -> tuple[rm.Roformer, dict]:
    state = _strip(read_state(weights))
    cfg = detect({k: tuple(v.shape) for k, v in state.items()})
    conf = settings(cfg, weights)
    audio = conf["audio"]
    cfg.n_fft, cfg.hop_length = int(audio["n_fft"]), int(audio["hop_length"])
    cfg.win_length = int(audio.get("win_length", cfg.n_fft))
    cfg.sample_rate = int(audio.get("sample_rate", 44100))
    cfg.zero_dc = bool(conf.get("model", {}).get("zero_dc", True))
    net = rm.Roformer(cfg)
    result = net.load_state_dict({k: v.float() for k, v in state.items()}, strict=False)
    stray = [k for k in result.unexpected_keys if not _ROTARY.search(k)]
    absent = [k for k in result.missing_keys if not _ROTARY.search(k)]
    if stray or absent:
        raise g.UserError(f"checkpoint does not fit the detected layout: unexpected {stray[:3]}, missing {absent[:3]}")
    chunk = int(audio.get("chunk_size", 352800))
    return net.eval(), {"cfg": cfg, "chunk": chunk, "overlap": int(conf.get("inference", {}).get("num_overlap", 2))}
