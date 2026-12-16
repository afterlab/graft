"""Header-only facts of a Wan DiT file: prefix, storage, quant format, sizes and the model type (T2V, I2V, FLF2V, the
Wan 2.2 I2V A14B layout, TI2V 5B)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from graft_core.components.quant.detect import quantization_layers
from graft_core.families.wan.network import WanConfig, config_from

PREFIXES = ("model.diffusion_model.", "diffusion_model.", "model.")
MARKERS = ("patch_embedding.weight", "head.modulation", "time_projection.1.weight", "blocks.0.cross_attn.k.weight")
SKIPPED = (".comfy_attention.config",)  # ComfyUI's per-layer attention hint: not a weight
SCALE_MARKER = "scaled_fp8"  # the legacy scaled fp8 marker tensor (read by components.quant)
# Other Wan-based networks this loader does not build (their own nodes load them).
OTHERS = {"vace_blocks.": "a Wan VACE model", "casual_audio_encoder.": "a Wan S2V model", "audio_injector.": "a Wan S2V model",
          "motion_encoder.": "a Wan Animate model", "face_adapter.": "a Wan Animate model", "pose_patch_embedding.": "a Wan Animate model",
          "control_adapter.": "a Wan Fun Camera model", "ref_conv.": "a Wan Fun model with a reference input",
          "audio_proj.": "an audio-driven Wan model"}
_DTYPES = {"BF16": "bf16", "F16": "fp16", "F32": "fp32", "F8_E4M3": "fp8_e4m3fn", "F8_E5M2": "fp8_e5m2", "I8": "int8"}


class NotWan(ValueError):
    pass


@dataclass(frozen=True)
class FileInfo:
    prefix: str
    storage: str  # bf16 | fp16 | fp8_e4m3fn | int8 | gguf:Q4_K | nvfp4/mxfp8 | ... (the block linears' most common format)
    quant: str | None  # None | gguf | comfy_quant | scaled | mix
    config: WanConfig
    gguf: bool


def network_name(key: str, prefix: str) -> str:
    return key[len(prefix):] if prefix and key.startswith(prefix) else key


def find_prefix(header: dict[str, Any]) -> str:
    for prefix in ("", *PREFIXES):
        if all(prefix + m in header for m in MARKERS):
            return prefix
    raise NotWan("not a Wan DiT (no patch_embedding / head.modulation / time_projection / cross_attn tensors)")


def detect(header: dict[str, Any], *, gguf: bool = False, meta: dict[str, Any] | None = None) -> FileInfo:
    prefix = find_prefix(header)
    names = {network_name(k, prefix): v for k, v in header.items() if k.startswith(prefix) and not k.endswith(SKIPPED)}
    for marker, what in OTHERS.items():
        if any(k.startswith(marker) for k in names):
            raise NotWan(f"{what}: load it with its own node")
    kinds = Counter(str(getattr(names[k], "dtype", "")) for k in names
                    if k.startswith("blocks.") and k.endswith(".weight") and len(getattr(names[k], "shape", ())) == 2)
    top = kinds.most_common(1)[0][0] if kinds else "BF16"
    quant = None
    if gguf:
        storage, quant = f"gguf:{top}", "gguf"
    else:
        storage = _DTYPES.get(top, top.lower())
        if any(k.endswith(".comfy_quant") for k in names):
            quant = "comfy_quant"
        elif SCALE_MARKER in names or any(k.endswith((".weight_scale", ".scale_weight")) for k in names):
            quant = "scaled"
        # A per-layer quant table in the file's metadata names the formats (nvfp4, mxfp8 ...); the tensors' dtypes do not.
        formats = Counter(str(c.get("format")) for c in quantization_layers(meta).values() if c.get("format"))
        if formats:
            storage, quant = "/".join(f for f, _ in formats.most_common()), "mix" if len(formats) > 1 else "comfy_quant"
    return FileInfo(prefix, storage, quant, config_from(names), gguf)


def inspect(path: str | Path) -> FileInfo:
    from graft_core.loading.state_dict import is_gguf, read_header

    header, meta = read_header(path)
    return detect(header, gguf=is_gguf(Path(path)), meta=meta)
