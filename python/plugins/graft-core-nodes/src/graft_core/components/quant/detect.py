"""Which tensors of a file are quantised, and how: `detect_scheme` and the per-layer config reader.

Order (first match wins per layer):
1. a per-layer `<P>.comfy_quant` U8 tensor holding JSON (read by `read_layer_configs`);
2. the header's `__metadata__._quantization_metadata` `{"format_version": "1.0", "layers": {P: {...}}}`;
3. the legacy `scaled_fp8` marker tensor with `<P>.scale_weight` (and `<P>.scale_input`);
4. a nunchaku/SVDQuant `quantization_config` in the metadata (`<P>.qweight` layers);
5. dtype + component-suffix patterns (a header without the config bytes, such as a captured header);
6. GGUF tensor types.
Per-layer config keys: `format`, `full_precision_matrix_mult`, `convrot`, `convrot_groupsize`, `group_size`,
`linear_dtype`, `hi_first`. `<P>.comfy_attention.config` tensors (attention hints) are tolerated and skipped.
A component tensor (`*_scale`, `weight_s_rel`, ...) outside a quantised layer, or an unknown tensor inside one,
raises `UnsupportedFormat` naming the tensors.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from graft_core.components.quant.spec import QuantSpec, UnsupportedFormat

_PLAIN = {"BF16": "bf16", "F16": "fp16", "F32": "fp32", "F8_E4M3": "fp8_e4m3fn", "F8_E5M2": "fp8_e5m2", "F64": "fp64"}
COMPONENTS = ("weight_scale", "weight_scale_2", "input_scale", "scale_weight", "scale_input", "weight_s_rel",
              "weight_s_channel", "weight_codebook", "weight_correction", "pre_quant_scale", "svdq_l1", "svdq_l2")
LEGACY_RENAMES = {"scale_weight": "weight_scale", "scale_input": "input_scale"}
SKIPPED_SUFFIXES = (".comfy_quant", ".comfy_attention.config")
LEGACY_MARKER = "scaled_fp8"
_SVDQ = ("qweight", "wscales", "wzeros", "smooth_factor", "smooth_factor_orig", "proj_down", "proj_up", "wcscales", "wtscale")

Detector = Callable[[dict, dict], "dict[str, QuantSpec] | None"]


def _dtype(info: Any) -> str | None:
    d = getattr(info, "dtype", None)
    if d is None and isinstance(info, Mapping):
        d = info.get("dtype")
    return d


def _shape(info: Any) -> tuple[int, ...]:
    s = getattr(info, "shape", None)
    if s is None and isinstance(info, Mapping):
        s = info.get("shape")
    if s is None and isinstance(info, (tuple, list)) and len(info) == 2:
        s = info[1]
    return tuple(int(x) for x in (s or ()))


def _numel(shape: tuple[int, ...]) -> int:
    n = 1
    for d in shape:
        n *= d
    return n


def quantization_layers(meta: Mapping[str, Any] | None) -> dict[str, dict]:
    raw = (meta or {}).get("_quantization_metadata")
    if raw is None:
        return {}
    data = json.loads(raw) if isinstance(raw, (str, bytes)) else raw
    return dict(data.get("layers", {})) if isinstance(data, Mapping) else {}


def read_layer_configs(path: str | Path, header: Mapping[str, Any] | None = None) -> tuple[dict[str, dict], dict[str, Any]]:
    """`(layer -> comfy_quant config, tensor name -> attention hint)` read from the small U8 tensors of a safetensors file."""
    from safetensors import safe_open

    configs: dict[str, dict] = {}
    hints: dict[str, Any] = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        for key in f.keys():
            if not key.endswith(SKIPPED_SUFFIXES):
                continue
            raw = bytes(f.get_tensor(key).numpy().tobytes())
            try:
                value = json.loads(raw.decode("utf-8")) if raw.strip(b"\x00 ") else {}
            except (UnicodeDecodeError, json.JSONDecodeError) as err:
                raise UnsupportedFormat(f"{key}: unreadable quant config ({err})") from err
            if key.endswith(".comfy_quant"):
                configs[key[: -len(".comfy_quant")]] = value if isinstance(value, dict) else {}
            else:
                hints[key] = value
    return configs, hints


def _components(header: Mapping[str, Any], layer: str) -> dict[str, str]:
    """suffix -> tensor name for every tensor directly under `layer.` (legacy names renamed)."""
    out = {}
    plen = len(layer) + 1
    for name in header:
        if name.startswith(layer + ".") and "." not in name[plen:]:
            suffix = name[plen:]
            out[LEGACY_RENAMES.get(suffix, suffix)] = name
    return out


def _wxa8_spec(header, layer: str, comp: dict[str, str], cfg: Mapping, source: str) -> QuantSpec:
    cols = _shape(header[comp["weight"]])[1]
    groups = _shape(header[comp["weight_s_rel"]])[1]
    book = comp.get("weight_codebook")
    book_n = _numel(_shape(header[book])) if book else 0
    want_g = cfg.get("group_size")
    candidates = [3] if book_n == 8 else [4] if book_n == 16 else [6, 5, 4]
    for bits in candidates:
        k = cols * 8 / bits
        g = k / groups
        if k.is_integer() and g.is_integer() and (g == want_g if want_g else int(g) & (int(g) - 1) == 0 and g >= 4):
            rot = cfg.get("convrot_groupsize", 256) if cfg.get("convrot", True) is not False else None
            return QuantSpec(f"w{bits}a8", group_size=int(g), convrot=rot, bits=bits, codebook=bool(book), source=source,
                             input_scale="input_scale" in comp)
    raise UnsupportedFormat(f"{layer}: packed weight {_shape(header[comp['weight']])} and s_rel {groups} groups fit no 3-6 bit layout")


def _from_config(header, layer: str, comp: dict[str, str], cfg: Mapping, source: str) -> QuantSpec | None:
    name = str(cfg.get("format", "")).lower()
    fp_mm = bool(cfg.get("full_precision_matrix_mult", False))
    inp = "input_scale" in comp
    if name in ("float8_e4m3fn", "float8_e5m2", "fp8_e4m3fn", "fp8_e5m2", "fp8", "fp8_scaled"):
        if "weight_scale" in comp:
            return QuantSpec("fp8_scaled_hq" if inp else "fp8_scaled", bits=8, full_precision_mm=fp_mm, input_scale=inp, source=source)
        return QuantSpec("fp8_e5m2" if "e5m2" in name else "fp8_e4m3fn", full_precision_mm=fp_mm, source=source)
    if name in ("int8_tensorwise", "int8_rowwise", "int8", "int8_convrot"):
        rot = int(cfg.get("convrot_groupsize", 256)) if (cfg.get("convrot") or name == "int8_convrot") else None
        return QuantSpec("int8_convrot" if rot else "int8_rowwise", convrot=rot, bits=8, full_precision_mm=fp_mm,
                         input_scale=inp, source=source)
    if "a8" in name and name.startswith(("asym_w", "w")):
        if "weight_s_rel" not in comp:
            raise UnsupportedFormat(f"{layer}: format {name!r} without weight_s_rel")
        spec = _wxa8_spec(header, layer, comp, cfg, source)
        return QuantSpec(spec.fmt, group_size=spec.group_size, convrot=spec.convrot, bits=spec.bits, codebook=spec.codebook,
                         full_precision_mm=fp_mm, input_scale=spec.input_scale, source=source)
    if name == "nvfp4":
        return QuantSpec("nvfp4", group_size=16, bits=4, full_precision_mm=fp_mm, input_scale=inp,
                         awq="pre_quant_scale" in comp, source=source)
    if name == "mxfp8":
        return QuantSpec("mxfp8", group_size=32, bits=8, full_precision_mm=fp_mm, input_scale=inp, source=source)
    if name == "convrot_w4a4":
        return QuantSpec("convrot_w4a4", group_size=64, convrot=int(cfg.get("convrot_groupsize", 256)), bits=4,
                         full_precision_mm=fp_mm, source=source)
    if not name:
        return None
    raise UnsupportedFormat(f"{layer}: quant format {name!r} is not supported (tensors {sorted(comp.values())[:6]})")


def _from_shapes(header, layer: str, comp: dict[str, str], legacy: bool) -> QuantSpec | None:
    w = comp.get("weight")
    if w is None:
        return None
    dt = _dtype(header[w])
    if legacy and "weight_scale" in comp and comp["weight_scale"].endswith(".scale_weight"):
        return QuantSpec("fp8_scaled_hq" if "input_scale" in comp else "fp8_scaled", bits=8,
                         input_scale="input_scale" in comp, source="scaled_fp8")
    if dt == "I8" and "weight_s_rel" in comp:
        return _wxa8_spec(header, layer, comp, {}, "shape")
    if dt == "I8" and "weight_scale" in comp:
        s = _shape(header[comp["weight_scale"]])
        if len(s) == 2 and s[1] > 1:  # a scale per group of inputs: ConvRot W4A4 (int8 has one per row, [N, 1])
            return QuantSpec("convrot_w4a4", group_size=64, convrot=256, bits=4, source="shape")
        return QuantSpec("int8_rowwise", bits=8, input_scale="input_scale" in comp, source="shape")
    if dt == "U8" and "weight_scale_2" in comp:
        return QuantSpec("nvfp4", group_size=16, bits=4, input_scale="input_scale" in comp, awq="pre_quant_scale" in comp, source="shape")
    if dt in ("F8_E4M3", "F8_E5M2") and "weight_scale" in comp:
        s = header[comp["weight_scale"]]
        if _dtype(s) in ("U8", "F8_E8M0") and len(_shape(s)) == 2:
            return QuantSpec("mxfp8", group_size=32, bits=8, source="shape")
        return QuantSpec("fp8_scaled_hq" if "input_scale" in comp else "fp8_scaled", bits=8,
                         input_scale="input_scale" in comp, source="shape")
    if dt in ("I8", "U8") and len(_shape(header[w])) >= 2:
        raise UnsupportedFormat(f"{w}: {dt} weight with no quant config or scale tensors")
    return None


_registered: dict[str, Detector] = {}


def register_detector(fmt: str, detector: Detector) -> None:
    _registered[fmt] = detector


def detect_scheme(header: Mapping[str, Any], meta: Mapping[str, Any] | None = None, *,
                  configs: Mapping[str, Mapping] | None = None) -> dict[str, QuantSpec]:
    """Tensor name -> QuantSpec. A quantised layer `P` is reported once, under `P.weight`, with its format; its
    component tensors (scales, codebooks, configs) are not listed. Plain tensors get their dtype (GGUF: its type).
    Registered (pack) detectors are asked first; a non-empty answer is used as is."""
    header = dict(header)
    meta = dict(meta or {})
    for _fmt, detector in _registered.items():
        found = detector(header, meta)
        if found:
            return found
    configs = dict(configs or {})
    qmeta = quantization_layers(meta)
    legacy = LEGACY_MARKER in header
    svdq = "quantization_config" in meta

    layers: set[str] = set(configs) | set(qmeta)
    for name in header:
        stem, _, suffix = name.rpartition(".")
        if suffix in COMPONENTS or (svdq and suffix in _SVDQ):
            layers.add(stem)
        elif suffix == "weight" and _dtype(header[name]) in ("I8", "U8"):
            layers.add(stem)

    out: dict[str, QuantSpec] = {}
    claimed: set[str] = {LEGACY_MARKER} if legacy else set()
    for layer in sorted(layers):
        comp = _components(header, layer)
        if svdq and "qweight" in comp:
            out[comp["qweight"]] = QuantSpec("svdq_int4", bits=4, source="quantization_config")
            claimed.update(comp.values())
            continue
        if "weight" not in comp:
            if layer in configs or layer in qmeta:
                claimed.update(comp.values())
                continue
            raise UnsupportedFormat(f"{layer}: quant tensors {sorted(comp.values())} without a weight")
        cfg, source = (configs[layer], "comfy_quant") if layer in configs else (qmeta.get(layer), "_quantization_metadata")
        spec = _from_config(header, layer, comp, cfg, source) if cfg else None
        if spec is None:
            spec = _from_shapes(header, layer, comp, legacy)
        if spec is None:
            continue
        known = {"weight", "bias", "comfy_quant", *_known_suffixes(spec.fmt)}
        unknown = sorted(n for s, n in comp.items() if s not in known)
        if unknown:
            raise UnsupportedFormat(f"{layer}: tensors {unknown} are not part of the {spec.fmt} layout")
        out[comp["weight"]] = spec
        claimed.update(n for s, n in comp.items() if s != "bias")
    for name, info in header.items():
        if name in claimed or name in out or name.endswith(SKIPPED_SUFFIXES):
            continue
        stem, _, suffix = name.rpartition(".")
        if suffix in COMPONENTS:
            raise UnsupportedFormat(f"{name}: quant component outside a quantised layer")
        dtype = _dtype(info)
        if dtype is None and isinstance(info, (tuple, list)) and info:  # GGUF (type name, shape)
            gtype = str(info[0])
            out[name] = QuantSpec(_PLAIN.get(gtype, f"gguf:{gtype}"), source="gguf")
            continue
        if dtype in _PLAIN:
            out[name] = QuantSpec(_PLAIN[dtype], source="dtype")
        elif dtype is not None and dtype.startswith(("Q", "IQ", "TQ", "MXFP")):
            out[name] = QuantSpec(f"gguf:{dtype}", source="gguf")
    return out


def _known_suffixes(fmt: str) -> tuple[str, ...]:
    from graft_core.components.quant.formats import WEIGHT_CLASSES

    cls = WEIGHT_CLASSES.get(fmt)
    return () if cls is None else (*cls.required, *cls.optional)


def layer_components(header: Mapping[str, Any], weight_key: str) -> dict[str, str]:
    """For a quantised `P.weight`: component suffix (legacy names renamed) -> tensor name, bias and configs left out."""
    comp = _components(header, weight_key.rpartition(".")[0])
    return {s: n for s, n in comp.items() if s not in ("bias", "comfy_quant")}
