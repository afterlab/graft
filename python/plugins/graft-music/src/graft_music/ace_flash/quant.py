"""The quantised ACE Music V1 Flash language-model folders (`lm-int8`, `lm-int4`, `lm-fp8`, `lm-mxfp8`) as Q1 quantised weights.

The folders are compressed-tensors checkpoints (their `config.json` carries `quantization_config`):

- `pack-quantized` int8 (symmetric) and int4 (asymmetric, int8 zero points) with one bf16 scale per 32 inputs:
  `weight_packed` int32 holds 32 / bits values per word, lowest bits first, stored unsigned (value + 2^(bits-1));
  `weight_zero_point` is packed the same way along the output dimension; weight = (q - zero) * scale.
- `float-quantized` fp8 e4m3 with one fp32 scale per output channel.
- `mxfp8-quantized` fp8 e4m3 with an E8M0 exponent per 32 inputs (row-major): Q1's mxfp8 weight after tiling the scales.

Layouts from compressed-tensors 0.17 (Apache-2.0, `compressors/pack_quantized/helpers.py`, `compressors/mx_utils.py`) and
the release headers. Each layer is a `QuantBuffers` module behind Q1's `QuantLinear` (dequantised per call).
"""

from __future__ import annotations

from typing import Any

import torch

from graft_core.components.quant.spec import QuantBuffers, QuantSpec, UnsupportedFormat


def unpack_int32(packed: torch.Tensor, bits: int, size: int, dim: int) -> torch.Tensor:
    """Signed int8 values from int32 words packed along `dim` (1: columns, 0: rows), cut to `size` along it."""
    factor = 32 // bits
    mask = (1 << bits) - 1
    v = packed.to(torch.int32)
    if dim == 0:
        v = v.T
    parts = torch.stack([(v >> (bits * i)) & mask for i in range(factor)], dim=-1)  # [r, words, factor]
    out = parts.reshape(v.shape[0], -1)[:, :size]
    out = (out - (1 << (bits - 1))).to(torch.int8)
    return out.T if dim == 0 else out


def pack_int32(values: torch.Tensor, bits: int, dim: int = 1) -> torch.Tensor:
    """The inverse of `unpack_int32` (tiny test files)."""
    factor = 32 // bits
    v = (values.to(torch.int32) + (1 << (bits - 1)))
    if dim == 0:
        v = v.T
    rows, cols = v.shape
    pad = -cols % factor
    v = torch.nn.functional.pad(v, (0, pad)).reshape(rows, -1, factor)
    shifts = torch.arange(factor, dtype=torch.int32) * bits
    packed = (v << shifts).sum(-1, dtype=torch.int32)
    return packed.T.contiguous() if dim == 0 else packed


class PackedIntWeight(QuantBuffers):
    fmt = "ct_pack_int"
    required = ("weight_packed", "weight_scale", "weight_shape")
    optional = ("weight_zero_point",)
    bits = 8
    group = 32

    @classmethod
    def logical_shape(cls, tensors, spec) -> tuple[int, int]:
        n, k = (int(x) for x in tensors["weight_shape"].tolist())
        return n, k

    @property
    def device(self) -> torch.device:
        return self.weight_packed.device

    def configure(self, options) -> None:
        self.bits = int(options.get("num_bits", 8))
        self.group = int(options.get("group_size", 32))

    def _dense_rotated(self, dtype: torch.dtype, device: Any = None) -> torch.Tensor:
        device = device if device is not None else self.weight_packed.device
        n, k = self.shape
        q = unpack_int32(self.weight_packed.to(device), self.bits, k, 1).to(torch.float32)
        scale = self.weight_scale.to(device=device, dtype=torch.float32)
        groups = scale.shape[1]
        q = q.reshape(n, groups, k // groups)
        zp = getattr(self, "weight_zero_point", None)
        if zp is not None:
            z = unpack_int32(zp.to(device), self.bits, n, 0).to(torch.float32)
            q = q - z.unsqueeze(-1)
        return (q * scale.unsqueeze(-1)).reshape(n, k).to(dtype)


class ChannelFp8Weight(QuantBuffers):
    fmt = "ct_fp8_channel"
    required = ("weight", "weight_scale")
    optional = ("input_scale",)

    def _dense_rotated(self, dtype: torch.dtype, device: Any = None) -> torch.Tensor:
        device = device if device is not None else self.weight.device
        scale = self.weight_scale.to(device=device, dtype=torch.float32).reshape(-1, 1)
        return (self.weight.to(device=device).to(torch.float32) * scale).to(dtype)


def scheme(config: dict[str, Any]) -> dict[str, Any] | None:
    """The single config group of a compressed-tensors folder, or None for a plain (bf16) folder."""
    qc = config.get("quantization_config")
    if not qc:
        return None
    if qc.get("quant_method") != "compressed-tensors":
        raise UnsupportedFormat(f"language model quantisation {qc.get('quant_method')!r} is not supported")
    groups = list((qc.get("config_groups") or {}).values())
    if len(groups) != 1:
        raise UnsupportedFormat("expected one compressed-tensors config group")
    w = groups[0].get("weights") or {}
    fmt = groups[0].get("format") or qc.get("format")
    return {"format": fmt, **w}


def precision(config: dict[str, Any]) -> str:
    s = scheme(config)
    if s is None:
        return "bf16"
    if s["format"] == "pack-quantized":
        return f"int{int(s['num_bits'])}"
    return {"float-quantized": "fp8", "mxfp8-quantized": "mxfp8"}.get(s["format"], s["format"])


def build_layers(state: dict[str, torch.Tensor], config: dict[str, Any]) -> dict[str, Any]:
    """Replace every quantised layer's component tensors in `state` by one QuantWeight under `<layer>.weight`."""
    s = scheme(config)
    if s is None:
        return state
    fmt = s["format"]
    out: dict[str, Any] = {}
    layers: dict[str, dict[str, torch.Tensor]] = {}
    suffixes = ("weight_packed", "weight_scale", "weight_shape", "weight_zero_point", "input_scale")
    for key, t in state.items():
        base, _, leaf = key.rpartition(".")
        if leaf in suffixes or (fmt != "pack-quantized" and leaf == "weight" and t.dtype == torch.float8_e4m3fn):
            layers.setdefault(base, {})[leaf] = t
        else:
            out[key] = t
    for base, comps in layers.items():
        if fmt == "pack-quantized":
            spec = QuantSpec("ct_pack_int", group_size=int(s.get("group_size") or 32), bits=int(s["num_bits"]),
                             source="quantization_config")
            w = PackedIntWeight(spec, PackedIntWeight.logical_shape(comps, spec), comps)
            w.configure(s)
        elif fmt == "float-quantized":
            if s.get("strategy") not in ("channel", "tensor"):
                raise UnsupportedFormat(f"fp8 strategy {s.get('strategy')!r} is not supported")
            spec = QuantSpec("ct_fp8_channel", source="quantization_config")
            w = ChannelFp8Weight(spec, tuple(comps["weight"].shape), comps)
        elif fmt == "mxfp8-quantized":
            from graft_core.components.quant.formats.mx import Mxfp8Weight, swizzle

            spec = QuantSpec("mxfp8", group_size=32, source="quantization_config")
            n, k = comps["weight"].shape
            tiles = {"weight": comps["weight"], "weight_scale": swizzle(comps["weight_scale"].view(torch.uint8).reshape(n, k // 32))}
            w = Mxfp8Weight(spec, (int(n), int(k)), tiles)
        else:
            raise UnsupportedFormat(f"compressed-tensors format {fmt!r} is not supported")
        out[base + ".weight"] = w
    return out


def swap_linears(module: torch.nn.Module, state: dict[str, Any], compute_dtype: torch.dtype) -> None:
    """Replace each nn.Linear whose weight in `state` is a QuantWeight by Q1's QuantLinear holding it."""
    from graft_core.components.quant.linear import QuantLinear

    for name, child in list(module.named_modules()):
        if not isinstance(child, torch.nn.Linear):
            continue
        w = state.get(name + ".weight")
        if isinstance(w, QuantBuffers):
            w.fit((child.out_features, child.in_features))
            parent_name, _, leaf = name.rpartition(".")
            parent = module.get_submodule(parent_name) if parent_name else module
            setattr(parent, leaf, QuantLinear(child.in_features, child.out_features, child.bias is not None, w, compute_dtype))
            del state[name + ".weight"]
