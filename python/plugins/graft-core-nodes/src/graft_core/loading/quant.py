"""Modules whose linear weights keep a low-precision or quantised storage format.

`load_quantized` builds on a meta-initialised module: every `nn.Linear` whose file weight is a `QuantWeight`
(`components.quant.read_quant_state`: int8 / ConvRot, scaled fp8, w4a8 / w6a8, nvfp4, mxfp8, ...) becomes a
`QuantLinear`, every `nn.Embedding` with one a `QuantEmbedding` (rows gathered, then dequantised; the table stays in
host RAM unless it is tied to another module's weight), every linear whose weight is a GGUF block tensor becomes
a `GGUFLinear` (diffusers' layer, decoded per call a chunk at a time into the compute dtype), every one whose weight is stored in another dtype than the compute
dtype (fp8 e4m3fn / e5m2, fp16 under fp32 compute, ...) becomes a `CastLinear` (cast per call), and every other tensor
(norm scales, biases, modulation, a QuantWeight that is not a linear or embedding weight) is upcast or dequantised once
to the compute dtype. So quantised weights are never expanded in memory, while norms and biases stored in fp8 still
compute in bf16.

Storage stays what the file holds, except when `storage` asks for a re-type: fp8 targets are written as per-tensor
scaled fp8 (`components.quant.quantize_fp8_scaled`), other dtypes are plain casts.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import TypeVar

import torch
import torch.nn.functional as F
from graft import is_out_of_memory
from torch import nn

from graft_core.components.quant import policy
from graft_core.components.quant.spec import is_quant_weight
from graft_core.loading.gguf import dequantize, is_quantized, quant_name
from graft_core.loading.meta import LoadError, assign_weights, empty_parameters

_FP8 = (torch.float8_e4m3fn, torch.float8_e5m2)
ROOM = 1 << 30  # free bytes the card needs before weights are repacked on it at load (a band of rows takes a third of that)
T = TypeVar("T")


@torch.compiler.disable
def cast_weight(weight: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """The weight cast helper (outside torch.compile, like the quant dequant helper)."""
    return weight.to(dtype)


class CastLinear(nn.Linear):
    """`nn.Linear` whose parameters keep their storage dtype and are cast to `compute_dtype` per call."""

    def __init__(self, in_features: int, out_features: int, bias: bool, compute_dtype: torch.dtype):
        super().__init__(in_features, out_features, bias, device="meta")
        self.compute_dtype = compute_dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = cast_weight(self.weight, self.compute_dtype)
        bias = None if self.bias is None else self.bias.to(self.compute_dtype)
        return F.linear(x.to(self.compute_dtype), weight, bias)


def _log_routes(module: nn.Module, device: str | torch.device) -> None:
    """One log line: how many quantised linears run native vs dequant per format on `device`."""
    from graft_core.components.quant import QuantLinear

    routes = Counter(f"{m.spec.fmt} {m.route(device)}" for m in module.modules() if isinstance(m, QuantLinear))
    if routes:
        policy.log.info("quant compute on %s: %s", device, ", ".join(f"{k} {v}" for k, v in sorted(routes.items())))


@dataclass
class QuantReport:
    """What `load_quantized` did: linear kinds, storage formats, tensors assigned and left unfilled."""

    linears: Counter = field(default_factory=Counter)  # "quant" / "gguf" / "cast" / "plain" / "embedding"
    storage: Counter = field(default_factory=Counter)  # storage format of linear weights
    assigned: int = 0
    unfilled: list[str] = field(default_factory=list)
    ignored: list[str] = field(default_factory=list)

    def summary(self) -> str:
        kinds = ", ".join(f"{k} {v}" for k, v in sorted(self.linears.items()))
        stores = ", ".join(f"{k} {v}" for k, v in sorted(self.storage.items()))
        return f"linears: {kinds}; weight storage: {stores}; tensors assigned {self.assigned}; unfilled {len(self.unfilled)}"


def _decode_caps(device: str | torch.device) -> policy.Capabilities:
    """The capability decode-at-load is decided for: the load device's, or the accelerator's when the module is loaded
    on the CPU tier of a machine with one (the model manager moves it there to run, and a grouped w*a8 weight left
    packed would be dequantised in float32 on every call)."""
    caps = policy.capabilities(device)
    if caps.kind == "cpu" and torch.cuda.is_available():
        return policy.capabilities(torch.device("cuda"))
    return caps


def _decodes_at_load(module: nn.Module, state: Mapping[str, torch.Tensor], device: str | torch.device) -> bool:
    """Whether the grouped w*a8 linears of `module` become int8 at load, or stay packed because the int8 model would
    not leave the card room (`policy.decodes_at_load`)."""
    if not torch.cuda.is_available():
        return True
    device = torch.device(device)
    card = torch.cuda.get_device_properties(device if device.type == "cuda" else torch.cuda.current_device()).total_memory
    size = 0
    for name, child in module.named_modules():
        if type(child) is nn.Linear:
            weight = state.get(f"{name}.weight")
            size += child.in_features * child.out_features if hasattr(weight, "decode_int8") else 0
    if policy.decodes_at_load(size, card):
        return True
    policy.log.info("w*a8 weights stay packed: %.1f GB as int8 on a %.1f GB card; each layer is decoded when it runs", size / 1e9, card / 1e9)
    return False


def _on_the_card(repack: Callable[[torch.device], T], device: str | torch.device) -> T:
    """`repack(device)` run on the card when it has `ROOM` left: repacking a weight is many times faster there than on the
    processor and gives the same bytes. Without the room, or when it runs out after all, `repack` gets `device`."""
    device = torch.device(device)
    if device.type == "cpu" and torch.cuda.is_available():
        free = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        if free >= ROOM:
            try:
                return repack(torch.device("cuda"))
            except RuntimeError as err:
                if not is_out_of_memory(err):
                    raise
    return repack(device)


def _swap_linears(module: nn.Module, state: Mapping[str, torch.Tensor], compute_dtype: torch.dtype, report: QuantReport,
                  *, compute: str | None = None, device: str | torch.device = "cpu", kernels: bool = False,
                  check: Callable[[], None] | None = None):
    """Replace linears in place; returns the weight keys that must keep their storage format."""
    from graft_core.components.quant.gguf_linear import GGUFLinear

    from graft_core.components.quant import QuantEmbedding, QuantLinear
    from graft_core.components.quant.kernels import BlockTable, kernel_weight

    keep: set[str] = set()
    decode = _decodes_at_load(module, state, device)
    counts = Counter(id(p) for _, p in module.named_parameters(remove_duplicate=False))
    for name, child in list(module.named_modules()):
        scale = getattr(child, "scalar_embed_scale", None) if kernels else None  # Gemma's table multiplies what it looks up
        table = state.get(f"{name}.weight") if type(child) is nn.Embedding or scale is not None else None
        if is_quant_weight(table) or (kernels and table is not None and is_quantized(table)):
            weight = table if is_quant_weight(table) else BlockTable(table)
            weight.fit((child.num_embeddings, child.embedding_dim))
            tied = counts[id(child.weight)] > 1
            new = QuantEmbedding(child.num_embeddings, child.embedding_dim, weight, compute_dtype,
                                 padding_idx=child.padding_idx, host=not tied, scale=scale)
            parent_name, _, leaf = name.rpartition(".")
            setattr(module.get_submodule(parent_name) if parent_name else module, leaf, new)
            keep.add(f"{name}.weight")
            report.linears["embedding"] += 1
            report.storage[weight.spec.fmt] += 1
            continue
        if type(child) is not nn.Linear:
            continue
        key = f"{name}.weight"
        weight = state.get(key)
        if weight is None:
            continue
        if check is not None:
            check()
        has_bias = child.bias is not None
        if kernels and is_quantized(weight):
            weight = _on_the_card(lambda work, w=weight: kernel_weight(w, device=device, work=work), device)
        if is_quant_weight(weight):
            weight.fit((child.out_features, child.in_features))
            if decode and hasattr(weight, "decode_int8") and policy.decide(
                    weight.spec, _decode_caps(device), policy.configured_mode(compute), compute_dtype=compute_dtype) == policy.DECODE:
                weight = _on_the_card(lambda work, w=weight: w.decode_int8(work=work), weight.device)
            new = QuantLinear(child.in_features, child.out_features, has_bias, weight, compute_dtype, compute=compute)
            kind = "quant"
        elif is_quantized(weight):
            with empty_parameters():
                new = GGUFLinear(child.in_features, child.out_features, has_bias, compute_dtype=compute_dtype)
            kind = "gguf"
        elif weight.dtype != compute_dtype:
            new = CastLinear(child.in_features, child.out_features, has_bias, compute_dtype)
            kind = "cast"
        else:
            report.linears["plain"] += 1
            report.storage[quant_name(weight)] += 1
            continue
        new.requires_grad_(False)
        parent_name, _, leaf = name.rpartition(".")
        setattr(module.get_submodule(parent_name) if parent_name else module, leaf, new)
        keep.add(key)
        report.linears[kind] += 1
        report.storage[weight.spec.fmt if kind == "quant" else quant_name(weight)] += 1
    return keep


def load_quantized(
    module: nn.Module,
    state: Mapping[str, torch.Tensor],
    *,
    device: str | torch.device,
    compute_dtype: torch.dtype,
    ignore_unexpected: Iterable[str] = (),
    storage: torch.dtype | None = None,
    compute: str | None = None,
    stored: tuple[str, ...] = (),
    kernels: bool = False,
    check: Callable[[], None] | None = None,
) -> QuantReport:
    """Swap linears by storage format, cast the remaining tensors and assign everything to `module`.

    `storage` re-types the plain floating weights of linears first (fp8 from bf16, bf16 from fp8, ...); GGUF
    blocks, norms, biases and embeddings are left alone. `compute` (`auto` | `native` | `dequant`, default the worker
    setting) picks native low-precision matmuls (`components.quant.policy`); grouped w*a8 layers are decoded to int8 here
    when the device can run int8 matmul and the decoded model leaves it room. Plain tensors whose name ends with one of
    `stored` keep the dtype of the file instead of taking `compute_dtype`. `kernels` puts GGUF linears in the form of
    torch's 4-bit kernel and leaves a GGUF embedding table in host memory (`components.quant.kernels`), for a model called once per token.
    `check` is called before every layer; what it raises ends the load.

    Raises `LoadError` listing every unexpected key and every parameter left on the meta device.
    """
    from graft_core.components.quant import QuantEmbedding, QuantLinear

    report = QuantReport()
    if storage is not None:
        state = retype_linears(module, state, storage)
    keep = _swap_linears(module, state, compute_dtype, report, compute=compute, device=device, kernels=kernels, check=check)
    quant_keys = {k for k in keep if isinstance(module.get_submodule(k.rpartition(".")[0]), (QuantLinear, QuantEmbedding))}
    gguf_keys = {k for k in keep if k not in quant_keys and is_quantized(state[k])}
    for key in sorted(gguf_keys):
        parent, _, leaf = key.rpartition(".")
        setattr(module.get_submodule(parent), leaf, state[key].to(device))
    rest = {}
    for key in quant_keys:  # the swapped module's own buffers (a host-RAM embedding table has none)
        owner = key.rpartition(".")[0]
        for buf, value in module.get_submodule(owner).named_buffers(prefix=owner):
            rest[buf] = value
    for key, tensor in state.items():
        if key in gguf_keys or key in quant_keys:
            continue
        if is_quant_weight(tensor) or hasattr(tensor, "dense_all"):
            rest[key] = tensor.dense_all(compute_dtype) if hasattr(tensor, "dense_all") else tensor.dense(compute_dtype)
            report.storage[f"{_fmt(tensor)} (dequantised)"] += 1
            continue
        if key in keep or not (tensor.is_floating_point() or is_quantized(tensor)) or (stored and key.endswith(stored) and not is_quantized(tensor)):
            rest[key] = tensor
        else:
            rest[key] = dequantize(tensor, compute_dtype)
    loaded = assign_weights(
        module, rest, device=device, allow_missing=tuple(gguf_keys), ignore_unexpected=tuple(ignore_unexpected)
    )
    report.assigned = loaded.loaded + len(gguf_keys)
    report.ignored = loaded.ignored
    report.unfilled = meta_parameters(module)
    _log_routes(module, device)
    if report.unfilled:
        raise LoadError(f"{type(module).__name__}: {len(report.unfilled)} parameters left unfilled: {report.unfilled[:20]}")
    return report


def retype_linears(module: nn.Module, state: Mapping[str, torch.Tensor], dtype: torch.dtype) -> dict[str, torch.Tensor]:
    """`state` with the plain floating weight of every `nn.Linear` of `module` re-typed to `dtype`: an fp8 target
    becomes a per-tensor scaled fp8 QuantWeight (scale = amax / finfo.max, the `_scaled_mm` scale_b; plain fp8 weights
    the file already holds are left as they are), any other dtype is a plain cast."""
    from graft_core.components.quant import QuantSpec, quantize_fp8_scaled
    from graft_core.components.quant.formats.fp8_scaled import Fp8ScaledWeight

    out = dict(state)
    for name, child in module.named_modules():
        key = f"{name}.weight"
        weight = out.get(key)
        if type(child) is not nn.Linear or weight is None or is_quant_weight(weight) or is_quantized(weight):
            continue
        if not weight.is_floating_point():
            continue
        if dtype in _FP8:
            if weight.dtype in _FP8:
                out[key] = weight.to(dtype)
                continue
            q, scale = quantize_fp8_scaled(weight, dtype=dtype)
            out[key] = Fp8ScaledWeight(QuantSpec("fp8_scaled", bits=8, source="retype"), tuple(weight.shape),
                                       {"weight": q, "weight_scale": scale})
        else:
            out[key] = weight.to(dtype)
    return out


def _fmt(value) -> str:
    spec = getattr(value, "spec", None)
    if spec is None and hasattr(value, "experts"):
        spec = value.experts[0].spec
    return spec.fmt if spec is not None else type(value).__name__


def meta_parameters(module: nn.Module) -> list[str]:
    """Names of parameters and buffers still on the meta device."""
    names = [n for n, p in module.named_parameters() if p.is_meta]
    names += [n for n, b in module.named_buffers() if b is not None and b.is_meta]
    return names
