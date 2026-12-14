"""Checkpoint merge and LoRA bake maths, streamed tensor by tensor.

Sources are safetensors files read lazily (one tensor at a time), so a merge of two 7 GB checkpoints holds a few
tensors in memory, never a whole model. The arithmetic runs in float32 on the CPU; the result is cast to the chosen
storage type. Casts into fp8 go through the quantisation helpers of the core pack (seeded stochastic rounding and
the per-tensor scaled-fp8 writer); this module has no rounding code of its own.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import torch

from graft_core.loading.state_dict import SAFETENSORS_DTYPES, TensorInfo, read_header, write_safetensors

FLOAT_TAGS = ("F32", "F16", "BF16", "F64")
QUANT_MARKERS = (".weight_scale", ".scale_weight", ".comfy_quant", ".weight_scale_2", ".input_scale")
TORCH_OF = {tag: dt for dt, tag in SAFETENSORS_DTYPES.items()}
STORAGE = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
# 2-D weights of these kinds stay in 16 bit when the file is stored as fp8 (lookup tables and norms lose too much).
FP8_SKIP = ("embed", "position", "norm", "emb_", "class_embedding", "logit_scale", "pos_")
FP8_MIN_ELEMS = 1 << 16


class MergeError(ValueError):
    """The inputs cannot be merged (wrong files, other families, unmapped adapters); the message names what."""


def check_source(path: Path) -> dict[str, TensorInfo]:
    """The tensor table of a plain safetensors checkpoint; quantised and pickled files are refused with a reason."""
    if path.suffix.lower() != ".safetensors":
        raise MergeError(f"{path.name}: merging reads safetensors files only (pickled and GGUF files are not merged)")
    table, _ = read_header(path)
    bad = [k for k, i in table.items() if k.endswith(QUANT_MARKERS) or i.dtype.startswith(("F8", "I8"))]
    if bad or "scaled_fp8" in table:
        raise MergeError(f"{path.name}: holds quantised weights ({(bad or ['scaled_fp8'])[0]}); merge needs fp16, bf16 or fp32 checkpoints")
    return table


class Source:
    """A lazily read checkpoint."""

    def __init__(self, path: Path):
        from safetensors import safe_open

        self.path = path
        self.table = check_source(path)
        self._handle = safe_open(str(path), framework="pt", device="cpu")

    def get(self, key: str) -> torch.Tensor:
        return self._handle.get_tensor(key)

    def close(self) -> None:
        self._handle = None


@dataclass
class Plan:
    """What the output file holds: A's keys in A's order, how each is stored, and notes for the report."""

    specs: dict[str, tuple[torch.dtype, tuple[int, ...]]] = field(default_factory=dict)
    scaled: dict[str, str] = field(default_factory=dict)  # fp8 weight key -> its scale key
    notes: list[str] = field(default_factory=list)


def plan_output(table: Mapping[str, TensorInfo], store: str) -> Plan:
    """Storage of every tensor: floats go to `store` (keep = as in A); with fp8, big 2-D weights become scaled fp8."""
    plan = Plan()
    for key, info in table.items():
        src = TORCH_OF[info.dtype]
        if info.dtype not in FLOAT_TAGS:
            plan.specs[key] = (src, tuple(info.shape))
            continue
        if store == "fp8":
            n = 1
            for d in info.shape:
                n *= d
            if len(info.shape) == 2 and key.endswith(".weight") and n >= FP8_MIN_ELEMS and not any(s in key for s in FP8_SKIP):
                plan.specs[key] = (torch.float8_e4m3fn, tuple(info.shape))
                scale = key[: -len(".weight")] + ".weight_scale"
                plan.specs[scale] = (torch.float32, (1,))
                plan.scaled[key] = scale
                continue
            plan.specs[key] = (torch.bfloat16 if info.dtype == "BF16" else torch.float16, tuple(info.shape))
        else:
            plan.specs[key] = (src if store == "keep" else STORAGE[store], tuple(info.shape))
    return plan


def write_plan(path: Path, plan: Plan, value: Callable[[str], torch.Tensor], metadata: dict[str, str], *, seed: int,
               check: Callable[[], None]) -> int:
    """Write the file; `value(key)` gives each tensor of A's key set as float32 (floats) or in its own dtype."""
    pending: dict[str, torch.Tensor] = {}
    quant = None
    if plan.scaled:
        try:
            from graft_core.components.quant.formats.fp8_scaled import quantize_fp8_scaled as quant
        except ImportError as err:
            raise MergeError("fp8 output needs the core pack's quantisation helpers (a newer Graft build)") from err

    def produce(name: str) -> torch.Tensor:
        check()
        if name in pending:
            return pending.pop(name)
        dtype = plan.specs[name][0]
        t = value(name)
        if name in plan.scaled:
            q, scale = quant(t.to(torch.float32), dtype=torch.float8_e4m3fn, stochastic=True, seed=seed, key=name)
            pending[plan.scaled[name]] = scale.reshape(1)
            return q
        return t.to(dtype) if t.dtype != dtype else t

    return write_safetensors(path, plan.specs, produce, metadata=metadata)


def meta(info: Mapping[str, object]) -> dict[str, str]:
    return {"format": "pt", "graft_merge": json.dumps(info, separators=(",", ":"), sort_keys=True)}


def check_same_family(a: Source, other: Source, role: str) -> list[str]:
    """Keys of A that `other` lacks; refuses a pair that shares too few keys or disagrees on a shape."""
    float_keys = [k for k, i in a.table.items() if i.dtype in FLOAT_TAGS]
    missing = [k for k in float_keys if k not in other.table]
    if not float_keys or len(missing) > 0.1 * len(float_keys):
        raise MergeError(f"{role} ({other.path.name}) is not the same family as {a.path.name}: it lacks {len(missing)} of {len(float_keys)} tensors "
                         f"(first: {missing[0] if missing else '-'}). Merge checkpoints of one architecture and one key layout.")
    bad = [k for k in float_keys if k in other.table and tuple(other.table[k].shape) != tuple(a.table[k].shape)]
    if bad:
        raise MergeError(f"{role} ({other.path.name}) differs in shape from {a.path.name} at {len(bad)} tensors (first: {bad[0]} "
                         f"{tuple(other.table[bad[0]].shape)} vs {tuple(a.table[bad[0]].shape)})")
    return missing


def merge_value(a: Source, b: Source, c: Source | None, mode: str, ratio: float, missing_b: set[str], missing_c: set[str]):
    def value(key: str) -> torch.Tensor:
        ta = a.get(key)
        if a.table[key].dtype not in FLOAT_TAGS or key in missing_b:
            return ta
        x = ta.to(torch.float32)
        y = b.get(key).to(torch.float32)
        if mode == "weighted":
            return x * (1.0 - ratio) + y * ratio
        if c is None or key in missing_c:
            return ta
        return x + (y - c.get(key).to(torch.float32)) * ratio

    return value


# LoRA baking


def load_adapter_file(path: Path) -> tuple[dict[str, torch.Tensor], dict[str, object]]:
    if path.suffix.lower() != ".safetensors":
        raise MergeError(f"{path.name}: LoRA files are read as safetensors only (pickle formats can run code)")
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as handle:
        return {k: handle.get_tensor(k) for k in handle.keys()}, dict(handle.metadata() or {})


def module_index(table: Mapping[str, TensorInfo]) -> dict[str, str | None]:
    """Name of a checkpoint weight module as an adapter file may spell it -> the module (None when two modules claim it).

    Every dot-boundary suffix of the module path is registered in dotted and underscored form, so the kohya name
    `input_blocks_4_1_proj_in` finds `model.diffusion_model.input_blocks.4.1.proj_in` whatever prefix the file drops.
    """
    index: dict[str, str | None] = {}
    for key, info in table.items():
        if not key.endswith(".weight") or len(info.shape) < 2:
            continue
        module = key[: -len(".weight")]
        parts = module.split(".")
        for i in range(len(parts)):
            tail = ".".join(parts[i:])
            for name in (tail, tail.replace(".", "_")):
                index[name] = module if index.get(name, module) == module else None
    return index


@dataclass
class BakeJob:
    adapters: list  # (Adapter, strength) per module
    bias: list = field(default_factory=list)


def plan_bake(table: Mapping[str, TensorInfo], loras: list[tuple[Path, float]], skip_unmapped: bool) -> tuple[dict[str, BakeJob], list[str]]:
    """Weight key (or bias key) -> adapters to add, and one report line per file."""
    from graft_core.loras.adapters import Adapter
    from graft_core.loras.keys import classify, group_keys

    index = module_index(table)
    jobs: dict[str, BakeJob] = {}
    report: list[str] = []
    for path, strength in loras:
        tensors, _ = load_adapter_file(path)
        groups, strays = group_keys(tensors.keys())
        mapped, unmapped, unsupported = 0, [], []
        for g in groups.values():
            kind = classify(g.keys)
            if kind not in ("lora", "locon_tucker", "loha", "lokr", "diff"):
                unsupported.append(f"{g.name}: {kind}")
                continue
            module = index.get(g.path)
            if module is None:
                unmapped.append(g.name)
                continue
            adapter = Adapter(kind, {s: tensors[k] for s, k in g.keys.items()})
            shape = table[module + ".weight"].shape
            n = 1
            for d in shape:
                n *= d
            m = 1
            for d in adapter.delta_shape:
                m *= d
            if n != m:
                raise MergeError(f"{path.name}: {g.name} has {tuple(adapter.delta_shape)}, the checkpoint's {module} has {tuple(shape)}")
            jobs.setdefault(module + ".weight", BakeJob([])).adapters.append((adapter, strength))
            if adapter.bias_delta() is not None and module + ".bias" in table:
                jobs.setdefault(module + ".bias", BakeJob([])).bias.append((adapter, strength))
            mapped += 1
        problems = unmapped + unsupported
        if (problems or strays) and not skip_unmapped:
            first = (problems + strays)[:3]
            raise MergeError(f"{path.name}: {len(problems) + len(strays)} of {mapped + len(problems) + len(strays)} adapters do not apply to this checkpoint "
                             f"(first: {', '.join(first)}). Adapters must use the checkpoint's own key names (kohya LDM, or the file's "
                             f"layout); other layouts go through Load LoRA instead. Set skip_unmapped to bake the rest.")
        if mapped == 0:
            raise MergeError(f"{path.name}: no adapter of this file applies to the checkpoint")
        report.append(f"{path.name}: {mapped} modules baked at strength {strength:g}" + (f", {len(problems) + len(strays)} skipped" if problems or strays else ""))
    return jobs, report


def bake_value(a: Source, jobs: dict[str, BakeJob]):
    from graft_core.loras.adapters import dora_weight

    def value(key: str) -> torch.Tensor:
        t = a.get(key)
        job = jobs.get(key)
        if job is None or a.table[key].dtype not in FLOAT_TAGS:
            return t
        w = t.to(torch.float32)
        if key.endswith(".bias"):
            for adapter, strength in job.bias:
                w = w + adapter.bias_delta().reshape(w.shape) * strength
            return w
        for adapter, strength in job.adapters:
            delta = adapter.delta().reshape(w.shape)
            if adapter.dora is not None:
                w = w + strength * (dora_weight(w, delta, adapter.dora) - w)
            else:
                w = w + delta * strength
        return w

    return value
