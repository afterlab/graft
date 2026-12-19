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
from graft_utils.merge import prediction

FLOAT_TAGS = ("F32", "F16", "BF16", "F64")
QUANT_MARKERS = (".weight_scale", ".scale_weight", ".comfy_quant", ".weight_scale_2", ".input_scale")
TORCH_OF = {tag: dt for dt, tag in SAFETENSORS_DTYPES.items()}
STORAGE = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
# 2-D weights of these kinds stay in 16 bit when the file is stored as fp8 (lookup tables and norms lose too much).
FP8_SKIP = ("embed", "position", "norm", "emb_", "class_embedding", "logit_scale", "pos_")
FP8_MIN_ELEMS = 1 << 16


class MergeError(ValueError):
    """The inputs cannot be merged (wrong files, other families, unmapped adapters); the message names what."""


def check_source(path: Path) -> tuple[dict[str, TensorInfo], dict[str, object]]:
    """The tensor table and metadata of a plain safetensors checkpoint; quantised and pickled files are refused with a reason."""
    if path.suffix.lower() != ".safetensors":
        raise MergeError(f"{path.name}: merging reads safetensors files only (pickled and GGUF files are not merged)")
    table, metadata = read_header(path)
    bad = [k for k, i in table.items() if k.endswith(QUANT_MARKERS) or i.dtype.startswith(("F8", "I8"))]
    if bad or "scaled_fp8" in table:
        raise MergeError(f"{path.name}: holds quantised weights ({(bad or ['scaled_fp8'])[0]}); merge needs fp16, bf16 or fp32 checkpoints")
    return table, metadata


class Source:
    """A lazily read checkpoint."""

    def __init__(self, path: Path):
        from safetensors import safe_open

        self.path = path
        self.table, metadata = check_source(path)
        self.prediction = prediction.read(path, self.table, metadata)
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


def meta(info: Mapping[str, object], pred: prediction.Prediction) -> dict[str, str]:
    said = {prediction.METADATA: "epsilon" if pred.kind == "eps" else "v"} if pred.kind in ("eps", "v") and pred.source else {}
    return {"format": "pt", "graft_merge": json.dumps(info, separators=(",", ":"), sort_keys=True), **said}


def keep_prediction(plan: Plan, a: Source, value: Callable[[str], torch.Tensor]) -> Callable[[str], torch.Tensor]:
    """The new file says A's prediction type with the marker tensors the loaders read, also when A said it another way."""
    added = {name: torch.zeros(0) for name in prediction.markers(a.prediction, a.table)}
    plan.specs.update({name: (t.dtype, tuple(t.shape)) for name, t in added.items()})
    return lambda key: added[key] if key in added else value(key)


def check_same_family(a: Source, other: Source, role: str) -> list[str]:
    """Keys of A that `other` lacks; refuses a pair that shares too few keys or disagrees on a shape."""
    float_keys = [k for k, i in a.table.items() if i.dtype in FLOAT_TAGS]
    missing = [k for k in float_keys if k not in other.table]
    weights = [k for k in float_keys if 0 not in a.table[k].shape]  # without the empty marker tensors
    lacks = [k for k in weights if k not in other.table]
    if not weights or len(lacks) > 0.1 * len(weights):
        raise MergeError(f"{role} ({other.path.name}) is not the same family as {a.path.name}: it lacks {len(lacks)} of {len(weights)} tensors "
                         f"(first: {lacks[0] if lacks else '-'}). Merge checkpoints of one architecture and one key layout.")
    bad = [k for k in float_keys if k in other.table and tuple(other.table[k].shape) != tuple(a.table[k].shape)]
    if bad:
        raise MergeError(f"{role} ({other.path.name}) differs in shape from {a.path.name} at {len(bad)} tensors (first: {bad[0]} "
                         f"{tuple(other.table[bad[0]].shape)} vs {tuple(a.table[bad[0]].shape)})")
    if why := prediction.conflict(a, other, role):
        raise MergeError(why)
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


# Where a text-encoder tensor of a checkpoint lives, by namespace of the adapter file (te1 / te2 / model).
TE1_PREFIXES = ("conditioner.embedders.0.", "cond_stage_model.", "text_encoders.clip_l.")
TE2_PREFIXES = ("conditioner.embedders.1.", "text_encoders.clip_g.")
# OpenCLIP layer parts (SDXL's second text encoder in LDM files) -> the Hugging Face names kohya LoRAs use.
OPENCLIP_PARTS = {"mlp.c_fc": "mlp.fc1", "mlp.c_proj": "mlp.fc2", "attn.out_proj": "self_attn.out_proj"}


def namespace_of(key: str) -> str:
    if key.startswith(TE2_PREFIXES) or ".embedders.1." in key:
        return "te2"
    if key.startswith(TE1_PREFIXES) or ".embedders.0." in key:
        return "te1"
    return "model"


Target = tuple[str, "tuple[int, int] | None"]  # weight key, rows of it (fused attention projections)


def module_index(table: Mapping[str, TensorInfo]) -> dict[str, dict[str, Target | None]]:
    """Per namespace: name of a checkpoint weight module as an adapter file may spell it -> its weight (None when ambiguous).

    Every dot-boundary suffix of the module path is registered in dotted and underscored form, so the kohya name
    `input_blocks_4_1_proj_in` finds `model.diffusion_model.input_blocks.4.1.proj_in` whatever prefix the file drops.
    A te2 adapter only finds modules of the second text encoder, a te1 adapter only the first. OpenCLIP layers (SDXL
    in LDM layout) are also registered under their Hugging Face names, the fused q/k/v projection as three row slices.
    """
    index: dict[str, dict[str, Target | None]] = {"model": {}, "te1": {}, "te2": {}}

    def add(ns: str, path: str, target: Target) -> None:
        parts = path.split(".")
        for i in range(len(parts)):
            tail = ".".join(parts[i:])
            for name in (tail, tail.replace(".", "_")):
                cur = index[ns]
                cur[name] = target if cur.get(name, target) == target else None

    for key, info in table.items():
        ns = namespace_of(key)
        if key.endswith(".weight") and len(info.shape) >= 2:
            add(ns, key[: -len(".weight")], (key, None))
            hit = ns == "te2" and ".resblocks." in key
            if hit:
                head, _, rest = key[: -len(".weight")].partition(".resblocks.")
                layer, _, part = rest.partition(".")
                if part in OPENCLIP_PARTS:
                    add(ns, f"text_model.encoder.layers.{layer}.{OPENCLIP_PARTS[part]}", (key, None))
        elif ns == "te2" and key.endswith(".attn.in_proj_weight") and len(info.shape) == 2 and info.shape[0] % 3 == 0:
            layer = key.partition(".resblocks.")[2].partition(".")[0]
            rows = info.shape[0] // 3
            for i, name in enumerate(("q_proj", "k_proj", "v_proj")):
                add(ns, f"text_model.encoder.layers.{layer}.self_attn.{name}", (key, (i * rows, (i + 1) * rows)))
    return index


@dataclass
class BakeJob:
    adapters: list  # (Adapter, strength, rows or None) per module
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
            target = index.get(g.namespace, {}).get(g.path)
            if target is None:
                unmapped.append(g.name)
                continue
            key, rows = target
            adapter = Adapter(kind, {s: tensors[k] for s, k in g.keys.items()})
            shape = table[key].shape if rows is None else (rows[1] - rows[0], *table[key].shape[1:])
            n = 1
            for d in shape:
                n *= d
            m = 1
            for d in adapter.delta_shape:
                m *= d
            if n != m:
                raise MergeError(f"{path.name}: {g.name} has {tuple(adapter.delta_shape)}, the checkpoint's {key[: -len('.weight')]} has {tuple(shape)}")
            jobs.setdefault(key, BakeJob([])).adapters.append((adapter, strength, rows))
            bias_key = key[: -len(".weight")] + ".bias"
            if rows is None and adapter.bias_delta() is not None and bias_key in table:
                jobs.setdefault(bias_key, BakeJob([])).bias.append((adapter, strength))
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
        for adapter, strength, rows in job.adapters:
            part = w if rows is None else w[rows[0]:rows[1]]
            delta = adapter.delta().reshape(part.shape)
            if adapter.dora is not None:
                part = part + strength * (dora_weight(part, delta, adapter.dora) - part)
            else:
                part = part + delta * strength
            if rows is None:
                w = part
            else:
                w = w.clone()
                w[rows[0]:rows[1]] = part
        return w

    return value
