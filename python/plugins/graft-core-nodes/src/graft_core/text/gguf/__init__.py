"""GGUF text encoders, LLMs and vision projectors (models-plan T5): a GGUF file read as the Hugging Face checkpoint
the text runtimes already build from.

llama.cpp-named files (`blk.N.attn_q`, `token_embd`, ...) are translated per architecture with the inverse of the
converter's value transforms (`maps`: qwen2, qwen2vl, qwen3, qwen3vl, qwen35 with its Gated DeltaNet tensors, gemma2,
gemma3, gemma4, llama / mistral3, t5 / t5encoder; mmproj `clip` files of the Qwen VL towers and of Gemma 4). Files already in
Hugging Face names (`model.layers.*`, `visual.*`, no metadata at all, as some single-file exports are) are read as they
are. The architecture comes from `general.architecture`, else from the tensor names.

Quantised tensors stay quantised (diffusers' `GGUFParameter`, decoded per call by `components.quant.ggml`); the
transforms work on their raw block rows. Strict: a tensor that no rule claims and that is not a known extra (T5's
decoder, MTP blocks, rotary tables) fails the read with its name (the report `t5.py` gives), and the runtimes check
the translated state against the network they build (missing / unexpected).

- `read_header(path)` and `read_quant_state(path, prefixes=)`: drop-in for `loading.state_dict.read_header` and
  `components.quant.read_quant_state`; safetensors files go to those, GGUF files come back in Hugging Face names.
- `plan_for(path)`: the translation (architecture, rules, ignored tensors); `report(path)`: its summary.

Owner: the TXB lane.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch

from graft_core.components.quant.formats.int4 import GROUP
from graft_core.text.gguf.maps import (
    ARCHS,
    DEEPSTACK,
    GEMMA_VISION,
    GLOBAL,
    IGNORED,
    NORMS,
    PROJECTORS,
    QWEN4,
    QWEN4_GLOBAL,
    QWEN4_NORMS,
    T5_GLOBAL,
    VISION_BLOCK,
    VISION_GLOBAL,
    Plan,
    Rule,
)

VISION_PREFIX, GEMMA_VISION_PREFIX = "model.visual.", "model.embed_vision."
_HF_ROOTS = ("model.", "visual.", "encoder.", "decoder.", "shared.", "language_model.", "lm_head.", "embed_tokens.", "layers.")
_BLOCK = re.compile(r"(?:(enc|dec|v)\.)?blk\.(\d+)\.(.+)")


class GGUFMapError(ValueError):
    """A GGUF file whose tensors are not a text encoder, LLM or vision projector this package maps."""


def is_gguf(path: str | Path) -> bool:
    return Path(path).suffix.lower() == ".gguf"


# --- planning (header only) ----------------------------------------------------------------------------------------


def guess_arch(names: Iterable[str]) -> str:
    """The architecture of a file without `general.architecture`, from its tensor names."""
    names = list(names)
    has = lambda part: any(part in n for n in names)  # noqa: E731
    if not any(n.startswith(("blk.", "v.blk.", "enc.blk.", "token_embd.", "mm.")) for n in names):
        return "hf"
    if has("v.blk."):
        return "clip"
    if has("enc.blk."):
        return "t5encoder"
    if has(".hc_attn_up."):
        return "qwen4exp"
    if has(".ssm_a") or has(".ssm_conv1d."):
        return "qwen35"
    if has(".layer_output_scale"):
        return "gemma4"
    if has(".post_ffw_norm."):
        return "gemma3" if has(".attn_q_norm.") else "gemma2"
    if has(".attn_q_norm."):
        return "qwen3"
    if has(".attn_q.bias"):
        return "qwen2"
    return "llama"


def make_plan(tensors: dict[str, tuple[str, tuple[int, ...]]], meta: dict[str, Any]) -> Plan:
    """The translation of a GGUF tensor table (name -> (GGML type, torch-order shape)) and its scalar metadata."""
    arch = str(meta.get("general.architecture") or guess_arch(tensors))
    if arch != "hf" and not any(n.startswith(("blk.", "v.blk.", "enc.blk.", "token_embd.", "mm.")) for n in tensors):
        arch = "hf"  # named like a Hugging Face checkpoint whatever the metadata says
    if arch == "hf":
        plan = Plan("hf")
        for name, (kind, shape) in tensors.items():
            plan.rules[name] = Rule((name,), (), tuple(shape), kind)
        return plan
    if arch == "clip":
        return _vision_plan(tensors, meta)
    spec = ARCHS.get(arch)
    if spec is None:
        raise GGUFMapError(f"GGUF architecture {arch!r} is not a text encoder or LLM Graft reads "
                           f"(known: {', '.join(sorted(ARCHS))}, and clip vision projectors)")
    plan = Plan(arch)
    blocks = meta.get(f"{arch}.block_count")
    predict = {int(m.group(1)) for n in tensors for m in [re.match(r"blk\.(\d+)\.nextn\.", n)] if m}
    linear = _linear_params(arch, tensors, meta) if spec.linear_attention else {}
    plan.params.update(linear)
    ple = sorted({int(m.group(1)) for n in tensors for m in [re.match(r"blk\.(\d+)\.ple_key\.", n)] if m}) if spec.qwen4 else []
    if len(ple) > 1:
        raise GGUFMapError(f"a Qwen4 file with {len(ple)} PLE layers has one n-gram table for them: Graft reads files with one")
    for name, (kind, shape) in tensors.items():
        shape = tuple(int(d) for d in shape)
        if any(p.fullmatch(name) for p in IGNORED):
            plan.ignored.append(name)
            continue
        m = _BLOCK.fullmatch(name)
        if m is None:
            base, _, suffix = name.partition(".")
            if spec.t5 and name.startswith("enc.output_norm."):
                base, suffix = "enc.output_norm", name[len("enc.output_norm."):]
            table = T5_GLOBAL if spec.t5 else GLOBAL
            if spec.qwen4 and (base in QWEN4_GLOBAL or base == "per_layer_token_embd"):
                if base == "per_layer_token_embd":
                    if not ple:
                        plan.without_target.append(name)
                        continue
                    target = f"model.layers.{ple[0]}.ple.ple_embedding.ngram_embedding"
                else:
                    target = QWEN4_GLOBAL[base]
                steps = (("shift", {"by": -1.0}),) if base in QWEN4_NORMS and suffix == "weight" else ()
                plan.rules[f"{target}.{suffix}"] = Rule((name,), steps, shape, kind)
                continue
            if base not in table:
                plan.without_target.append(name)
                continue
            steps = (("shift", {"by": -1.0}),) if spec.shift and base in NORMS and suffix == "weight" else ()
            plan.rules[f"{table[base]}.{suffix}"] = Rule((name,), steps, shape, kind)
            continue
        side, i, rest = m.group(1), int(m.group(2)), m.group(3)
        if spec.t5 != (side in ("enc", "dec")) or side == "v":
            plan.without_target.append(name)
            continue
        if i in predict or (blocks is not None and i >= int(blocks)):
            plan.ignored.append(name)  # multi-token-prediction blocks after the decoder (some converters count them in)
            continue
        base, _, suffix = rest.partition(".")
        root = f"encoder.block.{i}." if spec.t5 else f"model.layers.{i}."
        if spec.qwen4 and rest in _QWEN4_PARTNERS and f"blk.{i}.{_QWEN4_PARTNERS[rest]}" in tensors:
            continue  # one half of a tensor its partner's rule makes
        made = _qwen4_rules(root, rest, name, kind, shape, tensors, meta) if spec.qwen4 else None
        if made is None:
            made = _block_rules(arch, spec, root, base, suffix, name, kind, shape, linear, meta)
        if not made:
            plan.without_target.append(name)
        for hf, rule in made:
            plan.rules[hf] = rule
    return plan


def _block_rules(arch: str, spec: Any, root: str, base: str, suffix: str, name: str, kind: str, shape: tuple[int, ...],
                 lin: dict[str, int], meta: dict[str, Any]) -> list[tuple[str, Rule]]:
    if spec.linear_attention:
        special = _linear_rules(root, base, suffix, name, kind, shape, lin)
        if special is not None:
            return special
    if base == "layer_output_scale" and arch == "gemma4":
        return [(root + "layer_scalar", Rule((name,), (), shape, kind))]
    if base not in spec.block or not suffix:
        return []
    steps: tuple = ()
    if spec.shift and base in NORMS and suffix == "weight":
        steps = (("shift", {"by": -1.0}),)
    if spec.unpermute and base in ("attn_q", "attn_k") and suffix in ("weight", "bias"):
        heads = meta.get(f"{arch}.attention.head_count" if base == "attn_q" else f"{arch}.attention.head_count_kv")
        if base == "attn_k" and heads is None:
            heads = meta.get(f"{arch}.attention.head_count")
        heads = int(heads) if heads else shape[0] // 128  # Mistral and Llama heads are 128 wide
        steps = (("unpermute", {"heads": heads}),)
    return [(f"{root}{spec.block[base]}.{suffix}", Rule((name,), steps, shape, kind))]


QWEN4_ARRAYS = tuple(f"qwen4exp.{k}" for k in ("ple.layer_multipliers", "ple.head_offsets", "ple.head_vocab_sizes", "attention.compress_ratios",
                                                 "attention.recurrent_layers"))
_QWEN4_PARTNERS = {"indexer.k_proj.weight": "indexer.q_proj.weight"}  # half -> the one whose rule makes both


def _qwen4_rules(root: str, rest: str, name: str, kind: str, shape: tuple[int, ...], tensors: dict[str, tuple[str, tuple[int, ...]]],
                 meta: dict[str, Any]) -> list[tuple[str, Rule]] | None:
    """Qwen4's block tensors that Qwen3.5 does not have (None for one it has)."""
    stem, _, suffix = rest.rpartition(".")
    block = name[: -len(rest)]
    if rest in ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"):  # kept apart: joined they would be a copy of 12 GB
        return [(root + "mlp.experts." + rest.split("_")[1] + "_proj", Rule((name,), (), shape, kind))]
    if rest == "indexer.q_proj.weight":
        k = block + "indexer.k_proj.weight"
        if k not in tensors:
            return []
        rows = shape[0] + int(tensors[k][1][0])
        return [(root + "self_attn.indexer.index_qk_proj.weight", Rule((name, k), (("cat", {}),), (rows, *shape[1:]), kind))]
    if stem in ("hc_attn_down_inject", "hc_ffn_down_inject") and suffix == "weight":
        part = "attn_hyper_connection." if stem.startswith("hc_attn") else "mlp_hyper_connection."
        low = int(meta.get("qwen4exp.hyper_connection.low_rank") or shape[0] - int(meta.get("qwen4exp.hyper_connection.count") or 4))
        return [(root + part + "input_mix_weight_down.weight", Rule((name,), (("rows", {"start": 0, "stop": low}),), (low, *shape[1:]), kind)),
                (root + part + "block_inject_weight.weight", Rule((name,), (("rows", {"start": low, "stop": shape[0]}),), (shape[0] - low, *shape[1:]),
                                                                  kind))]
    if rest == "ffn_gate_inp_shexp.weight":
        return [(root + "mlp.shared_expert_gate.weight", Rule((name,), (("unsqueeze", {"dim": 0}),), (1, *shape), kind))]
    if rest == "ple_conv1d.weight":
        return [(root + "ple.conv1d.weight", Rule((name,), (("unsqueeze", {"dim": 1}),), (shape[0], 1, *shape[1:]), kind))]
    if stem in QWEN4 and suffix:
        steps = (("shift", {"by": -1.0}),) if stem in QWEN4_NORMS and suffix == "weight" else ()
        return [(f"{root}{QWEN4[stem]}.{suffix}", Rule((name,), steps, shape, kind))]
    return None


def _linear_params(arch: str, tensors: dict[str, tuple[str, tuple[int, ...]]], meta: dict[str, Any]) -> dict[str, int]:
    """Gated DeltaNet head counts and widths: from the ssm metadata, else from the shapes (key heads 128 wide)."""
    def first(suffix: str) -> tuple[int, ...] | None:
        for n, (_k, s) in tensors.items():
            if n.endswith(suffix):
                return tuple(int(d) for d in s)
        return None

    a = first(".ssm_a")
    nv = int(meta.get(f"{arch}.ssm.time_step_rank") or (a[0] if a else 0))
    if not nv:
        return {}
    inner = meta.get(f"{arch}.ssm.inner_size")
    gate = first(".attn_gate.weight")
    dv = int(inner) // nv if inner else (gate[0] // nv if gate else 128)
    dk = int(meta.get(f"{arch}.ssm.state_size") or 128)
    nk = meta.get(f"{arch}.ssm.group_count")
    if not nk:
        conv = first(".ssm_conv1d.weight")
        nk = (conv[0] - nv * dv) // (2 * dk) if conv else nv
    return {"nv": nv, "nk": int(nk), "dv": dv, "dk": dk}


def _vheads(lin: dict[str, int], start: int, width: int) -> tuple[str, dict[str, Any]] | None:
    if not lin or lin["nk"] == lin["nv"]:
        return None
    return ("vrows", {"start": start, "groups": lin["nk"], "per": lin["nv"] // lin["nk"], "width": width})


def _linear_rules(root: str, base: str, suffix: str, name: str, kind: str, shape: tuple[int, ...],
                  lin: dict[str, int]) -> list[tuple[str, Rule]] | None:
    """Qwen3.5's Gated DeltaNet tensors (None: an ordinary decoder tensor)."""
    la = root + "linear_attn."
    if not lin:
        return None
    nk, nv, dk, dv = lin["nk"], lin["nv"], lin["dk"], lin["dv"]
    qk = 2 * nk * dk
    keep = lambda *steps: tuple(s for s in steps if s is not None)  # noqa: E731
    if base == "ssm_a":
        return [(la + "A_log", Rule((name,), keep(("a_log", {}), _vheads(lin, 0, 1)), shape, kind))]
    if base == "ssm_dt":
        return [(la + "dt_bias", Rule((name,), keep(_vheads(lin, 0, 1)), shape, kind))]
    if base == "ssm_conv1d":
        return [(la + "conv1d." + suffix, Rule((name,), keep(_vheads(lin, qk, dv), ("unsqueeze", {"dim": 1})),
                                              (shape[0], 1, *shape[1:]), kind))]
    if base == "attn_qkv":
        return [(la + "in_proj_qkv." + suffix, Rule((name,), keep(_vheads(lin, qk, dv)), shape, kind))]
    if base == "attn_gate" and suffix == "weight" and shape[0] == nv * dv:
        return [(la + "in_proj_z." + suffix, Rule((name,), keep(_vheads(lin, 0, dv)), shape, kind))]
    if base in ("ssm_beta", "ssm_alpha"):
        target = "in_proj_b" if base == "ssm_beta" else "in_proj_a"
        return [(la + f"{target}." + suffix, Rule((name,), keep(_vheads(lin, 0, 1)), shape, kind))]
    if base == "ssm_out":
        step = _vheads(lin, 0, dv)
        steps = (("vcols", step[1]),) if step else ()
        dtype = kind if not steps or _cols_keep_blocks(kind, dv) else "BF16"
        return [(la + "out_proj." + suffix, Rule((name,), steps, shape, dtype))]
    if base == "ssm_norm":
        return [(la + "norm." + suffix, Rule((name,), (), shape, kind))]
    if base == "attn_qkv_gate":  # [in_proj_qkv | in_proj_z], newer converters
        rows = qk + nv * dv
        return [(la + "in_proj_qkv." + suffix, Rule((name,), keep(("rows", {"start": 0, "stop": rows}), _vheads(lin, qk, dv)),
                                                    (rows, *shape[1:]), kind)),
                (la + "in_proj_z." + suffix, Rule((name,), keep(("rows", {"start": rows, "stop": shape[0]}), _vheads(lin, 0, dv)),
                                                  (shape[0] - rows, *shape[1:]), kind))]
    if base == "ssm_beta_alpha":  # [in_proj_b | in_proj_a]
        return [(la + "in_proj_b." + suffix, Rule((name,), keep(("rows", {"start": 0, "stop": nv}), _vheads(lin, 0, 1)),
                                                  (nv, *shape[1:]), kind)),
                (la + "in_proj_a." + suffix, Rule((name,), keep(("rows", {"start": nv, "stop": 2 * nv}), _vheads(lin, 0, 1)),
                                                  (nv, *shape[1:]), kind))]
    return None


def _vision_plan(tensors: dict[str, tuple[str, tuple[int, ...]]], meta: dict[str, Any]) -> Plan:
    names = set(tensors)
    if meta.get("clip.vision.projector_type") == "gemma4uv":
        return _gemma_vision_plan(tensors)
    kind = PROJECTORS.get(str(meta.get("clip.projector_type") or ""))
    if kind is None:
        if any(n.endswith(".attn_qkv.weight") for n in names):
            kind = "qwen3vl"
        elif any(n.endswith(".ffn_gate.weight") for n in names):
            kind = "qwen2.5vl"
        elif any(n.endswith(".attn_q.weight") for n in names):
            kind = "qwen2vl"
        else:
            raise GGUFMapError(f"vision projector {meta.get('clip.projector_type')!r} is not a Qwen VL tower Graft reads "
                               f"(known: {', '.join(PROJECTORS)})")
    plan = Plan("clip", params={"projector": kind})
    block, glob = VISION_BLOCK[kind], VISION_GLOBAL[kind]
    deep = sorted({int(m.group(1)) for n in names for m in [re.match(r"v\.deepstack\.(\d+)\.", n)] if m})
    shape = lambda n: tuple(int(d) for d in tensors[n][1])  # noqa: E731
    kind_of = lambda n: tensors[n][0]  # noqa: E731
    used: set[str] = set()
    for name in sorted(names):
        m = _BLOCK.fullmatch(name)
        if m and m.group(1) == "v":
            i, (base, _, suffix) = int(m.group(2)), m.group(3).partition(".")
            root = f"{VISION_PREFIX}blocks.{i}."
            if base in block:
                plan.rules[f"{root}{block[base]}.{suffix}"] = Rule((name,), (), shape(name), kind_of(name))
                used.add(name)
            elif base == "attn_q" and kind != "qwen3vl":
                parts = tuple(f"v.blk.{i}.attn_{p}.{suffix}" for p in "qkv")
                if all(p in names for p in parts):
                    rows = sum(shape(p)[0] for p in parts)
                    dtype = kind_of(parts[0]) if len({kind_of(p) for p in parts}) == 1 else "F32"
                    plan.rules[f"{root}attn.qkv.{suffix}"] = Rule(parts, (("cat", {}),), (rows, *shape(name)[1:]), dtype)
                    used.update(parts)
            continue
        dm = re.fullmatch(r"v\.deepstack\.(\d+)\.(\w+)\.(\w+)", name)
        if dm and dm.group(2) in DEEPSTACK:
            rank = deep.index(int(dm.group(1)))
            plan.rules[f"{VISION_PREFIX}deepstack_merger_list.{rank}.{DEEPSTACK[dm.group(2)]}.{dm.group(3)}"] = \
                Rule((name,), (), shape(name), kind_of(name))
            used.add(name)
            continue
        if name == "v.patch_embd.weight":
            second = name + ".1"
            if second not in names:
                raise GGUFMapError("v.patch_embd.weight without its second temporal kernel (v.patch_embd.weight.1)")
            c, cin, kh, kw = shape(name)
            plan.rules[f"{VISION_PREFIX}patch_embed.proj.weight"] = Rule((name, second), (("stack2", {}),), (c, cin, 2, kh, kw),
                                                                         kind_of(name))
            used.update((name, second))
            continue
        if name == "v.patch_embd.bias":
            plan.rules[f"{VISION_PREFIX}patch_embed.proj.bias"] = Rule((name,), (), shape(name), kind_of(name))
            used.add(name)
            continue
        stem, _, suffix = name.rpartition(".")
        if stem in glob:
            plan.rules[f"{VISION_PREFIX}{glob[stem]}.{suffix}"] = Rule((name,), (), shape(name), kind_of(name))
            used.add(name)
    plan.without_target = sorted(names - used)
    return plan


def _gemma_vision_plan(tensors: dict[str, tuple[str, tuple[int, ...]]]) -> Plan:
    """Gemma 4's picture part (`text.encoders.gemma.attach_vision`)."""
    plan = Plan("clip", params={"projector": "gemma4"})
    for name, (kind, shape) in tensors.items():
        base, _, suffix = name.rpartition(".")
        shape = tuple(int(d) for d in shape)
        if base == "v.position_embd":
            plan.rules[GEMMA_VISION_PREFIX + "pos_embedding"] = Rule((name,), (("swap", {}),), (shape[1], shape[0], *shape[2:]), kind)
        elif base in GEMMA_VISION:
            pixels = base == "v.patch_norm.1" or (base, suffix) == ("v.patch_embd", "weight")
            plan.rules[f"{GEMMA_VISION_PREFIX}{GEMMA_VISION[base]}.{suffix}"] = Rule((name,), (("pixels", {}),) if pixels else (), shape, kind)
        else:
            (plan.ignored if name.startswith("mm.a.") else plan.without_target).append(name)
    return plan


_lock = threading.Lock()
_plans: dict[tuple, Plan] = {}


def plan_for(path: str | Path, *, strict: bool = True) -> Plan:
    """The translation of a GGUF file (built once per path, size and mtime). `strict`: tensors no rule claims fail."""
    from graft_core.loading.gguf import read_gguf_header

    p = Path(path)
    st = p.stat()
    key = (str(p), st.st_size, st.st_mtime_ns)
    with _lock:
        plan = _plans.get(key)
    if plan is None:
        tensors, meta = read_gguf_header(p)
        if meta.get("general.architecture") == "qwen4exp":  # the arrays of its n-gram embedding and sparse attention
            from graft_core.loading.gguf import read_gguf_arrays

            meta.update(read_gguf_arrays(p, QWEN4_ARRAYS))
        plan = make_plan(tensors, meta)
        plan.params["meta"] = meta
        with _lock:
            _plans[key] = plan
    if strict and plan.without_target:
        raise GGUFMapError(f"{p.name}: {len(plan.without_target)} {plan.arch} tensors have no Hugging Face target "
                           f"{plan.without_target[:10]}")
    return plan


def report(path: str | Path) -> dict[str, Any]:
    """The strict report of a GGUF file: architecture, mapped / ignored / unmapped tensors, transforms used."""
    from collections import Counter

    plan = plan_for(path, strict=False)
    steps = Counter(op for r in plan.rules.values() for op, _ in r.steps)
    return {"arch": plan.arch, "mapped": len(plan.rules), "ignored": len(plan.ignored), "without_target": list(plan.without_target),
            "transforms": dict(steps), "types": dict(Counter(r.dtype for r in plan.rules.values())),
            "params": {k: v for k, v in plan.params.items() if k != "meta"}}


# --- the two drop-in readers ---------------------------------------------------------------------------------------


def read_header(path: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """`loading.state_dict.read_header`, with GGUF files in Hugging Face names (dtype: the GGML type, shape: logical)."""
    from graft_core.loading.state_dict import TensorInfo
    from graft_core.loading.state_dict import read_header as plain

    if not is_gguf(path):
        return plain(path)
    plan = plan_for(path)
    meta = dict(plan.params.get("meta") or {})
    meta["gguf.architecture"] = plan.arch
    return {k: TensorInfo(r.dtype, tuple(r.shape)) for k, r in plan.rules.items()}, meta


def read_quant_state(path: str | Path, *, prefixes: Iterable[str] | None = None, kernels: bool = False) -> dict[str, Any]:
    """`components.quant.read_quant_state`, with GGUF files translated (block tensors stay quantised). `kernels`: for a reader that
    puts the weights in kernel form (`components.quant.kernels`), so a column order blocks cannot hold is noted, not applied."""
    from graft_core.components.quant import read_quant_state as plain
    from graft_core.loading.gguf import open_gguf

    if not is_gguf(path):
        return plain(path, prefixes=prefixes)
    plan = plan_for(path)
    wanted = tuple(prefixes) if prefixes is not None else None
    rules = {k: r for k, r in plan.rules.items() if wanted is None or k.startswith(wanted)}
    sources = sorted({s for r in rules.values() for s in r.sources})
    raw = open_gguf(path, prefixes=sources) if sources else {}
    out = {}
    for name, rule in rules.items():
        out[name] = apply(rule, [raw[s] for s in rule.sources], kernels=kernels)
    return out


# --- transforms ----------------------------------------------------------------------------------------------------


def _quantized(t: Any) -> bool:
    return getattr(t, "quant_type", None) is not None


def _blocks(t: Any) -> torch.Tensor:
    return t.as_tensor() if hasattr(t, "as_tensor") else t.data


def _wrap(raw: torch.Tensor, like: Any) -> Any:
    from diffusers.quantizers.gguf.utils import GGUFParameter

    return GGUFParameter(raw, quant_type=like.quant_type)


def _dense(t: Any) -> torch.Tensor:
    from graft_core.loading.gguf import dequantize

    return dequantize(t, torch.bfloat16) if _quantized(t) else t


def _cols_keep_blocks(kind: str, width: int) -> bool:
    from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType

    try:
        block = GGML_QUANT_SIZES[GGMLQuantizationType[kind]][0]
    except KeyError:
        return False
    return width % block == 0


def vhead_index(n: int, start: int, groups: int, per: int, width: int) -> torch.Tensor:
    """Indexes that read grouped value heads (by key head) out of llama.cpp's tiled order, over `n` rows."""
    h = torch.arange(groups * per)
    tiled = (h % per) * groups + h // per
    heads = (tiled[:, None] * width + torch.arange(width)[None, :]).reshape(-1) + start
    return torch.cat([torch.arange(start), heads, torch.arange(start + heads.numel(), n)])


def _rows(t: Any, idx: torch.Tensor) -> Any:
    if _quantized(t):
        return _wrap(_blocks(t).index_select(0, idx), t)
    return t.index_select(0, idx)


def apply(rule: Rule, tensors: list[Any], *, kernels: bool = False) -> Any:
    """The Hugging Face tensor of `rule` from its GGUF sources. `kernels`: see `read_quant_state`."""
    t = tensors[0]
    for op, kw in rule.steps:
        if op == "shift":
            t = _dense(t).float() + kw["by"]
        elif op == "a_log":
            t = torch.log(-_dense(t).float())
        elif op == "swap":
            t = _dense(t).transpose(0, 1)
        elif op == "pixels":  # of a patch: [color, row, column] in the file, [row, column, color] in the model
            t = _dense(t)
            side = round((t.shape[-1] / 3) ** 0.5)
            t = t.unflatten(-1, (3, side, side)).movedim(-3, -1).flatten(-3)
        elif op == "unsqueeze":
            t = _dense(t).unsqueeze(kw["dim"])
        elif op == "rows":
            t = _rows(t, torch.arange(kw["start"], kw["stop"]))
        elif op == "vrows":
            n = t.shape[0] if not _quantized(t) else _blocks(t).shape[0]
            t = _rows(t, vhead_index(n, kw["start"], kw["groups"], kw["per"], kw["width"]))
        elif op == "vcols":
            cols = rule.shape[1]
            idx = vhead_index(cols, 0, kw["groups"], kw["per"], kw["width"])
            if _quantized(t) and _cols_keep_blocks(t.quant_type.name, kw["width"]):
                from gguf.constants import GGML_QUANT_SIZES

                block, size = GGML_QUANT_SIZES[t.quant_type]
                raw = _blocks(t)
                order = idx.view(-1, block)[:, 0] // block
                t = _wrap(raw.view(raw.shape[0], cols // block, size)[:, order].reshape(raw.shape[0], -1).contiguous(), t)
            elif kernels and _quantized(t) and kw["width"] % GROUP == 0:
                t = _wrap(_blocks(t), t)
                t.columns = idx.view(-1, GROUP)[:, 0] // GROUP
            else:
                t = _dense(t).index_select(1, idx)
        elif op == "unpermute":
            heads, rows = kw["heads"], rule.shape[0]
            idx = torch.arange(rows).reshape(heads, rows // heads // 2, 2).transpose(1, 2).reshape(-1)
            t = _rows(t, idx)
        elif op == "cat":
            dim = kw.get("dim", 0)
            if all(_quantized(x) for x in tensors) and len({x.quant_type for x in tensors}) == 1:
                t = _wrap(torch.cat([_blocks(x) for x in tensors], dim=dim), tensors[0])
            else:
                t = torch.cat([_dense(x).float() for x in tensors], dim=dim)
        elif op == "stack2":
            t = torch.stack([_dense(tensors[0]), _dense(tensors[1])], dim=2)
        else:
            raise ValueError(f"unknown GGUF transform {op!r}")
    return t


__all__ = ["GGUFMapError", "apply", "guess_arch", "is_gguf", "make_plan", "plan_for", "read_header", "read_quant_state", "report",
           "vhead_index"]
