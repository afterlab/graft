"""Match a LoRA file's adapters to live modules, with a full report (unmatched keys fail loudly).

`plan_file` turns every adapter group into `Planned` placements: the live module(s) it changes and, for a fused
source (a reference `qkv` feeding `to_q`/`to_k`/`to_v`), the adapter rows each one takes. Anything that does
not fit (no module of that name, a shape that disagrees, an adapter kind we do not implement, a key of no
known scheme) is listed in the `MappingReport`; a report that is not `ok` is never applied. Adapters for names the
family declares absent (`ComponentIndex.absent`: a module this variant does not have, a parameter LoRA cannot
reach) are skipped and listed under `ignored` with the reason; they do not make the report fail.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

import torch

from graft_core.loras.adapters import Adapter
from graft_core.loras.keys import Group, classify, file_format, file_style, group_keys
from graft_core.loras.targets import Target, TargetIndex

KINDS = ("lora", "locon_tucker", "loha", "lokr", "diff", "bias", "oft", "boft", "glora")


@dataclass(frozen=True)
class Placement:
    target: Target
    rows: torch.Tensor | None  # adapter output rows this target takes (None: all, in order)


@dataclass
class Planned:
    name: str
    adapter: Adapter
    placements: list[Placement]


@dataclass
class MappingReport:
    format: str = "?"
    style: str = "default"
    adapters: int = 0
    matched: Counter = field(default_factory=Counter)  # component -> adapters
    kinds: Counter = field(default_factory=Counter)
    dora: int = 0
    conv_adapters: int = 0  # LoCon / LoHa / LoKr with a kxk kernel (k > 1)
    skipped: Counter = field(default_factory=Counter)  # namespace -> adapters not asked for (no clip input)
    unmatched: list[str] = field(default_factory=list)
    unsupported: list[tuple[str, str]] = field(default_factory=list)
    shape_errors: list[str] = field(default_factory=list)
    stray_keys: list[str] = field(default_factory=list)
    ignored: list[tuple[str, str]] = field(default_factory=list)  # (adapter, why): names the family declares absent, skipped

    @property
    def ok(self) -> bool:
        return not (self.unmatched or self.unsupported or self.shape_errors or self.stray_keys)

    def summary(self) -> str:
        matched = ", ".join(f"{k} {v}" for k, v in sorted(self.matched.items())) or "none"
        kinds = ", ".join(f"{k} {v}" for k, v in sorted(self.kinds.items()))
        text = (f"{self.format}: {self.adapters} adapters ({kinds}{f', dora {self.dora}' if self.dora else ''}); matched {matched}; "
                f"unmatched {len(self.unmatched)}, unsupported {len(self.unsupported)}, shape errors {len(self.shape_errors)}, "
                f"stray keys {len(self.stray_keys)}")
        if self.skipped:
            text += "; for the other input: " + ", ".join(f"{k} {v}" for k, v in sorted(self.skipped.items()))
        if self.ignored:
            why = Counter(w for _n, w in self.ignored)
            text += "; not applied: " + ", ".join(f"{n} ({w})" for w, n in sorted(why.items()))
        return text

    def problems(self, limit: int = 12) -> list[str]:
        lines = [f"unmatched {n}" for n in self.unmatched] + [f"unsupported {n} ({k})" for n, k in self.unsupported]
        lines += [f"shape {s}" for s in self.shape_errors] + [f"stray {k}" for k in self.stray_keys]
        return lines[:limit] + ([f"... {len(lines) - limit} more"] if len(lines) > limit else [])


def plan_file(tensors: Mapping[str, torch.Tensor], metadata: Mapping[str, object], index: TargetIndex,
              namespaces: Iterable[str]) -> tuple[list[Planned], MappingReport]:
    """Plan every adapter of a file whose namespace is in `namespaces` (`model`, `te1`, `te2`).

    `tensors` may be meta tensors (shapes only): planning reads no values.
    """
    wanted = set(namespaces)
    groups, strays = group_keys(tensors)
    style = file_style(tensors)
    report = MappingReport(format=file_format(groups, metadata), style=style, adapters=len(groups), stray_keys=sorted(strays))
    planned: list[Planned] = []
    for name, group in sorted(groups.items()):
        kind = classify(group.keys)
        if kind == "oft" and tensors[group.keys["oft_blocks"]].dim() == 4:
            kind = "boft"
        if kind not in KINDS:
            report.unsupported.append((name, kind))
            continue
        if group.namespace not in wanted:
            report.skipped[group.namespace] += 1
            continue
        adapter = Adapter(kind, {s: tensors[k] for s, k in group.keys.items()})
        placements = _place(group, adapter, index, report, style)
        if placements is None:
            continue
        report.kinds[kind] += 1
        report.dora += adapter.dora is not None
        shape = adapter.delta_shape
        report.conv_adapters += len(shape) == 4 and tuple(shape[2:]) != (1, 1)
        report.matched[placements[0].target.component] += 1
        planned.append(Planned(name, adapter, placements))
    return planned, report


def _place(group: Group, adapter: Adapter, index: TargetIndex, report: MappingReport, style: str = "default") -> list[Placement] | None:
    source = index.resolve(group.namespace, group.path, style)
    if source is None:
        why = index.absent(group.namespace, group.path)
        if why is not None:
            report.ignored.append((group.name, why))
        else:
            report.unmatched.append(group.name)
        return None
    shape = adapter.delta_shape
    out, cols = shape[0], math.prod(shape[1:])
    if adapter.weight_dependent:
        return _place_weight_dependent(group, adapter, source, report)
    if out > source.rows:
        report.shape_errors.append(f"{group.name}: delta {shape} has more rows than the module ({source.rows})")
        return None
    placements = []
    for target in source.targets:
        if adapter.kind != "bias" and cols != math.prod(target.shape[1:]):
            report.shape_errors.append(f"{group.name}: delta {shape} vs weight {target.shape} of {target.module}")
            return None
        if target.into is not None:
            if out != target.into[1]:
                report.shape_errors.append(f"{group.name}: delta {shape} vs rows {target.into} of {target.module} {target.shape}")
                return None
            if adapter.dora is not None:
                report.unsupported.append((group.name, "dora on a split source of a fused module"))
                return None
            placements.append(Placement(target, None))
            continue
        if target.runs is None:
            if out != target.shape[0]:
                report.shape_errors.append(f"{group.name}: delta {shape} vs weight {target.shape} of {target.module}")
                return None
            placements.append(Placement(target, None))
            continue
        ends = [src + n for _, src, n in target.runs]
        if all(e <= out for e in ends):
            placements.append(Placement(target, target.source_rows()))
        elif any(src < out for _, src, _ in target.runs):
            report.shape_errors.append(f"{group.name}: {out} rows cover {target.module} only in part")
            return None
    if not placements:
        report.shape_errors.append(f"{group.name}: no module takes rows 0..{out}")
        return None
    if adapter.dora is not None and adapter.dora.numel() != out and len(placements) > 1:
        report.unsupported.append((group.name, "dora with an input-axis magnitude on a fused module"))
        return None
    return placements


def _place_weight_dependent(group: Group, adapter: Adapter, source, report: MappingReport) -> list[Placement] | None:
    """OFT / BOFT / GLoRA act on one whole live weight: the source must be that module itself (no fused or split rows)."""
    if len(source.targets) != 1 or source.targets[0].runs is not None or source.targets[0].into is not None:
        report.unsupported.append((group.name, f"{adapter.kind} on a fused or split module"))
        return None
    target = source.targets[0]
    out = adapter.delta_shape[0]
    if out != target.shape[0]:
        report.shape_errors.append(f"{group.name}: {adapter.kind} covers {out} rows, {target.module} has {target.shape[0]}")
        return None
    if adapter.kind == "glora":
        a1 = adapter.tensors["a1.weight"].flatten(1)
        a2 = adapter.tensors["a2.weight"].flatten(1)
        cols = math.prod(target.shape[1:])
        b_cols = math.prod(adapter.delta_shape[1:])
        if b_cols != cols or {a1.shape[0], a1.shape[1], a2.shape[0], a2.shape[1]} - {a1.shape[0], a1.shape[1]}:
            report.shape_errors.append(f"{group.name}: glora {tuple(a1.shape)} / {tuple(a2.shape)} / b {adapter.delta_shape} vs {target.shape}")
            return None
        if len(target.shape) > 2 and target.shape[1] not in a1.shape:
            report.shape_errors.append(f"{group.name}: glora input pair does not match {target.shape}")
            return None
    return [Placement(target, None)]
