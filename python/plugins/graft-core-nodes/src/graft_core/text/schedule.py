"""Prompt scheduling and alternation through the sampler (G29): `[from:to:when]`, `[to:when]`, `[from::when]` and `[a|b]`
in the prompt of an encode node (syntax: `conditioning.prompt.parse_schedule`).

`schedulable(*inputs)` wraps an encode node function: a prompt without schedule syntax runs the node once, unchanged. With
it the node runs once per different plain prompt (`prompt_choices`, the encoder cache keeps repeats cheap); the entry of
the first step's prompt is the output, and every entry carries the others under `KEY` (JSON: the inputs' scheduled texts,
the variants' prompts, the base token shape and its tensor extras; tensors `KEY.<n>.cross_attn`, `KEY.<n>.pooled`, `KEY.<n>.x.<extra>`, so the
worker's conditioning bundles carry them).

At sampling an extension for `KEY` (`sampling.extensions.register_extension`) wraps the network call (`model_call`): the step of
the call is the last schedule sigma at or above the call's sigma (multi-evaluation samplers keep their step), the prompt of
that step picks the variant (a call exactly at a schedule sigma starts that step, so heun's corrector at the end of a step
already uses the next step's prompt), and the row is replaced by the variant's tokens and pooled output with the row's own extras
(the variant's tensor extras, such as an attention mask, replace the row's). Rows whose variant shapes differ from the
others' in a call are run in separate calls. Steps count the run's own schedule (a split SamplerAdvanced run counts from
its start step). An entry whose tokens were changed after the encode (Concat conditioning) keeps its base prompt.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Callable
from typing import Any

import graft as g
import torch

from graft_core.conditioning.prompt import is_scheduled, parse_schedule, prompt_at, prompt_choices
from graft_core.sampling import extensions
from graft_core.sampling.ext.schedule import step_of
from graft_core.sampling.state import main_of

KEY = "prompt_schedule"


def _tensor_extras(entry: Any) -> dict[str, torch.Tensor]:
    return {k: v for k, v in (entry.extras or {}).items() if torch.is_tensor(v) and not k.startswith(KEY + ".")}


def _pack(base: Any, variants: list[Any], texts: dict[str, str], prompts: list[dict[str, str]]) -> Any:
    """`base` with the schedule extras (module docstring)."""
    extras = dict(base.extras or {})
    extras[KEY] = {"texts": texts, "variants": prompts, "shape": list(base.cross_attn.shape[1:]), "extras": sorted(_tensor_extras(base))}
    for n, v in enumerate(variants):
        if n == 0:
            continue
        extras[f"{KEY}.{n}.cross_attn"] = v.cross_attn
        if v.pooled is not None:
            extras[f"{KEY}.{n}.pooled"] = v.pooled
        for k, t in _tensor_extras(v).items():
            extras[f"{KEY}.{n}.x.{k}"] = t
    return g.CondEntry(cross_attn=base.cross_attn, pooled=base.pooled, extras=extras)


def _unescaped(text: str) -> str:
    return re.sub(r"\\([\[\]|:])", r"\1", text)


def schedulable(*inputs: str, switches: bool = True, literal: bool = False) -> Callable:
    """Decorator for an encode node whose string inputs `inputs` (default "text") take schedule syntax. `switches=False`: the
    family's sampler cannot change prompts (the joint audio-video one), so the node runs once with the text as it is and says so.
    `literal`: the encoder reads the text as written, so the node takes the backslashes out of `\\[`, `\\]`, `\\|` and `\\:` where they
    keep a text from being a schedule."""
    names = inputs or ("text",)

    def wrap(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def node(ctx: g.Context, **kw: Any) -> dict:
            parsed = {n: parse_schedule(str(kw.get(n) or "")) for n in names}
            scheduled = {n: p for n, p in parsed.items() if is_scheduled(p)}
            if literal:  # an escaped schedule is plain text: the encoder gets it without the backslashes
                kw = {**kw, **{n: _unescaped(kw[n]) for n in names if n not in scheduled and kw.get(n)
                               and is_scheduled(parse_schedule(_unescaped(kw[n])))}}
            if scheduled and not switches:
                ctx.log.warning("this model cannot change its prompt during sampling, so the schedule in the prompt ([from:to:when] or [a|b]) "
                                "does nothing: the model reads it as words. Write one prompt for the whole clip")
            if not scheduled or not switches:
                return fn(ctx, **kw)
            try:
                combos: list[dict[str, str]] = [{}]
                for n, p in scheduled.items():
                    combos = [{**c, n: t} for c in combos for t in prompt_choices(p)]
                    if len(combos) > 64:
                        raise ValueError("the prompt schedules have more than 64 different prompt combinations")
            except ValueError as exc:
                raise g.UserError(str(exc)) from None
            outs = [fn(ctx, **{**kw, **({n: _unescaped(t) for n, t in c.items()} if literal else c)}) for c in combos]
            ctx.log.info("prompt schedule: %d prompt variant(s) encoded", len(combos))
            result = dict(outs[0])
            texts = {n: str(kw.get(n) or "") for n in scheduled}
            for port, value in outs[0].items():
                if not isinstance(value, g.ConditioningValue):
                    continue
                entries = []
                for i, base in enumerate(value.entries):
                    variants = [o[port].entries[i] for o in outs]
                    entries.append(_pack(base, variants, texts, combos))
                result[port] = g.ConditioningValue(arch=value.arch, entries=entries)
            return result

        return node

    return wrap


class PromptSchedule:
    """The sampler extension for `KEY` (module docstring)."""

    def __init__(self, info: Any, rows: list[Any]):
        self.info = info
        self.device = info.device
        self.parsed: dict[str, tuple] = {}
        self.cache: dict[tuple[int, int], tuple[dict, Any]] = {}  # with the extras it was made from, so that their id stays theirs
        self.moved: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}
        self.sigmas: list[float] | None = None
        self.logged = False

    def _tree(self, text: str) -> tuple:
        if text not in self.parsed:
            self.parsed[text] = parse_schedule(text)
        return self.parsed[text]

    def step_of(self, sigma: torch.Tensor) -> tuple[int, int]:
        if self.sigmas is None:
            self.sigmas = [float(s) for s in self.info.sigmas.detach().cpu()]
        return step_of(self.sigmas, float(main_of(sigma)))

    def index(self, spec: dict, step: int, steps: int) -> int:
        want = {n: prompt_at(self._tree(t), step, steps) for n, t in spec["texts"].items()}
        for n, v in enumerate(spec["variants"]):
            if all(v.get(k) == w for k, w in want.items()):
                return n
        return 0

    def _to(self, t: torch.Tensor, device: Any, dtype: torch.dtype) -> torch.Tensor:
        """`t` on `device`, moved once per run (some guiders make new extras of the same tensors at every step)."""
        key = (id(t), str(device), dtype)
        if key not in self.moved:
            self.moved[key] = (t, t.to(device, dtype))
        return self.moved[key][1]

    def variant(self, row: Any, step: int, steps: int) -> Any:
        spec = (row.extras or {}).get(KEY)
        if not isinstance(spec, dict) or list(row.cross_attn.shape[1:]) != list(spec.get("shape") or []):
            return row
        n = self.index(spec, step, steps)
        if n == 0:
            return row
        key = (id(row.extras), n)
        if key not in self.cache:
            x, pre = row.extras, f"{KEY}.{n}."
            gone = {k for k in spec.get("extras") or [] if f"{pre}x.{k}" not in x}  # what only the first prompt has (a glyph)
            extras = {k: v for k, v in x.items() if not k.startswith(KEY) and k not in gone}
            for k, v in x.items():
                if k.startswith(pre + "x."):  # where the row keeps its own copy (SDXL time_ids stay on the CPU), else the card
                    name = k[len(pre) + 2:]
                    own = x.get(name)
                    extras[name] = self._to(v, own.device, own.dtype) if torch.is_tensor(own) else self._to(v, self.device, v.dtype)
            pooled = x.get(pre + "pooled", row.pooled)
            tokens = x[pre + "cross_attn"]
            self.cache[key] = (x, g.CondEntry(cross_attn=self._to(tokens, self.device, tokens.dtype),
                                              pooled=None if pooled is None else pooled.to(self.device), extras=extras))
        return self.cache[key][1]

    def _log(self, rows: list[Any], steps: int) -> None:
        self.logged = True
        for row in rows:
            spec = (row.extras or {}).get(KEY)
            if isinstance(spec, dict):
                plan = [self.index(spec, k, steps) for k in range(1, steps + 1)]
                changes = [f"step {k + 1}: {plan[k]}" for k in range(steps) if k == 0 or plan[k] != plan[k - 1]]
                self.info.ctx.log.info("prompt schedule over %d steps (variant of each switch): %s", steps,
                                       ", ".join(changes[:16]) + (" ..." if len(changes) > 16 else ""))

    def model_call(self, call: Callable, x_in: torch.Tensor, t: torch.Tensor, sigma: torch.Tensor, rows: list[Any],
                   extra: Any) -> torch.Tensor:
        step, steps = self.step_of(sigma)
        if not self.logged:
            self._log(rows, steps)
        new = [self.variant(r, step, steps) for r in rows]
        if all(a is b for a, b in zip(new, rows)):
            return call(x_in, t, sigma, rows, extra)
        groups: dict[tuple, list[int]] = {}
        for i, r in enumerate(new):
            pooled = None if r.pooled is None else tuple(r.pooled.shape[1:])
            groups.setdefault((tuple(r.cross_attn.shape[1:]), pooled, "attention_mask" in r.extras), []).append(i)
        if len(groups) == 1:
            return call(x_in, t, sigma, new, extra)
        xs = x_in.chunk(len(rows))
        per_row_t = t.ndim > 0 and t.shape[0] == x_in.shape[0]
        ts = t.chunk(len(rows)) if per_row_t else None
        out: list[torch.Tensor | None] = [None] * len(rows)
        for idx in groups.values():
            tk = torch.cat([ts[i] for i in idx]) if ts is not None else t
            preds = call(torch.cat([xs[i] for i in idx]), tk, sigma, [new[i] for i in idx], extra)
            for i, p in zip(idx, preds.chunk(len(idx))):
                out[i] = p
        return torch.cat(out)  # type: ignore[arg-type]


extensions.register_extension(KEY, lambda info, rows: PromptSchedule(info, rows), title="Prompt schedule")
