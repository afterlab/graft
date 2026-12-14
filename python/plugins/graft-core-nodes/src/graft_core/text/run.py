"""The text runtime: render, tokenize, pad and position, run the decoder to the deepest tap, and shape the taps into
conditioning (`encode`). The contract is in `spec.Recipe` and docs/contracts/families.md ("Text encoders").

Taps are read with forward hooks on the embedding, the decoder layers and the final norm, and the forward stops
right after the deepest one (nothing past it runs). Prompts run as one batch only when batching cannot change a
result: the recipe allows it, every prompt pads to the same fixed length, and the model has no linear-attention
(Gated DeltaNet) layers; otherwise one at a time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from graft_core.text.load import TextEncoder
from graft_core.text.registry import resolve_tap
from graft_core.text.spec import Recipe, RenderedPrompt, TextOutput
from graft_core.text.tokenize import tokenizer


class _Stop(Exception):
    pass


@dataclass
class Tokens:
    ids: list[int]
    prefix: int  # tokens dropped from the front (drop_prefix)
    middle: int | None = None  # where padding="middle" inserts pads
    position_ids: Any = None  # explicit [3, L] positions from the recipe
    extras: dict = field(default_factory=dict)


def plain_text(prompt: str) -> str:
    """Prompt weight markup (`(word:1.2)`, `[word]`, `BREAK`) removed: decoder LLMs read plain text."""
    from graft_core.conditioning.prompt import parse_prompt

    return " ".join(" ".join(s.text.split()) for s in parse_prompt(prompt) if not s.is_break and s.text.strip())


def tokenize(module: TextEncoder, recipe: Recipe, prompt: str, images: Any = None, videos: Any = None) -> Tokens:
    tok = tokenizer(module.tokenizer_name)
    rendered: RenderedPrompt = recipe.render(plain_text(prompt), images, videos)
    ids = tok(rendered.text, add_special_tokens=False)["input_ids"]
    if recipe.max_length is not None:
        ids = ids[: recipe.max_length]
    if recipe.drop_prefix == "system":
        if "prefix" not in rendered.extras:
            raise ValueError(f"recipe {recipe.id}: drop_prefix='system' needs the rendered prompt's extras['prefix']")
        prefix = len(tok(rendered.extras["prefix"], add_special_tokens=False)["input_ids"])
    else:
        prefix = int(recipe.drop_prefix)
    middle = None
    if recipe.padding == "middle":
        if "middle" not in rendered.extras:
            raise ValueError(f"recipe {recipe.id}: padding='middle' needs the rendered prompt's extras['middle']")
        middle = len(tok(rendered.extras["middle"], add_special_tokens=False)["input_ids"])
    return Tokens(ids, prefix, middle, rendered.extras.get("position_ids"), dict(rendered.extras))


def _target(recipe: Recipe, n: int, longest: int) -> int:
    pad = recipe.padding
    if pad == "none":
        return n
    if pad.startswith("multiple_of:"):
        m = int(pad.split(":", 1)[1])
        return -(-n // m) * m
    if pad in ("right", "left", "middle"):
        return recipe.max_length if recipe.max_length is not None else longest
    raise ValueError(f"recipe {recipe.id}: unknown padding {pad!r}")


def _pad(recipe: Recipe, t: Tokens, length: int, pad_id: int) -> tuple[list[int], list[bool]]:
    n = len(t.ids)
    extra = max(0, length - n)
    if recipe.padding == "left":
        return [pad_id] * extra + t.ids, [False] * extra + [True] * n
    if recipe.padding == "middle":
        at = min(t.middle or 0, n)
        return t.ids[:at] + [pad_id] * extra + t.ids[at:], [True] * at + [False] * extra + [True] * (n - at)
    return t.ids + [pad_id] * extra, [True] * n + [False] * extra


def _positions(recipe: Recipe, mask: torch.Tensor, explicit: list[Any]) -> torch.Tensor | None:
    if recipe.positions == "default" and all(e is None for e in explicit):
        return None  # the model's own 0..L-1 (bit-identical to a plain forward)
    batch, length = mask.shape
    if recipe.positions == "cumulative_valid":
        text = (mask.long().cumsum(-1) - 1).clamp(min=0)
    elif recipe.positions == "pad_is_1":
        text = torch.where(mask, torch.arange(length).expand(batch, -1), torch.ones_like(mask, dtype=torch.long))
    elif recipe.positions == "default":
        text = torch.arange(length).expand(batch, -1).clone()
    else:
        raise ValueError(f"recipe {recipe.id}: unknown positions {recipe.positions!r}")
    if all(e is None for e in explicit):
        return text
    # 3-axis mRoPE: [text, t, h, w]; rows without explicit positions use the text positions on every axis.
    axes = torch.stack([torch.as_tensor(e, dtype=torch.long) if e is not None else text[i].expand(3, -1)
                        for i, e in enumerate(explicit)], dim=1)
    return torch.cat([text[None], axes], dim=0)


def _taps(module: TextEncoder, recipe: Recipe) -> list[tuple[int, str, int]]:
    """(hidden-state index, where, layer) per tap: where = embed | layer | norm."""
    layers = module.info.layers
    out = []
    for index in recipe.taps.layers:
        k = resolve_tap(index, layers)
        if k == 0:
            out.append((k, "embed", -1))
        elif k == layers and not (recipe.taps.prenorm_last and k == max(resolve_tap(i, layers) for i in recipe.taps.layers)):
            out.append((k, "norm", layers - 1))
        else:
            out.append((k, "layer", k - 1))
        if out[-1][2] >= module.built:
            raise ValueError(f"recipe {recipe.id} taps hidden state {k}, but the encoder was built with {module.built} of {layers} layers")
    if not out:
        raise ValueError(f"recipe {recipe.id} names no tap")
    return out


@torch.inference_mode()
def forward_taps(module: TextEncoder, ids: torch.Tensor, mask: torch.Tensor | None, positions: torch.Tensor | None,
                 taps: list[tuple[int, str, int]]) -> list[torch.Tensor]:
    """The tapped hidden states of one forward (compute dtype, on the module's device)."""
    model = module.model
    got: dict[tuple[str, int], torch.Tensor] = {}
    deepest = max(taps, key=lambda t: (t[2], t[1] == "norm"))
    handles = []

    def hook(where: str, layer: int, last: bool):
        def fn(_mod, _inp, output):
            got[(where, layer)] = output[0] if isinstance(output, (tuple, list)) else output
            if last:
                raise _Stop

        return fn

    try:
        for _k, where, layer in {(t[1], t[2]): t for t in taps}.values():
            target = model.embed_tokens if where == "embed" else model.norm if where == "norm" else model.layers[layer]
            last = (where, layer) == (deepest[1], deepest[2])
            handles.append(target.register_forward_hook(hook(where, layer, last)))
        device = model.embed_tokens.weight.device
        kwargs: dict[str, Any] = {"input_ids": ids.to(device), "use_cache": False}
        if mask is not None:
            kwargs["attention_mask"] = mask.to(device=device, dtype=torch.long)
        if positions is not None:
            kwargs["position_ids"] = positions.to(device)
        try:
            model(**kwargs)
        except _Stop:
            pass
    finally:
        for h in handles:
            h.remove()
    return [got[(where, layer)] for _k, where, layer in taps]


def _combine(recipe: Recipe, states: list[torch.Tensor]) -> torch.Tensor:
    combine = recipe.taps.combine
    if combine == "single":
        if len(states) != 1:
            raise ValueError(f"recipe {recipe.id}: combine 'single' with {len(states)} taps")
        return states[0]
    if combine == "stack":
        return torch.stack(states, dim=1)
    if combine == "concat":
        return torch.cat(states, dim=-1)
    raise ValueError(f"recipe {recipe.id}: unknown combine {combine!r}")


def _batches(module: TextEncoder, recipe: Recipe, lengths: list[int]) -> list[list[int]]:
    fixed = recipe.padding != "none" and len(set(lengths)) == 1
    if recipe.batch_policy == "batched" and fixed and not module.info.hybrid:
        return [list(range(len(lengths)))]
    return [[i] for i in range(len(lengths))]


def encode(module: TextEncoder, recipe: Recipe, prompts: list[str], images: list[Any] | None = None) -> TextOutput:
    """Encode `prompts` with `recipe` (`images`: one entry per prompt, passed to the recipe's render)."""
    if isinstance(prompts, str):
        prompts = [prompts]
    tok = tokenizer(module.tokenizer_name)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    toks = [tokenize(module, recipe, p, None if images is None else images[i]) for i, p in enumerate(prompts)]
    longest = max(len(t.ids) for t in toks)
    lengths = [_target(recipe, len(t.ids), longest) for t in toks]
    taps = _taps(module, recipe)
    rows: list[tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]] = [None] * len(toks)  # type: ignore[list-item]
    for group in _batches(module, recipe, lengths):
        width = max(lengths[i] for i in group)
        padded = [_pad(recipe, toks[i], width, pad_id) for i in group]
        ids = torch.tensor([p[0] for p in padded], dtype=torch.long)
        mask = torch.tensor([p[1] for p in padded], dtype=torch.bool)
        positions = _positions(recipe, mask, [toks[i].position_ids for i in group])
        states = forward_taps(module, ids, None if bool(mask.all()) else mask, positions, taps)
        for j, i in enumerate(group):
            rows[i] = (_combine(recipe, [s[j:j + 1] for s in states])[0].cpu(), mask[j], [s[j].cpu() for s in states])
    return _post(recipe, toks, rows)


def _post(recipe: Recipe, toks: list[Tokens], rows: list[tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]]) -> TextOutput:
    seq = 1 if recipe.taps.combine == "stack" else 0  # sequence dim of one row
    kept = [mask & (mask.long().cumsum(-1) > t.prefix) for t, (_e, mask, _s) in zip(toks, rows)]
    extras: dict[str, Any] = {"lengths": [int(k.sum()) for k in kept], "prefix_tokens": [t.prefix for t in toks]}
    if "ids" in recipe.outputs:
        extras["ids"] = [t.ids for t in toks]
    if "taps" in recipe.outputs:
        extras["taps"] = [r[2] for r in rows]
    post = recipe.post
    if post == "masked_list":
        embeds = [e.index_select(seq, keep.nonzero().flatten()) for (e, _m, _s), keep in zip(rows, kept)]
        return TextOutput(embeds=embeds, mask=None, extras=extras)
    if post == "trim_zero_pad":
        parts = [e.index_select(seq, keep.nonzero().flatten()) for (e, _m, _s), keep in zip(rows, kept)]
        width = max(p.shape[seq] for p in parts)
        out = torch.zeros((len(parts), *_with(parts[0].shape, seq, width)), dtype=parts[0].dtype)
        mask = torch.zeros((len(parts), width), dtype=torch.bool)
        for i, p in enumerate(parts):
            out[i].narrow(seq, 0, p.shape[seq]).copy_(p)
            mask[i, : p.shape[seq]] = True
        return TextOutput(embeds=out, mask=mask, extras=extras)
    if post in ("keep_pads", "times_mask"):
        if recipe.padding == "left" and any(t.prefix for t in toks):
            raise ValueError(f"recipe {recipe.id}: drop_prefix with left padding needs post masked_list or trim_zero_pad")
        width = max(r[0].shape[seq] for r in rows)
        if any(r[0].shape[seq] != width for r in rows):
            raise ValueError(f"recipe {recipe.id}: post {post} needs one length for every prompt (fixed padding)")
        cut = min(t.prefix for t in toks)
        if any(t.prefix != cut for t in toks):
            raise ValueError(f"recipe {recipe.id}: post {post} needs the same drop_prefix for every prompt")
        embeds = torch.stack([r[0].narrow(seq, cut, width - cut) for r in rows])
        mask = torch.stack([k[cut:] for k in kept])
        if post == "times_mask":
            shape = [mask.shape[0]] + [1] * (embeds.dim() - 1)
            shape[1 + seq] = mask.shape[1]
            embeds = embeds * mask.view(shape).to(embeds.dtype)
        return TextOutput(embeds=embeds, mask=mask, extras=extras)
    raise ValueError(f"recipe {recipe.id}: unknown post {post!r}")


def _with(shape: torch.Size, dim: int, size: int) -> tuple[int, ...]:
    out = list(shape)
    out[dim] = size
    return tuple(out)
