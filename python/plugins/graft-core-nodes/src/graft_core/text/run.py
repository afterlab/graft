"""The text runtime: render, tokenize, pad and position, run the decoder to the deepest tap, and shape the taps into
conditioning (`encode`). The contract is in `spec.Recipe` and docs/contracts/families.md ("Text encoders").

Taps are read with forward hooks on the embedding, the decoder layers and the final norm, and the forward stops
right after the deepest one (nothing past it runs). Prompts run as one batch only when batching cannot change a
result: the recipe allows it, every prompt pads to the same fixed length, and the model has no linear-attention
(Gated DeltaNet) layers; otherwise one at a time.

Pictures and videos (VL encoders): the rendered prompt holds one `<|image_pad|>` / `<|video_pad|>` placeholder per
picture or video (`vision.processing.IMAGE` / `VIDEO`); the release's processor expands them and gives the pixel
tensors, and the forward runs through the release's multimodal model class (features placed at the pad tokens,
deepstack, 3-axis rotary positions computed by transformers from the token types and the attention mask; a recipe's
`positions` is not applied then, explicit `position_ids` still are). The tower is attached on the first picture.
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
    types: list[int] | None = None  # modality token types (0 text, 1 image pad, 2 video pad) when pictures are present
    vision: dict | None = None  # the processor's pixel tensors (vision.processing.VISION_KEYS)


def _as_list(items: Any) -> list[Any]:
    if items is None:
        return []
    return list(items) if isinstance(items, (list, tuple)) else [items]


def plain_text(prompt: str) -> str:
    """Prompt weight markup (`(word:1.2)`, `[word]`, `BREAK`) removed: decoder LLMs read plain text."""
    from graft_core.conditioning.prompt import parse_prompt

    return " ".join(" ".join(s.text.split()) for s in parse_prompt(prompt) if not s.is_break and s.text.strip())


def tokenize(module: TextEncoder, recipe: Recipe, prompt: str, images: Any = None, videos: Any = None) -> Tokens:
    tok = tokenizer(module.tokenizer_name)
    images, videos = _as_list(images), _as_list(videos)
    rendered: RenderedPrompt = recipe.render(plain_text(prompt), images or None, videos or None)
    pics, clips = list(rendered.images), list(rendered.videos)
    types = vision = None
    if pics or clips:
        ids, types, vision = _expand(module, rendered, rendered.text, pics, clips)
    else:
        ids = tok(rendered.text, add_special_tokens=False)["input_ids"]
    if recipe.max_length is not None and len(ids) > recipe.max_length:
        if types is not None and any(types[recipe.max_length:]):
            raise ValueError(f"recipe {recipe.id}: max_length {recipe.max_length} would cut picture tokens ({len(ids)} tokens)")
        ids = ids[: recipe.max_length]
        types = None if types is None else types[: recipe.max_length]

    def count(text: str) -> int:
        if pics or clips:
            from graft_core.text.vision.processing import IMAGE_PAD, VIDEO_PAD

            k, kv = text.count(IMAGE_PAD), text.count(VIDEO_PAD)
            if k or kv:
                return len(_expand(module, rendered, text, pics[:k], clips[:kv])[0])
        return len(tok(text, add_special_tokens=False)["input_ids"])

    if recipe.drop_prefix == "system":
        if "prefix" not in rendered.extras:
            raise ValueError(f"recipe {recipe.id}: drop_prefix='system' needs the rendered prompt's extras['prefix']")
        prefix = count(rendered.extras["prefix"])
    else:
        prefix = int(recipe.drop_prefix)
    middle = None
    if recipe.padding == "middle":
        if "middle" not in rendered.extras:
            raise ValueError(f"recipe {recipe.id}: padding='middle' needs the rendered prompt's extras['middle']")
        middle = count(rendered.extras["middle"])
    return Tokens(ids, prefix, middle, rendered.extras.get("position_ids"), dict(rendered.extras), types, vision)


def _expand(module: TextEncoder, rendered: RenderedPrompt, text: str, pics: list[Any], clips: list[Any]) -> tuple[list[int], list[int], dict]:
    from graft_core.text.vision.processing import expand, has_vision

    if not has_vision(module.info.family):
        raise ValueError(f"{module.info.subtype} is a text-only encoder; pictures need a VL encoder (Qwen2.5-VL, Qwen3-VL, Qwen3.5)")
    return expand(module.info.family, text, pics, clips, fps=rendered.extras.get("fps"), overrides=rendered.extras.get("processor"))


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


def _pad(recipe: Recipe, t: Tokens, length: int, pad_id: int) -> tuple[list[int], list[bool], list[int]]:
    """Padded ids, the attention mask and the padded modality token types (pads are text)."""
    n = len(t.ids)
    extra = max(0, length - n)
    types = t.types if t.types is not None else [0] * n
    if recipe.padding == "left":
        return [pad_id] * extra + t.ids, [False] * extra + [True] * n, [0] * extra + types
    if recipe.padding == "middle":
        at = min(t.middle or 0, n)
        return (t.ids[:at] + [pad_id] * extra + t.ids[at:], [True] * at + [False] * extra + [True] * (n - at),
                types[:at] + [0] * extra + types[at:])
    return t.ids + [pad_id] * extra, [True] * n + [False] * extra, types + [0] * extra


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
                 taps: list[tuple[int, str, int]], *, vision: dict | None = None, types: torch.Tensor | None = None) -> list[torch.Tensor]:
    """The tapped hidden states of one forward (compute dtype, on the module's device). `vision`: the processor's
    pixel tensors for the pad tokens of `ids` (`types`: their modality token types); the forward then runs through
    the multimodal model (the embedding tap is the decoder input, pictures placed)."""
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

    def pre_hook(last: bool):
        def fn(_mod, args, kwargs):
            got[("embed", -1)] = args[0] if args else kwargs["hidden_states"]
            if last:
                raise _Stop

        return fn

    try:
        for _k, where, layer in {(t[1], t[2]): t for t in taps}.values():
            last = (where, layer) == (deepest[1], deepest[2])
            if where == "embed" and vision:
                handles.append(model.layers[0].register_forward_pre_hook(pre_hook(last), with_kwargs=True))
                continue
            target = model.embed_tokens if where == "embed" else model.norm if where == "norm" else model.layers[layer]
            handles.append(target.register_forward_hook(hook(where, layer, last)))
        # the layers' device: a host-RAM quantised embedding table stays on the CPU and returns rows on the ids' device
        device = next((p.device for p in model.layers.parameters()), model.embed_tokens.weight.device)
        kwargs: dict[str, Any] = {"input_ids": ids.to(device)}
        if mask is not None:
            kwargs["attention_mask"] = mask.to(device=device, dtype=torch.long)
        if positions is not None:
            kwargs["position_ids"] = positions.to(device)
        if vision:
            module.ensure_vision()
            if "attention_mask" not in kwargs:
                kwargs["attention_mask"] = torch.ones_like(kwargs["input_ids"])
            kwargs["mm_token_type_ids"] = (types if types is not None else torch.zeros_like(ids)).to(device)
            kwargs.update({k: v.to(device) for k, v in vision.items()})
            target_call = module.vl
        else:
            kwargs["use_cache"] = False
            target_call = model
        try:
            target_call(**kwargs)
        except _Stop:
            pass
    finally:
        for h in handles:
            h.remove()
    return [got[(where, layer)] for _k, where, layer in taps]


def encode_ids(module: TextEncoder, ids: list[int], taps: Any, *, vision: dict | None = None, types: list[int] | None = None) -> TextOutput:
    """Run an already tokenized sequence (one prompt; pad tokens already expanded, e.g. MiniMax-H3's presentation) and
    return its taps combined as `taps.combine` says (`embeds` `[L, D]`, every tap in `extras["taps"]`). `types`
    default to the pad-token types of `ids`."""
    from graft_core.text.spec import Recipe

    recipe = Recipe(id="encode_ids", version=1, render=lambda p, i=None, v=None: RenderedPrompt(p), taps=taps)
    spec = _taps(module, recipe)
    ids_t = torch.tensor([ids], dtype=torch.long)
    types_t = None
    if vision:
        from graft_core.text.vision.processing import token_types

        types_t = torch.tensor([types if types is not None else token_types(module.info.family, ids)], dtype=torch.long)
    states = forward_taps(module, ids_t, None, None, spec, vision=vision, types=types_t)
    return TextOutput(embeds=_combine(recipe, [s[0:1] for s in states])[0].cpu(), extras={"taps": [s[0].cpu() for s in states]})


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


def encode(module: TextEncoder, recipe: Recipe, prompts: list[str], images: list[Any] | None = None,
           videos: list[Any] | None = None) -> TextOutput:
    """Encode `prompts` with `recipe` (`images` / `videos`: one entry per prompt, a picture, a list of them or None,
    passed to the recipe's render). With pictures, `extras["image_pad_mask"]` marks the picture tokens of the output
    (same layout as `embeds`: a list for masked_list, `[B, L]` otherwise) and `extras["vision_mask"]` every picture
    or video token."""
    if isinstance(prompts, str):
        prompts = [prompts]
    tok = tokenizer(module.tokenizer_name)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    toks = [tokenize(module, recipe, p, None if images is None else images[i], None if videos is None else videos[i])
            for i, p in enumerate(prompts)]
    longest = max(len(t.ids) for t in toks)
    lengths = [_target(recipe, len(t.ids), longest) for t in toks]
    taps = _taps(module, recipe)
    rows: list[tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]] = [None] * len(toks)  # type: ignore[list-item]
    types_of: list[torch.Tensor] = [None] * len(toks)  # type: ignore[list-item]
    for group in _batches(module, recipe, lengths):
        width = max(lengths[i] for i in group)
        padded = [_pad(recipe, toks[i], width, pad_id) for i in group]
        ids = torch.tensor([p[0] for p in padded], dtype=torch.long)
        mask = torch.tensor([p[1] for p in padded], dtype=torch.bool)
        types = torch.tensor([p[2] for p in padded], dtype=torch.long)
        vision = None
        if any(toks[i].vision for i in group):
            from graft_core.text.vision.processing import concat

            vision = concat([toks[i].vision for i in group])
        explicit = [toks[i].position_ids for i in group]
        positions = None if vision and all(e is None for e in explicit) else _positions(recipe, mask, explicit)
        states = forward_taps(module, ids, None if bool(mask.all()) else mask, positions, taps, vision=vision, types=types)
        for j, i in enumerate(group):
            rows[i] = (_combine(recipe, [s[j:j + 1] for s in states])[0].cpu(), mask[j], [s[j].cpu() for s in states])
            types_of[i] = types[j]
    return _post(recipe, toks, rows, types_of if any(t.types is not None for t in toks) else None)


def _post(recipe: Recipe, toks: list[Tokens], rows: list[tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]],
          types: list[torch.Tensor] | None = None) -> TextOutput:
    seq = 1 if recipe.taps.combine == "stack" else 0  # sequence dim of one row
    kept = [mask & (mask.long().cumsum(-1) > t.prefix) for t, (_e, mask, _s) in zip(toks, rows)]
    extras: dict[str, Any] = {"lengths": [int(k.sum()) for k in kept], "prefix_tokens": [t.prefix for t in toks]}
    if "ids" in recipe.outputs:
        extras["ids"] = [t.ids for t in toks]
    if "taps" in recipe.outputs:
        extras["taps"] = [r[2] for r in rows]
    post = recipe.post

    def type_masks(layout) -> None:
        if types is not None:
            extras["image_pad_mask"] = layout([t == 1 for t in types])
            extras["vision_mask"] = layout([t != 0 for t in types])

    if post == "masked_list":
        embeds = [e.index_select(seq, keep.nonzero().flatten()) for (e, _m, _s), keep in zip(rows, kept)]
        type_masks(lambda ms: [m[keep] for m, keep in zip(ms, kept)])
        return TextOutput(embeds=embeds, mask=None, extras=extras)
    if post == "trim_zero_pad":
        parts = [e.index_select(seq, keep.nonzero().flatten()) for (e, _m, _s), keep in zip(rows, kept)]
        width = max(p.shape[seq] for p in parts)
        out = torch.zeros((len(parts), *_with(parts[0].shape, seq, width)), dtype=parts[0].dtype)
        mask = torch.zeros((len(parts), width), dtype=torch.bool)
        for i, p in enumerate(parts):
            out[i].narrow(seq, 0, p.shape[seq]).copy_(p)
            mask[i, : p.shape[seq]] = True

        def trimmed(ms):
            o = torch.zeros((len(ms), width), dtype=torch.bool)
            for i, (m, keep) in enumerate(zip(ms, kept)):
                sel = m[keep]
                o[i, : sel.shape[0]] = sel
            return o

        type_masks(trimmed)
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
        type_masks(lambda ms: torch.stack([m[cut:] for m in ms]))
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
