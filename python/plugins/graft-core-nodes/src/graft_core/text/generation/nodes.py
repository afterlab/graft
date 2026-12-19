"""LLMGenerate and Describe: text from a LoadLLM model, with presets (`graft_core.text.presets`) and optional pictures.

Pictures go through the vision tower of a Qwen3-VL, Qwen2.5-VL or Qwen3.5 file (attached on first use; the model file
must ship one). Tokens are streamed to the run's progress (activity `generate`).
"""

from __future__ import annotations

from typing import Any

import graft as g
from graft import In, Out

from graft_core.text import presets
from graft_core.text.generate import generate_with
from graft_core.text.recipe import chat
from graft_core.text.registry import inspect
from graft_core.text.tokenize import tokenizer

_SAMPLING_NOTE = "-1 uses the preset's value, else the model's own default."


def frames(images: Any) -> list[Any]:
    """The pictures of an Image value (a batch `[B, H, W, C]`, one picture or None) as a list."""
    if images is None:
        return []
    images = getattr(images, "tensor", images)  # an Image value wraps the [B, H, W, C] tensor
    if hasattr(images, "dim") and images.dim() == 4:
        return [images[i] for i in range(images.shape[0])]
    return [images]


def split_stops(stop: str) -> list[str]:
    return [s for s in (stop or "").split("\n") if s]


def sampling_for(preset: presets.Preset, *, max_new_tokens: int, temperature: float, top_p: float, top_k: int, seed: int,
                 greedy: bool) -> dict[str, Any]:
    """Preset values, then the node's explicit ones (a negative number or 0 tokens means 'not set')."""
    out: dict[str, Any] = dict(preset.sampling)
    if max_new_tokens > 0:
        out["max_new_tokens"] = int(max_new_tokens)
    if temperature >= 0:
        out["temperature"] = float(temperature)
    if top_p >= 0:
        out["top_p"] = float(top_p)
    if top_k >= 0:
        out["top_k"] = int(top_k)
    if greedy:
        out["greedy"] = True
    out["seed"] = int(seed)
    return out


def prompt_ids(path: Any, prefer: str | None, system: str | None, user: str, pictures: list[Any], thinking: bool | None) -> tuple[list[int], Any]:
    """Token ids of one chat turn (system turn, pictures, user text, generation prompt) and, with pictures, the
    `(vision tensors, token types)` the LLM needs (`LLM.looking`)."""
    info = inspect(path, prefer=prefer)
    rendered = chat(info.tokenizer, system=system, enable_thinking=thinking)(user, pictures)
    if not pictures:
        return list(tokenizer(info.tokenizer)(rendered.text, add_special_tokens=False)["input_ids"]), None
    from graft_core.text.vision.processing import expand

    ids, types, vision = expand(info.family, rendered.text, list(rendered.images))
    return ids, (vision, types)


def _run(ctx: g.Context, llm: g.ModelHandle, *, preset: str, system: str, prompt: str, pictures: list[Any], stop: str, thinking: bool,
         fast_decode: bool, sampling: dict[str, Any]) -> str:
    p = presets.get(preset)
    path = llm.descriptor["path"]
    if p.images == "required" and not pictures:
        raise g.UserError(f"preset {p.id} works on pictures: connect images")
    try:
        sys_text = presets.system_text(p, path, system)
    except ValueError as err:
        raise g.UserError(str(err)) from err
    ids, look = prompt_ids(path, llm.descriptor.get("encoder"), sys_text, presets.user_text(p, prompt), pictures, bool(thinking))
    ctx.log.info("LLM %s: preset %s, %d prompt tokens, %d picture(s)%s", llm.descriptor.get("name", ""), p.id, len(ids), len(pictures),
                 ", fast decode" if fast_decode else "")
    return generate_with(ctx, llm, ids, sampling, split_stops(stop), look=look, fast=fast_decode).strip()


def _common(extra: list[In]) -> list[In]:
    return [
        *extra,
        In("preset", "String", default="none", choices=presets.CHOICES, description="Prompt recipe: system text, sampling defaults and whether "
           "pictures are used. Model-specific enhancer texts are read from files beside the model (see the node's help)."),
        In("max_new_tokens", "Int", default=0, min=0, max=8192, advanced=True, description="0 uses the preset's value, else 512."),
        In("temperature", "Float", default=-1.0, min=-1.0, max=5.0, step=0.05, advanced=True, description=_SAMPLING_NOTE),
        In("top_p", "Float", default=-1.0, min=-1.0, max=1.0, step=0.01, advanced=True, description=_SAMPLING_NOTE),
        In("top_k", "Int", default=-1, min=-1, max=1000, advanced=True, description=_SAMPLING_NOTE + " 0 turns it off."),
        In("seed", "Seed", default=g.seed("random"), widget=g.w.seed()),
        In("greedy", "Bool", default=False, widget=g.w.toggle(), advanced=True, description="Always take the most likely token (same text every run)."),
        In("stop", "String", default="", multiline=True, advanced=True, description="Stop strings, one per line; the text is cut at the first."),
        In("thinking", "Bool", default=False, widget=g.w.toggle(), advanced=True,
           description="Let models with a thinking mode think first (their template's default off here: only the answer is wanted)."),
        In("fast_decode", "Bool", default=False, widget=g.w.toggle(), advanced=True,
           description="Replay the one-token decode step as a CUDA graph: the same text as without it and fewer kernel "
                       "launches per token, which helps small models on long outputs; capturing costs 10-20 s on the first "
                       "call. Falls back by itself when the setup refuses it."),
    ]


@g.node(
    id="LLMGenerate",
    version="1.0",
    title="LLM generate",
    category="text/llm",
    keywords=["llm", "prompt enhancer", "rewrite prompt", "upsampler", "text generation", "qwen", "chat", "caption"],
    description="Generate text with a loaded LLM: write or rewrite a prompt, caption pictures. Pick a preset for a known recipe "
                "(prompt enhancers read their system text from a file beside the model: <model name>.<preset>.txt), or give your own "
                "system text and prompt. Tokens appear in the progress as they are made. Pictures need a VL model file.",
    inputs=_common([
        In("llm", "Opaque<graft.core.llm>", label="LLM"),
        In("system", "String", default="", multiline=True, widget=g.w.prompt(), description="System turn; empty uses the preset's."),
        In("prompt", "String", default="", multiline=True, widget=g.w.prompt()),
        In("images", "Image", optional=True, description="Pictures shown to the model before the prompt (a VL model file)."),
    ]),
    outputs=[Out("text", "String")],
    device="gpu", models=["llm"],
)
def llm_generate(ctx: g.Context, *, llm: g.ModelHandle, system: str = "", prompt: str = "", images: Any = None, preset: str = "none",
                 max_new_tokens: int = 0, temperature: float = -1.0, top_p: float = -1.0, top_k: int = -1, seed: int = 0,
                 greedy: bool = False, stop: str = "", thinking: bool = False, fast_decode: bool = False) -> dict:
    p = presets.get(preset)
    sampling = sampling_for(p, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p, top_k=top_k, seed=seed, greedy=greedy)
    text = _run(ctx, llm, preset=preset, system=system, prompt=prompt, pictures=frames(images), stop=stop, thinking=thinking,
                fast_decode=fast_decode, sampling=sampling)
    return {"text": text}


@g.node(
    id="Describe",
    version="1.0",
    title="Describe image",
    category="text/llm",
    keywords=["describe", "caption", "image to text", "qwen3-vl", "qwen2.5-vl", "vision language", "batch caption"],
    description="Write a description of every picture with a VL model (Qwen3-VL, Qwen2.5-VL, Qwen3.5 file with its vision tower), one "
                "run per picture. The default preset captions in one paragraph; the prompt can say what to look at. Use Save Text to "
                "write the descriptions next to the saved images.",
    inputs=_common([
        In("llm", "Opaque<graft.core.llm>", label="LLM"),
        In("images", "Image"),
        In("prompt", "String", default="Describe this image.", multiline=True, widget=g.w.prompt()),
        In("system", "String", default="", multiline=True, widget=g.w.prompt(), advanced=True, description="System turn; empty uses the preset's."),
    ]),
    outputs=[Out("texts", "List<String>", label="Descriptions"), Out("text", "String", label="First description")],
    device="gpu", models=["llm"],
)
def describe(ctx: g.Context, *, llm: g.ModelHandle, images: Any, prompt: str = "Describe this image.", system: str = "", preset: str = "generic_caption",
             max_new_tokens: int = 0, temperature: float = -1.0, top_p: float = -1.0, top_k: int = -1, seed: int = 0,
             greedy: bool = False, stop: str = "", thinking: bool = False, fast_decode: bool = False) -> dict:
    p = presets.get(preset if preset != "none" else "generic_caption")
    pics = frames(images)
    if not pics:
        raise g.UserError("Describe needs at least one image")
    texts = []
    for i, pic in enumerate(pics):
        ctx.check_cancelled()
        sampling = sampling_for(p, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p, top_k=top_k, seed=seed + i, greedy=greedy)
        texts.append(_run(ctx, llm, preset=p.id, system=system, prompt=prompt, pictures=[pic], stop=stop, thinking=thinking,
                          fast_decode=fast_decode, sampling=sampling))
    return {"texts": texts, "text": texts[0]}
