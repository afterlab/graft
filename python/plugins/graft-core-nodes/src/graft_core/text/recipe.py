"""Helpers family lanes write their recipes with (SM8: the recipes themselves live in each family's `text.py` and are
registered with `registry.register_recipe`).

- `chat(tokenizer, system=..., enable_thinking=...)`: a render function that applies the encoder release's own chat
  template (the vendored `chat_template`, through transformers' `apply_chat_template`, as the reference pipelines do) and
  reports the text before the user's prompt as `extras['prefix']` (for `drop_prefix='system'`).
- `template(text)`: a render function for a fixed format string with one `{}` (the pipelines that hard-code
  their template, e.g. `<|im_start|>system\n...<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n`).

Pictures (VL encoders): `chat` puts one image (or video) content item per picture before the prompt, as the release's
template renders them; `template(..., image_block=, joiner=, image_text=)` writes one block per picture before the
prompt (`{i}` is the 1-based picture number), e.g. Qwen-Image Edit-Plus `image_block="Picture {i}: " + IMAGE` and
Qwen-Image 2.1 `image_block="<image{i}>" + IMAGE, joiner=" "` with its own ti2i template as `image_text`. Both take
`image_rule`, applied to every picture first (`vision.resize.area`, `vision.resize.on_white`, ...).

Example (the Z-Image Turbo text conditioning of diffusers' `ZImagePipeline.encode_prompt`)::

    Recipe(id="zimage", version=1, render=chat("qwen3", enable_thinking=True), taps=TapSpec(layers=(-2,)),
           padding="right", max_length=512, post="masked_list")
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from graft_core.text.spec import RenderedPrompt
from graft_core.text.tokenize import tokenizer

_SPLIT = "\x00graft-prompt\x00"


def chat(tokenizer_name: str, *, system: str | None = None, enable_thinking: bool | None = None, generation_prompt: bool = True,
         image_rule: Callable[[Any], Any] | None = None, fps: float | None = None, **template_kwargs: Any) -> Callable[[str, list[Any] | None, list[Any] | None], RenderedPrompt]:
    """Render the prompt as one user turn (after an optional system turn) with the release's chat template.
    `enable_thinking`: None leaves the template's default. Pictures and videos become image / video items of the user
    turn, before the text (`fps`: the frame rate of the videos, for Qwen3-VL's timestamps)."""
    kwargs = dict(template_kwargs)
    if enable_thinking is not None:
        kwargs["enable_thinking"] = enable_thinking

    def messages(content: str, n_img: int = 0, n_vid: int = 0) -> list[dict[str, Any]]:
        turns: list[dict[str, Any]] = [{"role": "system", "content": system}] if system is not None else []
        if n_img or n_vid:
            items = [{"type": "image"}] * n_img + [{"type": "video"}] * n_vid + [{"type": "text", "text": content}]
            return [*turns, {"role": "user", "content": items}]
        return [*turns, {"role": "user", "content": content}]

    def render(prompt: str, images: Any = None, videos: Any = None) -> RenderedPrompt:
        tok = tokenizer(tokenizer_name)
        pics = _prepared(images, image_rule)
        clips = tuple(videos or ())
        msgs = messages(prompt, len(pics), len(clips))
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=generation_prompt, **kwargs)
        marked = tok.apply_chat_template(messages(_SPLIT), tokenize=False, add_generation_prompt=generation_prompt, **kwargs)
        prefix = marked.split(_SPLIT, 1)[0] if _SPLIT in marked else ""  # the pictures follow it (kept)
        extras: dict[str, Any] = {"prefix": prefix}
        if fps is not None:
            extras["fps"] = fps
        return RenderedPrompt(text=text, images=pics, videos=clips, extras=extras)

    return render


def template(text: str, *, image_block: str | None = None, joiner: str = "", image_text: str | None = None,
             image_rule: Callable[[Any], Any] | None = None) -> Callable[[str, list[Any] | None, list[Any] | None], RenderedPrompt]:
    """Render with a format string holding one `{}` for the prompt; the text before it is `extras['prefix']`. With
    pictures, `image_text` (default `text`) is used and one `image_block` per picture (`{i}` = 1, 2, ...; joined with
    `joiner`) goes right before the prompt."""
    for t in (text, image_text):
        if t is not None and t.count("{}") != 1:
            raise ValueError("a prompt template needs exactly one {} for the prompt")
    if image_block is not None and "<|image_pad|>" not in image_block:
        raise ValueError("an image block needs the <|image_pad|> placeholder (vision.processing.IMAGE)")

    def render(prompt: str, images: Any = None, videos: Any = None) -> RenderedPrompt:
        pics = _prepared(images, image_rule)
        fmt = image_text if pics and image_text is not None else text
        body = prompt
        if pics:
            if image_block is None:
                raise ValueError("this recipe's template takes no pictures")
            body = joiner.join(image_block.replace("{i}", str(i + 1)) for i in range(len(pics))) + prompt
        return RenderedPrompt(text=fmt.replace("{}", body), images=pics, videos=tuple(videos or ()), extras={"prefix": fmt.split("{}", 1)[0]})

    return render


def _prepared(images: Any, rule: Callable[[Any], Any] | None) -> tuple[Any, ...]:
    pics = tuple(images or ())
    return tuple(rule(p) for p in pics) if rule is not None else pics
