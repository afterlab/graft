"""Helpers family lanes write their recipes with (SM8: the recipes themselves live in each family's `text.py` and are
registered with `registry.register_recipe`).

- `chat(tokenizer, system=..., enable_thinking=...)`: a render function that applies the encoder release's own chat
  template (the vendored `chat_template`, through transformers' `apply_chat_template`, as the reference pipelines do) and
  reports the text before the user's prompt as `extras['prefix']` (for `drop_prefix='system'`).
- `template(text)`: a render function for a fixed format string with one `{}` (the pipelines that hard-code
  their template, e.g. `<|im_start|>system\n...<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n`).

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
         **template_kwargs: Any) -> Callable[..., RenderedPrompt]:
    """Render the prompt as one user turn (after an optional system turn) with the release's chat template.
    `enable_thinking`: None leaves the template's default."""
    kwargs = dict(template_kwargs)
    if enable_thinking is not None:
        kwargs["enable_thinking"] = enable_thinking

    def messages(content: str) -> list[dict[str, str]]:
        turns = [{"role": "system", "content": system}] if system is not None else []
        return [*turns, {"role": "user", "content": content}]

    def render(prompt: str, images: Any = None, videos: Any = None) -> RenderedPrompt:
        tok = tokenizer(tokenizer_name)
        text = tok.apply_chat_template(messages(prompt), tokenize=False, add_generation_prompt=generation_prompt, **kwargs)
        marked = tok.apply_chat_template(messages(_SPLIT), tokenize=False, add_generation_prompt=generation_prompt, **kwargs)
        prefix = marked.split(_SPLIT, 1)[0] if _SPLIT in marked else ""
        return RenderedPrompt(text=text, images=tuple(images or ()), videos=tuple(videos or ()), extras={"prefix": prefix})

    return render


def template(text: str) -> Callable[..., RenderedPrompt]:
    """Render with a format string holding one `{}` for the prompt; the text before it is `extras['prefix']`."""
    if text.count("{}") != 1:
        raise ValueError("a prompt template needs exactly one {} for the prompt")
    prefix = text.split("{}", 1)[0]

    def render(prompt: str, images: Any = None, videos: Any = None) -> RenderedPrompt:
        return RenderedPrompt(text=text.replace("{}", prompt), images=tuple(images or ()), videos=tuple(videos or ()),
                              extras={"prefix": prefix})

    return render
