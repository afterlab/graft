"""Prompt presets of LLMGenerate and Describe: data, each with its attribution.

A preset names what a recipe needs around the user's prompt: an optional system text, a wrapper for the user turn,
sampling defaults, and whether pictures are used. The system texts of model-specific prompt enhancers are NOT shipped
here (they belong to the model releases and their licences): a preset with `system_files` reads its system text from
the user's own files, searched beside the model file in this order,

1. `<model stem>.<preset id>.txt`
2. `<preset id>.txt`
3. the preset's own `system_files` names (the file names the model release uses)

and a missing text is an error naming these places when the preset says `needs_system`. The two generic presets
carry Graft's own wording (written here, not copied from any release). A `system` given to the node always wins.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Preset:
    id: str
    title: str
    source: str  # where the recipe comes from (attribution)
    system: str | None = None  # Graft's own system text (generic presets only)
    system_files: tuple[str, ...] = ()  # names of the release's own system-text files, searched beside the model
    needs_system: bool = False  # refuse to run when no system text is found
    wrap: str = "{prompt}"  # the user turn; one {prompt}
    sampling: dict[str, Any] = field(default_factory=dict)  # keys of text.generate.Sampling
    images: str = "none"  # none | optional | required
    thinking: bool | None = False  # chat-template `enable_thinking` (None: the template's default)
    note: str = ""


_CAPTION = (
    "You write captions for images. Describe what is visible: the subject, what it is doing, the setting, the "
    "composition, the lighting and the style or medium. Use plain, concrete words in one paragraph of English prose, "
    "without lists, headings or opinions, and do not mention that you are describing an image."
)
_LAYERED = (
    "You prepare prompts for an image model that splits a picture into separate transparent layers. Describe the "
    "picture as a text prompt that would recreate it: name the background and each distinct foreground object or "
    "text element, where it sits and how it looks, in one paragraph of English prose. Do not use lists or headings."
)

PRESETS: dict[str, Preset] = {p.id: p for p in (
    Preset("none", "No preset", "Graft", note="Your own system text and prompt, the model's sampling defaults."),
    Preset("generic_caption", "Caption an image", "Graft (own wording)", system=_CAPTION, images="required",
           wrap="{prompt}", sampling={"max_new_tokens": 300},
           note="Describes the picture(s) in one paragraph. The prompt may add what to focus on."),
    Preset("qwen_image_layered_caption", "Qwen-Image-Layered auto caption", "Graft (own wording) for Qwen-Image-Layered",
           system=_LAYERED, images="required", sampling={"max_new_tokens": 300},
           note="The caption the Layered pipeline wants when no prompt is given; any Qwen VL file works."),
    Preset("qwen_image21_pe_t2i", "Qwen-Image 2.1 prompt enhancer (text to image)",
           "Qwen-Image 2.1 release (Comfy-Org); the enhancer's text is read from the user's files",
           system_files=("system_prompt.txt", "pe_t2i.txt"), sampling={"greedy": True, "max_new_tokens": 1024},
           note="Rewrites a short prompt. The fine-tuned enhancer file may need no system text; if its release ships one, put it "
                "beside the file as <stem>.qwen_image21_pe_t2i.txt."),
    Preset("qwen_image21_pe_i2i", "Qwen-Image 2.1 prompt enhancer (with pictures)",
           "Qwen-Image 2.1 release (Comfy-Org); the enhancer's text is read from the user's files",
           system_files=("system_prompt_i2i.txt", "pe_i2i.txt"), images="required", sampling={"greedy": True, "max_new_tokens": 1024}),
    Preset("flux3_upsampler_t2i", "FLUX 3 prompt upsampler (text to image)",
           "FLUX 3 Klein release (BFL / unsloth GGUF); the upsampler's text is read from the user's files",
           system_files=("system_prompt_t2i.txt", "upsampler_t2i.txt"), needs_system=True, sampling={"max_new_tokens": 512}),
    Preset("flux3_upsampler_edit", "FLUX 3 prompt upsampler (image edit)",
           "FLUX 3 Klein release (BFL / unsloth GGUF); the upsampler's text is read from the user's files",
           system_files=("system_prompt_edit.txt", "upsampler_edit.txt"), needs_system=True, images="required",
           sampling={"max_new_tokens": 512}),
    Preset("h3_image_pe", "MiniMax H3 image prompt enhancer", "MiniMax H3 release; the enhancer's text is read from the user's files",
           system_files=("system_prompt.txt", "pe.txt"), needs_system=True, images="optional", sampling={"max_new_tokens": 1024}),
    Preset("ltx25_enhance_t2v", "LTX 2.5 prompt enhancer (text to video)", "LTX 2.5 release (Lightricks); the enhancer's text is read from the user's files",
           system_files=("system_prompt_t2v.txt", "enhance_t2v.txt"), needs_system=True, sampling={"greedy": True, "max_new_tokens": 600}),
    Preset("ltx25_enhance_i2v", "LTX 2.5 prompt enhancer (image to video)", "LTX 2.5 release (Lightricks); the enhancer's text is read from the user's files",
           system_files=("system_prompt_i2v.txt", "enhance_i2v.txt"), needs_system=True, images="required",
           sampling={"greedy": True, "max_new_tokens": 600}),
    Preset("hunyuan15_rewrite", "HunyuanVideo 1.5 prompt rewrite", "HunyuanVideo 1.5 release (Tencent); the rewrite text is read from the user's files",
           system_files=("system_prompt.txt", "rewrite.txt"), needs_system=True, sampling={"max_new_tokens": 1024}),
)}
CHOICES = list(PRESETS)


def get(preset_id: str) -> Preset:
    try:
        return PRESETS[preset_id]
    except KeyError:
        raise ValueError(f"unknown preset {preset_id!r}; the presets are {', '.join(PRESETS)}") from None


def candidates(preset: Preset, model_path: str | Path | None) -> list[Path]:
    """Where the preset's system text is looked for beside the model file."""
    if model_path is None:
        return []
    path = Path(model_path)
    folder = path.parent
    return [folder / f"{path.stem}.{preset.id}.txt", folder / f"{preset.id}.txt", *(folder / name for name in preset.system_files)]


def system_text(preset: Preset, model_path: str | Path | None, given: str = "") -> str | None:
    """The system turn for a run: `given` (the node's input) when not empty, else the preset's own text, else the text
    found beside the model file; None for no system turn. A `needs_system` preset without any text raises ValueError."""
    if given.strip():
        return given
    if preset.system is not None:
        return preset.system
    for found in candidates(preset, model_path):
        if found.is_file():
            return found.read_text(encoding="utf-8").strip() or None
    if preset.needs_system:
        where = ", ".join(c.name for c in candidates(preset, model_path)) or "the model's folder"
        raise ValueError(f"preset {preset.id} needs the system text of its model release, which Graft does not ship: paste it "
                         f"into the system input or save it beside the model file as one of {where}")
    return None


def user_text(preset: Preset, prompt: str) -> str:
    return preset.wrap.replace("{prompt}", prompt)
