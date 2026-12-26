"""Dust prompt and Write Sand3D program (docs/families/dust.md): pictures or a text to a Sand3D program with Sandflow's Dust,
loaded with Load LLM. The program runs in graft.sand3d (Run Sand3D program, confined); the templates retry an attempt whose program
does not run (Check Sand3D program) at a higher temperature inside a Retry node."""

from __future__ import annotations

import time
from typing import Any

import graft as g
from graft import In, Out

from graft_core.families.dust import prompt as P

CATEGORY = "3d/dust"
TITLE = "Dust"
MAX_TOKENS = 15000  # the card's max_tokens
MOST_TOKENS = 32768  # comfyui-dust's ceiling
LLM = "Opaque<graft.core.llm>"
FAMILY = "qwen3_5"  # Dust is a full fine-tune of Qwen3.5 with its vision tower

g.category_label(CATEGORY, TITLE)

# Sandflow/dust-research-v1-comfyui: Dust in ComfyUI's single-file form (the language model at model.language_model.*, the vision
# tower at model.visual.*, lm_head), checksums in its SHA256SUMS. The 9B int8 file is the templates'; the others are offered by name.
_REPO, _REVISION = "Sandflow/dust-research-v1-comfyui", "661eb1441408f8989e78e9b1c923aac6bd4bf538"
_LICENSE = {"name": "cc-by-nc-4.0", "url": "https://huggingface.co/Sandflow/dust-research-v1-9b", "note": "non-commercial use only"}
_FILES = (
    ("dust-9b-int8", "Dust 9B (int8)", "dust-research-v1-9b_int8_convrot.safetensors", 9471072260,
     "19e74e3a53727f9990b9862d5996d6324ab6c84fcbd64ba7fa56a681ac5ba9cd", "the default; 12 GB of card memory or more"),
    ("dust-9b-w4a8", "Dust 9B (4-bit weights, 8-bit activations)", "dust-research-v1-9b_w4a8_gptq.safetensors", 6857000592,
     "ac27ad22588f8ac0c5f278846fae57725a1b13de193c90e9be31a701e9cc09b5", "10 to 11 GB of card memory"),
    ("dust-9b-bf16", "Dust 9B (bf16)", "dust-research-v1-9b_bf16.safetensors", 18819722392,
     "8591128b301204c074fb8a63647aa168ecb0edcedaec343244e97699fdfd2891", "full precision, 24 GB of card memory or more"),
    ("dust-4b-int8", "Dust 4B (int8)", "dust-research-v1-4b_int8_convrot.safetensors", 4582265960,
     "7901dae8bac3ae318db3e60877b5c973b6d9e349e3ee4b1c644548a6590a38a3", "8 to 9 GB of card memory"),
    ("dust-4b-bf16", "Dust 4B (bf16)", "dust-research-v1-4b_bf16.safetensors", 9078620536,
     "d7e0833086ccae0dc48ff0768c0192b246ad6c8958229df7a5bce3b22ad73c00", "full precision, 12 GB of card memory or more"),
    ("dust-2b-bf16", "Dust 2B (bf16)", "dust-research-v1-2b_bf16.safetensors", 4426558864,
     "663b42703890a79636e50410a831940be39427d850ee6afee15b43d9da9df647", "under 8 GB of card memory, or the processor"),
)
for _id, _title, _name, _size, _sha, _fits in _FILES:
    _path = f"text_encoders/{_name}"
    g.declare_model(id=_id, title=_title, kind="text_encoder", license=_LICENSE,
                    description=f"Sandflow's Dust: pictures or a text to a Sand3D program, for Load LLM and Write Sand3D program ({_fits}).",
                    huggingface={"repo": _REPO, "revision": _REVISION, "patterns": [_path]},
                    files=[{"path": _path, "size": _size, "sha256": _sha}])


def _view(image: Any, alpha: Any) -> Any:
    """The first picture of an Image value with its alpha (a Mask, 1 = opaque), as an RGBA PIL picture."""
    import numpy as np
    from PIL import Image

    from graft_core.text.generation.nodes import frames
    from graft_core.text.vision.processing import to_pil

    pic = to_pil(frames(image)[0]).convert("RGBA")
    a = getattr(alpha, "tensor", alpha)
    if a is not None:
        a = a.reshape(-1, *a.shape[-2:])[0].detach().float().cpu().clamp(0, 1).numpy()
        if a.shape != (pic.height, pic.width):
            raise g.UserError(f"the alpha of a view is {a.shape[1]} x {a.shape[0]}, its picture {pic.width} x {pic.height}")
        mixed = np.asarray(pic).copy()
        mixed[..., 3] = (np.asarray(pic)[..., 3] * a).round().astype(np.uint8)
        pic = Image.fromarray(mixed, "RGBA")
    return pic


def _as_image(pic: Any) -> Any:
    import numpy as np
    import torch

    return g.ImageValue(torch.from_numpy(np.asarray(pic, dtype=np.float32) / 255.0).unsqueeze(0))


_VIEWS = "abcd"


@g.node(
    id="DustPrompt",
    version="1.0",
    title="Dust prompt",
    category=CATEGORY,
    keywords=["dust", "sandflow", "image to 3d", "text to 3d", "sand3d", "3d program", "cad", "views to 3d"],
    description="Lay out a prompt for Sandflow's Dust as its model card does: a one-line header (form, joints, and the size as a bounding "
                "box or the largest dimension, in millimetres, z up), then up to four pictures of one object or a text. Pictures are "
                "flattened on white (their alpha, when connected) and fitted to at most 512 x 512 pixels, sides multiples of 32. One "
                "photo: the whole object on a plain light background, seen from three-quarters above. Four views of a mesh: views A "
                "to D at azimuth 45, 225, 135 and 315 degrees, elevation +35.26, +35.26, -35.26 and -35.26. Text: what the object is, "
                "then what it looks like. Pictures or a text, not both.",
    inputs=[
        *[In(f"image_{v}", "Image", optional=True, label=f"view {v.upper()}",
             description=("The picture (a photo, a reference sheet or view A)." if v == "a" else f"View {v.upper()} of the object.")) for v in _VIEWS],
        *[In(f"alpha_{v}", "Mask", optional=True, advanced=True, label=f"alpha {v.upper()}",
             description=f"Transparency of view {v.upper()} (Load image's mask, 1 = opaque): transparent pixels become white.") for v in _VIEWS],
        In("text", "String", default="", multiline=True, widget=g.w.prompt(),
           description="With no picture: what the object is, then what it looks like, in English."),
        In("form", "String", default="parts", choices=list(P.FORMS),
           description="parts: one function per part of the object; flat: one solid built like a CAD feature tree."),
        In("joints", "Bool", default=False, widget=g.w.toggle(), description="Ask for the joints between parts (hinges, sliders)."),
        In("largest_dimension", "Float", default=0.0, min=0.0, max=1e7, step=1.0, label="largest dimension (mm)",
           description="Length of the longest side in millimetres; 0 lets Dust choose. Not with bbox."),
        In("bbox", "String", default="", advanced=True, label="bounding box (mm)",
           description="Target box in millimetres, z up: min x y z then max x y z (six numbers). Empty: none. Not with the largest "
                       "dimension."),
    ],
    outputs=[Out("prompt", "String", description="The whole prompt as Dust reads it."),
             Out("views", "List<Image>", description="The pictures as Dust sees them (on white, fitted)."),
             Out("header", "String", description="The one-line header.")],
    device="cpu",
)
def dust_prompt(ctx: g.Context, *, text: str = "", form: str = "parts", joints: bool = False, largest_dimension: float = 0.0, bbox: str = "",
                **views: Any) -> dict:
    try:
        head = P.header(form, joints, bbox=P.parse_bbox(bbox), largest_dimension=float(largest_dimension or 0))
    except ValueError as err:
        raise g.UserError(str(err)) from err
    pics = [P.fit(_view(views[f"image_{v}"], views.get(f"alpha_{v}"))) for v in _VIEWS if views.get(f"image_{v}") is not None]
    if pics and (text or "").strip():
        raise g.UserError("Dust takes pictures or a text, not both: clear the text or disconnect the pictures")
    if not pics and not (text or "").strip():
        raise g.UserError("Dust needs a picture or a text: connect a picture or write what the object is")
    ctx.log.info("Dust prompt: %s, %s", head, ", ".join(f"{p.width} x {p.height}" for p in pics) if pics else "a text")
    return {"prompt": P.prompt(head, len(pics), text), "views": [_as_image(p) for p in pics], "header": head}


@g.node(
    id="WriteSand3DProgram",
    version="1.0",
    title="Write Sand3D program",
    category=CATEGORY,
    keywords=["dust", "sandflow", "image to 3d", "text to 3d", "sand3d", "3d program", "generate program"],
    description="Let Sandflow's Dust (loaded with Load LLM) write the Sand3D program for a Dust prompt; it shows on the node while it is "
                "written. The first attempt is greedy (the same program every run); attempt 1, 2 and 3 sample at temperature 0.2, "
                "0.4 and 0.6 with the seed, as the card advises when a program does not run, and later ones stay at 0.6. In the "
                "templates a Retry node passes the attempt and keeps the first program that runs (Check Sand3D program); each "
                "attempt is in the run's log. Run the program with Run Sand3D program (graft.sand3d, confined).",
    inputs=[
        In("llm", LLM, label="Dust"),
        In("prompt", "String", multiline=True, description="The prompt from Dust prompt."),
        In("views", "List<Image>", optional=True, description="The pictures from Dust prompt, one per placeholder of the prompt."),
        In("attempt", "Int", default=0, min=0, max=1000, description="0: greedy; 1, 2, 3: temperature 0.2, 0.4, 0.6 (a Retry node's attempt)."),
        In("seed", "Seed", default=g.seed("fixed"), widget=g.w.seed(), description="Used when the attempt samples."),
        In("max_tokens", "Int", default=MAX_TOKENS, min=1, max=MOST_TOKENS, advanced=True,
           description="The longest program, in tokens (the card's 15,000)."),
    ],
    outputs=[Out("program", "String", description="The Sand3D program Dust wrote."),
             Out("log", "String", description="The attempt: temperature, seed, tokens, time.")],
    device="gpu", models=["llm"],
)
def write_sand3d_program(ctx: g.Context, *, llm: g.ModelHandle, prompt: str, views: Any = None, attempt: int = 0, seed: int = 0,
                         max_tokens: int = MAX_TOKENS) -> dict:
    from graft_core.text.generate import generate_with
    from graft_core.text.registry import inspect
    from graft_core.text.vision.processing import expand

    family = llm.descriptor.get("encoder")
    if family != FAMILY:
        raise g.UserError(f"Write Sand3D program needs Dust (a Qwen3.5 model) in Load LLM, not a {family or 'other'} model")
    pics = list(views or [])
    want = (prompt or "").count(P.IMAGE_PAD)
    if want != len(pics):
        raise g.UserError(f"the prompt has {want} picture(s) and {len(pics)} view(s) are connected: connect Dust prompt's views")
    if not (prompt or "").strip():
        raise g.UserError("the prompt is empty: connect Dust prompt")
    if pics and not inspect(llm.descriptor["path"], prefer=FAMILY).vision:
        raise g.UserError(f"{llm.descriptor.get('name', 'this file')} has no vision tower: Dust's pictures need a file with one")
    try:
        ids, types, vision = expand(FAMILY, prompt, [getattr(p, "tensor", p) for p in pics])
    except ValueError as err:
        raise g.UserError(str(err)) from err
    t = P.temperature(attempt)
    sampling = {"max_new_tokens": int(max_tokens), "greedy": t == 0.0, "temperature": t if t else 1.0, "top_k": 0, "top_p": 1.0,
                "min_p": 0.0, "repetition_penalty": 1.0, "seed": int(seed)}
    how = "greedy" if t == 0.0 else f"temperature {t:g}, seed {int(seed)}"
    ctx.log.info("Dust attempt %d: %s, %d prompt tokens, %d picture(s)", attempt + 1, how, len(ids), len(pics))
    start = time.perf_counter()
    program = generate_with(ctx, llm, ids, sampling, look=(vision, types) if pics else None,
                            on_token=lambda delta: ctx.stream("program", delta))
    took = time.perf_counter() - start
    tokens = len(_tokenizer(llm)(program, add_special_tokens=False)["input_ids"]) if program else 0
    cut = tokens >= int(max_tokens)
    log = (f"attempt {attempt + 1}: {how}; about {tokens} tokens in {took:.1f} s"
           + (f"; cut at max_tokens ({int(max_tokens)}): the program is likely unfinished" if cut else ""))
    ctx.log.info("Dust %s", log)
    return {"program": program.strip("\n") + "\n", "log": log}


def _tokenizer(llm: g.ModelHandle) -> Any:
    from graft_core.text.registry import inspect
    from graft_core.text.tokenize import tokenizer

    return tokenizer(inspect(llm.descriptor["path"], prefer=FAMILY).tokenizer)
