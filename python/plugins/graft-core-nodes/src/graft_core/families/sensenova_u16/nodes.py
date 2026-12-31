"""SenseNova U1.6 nodes: Load SenseNova U1.6, SenseNova text to image, SenseNova edit and SenseNova self-correct. The three
generating nodes run the denoising loop themselves over the language model's cache (sampling.py); a LoRA goes on through Load
LoRA (the step LoRAs: 8 or 4 steps at CFG 1)."""

from __future__ import annotations

from pathlib import Path

import graft as g
import torch
from graft import In, Out

from graft_core.families.sensenova_u16 import config as C
from graft_core.families.sensenova_u16 import loaders as L
from graft_core.families.sensenova_u16 import sampling as S
from graft_core.family.descriptor import component, file_identity, handle
from graft_core.loading.state_dict import WeightsFormatError, shards
from graft_core.loading.storage import estimate_bytes, storage_dtype
from graft_core.sampling.settings import unread as unread_settings

MODEL = f"Model<{C.ARCH}>"
CATEGORY = "image/sensenova"
WEIGHT_DTYPES = ["auto", "bf16", "fp8_e4m3fn"]
MEMORY_MODES = ["auto", "gpu", "model_offload", "sequential_offload"]
_STEPS = In("steps", "Int", default=C.STEPS, min=1, max=200, description="Denoising steps: 50 as released; 8 or 4 with the step LoRAs.")
_SHIFT = In("shift", "Float", default=C.SHIFT, min=0.1, max=20.0, step=0.1, advanced=True, description="Timestep shift (the release's 3).")
_SEED = In("seed", "Seed", default=g.seed("fixed", C.SEED), widget=g.w.seed())
_SIZE = [
    In("bucket", "String", default=C.BUCKET, choices=list(C.BUCKETS), description="Pixel budget: 1m to 16m (m = 1024 x 1024 pixels)."),
    In("aspect_ratio", "String", default=C.ASPECT, choices=list(C.ASPECTS), description="Width:height, 1:3 to 3:1."),
    In("width", "Int", default=0, min=0, max=4096, step=32, advanced=True, description="An exact width (with height; 0: from the bucket)."),
    In("height", "Int", default=0, min=0, max=4096, step=32, advanced=True, description="An exact height (with width; 0: from the bucket)."),
]


@g.node(
    id="LoadSenseNovaU16",
    version="1.0",
    title="Load SenseNova U1.6",
    category="loaders/diffusion-model",
    keywords=["sensenova", "sensenova u1.6", "neo", "neo-unify", "unified model", "UNETLoader", "load diffusion model", "text to image",
              "image edit", "self-correction"],
    description="Load SenseNova U1.6 8B-MoT, one model for text and pictures (no VAE, no separate text encoder), as stored: the ComfyUI "
                "single files (int8 ConvRot, bf16), the release's Hugging Face folder (bf16 shards with its config and tokenizer) or its "
                "GGUF files, which stay GGUF. The tokenizer comes from the folder, or for a single file from the 'SenseNova U1.6 "
                "tokenizer' download beside it. Apache-2.0.",
    inputs=[
        In("file", "ModelFile<diffusion_model>", optional=True, widget=g.w.model("diffusion_model", C.ARCH),
           description="A single file (.safetensors or .gguf)."),
        In("folder", "ModelDir<diffusion_model>", optional=True, widget=g.w.model("diffusion_model", C.ARCH),
           description="Or the release's folder (sensenova/SenseNova-U1.6-8B-MoT)."),
        In("weight_dtype", "String", default="auto", choices=WEIGHT_DTYPES, advanced=True,
           description="Storage of the plain linear weights (auto: as the file; quantised files stay quantised). Compute is bf16."),
        In("memory_mode", "String", default="auto", choices=MEMORY_MODES, advanced=True,
           description="auto follows the worker's memory mode; the others pin this model to gpu, model_offload or sequential_offload."),
        g.residency_input(),
    ],
    outputs=[Out("model", MODEL)],
    device="cpu",
    cache="memory",
)
def load_sensenova(ctx: g.Context, *, weight_dtype: str, memory_mode: str, file: g.ModelFileRef | None = None,
                   folder: g.ModelDirRef | None = None, residency: str = "auto") -> dict:
    if weight_dtype not in WEIGHT_DTYPES or memory_mode not in MEMORY_MODES:
        raise g.UserError(f"weight_dtype must be one of {WEIGHT_DTYPES} and memory_mode one of {MEMORY_MODES}")
    if (file is None) == (folder is None):
        raise g.UserError("Load SenseNova U1.6 takes a file or the release's folder: connect one of them")
    ref = file if file is not None else folder
    path = Path(ctx.resolve_model(ref))
    name = getattr(ref, "name", None) or path.name
    try:
        info = L.inspect(path)
    except (L.NotSenseNova, WeightsFormatError, ValueError, KeyError) as err:
        raise g.Unsupported(f"{name}: {err}") from err
    tokenizer = L.tokenizer_folder(path)
    if info.quant or info.layout == "gguf":
        nbytes = sum(p.stat().st_size for p in shards(path)) if path.is_dir() else path.stat().st_size
    elif path.is_dir():
        nbytes = sum(p.stat().st_size for p in shards(path)) // (2 if weight_dtype == "fp8_e4m3fn" else 1)
    else:
        nbytes = estimate_bytes(path, storage_dtype(weight_dtype))
    desc = component(L.LOADER, "transformer", ref=ref, path=path, identity=file_identity(ref, path), dtype=weight_dtype, arch=C.ARCH,
                     nbytes=nbytes, compute_dtype="bf16", weight_dtype=weight_dtype, storage=info.storage, quant=info.quant,
                     memory_mode=memory_mode, options={"tokenizer": str(tokenizer), "layout": info.layout})
    desc = g.with_residency(desc, residency)
    cfg = info.config
    ctx.log.info("%s: %s (%s), %d layers of width %d with understanding and generation weights, storage %s%s, about %.2f GB", name, C.TITLE,
                 info.layout, cfg.layers, cfg.hidden, info.storage, f" ({info.quant})" if info.quant else "", nbytes / 1e9)
    ctx.models.get(desc["key"], load=lambda: g.lookup_loader(L.LOADER)(desc), bytes_hint=nbytes, label=desc["name"], arch=C.ARCH,
                   residency=residency)
    return {"model": handle(desc)}


# -- helpers -----------------------------------------------------------------------------------------------------

def output_size(bucket: str, aspect_ratio: str, width: int, height: int) -> tuple[int, int]:
    """(width, height) from an exact size or a bucket and an aspect ratio; a sentence when the model does not take it."""
    if width or height:
        if not (width and height):
            raise g.UserError("give both width and height, or neither (the bucket and the aspect ratio decide)")
        w, h = int(width), int(height)
    else:
        try:
            w, h = C.bucket_size(bucket, aspect_ratio)
        except ValueError as err:
            raise g.UserError(str(err)) from err
    why = C.check_size(w, h)
    if why:
        raise g.UserError(why)
    return w, h


def to_pil(image: torch.Tensor):
    """One picture [H, W, 3] in 0..1 as an 8-bit RGB PIL image (the release reads picture files)."""
    from PIL import Image

    return Image.fromarray(image.clamp(0, 1).mul(255).round().to(torch.uint8).cpu().numpy(), "RGB")


def pictures_of(values: list[g.ImageValue]) -> list[torch.Tensor]:
    from graft_core.image.tensors import rgb_of

    out = []
    for i, value in enumerate(values):
        out.extend(rgb_of(value, f"image {i + 1}").unbind(0))
    return out


def budget_resize(img, pixels: int):
    """The editing script's resize to the input budget (Lanczos, the aspect kept, on the 32-pixel grid)."""
    from PIL import Image

    h, w = C.smart_resize(img.height, img.width, min_pixels=pixels, max_pixels=pixels)
    return img if (w, h) == img.size else img.resize((w, h), Image.LANCZOS)


def model_picture(img, count: int) -> S.Picture:
    """The model's own reading of an input picture (load_image_native): to at least 512 x 512 and at most 2048 x 2048 pixels
    (4096 x 4096 shared by `count` pictures) on the 32-pixel grid, bicubic, then ImageNet-normalised patches."""
    from PIL import Image

    h, w = C.smart_resize(img.height, img.width, min_pixels=C.INPUT_MIN_PIXELS, max_pixels=min(2048 * 2048, (4096 * 4096) // max(1, count)))
    img = img.resize((w, h), Image.BICUBIC)
    rgb = torch.from_numpy(__import__("numpy").asarray(img, dtype="uint8").copy()).permute(2, 0, 1).float() / 255.0
    return S.Picture.of(rgb)


def edit_inputs(images: list[torch.Tensor]) -> list:
    """The editing script's pictures: each to the input budget (2048 x 2048 pixels for one or two, 2 x 2048^2 shared by more)."""
    n = len(images)
    budget = C.EDIT_INPUT_PIXELS if n <= 2 else max(C.EDIT_MIN_INPUT_PIXELS, 2 * C.EDIT_INPUT_PIXELS // n)
    return [budget_resize(to_pil(t), budget) for t in images]


def as_image(picture: torch.Tensor) -> g.ImageValue:
    """The model's [1, 3, H, W] in -1..1 as an image [1, H, W, 3] in 0..1."""
    return g.ImageValue(tensor=(picture.float() * 0.5 + 0.5).clamp(0, 1).permute(0, 2, 3, 1).cpu().contiguous())


class Run:
    """The model on the card, its LoRA patches applied, for one node call."""

    def __init__(self, ctx: g.Context, model: g.ModelHandle, steps: int):
        self.ctx, self.model, self.steps = ctx, model, int(steps)

    def __enter__(self) -> S.Model:
        from contextlib import ExitStack

        from graft_core.loras.engine import use_model

        self.stack = ExitStack()
        entry = self.stack.enter_context(use_model(self.ctx, self.model))
        net = entry.module
        device = next((p.device for p in net.parameters() if p.device.type != "meta"), torch.device("cpu"))
        tok = L.tokenizer(self.model.descriptor["tokenizer"])
        self.stack.enter_context(torch.inference_mode())
        return S.Model(net, tok, device, check=self.ctx.check_cancelled)

    def __exit__(self, *exc) -> None:
        self.stack.close()

    def on_step(self, label: str, offset: int = 0, total: int | None = None):
        ctx, steps = self.ctx, self.steps
        total = total or steps

        def step(i: int, n: int, image: torch.Tensor) -> None:
            ctx.progress(offset + i, total, "sample", label)
            if i == n or i % 5 == 0:
                ctx.preview(as_image(image))

        return step


def _noise(ctx: g.Context, seed: int, width: int, height: int) -> torch.Tensor:
    return ctx.noise(int(seed), (1, 3, int(height), int(width)))


# -- text to image --------------------------------------------------------------------------------------------

@g.node(
    id="SenseNovaTextToImage",
    version="1.0",
    title="SenseNova text to image",
    category=CATEGORY,
    keywords=["sensenova", "sensenova u1.6", "text to image", "t2i", "generate image", "KSampler", "infographic", "poster"],
    description="A picture from a prompt with SenseNova U1.6, as the release makes it: its chat template and generation system message, "
                "thinking off, CFG against the empty prompt, the timestep shift and the noise scale of the picture's size, euler on the "
                "model's clean-picture prediction. Size by a pixel budget and an aspect ratio (4m at 9:16 as released) or exactly, "
                "256x256 to 4096x4096 pixels in sides of 32. With a step LoRA (Load LoRA): its steps (8 or 4) and CFG 1.",
    inputs=[
        In("model", MODEL),
        In("prompt", "String", default="", multiline=True, widget=g.w.prompt()),
        In("negative", "String", default="", multiline=True, optional=True, advanced=True,
           description="Takes the place of the empty prompt the release guides against."),
        *_SIZE, _STEPS,
        In("cfg", "Float", default=C.CFG, min=1.0, max=20.0, step=0.1, description="Guidance (4 as released; 1 runs one pass a step)."),
        _SHIFT, _SEED,
    ],
    outputs=[Out("image", "Image")],
    device="gpu", models=["model"], chain=True,
    cache="disk",
)
def sensenova_text_to_image(ctx: g.Context, *, model: g.ModelHandle, prompt: str, bucket: str, aspect_ratio: str, width: int, height: int,
                            steps: int, cfg: float, shift: float, seed: int, negative: str = "") -> dict:
    unread_settings(ctx, model)
    if not prompt.strip():
        raise g.UserError("write a prompt")
    w, h = output_size(bucket, aspect_ratio, width, height)
    run = Run(ctx, model, steps)
    with run as m:
        picture = S.text_to_image(m, prompt, width=w, height=h, steps=int(steps), shift=float(shift), cfg=float(cfg),
                                  noise=_noise(ctx, seed, w, h), negative=negative or "", on_step=run.on_step("SenseNova"))
    ctx.log.info("SenseNova U1.6: %dx%d, %d steps, CFG %g, shift %g", w, h, int(steps), float(cfg), float(shift))
    return {"image": as_image(picture)}


# -- edit -----------------------------------------------------------------------------------------------------

@g.node(
    id="SenseNovaEdit",
    references=g.refs.slots(picture=["image", "image_2", "image_3", "image_4"], more="more_images", words={"picture": "<image>"}),
    version="1.0",
    title="SenseNova edit",
    category=CATEGORY,
    keywords=["sensenova", "sensenova u1.6", "image edit", "edit image", "it2i", "instruct edit", "reference images", "multi-image"],
    description="Edit one picture, or make one from several, with an instruction, as the release does: each picture to at most 2048 x "
                "2048 pixels (more than two share twice that), read through the model's vision embedding; the instruction may place "
                "them with <image> (else they come first, labelled Image-1:, Image-2:, ... when there are several). Guidance as "
                "released: cfg on the instruction and image_cfg on the pictures (4 and 1). The output keeps the first picture's aspect "
                "ratio at 2048 x 2048 pixels unless width and height are set.",
    inputs=[
        In("model", MODEL),
        In("image", "Image"),
        In("image_2", "Image", optional=True),
        In("image_3", "Image", optional=True),
        In("image_4", "Image", optional=True),
        In("more_images", "List<Image>", optional=True, advanced=True, description="Pictures after the fourth."),
        In("instruction", "String", default="", multiline=True, widget=g.w.prompt()),
        In("width", "Int", default=0, min=0, max=4096, step=32, advanced=True, description="An exact width (with height; 0: from the first picture)."),
        In("height", "Int", default=0, min=0, max=4096, step=32, advanced=True, description="An exact height (with width)."),
        _STEPS,
        In("cfg", "Float", default=C.CFG, min=1.0, max=20.0, step=0.1, description="Guidance on the instruction (4 as released)."),
        In("image_cfg", "Float", default=1.0, min=1.0, max=20.0, step=0.1, advanced=True,
           description="Guidance on the pictures (1 as released: the instruction's guidance alone)."),
        _SHIFT, _SEED,
    ],
    outputs=[Out("image", "Image")],
    device="gpu", models=["model"], chain=True,
    cache="disk",
)
def sensenova_edit(ctx: g.Context, *, model: g.ModelHandle, image: g.ImageValue, instruction: str, width: int, height: int, steps: int,
                   cfg: float, image_cfg: float, shift: float, seed: int, image_2: g.ImageValue | None = None, image_3: g.ImageValue | None = None,
                   image_4: g.ImageValue | None = None, more_images: list | None = None) -> dict:
    unread_settings(ctx, model)
    if not instruction.strip():
        raise g.UserError("write an instruction")
    tensors = pictures_of([v for v in (image, image_2, image_3, image_4, *(more_images or [])) if v is not None])
    inputs = edit_inputs(tensors)
    if width or height:
        w, h = output_size("", "", width, height)
    else:
        th, tw = C.smart_resize(inputs[0].height, inputs[0].width, min_pixels=C.EDIT_TARGET_PIXELS, max_pixels=C.EDIT_TARGET_PIXELS)
        w, h = tw, th
        why = C.check_size(w, h)
        if why:
            raise g.UserError(why)
    pictures = [model_picture(img, len(inputs)) for img in inputs]
    try:
        S.T.edit_prompt(instruction, len(pictures))
    except ValueError as err:
        raise g.UserError(str(err)) from err
    run = Run(ctx, model, steps)
    with run as m:
        picture = S.edit(m, instruction, pictures, width=w, height=h, steps=int(steps), shift=float(shift), cfg=float(cfg),
                         image_cfg=float(image_cfg), noise=_noise(ctx, seed, w, h), on_step=run.on_step("SenseNova edit"))
    ctx.log.info("SenseNova U1.6 edit: %d picture(s) (%s) -> %dx%d, %d steps, CFG %g / %g", len(pictures),
                 ", ".join(f"{p.grid[1] * 16}x{p.grid[0] * 16}" for p in pictures), w, h, int(steps), float(cfg), float(image_cfg))
    return {"image": as_image(picture)}


# -- self-correct -----------------------------------------------------------------------------------------------

@g.node(
    id="SenseNovaSelfCorrect",
    version="1.0",
    title="SenseNova self-correct",
    category=CATEGORY,
    keywords=["sensenova", "sensenova u1.6", "self-correction", "self correct", "critique", "revise", "interleave", "poster text"],
    description="The release's self-correction: the model makes a first picture from the prompt (or takes the one given), writes a "
                "critique of it with its language head (thinking off, greedy), then makes the revision from the prompt and the first "
                "picture. Returns both pictures and the critique. Without a picture the size comes from the bucket and the aspect ratio "
                "(4m at 9:16 as released); with one, from that picture (about 2 megapixels).",
    inputs=[
        In("model", MODEL),
        In("prompt", "String", default="", multiline=True, widget=g.w.prompt()),
        In("image", "Image", optional=True, description="A first picture to correct (else the model makes it)."),
        *_SIZE, _STEPS,
        In("cfg", "Float", default=C.CFG, min=1.0, max=20.0, step=0.1, description="Guidance (4 as released)."),
        In("image_cfg", "Float", default=1.0, min=1.0, max=20.0, step=0.1, advanced=True, description="Guidance on the pictures (1 as released)."),
        _SHIFT, _SEED,
        In("max_new_tokens", "Int", default=C.MAX_NEW_TOKENS, min=16, max=32768, advanced=True, description="At most this much text."),
    ],
    outputs=[Out("first_image", "Image", label="First picture"), Out("critique", "String"), Out("revised_image", "Image", label="Revised picture")],
    device="gpu", models=["model"], chain=True,
    cache="disk",
)
def sensenova_self_correct(ctx: g.Context, *, model: g.ModelHandle, prompt: str, bucket: str, aspect_ratio: str, width: int, height: int,
                           steps: int, cfg: float, image_cfg: float, shift: float, seed: int, max_new_tokens: int,
                           image: g.ImageValue | None = None) -> dict:
    unread_settings(ctx, model)
    if not prompt.strip():
        raise g.UserError("write a prompt")
    given = None if image is None else pictures_of([image])[0]
    if width or height:
        w, h = output_size(bucket, aspect_ratio, width, height)
    elif given is not None:
        th, tw = C.smart_resize(given.shape[0], given.shape[1], min_pixels=C.INPUT_MIN_PIXELS, max_pixels=C.INTERLEAVE_MAX_PIXELS)
        w, h = tw, th
    else:
        w, h = output_size(bucket, aspect_ratio, 0, 0)
    pictures = [] if given is None else [model_picture(to_pil(given), 1)]
    wanted = 2 if given is None else 1
    run = Run(ctx, model, steps)
    total = wanted * int(steps)

    def on_step(k: int, i: int, n: int, x: torch.Tensor) -> None:
        run.on_step("SenseNova self-correct", k * int(steps), total)(i, n, x)

    with run as m:
        out = S.interleave(m, prompt, pictures, width=w, height=h, steps=int(steps), shift=float(shift), cfg=float(cfg), image_cfg=float(image_cfg),
                           noise=lambda k: _noise(ctx, int(seed) + k, w, h), max_images=wanted, max_new_tokens=int(max_new_tokens),
                           on_text=lambda t: ctx.stream("critique", t), on_step=on_step)
    made = [as_image(p) for p in out.images]
    first = g.ImageValue(tensor=given[None].cpu().contiguous()) if given is not None else (made[0] if made else None)
    if first is None:
        raise g.UserError(f"SenseNova U1.6 wrote no picture for this prompt, only text: {out.text.strip()[:300]!r}")
    revised = made[-1] if len(made) > (0 if given is not None else 1) else first
    if revised is first:
        ctx.log.warning("SenseNova U1.6 made no revision: the revised picture is the first one")
    critique = out.text.split("<image>")
    critique = (critique[1] if given is None and len(critique) > 1 else critique[0]).strip()
    ctx.log.info("SenseNova U1.6 self-correct: %dx%d, %d picture(s) made, %d characters of critique", w, h, len(made), len(critique))
    return {"first_image": first, "critique": critique, "revised_image": revised}
