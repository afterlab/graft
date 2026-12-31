"""Loxi-Edit nodes: Load Loxi-Edit model (the release's folder: two experts and the text context) and Loxi-Edit replace
character (a driving video and a reference picture to the video with the picture's character in the performer's place)."""

from __future__ import annotations

from pathlib import Path

import graft as g
import torch
from graft import In, Out

from graft_core.family.descriptor import handle
from graft_core.families.wan.loxi import loaders, stream
from graft_core.toolkit.sampling import unread_settings
from graft_core.toolkit.video import open_video

ARCH = loaders.ARCH
MODEL = f"Model<{ARCH}>"
CATEGORY = "video/loxi-edit"
SEED = 43  # eval_loxi_edit.py: torch.manual_seed(43)
ACTIVATIONS = 9 << 29  # card memory beyond the weights and caches at 480 x 832 (measured: 19.5 GB peak with 15.2 GB of them), with a margin

g.arch_spec(ARCH, "Loxi-Edit")
g.category_label(CATEGORY, "Loxi-Edit")
g.model_rule("diffusion_model", arch=ARCH, folder=True, files=[f"{e}/*" for e in loaders.EXPERTS] + [loaders.CONTEXT],
             description="Loxi-Edit (character replacement, two Wan 2.1 1.3B experts and the text context)",
             tensors=[{"name": f"{e}/patch_embedding.weight", "shape": [None, 16, 1, 2, 2]} for e in loaders.EXPERTS]
             + [{"name": f"{e}/blocks.29.ffn.2.weight"} for e in loaders.EXPERTS])


@g.node(
    id="LoadLoxiEditModel",
    version="1.0",
    title="Load Loxi-Edit model",
    category="loaders/diffusion-model",
    keywords=["loxi", "loxi-edit", "character replacement", "replace character", "swap character", "video edit", "wan", "load diffusion model",
              "UNETLoader"],
    description="Read the Loxi-Edit folder as released: high_noise_model/ and low_noise_model/ (one weights file each: bf16 as released, "
                "or fp16, fp8, int8 or GGUF copies) and replace.npz (its fixed text context). Each expert is a Wan 2.1 1.3B text-to-video "
                "network; the two together run the four steps of every chunk. Use it with Loxi-Edit replace character.",
    inputs=[In("folder", "ModelDir<diffusion_model>", label="Model folder", widget=g.w.model("diffusion_model", ARCH)), g.residency_input()],
    outputs=[Out("model", MODEL)],
    device="cpu",
    cache="memory",
)
def load_loxi_edit(ctx: g.Context, *, folder: g.ModelDirRef, residency: str = "auto") -> dict:
    path = Path(ctx.resolve_model(folder))
    desc = loaders.describe(g.ModelDirRef(path=path, sha256=folder.sha256, name=folder.name or path.name, kind=folder.kind, arch=folder.arch))
    desc = g.with_residency(desc, residency)
    desc["low"] = g.with_residency(desc["low"], residency)
    c = desc["config"]
    ctx.log.info("%s: Loxi-Edit, two experts of %d blocks x %d (%s), text context %s", folder.name or path.name, c["layers"], c["dim"],
                 desc["storage"], Path(desc["context"]).name)
    return {"model": handle(desc)}


def _picture(image: g.ImageValue) -> torch.Tensor:
    pixels = image.tensor[0, ..., :3]  # a picture with alpha is read as its colour channels, as PIL's convert("RGB") does
    return pixels.float() if pixels.is_floating_point() else pixels.float().div(255.0)


@g.node(
    id="LoxiEditReplaceCharacter",
    references=g.refs.slots(picture=["reference"]),
    version="1.0",
    title="Loxi-Edit replace character",
    category=CATEGORY,
    keywords=["loxi", "loxi-edit", "character replacement", "replace character", "swap character", "replace person", "video edit",
              "motion transfer", "reference video", "dance"],
    description="Replace the performer of a driving video with the character of a reference picture (a person, an anime character or an "
                "animal), keeping the motion, the expressions and the scene. The video goes through in chunks of four frames (the first "
                "five), each in four steps of the two experts; the frames are scaled to cover width x height and cut in the middle, the "
                "picture is scaled to fit and padded with white. The result has the driving video's frame rate and its sound, and "
                "1 + 4 k of its frames. Takes the Wan 2.1 VAE (Load VAE, family wan21); no prompt.",
    inputs=[
        In("model", MODEL),
        In("vae", "Vae<wan21>", label="VAE", requires=["encoder"], description="The Wan 2.1 VAE (wan_2.1_vae.safetensors)."),
        In("video", "Video", description="The driving video: its performer's motion, expressions and scene."),
        In("reference", "Image", description="The character to put in the performer's place (the first picture of a batch)."),
        In("width", "Int", default=480, min=64, max=2048, step=16, description="A multiple of 16 (the release's 480 x 832)."),
        In("height", "Int", default=832, min=64, max=2048, step=16, description="A multiple of 16."),
        In("seed", "Seed", default=g.seed("fixed", SEED), widget=g.w.seed(),
           description="43 is the release's: on a CUDA card the noise is then the release's own (its generator, in its order)."),
        In("max_chunks", "Int", default=0, min=0, max=100000, label="Max chunks",
           description="Stop after this many chunks (4 frames each, the first 5); 0 = the whole video."),
        In("side_by_side", "Bool", default=False, advanced=True, label="Side by side",
           description="The fitted driving frames on the left and the result on the right, as the release writes them."),
    ],
    outputs=[Out("video", "Video")],
    device="gpu",
    models=["model", "vae"],
    cache="disk",
)
def loxi_edit_replace_character(ctx: g.Context, *, model: g.ModelHandle, vae: g.ModelHandle, video: g.VideoValue, reference: g.ImageValue,
                                width: int, height: int, seed: int, max_chunks: int = 0, side_by_side: bool = False) -> dict:
    unread_settings(ctx, model)
    width, height = int(width), int(height)
    if width % 16 or height % 16 or width < 16 or height < 16:
        raise g.UserError(f"Loxi-Edit needs a width and a height that are multiples of 16, got {width}x{height}")
    if vae.arch != "wan21":
        raise g.UserError(f"Loxi-Edit takes the Wan 2.1 VAE (Load VAE with family wan21), got {vae.arch}")
    desc = model.descriptor
    if desc.get("loader") != loaders.LOADER or "low" not in desc:
        raise g.UserError("this model input is not a Loxi-Edit model: load it with Load Loxi-Edit model")
    context = loaders.read_context(Path(desc["context"]))
    device = torch.device(ctx.device) if ctx.device is not None else torch.device("cpu")
    gen = torch.Generator(device=device).manual_seed(int(seed))

    def noise(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        return torch.randn(shape, generator=gen, device=device, dtype=dtype)

    with open_video(video, ctx) as clip:
        chunks = stream.chunk_count(clip.frame_count)
        if chunks < 1:
            raise g.UserError(f"Loxi-Edit needs a driving video of at least 5 frames, this one has {clip.frame_count}")
        if max_chunks:
            chunks = min(chunks, int(max_chunks))
        total = stream.output_frames(chunks)
        high = ctx.models.materialize(model)
        low = ctx.models.materialize(handle(desc["low"]))
        coder = ctx.models.materialize(vae)
        dtype = high.module.compute_dtype
        workspace = stream.Stream.cache_bytes(high.module, height, width, dtype) + ACTIVATIONS
        ctx.log.info("Loxi-Edit: %d of %d driving frames at %dx%d in %d chunks, seed %d", total, clip.frame_count, width, height, chunks, seed)
        out = torch.empty(total, height, width * (2 if side_by_side else 1), 3, dtype=torch.uint8)
        with ctx.models.use(high, low, coder, workspace=workspace), torch.inference_mode():
            codec = stream.Codec(coder.module, device)
            ref = codec.reference(stream.fit(stream.to_uint8(_picture(reference)), height, width, "pad"))
            run = stream.Stream(high.module, low.module, context, ref, height, width, device=device, dtype=dtype, noise=noise)
            done = 0
            fitted: list[torch.Tensor] = []

            def driving(latent: int) -> torch.Tensor:
                a, b = stream.driving_span(latent)
                pixels = torch.stack([stream.fit(f, height, width, "crop") for f in stream.to_uint8(clip.frames(a, b))], dim=1)
                fitted.append(pixels)
                return codec.driving(pixels)

            for index in range(chunks):
                ctx.check_cancelled()
                cond = torch.cat([driving(0), driving(1)], dim=1) if index == 0 else driving(index + 1)
                frames = stream.to_uint8(codec.decode(run.chunk(index, cond)))
                n = len(frames)
                out[done:done + n, :, -width:] = torch.from_numpy(frames)
                if side_by_side:
                    left = torch.cat(fitted, dim=1).add(1.0).div(2.0).permute(1, 2, 3, 0)
                    out[done:done + n, :, :width] = torch.from_numpy(stream.to_uint8(left))
                fitted.clear()
                done += n
                ctx.progress(index + 1, chunks, "Loxi-Edit")
        sound = clip.audio(0, total)
        fps = clip.fps
    exact = bool(video.fps_num and video.fps_den)
    return {"video": g.VideoValue(frames=out, fps=float(video.fps or fps), audio=sound, fps_num=video.fps_num if exact else None,
                                  fps_den=video.fps_den if exact else None)}
