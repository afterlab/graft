"""TaoMate-RefVSR nodes: load the release folder (it patches the MiniMax H3 Ref2VA model with the generator adapter and gives
the paired latent upsampler), then upscale a clip x2, x3 or x4 with up to four reference pictures and an HD opening frame.

TaoMate-RefVSR (TaoLiveAIGC, Taobao & Tmall Group) is reference-guided two-step video super-resolution on MiniMax H3 Ref2VA.
Graft's implementation is its own (SOURCE.md): `pipeline.py` says what it does.
"""

from __future__ import annotations

import graft as g
import numpy as np
import torch
from graft import In, Out

from graft_core.packs import h3 as H3
from graft_restore.taomate import loaders, pipeline as P

ARCH = loaders.ARCH
TAOMATE = f"Model<{ARCH}>"
PICTURES = 4
LICENCE = ("Weights: MiniMax H3 Community License (not for the EU, the UK, South Korea or the US; permission needed above 20 million USD "
           "yearly revenue) and the release's notice: for academic research and demonstration, no commercial use.")
_REPO, _REV = "TaoLiveAIGC/TaoMate-RefVSR", "af5609462769ef88096229319e75963ed65e4c79"

g.arch_spec(ARCH, "TaoMate-RefVSR")
g.category_label("restore/taomate", "TaoMate-RefVSR")
g.model_rule("diffusion_model", arch=ARCH, folder=True, config={"model_type": loaders.MODEL_TYPE},
             files=[loaders.CONFIG, loaders.ADAPTER, loaders.UPSAMPLER],
             description="TaoMate-RefVSR (generator adapter for MiniMax H3 Ref2VA and its paired latent upsampler)",
             tensors=[{"name": "blocks.0.attn.qkv_proj.lora_a", "shape": [-1, -1]}, {"name": "spatial_residual.depthwise.weight", "shape": [-1, 1, 1, 3, 3]}])
g.declare_model(
    id="taomate-refvsr", title="TaoMate-RefVSR 1550-raw (generator adapter and latent upsampler, fp32)", kind="diffusion_model", arch=ARCH,
    folder=True,
    license={"name": "minimax-h3-community-license (academic research only)", "url": f"https://huggingface.co/{_REPO}", "terms": "non_commercial",
             "plain": "For academic research and demonstration only, no commercial use; not for the EU, the UK, South Korea or the US"},
    huggingface={"repo": _REPO, "revision": _REV, "patterns": [loaders.CONFIG, loaders.ADAPTER, loaders.UPSAMPLER, "LICENSE"]},
    files=[{"path": loaders.CONFIG, "size": 492, "sha256": "2ddafc25615f45d1887f140187e1853c406c61d8fafb5fa291f42bb19c84fcb7"},
           {"path": loaders.ADAPTER, "size": 2480974048, "sha256": "c23399f5b9d848308f9620cbb2f62b711f797b379d649d5b00df3c4061b71f86"},
           {"path": loaders.UPSAMPLER, "size": 1382224896, "sha256": "f7f439ad819d257f2c1615fd7bf2b82872f15ad27d1dfc7d831c711c33660d64"},
           {"path": "LICENSE", "size": 17604, "sha256": "59b99642b95ea21630e311198ddbfffbfe05aadba0c2f5d884cbdf4efcc90f44"}])


@g.node(
    id="LoadTaoMateRefVSR",
    version="1.0",
    title="Load TaoMate RefVSR",
    category="loaders/restore",
    keywords=["taomate", "refvsr", "video upscale", "video super resolution", "reference", "minimax", "h3", "ref2va", "2k", "lora",
              "latent upscaler", "load diffusion model", "UNETLoader"],
    description="Read the TaoMate-RefVSR folder (adapter.safetensors, upsampler.safetensors, config.json; both weight files must "
                "come from one release) and put its generator adapter on a MiniMax H3 Ref2VA model (Load MiniMax H3 model with the "
                "Ref2VA file; the T2VA / FL2VA file is refused). The adapter runs as a side path on quantised and GGUF weights. "
                + LICENCE,
    inputs=[
        In("model", "Model<h3>", description="The MiniMax H3 Ref2VA transformer (Load MiniMax H3 model)."),
        In("folder", "ModelDir<diffusion_model>", label="TaoMate folder", widget=g.w.model("diffusion_model", ARCH)),
        g.residency_input(),
    ],
    outputs=[Out("model", "Model<h3>"), Out("taomate", TAOMATE, label="TaoMate")],
    device="cpu",
    cache="memory",
)
def load_taomate_refvsr(ctx: g.Context, *, model: g.ModelHandle, folder, residency: str = "auto") -> dict:
    from graft_core.packs import lora_plan as plan, lora_require_ok as require_ok, lora_with_patch as with_patch

    variant = str(model.descriptor.get("variant") or "")
    name = model.descriptor.get("name") or model.key
    if variant == "fl2va":
        raise g.Unsupported(f"{name} is the MiniMax H3 T2VA / FL2VA file; TaoMate-RefVSR was trained on Ref2VA: load the Ref2VA file "
                            "(named ref2va) in Load MiniMax H3 model")
    if variant != "ref2va":
        ctx.log.warning("%s is not named as a Ref2VA file; TaoMate-RefVSR was trained on Ref2VA (the T2VA / FL2VA file has the same shapes "
                        "and cannot be told apart)", name)
    if any(p.get("taomate") for p in model.descriptor.get("patches") or []):
        raise g.UserError("this model already carries a TaoMate-RefVSR adapter")
    found = loaders.describe(folder)
    a = found["adapter"]
    patch = {"kind": "lora", "file": {"sha256": a["sha256"], "path": a["path"], "name": a["name"]}, "strength": a["alpha"] / a["rank"],
             "targets": "transformer", "apply": "auto", "taomate": found["release"]}
    planned, report = plan(model, patch, clip=False)
    require_ok(report, a["name"])
    if not report.matched or report.skipped:
        raise g.ModelLoadError(f"{a['name']}: not every adapter key lands on the transformer ({report.summary()})")
    patched = with_patch(model, patch, clip=False)
    up = g.with_residency(found["upsampler"], residency)
    up["release"], up["adapter_sha256"], up["defaults"] = found["release"], a["sha256"], found["defaults"]
    ctx.log.info("TaoMate-RefVSR %s (%s): adapter %s, scale %g, %s; upsampler %d+%d blocks x %d", found["name"], found["release"], a["summary"],
                 patch["strength"], report.summary(), up["config"]["in_blocks"], up["config"]["out_blocks"], up["config"]["channels"])
    return {"model": patched, "taomate": g.ModelHandle(descriptor=up, key=up["key"], arch=ARCH)}


def _references(images: list[g.ImageValue | None]):
    out = H3.H3References()
    for image in images:
        if image is None:
            continue
        for pic in image.tensor.float()[..., :3]:
            out = out.add(H3.Ref("image", pixels=pic[None].contiguous()))
    return out


def _card_is_full(err: Exception) -> bool:
    return g.is_out_of_memory(err) and not isinstance(err, MemoryError) and "can't allocate memory" not in str(err)


@g.node(
    id="TaoMateRefVSRUpscaleVideo",
    references=g.refs.slots(picture=["picture_1", "picture_2", "picture_3", "picture_4"], words={"picture": "<Picture {n}>"}),
    version="1.0",
    title="TaoMate RefVSR upscale video",
    category="restore/taomate",
    keywords=["taomate", "refvsr", "video upscale", "video super resolution", "2k", "reference", "hd opening frame", "minimax", "h3"],
    description="Upscale a clip x2, x3 or x4 with TaoMate-RefVSR: the clip goes to 24 fps, its H3 latent is enlarged by the paired "
                "upsampler, noised to sigma 0.5 and denoised in two Euler steps on the Ref2VA model with the prompt, up to four "
                "reference pictures (Picture 1 to 4, in the prompt's order) and an optional HD opening frame (a sharp version of the "
                "first frame, with the same framing). Describe the clip and what each picture shows; the clip's sound is kept. A clip "
                "the card cannot take at once runs in overlapping windows (the release denoises the whole clip). " + LICENCE,
    inputs=[
        In("model", "Model<h3>", description="The Ref2VA model from Load TaoMate RefVSR."),
        In("taomate", TAOMATE, label="TaoMate"),
        In("clip", "Clip<h3>", label="Text encoder"),
        In("vae", "Vae<h3>", label="Video VAE", requires=["encoder"]),
        In("audio_vae", "Vae<h3>", label="Audio VAE", requires=["encoder"]),
        In("video", "Video"),
        In("text", "String", default="", multiline=True, widget=g.w.prompt(),
           description="What the clip shows, and which detail each picture gives (<Picture 1>, <Picture 2>, ...)."),
        *[In(f"picture_{i}", "Image", optional=True, label=f"Picture {i}", description=f"Reference <Picture {i}> (empty slots are skipped).")
          for i in range(1, PICTURES + 1)],
        In("hd_frame", "Image", optional=True, label="HD opening frame",
           description="A high-resolution version of the clip's first frame (same pose and framing); leave it empty otherwise."),
        In("scale", "Int", default=2, min=2, max=4, description="Upscale factor: 2, 3 or 4 (480p to 2K is 3)."),
        In("size", "String", default="", description="Centre-crop the result to WIDTHxHEIGHT (2560x1440); empty keeps the input size x scale."),
        In("steps", "Int", default=2, min=1, max=4, description="Euler steps (the release: 2, also 1)."),
        In("sigma", "Float", default=0.5, min=0.05, max=1.0, step=0.05, description="Noise the upscaled latent starts from (the release: 0.5)."),
        In("seed", "Seed", default=g.seed("fixed", 42), widget=g.w.seed()),
        In("picture_size", "String", default="match clip", choices=["match clip", "release (2048)"], advanced=True,
           description="The size reference pictures are encoded at: match clip shrinks them to the output's pixel area (never enlarges); "
                       "release uses the Ref2VA release's 2048 short edge (more detail, much more memory in the text encoder)."),
    ],
    outputs=[Out("video", "Video")],
    device="gpu",
    models=["model", "taomate", "clip", "vae", "audio_vae"],
    chain=True,
    cache="disk",
)
def taomate_refvsr_upscale_video(ctx: g.Context, *, model: g.ModelHandle, taomate: g.ModelHandle, clip: g.ModelHandle, vae: g.ModelHandle,
                                 audio_vae: g.ModelHandle, video: g.VideoValue, text: str, picture_1=None, picture_2=None, picture_3=None,
                                 picture_4=None, hd_frame=None, scale: int = 2, size: str = "", steps: int = 2, sigma: float = 0.5,
                                 seed: int = 42, picture_size: str = "match clip") -> dict:
    from graft_core.toolkit.family import find_family
    from graft_core.toolkit.lora import use_model
    from graft_core.packs import call_bytes, idle_models_leave

    if int(scale) not in P.SCALES:
        raise g.UserError(f"scale is 2, 3 or 4, got {scale}")
    if not text.strip():
        raise g.UserError("the prompt is empty: describe the clip and what each reference picture shows")
    if vae.descriptor.get("vae") != H3.VIDEO_VAE_ID:
        raise g.UserError("the Video VAE input takes the MiniMax H3 video VAE")
    if audio_vae.descriptor.get("vae") != H3.AUDIO_VAE_ID:
        raise g.UserError("the Audio VAE input takes the MiniMax H3 audio VAE")
    sha = taomate.descriptor.get("adapter_sha256")
    if not any(p.get("file", {}).get("sha256") == sha for p in model.descriptor.get("patches") or []):
        raise g.UserError("this model does not carry the adapter of this TaoMate folder: connect the model output of Load TaoMate RefVSR")
    if video.frames is None:
        raise g.UserError("this video is not loaded into memory; load its frames first (Load video)")
    try:
        crop_to = P.parse_size(size)
    except ValueError as err:
        raise g.UserError(str(err)) from err
    scale, steps = int(scale), int(steps)
    fps = video.fps_num / video.fps_den if video.fps_num and video.fps_den else float(video.fps)
    frames = video.frames
    frames = (frames.float() / 255.0 if frames.dtype == torch.uint8 else frames.float())[..., :3]
    frames = P.to_24fps(frames, fps)
    grid = P.grid(frames.shape[0], frames.shape[1], frames.shape[2], scale)
    if grid.padded_frames > H3.MAX_FRAMES:
        ctx.log.warning("%d frames at 24 fps: MiniMax H3 was trained on clips of up to %d frames", grid.frames, H3.MAX_FRAMES)
    oh, ow = grid.out_size
    if crop_to is not None and (crop_to[0] > oh or crop_to[1] > ow):
        raise g.UserError(f"size {crop_to[1]}x{crop_to[0]} is larger than the upscaled clip {ow}x{oh} (input x{scale})")
    T, lh, lw = grid.latent
    up_h, up_w = lh * scale, lw * scale
    pictures = [picture_1, picture_2, picture_3, picture_4]
    refs = _references(pictures)

    # 1. text: the prompt and the pictures as Ref2VA presents them (no pictures: the prompt alone)
    area = None if picture_size.startswith("release") else oh * ow
    normal = H3.normalize_references(refs, grid.padded_frames, ctx.log, area) if refs.items else []
    if normal:
        emb, tags = H3.encode_references(ctx, clip, text, normal)
        emb = emb[None]
    else:
        entry0 = H3.encode_prompt(ctx, clip, text, "h3").entries[0]
        emb = entry0.cross_attn
        tags = torch.full((emb.shape[1],), H3.TEXT_TAG, dtype=torch.long)
    centry = ctx.models.materialize(clip)  # the text encoder is done: off the card before the VAEs and the transformer
    if centry.residency == "unload_after_use":
        ctx.models.unload(centry.key)
    else:
        ctx.models.offload(centry.key, "cpu")

    # 2. the VAEs: the clip (posterior mean), the pictures and the HD frame (the keyframe recipe), the sound
    clip_px = P.pad_clip(frames, grid)
    entry = ctx.models.materialize(vae)
    with ctx.models.use(entry, workspace=int(3 * clip_px.numel() * 4)):
        low = H3.encode_video(entry.module, clip_px, check=ctx.check_cancelled).float().cpu()
        lats = []
        for r in normal:
            pix = torch.from_numpy(np.asarray(r.image, dtype=np.float32) / 255.0).permute(2, 0, 1)[None, :, None]
            lats.append(H3.encode_frame(entry.module, pix, check=ctx.check_cancelled).float().cpu())
        hd = None
        if hd_frame is not None:
            pic = P.fit_picture(hd_frame.tensor[0], oh, ow)
            canvas = P.pad_clip(pic[None], P.Grid(1, oh, ow, 1, 1, up_h * P.SIDE, up_w * P.SIDE))
            hd = H3.encode_frame(entry.module, canvas, check=ctx.check_cancelled).float().cpu()
    del clip_px
    n_audio = H3.audio_latents(grid.padded_frames)
    wave = torch.zeros(1, H3.STEREO, int(grid.padded_frames / H3.FPS * H3.AUDIO_SAMPLE_RATE))
    rate = H3.AUDIO_SAMPLE_RATE
    if video.audio is not None:
        w = video.audio.waveform
        w = (w if w.ndim == 3 else w[None]).float()
        w = w.expand(-1, H3.STEREO, -1) if w.shape[1] == 1 else w[:, :H3.STEREO]  # the H3 audio VAE is stereo
        rate = int(video.audio.sample_rate)
        need = int(round(grid.padded_frames / H3.FPS * rate))
        wave = torch.nn.functional.pad(w[:1, :, :need], (0, max(0, need - w.shape[-1])))
    aentry = ctx.models.materialize(audio_vae)
    with ctx.models.use(aentry):
        sound = H3.encode_audio(aentry.module, wave, sample_rate=rate, check=ctx.check_cancelled).float().cpu()
    sound = torch.nn.functional.pad(sound[..., :n_audio], (0, max(0, n_audio - sound.shape[-1])))
    cond = H3.Held(text=emb, tags=tags, pictures=lats, hd=hd)

    # 3. the upsampler
    uentry = ctx.models.materialize(taomate)
    with ctx.models.use(uentry, workspace=int(40 * 512 * min(T, 32) * up_h * up_w)):
        up = uentry.module(low.to(g.module_device(uentry.module)), scale, check=ctx.check_cancelled).cpu()
    noise = ctx.noise(int(seed), tuple(up.shape)).float().cpu()
    ctx.log.info("TaoMate-RefVSR x%d: %d frames %dx%d at 24 fps -> latent %dx%dx%d -> %dx%dx%d; %d picture(s)%s, %d steps from sigma %g",
                 scale, grid.frames, grid.width, grid.height, T, lh, lw, T, up_h, up_w, len(lats), " and the HD frame" if hd is not None else "",
                 steps, float(sigma))

    # 4. the transformer: the whole clip, or windows when it does not fit
    family = find_family("h3")
    device = torch.device(ctx.device)
    sizes = [T, *P.window_sizes(T)]

    def run(size: int) -> torch.Tensor:
        win_shape = (1, H3.LATENT_CHANNELS, min(size, T), up_h, up_w)
        with use_model(ctx, model, activation=call_bytes(family, win_shape, model.descriptor)) as mentry:
            idle_models_leave(ctx, family, win_shape, model.descriptor, device)

            def call(x, audio, s, first):
                ctx.check_cancelled()
                return H3.held_velocity(mentry.module, device, cond, x, audio, s, first)

            def on_step(done, total):
                ctx.check_cancelled()
                ctx.progress(done, total, "TaoMate-RefVSR")

            return P.denoise(call, up, sound, noise, float(sigma), steps, size=size, on_step=on_step)

    entry_m = ctx.models.materialize(model)
    start = 0
    for k, size in enumerate(sizes):
        if ctx.models.fits(call_bytes(family, (1, H3.LATENT_CHANNELS, size, up_h, up_w), model.descriptor), entry_m):
            start = k
            break
    else:
        start = len(sizes) - 1
    out = None
    for k in range(start, len(sizes)):
        if sizes[k] < T:
            ctx.log.warning("TaoMate-RefVSR: the clip's %d latent frames do not fit the card at once: denoising windows of %d (%d frames), "
                            "cross-faded", T, sizes[k], (sizes[k] - 2) // P.GROUP * H3.FRAMES_PER_CHUNK + H3.LATENTS_PER_CHUNK)
        try:
            out = run(sizes[k])
            break
        except Exception as err:
            if k == len(sizes) - 1 or not _card_is_full(err):
                raise
        ctx.check_cancelled()

    # 5. decode (whole, or in latent groups when the frames do not fit the card), crop, keep the sound
    entry = ctx.models.materialize(vae)
    groups = (T - 2) // P.GROUP
    while groups > 2 and not ctx.models.fits(H3.decode_workspace((1, 24, groups * P.GROUP + 2, up_h, up_w)), entry):
        groups -= 1
    with ctx.models.use(entry, workspace=H3.decode_workspace((1, 24, min(T, groups * P.GROUP + 2), up_h, up_w))):
        pixels = P.decode_parts(lambda z: H3.decode_video(entry.module, z, check=ctx.check_cancelled), out, groups)
    result = P.crop(pixels, grid, crop_to).contiguous()
    ctx.log.info("TaoMate-RefVSR: %d frames %dx%d", result.shape[0], result.shape[2], result.shape[1])
    return {"video": g.VideoValue(frames=result, fps=float(H3.FPS), audio=video.audio, fps_num=H3.FPS, fps_den=1)}
