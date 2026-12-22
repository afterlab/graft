# SPDX-License-Identifier: Apache-2.0
"""ObsSplat nodes: load the model, upscale a video in space (x2 to x8) and time (any instant between two frames).

ObsSplat (latrixlabs/obs-splat, Apache-2.0) is a 20.21M-parameter continuous space-time super-resolution model for camera footage: RAFT
flow, an RVRT-128 encoder with IART alignment, B-spline sub-pixel trajectories and visibility per input pixel, the observed colours
splatted onto the target grid in strict IEEE FP32, set fusion, a FiLM decoder with a learned residual and a learned scale head above x4.
Graft runs the release's pure-PyTorch backend (its Triton, Gluon and C++ kernels are speed only).
"""

from __future__ import annotations

from pathlib import Path

import graft as g
import torch
from graft import In, Out

from graft_core.toolkit.sampling import unread_settings
from graft_restore.obssplat import loaders, runtime

MODEL = "Model<obssplat>"
CATEGORY = "restore/obssplat"
SCENE_CUTS = ("auto", "on", "off")
GROUP_BYTES = 8 << 30  # output frames of a window stitched together, at most (the release's figure; on the card an eighth of its free memory)

g.arch_spec(loaders.ARCH, "ObsSplat")
g.category_label(CATEGORY, "ObsSplat")
g.model_rule("diffusion_model", arch=loaders.ARCH, description="ObsSplat space-time video super-resolution (20.21M)",
             tensors=[{"name": "flow.raft.feature_encoder.convnormrelu.0.weight"}, {"name": "encoder.rvrt.deform_align.backward_1.implicit.q.weight"},
                      {"name": "fusion.embed.0.weight"}, {"name": "decoder.inp.weight"}])
g.model_rule("lora", arch=loaders.ARCH, description="ObsSplat LoRA adapter (decoder)", tensors=[{"name": "decoder.inp.lora_A"}])
g.model_rule("lora", arch=loaders.ARCH, description="ObsSplat LoRA adapter (attention)",
             tensors=[{"name": "encoder.rvrt.deform_align.backward_1.proj_q.lora_A"}])
g.declare_model(id="obssplat", title="ObsSplat (space-time video super-resolution)", kind="diffusion_model", arch=loaders.ARCH,
                license={"name": "apache-2.0", "url": "https://huggingface.co/LatrixLabs/obs-splat"},
                huggingface={"repo": "LatrixLabs/obs-splat", "revision": "42b60889b4fcce9ecf310da9869c02491170eeb8", "patterns": ["obssplat.safetensors"]},
                files=[{"path": "obssplat.safetensors", "size": 80977916, "sha256": "763b6d82bf82c78ec9df4a08ccf6b4e95ef1f1767ed495e1779fff94671695cf"}])


@g.node(
    id="LoadObsSplatModel",
    version="1.0",
    title="Load ObsSplat model",
    category="loaders/restore",
    keywords=["obssplat", "video upscale", "video super resolution", "space-time", "frame interpolation", "load diffusion model", "UNETLoader"],
    description="Read the ObsSplat file (obssplat.safetensors: format obssplat v1, the model's configuration in its metadata). The "
                "weights are float32; on a GPU the encoder, heads, fusion and decoder compute in bf16 and the geometry and the splat in "
                "strict float32, as the release does.",
    inputs=[In("file", "ModelFile<diffusion_model>", widget=g.w.model("diffusion_model", loaders.ARCH)), g.residency_input()],
    outputs=[Out("model", MODEL)],
    device="cpu",
    cache="memory",
)
def load_obssplat_model(ctx: g.Context, *, file, residency: str = "auto") -> dict:
    path = Path(ctx.resolve_model(file))
    descriptor = g.with_residency(loaders.describe(path, ref=file), residency)
    c = descriptor["config"]
    ctx.log.info("%s: ObsSplat %s, features %d, decoder %d x %d, scale head %s", path.name, descriptor.get("release") or "", c["feat_ch"],
                 c["decoder_blocks"], c["decoder_width"], c["scale_head"])
    return {"model": g.ModelHandle(descriptor=descriptor, key=descriptor["key"], arch=loaders.ARCH)}


def parse_roi(text: str, w: int, h: int) -> tuple[int, int, int, int] | None:
    """`x0, y0, x1, y1` as 0..1 fractions of the frame (all four at most 1) or in pixels -> the LR box (y0, x0, y1, x1); empty: None."""
    text = (text or "").strip()
    if not text:
        return None
    try:
        values = [float(v) for v in text.replace(";", ",").split(",") if v.strip()]
    except ValueError as err:
        raise g.UserError(f"roi must be four numbers x0, y0, x1, y1, got {text!r}") from err
    if len(values) != 4:
        raise g.UserError(f"roi must be four numbers x0, y0, x1, y1, got {text!r}")
    if all(0.0 <= v <= 1.0 for v in values):
        values = [values[0] * w, values[1] * h, values[2] * w, values[3] * h]
    x0, y0 = max(0, int(values[0])), max(0, int(values[1]))
    x1, y1 = min(w, round(values[2])), min(h, round(values[3]))
    if x1 - x0 < 2 or y1 - y0 < 2:
        raise g.UserError(f"roi {text!r} is empty or outside the {w}x{h} frame")
    return y0, x0, y1, x1


def quantize(chunk: torch.Tensor) -> torch.Tensor:
    """Float RGB `[n, 3, H, W]` in 0..1 -> uint8 `[n, H, W, 3]` on the CPU, rounded half up as the release writes its frames."""
    return chunk.clamp(0, 1).mul(255).add(0.5).floor().to(torch.uint8).permute(0, 2, 3, 1).cpu()


def _card_memory(device: torch.device) -> tuple[int | None, int | None]:
    """Free bytes on the card (what torch holds unused counts as free) and its size; (None, None) off a GPU."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return None, None
    free, total = torch.cuda.mem_get_info(device)
    return int(free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)), int(total)


def _card_is_full(err: Exception) -> bool:
    return g.is_out_of_memory(err) and not isinstance(err, MemoryError) and "can't allocate memory" not in str(err)


@g.node(
    id="ObsSplatUpscaleVideo",
    version="1.0",
    title="ObsSplat upscale video",
    category=CATEGORY,
    keywords=["obssplat", "video upscale", "video super resolution", "space-time", "frame interpolation", "slow motion", "8x", "4x", "2x",
              "license plate", "camera footage"],
    description="Upscale a video x2, x4, x6 or x8 and, with time above 1, add frames between its frames (T frames give (T - 1) x time + 1 "
                "at the frame rate x time) with ObsSplat. The core grid is x4: x2 is its bicubic reduction, x6 and x8 its learned "
                "refinement. Long clips go through in windows of 20 frames, large frames in overlapping tiles sized from the free card "
                "memory. A hard cut between shots (auto: when time is above 1) holds the frames on both sides instead of blending them. "
                "The sound is kept. Upscaled text and faces are a reconstruction, not a recording.",
    inputs=[
        In("model", MODEL), In("video", "Video"),
        In("scale", "Int", default=4, min=2, max=8, step=2, description="Spatial factor: 2, 4, 6 or 8."),
        In("time", "Int", default=1, min=1, max=8, description="Temporal factor: output frames per input frame interval (1 = the same frame "
           "rate; 2, 4 and 8 are the usual choices)."),
        In("scene_cuts", "String", default="auto", choices=list(SCENE_CUTS), description="Split at hard cuts and hold the frames across "
           "them instead of blending two shots: auto = on when time is above 1."),
        In("tile", "Int", default=0, min=0, max=1024, step=16, description="Tile size in input pixels (with 32 px overlap and 16 px of "
           "context); 0 = the largest that fits the free card memory (up to 448)."),
        In("roi", "String", default="", widget=g.w.bbox(single=True), advanced=True, label="Region",
           description="Only this region of the frame: x0, y0, x1, y1 as 0..1 fractions (or input pixels); empty = the whole frame. The "
                       "output is the region's size x scale."),
        In("lora", "ModelFile<lora>", optional=True, advanced=True, label="LoRA", widget=g.w.model("lora", loaders.ARCH),
           description="An ObsSplat LoRA adapter (.lora.safetensors of the obssplat_lora format) merged into the weights in float32."),
        In("lora_strength", "Float", default=1.0, min=-4.0, max=4.0, step=0.05, advanced=True, label="LoRA strength"),
        In("exposure", "Float", default=0.0, min=0.0, max=1.0, step=0.05, advanced=True,
           description="The fraction of the frame interval the shutter was open, when known (1/60 s at 30 fps = 0.5); 0 = unknown."),
    ],
    outputs=[Out("video", "Video")],
    device="gpu", models=["model"], chain=True,
    cache="disk",
)
def obssplat_upscale_video(ctx: g.Context, *, model, video, scale, time, scene_cuts, tile, roi, lora=None, lora_strength=1.0,
                           exposure=0.0) -> dict:
    unread_settings(ctx, model)
    if video.frames is None:
        raise g.UserError("this video is not loaded into memory; load its frames first (Load video)")
    scale, time = int(scale), int(time)
    if scale not in (2, 4, 6, 8):
        raise g.UserError(f"scale must be 2, 4, 6 or 8, got {scale}")
    if time < 1:
        raise g.UserError(f"time must be at least 1, got {time}")
    if scene_cuts not in SCENE_CUTS:
        raise g.UserError(f"scene_cuts must be one of {list(SCENE_CUTS)}, got {scene_cuts!r}")
    frames = video.frames
    if frames.ndim != 4 or frames.shape[0] < 2:
        raise g.UserError("ObsSplat needs a video of at least two frames")
    count, h, w = int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2])
    box = parse_roi(roi, w, h)
    handle = model
    if lora is not None:
        lora_path = Path(ctx.resolve_model(lora))
        descriptor = loaders.with_lora(model.descriptor, lora_path, float(lora_strength), lora.sha256 or str(lora_path))
        handle = g.ModelHandle(descriptor=descriptor, key=descriptor["key"], arch=loaders.ARCH)
    entry = ctx.models.materialize(handle)
    total = (count - 1) * time + 1
    out: list[torch.Tensor] = []
    done = 0

    def emit(chunk: torch.Tensor) -> None:
        nonlocal done
        out.append(chunk)
        done += len(chunk)
        ctx.check_cancelled()
        ctx.progress(min(done, total), total, "ObsSplat")

    with ctx.models.use(entry), torch.inference_mode(), runtime.strict_fp32():
        net = entry.module
        device = torch.device(ctx.device) if ctx.device is not None else torch.device("cpu")  # the task's device (weights may stream)
        lr = frames[..., :3]
        lr = (lr.float() / 255.0 if lr.dtype == torch.uint8 else lr.float()).clamp(0, 1)
        cuts = scene_cuts == "on" or (scene_cuts == "auto" and time > 1)
        spans = runtime.shots(runtime.luma_diffs(lr.permute(0, 3, 1, 2))) if cuts else [(0, count)]
        eh, ew = (box[2] - box[0], box[3] - box[1]) if box else (h, w)
        free, card = _card_memory(device)
        plan = runtime.memory_plan(eh, ew, scale, free, card, tile=int(tile), group_bytes=GROUP_BYTES)
        size, budget, group = plan.tile, plan.budget, plan.group
        stitch = device if plan.stitch_on_card else torch.device("cpu")
        before, after = runtime.hold_counts(time)
        ctx.log.info("ObsSplat x%d, time x%d: %d frames %dx%d%s, %d shot(s), tile %d", scale, time, count, w, h,
                     f", region {box[3] - box[1]}x{box[2] - box[0]}" if box else "", len(spans), size)
        e = None if not float(exposure) else torch.tensor([[float(exposure), 1.0]], device=device).expand(count, 2)
        last = None
        for a, b in spans:
            shot = lr[a:b].permute(0, 3, 1, 2).to(device)
            single = len(shot) == 1
            if single:  # a one-frame shot between two cuts: a still pair, its first frame kept
                shot = shot.expand(2, -1, -1, -1)
            shot_e = None if e is None else e[a:b].expand(len(shot), 2) if single else e[a:b]
            sizes = [size, *[t for t in runtime.TILE_CANDIDATES if t < size]] if free is not None else [size]
            for attempt, tsize in enumerate(sizes, 1):
                try:
                    kwargs = dict(tile=tsize, budget=budget, on_window=ctx.check_cancelled, stitch_device=stitch, group=group)
                    chunks = (runtime.roi_video(net, shot, box, scale, time, shot_e, **kwargs) if box
                              else runtime.tiled_video(net, shot, scale, time, shot_e, **kwargs))
                    produced = []
                    for c in chunks:
                        produced.append(quantize(c))
                        ctx.check_cancelled()
                        ctx.progress(min(done + sum(len(p) for p in produced), total), total, "ObsSplat")
                    break
                except Exception as err:
                    if attempt == len(sizes) or not _card_is_full(err):
                        raise
                    ctx.log.warning("ObsSplat: tile %d needs more card memory than is free: trying %d", tsize, sizes[attempt])
                    torch.cuda.empty_cache()
            first = produced[0][:1]
            if last is not None and time > 1:
                hold = [last.expand(before, -1, -1, -1)] if before else []
                hold += [first.expand(after, -1, -1, -1)] if after else []
                if hold:
                    emit(torch.cat(hold))
            if single:
                produced = [first]
            for chunk in produced:
                emit(chunk)
            last = produced[-1][-1:]
            del shot
    result = torch.cat(out)
    if len(result) != total:
        raise RuntimeError(f"ObsSplat made {len(result)} frames, {total} were expected")
    fps = float(video.fps) * time
    exact = bool(video.fps_num and video.fps_den)
    return {"video": g.VideoValue(frames=result.contiguous(), fps=fps, audio=video.audio, fps_num=video.fps_num * time if exact else None,
                                  fps_den=video.fps_den if exact else None)}
