"""InterpolateFrames: more frames between the frames of a Video with RIFE (4.25, 4.26, heavy, lite) or FILM."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import graft as g
import torch
import torch.nn.functional as F
from graft import In, Out

from graft_core.loading.pickled import load_pickled, unreadable
from graft_media.interp import film, rife

ARCH = "frame_interp"
# The names build_network tells the two networks apart by: without a rule the files are listed as unknown and fill no slot.
g.model_rule(ARCH, subtype="rife", prefixes=["module."], description="RIFE 4.25 / 4.26 frame interpolation",
             tensors=[{"name": "blocks.0.conv0.*"}, {"name": "encode.cnn*"}])
g.model_rule(ARCH, subtype="film", prefixes=["module."], description="FILM frame interpolation", tensors=[{"name": "extract.extract_sublevels.*"}])
MAX_PAIR_BATCH = 4
EPS = 1e-4


def read_state(path: Path) -> dict[str, torch.Tensor]:
    if path.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file

        try:
            raw = load_file(str(path))
        except Exception as exc:  # noqa: BLE001 - safetensors raises its own error types
            raise unreadable(path.name, exc) from exc
    else:
        raw = load_pickled(path)
    if isinstance(raw, dict) and isinstance(raw.get("state_dict"), dict):
        raw = raw["state_dict"]
    if not isinstance(raw, dict) or not raw or not all(isinstance(v, torch.Tensor) for v in raw.values()):
        raise g.ModelLoadError(f"{path.name} does not hold a plain state dict of tensors")
    return {(k[7:] if k.startswith("module.") else k): v for k, v in raw.items()}


def build_network(path: Path, name: str) -> torch.nn.Module:
    """FILM or RIFE, told apart by the layer names; sizes come from the tensors."""
    sd = read_state(path)
    try:
        if any(k.startswith("extract.extract_sublevels.") for k in sd):
            return film.FilmNet.from_state_dict({k: v.float() for k, v in sd.items()})
        if any(k.startswith("blocks.0.conv0.") for k in sd) and any(k.startswith("encode.cnn") for k in sd):
            return rife.IFNet.from_state_dict({k: v.float() for k, v in sd.items()})
    except (RuntimeError, KeyError, ValueError) as exc:
        raise g.ModelLoadError(f"{name}: not a supported RIFE or FILM file ({str(exc)[:160]})") from exc
    raise g.Unsupported(f"{name} is not a RIFE (4.25 / 4.26 layout) or FILM interpolation file")


def pad_multiple(net: torch.nn.Module) -> int:
    return film.PAD_MULTIPLE if isinstance(net, film.FilmNet) else rife.PAD_MULTIPLE


def output_times(count: int, fps: float, multiplier: int, target_fps: float) -> tuple[list[float], float]:
    """Output frame times in source-frame units, and the output frame rate."""
    if target_fps > 0:
        n = int(math.floor((count - 1) * target_fps / fps + EPS)) + 1
        return [j * fps / target_fps for j in range(n)], float(target_fps)
    return [j / multiplier for j in range((count - 1) * multiplier + 1)], fps * multiplier


def scene_cuts(frames: torch.Tensor, threshold: float) -> list[bool]:
    """Per consecutive pair: the mean absolute difference of 64x64 grey thumbnails exceeds the threshold."""
    if threshold <= 0:
        return [False] * (frames.shape[0] - 1)
    thumbs = []
    for f in frames:
        x = f[..., :3].float().permute(2, 0, 1).unsqueeze(0)
        thumbs.append(F.adaptive_avg_pool2d(x, 64).mean(1))
    return [float((thumbs[i + 1] - thumbs[i]).abs().mean()) > threshold for i in range(len(thumbs) - 1)]


def to_float(frames: torch.Tensor) -> torch.Tensor:
    return frames[..., :3].float() / 255.0 if frames.dtype == torch.uint8 else frames[..., :3].float()


def mid_frames(net: torch.nn.Module, a: torch.Tensor, b: torch.Tensor, ts: list[float], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """The frames at times `ts` between a and b ([H, W, 3] floats): [len(ts), H, W, 3] on the CPU."""
    h, w = a.shape[0], a.shape[1]
    m = pad_multiple(net)
    ph, pw = (-h) % m, (-w) % m
    pair = torch.stack([a, b]).permute(0, 3, 1, 2).to(device, dtype)
    if ph or pw:
        pair = F.pad(pair, (0, pw, 0, ph), mode="replicate")
    out = []
    for i in range(0, len(ts), MAX_PAIR_BATCH):
        chunk = ts[i:i + MAX_PAIR_BATCH]
        t = torch.tensor(chunk, device=device, dtype=dtype)
        r = net(pair[0:1].expand(len(chunk), -1, -1, -1), pair[1:2].expand(len(chunk), -1, -1, -1), t)
        out.append(r[:, :, :h, :w].float().clamp(0, 1).permute(0, 2, 3, 1).cpu())
    return torch.cat(out)


@g.node(
    id="InterpolateFrames",
    version="1.0",
    title="Interpolate frames",
    category="video",
    keywords=["rife", "film", "frame interpolation", "slow motion", "more frames", "fps", "smooth"],
    description="Add in-between frames to a video with RIFE (4.25, 4.26, heavy and lite files) or FILM; the network is read from the file. "
                "The multiplier (2 = one new frame between each pair) or a target frame rate sets the new rate, which Save video writes. "
                "A cut between two shots (a large change between neighbours, see scene_change_threshold) repeats the nearer frame instead of blending. "
                "Audio passes through unchanged.",
    inputs=[
        In("video", "Video"),
        In("model", "ModelFile<frame_interp>", widget=g.w.model("frame_interp"), description="A RIFE or FILM file."),
        In("multiplier", "Int", default=2, min=1, max=16, step=1, description="Output frame rate = input rate x multiplier (2, 4 and 8 are the usual choices). Ignored when target_fps is set."),
        In("target_fps", "Float", label="Target FPS", default=0.0, min=0.0, max=1000.0, advanced=True,
           description="Resample to this frame rate instead (frames are placed at their exact times); 0 = use the multiplier."),
        In("scene_change_threshold", "Float", default=0.3, min=0.0, max=1.0, step=0.01, advanced=True,
           description="Mean difference (0..1) between neighbouring frames above which they are treated as a cut; 0 turns detection off."),
        g.residency_input(),
    ],
    outputs=[Out("video", "Video")],
    device="gpu", models=["model"],
)
def interpolate_frames(ctx: g.Context, *, video, model, multiplier, target_fps, scene_change_threshold, residency: str = "auto") -> dict:
    if video.frames is None:
        raise g.UserError("this video is not loaded into memory; load its frames first")
    frames = video.frames
    if frames.ndim != 4 or frames.shape[0] < 2:
        raise g.UserError("interpolation needs a video of at least two frames")
    count = int(frames.shape[0])
    fps = float(video.fps)
    times, out_fps = output_times(count, fps, int(multiplier), float(target_fps))
    cuts = scene_cuts(frames, float(scene_change_threshold))

    path = Path(ctx.resolve_model(model))
    key = hashlib.sha256(f"{path.resolve()}|{path.stat().st_size}|{path.stat().st_mtime_ns}".encode()).hexdigest()
    entry = ctx.models.get(f"graft.frame_interp:{model.sha256 or key}", load=lambda: build_network(path, model.name or path.name),
                           label=model.name or path.name, arch=ARCH, residency=residency)
    device = torch.device(ctx.device)
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    # Group the output times by the source pair they fall in; whole-number times copy a source frame.
    plan: list[tuple[int, float]] = []
    for t in times:
        i = min(int(math.floor(t + EPS)), count - 1)
        frac = t - i
        if frac < EPS:
            plan.append((i, 0.0))
        elif i >= count - 1:
            plan.append((count - 1, 0.0))
        elif cuts[i]:
            plan.append((i if frac < 0.5 else i + 1, 0.0))
        else:
            plan.append((i, min(frac, 1.0)))
    wanted: dict[int, list[float]] = {}
    for i, frac in plan:
        if frac > 0:
            wanted.setdefault(i, []).append(frac)

    h, w = frames.shape[1], frames.shape[2]
    out_dtype = frames.dtype if frames.dtype.is_floating_point else torch.float16
    result = torch.empty((len(plan), h, w, 3), dtype=out_dtype)
    made: dict[tuple[int, float], torch.Tensor] = {}
    with ctx.models.use(entry, device=device), torch.inference_mode():
        entry.module.to(dtype)
        done = 0
        for i, ts in wanted.items():
            ctx.check_cancelled()
            ctx.progress(done, len(wanted), "interpolate")
            frames_t = mid_frames(entry.module, to_float(frames[i]), to_float(frames[i + 1]), ts, device, dtype)
            for t, f in zip(ts, frames_t):
                made[(i, t)] = f
            done += 1
        ctx.progress(len(wanted), len(wanted), "interpolate")
    for j, (i, frac) in enumerate(plan):
        if frac > 0:
            result[j] = made.pop((i, frac)).to(out_dtype)
        else:
            result[j] = to_float(frames[i]).to(out_dtype)
    if frames.dtype == torch.uint8:
        result = result.float()
    return {"video": g.VideoValue(frames=result, fps=float(out_fps), audio=video.audio)}
