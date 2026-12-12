"""Plumbing shared by the preprocessors (contract section 4.1).

Every preprocessor takes `image` and `resolution` (the short side the annotator runs at; 0 = the input size),
returns `map` (an RGB image of the input's size and batch) and may run on the CPU or the GPU (`device`).
Annotator weights are `ModelFile<annotator>` inputs: plain state dicts are read with
`torch.load(weights_only=True)` (anything that needs code is refused) or safetensors, and the built network
is a model-manager entry keyed by the file, so it is kept, moved and offloaded like every other model.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import graft as lx
import numpy as np
import torch
from blake3 import blake3
from graft import In

from graft_control.loaders.controlnet import file_hash
from graft_core.image.tensors import rgb_of

DEVICES = ["auto", "gpu", "cpu"]
MAX_RESOLUTION = 16384
ARCH = "annotator"


def image_input() -> In:
    return In("image", "Image")


def resolution_input(default: int = 1024) -> In:
    return In("resolution", "Int", default=default, min=0, max=MAX_RESOLUTION, step=8,
              description="Short side the annotator runs at; 0 = input size. The map is resized back to the input size.")


def device_input(description: str = "auto uses the GPU when there is one.") -> In:
    return In("device", "String", default="auto", choices=DEVICES, advanced=True, description=description)


def model_input(name: str, description: str) -> In:
    return In(name, "ModelFile<annotator>", widget=lx.w.model("annotator"), description=description)


def check_resolution(resolution: int) -> int:
    if resolution < 0 or resolution > MAX_RESOLUTION:
        raise lx.UserError(f"resolution must be within 0..{MAX_RESOLUTION}, got {resolution}")
    return int(resolution)


def frames_u8(image: Any) -> np.ndarray:
    """An image input as `[B, H, W, 3]` uint8 RGB (rounded, clamped)."""
    t = rgb_of(image).detach().cpu().clamp(0.0, 1.0)
    return (t * 255.0).round().to(torch.uint8).numpy()


def map_value(gray: np.ndarray) -> lx.ImageValue:
    """`[B, H, W]` float 0..1 (or uint8) -> an RGB map image value."""
    g = torch.from_numpy(np.ascontiguousarray(gray))
    g = g.float().div_(255.0) if g.dtype == torch.uint8 else g.float()
    return lx.ImageValue(g.clamp_(0.0, 1.0).unsqueeze(-1).expand(*g.shape, 3).contiguous())


def rgb_map_value(frames: np.ndarray) -> lx.ImageValue:
    """`[B, H, W, 3]` uint8 -> an image value."""
    return lx.ImageValue(torch.from_numpy(np.ascontiguousarray(frames)).float().div_(255.0))


def work_size(h: int, w: int, resolution: int, multiple: int = 1) -> tuple[int, int]:
    """`(height, width)` with the short side at `resolution` (0 = the input size), rounded to `multiple`."""
    s = 1.0 if resolution <= 0 else resolution / min(h, w)
    nh, nw = h * s, w * s
    if multiple > 1:
        nh, nw = round(nh / multiple) * multiple, round(nw / multiple) * multiple
    return max(multiple, round(nh)), max(multiple, round(nw))


def resize(img: np.ndarray, height: int, width: int) -> np.ndarray:
    """cv2 resize with the interpolation that suits the direction (area when shrinking, cubic when growing)."""
    h, w = img.shape[:2]
    if (h, w) == (height, width):
        return img
    shrink = height * width < h * w
    return cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_CUBIC)


def per_frame(frames: np.ndarray, resolution: int, fn: Callable[[np.ndarray], np.ndarray], *, multiple: int = 1,
              ctx: lx.Context | None = None, activity: str = "preprocess") -> np.ndarray:
    """Run `fn` on every frame resized to the working size; `fn` takes `[h, w, 3]` uint8 and returns `[h, w]` float
    0..1; the result is resized back to the frame's size. Returns `[B, H, W]` float32."""
    out = []
    for i, frame in enumerate(frames):
        if ctx is not None:
            ctx.check_cancelled()
            ctx.progress(i, len(frames), activity)
        h, w = frame.shape[:2]
        nh, nw = work_size(h, w, resolution, multiple)
        res = fn(resize(frame, nh, nw)).astype(np.float32)
        out.append(np.clip(resize(res, h, w), 0.0, 1.0))
    if ctx is not None:
        ctx.progress(len(frames), len(frames), activity)
    return np.stack(out)


def torch_device(ctx: lx.Context, choice: str) -> torch.device:
    """The device a torch annotator runs on: `auto` = the worker's device, `gpu` must exist, `cpu` always works."""
    if choice not in DEVICES:
        raise lx.UserError(f"device must be one of {DEVICES}, got {choice!r}")
    have = ctx.device is not None and torch.device(ctx.device).type != "cpu"
    if choice == "cpu" or (choice == "auto" and not have):
        return torch.device("cpu")
    if not have:
        raise lx.UserError("device is gpu but this worker has no GPU; use auto or cpu")
    return torch.device(ctx.device)


def read_weights(path: Path) -> dict[str, torch.Tensor]:
    """A plain state dict of tensors: safetensors, or a torch file read with `weights_only=True`. A pickle that
    needs code (a custom class, a callable) is refused with a message saying so; nothing is ever unpickled in full."""
    try:
        if path.suffix.lower() == ".safetensors":
            from safetensors.torch import load_file

            raw: Any = load_file(str(path))
        else:
            raw = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001 - torch raises several types for a refused pickle
        hit = re.search(r"(Unsupported (?:global|operand)[^\n]{0,120})", str(exc))
        reason = hit.group(1) if hit else type(exc).__name__
        raise lx.ModelLoadError(
            f"{path.name} was refused: it is not a weights-only file ({reason}). "
            "Files that need code to load are never executed; use a safetensors or plain state-dict file."
        ) from exc
    for key in ("state_dict", "model", "params"):
        if isinstance(raw, dict) and isinstance(raw.get(key), dict):
            raw = raw[key]
            break
    if not isinstance(raw, dict) or not raw or not all(isinstance(v, torch.Tensor) for v in raw.values()):
        raise lx.ModelLoadError(f"{path.name} does not hold a plain state dict of tensors")
    return {(k[7:] if k.startswith("module.") else k): v for k, v in raw.items()}


def annotator_path(ctx: lx.Context, ref: lx.ModelFileRef) -> Path:
    path = Path(ctx.resolve_model(ref))
    if not path.is_file():
        raise lx.UserError(f"annotator file {ref.name or path.name} was not found")
    return path


def manager_entry(ctx: lx.Context, ref: lx.ModelFileRef, tag: str, build: Callable[[Path], Any], *, extra: str = "",
                  residency: str = "auto"):
    """The model-manager entry of an annotator file: `build(path)` runs on first use only. `tag` names the
    network family (the same file read as another family is another entry), `extra` any load option."""
    path = annotator_path(ctx, ref)
    key = blake3("\0".join(("graft_control.annotator", tag, file_hash(path, ref.sha256), extra)).encode()).hexdigest()
    return ctx.models.get(key, load=lambda: build(path), label=ref.name or path.name, arch=ARCH, residency=residency)
