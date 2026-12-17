"""Plumbing shared by the preprocessors (contract section 4.1).

Every preprocessor takes `image` and `resolution` (the short side the annotator runs at; 0 = the input size),
returns `map` (an RGB image of the input's size and batch) and may run on the CPU or the GPU (`device`).
Annotator weights are `ModelFile<annotator>` inputs: safetensors, or torch (pickle) files read weights-only when
they allow it and with the full unpickler otherwise (no approval, one Info line), and the built network
is a model-manager entry keyed by the file, so it is kept, moved and offloaded like every other model.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import graft as g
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
    return In(name, "ModelFile<annotator>", widget=g.w.model("annotator"), description=description)


def check_resolution(resolution: int) -> int:
    if resolution < 0 or resolution > MAX_RESOLUTION:
        raise g.UserError(f"resolution must be within 0..{MAX_RESOLUTION}, got {resolution}")
    return int(resolution)


def frames_u8(image: Any) -> np.ndarray:
    """An image input as `[B, H, W, 3]` uint8 RGB (rounded, clamped)."""
    t = rgb_of(image).detach().cpu().clamp(0.0, 1.0)
    return (t * 255.0).round().to(torch.uint8).numpy()


def map_value(gray: np.ndarray) -> g.ImageValue:
    """`[B, H, W]` float 0..1 (or uint8) -> an RGB map image value."""
    gt = torch.from_numpy(np.ascontiguousarray(gray))
    gt = gt.float().div_(255.0) if gt.dtype == torch.uint8 else gt.float()
    return g.ImageValue(gt.clamp_(0.0, 1.0).unsqueeze(-1).expand(*gt.shape, 3).contiguous())


def rgb_map_value(frames: np.ndarray) -> g.ImageValue:
    """`[B, H, W, 3]` uint8 -> an image value."""
    return g.ImageValue(torch.from_numpy(np.ascontiguousarray(frames)).float().div_(255.0))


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
              ctx: g.Context | None = None, activity: str = "preprocess") -> np.ndarray:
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


def torch_device(ctx: g.Context, choice: str) -> torch.device:
    """The device a torch annotator runs on: `auto` = the worker's device, `gpu` must exist, `cpu` always works."""
    if choice not in DEVICES:
        raise g.UserError(f"device must be one of {DEVICES}, got {choice!r}")
    have = ctx.device is not None and torch.device(ctx.device).type != "cpu"
    if choice == "cpu" or (choice == "auto" and not have):
        return torch.device("cpu")
    if not have:
        raise g.UserError("device is gpu but this worker has no GPU; use auto or cpu")
    return torch.device(ctx.device)


def load_pickle(path: Path) -> Any:
    """A torch file: weights-only when it allows that, else the full unpickler (one Info line, no approval)."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:  # noqa: BLE001 - torch raises several types when a file holds more than plain weights
        pass
    logging.getLogger("graft.node").info("%s holds more than plain weights: loading it as a full pickle", path.name)
    return torch.load(path, map_location="cpu", weights_only=False)


def read_weights(path: Path) -> dict[str, torch.Tensor]:
    """A state dict of tensors from a safetensors or torch (pickle) file."""
    try:
        if path.suffix.lower() == ".safetensors":
            from safetensors.torch import load_file

            raw: Any = load_file(str(path))
        else:
            raw = load_pickle(path)
    except Exception as exc:  # noqa: BLE001
        raise g.ModelLoadError(f"{path.name} cannot be read ({type(exc).__name__}: {str(exc)[:160]})") from exc
    if isinstance(raw, torch.nn.Module):
        raw = raw.state_dict()
    for key in ("state_dict", "model", "params"):
        if isinstance(raw, dict) and isinstance(raw.get(key), dict):
            raw = raw[key]
            break
    if not isinstance(raw, dict) or not raw or not all(isinstance(v, torch.Tensor) for v in raw.values()):
        raise g.ModelLoadError(f"{path.name} does not hold a plain state dict of tensors")
    return {(k[7:] if k.startswith("module.") else k): v for k, v in raw.items()}


def annotator_path(ctx: g.Context, ref: g.ModelFileRef) -> Path:
    path = Path(ctx.resolve_model(ref))
    if not path.is_file():
        raise g.UserError(f"annotator file {ref.name or path.name} was not found")
    return path


def manager_entry(ctx: g.Context, ref: g.ModelFileRef, tag: str, build: Callable[[Path], Any], *, extra: str = "",
                  residency: str = "auto", **kw: Any):
    """The model-manager entry of an annotator file: `build(path)` runs on first use only. `tag` names the
    network family (the same file read as another family is another entry), `extra` any load option, `kw` the manager's own."""
    path = annotator_path(ctx, ref)
    key = blake3("\0".join(("graft_control.annotator", tag, file_hash(path, ref.sha256), extra)).encode()).hexdigest()
    return ctx.models.get(key, load=lambda: build(path), label=ref.name or path.name, arch=ARCH, residency=residency, **kw)
