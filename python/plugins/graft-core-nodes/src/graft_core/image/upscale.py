"""LoadUpscaleModel and UpscaleWithModel: spandrel image models, weights-only loading, tiled inference with feathered blending."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

import graft as g
import torch
from graft import In, Out

from graft_core.image.tensors import check_side, compute_device, rgb_of

KIND = "graft.core.upscale_model"
_WRAPPERS = ("params_ema", "params", "state_dict", "model", "net_g", "g_ema")
MIN_TILE = 64
_LOG = logging.getLogger("graft.node")


def load_pickle(path: Path) -> Any:
    """A torch file: weights-only when it allows that, else the full unpickler (one Info line, no approval)."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:  # noqa: BLE001 - torch raises several types when a file holds more than plain weights
        pass
    _LOG.info("%s holds more than plain weights: loading it as a full pickle", path.name)
    return torch.load(path, map_location="cpu", weights_only=False)


def read_state_dict(path: Path) -> dict[str, torch.Tensor]:
    """The state dict of a safetensors or torch (pickle) file."""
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
    for key in _WRAPPERS:
        if isinstance(raw, dict) and isinstance(raw.get(key), dict):
            raw = raw[key]
            break
    if not isinstance(raw, dict) or not raw or not all(isinstance(v, torch.Tensor) for v in raw.values()):
        raise g.ModelLoadError(f"{path.name} does not hold a plain state dict of tensors")
    return {(k[7:] if k.startswith("module.") else k): v for k, v in raw.items()}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Upscaler(torch.nn.Module):
    """The spandrel network as a module the model manager can move; `__call__` pads to the model's size
    requirements and trims the result."""

    def __init__(self, descriptor: Any):
        super().__init__()
        self.net = descriptor.model
        self.descriptor = descriptor

    @property
    def scale(self) -> int:
        return int(self.descriptor.scale)

    def prepare(self, device: torch.device) -> torch.dtype:
        """Choose and apply the compute dtype: half precision on an accelerator when the architecture allows it."""
        d = self.descriptor
        dtype = torch.float16 if device.type == "cuda" and d.supports_half else torch.float32
        if next(self.net.parameters()).dtype != dtype:
            self.net.to(dtype)
        return dtype

    @torch.inference_mode()
    def run(self, x: torch.Tensor) -> torch.Tensor:
        return self.descriptor(x)


@g.opaque(KIND)
class UpscaleModel:
    """An image upscaling network: its weights (a plain state dict) and a name. It crosses processes as that
    tensor bundle; the network itself is built (and kept by the model manager) on first use."""

    def __init__(self, state: dict[str, torch.Tensor], name: str, sha256: str, residency: str = "auto"):
        self.state, self.name, self.sha256, self.residency = state, name, sha256, g.residency_of(residency)
        self._probe: dict[str, Any] | None = None

    @property
    def key(self) -> str:
        return f"graft.upscale:{self.sha256}"

    def build(self) -> Upscaler:
        from spandrel import ModelLoader

        try:
            descriptor = ModelLoader().load_from_state_dict(self.state)
        except Exception as exc:  # noqa: BLE001 - spandrel raises its own error types
            raise g.ModelLoadError(f"{self.name}: not a supported upscaling architecture ({exc})") from exc
        if getattr(descriptor, "purpose", "SR") not in ("SR", "Restoration", "FaceSR"):
            raise g.Unsupported(f"{self.name} is not an image-to-image model (purpose {descriptor.purpose})")
        if descriptor.input_channels != 3 or descriptor.output_channels != 3:
            raise g.Unsupported(f"{self.name} takes {descriptor.input_channels} and returns {descriptor.output_channels} channels; only 3 -> 3 is supported")
        return Upscaler(descriptor.eval())

    def to_bundle(self) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        return dict(self.state), {"name": self.name, "sha256": self.sha256, "residency": self.residency}

    @classmethod
    def from_bundle(cls, tensors: dict[str, torch.Tensor], meta: dict[str, Any]) -> "UpscaleModel":
        return cls(dict(tensors), str(meta.get("name", "")), str(meta.get("sha256", "")), str(meta.get("residency", "auto")))


@g.node(
    id="LoadUpscaleModel",
    version="1.0",
    title="Load upscale model",
    category="loaders/upscale-model",
    keywords=["UpscaleModelLoader", "esrgan", "real-esrgan", "swinir", "upscaler loader"],
    description="Read an image upscaling model (ESRGAN family, SwinIR, and the other architectures spandrel supports). "
                "Safetensors and pickle (.pth, .pt) files both load, with no approval.",
    inputs=[In("file", "ModelFile<upscale>", widget=g.w.model("upscale")), g.residency_input()],
    outputs=[Out("upscale_model", "Opaque<graft.core.upscale_model>")],
    device="cpu",
    cache="memory",
    comfy=g.comfy("UpscaleModelLoader", inputs={"model_name": "file"}, outputs=["upscale_model"], widgets=["file"]),
)
def load_upscale_model(ctx: g.Context, *, file, residency: str = "auto") -> dict:
    path = Path(ctx.resolve_model(file))
    model = UpscaleModel(read_state_dict(path), file.name or path.name, file.sha256 or file_sha256(path), residency)
    model.build()  # fail now, not at first use, when the architecture is unsupported
    ctx.log.info("upscale model %s (%d tensors)", model.name, len(model.state))
    return {"upscale_model": model}


def _starts(length: int, tile: int, stride: int) -> list[int]:
    """Tile origins covering `length`: as few tiles as the stride allows, spread evenly so no two nearly coincide."""
    if length <= tile:
        return [0]
    n = -(-(length - (tile - stride)) // stride)
    return [round(i * (length - tile) / (n - 1)) for i in range(n)]


def _ramp(n: int, ramp: int, lead: bool, trail: bool, device: torch.device) -> torch.Tensor:
    """1-D blend weights: rising over `ramp` samples at an inner leading edge, falling at an inner trailing edge."""
    w = torch.ones(n, device=device)
    if ramp > 0:
        r = (torch.arange(ramp, device=device, dtype=torch.float32) + 1.0) / (ramp + 1.0)
        if lead:
            w[:ramp] = torch.minimum(w[:ramp], r)
        if trail:
            w[n - ramp :] = torch.minimum(w[n - ramp :], r.flip(0))
    return w


def upscale_tiled(model: Upscaler, frame: torch.Tensor, tile: int, overlap: int, *, on_tile=None) -> torch.Tensor:
    """`frame` is `[1, 3, H, W]` on the model's device and dtype; tiles of `tile` pixels overlap by `overlap`
    and are blended with linear ramps across the overlap, so no seam shows."""
    s = model.scale
    _, _, h, w = frame.shape
    if tile <= 0 or (h <= tile and w <= tile):
        if on_tile:
            on_tile()
        return model.run(frame).float()
    overlap = min(max(overlap, 0), tile // 2)
    stride = tile - overlap
    out = torch.zeros(1, 3, h * s, w * s, device=frame.device)
    weight = torch.zeros(1, 1, h * s, w * s, device=frame.device)
    for y0 in _starts(h, tile, stride):
        for x0 in _starts(w, tile, stride):
            y1, x1 = min(y0 + tile, h), min(x0 + tile, w)
            part = model.run(frame[:, :, y0:y1, x0:x1]).float()
            ph, pw = part.shape[2:]
            wy = _ramp(ph, overlap * s, y0 > 0, y1 < h, frame.device)
            wx = _ramp(pw, overlap * s, x0 > 0, x1 < w, frame.device)
            wt = (wy[:, None] * wx[None, :])[None, None]
            out[:, :, y0 * s : y0 * s + ph, x0 * s : x0 * s + pw] += part * wt
            weight[:, :, y0 * s : y0 * s + ph, x0 * s : x0 * s + pw] += wt
            if on_tile:
                on_tile()
    return out / weight


def tile_count(h: int, w: int, tile: int, overlap: int) -> int:
    if tile <= 0 or (h <= tile and w <= tile):
        return 1
    stride = tile - min(max(overlap, 0), tile // 2)
    return len(_starts(h, tile, stride)) * len(_starts(w, tile, stride))


def release_after_use(ctx: g.Context, model: UpscaleModel) -> None:
    """An upscale model loaded with residency `unload_after_use` leaves the worker once the node that ran it is done
    (the model is an opaque value, not a handle, so the engine cannot name its entry)."""
    if model.residency == "unload_after_use":
        ctx.models.unload(model.key)
        ctx.log.info("residency unload_after_use: unloaded %s", model.name)


def upscale_image(ctx: g.Context, model: UpscaleModel, image: torch.Tensor, tile: int, overlap: int, *, progress: bool = True) -> torch.Tensor:
    """Upscale `[B, H, W, 3]` by the model's scale; on an out-of-memory error the tile halves (down to 64) and the
    frame is retried."""
    device = compute_device(ctx)
    entry = ctx.models.get(model.key, load=model.build, label=model.name, arch="upscale", residency=model.residency)
    b, h, w, _ = image.shape
    check_side(w * entry.module.scale, h * entry.module.scale, "the upscaled image")
    size = tile
    results = []
    total = b * tile_count(h, w, tile, overlap)
    done = 0
    with ctx.models.use(entry):
        net: Upscaler = entry.module
        dtype = net.prepare(device)
        for i in range(b):
            x = image[i : i + 1].permute(0, 3, 1, 2).to(device, dtype)
            while True:
                try:
                    def tick() -> None:
                        nonlocal done
                        ctx.check_cancelled()
                        done += 1
                        if progress:
                            ctx.progress(min(done, total), total, "upscale")

                    results.append(upscale_tiled(net, x, size, overlap, on_tile=tick).clamp(0.0, 1.0).permute(0, 2, 3, 1).cpu())
                    break
                except torch.OutOfMemoryError:
                    side = size if size > 0 else max(h, w)
                    if side <= MIN_TILE:
                        raise
                    size = max(MIN_TILE, side // 2)
                    ctx.log.warning("out of memory upscaling with %s; retrying with %d px tiles", model.name, size)
                    torch.cuda.empty_cache()
    return torch.cat(results)


@g.node(
    id="UpscaleWithModel",
    version="1.0",
    title="Upscale with model",
    category="image/upscale",
    keywords=["ImageUpscaleWithModel", "upscale image using model", "esrgan"],
    description="Upscale an image with an upscaling model, in overlapping tiles blended across the overlap. A tile of 0 "
                "runs the whole image at once; an out-of-memory error halves the tile and retries.",
    inputs=[
        In("upscale_model", "Opaque<graft.core.upscale_model>"),
        In("image", "Image"),
        In("tile", "Int", default=512, min=0, max=4096, step=8, description="Tile side in input pixels; 0 = no tiling."),
        In("overlap", "Int", default=32, min=0, max=512, step=8, description="Overlap between tiles, in input pixels."),
    ],
    outputs=[Out("image", "Image")],
    device="gpu", models=["upscale_model"],
    cache="disk",
    comfy=g.comfy("ImageUpscaleWithModel", inputs={"upscale_model": "upscale_model"}, outputs=["image"]),
)
def upscale_with_model(ctx: g.Context, *, upscale_model, image, tile, overlap) -> dict:
    out = upscale_image(ctx, upscale_model, rgb_of(image), tile, overlap)
    release_after_use(ctx, upscale_model)
    return {"image": g.ImageValue(out)}
