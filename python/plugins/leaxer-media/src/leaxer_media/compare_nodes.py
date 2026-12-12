"""CompareImages and CompareVideos: output nodes whose viewer shows two media side by side, wiped, differenced or onion-skinned."""

from __future__ import annotations

from pathlib import Path

import leaxer as lx
from leaxer import In, Out

from leaxer_core.image.tensors import to_pil
from leaxer_media import common


def with_view(fn, view: dict):
    """Attach the node `view` (contract 6) to the declaration; the manifest carries it from there."""
    fn.__leaxer_spec__["view"] = view
    return fn


def png_file(ctx: lx.Context, frame, role: str) -> lx.FileValue:
    img = to_pil(frame)
    path = ctx.temp_path(".png")
    img.save(path, "PNG", compress_level=1)
    return ctx.emit_file(path, "image/png", meta={"mime": "image/png", "width": img.width, "height": img.height, "role": role})


@lx.node(
    id="CompareImages",
    version="1.0",
    title="Compare images",
    category="media/compare",
    description="Show image batch A against image batch B in a compare viewer (wipe, side by side, difference or onion skin). The batches are "
                "paired by index and the shorter one repeats its last image. B is not resized: the viewer aligns both at the top left and reports a size difference.",
    inputs=[In("a", "Image"), In("b", "Image"), In("mode", "String", default="wipe", choices=["wipe", "side_by_side", "difference", "onion"])],
    outputs=[Out("a", "List<File<image/png>>"), Out("b", "List<File<image/png>>")],
    device="cpu",
    cache="none",
    output_node=True,
)
def compare_images(ctx: lx.Context, *, a, b, mode) -> dict:
    fa, fb = common.frames_of(a, "a").cpu(), common.frames_of(b, "b").cpu()
    n = max(fa.shape[0], fb.shape[0])
    ia = [png_file(ctx, fa[min(i, fa.shape[0] - 1)], "compare_a") for i in range(n)]
    ib = [png_file(ctx, fb[min(i, fb.shape[0] - 1)], "compare_b") for i in range(n)]
    return {"a": ia, "b": ib}


with_view(compare_images, {"compare": {"a": "a", "b": "b", "media": "image", "mode_input": "mode"}})


@lx.node(
    id="CompareVideos",
    version="1.0",
    title="Compare videos",
    category="media/compare",
    description="Encode two frame batches as preview videos (as Preview video does) and show them in a compare viewer (wipe or side by side), "
                "played in sync by time. fps_b of 0 uses fps for B; each side may carry its own audio.",
    inputs=[
        In("a", "Image"),
        In("b", "Image"),
        In("fps", "Float", default=24.0, min=0.01, max=1000.0),
        In("fps_b", "Float", default=0.0, min=0.0, max=1000.0, description="Frame rate of B; 0 = same as fps."),
        In("audio_a", "File<audio/*>", optional=True),
        In("audio_b", "File<audio/*>", optional=True),
        In("mode", "String", default="wipe", choices=["wipe", "side_by_side"]),
    ],
    outputs=[Out("a", "File<video/*>"), Out("b", "File<video/*>")],
    device="cpu",
    cache="none",
    output_node=True,
)
def compare_videos(ctx: lx.Context, *, a, b, fps, fps_b, audio_a, audio_b, mode) -> dict:
    fa, fb = common.frames_of(a, "a"), common.frames_of(b, "b")
    rate_b = float(fps_b) or float(fps)
    path = lambda f: Path(f.path) if f is not None else None  # noqa: E731
    return {
        "a": common.encode_preview(ctx, fa, float(fps), path(audio_a), role="compare_a"),
        "b": common.encode_preview(ctx, fb, rate_b, path(audio_b), role="compare_b"),
    }


with_view(compare_videos, {"compare": {"a": "a", "b": "b", "media": "video", "mode_input": "mode"}})
