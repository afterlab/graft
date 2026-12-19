"""GLSL shader nodes: one fragment shader over every frame of an image batch or a video, on the headless OpenGL context
of render.py. The shader is either one of the bundled looks or the user's own code. A shader that does not compile does not
fail the run: the node passes its input through unchanged and shows the compile log (line numbers of the code as typed) as
its warning, so the rest of the graph still runs.
"""

from __future__ import annotations

import graft as g
import numpy as np
import torch
from graft import In, Out

from graft_core.toolkit.images import MAX_SIDE, check_side, rgb_of
from graft_utils.glsl import looks, render

g.category_label("video/effects", "Effects")

CODE_HELP = ("GLSL 3.30 fragment shader body: write fragColor. Uniforms image, image_2, uv, resolution, input_resolution, time, "
             "frame, frame_count, fps, seed and p1..p4 are declared for you, and the Shadertoy names (iChannel0, iChannel1, "
             "iResolution, iTime, iFrame, mainImage) work too. uv and gl_FragCoord start at the bottom-left. Code that starts "
             "with its own #version line is compiled as it is. Used when look is custom.")

LOOK_HELP = ("custom runs the code below. vhs: p1 scanlines and softness, p2 tape noise, p3 colour bleed, p4 tracking wobble. "
             "film_grain: p1 amount, p2 grain size, p3 colour grain, p4 keep shadows and highlights clean. chromatic_aberration: "
             "p1 radial strength, p2 spectral smear, p3 lateral shift, p4 vignette. With p1..p4 at 0 a look leaves the picture as it is.")


def shader_inputs() -> list[In]:
    def p(i: int) -> In:
        return In(f"p{i}", "Float", default=0.5, min=0.0, max=1.0, step=0.01, widget=g.w.slider(),
                  description=f"Shader parameter p{i} (uniform float p{i}); what it does depends on the look.")

    return [
        In("look", "String", default="custom", choices=looks.CHOICES, description=LOOK_HELP),
        In("code", "String", default=looks.CUSTOM, multiline=True, description=CODE_HELP),
        p(1), p(2), p(3), p(4),
        In("image_2", "Image", optional=True, label="second image",
           description="Bound to image_2 (iChannel1); frame i uses its frame i, or its last one. Without it image_2 is the input."),
        In("seed", "Seed", default=g.seed("fixed", 0), widget=g.w.seed(),
           description="uniform int seed (the value modulo 2^31); the bundled noise changes with it and with the frame."),
        In("width", "Int", default=0, min=0, max=MAX_SIDE, step=1, advanced=True, description="Output width; 0 = the input's."),
        In("height", "Int", default=0, min=0, max=MAX_SIDE, step=1, advanced=True, description="Output height; 0 = the input's."),
    ]


def source_of(look: str, code: str) -> str:
    if look == "custom":
        if not code or not code.strip():
            raise g.UserError("the shader code is empty")
        return code
    if look not in looks.LOOKS:
        raise g.UserError(f"unknown look {look!r}; choose one of {', '.join(looks.CHOICES)}")
    return looks.LOOKS[look]


def numpy_frames(t: torch.Tensor) -> np.ndarray:
    if t.dtype == torch.uint8:
        t = t.float().div_(255.0)
    return np.ascontiguousarray(t[..., :3].detach().to("cpu", torch.float32).numpy())


def run(ctx: g.Context, frames: np.ndarray, *, look, code, p1, p2, p3, p4, image_2, seed, width, height, fps,
        start_time=0.0) -> np.ndarray:
    if frames.shape[0] == 0:
        raise g.UserError("there are no frames to shade")
    out_w = int(width) or frames.shape[2]
    out_h = int(height) or frames.shape[1]
    check_side(out_w, out_h)
    second = numpy_frames(rgb_of(image_2, "second image")) if image_2 is not None else None
    if fps <= 0:
        raise g.UserError("fps must be above 0")

    def on_frame(i: int, n: int) -> None:
        ctx.check_cancelled()
        ctx.progress(i, n, "shader")

    job = render.Frames(frames=frames, second=second, width=out_w, height=out_h, fps=float(fps), start_time=float(start_time),
                        seed=int(seed) % 2**31, params=(float(p1), float(p2), float(p3), float(p4)))
    try:
        out = render.render(source_of(look, code), job, on_frame=on_frame)
    except render.CompileError as err:
        ctx.log.warning("the shader did not compile; the input is passed through unchanged:\n%s", err.log)
        out = np.ones(frames.shape[:3] + (4,), dtype=np.float32)
        out[..., :3] = np.clip(frames, 0.0, 1.0)
    ctx.progress(frames.shape[0], frames.shape[0], "shader")
    return out


@g.node(
    id="GLSLShader",
    version="1.1",
    title="GLSL shader",
    category="image/effects",
    keywords=["glsl", "shader", "fragment shader", "shadertoy", "opengl", "vhs", "film grain", "chromatic aberration", "effect"],
    description="Run a GLSL fragment shader over every image of the batch: a bundled look (VHS, film grain, chromatic aberration) "
                "or your own code, with time, frame, resolution and four parameters as uniforms. Runs headless on OpenGL 3.3; "
                "a shader that does not compile passes the image through and shows the compile log on the node. The alpha the shader "
                "writes comes out as the mask.",
    inputs=[
        In("image", "Image"),
        *shader_inputs(),
        In("time", "Float", default=0.0, min=0.0, step=0.01, advanced=True, description="time (seconds) of the first image."),
        In("fps", "Float", default=24.0, min=0.001, max=1000.0, step=0.01, advanced=True,
           description="Each next image of the batch is 1/fps seconds later."),
    ],
    outputs=[Out("image", "Image"), Out("mask", "Mask")],
    device="cpu",
)
def glsl_shader(ctx: g.Context, *, image, look, code, p1, p2, p3, p4, image_2=None, seed, width, height, time, fps) -> dict:
    out = run(ctx, numpy_frames(rgb_of(image)), look=look, code=code, p1=p1, p2=p2, p3=p3, p4=p4, image_2=image_2, seed=seed,
              width=width, height=height, fps=fps, start_time=time)
    t = torch.from_numpy(out)
    return {"image": g.ImageValue(t[..., :3].contiguous()), "mask": g.MaskValue(t[..., 3].contiguous())}


@g.node(
    id="GLSLShaderVideo",
    version="1.1",
    title="GLSL shader (video)",
    category="video/effects",
    keywords=["glsl", "shader", "fragment shader", "shadertoy", "opengl", "vhs", "film grain", "chromatic aberration", "video effect"],
    description="Run a GLSL fragment shader over each frame of a Video value: a bundled look (VHS, film grain, chromatic aberration) "
                "or your own code; time and frame follow the video's frame rate. The audio and frame rate are kept. Runs headless "
                "on OpenGL 3.3; a shader that does not compile passes the video through and shows the compile log on the node.",
    inputs=[In("video", "Video"), *shader_inputs()],
    outputs=[Out("video", "Video")],
    device="cpu",
)
def glsl_shader_video(ctx: g.Context, *, video, look, code, p1, p2, p3, p4, image_2=None, seed, width, height) -> dict:
    if video.frames is None:
        raise g.UserError("this video is not loaded into memory; load its frames (Load video) before shading it")
    frames = video.frames if video.frames.ndim == 4 else video.frames.unsqueeze(0)
    out = run(ctx, numpy_frames(frames), look=look, code=code, p1=p1, p2=p2, p3=p3, p4=p4, image_2=image_2, seed=seed,
              width=width, height=height, fps=video.fps or 24.0)
    return {"video": g.VideoValue(frames=torch.from_numpy(out[..., :3].copy()), fps=video.fps, audio=video.audio,
                                  fps_num=video.fps_num, fps_den=video.fps_den)}
