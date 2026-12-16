"""Headless OpenGL rendering of one fragment shader over a stack of frames.

The context is created once per worker process: EGL on Linux (no display needed; Mesa's software driver serves when
there is no GPU driver), the platform's own hidden-window context elsewhere. Frames go up as 32-bit float RGBA
textures and come back from a float render target, so no 8-bit rounding happens on the way.

Coordinates follow OpenGL and Shadertoy: `uv` and `gl_FragCoord` start at the bottom-left of the picture.
"""

from __future__ import annotations

import re
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import graft as g
import numpy as np

UNIFORMS = """\
uniform sampler2D image;          // the input frame
uniform sampler2D image_2;        // the second input (the first one when it is not connected)
uniform vec2 resolution;          // output size in pixels
uniform vec2 input_resolution;    // input size in pixels
uniform float time;               // seconds
uniform int frame;                // frame index, from 0
uniform int frame_count;
uniform float fps;
uniform int seed;
uniform float p1;
uniform float p2;
uniform float p3;
uniform float p4;
"""

# Shadertoy names, so most single-pass Shadertoy image shaders paste in unchanged.
ALIASES = """\
#define iChannel0 image
#define iChannel1 image_2
#define iResolution vec3(resolution, 1.0)
#define iTime time
#define iFrame frame
#define iFrameRate fps
"""

VERTEX = """\
#version 330
in vec2 pos;
out vec2 uv;
void main() {
    uv = pos * 0.5 + 0.5;
    gl_Position = vec4(pos, 0.0, 1.0);
}
"""

HAS_VERSION = re.compile(r"^\s*#\s*version\b", re.MULTILINE)
HAS_MAIN = re.compile(r"\bvoid\s+main\s*\(")
HAS_MAIN_IMAGE = re.compile(r"\bmainImage\s*\(")


def fragment_source(code: str) -> str:
    """The full fragment shader for the user's code.

    Code with its own `#version` line is used as it is. Otherwise the version, the uniforms, `in vec2 uv` and
    `out vec4 fragColor` come first and `#line 1` keeps the compiler's line numbers those of the user's code; code
    with a Shadertoy `mainImage` and no `main` gets a `main` that calls it.
    """
    if HAS_VERSION.search(code):
        return code
    tail = ""
    if not HAS_MAIN.search(code):
        if not HAS_MAIN_IMAGE.search(code):
            raise g.UserError("the shader has no main() (or Shadertoy mainImage()) function")
        tail = "\nvoid main() { mainImage(fragColor, gl_FragCoord.xy); }\n"
    return f"#version 330\n{UNIFORMS}{ALIASES}in vec2 uv;\nout vec4 fragColor;\n#line 1\n{code}\n{tail}"


def compile_log(err: Exception) -> str:
    """The driver's message without moderngl's banner (`GLSL Compiler failed` and the `=====` rule)."""
    text = str(err).strip()
    lines = [ln for ln in text.splitlines() if ln.strip() and not set(ln.strip()) <= {"="}]
    drop = {"glsl compiler failed", "glsl linker failed", "fragment_shader", "vertex_shader"}
    lines = [ln for ln in lines if ln.strip().lower() not in drop]
    return "\n".join(lines[:20]) or text


class CompileError(g.UserError):
    """The shader did not compile or link; `log` is the driver's message, line numbers as typed."""

    def __init__(self, log: str):
        super().__init__("the shader did not compile:\n" + log)
        self.log = log


_LOCK = threading.Lock()
_CTX: Any = None


def _moderngl():
    try:
        import moderngl
    except ImportError as e:
        raise g.Dependency("the GLSL shader node needs the moderngl package (pip install moderngl)") from e
    return moderngl


def context():
    """The process's OpenGL 3.3 context, created on first use."""
    global _CTX
    if _CTX is not None:
        return _CTX
    mgl = _moderngl()
    tries: list[dict[str, Any]] = [{"backend": "egl"}, {}] if sys.platform.startswith("linux") else [{}]
    errors = []
    for kw in tries:
        try:
            _CTX = mgl.create_context(standalone=True, require=330, **kw)
            return _CTX
        except Exception as e:  # noqa: BLE001 - every backend failure is reported together below
            errors.append(f"{kw.get('backend', 'default')}: {e}")
    raise g.Dependency("no OpenGL 3.3 context could be created (" + "; ".join(errors) + "). On a machine without a GPU "
                       "driver, Mesa's software renderer (llvmpipe) is enough.")


@dataclass
class Frames:
    """What a render needs: `frames` [F, H, W, 3] float32 in 0..1 (numpy, top row first), an optional second stack,
    the output size and the clock."""

    frames: np.ndarray
    second: np.ndarray | None
    width: int
    height: int
    fps: float
    start_time: float = 0.0
    seed: int = 0
    params: tuple[float, float, float, float] = (0.5, 0.5, 0.5, 0.5)


def _rgba(frame: np.ndarray) -> np.ndarray:
    """[H, W, 3] top row first -> [H, W, 4] bottom row first (OpenGL's order), contiguous float32."""
    h, w = frame.shape[:2]
    out = np.ones((h, w, 4), dtype=np.float32)
    out[..., :3] = frame[::-1]
    return out


def render(code: str, job: Frames, *, on_frame: Callable[[int, int], None] | None = None) -> np.ndarray:
    """Run the shader once per frame: [F, H, W, 4] float32 RGBA, top row first, clamped to 0..1. `on_frame(i, n)` runs
    before each frame (progress and cancel checks)."""
    mgl = _moderngl()
    source = fragment_source(code)
    n = job.frames.shape[0]
    in_h, in_w = job.frames.shape[1:3]
    with _LOCK:
        ctx = context()
        with ctx:
            limit = int(ctx.info.get("GL_MAX_TEXTURE_SIZE", 8192))
            if max(job.width, job.height, in_w, in_h) > limit:
                raise g.UserError(f"this OpenGL driver handles at most {limit} pixels a side")
            try:
                prog = ctx.program(vertex_shader=VERTEX, fragment_shader=source)
            except mgl.Error as e:
                raise CompileError(compile_log(e)) from None
            made: list[Any] = [prog]
            try:
                quad = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype="f4").tobytes())
                vao = ctx.vertex_array(prog, [(quad, "2f", "pos")])
                made += [quad, vao]
                tex = ctx.texture((in_w, in_h), 4, dtype="f4")
                made.append(tex)
                tex2 = tex
                if job.second is not None:
                    h2, w2 = job.second.shape[1:3]
                    tex2 = ctx.texture((w2, h2), 4, dtype="f4")
                    made.append(tex2)
                for t in {id(tex): tex, id(tex2): tex2}.values():
                    t.filter = (mgl.LINEAR, mgl.LINEAR)
                    t.repeat_x = t.repeat_y = False
                rb = ctx.renderbuffer((job.width, job.height), 4, dtype="f4")
                fbo = ctx.framebuffer(color_attachments=[rb])
                made += [rb, fbo]
                fixed = {"image": 0, "image_2": 1, "resolution": (float(job.width), float(job.height)),
                         "input_resolution": (float(in_w), float(in_h)), "frame_count": n, "fps": float(job.fps),
                         "seed": int(job.seed) & 0x7FFFFFFF, **{f"p{i + 1}": float(v) for i, v in enumerate(job.params)}}
                for name, value in fixed.items():
                    if name in prog:
                        prog[name].value = value
                result = np.empty((n, job.height, job.width, 4), dtype=np.float32)
                fbo.use()
                ctx.viewport = (0, 0, job.width, job.height)
                for i in range(n):
                    if on_frame is not None:
                        on_frame(i, n)
                    tex.write(_rgba(job.frames[i]).tobytes())
                    tex.use(0)
                    if job.second is not None:
                        tex2.write(_rgba(job.second[min(i, job.second.shape[0] - 1)]).tobytes())
                    tex2.use(1)
                    if "time" in prog:
                        prog["time"].value = float(job.start_time + i / job.fps)
                    if "frame" in prog:
                        prog["frame"].value = i
                    fbo.clear(0.0, 0.0, 0.0, 1.0)
                    vao.render(mgl.TRIANGLE_STRIP)
                    raw = np.frombuffer(fbo.read(components=4, dtype="f4"), dtype=np.float32)
                    out = raw.reshape(job.height, job.width, 4)[::-1]
                    np.clip(np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0, out=result[i])
                return result
            finally:
                for obj in reversed(made):
                    obj.release()
