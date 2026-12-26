"""Run Sand3D program and Save Sand3D model. The program runs in a throwaway confined worker (run.py); this process never
imports bpy."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import graft as g
from graft import In, Out

from graft_sand3d import run, sandbox

GLB_MIME = "model/gltf-binary"
# OpenUSD as text, the IANA type of a .usda layer.
USD_MIME = "model/vnd.usda"
GLB = f"File<{GLB_MIME}>"
USD = f"File<{USD_MIME}>"
LOG_LINES = 20


@g.node(
    id="RunSand3DProgram",
    version="1.0",
    title="Run Sand3D program",
    category="3d/sand3d",
    keywords=["sand3d", "3d program", "python 3d", "blender", "bpy", "procedural 3d", "dust", "editable 3d", "usd", "joints"],
    description="Run a Sand3D program (Sandflow's 3D modelling in Python over Blender's bpy) and get its object as a GLB, for the "
                "mesh viewer, with its named parts, colours, materials and joints, and as the OpenUSD layer (.usda) Sand3D writes, "
                "with the same part tree and joints, for other 3D tools. A 'parts' program defines its object in a function: the "
                "first function is called (Dust's programs end without the call). A 'flat' program builds at the top. The "
                "program runs in a throwaway process of its own: no network, a time and a memory limit, only sand3d, math, "
                "random, numpy and a few other computing modules may be imported, files and processes are refused, and it "
                "writes only into its job folder. A refusal or a failure names the line of the program.",
    inputs=[
        In("program", "String", multiline=True, description="The Sand3D program (Python). A Markdown code fence around it is left out."),
        In("form", "String", default="auto", choices=list(run.FORMS),
           description="parts: the first function builds the object and is called; flat: the program builds at the top; auto: "
                       "told from the program."),
        In("timeout_s", "Int", default=run.DEFAULT_TIMEOUT_S, min=5, max=3600, label="time limit (s)", advanced=True,
           description="Wall-clock seconds the program may run; CPU time is limited to 4 times that plus 10 s."),
        In("memory_mb", "Int", default=run.DEFAULT_MEMORY_MB, min=1024, max=65536, label="memory limit (MB)", advanced=True,
           description="Memory the program's process may reserve."),
    ],
    outputs=[
        Out("glb", GLB, description="The object as a glTF binary: parts as named nodes, joints in their nodes' extras."),
        Out("usd", USD, description="The object as Sand3D's OpenUSD layer (text, metres, Z up, UsdGeom and UsdPhysics joints)."),
        Out("parts", "List<String>", description="The names of the parts, as the GLB holds them."),
        Out("joints", "List<String>", description="The names of the joints."),
        Out("log", "String", description="What the program printed, and what it built."),
    ],
    device="cpu",
)
def run_sand3d_program(ctx: g.Context, *, program, form, timeout_s, memory_mb) -> dict:
    if not str(program or "").strip():
        raise g.UserError("the program is empty: write a Sand3D program, or connect one")
    job = ctx.temp_path(".sand3d-job")
    try:
        result = run.execute(program, job, form=form, timeout=float(timeout_s), memory_mb=int(memory_mb),
                             interrupted=lambda: ctx.cancelled)
        ctx.check_cancelled()
        if not result.ok:
            tail = "\n".join(result.log.strip().splitlines()[-LOG_LINES:])
            raise g.UserError(f"the Sand3D program {failed(result.status)}: {result.message()}" + (f"\n{tail}" if tail else ""))
        glb, usd = ctx.temp_path(".glb"), ctx.temp_path(".usda")
        glb.write_bytes(sandbox.artifact(result.glb, max_bytes=run.MAX_GLB_BYTES))
        usd.write_bytes(sandbox.artifact(result.usd, max_bytes=run.MAX_GLB_BYTES))
    finally:
        shutil.rmtree(job, ignore_errors=True)
    built = (f"built {result.details.get('root', 'the object')} ({result.details.get('form', form)} program) in "
             f"{result.seconds:.1f} s: {len(result.parts)} parts, {len(result.joints)} joints"
             + (f" ({', '.join(result.joints)})" if result.joints else "") + f"; confined by {result.sandbox}")
    ctx.log.info("%s", built)
    log = "\n".join(part for part in (result.log.strip(), built) if part)
    meta = {"parts": len(result.parts), "joints": result.joints}
    return {"glb": ctx.emit_file(glb, GLB_MIME, meta={"mime": GLB_MIME, **meta}),
            "usd": ctx.emit_file(usd, USD_MIME, meta={"mime": USD_MIME, **meta}),
            "parts": list(result.parts), "joints": list(result.joints), "log": log}


@g.node(
    id="CheckSand3DProgram",
    version="1.0",
    title="Check Sand3D program",
    category="3d/sand3d",
    keywords=["sand3d", "check program", "does it run", "dust", "retry", "accept"],
    description="Run a Sand3D program as Run Sand3D program does (the same confined process and limits) and say whether it builds its "
                "object, without failing the run when it does not: 'runs' is true for a program that builds and exports, false "
                "otherwise, and 'message' says what it built or why it failed (its line first). Wire 'runs' into a Retry node's "
                "accept to try another program until one runs, as the Dust templates do.",
    inputs=[
        In("program", "String", multiline=True, description="The Sand3D program (Python). A Markdown code fence around it is left out."),
        In("form", "String", default="auto", choices=list(run.FORMS),
           description="parts: the first function builds the object and is called; flat: the program builds at the top; auto: "
                       "told from the program."),
        In("timeout_s", "Int", default=run.DEFAULT_TIMEOUT_S, min=5, max=3600, label="time limit (s)", advanced=True,
           description="Wall-clock seconds the program may run; CPU time is limited to 4 times that plus 10 s."),
        In("memory_mb", "Int", default=run.DEFAULT_MEMORY_MB, min=1024, max=65536, label="memory limit (MB)", advanced=True,
           description="Memory the program's process may reserve."),
    ],
    outputs=[
        Out("runs", "Bool", description="True when the program builds its object and exports it."),
        Out("message", "String", description="What it built, or why it did not (its line first), with the end of its log."),
    ],
    device="cpu",
)
def check_sand3d_program(ctx: g.Context, *, program, form, timeout_s, memory_mb) -> dict:
    if not str(program or "").strip():
        message = "the program is empty"
        ctx.log.warning("Sand3D check: %s", message)
        return {"runs": False, "message": message}
    job = ctx.temp_path(".sand3d-check")
    try:
        result = run.execute(program, job, form=form, timeout=float(timeout_s), memory_mb=int(memory_mb),
                             interrupted=lambda: ctx.cancelled)
    finally:
        shutil.rmtree(job, ignore_errors=True)
    ctx.check_cancelled()
    if result.ok:
        message = (f"runs: {result.details.get('root', 'the object')} ({result.details.get('form', form)} program), "
                   f"{len(result.parts)} parts, {len(result.joints)} joints, {result.seconds:.1f} s")
        ctx.log.info("Sand3D check: %s", message)
        return {"runs": True, "message": message}
    tail = "\n".join(result.log.strip().splitlines()[-LOG_LINES:])
    message = f"the program {failed(result.status)}: {result.message()}" + (f"\n{tail}" if tail else "")
    ctx.log.warning("Sand3D check: %s", message.splitlines()[0])
    return {"runs": False, "message": message}


def failed(status: str) -> str:
    return {"ERR_POLICY": "was refused", "ERR_TIMEOUT": "ran out of time", "ERR_LIMIT": "reached a limit",
            "ERR_INTERRUPTED": "was cancelled", "ERR_EXPORT": "could not be exported",
            "ERR_SANDBOX": "could not be started"}.get(status, "failed")


_SEGMENT = re.compile(r'[<>:"|?*\x00-\x1f]')
_RESERVED = re.compile(r"^(con|prn|aux|nul|com\d|lpt\d)(\..*)?$", re.I)


def safe_prefix(prefix: str, fallback: str) -> tuple[str, str]:
    """A relative sub-folder and a file stem from a prefix. Only plain segments survive: no drive, no root, no `.` or `..`, so
    a workflow never writes outside the folder it saves in."""
    parts = [_SEGMENT.sub("_", s).strip(" .") for s in re.split(r"[\\/]+", prefix or "")]
    parts = [s for s in parts if s] or [fallback]
    parts = [f"_{s}" if _RESERVED.match(s) else s for s in parts]
    return "/".join(parts[:-1]), parts[-1]


def next_stem(folder: Path, stem: str, exts: list[str]) -> str:
    """`<stem>_NNNNN` after the highest number any of `exts` has; every file of it is created exclusively."""
    folder.mkdir(parents=True, exist_ok=True)
    pattern = re.compile(rf"^{re.escape(stem)}_(\d+)\.({'|'.join(map(re.escape, exts))})$")
    n = max((int(m.group(1)) for p in folder.iterdir() if (m := pattern.match(p.name))), default=0) + 1
    while True:
        name = f"{stem}_{n:05d}"
        made = []
        try:
            for ext in exts:
                (folder / f"{name}.{ext}").touch(exist_ok=False)
                made.append(folder / f"{name}.{ext}")
            return name
        except FileExistsError:
            for path in made:
                path.unlink(missing_ok=True)
            n += 1


@g.node(
    id="SaveSand3DModel",
    version="1.0",
    title="Save Sand3D model",
    category="3d/sand3d",
    keywords=["save sand3d", "export glb", "save usd", "usda", "save program", "3d model"],
    description="Write what Run Sand3D program made to the output folder under one name: `<prefix>_NNNNN.glb`, the OpenUSD layer "
                "beside it as `.usda` and, when it is connected, the program as `.py`, so the model can be edited and run again.",
    inputs=[
        In("glb", GLB),
        In("usd", USD, optional=True),
        In("program", "String", optional=True, multiline=True, description="The program the files come from, saved beside them."),
        In("filename_prefix", "String", default="sand3d", description="May name sub-folders (a/b/name); only plain names are used."),
        In("folder", "String", default="", widget=g.w.folder(),
           description="Where to save. Empty: the outputs folder. A relative folder is inside it, and a missing one is made."),
    ],
    outputs=[Out("file", GLB)],
    device="cpu",
    cache="none",
    output_node=True,
)
def save_sand3d_model(ctx: g.Context, *, glb, usd=None, program=None, filename_prefix, folder="") -> dict:
    sink = ctx.sink()
    if sink is None:
        raise g.UserError("Save Sand3D model is an output node; the host gave it no output folder")
    sources = {"glb": Path(glb.path)}
    if usd is not None:
        sources["usda"] = Path(usd.path)
    for ext, path in sources.items():
        if not path.is_file():
            raise g.UserError(f"the {ext} file {path.name!r} does not exist")
    if sources["glb"].read_bytes()[:4] != b"glTF":
        raise g.UserError("glb is not a glTF binary")
    if "usda" in sources and not sources["usda"].read_bytes().startswith(b"#usda"):
        raise g.UserError("usd is not an OpenUSD text layer (.usda)")
    text = str(program or "")
    exts = [*sources, *(["py"] if text.strip() else [])]
    sub, stem = safe_prefix(filename_prefix, sink.filename_prefix or "sand3d")
    out = Path(sink.output_dir) / sub if sub else Path(sink.output_dir)
    name = next_stem(out, stem, exts)
    written = []
    try:
        for ext, path in sources.items():
            shutil.copyfile(path, out / f"{name}.{ext}")
            written.append(out / f"{name}.{ext}")
        if "py" in exts:
            (out / f"{name}.py").write_text(run.clean_program(text), encoding="utf-8", newline="\n")
            written.append(out / f"{name}.py")
    except BaseException:
        for ext in exts:
            (out / f"{name}.{ext}").unlink(missing_ok=True)
        raise
    ctx.log.info("saved %s", ", ".join(p.name for p in written))
    return {"file": ctx.emit_file(written[0], GLB_MIME, meta={"mime": GLB_MIME, "files": [p.name for p in written]})}
