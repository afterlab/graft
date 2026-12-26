# Copyright 2026 Sandflow. Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License. You may obtain a copy of the
# License at http://www.apache.org/licenses/LICENSE-2.0. Distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#
# Adapted for Graft from Sandflow-ai/comfyui-dust @ f8e4e27d0223bf06ceb3b13ec54a0f1e89e71abe, execute/worker.py (Apache-2.0). Kept from it: the static policy re-applied,
# restricted builtins, the guarded import, getattr and type, sand3d's own file I/O turned off for the program, the audit hook,
# the rlimits and CPU pinning, the parts/flat contracts and the colour bounds (`safe_*`, `program_builtins`, `disable_sand3d_io`,
# `AuditGuard`, `pin_cpus`, `apply_limits` line for line). Changed for Graft: the object is exported by sand3d's own exporter to
# a GLB and an OpenUSD layer (.usda) with its part tree and joints (no trimesh, no scene-wide glTF export); a flat program's
# objects are grouped under one root for it; a failure names the line of the program; a run past its time limit dumps where
# it was (faulthandler) so the parent can name that line; the result lists the parts and joints.

"""Run one Sand3D program in the graft.sand3d environment (Python 3.13, bpy, sand3d) and export its object.

    python -I -B worker.py <job folder>

Reads <job>/request.json and <job>/program.py, writes <job>/result.json and the files it names (model.glb, model.usda).
The program is untrusted: the caller runs this in a throwaway confined process (sandbox.py).
"""
import ast
import builtins
from contextlib import ExitStack, nullcontext
import faulthandler
import json
import os
from pathlib import Path
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # -I leaves the script's directory off sys.path.

import policy  # noqa: E402  (stdlib only)

PROGRAM_NAME = "program.py"
GLB, USD = "model.glb", "model.usda"


class Refused(Exception):
    """The program asked for something outside the policy."""


# --- Runtime guard (comfyui-dust, unchanged) ---------------------------------------------------

SAFE_BUILTIN_NAMES = (
    "abs", "all", "any", "ascii", "bin", "bool", "bytearray", "bytes", "callable", "chr",
    "complex", "dict", "divmod", "enumerate", "filter", "float", "frozenset", "hash", "hex",
    "id", "int", "isinstance", "issubclass", "iter", "len", "list", "map", "max", "min", "next",
    "oct", "ord", "pow", "print", "range", "repr", "reversed", "round", "set", "slice", "sorted",
    "str", "sum", "tuple", "zip", "format", "object", "classmethod", "staticmethod", "property",
    "super", "NotImplemented", "Ellipsis", "None", "True", "False", "__build_class__",
)


def _module_name(obj):
    """The allowed top-level module `obj` is, for owner-specific attribute rules."""
    if isinstance(obj, type(sys)):
        name = getattr(obj, "__name__", "").split(".")[0]
        return "sand3d" if name == "sky3d" else name
    return None


def safe_getattr(obj, name, *default):
    if not isinstance(name, str):
        raise TypeError("attribute name must be a string")
    reason = policy.check_attribute(name, _module_name(obj))
    if reason is None and name in ("format", "format_map"):
        reason = f"attribute '{name}' is not available to programs"
    if reason:
        raise Refused(reason)
    return getattr(obj, name, *default)


def safe_hasattr(obj, name):
    try:
        safe_getattr(obj, name)
    except Refused:
        return False
    except AttributeError:
        return False
    return True


def safe_type(obj):
    """type(x) only: the three-argument form builds classes from dictionaries."""
    return type(obj)


def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level:
        raise Refused("relative import is not allowed")
    top = name.split(".")[0]
    if top not in policy.ALLOWED_MODULES:
        raise Refused(f"import of '{name}' is not allowed")
    if name != top and name not in ("numpy.random", "numpy.linalg"):
        raise Refused(f"import of submodule '{name}' is not allowed")
    owner = "sand3d" if top == "sky3d" else top
    for item in fromlist or ():
        if item == "*":
            if owner not in ("sand3d", "math"):
                raise Refused(f"'from {name} import *' is not allowed")
            continue
        reason = policy.check_attribute(item, owner)
        if reason:
            raise Refused(reason)
    if top == "sky3d":  # Former module name.
        import sand3d
        return sand3d
    return __import__(name, globals, locals, fromlist, 0)


def program_builtins():
    table = {name: getattr(builtins, name) for name in SAFE_BUILTIN_NAMES}
    for name in dir(builtins):
        value = getattr(builtins, name)
        if isinstance(value, type) and issubclass(value, BaseException):
            table[name] = value
    table.update(getattr=safe_getattr, hasattr=safe_hasattr, type=safe_type, __import__=safe_import)
    return table


def _denied(name):
    def denied(*args, **kwargs):
        raise Refused(f"sand3d.{name} touches files; the node exports the object itself")
    denied.__name__ = name
    return denied


def disable_sand3d_io(sand3d):
    """Turn off sand3d's own file I/O for the program; return the real exporter for the node."""
    from sand3d import _core, assembly, profile

    real_export = sand3d.export
    for name in ("export", "fingerprint"):
        setattr(sand3d, name, _denied(name))
    assembly.export = _denied("export")
    _core.text_file = _denied("text_file")
    # `text(..., font=path)` loads a font file. Swap the implementation inside the verb wrapper so
    # the wrapper's own bookkeeping (the caller's line) is unchanged.
    original_text = profile.text

    def text(s, size, font=None):
        if font is not None:
            raise Refused("text(font=...) loads a font file; programs use Blender's own font")
        return original_text(s, size)

    closure = dict(zip(sand3d.text.__code__.co_freevars, sand3d.text.__closure__ or ()))
    if "implementation" not in closure:
        raise RuntimeError("sand3d.text is not the verb wrapper this guard expects (sand3d 1.7.0)")
    closure["implementation"].cell_contents = text
    profile.text = text
    return real_export


class AuditGuard:
    """sys.addaudithook policy: no process, network, foreign code, or file access outside the work
    directory (writes) and the interpreter's own install (reads). Catches what a policy miss would
    reach through Python; Blender's C code is not audited, which is why the OS sandbox exists."""

    DENY_PREFIXES = (
        "socket.", "ctypes.", "subprocess.", "os.exec", "os.spawn", "os.posix_spawn", "os.fork",
        "os.system", "os.startfile", "os.kill", "os.killpg", "pty.", "shutil.", "urllib.",
        "http.client.", "ftplib.", "smtplib.", "poplib.", "imaplib.", "nntplib.", "telnetlib.",
        "webbrowser.", "winreg.", "msvcrt.", "_winapi.", "mmap.", "cpython.run_", "sys.settrace",
        "sys.setprofile", "sys._current_frames", "sys.monitoring", "gc.get_", "code.__new__",
        "function.__new__", "builtins.input", "os.putenv", "os.unsetenv", "os.chdir", "os.chmod",
        "os.chown", "os.chflags", "os.lchflags", "os.setxattr", "os.removexattr", "os.link",
        "os.symlink", "os.truncate", "os.utime", "sqlite3.", "pickle.find_class",
        "sys.addaudithook", "signal.",
    )
    PATH_EVENTS = ("os.remove", "os.rename", "os.rmdir", "os.mkdir", "os.listdir", "os.scandir",
                   "glob.glob", "glob.glob2", "os.walk")
    DENY_IMPORTS = frozenset({
        "ctypes", "_ctypes", "socket", "_socket", "subprocess", "_posixsubprocess", "multiprocessing",
        "_multiprocessing", "urllib", "http", "ssl", "_ssl", "ftplib", "smtplib", "pty", "winreg",
        "_winapi", "msvcrt", "mmap", "pickle", "_pickle", "marshal", "shutil", "tempfile", "asyncio",
        "threading", "_thread", "signal", "importlib", "zipimport", "sqlite3", "webbrowser", "code",
        "codeop", "runpy", "pdb", "bdb", "inspect", "gc",
    })

    def __init__(self, work):
        self.work = self._norm(work)
        roots = {sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix, str(HERE)}
        roots |= {p for p in sys.path if p and os.path.isdir(p)}
        self.read_roots = tuple(sorted({self._norm(r) for r in roots}))
        self.active = False
        self.denied = []

    @staticmethod
    def _norm(path):
        return os.path.normcase(os.path.realpath(os.fspath(path)))

    def _inside(self, path, roots):
        try:
            if isinstance(path, int):
                return True  # An already-open descriptor: nothing new is reached.
            if isinstance(path, bytes):
                path = os.fsdecode(path)
            full = self._norm(os.path.join(self.work, os.fspath(path)))
        except Exception:
            return False
        return any(full == root or full.startswith(root.rstrip(os.sep) + os.sep) for root in roots)

    def refuse(self, event, detail):
        self.denied.append(f"{event} {detail}"[:300])
        raise Refused(f"blocked at run time: {event} {detail}"[:300])

    def __call__(self, event, args):
        if not self.active:
            return
        if event == "open":
            path, mode, flags = (tuple(args) + (None, None, None))[:3]
            writes = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
                isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC
                                                    | os.O_APPEND))
            roots = (self.work,) if writes else (self.work, *self.read_roots)
            if not self._inside(path, roots):
                self.refuse(event, f"{path!r} ({'write' if writes else 'read'})")
            return
        if event in self.PATH_EVENTS:
            paths = [a for a in args if isinstance(a, (str, bytes, os.PathLike))]
            roots = (self.work, *self.read_roots) if event in ("os.listdir", "os.scandir", "glob.glob",
                                                              "glob.glob2", "os.walk") else (self.work,)
            for path in paths:
                if not self._inside(path, roots):
                    self.refuse(event, repr(path))
            return
        if event == "import":
            top = str(args[0]).split(".")[0] if args else ""
            if top in self.DENY_IMPORTS:
                self.refuse(event, top)
            return
        if event.startswith(self.DENY_PREFIXES):
            self.refuse(event, "")


# --- Execution ---------------------------------------------------------------------------------

def run(program, form, guard, marker=None):
    """Build the program's object and export it; the details for result.json."""
    import bpy  # noqa: F401  (imported before the guard)
    import sand3d
    from sand3d import edit, materials
    from color_bounds import bound_rgb, bounded_function

    sys.modules["sky3d"] = sand3d  # Former module name.
    sand3d._core.settled = True
    sand3d.empty_scene()
    original = edit._boolean

    def boolean(*args, **kwargs):
        strict = getattr(edit, "strict", None)
        with strict() if strict else nullcontext():
            return original(*args, **kwargs)

    edit._boolean = boolean
    real_text_file = sand3d._core.text_file  # what sand3d's USD writer writes with
    real_export = disable_sand3d_io(sand3d)
    parse_color = materials._hex
    materials._hex = lambda color, name="color": parse_color(bound_rgb(color), name)
    try:
        root = build(program, form, guard)
        if marker:  # The end of the program's own output: what the exporters print after it is left out of the log.
            sys.stdout.flush()
            sys.stderr.flush()
            print(marker.replace("starts", "ends"), flush=True)
        # Colour functions are read when the files are written: their colours are bounded there too.
        with ExitStack() as surfaces:
            functions = materials.FUNCTIONS.copy()
            surfaces.callback(materials.FUNCTIONS.update, functions)
            materials.FUNCTIONS.update({key: bounded_function(fn) for key, fn in functions.items()})
            sand3d._core.text_file = real_text_file  # the program has ended: the node writes its files
            real_export(root, str(Path(GLB).resolve()))
            real_export(root, str(Path(USD).resolve()))
    finally:
        materials._hex = parse_color
    return {"glb": GLB, "usd": USD, "root": root.name, **tree_of(root)}


def build(program, form, guard):
    """The root object of what the program built: what a parts program's first function returns (it is called, as Dust's
    programs expect), or for a flat program what it left in the scene, under one root."""
    import bpy
    import sand3d

    tree = ast.parse(program, filename=PROGRAM_NAME) if isinstance(program, str) else program
    code = compile(tree, PROGRAM_NAME, "exec")
    if guard:
        guard.active = True
    if form == "flat":
        exec(code, {"__name__": "__main__", "__builtins__": program_builtins()})
        tops = [ob for ob in bpy.context.scene.objects if ob.parent is None]
        if not tops:
            raise ValueError("the program left nothing in the scene")
        return tops[0] if len(tops) == 1 else sand3d.group("object", *tops)
    function = next((node for node in tree.body if isinstance(node, ast.FunctionDef)), None)
    if function is None:
        raise ValueError("a parts program defines its object in a function; this one has none (set form to flat)")
    scope = {"__name__": "__sand3d__", "__builtins__": program_builtins()}
    exec(code, scope)
    part = scope[function.name]()
    if isinstance(part, sand3d.Handle):
        part = part.root
    if not isinstance(part, bpy.types.Object):
        raise TypeError(f"{function.name}() returned {type(part).__name__}, not a sand3d object")
    keep = {part, *part.children_recursive}
    for obj in list(bpy.data.objects):
        if obj not in keep:
            bpy.data.objects.remove(obj, do_unlink=True)
    return part


def tree_of(root):
    """The names of the parts (every object of the tree, meshes and groups) and of the joints, as the GLB holds them."""
    with open(GLB, "rb") as stream:
        head = stream.read(20)
        size = int.from_bytes(head[12:16], "little")
        if head[:4] != b"glTF" or head[16:20] != b"JSON":
            raise ValueError("the exported GLB has no JSON chunk")
        gltf = json.loads(stream.read(size))
    nodes = gltf.get("nodes", [])
    # sand3d hangs a jointed part under a pivot node named after the joint, which carries it in its extras (s3d_joint).
    pivots = [n for n in nodes if isinstance((n.get("extras") or {}).get("s3d_joint"), dict)]
    if not any(n.get("mesh") is not None for n in nodes):
        raise ValueError("the program left no mesh")
    return {"parts": [n["name"] for n in nodes if "name" in n and n not in pivots],
            "joints": [str(n["extras"]["s3d_joint"].get("name", n.get("name"))) for n in pivots]}


def program_line(error):
    """The line of the program a failure came from (the innermost frame of program.py), or None."""
    frames = [f for f in traceback.extract_tb(error.__traceback__) if f.filename == PROGRAM_NAME]
    if frames:
        return frames[-1].lineno
    if isinstance(error, SyntaxError) and error.filename == PROGRAM_NAME:
        return error.lineno
    return None


def pin_cpus(cpus):
    """Linux: hold this process, and every thread it starts later, to the logical CPUs `cpus` (chosen by
    the parent, sandbox.pick_cpus). Blender's task scheduler (oneTBB) sizes its pool from this mask when
    bpy is imported, which happens after this; any other thread shares these CPUs. CPU time thus stays
    under len(cpus) x wall time. Elsewhere: Windows sets it in the Job Object, macOS has no affinity.
    Returns how many CPUs this process may use, or None when unknown."""
    if not hasattr(os, "sched_getaffinity"):
        return None
    if cpus:
        try:
            for task in os.listdir("/proc/self/task"):  # Only the main thread so far; all of them anyway.
                os.sched_setaffinity(int(task), cpus)
        except (OSError, ValueError):
            pass  # Left as it was: the CPU-time limit still holds, it may then come first.
    return len(os.sched_getaffinity(0))


def apply_limits(limits):
    """POSIX rlimits on this process, soft = hard so the program cannot raise them. On Windows the
    parent's Job Object holds the limits instead."""
    try:
        import resource
    except ImportError:
        return
    mb = 1024 * 1024

    def cap(kind, value):
        soft, hard = resource.getrlimit(kind)
        if hard != resource.RLIM_INFINITY:
            value = min(value, hard)
        try:
            resource.setrlimit(kind, (value, value))
        except (ValueError, OSError):
            pass

    cap(resource.RLIMIT_CPU, int(limits["cpu_s"]))
    cap(resource.RLIMIT_FSIZE, int(limits["file_mb"]) * mb)
    cap(resource.RLIMIT_CORE, 0)
    if sys.platform.startswith("linux"):  # Counts every mapping since Linux 4.7; macOS ignores it.
        cap(resource.RLIMIT_DATA, int(limits["memory_mb"]) * mb)


def warm_up():
    """Export a throwaway cube with both exporters, so what they import lazily (Blender's glTF add-on, sand3d's USD writer)
    is loaded before the audit guard is on. The program then starts from an empty scene."""
    import sand3d

    sand3d.empty_scene()
    cube = sand3d.box("warm-up", 10, 10, 10)
    for name in ("warm-up.glb", "warm-up.usda"):
        sand3d.export(cube, name)
        os.remove(name)
    sand3d.empty_scene()


def main(work):
    work = Path(work).resolve()
    os.chdir(work)
    request = json.loads((work / "request.json").read_text(encoding="utf-8"))
    cpus = pin_cpus(request["limits"].get("cpus"))
    apply_limits(request["limits"])
    sys.stdin.readline()  # The parent has set this process's Job Object (Windows) by now.
    program = (work / PROGRAM_NAME).read_text(encoding="utf-8")
    start = time.monotonic()
    row = {} if cpus is None else {"cpus": cpus}
    guard = None
    try:
        verdict = policy.check(program)
        if not verdict:
            row = {"status": "ERR_POLICY", "error": verdict.message()}
        else:
            form = request.get("form", "auto")
            if form == "auto":
                form = policy.detect_form(program)
            row["form"] = form
            # Imports the program may trigger are loaded now, while nothing is guarded.
            import bpy  # noqa: F401
            import numpy  # noqa: F401
            import mathutils  # noqa: F401
            import sand3d  # noqa: F401
            import color_bounds  # noqa: F401
            from sand3d import (assembly, edit, filling, frames, implicit, joints, lights,  # noqa: F401
                                materials, meshfile, profile, shade, solids, trace, tufts, urdf,
                                usd, ifcfile)
            for name in ("math", "cmath", "random", "itertools", "functools", "collections",
                         "colorsys", "statistics", "bisect", "heapq", "copy", "numpy.random",
                         "numpy.linalg"):
                __import__(name)
            warm_up()
            if request.get("marker"):  # Start of the program's own output: the parent hides the
                sys.stdout.flush()     # harmless start-up lines before it.
                sys.stderr.flush()
                print(request["marker"], flush=True)
            if verdict.font_ignored:
                print(f"WARNING: {policy.FONT_WARNING}", flush=True)
            # Where the program is when the time runs out: the parent names that line.
            faulthandler.dump_traceback_later(max(0.5, float(request["deadline"]) - time.time() - 1.5), exit=False)
            guard = AuditGuard(work)
            sys.addaudithook(guard)
            row.update(status="OK", error=None, **run(verdict.tree, form, guard, request.get("marker")))
    except Refused as error:
        row.update(status="ERR_POLICY", error=str(error), line=program_line(error))
    except BaseException as error:  # noqa: BLE001  (the program's own failure is the result)
        row.update(status="ERR_EXEC", error=f"{type(error).__name__}: {error}", line=program_line(error))
    finally:
        faulthandler.cancel_dump_traceback_later()
        if guard:
            guard.active = False
            if guard.denied:
                row["audit_denied"] = guard.denied[:20]
    row["latency_s"] = time.monotonic() - start
    (work / "result.json").write_text(json.dumps(row), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
