"""graft.sand3d: the policy, the confined worker, the nodes, and the environment that only a user who wants Sand3D gets.

The tests that run a program need the pack's own environment (bpy and sand3d; CI's Sand3D job builds it from the pack's lock); elsewhere they
are skipped. The others run anywhere, and never import bpy.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from types import SimpleNamespace

import graft as g

from graft_sand3d import nodes, policy, run, sandbox

PACK = Path(__file__).resolve().parents[1]
ROOT = PACK.parents[2]
HAS_BPY = all(importlib.util.find_spec(m) is not None for m in ("bpy", "sand3d"))
needs_bpy = unittest.skipUnless(HAS_BPY, "needs the graft.sand3d environment (bpy, sand3d)")

DOOR = '''import sand3d as s3d


def door():
    frame = s3d.box("frame", 40, 40, 400)
    leaf = s3d.at(s3d.box("leaf", 300, 20, 380), x=170, z=10)
    s3d.joint("hinge", leaf, s3d.bbox(frame, "+X"), axis="+Z", range=(0, 110))
    return s3d.assembly("door", frame, leaf)
'''

HOSTILE = {
    "file": ("import sand3d as s3d\n\ndef thing():\n    text = open('/etc/passwd').read()\n    return s3d.box('b', 1, 1, 1)\n",
             4, "builtin 'open'"),
    "socket": ("import socket\ns = socket.create_connection(('example.com', 80))\n", 1, "import of 'socket'"),
    "subprocess": ("import sand3d as s3d\nimport subprocess\nsubprocess.run(['sh', '-c', 'echo hi'])\n", 2, "import of 'subprocess'"),
    "os": ("import os\nos.system('echo hi')\n", 1, "import of 'os'"),
    "dunder": ("x = ().__class__.__bases__[0].__subclasses__()\n", 1, "underscore"),
    "export": ("import sand3d as s3d\nb = s3d.box('b', 1, 1, 1)\ns3d.export(b, '/tmp/x.glb')\n", 3, "sand3d.export"),
    "eval": ("x = eval('1 + 1')\n", 1, "builtin 'eval'"),
}


class Context:
    """What the nodes use of a context."""

    def __init__(self, folder: Path) -> None:
        self.folder, self.count, self.cancelled = folder, 0, False
        self.log = SimpleNamespace(info=lambda *a: None, warning=lambda *a: None)

    def temp_path(self, suffix: str) -> Path:
        self.count += 1
        return self.folder / f"t{self.count}{suffix}"

    def check_cancelled(self) -> None:
        pass

    def sink(self):
        return SimpleNamespace(output_dir=str(self.folder / "out"), filename_prefix="graft")

    def emit_file(self, path: Path, mime: str, *, meta=None):
        return SimpleNamespace(path=str(path), mime=mime, meta=meta)


class Temp(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)


class Policy(Temp):
    def test_hostile_programs_are_refused_before_anything_runs_and_the_line_is_named(self):
        for name, (program, line, say) in HOSTILE.items():
            with self.subTest(name):
                # No interpreter that could run anything: the refusal comes before a process is started.
                result = run.execute(program, self.dir / name, python=str(self.dir / "no-python"))
                self.assertEqual(result.status, "ERR_POLICY")
                self.assertEqual(result.line, line)
                self.assertIn(say, result.error)
                self.assertTrue(result.message().startswith(f"line {line}") or f"line {line}:" in result.message())
                self.assertFalse((self.dir / name).exists(), "nothing is written for a refused program")

    def test_what_programs_use_is_allowed(self):
        for program in (DOOR, "import math, random\nimport numpy as np\nimport sand3d as s3d\nb = s3d.box('b', 1, 2, 3)\n"):
            self.assertTrue(policy.check(program), policy.check(program).message())

    def test_the_form_is_told_from_the_program(self):
        self.assertEqual(policy.detect_form(DOOR), "parts")
        self.assertEqual(policy.detect_form("import sand3d as s3d\nb = s3d.box('b', 1, 1, 1)\n"), "flat")

    def test_a_fenced_reply_is_the_program_inside(self):
        self.assertEqual(run.clean_program("Here:\n```python\nx = 1\n```\n<|im_end|>"), "x = 1\n")


class RuntimeGuard(Temp):
    """The worker's audit hook (the layer under the static policy), without bpy."""

    def guard(self):
        sys.path.insert(0, str(PACK / "src" / "graft_sand3d"))
        self.addCleanup(sys.path.remove, str(PACK / "src" / "graft_sand3d"))
        from graft_sand3d import worker

        guard = worker.AuditGuard(self.dir)
        guard.active = True
        return worker, guard

    def test_files_outside_the_job_folder_sockets_and_processes_are_blocked(self):
        worker, guard = self.guard()
        outside = Path(tempfile.gettempdir()).resolve().parent / "graft-sand3d-outside.txt"
        for event, args in [("open", (str(outside), "w", 0)), ("open", ("/etc/hostname", "r", 0)),
                            ("socket.connect", (None, ("1.1.1.1", 80))), ("subprocess.Popen", ("sh", [], None, None)),
                            ("os.system", ("echo",)), ("import", ("ctypes",)), ("os.remove", (str(outside),))]:
            with self.subTest(event=event, args=args[:1]), self.assertRaises(worker.Refused):
                guard(event, args)
        guard("open", (str(self.dir / "model.glb"), "wb", 0))  # its own job folder
        self.assertGreaterEqual(len(guard.denied), 7)


@unittest.skipUnless(sys.platform == "linux" and sandbox.bwrap_status()[0], "bubblewrap confines programs on Linux")
class Bubblewrap(Temp):
    """The process the worker runs in: no network, a read-only system, only the job folder writable."""

    def inside(self, code: str) -> subprocess.CompletedProcess:
        cmd = sandbox.bwrap_command(sandbox.bwrap_status()[0], sys.executable, self.dir, sandbox.clean_env(self.dir))
        cmd = cmd[: cmd.index("--") + 1] + [cmd[cmd.index("--") + 1], "-I", "-c", code]
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60)

    def test_no_network(self):
        done = self.inside("import socket\ntry:\n    socket.create_connection(('1.1.1.1', 53), timeout=5)\n    print('CONNECTED')\n"
                           "except OSError as e:\n    print('refused', e)\n")
        self.assertIn("refused", done.stdout, done.stderr)
        self.assertNotIn("CONNECTED", done.stdout)

    def test_only_the_job_folder_is_writable(self):
        # Beside the job folder, in the home folder and in the system: nothing written there reaches this machine's disk (the
        # system is mounted read-only, the rest is a throwaway root of the sandbox's own).
        outside = [self.dir.parent / f"graft-sand3d-{os.getpid()}.txt", Path.home() / f"graft-sand3d-{os.getpid()}.txt",
                   Path(sys.prefix) / f"graft-sand3d-{os.getpid()}.txt"]
        code = "open('/work/ok.txt', 'w').write('x')\nfor p in %r:\n    try:\n        open(p, 'w').write('x')\n    except OSError as e:\n" \
               "        print('refused', p, e)\n" % [str(p) for p in outside]
        done = self.inside(code)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual((self.dir / "ok.txt").read_text(), "x")
        for path in outside:
            self.assertFalse(path.exists(), path)
        self.assertIn(f"refused {sys.prefix}", done.stdout)


class Pack(unittest.TestCase):
    """B7.0: bpy comes only for a user who wants Sand3D."""

    def test_the_environment_is_its_own_built_on_demand_with_bpy_and_no_torch(self):
        manifest = json.loads((PACK / "graft-plugin.json").read_text(encoding="utf-8"))
        env = manifest["environment"]
        self.assertEqual(env["group"], "sand3d")
        self.assertEqual(env["on_demand"], {"package": "bpy", "license": "GPL-3.0", "why": "Blender as a Python module, which Sand3D programs run on"})
        self.assertNotIn("graft.core", manifest["requires"], "sharing graft.core's environment would bring torch")
        project = tomllib.loads((PACK / "pyproject.toml").read_text(encoding="utf-8"))["project"]
        self.assertIn("bpy==5.2.5", project["dependencies"])
        self.assertIn("sand3d==1.7.0", project["dependencies"])
        lock = tomllib.loads((PACK / "uv.lock").read_text(encoding="utf-8"))
        names = {p["name"] for p in lock["package"]}
        self.assertIn("bpy", names)
        self.assertFalse(names & {"torch", "torchvision"}, "no torch in the Sand3D environment")

    def test_no_other_pack_lists_bpy(self):
        for folder in sorted((ROOT / "python" / "plugins").glob("*/pyproject.toml")):
            if folder.parent == PACK:
                continue
            with self.subTest(folder.parent.name):
                project = tomllib.loads(folder.read_text(encoding="utf-8"))
                deps = [*project["project"].get("dependencies", []), *[d for g_ in project.get("dependency-groups", {}).values() for d in g_ if isinstance(d, str)]]
                self.assertFalse([d for d in deps if re.match(r"(bpy|sand3d)\b", d)])
                lock = folder.parent / "uv.lock"
                if lock.is_file():
                    names = {p["name"] for p in tomllib.loads(lock.read_text(encoding="utf-8")).get("package", [])}
                    self.assertFalse(names & {"bpy", "sand3d"})
                self.assertIsNone(project["tool"]["graft"].get("environment", {}).get("on_demand"))

    def test_nodes_import_without_bpy(self):
        done = subprocess.run([sys.executable, "-c", "import sys, graft_sand3d.nodes; print('bpy' in sys.modules)"],
                              capture_output=True, text=True, env={**os.environ}, timeout=60)
        self.assertEqual(done.stdout.strip(), "False", done.stderr)


class Nodes(Temp):
    def test_an_empty_program_is_an_error(self):
        with self.assertRaisesRegex(g.UserError, "empty"):
            nodes.run_sand3d_program(Context(self.dir), program="  \n", form="auto", timeout_s=30, memory_mb=2048)

    def test_a_refused_program_names_its_line(self):
        with self.assertRaisesRegex(g.UserError, r"(?s)was refused: .*line 2: import of 'socket'"):
            nodes.run_sand3d_program(Context(self.dir), program="x = 1\nimport socket\n", form="auto", timeout_s=30, memory_mb=2048)

    def test_save_writes_the_glb_the_usd_layer_and_the_program_under_one_number(self):
        (self.dir / "a.glb").write_bytes(b"glTF" + bytes(16))
        (self.dir / "a.usda").write_text("#usda 1.0\n")
        glb, usd = SimpleNamespace(path=str(self.dir / "a.glb")), SimpleNamespace(path=str(self.dir / "a.usda"))
        ctx = Context(self.dir)
        first = nodes.save_sand3d_model(ctx, glb=glb, usd=usd, program="x = 1\n", filename_prefix="models/door")
        second = nodes.save_sand3d_model(ctx, glb=glb, usd=None, program=None, filename_prefix="models/door")
        out = self.dir / "out" / "models"
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["door_00001.glb", "door_00001.py", "door_00001.usda", "door_00002.glb"])
        self.assertEqual(Path(first["file"].path).name, "door_00001.glb")
        self.assertEqual(first["file"].meta["files"], ["door_00001.glb", "door_00001.usda", "door_00001.py"])
        self.assertEqual(Path(second["file"].path).name, "door_00002.glb")
        with self.assertRaisesRegex(g.UserError, "not a glTF"):
            (self.dir / "b.glb").write_bytes(b"nope")
            nodes.save_sand3d_model(ctx, glb=SimpleNamespace(path=str(self.dir / "b.glb")), filename_prefix="x")

    def test_the_check_says_no_without_failing_the_run(self):
        ctx = Context(self.dir)
        empty = nodes.check_sand3d_program(ctx, program=" \n", form="auto", timeout_s=30, memory_mb=2048)
        self.assertEqual(empty, {"runs": False, "message": "the program is empty"})
        refused = nodes.check_sand3d_program(ctx, program="x = 1\nimport socket\n", form="auto", timeout_s=30, memory_mb=2048)
        self.assertFalse(refused["runs"])
        self.assertRegex(refused["message"], r"(?s)^the program was refused: .*line 2: import of 'socket'")
        self.assertFalse(any(p.name.endswith(".sand3d-check") for p in self.dir.iterdir()), "the job folder is removed")

    def test_a_prefix_never_leaves_the_output_folder(self):
        self.assertEqual(nodes.safe_prefix("../../etc/x", "sand3d"), ("etc", "x"))
        self.assertEqual(nodes.safe_prefix("C:\\a\\con", "sand3d"), ("C_/a", "_con"))
        self.assertEqual(nodes.safe_prefix("", "sand3d"), ("", "sand3d"))


def glb_json(path: Path) -> dict:
    data = path.read_bytes()
    size = int.from_bytes(data[12:16], "little")
    return json.loads(data[20 : 20 + size])


@needs_bpy
class Programs(Temp):
    """Programs run in the confined worker of the pack's own environment."""

    def test_a_joint_is_in_the_glb_and_in_the_usd_layer(self):
        result = run.execute(DOOR, self.dir / "job")
        self.assertTrue(result.ok, result.message() + result.log)
        self.assertEqual(result.joints, ["hinge"])
        self.assertEqual(sorted(result.parts), ["door", "frame", "leaf"])
        gltf = glb_json(result.glb)
        pivot = next(n for n in gltf["nodes"] if n.get("name") == "hinge")
        self.assertEqual(pivot["extras"]["s3d_joint"]["type"], "revolute")
        self.assertEqual([gltf["nodes"][i]["name"] for i in pivot["children"]], ["leaf"])
        usda = result.usd.read_text(encoding="utf-8")
        self.assertTrue(usda.startswith("#usda 1.0"))
        joints = re.findall(r'def PhysicsRevoluteJoint "(\w+)"', usda)
        self.assertEqual(joints, ["hinge"])
        block = usda[usda.index('def PhysicsRevoluteJoint "hinge"'):]
        block = block[: block.index("}")]
        self.assertRegex(block, r"rel physics:body0 = <[^>]*/door>")
        self.assertRegex(block, r"rel physics:body1 = <[^>]*/leaf>")
        self.assertRegex(block, r'uniform token physics:axis = "[XYZ]"')
        self.assertIn("physics:localRot0", block)
        self.assertRegex(block, r"float physics:upperLimit = 110")
        self.assertIn('def Mesh "leaf"', usda)
        self.assertIn('def Mesh "frame"', usda)

    def test_the_template_program_runs(self):
        template = json.loads((ROOT / "assets" / "templates" / "sand3d-program.graft").read_text(encoding="utf-8"))
        program = template["nodes"]["n_program"]["inputs"]["value"]["value"]
        result = run.execute(program, self.dir / "job")
        self.assertTrue(result.ok, result.message() + result.log)
        self.assertEqual(sorted(result.joints), ["hinge", "hinge_2"])
        self.assertIn("post", result.parts)

    def test_the_dataset_examples_run(self):
        for path in sorted((PACK / "examples").glob("*.graft")):
            with self.subTest(path.name):
                graph = json.loads(path.read_text(encoding="utf-8"))
                program = graph["nodes"]["n_program"]["inputs"]["value"]["value"]
                self.assertIn("CC BY 4.0", graph["meta"]["description"])
                self.assertIn("Sandflow", graph["meta"]["description"])
                result = run.execute(program, self.dir / path.stem)
                self.assertTrue(result.ok, result.message() + result.log)
                self.assertTrue(result.parts)

    def test_a_parts_program_without_a_call_gets_its_first_function_called(self):
        program = "import sand3d as s3d\n\ndef cup():\n    return s3d.cylinder('cup', 60, 80)\n\ndef unused():\n    raise RuntimeError('not this one')\n"
        result = run.execute(program, self.dir / "job")
        self.assertTrue(result.ok, result.message() + result.log)
        self.assertEqual(result.parts, ["cup"])
        self.assertEqual(result.details["form"], "parts")

    def test_a_failure_names_the_line(self):
        program = "import sand3d as s3d\n\ndef thing():\n    b = s3d.box('b', 10, 10, 10)\n    return 1 / 0\n"
        result = run.execute(program, self.dir / "job")
        self.assertEqual(result.status, "ERR_EXEC")
        self.assertEqual(result.line, 5)
        self.assertIn("ZeroDivisionError", result.error)
        self.assertTrue(result.message().startswith("line 5: "))

    def test_an_endless_loop_is_stopped_at_the_time_limit_and_its_line_is_named(self):
        program = "import sand3d as s3d\n\ndef forever():\n    n = 0\n    while True:\n        n += 1\n"
        result = run.execute(program, self.dir / "job", timeout=15)
        self.assertEqual(result.status, "ERR_TIMEOUT")
        self.assertIn(result.line, (5, 6), result.log)
        self.assertIn("15 s", result.error)

    def test_too_much_memory_is_a_limit(self):
        program = "import sand3d as s3d\n\ndef big():\n    x = [0.5] * (1 << 31)\n    return s3d.box('b', 1, 1, 1)\n"
        result = run.execute(program, self.dir / "job", memory_mb=1536)
        self.assertIn(result.status, ("ERR_LIMIT", "ERR_EXEC"))
        self.assertIn("memory", result.error.lower())

    def test_the_check_says_yes_for_a_program_that_builds_and_names_the_line_of_one_that_fails(self):
        ctx = Context(self.dir)
        ok = nodes.check_sand3d_program(ctx, program=DOOR, form="auto", timeout_s=120, memory_mb=4096)
        self.assertTrue(ok["runs"], ok["message"])
        self.assertRegex(ok["message"], r"^runs: door \(parts program\), 3 parts, 1 joints, ")
        bad = "import sand3d as s3d\n\ndef thing():\n    b = s3d.box('b', 10, 10, 10)\n    return 1 / 0\n"
        failed = nodes.check_sand3d_program(ctx, program=bad, form="auto", timeout_s=120, memory_mb=4096)
        self.assertFalse(failed["runs"])
        self.assertTrue(failed["message"].startswith("the program failed: line 5: ZeroDivisionError"), failed["message"])
        self.assertFalse(any(p.name.endswith(".sand3d-check") for p in self.dir.iterdir()), "the job folder is removed")

    def test_the_node_gives_both_files_and_saves_them(self):
        ctx = Context(self.dir)
        out = nodes.run_sand3d_program(ctx, program=DOOR, form="auto", timeout_s=120, memory_mb=4096)
        self.assertEqual(out["glb"].mime, "model/gltf-binary")
        self.assertEqual(out["usd"].mime, "model/vnd.usda")
        self.assertEqual(out["joints"], ["hinge"])
        self.assertIn("1 joints (hinge)", out["log"])
        self.assertFalse(any(p.name.endswith(".sand3d-job") for p in self.dir.iterdir()), "the job folder is removed")
        saved = nodes.save_sand3d_model(ctx, glb=out["glb"], usd=out["usd"], program=DOOR, filename_prefix="door")
        self.assertEqual(saved["file"].meta["files"], ["door_00001.glb", "door_00001.usda", "door_00001.py"])


if __name__ == "__main__":
    unittest.main()
