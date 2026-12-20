"""Plugins load one by one: a broken one is named and left out, the others are served. A published plugin keeps
loading while the SDK words its own inputs anew.

Run in a worker environment: `python -m unittest discover -s python/graft-worker/tests`."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import graft
from graft import cli, declarations, loaders, manifest, manifest_check, memory, opaque_registry
from graft.categories import CATEGORIES
from graft_worker import _protocol as p
from graft_worker import preview
from graft_worker.executor import current_choice
from graft_worker.fakehost import FakeHost, InitRefused
from graft_worker.plugins import PluginSet
from graft_worker.rollback import Registrations

REPO = Path(__file__).parents[3]
FIXTURES = Path(__file__).parent / "fixtures"
HELLO = REPO / "examples" / "plugins" / "hello-image"
DIAG = REPO / "python" / "graft-worker" / "plugins" / "graft-diag"

NODE = """
@g.node(id={id!r}, title={id!r}, category="demo", inputs=[In("value", "Int", default=1)], outputs=[Out("value", "Int")])
def {fn}(ctx, *, value):
    return {{"value": value + 1}}
"""


def node(id: str, fn: str = "run") -> str:
    return NODE.format(id=id, fn=fn)


class Plugins(unittest.TestCase):
    """Plugin folders made for one test; what they register is taken back after it."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        registrations = Registrations([temp.name, str(HELLO)])
        self.addCleanup(registrations.restore, registrations.snapshot())

    def plugin(self, package: str, code: str, *, requires: dict[str, str] | None = None) -> Path:
        root = self.dir / package
        (root / "src" / package).mkdir(parents=True)
        (root / "src" / package / "__init__.py").write_text("", encoding="utf-8")
        (root / "src" / package / "nodes.py").write_text("import graft as g\nfrom graft import In, Out\n" + code, encoding="utf-8")
        needs = "".join(f'"{k}" = "{v}"\n' for k, v in (requires or {}).items())
        (root / "pyproject.toml").write_text(
            f'[project]\nname = "{package}"\nversion = "0.1.0"\n[tool.graft]\nname = "{package.replace("_", ".")}"\ntitle = "{package}"\n'
            f'modules = ["{package}.nodes"]\n[tool.graft.requires]\n{needs}', encoding="utf-8")
        return root

    def host(self, *loads: p.PluginLoad) -> tuple[FakeHost, p.Init]:
        paths = os.pathsep.join(str(REPO / "python" / d / "src") for d in ("graft-sdk", "graft-worker"))
        host = FakeHost(self.dir, quiet, isolated=False, extra_env={"PYTHONPATH": paths, "PYTHONDONTWRITEBYTECODE": "1"})
        self.addCleanup(host.shutdown)
        dirs = p.WorkerDirs(temp=str(self.dir / "t"), cache=str(self.dir / "c"), outputs=str(self.dir / "o"))
        settings = p.WorkerSettings(device_index=0, memory_mode="auto", attention="sdpa", deterministic=False, preview_method="none")
        return host, p.Init(worker_id="w", env_id="e", plugins=list(loads), settings=settings, dirs=dirs, path_map=[], shm_prefix="gt", log_level="info")


def load_of(root: Path, name: str | None = None) -> p.PluginLoad:
    """What the host sends for a plugin folder: the hashes of its manifest, when there is one."""
    file = root / "graft-plugin.json"
    built = json.loads(file.read_text(encoding="utf-8")) if file.is_file() else {"name": name, "version": "0.1.0", "manifest_hash": "", "nodes": []}
    return p.PluginLoad(name=built["name"], version=built["version"], root=str(root), manifest_hash=built["manifest_hash"],
                        interface_hash=manifest.interface_hash(built["nodes"]))


def quiet(_: str) -> None:
    pass


class BrokenPlugins(Plugins):
    def registered(self) -> dict[str, object]:
        return {"nodes": [d.spec["id"] for d in declarations()], "loaders": dict(loaders.loaders()), "opaque": opaque_registry.opaque_classes(),
                "plugin": copy.deepcopy(graft.decl._PLUGIN_DECLS), "held": dict(memory._HELD), "path": list(sys.path),
                "modules": {m for m in sys.modules if m.partition(".")[0] in ("half_way", "other_pack")}}

    def test_a_plugin_that_fails_half_way_leaves_nothing_behind(self):
        # Another pack's table, as families and recipes are in graft_core: first taken by a plugin that loads.
        pack = self.plugin("other_pack", "TABLE = {}\nLIMIT = 1\n" + node("Pack"))
        manifest.build(pack)
        broken = self.plugin("half_way", f"""
import other_pack.nodes
from half_way import helper
g.arch_spec("half", "Half")
g.model_rule("half_model", tensors=[{{"name": "x"}}])
g.declare_model(id="half")
g.category_label("half", "Half")
@g.model_loader("half_way.load")
def load(descriptor):
    return None
@g.opaque("half.way.thing")
class Thing:
    def to_bundle(self): ...
    @classmethod
    def from_bundle(cls, tensors, meta): ...
other_pack.nodes.TABLE["half"] = load
other_pack.nodes.LIMIT = 2
{node("Half")}
raise RuntimeError("boom")
""")
        (broken / "src" / "half_way" / "helper.py").write_text("", encoding="utf-8")
        plugins = PluginSet()
        plugins.load_all([load_of(pack)], quiet)
        self.assertEqual(plugins.failed, {})
        before = self.registered()
        second = PluginSet()
        second.load_all([load_of(pack), load_of(broken, "half.way")], quiet)
        self.assertEqual(list(second.failed), ["half.way"])
        self.assertEqual(second.failed["half.way"].message, "plugin half.way: RuntimeError: boom")
        self.assertIn("raise RuntimeError", second.failed["half.way"].detail)
        self.assertEqual(self.registered(), before)
        table = sys.modules["other_pack.nodes"]
        self.assertEqual((table.TABLE, table.LIMIT), ({}, 1))

    def test_a_module_the_broken_plugin_imported_registers_again_for_the_next(self):
        pack = self.plugin("other_pack", node("Pack"))
        manifest.build(pack)
        self.forget("other_pack")
        broken = self.plugin("half_way", f"import sys\nsys.path.append({str(pack / 'src')!r})\nimport other_pack.nodes\nsys.exit(3)\n")
        plugins = PluginSet()
        plugins.load_all([load_of(broken, "half.way"), load_of(pack)], quiet)
        self.assertEqual(plugins.failed["half.way"].message, "plugin half.way: SystemExit: 3")
        self.assertEqual(plugins.node_types(), ["other.pack@1.0/Pack"])

    def forget(self, package: str) -> None:
        """As in a new process: the manifest was built in this one."""
        for name in [m for m in sys.modules if m.partition(".")[0] == package]:
            del sys.modules[name]
        graft.decl._REGISTRY[:] = [d for d in graft.decl._REGISTRY if not d["fn"].__module__.startswith(package)]

    def test_what_a_plugin_needs_loads_first_and_takes_it_along_when_it_fails(self):
        first = self.plugin("a_needs", node("First"), requires={"b.base": "^0.1"})
        base = self.plugin("b_base", "import a_package_that_is_not_there")
        last = self.plugin("c_needs", node("Last"), requires={"a.needs": "^0.1"})
        plugins = PluginSet()
        said: list[str] = []
        plugins.load_all([load_of(first, "a.needs"), load_of(base, "b.base"), load_of(last, "c.needs")], said.append)
        self.assertEqual(list(plugins.failed), ["b.base", "a.needs", "c.needs"])
        self.assertEqual(plugins.failed["b.base"].kind, "dependency")
        self.assertIn("plugin b.base cannot be imported: No module named 'a_package_that_is_not_there'", plugins.failed["b.base"].message)
        self.assertEqual(plugins.failed["a.needs"].message, "plugin a.needs needs b.base, which could not be loaded")
        self.assertEqual(plugins.failed["c.needs"].message, "plugin c.needs needs a.needs, which could not be loaded")
        error = plugins.init_error()
        self.assertEqual(error.message, plugins.failed["b.base"].message)
        self.assertIn("plugin c.needs", error.detail)
        self.assertEqual(said[0], "importing plugin b.base")

    def test_grafts_own_packs_load_first(self):
        said: list[str] = []
        PluginSet().load_all([load_of(self.dir / name, name) for name in ("acme.one", "graft.b", "acme.two", "graft.a")], said.append)
        self.assertEqual([line for line in said if line.startswith("importing")], [f"importing plugin {n}" for n in ("graft.b", "graft.a", "acme.one", "acme.two")])

    def test_the_previews_of_an_architecture_are_those_of_the_plugin_that_has_them_first(self):
        one, two = self.plugin("pre_one", node("One")), self.plugin("pre_two", node("Two"))
        for root, value in ((one, 1.0), (two, 2.0)):
            (root / "preview_matrices.json").write_text(json.dumps({"shared": {"factors": [[value] * 3]}, root.name: {"factors": [[value] * 3]}}), encoding="utf-8")
            manifest.build(root)
        self.forget("pre_one")
        self.forget("pre_two")
        plugins = PluginSet()
        plugins.load_all([load_of(one), load_of(two)], quiet)
        self.assertEqual(plugins.failed, {})
        self.assertEqual([preview.matrix_for(a)[0][0][0] for a in ("shared", "pre_one", "pre_two")], [1.0, 1.0, 2.0])
        self.assertEqual([w for w in plugins.warnings if "preview" in w],
                         ["plugin pre.two: its latent previews for shared are not used, another plugin that loaded first has some"])

    def test_a_worker_serves_the_good_plugin_beside_the_broken_ones(self):
        half = self.plugin("half_way", node("Half") + "\n@g.node(id='Other', titel='Other')\ndef other(ctx): ...\n")
        dead = self.plugin("dead_one", "raise RuntimeError('dead')")
        needs = self.plugin("needs_dead", node("Needs"), requires={"dead.one": "^0.1"})
        host, init = self.host(load_of(needs, "needs.dead"), load_of(half, "half.way"), load_of(dead, "dead.one"), load_of(DIAG), load_of(HELLO))
        host.handshake(init)
        ready = host.ready
        self.assertIn("example.image@1.0/Vignette", ready.nodes)
        self.assertEqual({n.partition("@")[0] for n in ready.nodes}, {"example.image", "graft.diag"})
        failed = {f.plugin: f.error.message for f in ready.failed}
        self.assertEqual(set(failed), {"half.way", "dead.one", "needs.dead"})
        self.assertTrue(failed["half.way"].startswith("plugin half.way: TypeError: node() "), failed["half.way"])

        def run(task: int, node_type: str, entry: str, want: str, **inputs: p.ValueDesc) -> object:
            return host.run_task(p.Execute(task=task, job="j", node_path="n", node_type=node_type, entry=entry, want=[want], hints=p.ExecHints(),
                                           inputs=inputs, preview=p.PreviewSpec(enabled=False, max_side=64, min_interval_ms=100)), timeout=60)

        picture = run(1, "graft.diag@1.0/TensorSource", "graft_diag.nodes:tensor_source", "image")
        end = run(2, "example.image@1.0/Vignette", "example_image.nodes:vignette", "image", image=picture.outputs["image"])
        self.assertIsInstance(end, p.WorkerResult)
        self.assertEqual(end.outputs["image"].ty, "Image")
        # A run that was planned before the app heard of it gets the reason, not "does not serve".
        end = run(3, "half.way@1.0/Half", "half_way.nodes:run", "value")
        self.assertEqual(end.error.message, failed["half.way"])

    def test_a_worker_that_can_load_no_plugin_says_so(self):
        host, init = self.host(load_of(self.plugin("dead_one", "raise RuntimeError('dead')"), "dead.one"))
        with self.assertRaisesRegex(InitRefused, "plugin dead.one: RuntimeError: dead"):
            host.handshake(init)


class Interface(Plugins):
    def load(self, load: p.PluginLoad) -> PluginSet:
        plugins = PluginSet()
        plugins.load_all([load], quiet)
        return plugins

    def test_a_word_the_sdk_changes_does_not_stop_a_plugin(self):
        root = self.plugin("acme", """
@g.node(id="Load", title="Load", category="demo", inputs=[g.residency_input()], outputs=[Out("value", "Int")])
def load(ctx, *, residency):
    return {"value": 1}
""")
        manifest.build(root)
        sent = load_of(root)
        spec = next(d.spec for d in declarations() if d.spec["id"] == "Load")
        spec["inputs"][0]["description"] += " Reworded in a later SDK."
        plugins = self.load(sent)
        self.assertEqual(plugins.failed, {})
        self.assertIn("a text or a default changed", plugins.warnings[0])
        # Without the interface hash the hash of everything decides, as before.
        sent.interface_hash = None
        self.assertIn("changed since the manifest was built", self.load(sent).failed["acme"].message)

    def test_another_port_or_type_is_refused(self):
        root = self.plugin("acme", node("Add"))
        manifest.build(root)
        sent = load_of(root)
        self.assertEqual(self.load(sent).failed, {})
        spec = next(d.spec for d in declarations() if d.spec["id"] == "Add")
        original = copy.deepcopy(spec)
        for change in (lambda s: s["inputs"][0].update(name="number"), lambda s: s["outputs"][0].update(ty="Float"), lambda s: s.update(version="1.1"),
                       lambda s: s["inputs"].append({"name": "more", "ty": "Int"}), lambda s: s["inputs"][0].update(variadic={"min": 0, "max": None})):
            change(spec)
            self.assertIn("its declarations changed", self.load(sent).failed["acme"].message)
            spec.clear()
            spec.update(copy.deepcopy(original))
        self.assertEqual(self.load(sent).failed, {})

    def test_the_hash_is_the_hosts(self):
        """The same file is checked against the Rust function in crates/graft-types/src/manifest_hash.rs."""
        for case in json.loads((FIXTURES / "interface_hash.json").read_text(encoding="utf-8")):
            with self.subTest(case["why"]):
                self.assertEqual(manifest.interface_hash(case["nodes"]), case["hash"])

    def test_a_package_does_not_take_the_nodes_of_one_whose_name_it_begins(self):
        acme, extra = self.plugin("acme", node("One")), self.plugin("acme_extra", node("Two"))
        alone = manifest.collect(acme)
        manifest.collect(extra)
        self.assertEqual([n["id"] for n in manifest.collect(acme)["nodes"]], ["One"])
        self.assertEqual(manifest.collect(acme)["manifest_hash"], alone["manifest_hash"])
        self.assertEqual([n["id"] for n in manifest.collect(extra)["nodes"]], ["Two"])


class Check(Plugins):
    def check(self, code: str) -> manifest_check.Report:
        root = self.plugin("acme", code)
        manifest.build(root)
        return manifest_check.check(root)

    def test_an_undeclared_type_variable_is_a_problem(self):
        report = self.check("""
@g.node(id="Bare", title="Bare", category="demo", inputs=[In("a", "Latent"), In("b", "List<Latent<A>>"), In("c", "Model<B: sdxl>")],
        outputs=[Out("a", "T")], type_params={"A": g.arch()})
def bare(ctx, **_):
    return {}
""")
        self.assertEqual([x.split(":")[0] for x in report.problems], ["Bare.c (Model<B", "Bare.a (T)", "Bare"])
        self.assertIn("port 'a' has the type 'Latent', which needs to say of what: Latent<...>", report.problems[2])

    def test_a_gpu_node_names_the_models_it_uses(self):
        ports = '[In("model", "Model<A>"), In("file", "ModelFile<vae>"), In("image", "Image")]'
        report = self.check(f"""
@g.node(id="Gpu", title="Gpu", category="image", device="gpu", models=["model"], inputs={ports}, type_params={{"A": g.arch()}})
def gpu(ctx, **_):
    return {{}}
@g.node(id="Cpu", title="Cpu", category="image", device="cpu", inputs={ports}, type_params={{"A": g.arch()}})
def cpu(ctx, **_):
    return {{}}
""")
        self.assertEqual(report.problems, [])
        self.assertEqual(len(report.warnings), 1, report.warnings)
        self.assertTrue(report.warnings[0].startswith("Gpu.file (ModelFile<vae>)"), report.warnings[0])

    def test_a_plugin_that_cannot_be_imported_is_one_line_with_the_place(self):
        """Whatever a module raises, not only a missing import: the line in the plugin, and why."""
        cases = {"no_dot": ("\n@g.model_loader('load')\ndef load(descriptor):\n    return None\n", 4, "ValueError: ", "loader name 'load'"),
                 "missing": ("\nimport graft_no_such_module\n", 4, "ModuleNotFoundError: ", "graft_no_such_module"),
                 "broken": ("\ndef half(:\n", 4, "SyntaxError: ", "invalid syntax"),
                 "two_lines": ("\nraise ValueError('one\\ntwo')\n", 4, "ValueError: ", "one two")}
        for package, (code, line, kind, reason) in cases.items():
            with self.subTest(package):
                root = self.plugin(package, code)
                report = manifest_check.check(root)
                self.assertEqual(len(report.problems), 1, report.problems)
                said = report.problems[0]
                self.assertTrue(said.startswith(f"{root.resolve() / 'src' / package / 'nodes.py'}:{line}: {kind}"), said)
                self.assertIn(reason, said)
                self.assertNotIn("\n", said)
                err = io.StringIO()
                with contextlib.redirect_stderr(err):
                    self.assertEqual(cli.main(["build-manifest", str(root)]), 2)
                self.assertEqual(err.getvalue(), f"error: {said}\n")

    def test_a_category_outside_the_tree_is_a_warning(self):
        report = self.check(node("Odd") + node("Even", "even").replace('"demo"', '"image/io"') + "g.category_label('image/io', 'Files')\n")
        self.assertEqual(report.problems, [])
        self.assertEqual(len(report.warnings), 2, report.warnings)
        self.assertIn("category 'demo' (Odd)", report.warnings[0])
        self.assertIn("labelled 'Files', but every other plugin calls it 'Load and Save'", report.warnings[1])

    def test_the_category_tree_is_the_one_the_packs_and_the_contract_have(self):
        text = (REPO / "docs/contracts/plugin-manifest.md").read_text(encoding="utf-8")
        written = {}
        for row in re.findall(r"^\| (`[^|]+) \| (.*?) ?\|$", text.partition("### 3.1")[2].partition("## 4.")[0], re.M):
            (top, label), = re.findall(r"`([^`]+)` (.+)", row[0])
            written[top] = label
            written |= {f"{top}/{path}": of for path, of in re.findall(r"`([^`]+)` ([^,]+)", row[1])}
        self.assertEqual(written, CATEGORIES)
        for file in sorted(REPO.glob("python/plugins/*/graft-plugin.json")) + [DIAG / "graft-plugin.json", HELLO / "graft-plugin.json"]:
            with self.subTest(file.parent.name):
                self.assertEqual(manifest_check._check_categories(json.loads(file.read_text(encoding="utf-8"))), [])

    def test_former_names_are_free_and_claimed_once(self):
        report = self.check("""
@g.node(id="Sort", title="Sort", category="demo", was=["Order", "Join"],
        inputs=[In("frames", "Int", was=["length", "count"]), In("count", "Int", was=["length"]),
                In("by", "String", choices=["score", "left"], choices_were={"score": "left", "right": "down"})],
        outputs=[Out("a", "Int", was=["b", "b"]), Out("c", "Int", was=["b", "c"])])
def sort(ctx, **_):
    return {}
@g.node(id="Join", title="Join", category="demo", was=["Order"])
def join(ctx):
    return {}
""")
        text = "\n".join(report.problems)
        for line in ("'Order' is a former name of two nodes, 'Join' and 'Sort'",
                     "node 'Sort' was 'Join', but 'Join' is the name of another node now",
                     "Sort: output 'a' lists its former name 'b' twice",
                     "Sort: 'length' is a former name of two inputs, 'frames' and 'count'",
                     "Sort: input 'frames' was 'count', but 'count' is the name of another input now",
                     "Sort: 'b' is a former name of two outputs, 'a' and 'c'",
                     "Sort: output 'c' was 'c', but 'c' is the name of that output now",
                     "Sort.by: 'score' is a choice now, so it cannot be a former name of 'left'",
                     "Sort.by: choices_were says 'right' is now 'down', which is not one of its choices"):
            self.assertIn(line, text)
        self.assertEqual(len(report.problems), 9, report.problems)


class Names(Plugins):
    """`was` and `choices_were`: what the manifest says, and a choice that arrives over a link."""

    def port(self, *args: object, **named: object) -> dict[str, object]:
        return graft.In(*args, **named).spec()

    def test_the_manifest_says_them_only_when_there_are_some(self):
        before = {"name": "n", "ty": "String", "constraints": {"choices": ["a"]}, "widget": {"select": {}}}
        self.assertEqual(self.port("n", "String", choices=["a"]), before)
        self.assertEqual(self.port("n", "String", choices=["a"], was=["m"], choices_were={"b": "a"}),
                         {**before, "aliases": ["m"], "constraints": {"choices": ["a"], "choice_aliases": {"b": "a"}}})
        self.assertEqual(graft.Out("n", "Int").spec(), {"name": "n", "ty": "Int"})
        self.assertEqual(graft.Out("n", "Int", was=["m"]).spec(), {"name": "n", "ty": "Int", "aliases": ["m"]})
        root = self.plugin("acme", node("One") + node("Two", "two").replace("title='Two'", "title='Two', was=['Old']"))
        one, two = manifest.collect(root)["nodes"]
        self.assertNotIn("aliases", one)
        self.assertEqual(two["aliases"], ["Old"])
        file = root / "pyproject.toml"
        text = file.read_text(encoding="utf-8")
        file.write_text(text.replace('title = "acme"', 'title = "acme"\nsubgraph_nodes = [{ id = "Call", version = "1.0", file = "x.json", was = ["Run"] }]'), encoding="utf-8")
        self.assertEqual(manifest.collect(root)["subgraph_nodes"], [{"id": "Call", "version": "1.0", "file": "x.json", "aliases": ["Run"]}])

    def test_a_former_choice_over_a_link_is_the_current_one(self):
        port = self.port("order", "String", choices=["score", "left_right"], choices_were={"left_to_right": "left_right"})
        for given, read in (("left_to_right", "left_right"), ("score", "score"), ("other", "other"), (None, None),
                            (["left_to_right", "score"], ["left_right", "score"])):
            self.assertEqual(current_choice(port, given), read)
        self.assertEqual(current_choice(self.port("order", "String"), "left_to_right"), "left_to_right")
        root = self.plugin("acme", """
@g.node(id="Sort", title="Sort", category="demo", outputs=[Out("text", "String")],
        inputs=[In("order", "String", choices=["score", "left_right"], choices_were={"left_to_right": "left_right"}), In("more", "String", variadic=(0, None),
                choices=["score", "left_right"], choices_were={"left_to_right": "left_right"})])
def sort(ctx, *, order, more):
    return {"text": " ".join([order, *more])}
""")
        manifest.build(root)
        host, init = self.host(load_of(root))
        host.handshake(init)
        old = p.ValueDesc(ty="String", repr=p.ValueReprInline(value="left_to_right"))
        end = host.run_task(p.Execute(task=1, job="j", node_path="n", node_type="acme@1.0/Sort", entry="acme.nodes:sort", want=["text"], hints=p.ExecHints(),
                                      inputs={"order": old, "more.0": old}, preview=p.PreviewSpec(enabled=False, max_side=64, min_interval_ms=100)), timeout=60)
        self.assertIsInstance(end, p.WorkerResult, end)
        self.assertEqual(end.outputs["text"].repr.value, "left_right left_right")


class Images(Plugins):
    """What the worker does with a result that is not the Image of the contract, `[batch, height, width, 3]`."""

    def test_an_image_of_another_form(self):
        root = self.plugin("pictures", """
import torch

@g.node(id="Picture", title="Picture", category="demo", inputs=[In("shape", "List<Int>"), In("several", "Bool", default=False)],
        outputs=[Out("image", "Image"), Out("more", "List<Image>")])
def picture(ctx, *, shape, several):
    image = torch.full([int(n) for n in shape], 1.25)
    return {"image": image, "more": [image] if several else []}
""")
        manifest.build(root)
        host, init = self.host(load_of(root))
        said: list[str] = []
        host.say = said.append
        host.handshake(init)

        def run(task: int, *shape: int, several: bool = False) -> object:
            def value(v, ty):
                return p.ValueDesc(ty=ty, repr=p.ValueReprInline(value=v))

            said.clear()
            return host.run_task(p.Execute(task=task, job="j", node_path="n", node_type="pictures@1.0/Picture", entry="pictures.nodes:picture", want=["image", "more"],
                                           hints=p.ExecHints(), inputs={"shape": value(list(shape), "List<Int>"), "several": value(several, "Bool")},
                                           preview=p.PreviewSpec(enabled=False, max_side=64, min_interval_ms=100)), timeout=60)

        self.assertIsInstance(run(1, 1, 4, 4, 3), p.WorkerResult)  # 1.25 is outside 0..1 and nobody is told
        self.assertFalse([line for line in said if "not quite an Image" in line], said)
        for task, several in ((2, False), (3, True)):
            end = run(task, 1, 4, 4, 4, several=several)
            self.assertIsInstance(end, p.WorkerResult)  # workflows with such a node ran, and go on running
            self.assertEqual(end.outputs["image"].meta.channels, 4)
            told = " ".join(line for line in said if "not quite an Image" in line)
            self.assertIn("pictures@1.0/Picture", told)
            self.assertEqual("'more'" in told, several, told)
        end = run(4, 4, 4, 3)  # this one never came through
        self.assertIsInstance(end, p.WorkerFailed)
        self.assertIn("pictures@1.0/Picture returned an output 'image' that is no Image: it has the shape [4, 4, 3]", end.error.message)


class RunNode(unittest.TestCase):
    """`run_node --pythonpath`: a checkout's worker, with graft_worker only on PYTHONPATH (the family checks run this way)."""

    def test_a_worker_that_is_only_on_pythonpath_runs_a_node(self):
        import subprocess

        paths = os.pathsep.join(str(REPO / "python" / d / "src") for d in ("graft-sdk", "graft-worker"))
        env = {**os.environ, "PYTHONPATH": paths, "PYTHONDONTWRITEBYTECODE": "1"}
        with tempfile.TemporaryDirectory() as tmp:
            chain = Path(tmp) / "chain.json"
            chain.write_text(json.dumps([{"id": "e", "node": "Echo", "inputs": {"value": "hello"}}]), encoding="utf-8")
            done = subprocess.run([sys.executable, "-m", "graft_worker.run_node", str(DIAG), "--chain", str(chain), "--out", str(Path(tmp) / "out"),
                                   "--pythonpath"], env=env, capture_output=True, text=True, timeout=120)
            self.assertEqual(done.returncode, 0, done.stdout[-1500:] + done.stderr[-1500:])
            self.assertIn("hello", (Path(tmp) / "out" / "e.result.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
