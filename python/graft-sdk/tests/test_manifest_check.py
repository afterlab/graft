"""`graft check`: the list of known architectures and detection sub-types comes from the packs that are installed, so a pack added
to Graft needs no edit here and a plugin using another pack's model filter does not fail.

Run in a worker environment: `python -m unittest discover -s python/graft-sdk/tests`."""

from __future__ import annotations

import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

from graft import manifest_check


def installed_pack(root: Path, name: str, *, archs=(), subtypes=()) -> str:
    """A pack folder with its written manifest and a src folder, as the packs of the repository are laid out; the src path."""
    (root / "src").mkdir(parents=True)
    manifest = {"name": name, "archs": [{"id": a, "title": a} for a in archs], "model_rules": [{"kind": "text_encoder", "subtype": s} for s in subtypes]}
    (root / "graft-plugin.json").write_text(json.dumps(manifest), encoding="utf-8")
    return str(root / "src")


def plugin(arch_filter: str, requires: dict | None = None) -> dict:
    node = {"id": "Load", "inputs": [{"name": "file", "ty": "ModelFile<x>", "widget": {"model": {"arch": arch_filter}}}], "outputs": []}
    return {"archs": [], "nodes": [node], "model_rules": [], **({"requires": requires} if requires else {})}


class Known(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.saved = list(sys.path)
        self.addCleanup(lambda: sys.path.__setitem__(slice(None), self.saved))
        # Only the packs a test installs are known: leave out the ones this environment has.
        sys.path[:] = [p for p in sys.path if not (Path(p or ".").resolve().parent / manifest_check.MANIFEST_FILE).is_file()]

    def install(self, folder: str, name: str, **kw):
        sys.path.append(installed_pack(Path(self.tmp.name) / folder, name, **kw))

    def test_a_subtype_another_installed_pack_declares_is_not_reported(self):
        self.install("core", "graft.core", archs=["sdxl"])
        self.install("flux", "graft.flux2", subtypes=["mistral3_24b"])
        report = manifest_check._check_archs(plugin("mistral3_24b"))
        self.assertEqual((report.problems, report.warnings), ([], []))

    def test_an_unknown_one_is_a_problem_when_core_is_here_and_the_plugin_names_no_requirement(self):
        self.install("core", "graft.core")
        report = manifest_check._check_archs(plugin("nobody_declares_this"))
        self.assertEqual(len(report.problems), 1)
        self.assertIn("nobody_declares_this", report.problems[0])

    def test_with_a_requirement_it_is_only_a_warning(self):
        self.install("core", "graft.core")
        report = manifest_check._check_archs(plugin("nobody_declares_this", requires={"graft.flux2": "^0.1"}))
        self.assertEqual((report.problems, len(report.warnings)), ([], 1))

    def test_an_architecture_of_an_installed_pack_in_a_type_is_known(self):
        self.install("core", "graft.core")
        self.install("music", "graft.music", archs=["stable_audio_3"])
        manifest = plugin("clip_l")
        manifest["nodes"][0]["outputs"] = [{"name": "model", "ty": "Model<stable_audio_3>"}]
        report = manifest_check._check_archs(manifest)
        self.assertEqual((report.problems, report.warnings), ([], []))

    def test_without_core_nothing_is_certain(self):
        self.install("flux", "graft.flux2", subtypes=["mistral3_24b"])
        report = manifest_check._check_archs(plugin("unknown_thing"))
        self.assertEqual((report.problems, len(report.warnings)), ([], 1))

    def prefixes(self, unprefixed=(), **manifest) -> list[str]:
        base = {"name": "someone.thing", "archs": [], "model_rules": [], "models": [], "opaque_types": [], "nodes": []}
        base["nodes"] = [{"id": "N", "implementations": [{"entry": "some_thing.nodes:n"}], "inputs": [], "outputs": []}]
        return manifest_check._check_prefixes({**base, **manifest}, Path(self.tmp.name) / "plugin", manifest_check._installed_manifests(), list(unprefixed))

    def test_names_of_a_plugin_start_with_its_name_or_its_package(self):
        self.install("core", "graft.core", archs=["sdxl"], subtypes=["clip_l"])
        good = self.prefixes(archs=[{"id": "some_thing"}, {"id": "some_thing.big"}, {"id": "sdxl.some_thing"}],
                             opaque_types=[{"kind": "someone.thing.value"}], model_rules=[{"kind": "some_thing.weights"}, {"kind": "text_encoder"}, {"kind": "embedding"}])
        self.assertEqual(good, [])
        bad = self.prefixes(archs=[{"id": "mymodel"}], opaque_types=[{"kind": "other.value"}], model_rules=[{"kind": "weights"}])
        self.assertEqual([line.split(" has no prefix")[0] for line in bad], ["architecture 'mymodel'", "model kind 'weights'", "opaque kind 'other.value'"])

    def test_names_that_saved_workflows_hold_may_stay(self):
        archs = [{"id": "mymodel"}, {"id": "mymodel.big"}, {"id": "newmodel"}]
        self.assertEqual([line.split(" has no prefix")[0] for line in self.prefixes(unprefixed=["mymodel"], archs=archs)], ["architecture 'newmodel'"])

    def test_without_core_no_model_kind_is_called_unknown(self):
        self.assertEqual(self.prefixes(model_rules=[{"kind": "weights"}]), [])

    def test_a_loader_without_the_prefix_is_found(self):
        from graft import loaders

        def fn(descriptor):
            return None

        fn.__module__ = "some_thing.loading"
        self.addCleanup(loaders._LOADERS.pop, "other.load", None)
        loaders.model_loader("other.load")(fn)
        self.assertEqual(len(self.prefixes()), 1)

    def test_the_name_graft_is_for_the_packs_beside_this_sdk(self):
        self.assertIn("start with 'graft.'", self.prefixes(name="graft.mine")[0])
        manifest = {"name": "graft.mine", "archs": [{"id": "mymodel"}]}
        pack = Path(manifest_check.graft.__file__).resolve().parents[3] / "plugins" / "graft-mine"
        self.assertEqual(manifest_check._check_prefixes(manifest, pack, [], []), [])


class Dependencies(unittest.TestCase):
    """A plugin declares the versions it works with."""

    def warnings(self, dependencies: list[str], source: str = "", **manifest) -> list[str]:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            name = "dependencyrule" + str(abs(hash(source)))
            (root / name).mkdir()
            (root / name / "__init__.py").write_text(source, encoding="utf-8")
            listed = json.dumps(dependencies)
            text = f'[project]\nname = "x"\nversion = "1"\ndependencies = {listed}\n[tool.graft]\nname = "a.b"\ntitle = "x"\nmodules = []\nlicense = ""\n'
            (root / "pyproject.toml").write_text(text, encoding="utf-8")
            sys.path.insert(0, tmp)
            try:
                return manifest_check._check_dependencies({"nodes": [{"implementations": [{"entry": f"{name}:run"}]}], **manifest}, root)
            finally:
                sys.path.remove(tmp)

    def test_ranges_are_fine(self):
        self.assertEqual(self.warnings(["torch>=2.9,<3", "transformers==5.27.*", "graft-sdk", "kornia[x] (>=0.8)", "a @ https://example.org/a.whl",
                                        "numpy>=2.2; python_version == '3.13'", "pillow~=11.1", "regex!=2024.1"]), [])

    def test_one_version_or_none_is_a_warning(self):
        exact, local, none, marker = self.warnings(["torch==2.9.1", "torchvision[x] == 0.24.1+cu130", "numpy", "scipy ; python_version >= '3'"])
        self.assertIn("'torch>=2.9.1'", exact)
        self.assertIn("allows one version", local)
        self.assertIn("numpy has no version range", none)
        self.assertIn("scipy has no version range", marker)

    def test_the_toolkit_needs_graft_core(self):
        source = "def run():\n    from graft_core.toolkit import weights\n"
        self.assertIn("does not require graft.core", self.warnings([], source)[0])
        self.assertEqual(self.warnings([], source, requires={"graft.core": "^0.1"}), [])


class Imports(unittest.TestCase):
    """A plugin imports only `graft` and `graft_core.toolkit`."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.saved = list(sys.path)
        self.addCleanup(lambda: sys.path.__setitem__(slice(None), self.saved))
        sys.path.insert(0, self.tmp.name)
        self.n = 0

    def problems(self, source: str, *, packages=()) -> list[str]:
        """The problems of a package whose one module holds `source`."""
        self.n += 1
        name = f"importrule{self.n}"
        folder = Path(self.tmp.name) / name
        folder.mkdir()
        (folder / "__init__.py").write_text("", encoding="utf-8")
        (folder / "nodes.py").write_text(source, encoding="utf-8")
        importlib.invalidate_caches()  # a folder made within the same tick of the clock is not seen otherwise
        node = {"implementations": [{"entry": f"{name}.nodes:run"}]}
        return manifest_check._check_imports({"nodes": [node]})

    def test_the_toolkit_and_the_sdk_are_allowed(self):
        self.assertEqual(self.problems("import graft as g\nfrom graft_core.toolkit.weights import read_header\n"
                                       "from graft_core.toolkit import audio\nfrom graft_core import toolkit\nimport torch\n"), [])

    def test_graft_worker_and_the_rest_of_graft_core_are_refused(self):
        found = self.problems("from graft_worker.context import TaskContext\n"
                              "from graft_core.loading.state_dict import read_header\n"
                              "from graft_core import loading\n"
                              "def lazy():\n    import graft_core.audio.ops\n    importlib.import_module('graft_core.text.api')\n")
        self.assertEqual([line.split(" imports ")[1].split(":")[0] for line in found],
                         ["graft_worker.context", "graft_core.loading.state_dict", "graft_core", "graft_core.audio.ops", "graft_core.text.api"])
        self.assertTrue(found[0].startswith("importrule"), found[0])
        self.assertIn("nodes.py:1 imports", found[0])

    def test_the_sdk_is_the_names_it_exports(self):
        self.assertEqual(self.problems("import graft as g\nfrom graft import In, hold_cache\ng.hold_cache\ng.In\ng.w.slider\n"), [])
        found = self.problems("import graft as g\nimport graft.memory\nfrom graft.loaders import lookup\nfrom graft import memory\ng.memory.hold_cache\ng.values.ImageValue\n")
        self.assertEqual([line.split(" uses ")[1].split(":")[0] for line in found],
                         ["graft.memory", "graft.loaders.lookup", "graft.memory", "graft.memory.hold_cache", "graft.values.ImageValue"])
        self.assertIn("use graft.lookup_loader", found[1])
        self.assertIn("use graft.hold_cache", found[3])

    def test_the_core_pack_may_import_its_own_modules(self):
        node = {"implementations": [{"entry": "graft_core.toolkit.weights:read_header"}]}
        self.assertEqual(manifest_check._check_imports({"nodes": [node]}), [])  # reads the whole of graft_core: nothing of graft_worker in it


class Majors(unittest.TestCase):
    """An older major of a node may stay in the plugin beside the newer one, for the workflows that keep it."""

    def duplicates(self, *versions: str) -> list[str]:
        with tempfile.TemporaryDirectory() as tmp:
            package = "majors_" + "_".join(versions).replace(".", "")
            source = Path(tmp) / "src" / package / "__init__.py"
            source.parent.mkdir(parents=True)
            nodes = [f'@g.node(id="Load", version="{v}", title="Load", category="image", inputs=[], outputs=[])\ndef load_{i}(ctx):\n    return {{}}\n'
                     for i, v in enumerate(versions)]
            source.write_text("import graft as g\n" + "\n".join(nodes), encoding="utf-8")
            text = f'[project]\nname = "x"\nversion = "1"\n[tool.graft]\nname = "a.b"\ntitle = "x"\nmodules = ["{package}"]\nlicense = ""\n'
            (Path(tmp) / "pyproject.toml").write_text(text, encoding="utf-8")
            saved = list(sys.path)
            try:
                return [p for p in manifest_check.check(Path(tmp)).problems if p.startswith("duplicate node id")]
            finally:
                sys.path[:] = saved
                sys.modules.pop(package, None)

    def test_two_majors_of_a_node_pass(self):
        self.assertEqual(self.duplicates("1.1", "2.0"), [])

    def test_one_major_twice_is_a_duplicate(self):
        self.assertEqual(self.duplicates("1.0", "1.1"), ["duplicate node id 'Load@1'"])


class Nodes(unittest.TestCase):
    def node(self, **keys) -> dict:
        return {"id": "N", "type_params": [], "inputs": [], "outputs": [], **keys}

    def test_require_any_names_inputs(self):
        node = self.node(inputs=[{"name": "a", "ty": "Int"}], require_any=[["a", "b"]])
        self.assertEqual(manifest_check._check_node(node), ["N: require_any names 'b', which is not an input"])

    def test_a_regex_must_compile(self):
        node = self.node(inputs=[{"name": "a", "ty": "String", "constraints": {"regex": "("}}, {"name": "b", "ty": "String", "constraints": {"regex": "x+"}}])
        self.assertEqual([line.split(" is not")[0] for line in manifest_check._check_node(node)], ["N.a: regex '('"])

    def test_a_model_in_an_opaque_handle_counts_as_a_model(self):
        node = self.node(inputs=[{"name": "llm", "ty": "Opaque<graft.core.llm>"}], resources={"device": "gpu"})
        self.assertEqual(len(manifest_check._unlisted_models(node, {"graft.core.llm"})), 1)
        self.assertEqual(manifest_check._unlisted_models(node, set()), [])
        node["resources"]["models"] = ["llm"]
        self.assertEqual(manifest_check._unlisted_models(node, {"graft.core.llm"}), [])

    def test_a_handle_kind_needs_no_class(self):
        def report(**entry):
            return manifest_check._check_opaque({"name": "a.b", "nodes": [], "opaque_types": [{"kind": "a.b.net", "title": "Net", **entry}]})

        self.assertEqual(len(report().warnings), 1)
        self.assertEqual(report(handle=True), manifest_check.Report([], []))


if __name__ == "__main__":
    unittest.main()
