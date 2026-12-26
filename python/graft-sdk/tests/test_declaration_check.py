"""`graft check` on the written form of a plugin: types, versions, defaults, `[tool.graft]`; and the versions its manifest asks for.

Run in a worker environment: `python -m unittest discover -s python/graft-sdk/tests`."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import graft
from graft import declaration_check as check
from graft import manifest

NODES = """
import graft as g
from graft import In, Out


@g.node(id="Greeting", version="1.0", title="Greeting", category="text", description="d", inputs=[In("name", "String"{extra})], outputs=[Out("text", "String")])
def greeting(ctx, *, name):
    return {{"text": name}}
"""


def node(**keys) -> dict:
    return {"id": "N", "version": "1.0", "type_params": [], "inputs": [], "outputs": [], **keys}


def port(ty: str, **keys) -> dict:
    return {"name": "p", "ty": ty, **keys}


class Types(unittest.TestCase):
    def test_what_is_a_type(self):
        for ty in ["Int", "Image", "A", "T2", "List<Image>", "List<List<Latent<A>>>", "Model<A: flux1>", "Latent<flux1.dev>", "ModelFile<lora>", "File<image/*>",
                   "File<application/vnd.x+json>", "Opaque<acme_hello.thing>", "ModelDir<text_encoder>"]:
            with self.subTest(ty=ty):
                self.assertIsNone(check.type_problem(ty))

    def test_what_is_none(self):
        for ty, said in {"Mesh": "'Mesh' is no type Graft knows", "Secret": "'Secret' is no type", "Foo2": "one capital letter", "Latent": "Latent<...>",
                         "List<Mesh>": "'Mesh' is no type", "Model<Arch>": "'Arch' is no type", "List<Image": "unbalanced", 'Opaque<"acme.thing">': "write Opaque<acme.thing>, without quotes",
                         "Opaque<thing>": "no opaque kind", "File<png>": "no MIME type", "int": "'int' is no type", "ModelFile<My Lora>": "is no name"}.items():
            with self.subTest(ty=ty):
                self.assertIn(said, check.type_problem(ty) or "")

    def test_a_variable_is_one_letter(self):
        self.assertEqual(list(check.node_problems(node(type_params=[{"name": "T2"}]))), [])
        self.assertEqual(len(list(check.node_problems(node(type_params=[{"name": "Arch"}])))), 1)

    def test_the_secret_type_is_grafts(self):
        found = list(check.secret_problems({"nodes": [node(inputs=[port("List< Opaque<graft.secret> >")], outputs=[port("Opaque<graft.secrets>")])]}))
        self.assertEqual(len(found), 1)
        self.assertIn("reserved", found[0])


class Values(unittest.TestCase):
    def problem(self, value, ty="Int", **constraints) -> str:
        return next(check.node_problems(node(inputs=[port(ty, default=value, constraints=constraints)])), "")

    def test_a_default_the_app_takes(self):
        for value, ty, limits in [(3, "Int", {"min": 1, "max": 3}), (3.0, "Int", {}), (1, "Float", {}), ("a", "String", {"choices": ["a", "b"]}), (["a"], "List<String>", {"choices": ["a"]}),
                                  ({"mode": "random", "value": 0}, "Seed", {}), (5, "Seed", {}), ({"path": "x.png"}, "File<image/*>", {}), (None, "Int", {})]:
            with self.subTest(value=value, ty=ty):
                self.assertEqual(self.problem(value, ty, **limits), "")

    def test_one_it_refuses(self):
        self.assertIn("N.p: its default 0 is below its min, 1", self.problem(0, min=1))
        self.assertIn("is above its max", self.problem(9, max=8))
        self.assertIn("is none of its choices (a, b)", self.problem("c", "String", choices=["a", "b"]))
        self.assertIn("'c' is none of its choices", self.problem(["a", "c"], "List<String>", choices=["a", "b"]))
        for value, ty in [("3", "Int"), (3.5, "Int"), (True, "Float"), (1, "Bool"), (1, "String"), ("x", "Seed")]:
            with self.subTest(value=value, ty=ty):
                self.assertIn(f"is no {ty}", self.problem(value, ty))
        bad = node(inputs=[port("Int", constraints={"max": 10}, arch_defaults={"flux1": 12})])
        self.assertIn("arch_defaults['flux1'] 12 is above", next(check.node_problems(bad)))

    def test_a_version_is_major_minor(self):
        for version in ("1", "1.0.0", "v1.0", "one"):
            self.assertIn("is not major.minor", next(check.node_problems(node(version=version))))

    def test_names_in_the_usual_form_are_only_advised(self):
        found = list(check.case_warnings({"nodes": [node(id="load_thing", inputs=[{"name": "startPercent", "ty": "Int"}], outputs=[{"name": "image_1", "ty": "Image"}])]}))
        self.assertEqual([line.split(" is not in ")[0] for line in found], ["node id 'load_thing'", "load_thing: input 'startPercent'"])


class Table(unittest.TestCase):
    def problems(self, version="0.1.0", **tool) -> list[str]:
        return list(check.table_problems({"version": version}, tool))

    def test_a_good_one(self):
        self.assertEqual(self.problems(name="a.b", sdk=">=0.1, <0.2", requires={"graft.core": "^0.1.2"}, environment={"group": "torch", "python": "3.13"}), [])

    def test_a_misspelt_key(self):
        self.assertIn("'titel', which Graft does not know: did you mean 'title'?", self.problems(titel="x")[0])
        self.assertIn("did you mean 'group'?", self.problems(environment={"grup": "x"})[0])

    def test_an_environment_built_on_demand(self):
        good = {"package": "bpy", "license": "GPL-3.0", "why": "Blender as a Python module"}
        self.assertEqual(self.problems(environment={"group": "sand3d", "python": "3.13", "on_demand": good}), [])
        self.assertIn("is a table", self.problems(environment={"on_demand": "bpy"})[0])
        self.assertEqual(self.problems(environment={"on_demand": {**good, "license": " "}}),
                         ["[tool.graft].environment.on_demand has no license, which its question names"])
        self.assertIn("did you mean 'license'?", self.problems(environment={"on_demand": {**good, "licence": "GPL-3.0"}})[0])

    def test_versions(self):
        self.assertIn("is not major.minor.patch", self.problems(version="0.1")[0])
        self.assertIn("requires['graft.core'] 'latest' is no version range", self.problems(requires={"graft.core": "latest"})[0])
        self.assertIn("sdk '~=0.1' is no version range", self.problems(sdk="~=0.1")[0])

    def test_entries(self):
        def found(**tables) -> list[str]:
            return list(check.entry_problems({"archs": [], "opaque_types": [], "subgraph_nodes": [], **tables}))

        self.assertEqual(found(archs=[{"id": "a", "title": "A", "parent": "b", "latent": {"channels": 16, "downscale": 8}}]), [])
        self.assertIn("archs entry 'a' has no title", found(archs=[{"id": "a"}])[0])
        self.assertIn("its latent has no downscale", found(archs=[{"id": "a", "title": "A", "latent": {"channels": 16}}])[0])
        self.assertIn("did you mean 'channels'?", " ".join(found(archs=[{"id": "a", "title": "A", "latent": {"chanels": 16, "downscale": 8}}])))
        self.assertIn("did you mean 'description'?", found(opaque_types=[{"kind": "a.b", "title": "B", "descripton": ""}])[0])
        self.assertIn("version '1' is not major.minor", found(subgraph_nodes=[{"id": "G", "version": "1", "file": "g.graft"}])[0])
        self.assertEqual(len(check.malformed_entries({"archs": ["a"], "opaque_types": {"kind": "x"}})), 2)

    def test_sampling_settings(self):
        def found(sampling) -> list[str]:
            return list(check.entry_problems({"archs": [{"id": "a", "title": "A", "sampling": sampling}], "opaque_types": [], "subgraph_nodes": []}))

        values = {"steps": 9, "cfg": 1.0, "sampler": "euler", "scheduler": "simple"}
        self.assertEqual(found({**values, "variants": [{"name": "base", "words": ["base"], "pattern": "^z_image$", **values, "steps": 30}]}), [])
        self.assertIn("has no steps", found({**values, "steps": 0})[0])
        self.assertIn("did you mean 'scheduler'?", " ".join(found({**values, "schedular": "simple"})))
        self.assertIn("a sampling variant has no name", found({**values, "variants": [values]})[0])
        self.assertIn("words are a list of texts", found({**values, "variants": [{"name": "t", "words": "turbo", **values}]})[0])
        self.assertIn("is no regular expression", found({**values, "variants": [{"name": "t", "pattern": "(", **values}]})[0])
        self.assertIn("sampling is a table", found(28)[0])


class Plugin(unittest.TestCase):
    """A plugin folder and the SDK as a command, as its author runs it."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def plugin(self, name: str, *, extra: str = "", tool: str = "") -> Path:
        root = self.root / name
        (root / "src" / name).mkdir(parents=True)
        (root / "src" / name / "__init__.py").touch()
        (root / "src" / name / "nodes.py").write_text(NODES.format(extra=extra), encoding="utf-8")
        (root / "uv.lock").touch()
        (root / "pyproject.toml").write_text(
            f'[project]\nname = "{name}"\nversion = "1.0.0"\n\n[tool.graft]\nname = "acme.{name}"\ntitle = "T"\nmodules = ["{name}.nodes"]\n{tool}\n', encoding="utf-8")
        return root

    def sdk(self, version: str) -> Path:
        """A copy of this SDK as a later release: its version, and an argument of `In` that this one does not have."""
        src = self.root / f"sdk-{version}"
        shutil.copytree(Path(graft.__file__).parent, src / "graft", ignore=shutil.ignore_patterns("__pycache__"))
        init = src / "graft" / "__init__.py"
        text = init.read_text(encoding="utf-8")
        self.assertIn(f'__version__ = "{graft.__version__}"', text)
        init.write_text(text.replace(f'__version__ = "{graft.__version__}"', f'__version__ = "{version}"'), encoding="utf-8")
        decl = src / "graft" / "decl.py"
        text = decl.read_text(encoding="utf-8")
        self.assertIn("    link_only: bool = False", text)
        decl.write_text(text.replace("    link_only: bool = False", "    brand_new: bool = False,\n    link_only: bool = False", 1), encoding="utf-8")
        return src

    def run_graft(self, *args: object, sdk: Path | None = None, packs: tuple[Path, ...] = ()) -> subprocess.CompletedProcess[str]:
        paths = [sdk or Path(graft.__file__).parents[1], *packs]
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(map(str, paths)), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1"}
        return subprocess.run([sys.executable, "-m", "graft", *map(str, args)], capture_output=True, encoding="utf-8", env=env)

    def build(self, root: Path, **how) -> dict:
        done = self.run_graft("build-manifest", root, **how)
        self.assertEqual(done.returncode, 0, done.stderr)
        return json.loads((root / "graft-plugin.json").read_text(encoding="utf-8"))

    def core(self, version: str) -> Path:
        pack = self.root / f"core-{version}"
        (pack / "src").mkdir(parents=True)
        (pack / "graft-plugin.json").write_text(json.dumps({"name": "graft.core", "version": version, "archs": []}), encoding="utf-8")
        return pack / "src"

    def test_the_manifest_asks_for_the_sdk_it_was_built_with(self):
        self.assertEqual(self.build(self.plugin("plain"))["sdk"], f">={graft.__version__}, <0.2")
        newer = self.plugin("newer", extra=", brand_new=True")
        self.assertIn("brand_new", self.run_graft("build-manifest", newer).stderr)
        self.assertEqual(self.build(newer, sdk=self.sdk("0.1.5"))["sdk"], ">=0.1.5, <0.2")
        self.assertEqual(self.build(self.plugin("said", tool='sdk = ">=0.1, <0.2"'), sdk=self.root / "sdk-0.1.5")["sdk"], ">=0.1, <0.2")

    def test_and_for_the_core_pack_beside_it(self):
        short = self.plugin("short", tool='requires = { "graft.core" = "^0.1", "other.one" = "^0.1" }')
        self.assertEqual(self.build(short, packs=(self.core("0.1.4"),))["requires"], {"graft.core": "^0.1.4", "other.one": "^0.1"})
        exact = self.plugin("exact", tool='requires = { "graft.core" = "^0.1.0" }')
        self.assertEqual(self.build(exact, packs=(self.root / "core-0.1.4" / "src",))["requires"], {"graft.core": "^0.1.0"})

    def test_a_newer_graft_does_not_make_a_manifest_stale(self):
        root = self.plugin("kept", tool='requires = { "graft.core" = "^0.1" }')
        self.build(root, packs=(self.core("0.1.0"),))
        later = self.run_graft("check", root, sdk=self.sdk("0.1.5"), packs=(self.core("0.1.5"),))
        self.assertEqual((later.returncode, later.stdout.strip()), (0, "ok"), later.stderr)
        newer = self.plugin("newer", tool='requires = { "graft.core" = "^0.1" }')
        self.build(newer, sdk=self.root / "sdk-0.1.5", packs=(self.root / "core-0.1.5" / "src",))
        self.assertIn("stale", self.run_graft("check", newer, packs=(self.root / "core-0.1.0" / "src",)).stderr)

    def test_the_check_refuses_what_the_app_would_only_mention(self):
        root = self.plugin("typo", tool='titel = "x"')
        self.build(root)  # nothing the app does for an installed plugin fails
        done = self.run_graft("check", root)
        self.assertEqual(done.returncode, 1)
        self.assertIn("did you mean 'title'?", done.stderr)


class Bounds(unittest.TestCase):
    def test_grafts_own_packs_keep_their_ranges(self):
        own = {"name": "graft.flux2", "requires": {"graft.core": "^0.1"}}
        self.assertEqual(manifest.with_lower_bounds(own), own)


if __name__ == "__main__":
    unittest.main()
