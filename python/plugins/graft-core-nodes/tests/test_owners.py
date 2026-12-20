"""A name in a registry belongs to who registered it first: another package gets an error that names both, and only that plugin is left out.

Run in a worker environment: `python -m unittest discover -s python/plugins/graft-core-nodes/tests`."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from graft import manifest
from graft_worker import _protocol as p
from graft_worker.plugins import PluginSet
from graft_worker.rollback import Registrations

from graft_core import owners
from graft_core.components.vae.registry import vaes
from graft_core.family.registry import families

PACKS = Path(__file__).resolve().parents[2]

HEAD = """import graft as g
import torch
from graft import In, Out
from graft_core.toolkit import family, lora, sampling, text, video

def spec(arch):
    return family.FamilySpec(arch=arch, title=arch, latent=family.LatentLayout(kind="image", channels=4), adapter=lambda module, device, descriptor: None,
                             sampling=lambda arch: family.SamplingDefaults(kind="flow"))

def recipe(name):
    return text.Recipe(id=name, version=len(__name__), render=text.template("{}"), taps=text.TapSpec(layers=(-1,)))

def vae(name):
    return family.register_vae(name, detect=lambda shapes: None, load="x.y", encode=lambda m, x: x, decode=lambda m, x: x)

"""
# What a plugin can register, and the name Graft's own packs have in each.
KINDS = {
    "sampler hook": ("sampling.register_hook({!r}, lambda info, params: None)", "step_cache"),
    "sampler extension": ("sampling.register_extension({!r}, lambda info, rows: None)", "control"),
    "guide mapper": ("video.register_guide_mapper({!r}, lambda guides, layout, frames: None)", "ltx2"),
    "LoRA reader": ("lora.register_lora_inputs({!r}, lambda metadata, keys: None)", "ltx2"),
    "text recipe": ("text.register_recipe(recipe({!r}))", "zimage"),
    "VAE": ("vae({!r})", "kl"),
    "model family": ("family.register_family(spec({!r}))", "flux1"),
    "cache": ("g.hold_cache({!r}, 'x', lambda: 0, lambda: None)", "loras.files"),
}


def run(package: str, code: str) -> None:
    """`code` as a module of `package` runs it."""
    exec(compile(HEAD + code, f"{package}/nodes.py", "exec"), {"__name__": f"{package}.nodes"})


class Plugins(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        families(), vaes()
        registrations = Registrations([temp.name, *map(str, PACKS.iterdir())])
        self.addCleanup(registrations.restore, registrations.snapshot())

    def plugin(self, package: str, code: str) -> p.PluginLoad:
        root, name = self.dir / package, package.replace("_", ".")
        (root / "src" / package).mkdir(parents=True)
        (root / "src" / package / "__init__.py").write_text("", encoding="utf-8")
        node = '\n@g.node(id="Run", title="Run", category="utils", inputs=[], outputs=[Out("out", "Int")])\ndef run(ctx):\n    return {{"out": 1}}\n'
        (root / "src" / package / "nodes.py").write_text(HEAD + code + node, encoding="utf-8")
        (root / "pyproject.toml").write_text(f'[project]\nname = "{package}"\nversion = "0.1.0"\n[tool.graft]\nname = "{name}"\ntitle = "{name}"\n'
                                             f'modules = ["{package}.nodes"]\nrequires = {{ "graft.core" = "^0.1" }}\n', encoding="utf-8")
        spec = {"id": "Run", "version": "1.0", "implementations": [{"entry": f"{package}.nodes:run"}], "inputs": [], "outputs": [{"name": "out", "ty": "Int"}]}
        return p.PluginLoad(name=name, version="0.1.0", root=str(root), manifest_hash="", interface_hash=manifest.interface_hash([spec]))

    def pack(self, folder: str | Path) -> p.PluginLoad:
        built = json.loads((PACKS / folder / "graft-plugin.json").read_text(encoding="utf-8"))
        return p.PluginLoad(name=built["name"], version=built["version"], root=str(PACKS / folder), manifest_hash=built["manifest_hash"],
                            interface_hash=manifest.interface_hash(built["nodes"]))

    def load(self, *loads: p.PluginLoad) -> PluginSet:
        plugins = PluginSet()
        plugins.load_all(loads, lambda line: None)
        return plugins


class Names(Plugins):
    def test_a_name_of_graft_is_refused_and_one_of_the_plugin_is_not(self):
        taken = owners.taken()
        for what, (code, name) in KINDS.items():
            with self.subTest(what):
                if what == "cache":
                    import graft_core.loras.files  # noqa: F401 - holds it
                elif (what, name) not in taken:  # a name of a pack that is not loaded here
                    run("graft_ltx", code.format(name))
                owner = owners.taken().get((what, name), "graft_core")
                with self.assertRaisesRegex(ValueError, f"{name}.* by both {owner} and acme_one"):
                    run("acme_one", code.format(name))
                run("acme_one", code.format(f"acme_one.{name}"))

    def test_the_second_of_two_plugins_is_refused(self):
        for what, (code, _) in KINDS.items():
            with self.subTest(what):
                run("acme_one", code.format("shared"))
                with self.assertRaisesRegex(ValueError, "'shared' is .* by both acme_one and acme_two, and the first one keeps"):
                    run("acme_two", code.format("shared"))

    def test_a_package_may_register_its_own_name_again(self):
        for what in ("sampler hook", "sampler extension", "guide mapper", "LoRA reader", "cache"):
            run("acme_one", KINDS[what][0].format("acme_one.x"))
            run("acme_one", KINDS[what][0].format("acme_one.x"))

    def test_the_same_thing_twice_is_no_clash(self):
        run("acme_one", "text.register_recipe(text.Recipe(id='acme_one.r', version=1, render=len, taps=text.TapSpec(layers=(-1,))))")
        run("acme_two", "text.register_recipe(text.Recipe(id='acme_one.r', version=1, render=len, taps=text.TapSpec(layers=(-1,))))")
        self.assertEqual(owners.taken()["text recipe", "acme_one.r"], "acme_one")

    def test_a_hook_and_an_extension_of_one_name_keep_their_titles(self):
        from graft_core.sampling import extensions

        run("acme_one", "sampling.register_hook('both', lambda info, params: None, title='The hook')\n"
                        "sampling.register_extension('both', lambda info, rows: None, title='The extension')")
        self.assertEqual((extensions.hook_title("both"), extensions.title_of("both")), ("The hook", "The extension"))


class Loading(Plugins):
    def test_two_plugins_with_one_key(self):
        """The real loading of the worker: the first plugin is served, the second is left out with both names, and leaves nothing behind."""
        code = KINDS["sampler hook"][0].format("glow")
        second = "sampling.register_hook('acme_two.mine', lambda info, params: None)\n" + code
        plugins = self.load(self.pack("graft-core-nodes"), self.plugin("acme_one", code), self.plugin("acme_two", second), self.plugin("acme_three", ""))
        self.assertEqual(list(plugins.failed), ["acme.two"])
        message = plugins.failed["acme.two"].message
        self.assertIn("plugin acme.two: ", message)
        self.assertIn("sampler hook 'glow' is registered by both acme_one and acme_two, and the first one keeps it", message)
        self.assertEqual([n for n in plugins.node_types() if not n.startswith("graft.core@")], ["acme.one@1.0/Run", "acme.three@1.0/Run"])
        self.assertEqual(owners.taken()["sampler hook", "glow"], "acme_one")
        self.assertNotIn(("sampler hook", "acme_two.mine"), owners.taken())

    def test_graft_keeps_its_names_whatever_the_order(self):
        """graft.ltx has the guide mapper of ltx2; a plugin that the host sends before it wants that name too."""
        owners._TAKEN.pop(("guide mapper", "ltx2"), None)
        plugins = self.load(self.plugin("acme_one", KINDS["guide mapper"][0].format("ltx2")), self.pack("graft-ltx"))
        self.assertEqual(list(plugins.failed), ["acme.one"])
        self.assertIn("'ltx2' is registered by both graft_ltx and acme_one", plugins.failed["acme.one"].message)

    def test_every_plugin_of_the_repository_beside_the_others(self):
        roots = [f for folder in (PACKS, PACKS.parents[1] / "examples/plugins", PACKS.parent / "graft-worker/tests/compat") for f in sorted(folder.iterdir())]
        plugins = self.load(*(self.pack(root) for root in roots if (root / "graft-plugin.json").is_file()))
        self.assertEqual({name: error.message for name, error in plugins.failed.items()}, {})
        self.assertGreaterEqual(len({n.partition("@")[0] for n in plugins.node_types()}), 20)

    def test_no_name_of_the_core_pack_comes_after_the_first_plugin(self):
        """What is imported at the first lookup is there once the pack is loaded, so no plugin can have taken its name."""
        code = ("from pathlib import Path\nfrom graft import manifest\n"
                f"manifest.collect(Path({str(PACKS / 'graft-core-nodes')!r}))\n"
                "from graft_core import owners\nfrom graft_core.components.vae.registry import vaes\nfrom graft_core.family.registry import families\n"
                "before = owners.taken()\nfamilies(), vaes()\n"
                "assert before and owners.taken() == before, owners.taken().keys() - before.keys()\n")
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])


if __name__ == "__main__":
    unittest.main()
