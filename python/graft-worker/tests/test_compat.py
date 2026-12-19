"""A plugin built with an earlier release still loads: the frozen manifests of tests/compat (made by the 0.1.0-alpha.7 SDK, see the README
there) against the worker of this tree.

The host stores the `manifest_hash` of a plugin's manifest and the worker refuses the plugin when the declarations it derives hash
differently. The hash covers text the SDK itself writes into a node (the label and description of `residency_input()`, the widgets), so
an SDK that words any of it differently stops every plugin built before the change (audit A3). The SDK lane settles that; the tests
that depend on it are marked with the reference.

Run in a worker environment: `python -m unittest discover -s python/graft-worker/tests`."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

from graft import manifest, memory
from graft_worker import _protocol as p, plugins

COMPAT = Path(__file__).parent / "compat"
FIXTURES = {"alpha7_image": ("graftext.compat_image", "graftext.compat_image@2.0/LoadSample"),
            "alpha7_speech": ("graftext.compat_speech", "graftext.compat_speech@1.0/SplitSpeakers")}
# Every plugin there: a folder that is added is tested without a change here.
PLUGINS = sorted(p.parent.name for p in COMPAT.glob("*/graft-plugin.json"))


def frozen(folder: str) -> dict:
    return json.loads((COMPAT / folder / "graft-plugin.json").read_text(encoding="utf-8"))


def load(folder: str) -> plugins.PluginSet:
    """What the worker does for a plugin the host lists: the host's hash and version come from the manifest it stored."""
    built = frozen(folder)
    found = plugins.PluginSet()
    found.load(p.PluginLoad(manifest_hash=built["manifest_hash"], name=built["name"], root=str(COMPAT / folder), version=built["version"]))
    return found


class Frozen(unittest.TestCase):
    def test_the_manifests_are_the_ones_the_alpha_7_sdk_wrote(self):
        for folder, (name, node) in FIXTURES.items():
            with self.subTest(folder=folder):
                built = frozen(folder)
                self.assertEqual(built["name"], name)
                self.assertEqual(built["manifest_version"], 1)
                self.assertEqual(plugins.node_type_id(built["name"], built["nodes"][0]), node)

    def test_the_image_loader_has_the_shape_of_an_outside_image_plugin(self):
        [node] = frozen("alpha7_image")["nodes"]
        inputs = {i["name"]: i for i in node["inputs"]}
        self.assertEqual(inputs["file"]["ty"], "File<image/x-sample>")
        self.assertEqual(inputs["file"]["constraints"]["extensions"], [".smp", ".sample"])
        self.assertNotIn("residency", inputs)
        self.assertEqual([(o["name"], o["ty"]) for o in node["outputs"]], [("image", "Image"), ("mask", "Mask")])

    def test_the_speech_node_has_the_shape_of_an_outside_model_node(self):
        [node] = frozen("alpha7_speech")["nodes"]
        inputs = {i["name"]: i for i in node["inputs"]}
        self.assertEqual(inputs["residency"]["constraints"]["choices"], list(memory.RESIDENCY))
        self.assertTrue(inputs["starts"]["optional"])
        self.assertEqual(inputs["starts"]["ty"], "List<Float>")
        self.assertEqual(node["resources"]["device"], "gpu")


class Loading(unittest.TestCase):
    def test_the_current_worker_serves_every_plugin_built_before(self):
        self.assertLessEqual(set(FIXTURES), set(PLUGINS))
        for folder in PLUGINS:
            with self.subTest(folder=folder):
                found, built = load(folder), frozen(folder)
                self.assertEqual(found.node_types(), sorted(plugins.node_type_id(built["name"], n) for n in built["nodes"]))
                self.assertEqual(found.warnings, [])

    def test_their_own_tests_pass(self):
        for folder in (p for p in PLUGINS if (COMPAT / p / "tests").is_dir()):
            with self.subTest(folder=folder):
                env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(COMPAT / folder / "src"), *sys.path])}
                done = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", str(COMPAT / folder / "tests")], env=env, cwd=COMPAT / folder, capture_output=True, text=True)
                self.assertEqual(done.returncode, 0, done.stderr[-1500:])

    def test_the_declarations_hash_the_same_as_they_did_then(self):
        for folder in PLUGINS:
            with self.subTest(folder=folder):
                self.assertEqual(manifest.collect(COMPAT / folder)["manifest_hash"], frozen(folder)["manifest_hash"])

    def test_a_plugin_whose_code_really_changed_is_refused_and_told_to_rebuild(self):
        built = frozen("alpha7_image")
        with self.assertRaises(plugins.PluginRefused) as caught:
            plugins.PluginSet().load(p.PluginLoad(manifest_hash="0" * 64, name=built["name"], root=str(COMPAT / "alpha7_image"), version=built["version"]))
        self.assertIn("declarations changed", str(caught.exception))

    def test_a_new_wording_of_the_residency_input_does_not_stop_a_plugin_built_before_it(self):
        # In a process of its own: the plugin's module is imported (and its nodes declared) with the new wording, and stays so.
        probe = (
            "import json, graft, graft.manifest, graft.memory as m\n"
            "from graft_worker import _protocol as p, plugins\n"
            "original = m.residency_input\n"
            "def reworded(default='auto'):\n"
            "    port = original(default)\n"
            "    port.description = port.description.replace('the model manager decides', 'Graft decides')\n"
            "    return port\n"
            "m.residency_input = graft.residency_input = reworded\n"
            f"built = {frozen('alpha7_speech')['manifest_hash']!r}\n"
            f"nodes = json.loads(open({str(COMPAT / 'alpha7_speech' / 'graft-plugin.json')!r}, encoding='utf-8').read())['nodes']\n"
            f"plugins.PluginSet().load(p.PluginLoad(manifest_hash=built, interface_hash=graft.manifest.interface_hash(nodes), name='graftext.compat_speech', root={str(COMPAT / 'alpha7_speech')!r}, version='0.1.0'))\n"
        )
        done = subprocess.run([sys.executable, "-c", probe], env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr[-600:])


if __name__ == "__main__":
    unittest.main()
