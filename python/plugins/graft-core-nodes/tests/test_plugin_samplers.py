"""A sampler that a plugin registers runs in the Sampler like one of Graft's own, on models of pictures and of pictures with sound."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

from graft_core.sampling import samplers
from graft_core_dev import settings_matrix as matrix
from graft_core_dev.half import compute_in_full
from graft_core_dev.own_process import own_process
from graft_core_dev.tiny import chain, legacy

REPO = Path(__file__).resolve().parents[4]
TOY = REPO / "examples/plugins/toy-diffusion"


def euler_again(*args, **kwargs):
    return samplers.SAMPLERS["euler"](*args, **kwargs)


def setUpModule() -> None:
    compute_in_full()  # only this process: the file has one of its own
    chain.host_for(legacy.PLUGIN)  # the core pack first, as a worker loads it
    samplers.register_sampler("test.plugin/euler", euler_again)
    sys.path.append(str(TOY / "src"))
    import example_toy.sampler  # noqa: F401 - registers example.toy/midpoint


class InTheSampler(unittest.TestCase):
    def test_it_is_called_like_grafts_own(self):
        for arch in ("sdxl", "flux1", "h3", "ltx2"):
            with self.subTest(model=arch), matrix.case(arch) as case:
                euler = case.sample()
                self.assertEqual(case.sample(sampler="test.plugin/euler"), euler)
                self.assertNotEqual(case.sample(sampler="example.toy/midpoint"), euler)

    def test_one_that_is_not_there_says_which_plugin_it_needs(self):
        with matrix.case("sdxl") as case, self.assertRaises(matrix.Refused) as why:
            case.sample(sampler="gone.plugin/fast")
        self.assertIn("the sampler gone.plugin/fast comes from the plugin gone.plugin", str(why.exception))


class Names(unittest.TestCase):
    def test_a_name_is_the_plugin_a_slash_and_a_word(self):
        for name in ("fast", "my.plugin/", "my.plugin/Fast one", "/fast"):
            with self.subTest(name), self.assertRaises(ValueError):
                samplers.register_sampler(name, euler_again)

    def test_the_second_plugin_with_a_name_is_refused(self):
        code = "from graft_core.toolkit.sampling import register_sampler\nregister_sampler('one.plugin/fast', lambda: None)"
        exec(code, {"__name__": "one_plugin.nodes"})
        with self.assertRaisesRegex(ValueError, "registered by both one_plugin and other_plugin"):
            exec(code, {"__name__": "other_plugin.nodes"})

    def test_grafts_own_list_does_not_change(self):
        self.assertFalse([name for name in samplers.SAMPLERS if "/" in name])

    def test_the_manifest_of_the_sample_plugin_names_it(self):
        written = json.loads((TOY / "graft-plugin.json").read_text(encoding="utf-8"))
        self.assertEqual(written["samplers"], [{"name": "example.toy/midpoint"}])

    def test_the_nodes_with_a_list_take_those_of_plugins(self):
        nodes = json.loads((REPO / "python/plugins/graft-core-nodes/graft-plugin.json").read_text(encoding="utf-8"))["nodes"]
        lists = {n["id"]: p["constraints"].get("plugin_choices") for n in nodes for p in n["inputs"] if p["name"] == "sampler" and p["ty"] == "String"}
        self.assertEqual(set(lists.values()), {"samplers"}, lists)


load_tests = own_process(__file__)

if __name__ == "__main__":
    unittest.main()
