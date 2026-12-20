"""Outputs that follow a setting (`g.Out(when=...)`): the host asks for all of them when a link brings the setting, and gets those its value gives.

Run in a worker environment: `python -m unittest discover -s python/graft-worker/tests`."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from graft import manifest
from graft_worker import _protocol as p
from graft_worker.executor import is_given
from test_plugins import HELLO, Plugins, load_of

SPLIT = '''
@g.node(id="Split", title="Split", category="demo",
        inputs=[In("keep", "String", default="both", choices=["both", "left", "right"], choices_were={"first": "left"}), In("forget", "Bool", default=False)],
        outputs=[Out("left", "Int", when={"keep": ["both", "left"]}), Out("right", "Int", when={"keep": ["both", "right"]}), Out("sum", "Int")])
def split(ctx, *, keep, forget):
    return {"sum": 3, **({} if keep == "right" or forget else {"left": 1}), **({} if keep == "left" else {"right": 2})}
'''


class BySetting(Plugins):
    def setUp(self):
        super().setUp()
        root = self.plugin("acme_split", SPLIT)
        manifest.build(root)
        self.fake, init = self.host(load_of(root))
        self.fake.handshake(init)

    def outputs(self, want: list[str], **inputs: object):
        desc = {k: p.ValueDesc(ty="Bool" if isinstance(v, bool) else "String", repr=p.ValueReprInline(value=v)) for k, v in inputs.items()}
        end = self.fake.run_task(p.Execute(task=1, job="j", node_path="n", node_type="acme.split@1.0/Split", entry="acme_split.nodes:split", inputs=desc, want=want,
                                           preview=p.PreviewSpec(enabled=False, max_side=8, min_interval_ms=1)), timeout=60)
        return sorted(end.outputs) if isinstance(end, p.WorkerResult) else end.error.message

    def test_what_the_value_keeps_away_is_left_out(self):
        every = ["left", "right", "sum"]
        self.assertEqual(self.outputs(every), every)
        self.assertEqual(self.outputs(every, keep="both"), every)
        self.assertEqual(self.outputs(every, keep="left"), ["left", "sum"])
        self.assertEqual(self.outputs(every, keep="first"), ["left", "sum"])  # its former name
        self.assertEqual(self.outputs(every, keep="right"), ["right", "sum"])

    def test_one_that_the_node_forgets_is_still_its_mistake(self):
        self.assertIn("did not return its output left", self.outputs(["left", "sum"], keep="left", forget=True))

    def test_the_sample_plugin_loads(self):
        fake, init = self.host(load_of(HELLO))
        fake.handshake(init)


class Given(unittest.TestCase):
    def test_every_setting_has_to_hold_and_an_unknown_value_hides_nothing(self):
        inputs = [{"name": n, "constraints": {"choices": ["a", "b"]}} for n in ("x", "y")]
        output = {"name": "o", "when": {"x": ["a"], "y": ["b"]}}
        for x, y, given in (("a", "b", True), ("a", "a", False), ("b", "b", False), ("other", "b", True), (None, "b", True)):
            self.assertEqual(is_given(output, inputs, {"x": x, "y": y}), given, (x, y))
        self.assertTrue(is_given({"name": "o"}, inputs, {}))


if __name__ == "__main__":
    unittest.main()
