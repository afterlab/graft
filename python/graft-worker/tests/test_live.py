"""Live inputs: values that change while a node runs, where its sound is heard, and the wish to finish, through a real worker process.

Run in a worker environment: `python -m unittest discover -s python/graft-worker/tests`."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from graft import manifest
from graft_worker import _protocol as p
from test_plugins import Plugins, load_of

TAKE = '''
import time

@g.node(id="Take", title="Take", category="demo",
        inputs=[In("mood", "String", default="calm", live=True), In("speed", "Float", default=1.0, min=0.5, max=2.0, live=True), In("seconds", "Float", default=20.0)],
        outputs=[Out("said", "String")])
def take(ctx, *, mood, speed, seconds):
    said, end = [], time.monotonic() + seconds
    while time.monotonic() < end:
        ctx.check_cancelled()
        now = ctx.live
        line = f"{now.values['mood']} {now.values['speed']} {now.position} {now.playing}"
        if line not in said:
            said.append(line)
            ctx.stream("said", line + ";")
        if now.finish:
            return {"said": "; ".join([*said, "finished"])}
        time.sleep(0.01)
    return {"said": "; ".join([*said, "ran out", str((mood, speed))])}
'''


def text(value: str) -> p.ValueDesc:
    return p.ValueDesc(ty="String", repr=p.ValueReprInline(value=value))


class LiveInputs(Plugins):
    def setUp(self):
        super().setUp()
        root = self.plugin("acme_take", TAKE)
        manifest.build(root)
        self.fake, init = self.host(load_of(root))
        self.hello = self.fake.handshake(init)

    def take(self, task: int, tell: dict[str, p.Live], **inputs: p.ValueDesc) -> object:
        """Runs one; each message of `tell` is sent once its key was written by the worker."""

        def say(line: str) -> None:
            for key in [k for k in tell if k in line]:
                self.fake.send(tell.pop(key))

        self.fake.say = say
        return self.fake.run_task(
            p.Execute(task=task, job="j", node_path="n", node_type="acme.take@0.1/Take", entry="acme_take.nodes:take", want=["said"],
                      hints=p.ExecHints(), inputs=inputs, preview=p.PreviewSpec(enabled=False, max_side=64, min_interval_ms=100)), timeout=60)

    def said(self, end: object) -> str:
        self.assertIsInstance(end, p.WorkerResult, end)
        return end.outputs["said"].repr.value

    def test_a_running_node_hears_what_changes_and_finishes(self):
        self.assertIn("live", self.hello.features)
        end = self.take(1, {
            "calm": p.Live(task=1, values={"mood": text("wild")}, playback=p.Playback(position_s=0.5, playing=True), finish=False),
            "wild": p.Live(task=1, values={}, playback=p.Playback(position_s=None, playing=False), finish=True),
        })
        said = self.said(end).split("; ")
        self.assertEqual(said[0], "calm 1.0 None False")
        self.assertIn("wild 1.0 0.5 True", said)
        self.assertEqual(said[-1], "finished")

    def test_a_message_for_a_task_that_has_ended_changes_nothing(self):
        self.said(self.take(1, {"calm": p.Live(task=1, values={}, playback=None, finish=True)}))
        self.fake.send(p.Live(task=1, values={"mood": text("late")}, playback=None, finish=True))
        said = self.said(self.take(2, {}, seconds=p.ValueDesc(ty="Float", repr=p.ValueReprInline(value=0.1))))
        self.assertEqual(said, "calm 1.0 None False; ran out; ('calm', 1.0)")

    def test_a_value_it_cannot_read_leaves_the_one_before(self):
        wrong = p.ValueDesc(ty="Float", repr=p.ValueReprInline(value="fast"))
        end = self.take(1, {"calm": p.Live(task=1, values={"speed": wrong, "mood": text("wild")}, playback=None, finish=True)})
        self.assertIn("wild 1.0 None False", self.said(end))


if __name__ == "__main__":
    unittest.main()
