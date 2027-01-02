"""A model command that fails answers its request with the error; the worker and what it holds stay.

Run in a worker environment: `python -m unittest discover -s python/graft-worker/tests`."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from graft_worker import _protocol as p
from graft_worker.fakehost import _EXIT
from test_plugins import Plugins, load_of

STEPS = '''
import torch
from graft_worker.models.manager import ModelManager

def hold(ctx):
    ctx.models.get("acme.held", load=lambda: torch.nn.Linear(8, 8), bytes_hint=288, label="held")

    def broken(self, *_a, **_k):
        raise RuntimeError("could not allocate memory")

    ModelManager.unload = ModelManager.offload = ModelManager.trim = broken
    return {}

def held(ctx):
    return {"keys": [m.key for m in ctx.models.state().entries]}
'''


class ModelCommands(Plugins):
    """Through a real worker process."""

    def test_a_command_that_fails_leaves_the_worker_and_its_models(self):
        root = self.plugin("acme_cmds", "")
        (root / "src" / "acme_cmds" / "steps.py").write_text(STEPS, encoding="utf-8")
        host, init = self.host(load_of(root, "acme.cmds"))
        host.handshake(init)

        def call(task: int, entry: str) -> object:
            return host.run_task(p.Call(task=task, plugin="acme.cmds", entry=f"acme_cmds.steps:{entry}", params={}, model_roots=[]), timeout=60)

        self.assertIsInstance(call(1, "hold"), p.WorkerDone)
        commands = (p.ModelCmdUnload(key="acme.held"), p.ModelCmdTrimVram(target_free=1 << 40), p.ModelCmdOffload(key="acme.held", tier="cpu"))
        for req, cmd in enumerate(commands, start=7):
            with self.subTest(cmd=type(cmd).__name__):
                host.send(p.HostModelCmd(cmd=cmd, req=req))
                while not isinstance(answer := host.next(timeout=30), p.WorkerReqError):
                    self.assertIsNot(answer, _EXIT, "the worker is gone")
                    self.assertIsNotNone(answer, "no answer")
                self.assertEqual(answer.req, req)
                self.assertIn("could not allocate memory", answer.error.message)
        end = call(2, "held")
        self.assertIsInstance(end, p.WorkerDone, end)
        self.assertEqual(end.result["keys"], ["acme.held"])


if __name__ == "__main__":
    unittest.main()
