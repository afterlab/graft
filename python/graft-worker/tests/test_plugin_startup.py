"""A missing plugin dependency must not keep a healthy peer from serving nodes."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from graft_worker import _protocol as p
from graft_worker.fakehost import FakeHost

DIAG = Path(__file__).resolve().parents[1] / "plugins" / "graft-diag"


class PluginStartup(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        broken = self.root / "broken"
        (broken / "src").mkdir(parents=True)
        (broken / "pyproject.toml").write_text(
            '[project]\nversion = "0.1.0"\n[tool.graft]\n'
            'name = "test.broken"\ntitle = "Broken"\nmodules = ["test_broken"]\n',
            encoding="utf-8",
        )
        (broken / "src" / "test_broken.py").write_text(
            'raise ImportError("missing test dependency")\n', encoding="utf-8",
        )
        self.broken = p.PluginLoad(name="test.broken", version="0.1.0", root=str(broken), manifest_hash="")
        manifest = json.loads((DIAG / "graft-plugin.json").read_text(encoding="utf-8"))
        self.healthy = p.PluginLoad(
            name=manifest["name"], version=manifest["version"], root=str(DIAG),
            manifest_hash=manifest["manifest_hash"],
        )
        self.echo = next(spec for spec in manifest["nodes"] if spec["id"] == "Echo")

    def start(self, plugins):
        host = FakeHost(self.root, lambda _: None)
        for pipe in (host.proc.stdin, host.proc.stdout, host.proc.stderr):
            self.addCleanup(pipe.close)
        self.addCleanup(host.shutdown)
        self.assertIsInstance(host.next(timeout=10), p.Hello)
        host.send(p.Init(
            worker_id="test", env_id="test", plugins=plugins,
            settings=p.WorkerSettings(device_index=0, memory_mode="auto", attention="sdpa",
                                      deterministic=False, preview_method="none"),
            dirs=p.WorkerDirs(temp=str(self.root), cache=str(self.root), outputs=str(self.root)),
            path_map=[], shm_prefix="graft_test", log_level="error",
        ))
        return host, host.next(timeout=10)

    def test_import_failure_warns_and_the_healthy_node_can_run(self):
        host, reply = self.start([self.broken, self.healthy])
        self.assertIsInstance(reply, p.Ready)
        node_type = f"{self.healthy.name}@{self.echo['version']}/Echo"
        self.assertIn(node_type, reply.nodes)
        self.assertTrue(any("test.broken" in entry and "missing test dependency" in entry for entry in reply.warnings))

        output = host.run_task(p.Execute(
            task=1, job="test", node_path="echo", node_type=node_type,
            entry=self.echo["implementations"][0]["entry"],
            inputs={"value": p.ValueDesc(ty="String", repr=p.ValueReprInline(value="hello"))}, want=["value"],
            preview=p.PreviewSpec(enabled=False, max_side=64, min_interval_ms=100),
        ), timeout=10)
        self.assertIsInstance(output, p.WorkerResult)
        self.assertEqual(output.outputs["value"].repr, p.ValueReprInline(value="hello"))

    def test_no_loaded_plugins_preserves_the_initialization_failure(self):
        _, reply = self.start([self.broken])
        self.assertIsInstance(reply, p.WorkerInitFailed)
        self.assertIn("test.broken", reply.error.message)

    def test_invalid_metadata_is_still_fatal_even_with_a_healthy_plugin(self):
        invalid = p.PluginLoad(name="test.invalid", version="0.1.0", root=str(self.root), manifest_hash="")
        _, reply = self.start([self.healthy, invalid])
        self.assertIsInstance(reply, p.WorkerInitFailed)
        self.assertIn("no pyproject.toml", reply.error.message)
