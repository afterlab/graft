"""Walk the SDK's manifest tooling and opaque registry on a throwaway plugin:

    uv run --project python/leaxer-sdk python python/leaxer-sdk/examples/sdk_demo.py

Builds a manifest, checks it, then breaks the plugin in the ways `check` must catch (stale manifest,
entry signature, undeclared opaque kind) and exercises the opaque bundle round trip."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import leaxer as lx
from leaxer import opaque_registry as reg

PYPROJECT = """
[project]
name = "demo-nodes"
version = "0.1.0"

[tool.leaxer]
name = "demo.pack"
title = "Demo pack"
modules = ["demo_pack.nodes"]
%s
"""

NODES = '''
import leaxer as lx
from leaxer import In, Out

@lx.opaque("demo.pack.blob")
class Blob:
    def to_bundle(self): return {}, {}
    @classmethod
    def from_bundle(cls, tensors, meta): return cls()

@lx.node(id="Scale", title="Scale", category="demo", inputs=[In("x", "Float", default=1.0), In("by", "Float", default=2.0)], outputs=[Out("y", "Float")])
def scale(ctx, *, x, %s):
    return {"y": x * by}
'''


def run(*args: str) -> None:
    r = subprocess.run([sys.executable, "-m", "leaxer", *args], capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip().replace(str(ROOT), "<plugin>")
    print(f"$ leaxer {' '.join(a.replace(str(ROOT), '<plugin>') for a in args)}\n{textwrap.indent(out, '    ')}\n    exit {r.returncode}")


def write_plugin(opaque_types: str, params: str) -> None:
    (ROOT / "pyproject.toml").write_text(PYPROJECT % opaque_types)
    pkg = ROOT / "src" / "demo_pack"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "nodes.py").write_text(NODES % params)


class FakeTensor:
    def __init__(self, shape: tuple[int, ...]) -> None:
        self.shape, self.dtype = shape, "float32"


@lx.opaque("demo.pack.detections")
class Detections:
    def __init__(self, boxes: FakeTensor, labels: list[str]) -> None:
        self.boxes, self.labels = boxes, labels

    def to_bundle(self) -> tuple[dict, dict]:
        return {"boxes": self.boxes}, {"labels": self.labels}

    @classmethod
    def from_bundle(cls, tensors: dict, meta: dict) -> "Detections":
        return cls(tensors["boxes"], meta["labels"])


def opaque_demo() -> None:
    print("== opaque registry ==")
    d = Detections(FakeTensor((3, 4)), ["face", "face", "hand"])
    b = reg.to_bundle(d)
    print("to_bundle:", b.kind, {k: v.shape for k, v in b.tensors.items()}, b.meta)
    back = reg.from_bundle(b.kind, b.tensors, b.meta)
    print("from_bundle:", type(back).__name__, back.boxes.shape, back.labels)

    def refused(label: str, fn) -> None:
        try:
            fn()
        except Exception as e:  # noqa: BLE001 - the demo prints whatever is refused
            print(f"refused {label}: {type(e).__name__}: {e}")
        else:
            print(f"NOT REFUSED: {label}")

    refused("pickle-style meta", lambda: reg.check_bundle({}, {"obj": object()}))
    refused("non-tensor entry", lambda: reg.check_bundle({"x": [1, 2, 3]}, {}))
    refused("unknown kind", lambda: reg.from_bundle("demo.pack.nothing", {}, {}))
    refused("bad kind id", lambda: lx.opaque("Bad Kind")(Detections))
    refused("duplicate kind", lambda: lx.opaque("demo.pack.detections")(type("Other", (), {"to_bundle": lambda self: ({}, {}), "from_bundle": classmethod(lambda cls, t, m: cls())})))


ROOT = Path(tempfile.mkdtemp(prefix="leaxer-sdk-demo-"))

if __name__ == "__main__":
    opaque_demo()
    print("\n== manifest tooling ==")
    write_plugin('opaque_types = [{ kind = "demo.pack.blob", title = "Blob" }]', "by")
    run("build-manifest", str(ROOT))
    run("build-manifest", str(ROOT), "--out", str(ROOT / "copy.json"))
    run("check", str(ROOT))
    print("-- edit the node's title without rebuilding")
    (ROOT / "src" / "demo_pack" / "nodes.py").write_text((ROOT / "src" / "demo_pack" / "nodes.py").read_text().replace('title="Scale"', 'title="Scale it"'))
    run("check", str(ROOT))
    print("-- entry signature missing input 'by'")
    write_plugin('opaque_types = [{ kind = "demo.pack.blob", title = "Blob" }]', "w")
    run("build-manifest", str(ROOT))
    run("check", str(ROOT))
    print("-- opaque class not listed in opaque_types")
    write_plugin("", "by")
    run("build-manifest", str(ROOT))
    run("check", str(ROOT))
    print("-- not a plugin directory")
    run("check", str(ROOT / "src"))
