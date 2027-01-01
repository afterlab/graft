"""What the Python checks of CI (and a developer with a CPU build of PyTorch) need to know about the repository's Python projects.

    python tools/ci_python.py requirements   third-party requirements of every pack, sample plugin and the worker, one per line,
                                             without torch (installed from the CPU index first) and without Graft's own packages;
                                             the GPU builds of onnxruntime become the CPU one and bitsandbytes is left out. A pack
                                             with an environment of its own (graft-sand3d: bpy) is left out: CI builds that one
                                             from its own lock
    python tools/ci_python.py torch [cu128]  the versions of torch and torchvision that Graft's lock installs, for the CPU index; with a
                                             wheel set, those a computer gets that needs this set
    python tools/ci_python.py pythonpath     the source folders of the SDK, the worker, the packs and the samples, as a PYTHONPATH
    python tools/ci_python.py plugins        the pack folders, as GRAFT_PLUGIN_DIRS

The packs are imported from their source folders (as Graft's own environment does), nothing of Graft is installed.
"""

from __future__ import annotations

import os
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKS = sorted(p.parent for p in (ROOT / "python" / "plugins").glob("*/pyproject.toml"))
SAMPLES = sorted(p.parent for p in (ROOT / "examples" / "plugins").glob("*/pyproject.toml"))
SDK, WORKER = ROOT / "python" / "graft-sdk", ROOT / "python" / "graft-worker"
# Installed from the CPU index before the rest, so that nothing pulls a CUDA build.
TORCH = {"torch", "torchvision", "torchaudio"}
# Replaced by the CPU build, or left out: GPU-only wheels.
SWAP = {"onnxruntime-gpu": "onnxruntime", "bitsandbytes": None}
NAME = re.compile(r"^[A-Za-z0-9_.-]+")


def dependencies(folder: Path) -> list[str]:
    return tomllib.loads((folder / "pyproject.toml").read_text(encoding="utf-8"))["project"].get("dependencies", [])


def own_environment(folder: Path) -> bool:
    """A pack that is not in the shared torch environment (`[tool.graft].environment.group`), as graft.sand3d with bpy."""
    tool = tomllib.loads((folder / "pyproject.toml").read_text(encoding="utf-8")).get("tool", {}).get("graft", {})
    return tool.get("environment", {}).get("group", "torch") != "torch"


def requirements() -> list[str]:
    out: list[str] = []
    for folder in [WORKER, *(p for p in PACKS if not own_environment(p)), *SAMPLES]:
        for line in dependencies(folder):
            name = NAME.match(line).group(0).lower().replace("_", "-")  # type: ignore[union-attr]
            if name in TORCH or name.startswith("graft-"):
                continue
            if name in SWAP:
                if SWAP[name] is None:
                    continue
                line = SWAP[name] + line[len(name):]
            if line not in out:
                out.append(line)
    return out


def locked_torch() -> list[str]:
    """The versions users get (the CUDA builds in the core pack's lock), without the build tag: a newer PyTorch is not what Graft runs."""
    lock = tomllib.loads((ROOT / "python" / "plugins" / "graft-core-nodes" / "uv.lock").read_text(encoding="utf-8"))
    found = {p["name"]: p["version"].partition("+")[0] for p in lock["package"] if p["name"] in ("torch", "torchvision") and "+cu" in p["version"]}
    return [f"{name}=={found[name]}" for name in ("torch", "torchvision")]


def torch_of(wheel_set: str) -> list[str]:
    """The last release of a closed wheel set (LAST_RELEASE, from which Graft's setup takes it too)."""
    table = (ROOT / "crates" / "graft-workers" / "src" / "env" / "project.rs").read_text(encoding="utf-8")
    torch, vision = re.search(rf'\("{wheel_set}", "([\d.]+)", "([\d.]+)"\)', table).groups()  # type: ignore[union-attr]
    return [f"torch=={torch}", f"torchvision=={vision}"]


def source_folders() -> list[Path]:
    folders = [SDK / "src", WORKER / "src"]
    for folder in [*PACKS, *SAMPLES]:
        folders += [p for p in (folder / "src", folder / "dev") if p.is_dir()]
    return folders


def main(argv: list[str]) -> int:
    what = argv[0] if argv else ""
    if what == "requirements":
        print("\n".join(requirements()))
    elif what == "torch":
        print("\n".join(torch_of(argv[1]) if len(argv) > 1 and argv[1] else locked_torch()))
    elif what == "pythonpath":
        print(os.pathsep.join(str(p) for p in source_folders()))
    elif what == "plugins":
        print(os.pathsep.join(str(p) for p in PACKS))
    else:
        print(__doc__, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
