"""Runs every Python test folder of the repository, each in a process of its own (one torch process at a time, and the test
modules of two packs may have the same name).

    python tools/run_python_tests.py [folder-name-part ...]

Needs an environment with PyTorch (the CPU build is enough) and what the packs import; see tools/ci_python.py. No GPU, no model
file and no network are used. The folders are python/graft-sdk/tests, python/graft-worker/tests, python/plugins/*/tests and examples/plugins/*/tests; with
arguments only the folders whose path contains one of them are run.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ci_python  # noqa: E402

ROOT = ci_python.ROOT


def test_folders() -> list[Path]:
    folders = [ci_python.SDK / "tests", ci_python.WORKER / "tests", *(p / "tests" for p in [*ci_python.PACKS, *ci_python.SAMPLES])]
    return [f for f in folders if f.is_dir()]


def main(args: list[str]) -> int:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(str(p) for p in ci_python.source_folders()), "PYTHONUTF8": "1",
           "PYTHONFAULTHANDLER": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": ""}
    failed = []
    for folder in test_folders():
        name = folder.relative_to(ROOT).as_posix()
        if args and not any(a in name for a in args):
            continue
        started = time.monotonic()
        print(f"== {name}", flush=True)
        done = subprocess.run([sys.executable, "-X", "faulthandler", "-m", "unittest", "discover", "-s", str(folder), "-v" if os.environ.get("VERBOSE") else "-q"], env=env, cwd=ROOT)
        print(f"-- {name}: {'ok' if done.returncode == 0 else f'FAILED ({done.returncode:#x})'} in {time.monotonic() - started:.0f} s", flush=True)
        if done.returncode:
            failed.append(name)
    if failed:
        print("failed: " + ", ".join(failed), file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
