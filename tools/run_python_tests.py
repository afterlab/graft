"""Runs every Python test folder of the repository, each in a process of its own (one torch process at a time, and the test
modules of two packs may have the same name).

    python tools/run_python_tests.py [folder-name-part ...]

Needs an environment with PyTorch (the CPU build is enough) and what the packs import; see tools/ci_python.py. No GPU, no model
file and no network are used. The folders are python/graft-sdk/tests, python/graft-worker/tests, python/plugins/*/tests and examples/plugins/*/tests; with
arguments only the folders whose path contains one of them are run. The name of every test file is printed before it starts, so that
the last one says where a process died that could not say it itself.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
import unittest
from collections.abc import Iterator
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ci_python  # noqa: E402

ROOT = ci_python.ROOT
FOLDER = "--folder"  # this file again, in the process of one folder


def test_folders() -> list[Path]:
    folders = [ci_python.SDK / "tests", ci_python.WORKER / "tests", *(p / "tests" for p in [*ci_python.PACKS, *ci_python.SAMPLES])]
    return [f for f in folders if f.is_dir()]


class File(unittest.TestSuite):
    """The tests of one file; says its name first."""

    def run(self, result: unittest.TestResult, debug: bool = False) -> unittest.TestResult:
        if first := next(cases(self), None):
            print(f"   {type(first).__module__}", file=sys.stderr, flush=True)
        return super().run(result, debug)


def cases(suite: unittest.TestSuite) -> Iterator[unittest.TestCase]:
    for item in suite:
        yield from cases(item) if isinstance(item, unittest.TestSuite) else (item,)


class Files(unittest.TestLoader):
    def discover(self, *args: str, **kwargs: str) -> unittest.TestSuite:
        return unittest.TestSuite(File(file) for file in super().discover(*args, **kwargs))


def run_folder(folder: str) -> None:
    """In the process of one folder: `python -m unittest discover -s <folder>` that names the files."""
    sys.path[:] = [os.getcwd(), *(p for p in sys.path if Path(p) != Path(__file__).resolve().parent)]  # as `-m` has it: not tools/
    unittest.main(module=None, testLoader=Files(), argv=["unittest", "discover", "-s", folder, "-v" if os.environ.get("VERBOSE") else "-q"])


def main(args: list[str]) -> int:
    if args[:1] == [FOLDER]:
        run_folder(args[1])
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(str(p) for p in ci_python.source_folders()), "PYTHONUTF8": "1",
           "PYTHONFAULTHANDLER": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": ""}
    if os.name == "nt":
        # Some Windows machines of GitHub promise AMX and die of it (0xc000001d); Graft does the same for its workers on such a machine
        # (crates/graft-workers/src/cpu.rs).
        env.setdefault("ONEDNN_MAX_CPU_ISA", "AVX512_CORE_FP16")
    failed = []
    for folder in test_folders():
        name = folder.relative_to(ROOT).as_posix()
        if args and not any(a in name for a in args):
            continue
        started = time.monotonic()
        print(f"== {name}", flush=True)
        done = subprocess.run([sys.executable, "-X", "faulthandler", __file__, FOLDER, str(folder)], env=env, cwd=ROOT)
        print(f"-- {name}: {'ok' if done.returncode == 0 else f'FAILED ({done.returncode:#x})'} in {time.monotonic() - started:.0f} s", flush=True)
        if done.returncode:
            failed.append(name)
    if failed:
        print("failed: " + ", ".join(failed), file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
