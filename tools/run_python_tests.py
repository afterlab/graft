"""Runs every Python test folder of the repository, each in a process of its own (the test modules of two packs may have the same name),
one at a time if not told otherwise.

    python tools/run_python_tests.py [--shard 1/2] [--processes 2] [--ran ran.json] [folder-name-part ...]
    python tools/run_python_tests.py coverage ran-*.json

Needs an environment with PyTorch (the CPU build is enough) and what the packs import; see tools/ci_python.py. No GPU, no model
file and no network are used. The folders are python/graft-sdk/tests, python/graft-worker/tests, python/plugins/*/tests and examples/plugins/*/tests; with
arguments only the folders whose path contains one of them are run. The name of every test file is printed before it starts, so that
the last one says where a process died that could not say it itself.

`--shard 1/2` runs the first of two shares (SECONDS has what takes how long), `--processes 2` does two halves of it at a time, each with
half of the processors, and `--ran` writes the names of the tests that ran; `coverage` takes those of all shares and fails when a test file
was run by none of them or by two.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ci_python  # noqa: E402

ROOT = ci_python.ROOT
FOLDER = "--folder"  # this file again, in the process of one folder

# Seconds on a slow runner of the CI (4 processors) with four processes at a time, to share the work among jobs and processes. A folder that
# is named here is run as a whole; the files of SPLIT are shared one by one, and one without a number counts 3.
SPLIT = ("python/graft-worker/tests", "python/plugins/graft-core-nodes/tests")
SECONDS = {
    "python/graft-sdk/tests": 35, "python/plugins/graft-ltx/tests": 30, "python/plugins/graft-restore/tests": 130,
    "python/plugins/graft-tts/tests": 25, "examples/plugins/toy-diffusion/tests": 20,
    "test_sharp.py": 110, "test_splat_training.py": 100, "test_kandinsky_vsr.py": 80, "test_encoder_kinds.py": 75, "test_odd_sizes.py": 65,
    "test_relayvsr_parts.py": 36, "test_guard.py": 28, "test_flito.py": 25, "test_direct3d.py": 24, "test_oom_retry.py": 20, "test_taomate.py": 20,
    "test_restore.py": 17, "test_calls.py": 16, "test_plugins.py": 14, "test_programs.py": 12, "test_freeze.py": 11, "test_outputs_by_setting.py": 10,
    "test_assistant.py": 420, "test_settings_matrix.py": 330, "test_one_sampling_path.py": 150, "test_unread_inputs.py": 105,
    "test_tatami_nodes.py": 28, "test_plugin_samplers.py": 17, "test_language_models.py": 17, "test_family_values.py": 13, "test_owners.py": 12,
    "test_qwen4.py": 11, "test_toolkit.py": 11, "test_streamed_families.py": 10, "test_dust.py": 8,
}
OTHER_CHECKS = 110  # what the first share's job does after the tests (`graft check` on every pack; .github/workflows/checks.yml)


Unit = tuple[int, str, list[str]]  # seconds, folder, files: what is not divided further


def test_folders() -> list[Path]:
    folders = [ci_python.SDK / "tests", ci_python.WORKER / "tests", *(p / "tests" for p in [*ci_python.PACKS, *ci_python.SAMPLES])]
    return [f for f in folders if f.is_dir()]


class File(unittest.TestSuite):
    """The tests of one file; says its name first, and how long they took when that is long."""

    def __init__(self, tests: unittest.TestSuite, name: str) -> None:
        super().__init__(tests)
        self.name = name

    def run(self, result: unittest.TestResult, debug: bool = False) -> unittest.TestResult:
        print(f"   {self.name}", file=sys.stderr, flush=True)
        started = time.monotonic()
        super().run(result, debug)
        if (seconds := time.monotonic() - started) >= 5:
            print(f"   {self.name}: {seconds:.0f} s", file=sys.stderr, flush=True)
        return result


def cases(suite: unittest.TestSuite) -> Iterator[unittest.TestCase]:
    for item in suite:
        yield from cases(item) if isinstance(item, unittest.TestSuite) else (item,)


class Files(unittest.TestLoader):
    """`discover` of some files of a folder; notes the names of their tests."""

    def __init__(self, names: list[str]) -> None:
        super().__init__()
        self.names, self.found = names, {}

    def discover(self, start_dir: str, *_args: str, **_kwargs: str) -> unittest.TestSuite:
        suite = unittest.TestSuite()
        for name in self.names:
            file = File(super().discover(start_dir, name), name)
            self.found[name] = [str(case) for case in cases(file)]
            suite.addTest(file)
        return suite


def test_files(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.glob("test*.py"))


def share(units: list[Unit], index: int, count: int, first: int = 0) -> list[Unit]:
    """What number `index` of `count` runs of `units`: the longest first, each to the one with the least to do so far. `first`: seconds that
    number 1 has to do beside them."""
    load, mine = [first] + [0] * (count - 1), []
    for unit in sorted(units, key=lambda u: (-u[0], u[1:])):
        job = min(range(count), key=lambda j: (load[j], j))
        load[job] += unit[0]
        if job == index - 1:
            mine.append(unit)
    return mine


def all_units() -> list[Unit]:
    units: list[Unit] = []
    for path in test_folders():
        folder, files = path.relative_to(ROOT).as_posix(), test_files(path)
        if folder in SPLIT:
            units += [(SECONDS.get(name, 3), folder, [name]) for name in files]
        else:
            units.append((SECONDS.get(folder, 5), folder, files))
    return units


def by_folder(units: list[Unit]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for _, folder, files in units:
        out.setdefault(folder, []).extend(files)
    return {folder: sorted(files) for folder, files in sorted(out.items())}


def coverage(ran: Iterable[str]) -> int:
    """Every test file of the repository was run by exactly one of the shares, and had a test."""
    counts: dict[str, list[int]] = {}
    for path in ran:
        for name, tests in json.loads(Path(path).read_text(encoding="utf-8")).items():
            counts.setdefault(name, []).append(len(tests))
    files = {f"{folder.relative_to(ROOT).as_posix()}/{name}" for folder in test_folders() for name in test_files(folder)}
    bad = [f"{name}: run by none" for name in sorted(files - counts.keys())]
    bad += [f"{name}: run {len(n)} times" for name, n in sorted(counts.items()) if len(n) > 1]
    bad += [f"{name}: no test in it" for name, n in sorted(counts.items()) if not sum(n)]
    print("\n".join([*bad, f"{sum(map(sum, counts.values()))} tests in {len(counts)} of {len(files)} files"]))
    return 1 if bad else 0


def run_folder(folder: str, ran: str, names: list[str]) -> None:
    """In the process of one folder: `python -m unittest discover -s <folder>` that names the files."""
    sys.path[:] = [os.getcwd(), *(p for p in sys.path if Path(p) != Path(__file__).resolve().parent)]  # as `-m` has it: not tools/
    files = Files(names)
    done = unittest.main(module=None, testLoader=files, exit=False,
                         argv=["unittest", "discover", "-s", folder, "-v" if os.environ.get("VERBOSE") else "-q"])
    Path(ran).write_text(json.dumps(files.found), encoding="utf-8")
    sys.exit(not done.result.wasSuccessful())


def main(args: list[str]) -> int:
    if args[:1] == [FOLDER]:
        run_folder(args[1], args[2], args[3:])
    if args[:1] == ["coverage"]:
        return coverage(args[1:])
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder", nargs="*")
    ap.add_argument("--shard", default="1/1")
    ap.add_argument("--processes", type=int, default=1)
    ap.add_argument("--ran", type=Path)
    given = ap.parse_args(args)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(str(p) for p in ci_python.source_folders()), "PYTHONUTF8": "1",
           "PYTHONFAULTHANDLER": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": ""}
    if os.name == "nt":
        # Some Windows machines of GitHub promise AMX and die of it (0xc000001d); Graft does the same for its workers on such a machine
        # (crates/graft-workers/src/cpu.rs).
        env.setdefault("ONEDNN_MAX_CPU_ISA", "AVX512_CORE_FP16")
    if given.processes > 1:
        env["OMP_NUM_THREADS"] = str(max(1, (os.cpu_count() or 1) // given.processes))
    index, count = (int(n) for n in given.shard.split("/"))
    units = share(all_units(), index, count, first=OTHER_CHECKS * given.processes if count > 1 else 0)
    units = [u for u in units if not given.folder or any(a in u[1] for a in given.folder)]
    failed: list[str] = []
    tests: dict[str, list[str]] = {}

    def lane(number: int) -> None:
        before = f"{number}| " if given.processes > 1 else ""
        for name, files in by_folder(share(units, number, given.processes)).items():
            started = time.monotonic()
            print(f"{before}== {name}", flush=True)
            with tempfile.TemporaryDirectory() as tmp:
                ran = Path(tmp) / "ran.json"
                command = [sys.executable, "-X", "faulthandler", __file__, FOLDER, str(ROOT / name), str(ran), *files]
                own = {"GRAFT_TE_CACHE_DIR": str(Path(tmp) / "te"),  # not in the data folder of whoever runs them
                       "YOLO_CONFIG_DIR": tmp}  # Ultralytics writes its settings when it is imported
                with subprocess.Popen(command, env={**env, **own}, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      encoding="utf-8", errors="replace") as run:
                    for line in run.stdout:  # type: ignore[union-attr]
                        print(before + line, end="", flush=True)
                if ran.exists():
                    tests.update({f"{name}/{file}": found for file, found in json.loads(ran.read_text(encoding="utf-8")).items()})
            ended = "ok" if run.returncode == 0 else f"FAILED ({run.returncode:#x})"
            print(f"{before}-- {name}: {ended} in {time.monotonic() - started:.0f} s", flush=True)
            if run.returncode:
                failed.append(name)

    with ThreadPoolExecutor(given.processes) as lanes:
        list(lanes.map(lane, range(1, given.processes + 1)))
    if given.ran:
        given.ran.write_text(json.dumps(tests, indent=1), encoding="utf-8")
    if failed:
        print("failed: " + ", ".join(failed), file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
