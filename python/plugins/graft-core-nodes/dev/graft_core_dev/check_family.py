"""One command per family: `python -m graft_core_dev.check_family <family>` (docs/porting-a-model.md, "Checks").

Finds the family's harness file (`python/plugins/*/dev/**/families/<family>.py` or `examples/plugins/*/dev/...`), then:

1. writes its tiny files (`write`);
2. runs every chain twice in-process (the worker's code path) and asserts finite outputs, the expected shapes, the same
   hashes for the same seed, the `EQUAL` pairs (LoRA strength 0 = no LoRA) and the `DIFFERENT` pairs;
3. runs the first chain once through `python -m graft_worker.run_node` (a worker process);
4. scans the written files and the captured headers in `$GRAFT_SCRATCH_DIR/headers/<family>/` as sparse files and
   checks `SPARSE`; dry-loads every captured header with the family's `dry`;
5. runs every cross-family check (`dev/**/checks/*.py`, `run(family, ctx)`);
6. `graft validate` on the family's examples when `GRAFT_BIN` names the graft binary (the tiny files are the model
   folder `MODEL_FOLDER` of a throwaway model root; the plugin and graft-core-nodes are the plugin folders).

Exit status 0 when nothing failed. Large outputs stay in a temporary folder (printed).
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import ModuleType
from typing import Any

REPO = Path(__file__).resolve().parents[5]


def find(name: str) -> Path:
    hits = sorted({*REPO.glob(f"python/plugins/*/dev/**/families/{name}.py"), *REPO.glob(f"examples/plugins/*/dev/**/families/{name}.py")})
    if not hits:
        raise SystemExit(f"no harness file families/{name}.py under any plugin's dev folder")
    if len(hits) > 1:
        raise SystemExit(f"several harness files for {name}: {', '.join(str(h.relative_to(REPO)) for h in hits)}")
    return hits[0]


def _load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def beside(fam: ModuleType) -> tuple[Path, ...]:
    """The packs whose nodes a harness's chains use beside its own (`WITH`), loaded into every host made for its pack."""
    from graft_core_dev.tiny import chain

    more = tuple(REPO / p for p in getattr(fam, "WITH", ()))
    chain.BESIDE[(REPO / fam.PLUGIN).resolve()] = more
    return more


def check_files() -> list[Path]:
    return sorted(p for pattern in ("python/plugins/*/dev/**/checks/*.py", "examples/plugins/*/dev/**/checks/*.py")
                  for p in REPO.glob(pattern) if p.name != "__init__.py")


class Result:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.failed = 0

    def item(self, what: str, problems: list[str] | None = None, note: str = "") -> None:
        problems = problems or []
        self.failed += bool(problems)
        self.lines.append(f"{'FAIL' if problems else 'ok  '} {what}{(': ' + note) if note else ''}")
        self.lines += [f"       {p}" for p in problems]


def run(name: str, *, seed: int = 0, work: Path | None = None) -> Result:
    from graft_core_dev.tiny import chain, sparse

    fam = _load(find(name), f"graft_family_{name}")
    plugin = REPO / fam.PLUGIN
    if str(plugin / "src") not in sys.path:
        sys.path.insert(0, str(plugin / "src"))
    work = work or Path(tempfile.mkdtemp(prefix=f"graft-family-{name}-"))
    res = Result()
    res.lines.append(f"family {name}: plugin {fam.PLUGIN}, work folder {work}")

    files = fam.write(work / "files", seed, REPO)
    res.item("tiny files", note=", ".join(f"{r}={p.name} ({p.stat().st_size} B)" for r, p in files.items()))

    more = beside(fam)
    host = chain.host_for(plugin)
    runs: dict[str, Any] = {}
    for cname, steps in fam.chains(files).items():
        try:
            a, b = chain.run(host, steps), chain.run(host, steps)
        except Exception as err:  # noqa: BLE001 - report every chain
            res.item(f"chain {cname}", [f"{type(err).__name__}: {err}"])
            continue
        runs[cname] = a
        res.item(f"chain {cname}", chain.check(a, run_b=b, shapes=getattr(fam, "SHAPES", {}).get(cname)),
                 note=" ".join(f"{k}={v}" for k, v in a.hashes().items()))
    for want_equal, pairs in ((True, getattr(fam, "EQUAL", [])), (False, getattr(fam, "DIFFERENT", []))):
        for ca, ka, cb, kb in pairs:
            if ca in runs and cb in runs:
                equal = chain.same(runs[ca], ka, runs[cb], kb)
                res.item(f"{ca}.{ka} {'==' if want_equal else '!='} {cb}.{kb}",
                         [] if equal == want_equal else [f"outputs are {'different' if not equal else 'equal'}"])

    first = next(iter(fam.chains(files).values()))
    status, out = chain.run_protocol(plugin, first, work / "run_node", more=more)
    res.item("run_node chain (worker process)", [] if status == 0 else [f"exit {status}, see {out / 'transcript.txt'}"])

    expect = getattr(fam, "SPARSE", {})
    if expect:
        try:
            scanned = sparse.scan(work / "files", plugins=[plugin, *more])
            problems = []
            for role, fields in expect.items():
                if role not in files:
                    problems.append(f"{role}: its captured header is missing")
                    continue
                got = scanned.get(files[role].name)
                for k, v in fields.items():
                    if got is None or getattr(got, k) != v:
                        problems.append(f"{files[role].name}: {k}={None if got is None else getattr(got, k)}, expected {v}")
            res.item("scan of the tiny files", problems, note="; ".join(f"{n}: {d.kind}/{d.arch}" for n, d in scanned.items()))
        except (FileNotFoundError, RuntimeError) as err:
            res.item("scan of the tiny files", [str(err)])
    if hasattr(fam, "dry"):
        from graft_core.loading.state_dict import read_header

        for role in getattr(fam, "DRY", ()):
            report = fam.dry(read_header(files[role])[0])
            res.item(f"dry load of the tiny {role} file", [] if report.ok else [report.summary()], note=report.summary())
    headers = sorted((Path(os.environ.get("GRAFT_SCRATCH_DIR", "")) / "headers" / name).glob("*.header.json"))
    if headers:
        try:
            scanned = sparse.scan_headers(headers, plugins=[plugin, *more])
            res.item(f"sparse scan of {len(headers)} captured headers", note="; ".join(f"{n}: {d.kind}/{d.arch}" for n, d in scanned.items()))
        except (FileNotFoundError, RuntimeError) as err:
            res.item("sparse scan of captured headers", [str(err)])
        if hasattr(fam, "dry"):
            from graft_core_dev.tiny.dry import read_captured

            for h in headers:
                report = fam.dry(read_captured(h))
                res.item(f"dry load {h.name}", [] if report.ok else [report.summary()], note=report.summary())
    else:
        res.item("captured headers", note=f"none in $GRAFT_SCRATCH_DIR/headers/{name}/")

    ctx = {"files": files, "runs": runs, "plugin": plugin, "work": work, "repo": REPO}
    for path in check_files():
        try:
            problems = _load(path, f"graft_check_{path.stem}").run(fam, ctx)
        except Exception as err:  # noqa: BLE001
            problems = [f"{type(err).__name__}: {err}"]
        res.item(f"check {path.relative_to(REPO)}", problems)

    graft = os.environ.get("GRAFT_BIN")
    models = work / "models"
    folder = models / getattr(fam, "MODEL_FOLDER", name)
    folder.mkdir(parents=True, exist_ok=True)
    for path in files.values():
        if not (folder / path.name).exists():
            (folder / path.name).symlink_to(path)
    env = {k: v for k, v in os.environ.items() if k != "GRAFT_DEV_CONFIG"}
    env.update(GRAFT_PLUGIN_DIRS=os.pathsep.join(str(p) for p in dict.fromkeys([plugin, *more, REPO / "python/plugins/graft-core-nodes"])),
               GRAFT_MODEL_DIRS=str(models), GRAFT_DATA_DIR=str(work / "data"))
    for example in getattr(fam, "EXAMPLES", []):
        if not graft:
            res.item(f"graft validate {example}", note="skipped (GRAFT_BIN not set)")
            continue
        proc = subprocess.run([graft, "validate", str(REPO / example)], capture_output=True, text=True, env=env)
        res.item(f"graft validate {example}", [] if proc.returncode == 0 else [(proc.stdout + proc.stderr).strip()[-600:]])
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="check_family", description=__doc__.split("\n\n")[0])
    ap.add_argument("family")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--work", type=Path)
    args = ap.parse_args(argv)
    res = run(args.family, seed=args.seed, work=args.work)
    print("\n".join(res.lines))
    print(f"\n{args.family}: {'FAILED (' + str(res.failed) + ')' if res.failed else 'passed'}")
    return 1 if res.failed else 0


if __name__ == "__main__":
    sys.exit(main())
