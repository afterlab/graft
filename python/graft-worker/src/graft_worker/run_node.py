"""Run one node (or a small chain) outside the app with a fake host.

    python -m graft_worker.run_node <plugin dir> <node id> --inputs inputs.json --out <dir>
    python -m graft_worker.run_node <plugin dir> --chain chain.json --out <dir>

`inputs.json` maps port names to JSON values (scalars as themselves; a model file as
`{"path": ..., "name": ..., "kind": ...}`; a typed value as `{"$type": "Latent<sdxl>", "value": ...}`).
A chain file is a list of `{"id": ..., "node": ..., "inputs": {...}}` (optional `"effect": {"approved": true,
"idempotency_key": "..."}` for a side-effect node, `"oom_retry": true` for the host's retry after an out-of-memory failure); an input written
`{"$from": "<step id>.<port>"}` takes the earlier step's output, which stays resident in the worker.
The plugin's `graft-plugin.json` (build it with `python -m graft build-manifest`) is what the fake host
"knows"; a stale manifest is refused by the worker, as in the app.

Previews are written as PNG into the output folder, results as `<step>.result.json`, files from output
nodes under `<out>/files/`. The transcript goes to stdout. Exit status 0 when every step produced a result."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from graft_worker import _protocol as p
from graft_worker.fakehost import FakeHost, InitRefused


def scalar_type(value: Any) -> str:
    for py, name in ((bool, "Bool"), (int, "Int"), (float, "Float"), (str, "String")):
        if isinstance(value, py):
            return name
    return "Any"


def build_input(port: dict[str, Any], value: Any, results: dict[str, p.ValueDesc], type_vars: set[str]) -> p.ValueDesc:
    if isinstance(value, dict) and "$from" in value:
        if value["$from"] not in results:
            raise SystemExit(f"input {port['name']}: {value['$from']} is not an earlier output")
        return results[value["$from"]]
    ty = port["ty"]
    if isinstance(value, dict) and "$type" in value:
        ty, value = value["$type"], value.get("value")
    elif ty in type_vars:
        ty = scalar_type(value)
    return p.ValueDesc(ty=ty, repr=p.ValueReprInline(value=value))


def load_steps(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.chain:
        return json.loads(Path(args.chain).read_text(encoding="utf-8"))
    inputs = json.loads(Path(args.inputs).read_text(encoding="utf-8")) if args.inputs else {}
    return [{"id": args.node, "node": args.node, "inputs": inputs}]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="run_node", description=__doc__.split("\n\n")[0])
    ap.add_argument("plugin_dir", type=Path)
    ap.add_argument("node", nargs="?", help="node id (omit with --chain)")
    ap.add_argument("--with", dest="more", type=Path, action="append", default=[], metavar="PLUGIN_DIR",
                    help="another plugin to load in the same worker, before this one, for a chain through nodes of both (repeat it)")
    ap.add_argument("--pythonpath", action="store_true",
                    help="start the worker the way tests of a checkout do: it reads PYTHONPATH instead of running isolated (-I), so graft_worker and "
                         "the packs need not be installed")
    ap.add_argument("--inputs", type=Path)
    ap.add_argument("--chain", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cancel-after", type=float, help="send cancel this many seconds after the task starts")
    ap.add_argument("--cancel-grace", type=float, default=5.0, help="kill the worker if cancel is not answered in this time")
    ap.add_argument("--ping-every", type=float, default=0.0, help="ping the worker while a task runs")
    ap.add_argument("--preview-ms", type=int, default=100)
    ap.add_argument("--preview-side", type=int, default=320)
    ap.add_argument("--manifest-hash", help="send this manifest hash instead of the one in graft-plugin.json (to see a refusal)")
    ap.add_argument("--repeat", type=int, default=1, help="run the whole sequence this many times in one worker")
    args = ap.parse_args(argv)
    if not args.chain and not args.node:
        ap.error("give a node id or --chain")

    plugin_dir = args.plugin_dir.resolve()
    manifest = json.loads((plugin_dir / "graft-plugin.json").read_text(encoding="utf-8"))
    others = [(d.resolve(), json.loads((d / "graft-plugin.json").read_text(encoding="utf-8"))) for d in args.more]
    # A node id two plugins share is the first one's: the plugin under test before the others.
    nodes = {n["id"]: (m["name"], n) for m in (manifest, *(m for _, m in others))[::-1] for n in m["nodes"]}
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="graft-run-node-"))

    def say(line: str) -> None:
        print(line, flush=True)

    host = FakeHost(out, say, isolated=not args.pythonpath)
    init = p.Init(
        worker_id="w-fake", env_id="e-fake",
        plugins=[*(p.PluginLoad(name=m["name"], version=m["version"], root=str(d), manifest_hash=m["manifest_hash"]) for d, m in others),
                 p.PluginLoad(name=manifest["name"], version=manifest["version"], root=str(plugin_dir),
                              manifest_hash=args.manifest_hash or manifest["manifest_hash"])],
        settings=p.WorkerSettings(device_index=0, memory_mode="auto", attention="sdpa", deterministic=False, preview_method="latent_rgb"),
        dirs=p.WorkerDirs(temp=str(scratch / "temp"), cache=str(scratch / "cache"), outputs=str(out / "files")),
        path_map=[], shm_prefix="lxfake", log_level="info",
    )
    status = 0
    try:
        host.handshake(init)
        task = 0
        for round_no in range(args.repeat):
            results: dict[str, p.ValueDesc] = {}
            for step in load_steps(args):
                if step["node"] not in nodes:
                    raise SystemExit(f"no node {step['node']} in {', '.join(q.name for q in init.plugins)}: {sorted(nodes)}")
                plugin, spec = nodes[step["node"]]
                task += 1
                ports = {pt["name"]: pt for pt in spec["inputs"]}
                type_vars = {tp["name"] for tp in spec["type_params"]}
                inputs = {k: build_input(ports[k], v, results, type_vars) for k, v in step.get("inputs", {}).items()}
                execute = p.Execute(
                    task=task, job="fake-job", node_path=step["id"], node_type=f"{plugin}@{spec['version']}/{spec['id']}",
                    entry=spec["implementations"][0]["entry"], inputs=inputs, want=[o["name"] for o in spec["outputs"]],
                    preview=p.PreviewSpec(enabled=True, max_side=args.preview_side, min_interval_ms=args.preview_ms),
                    effect=p.EffectCtx(**step["effect"]) if step.get("effect") else None,
                    hints=p.ExecHints(memory_mode=step.get("memory_mode"), oom_retry=bool(step.get("oom_retry", False))),
                    sink=p.SinkCtx(manifest_json="{}", graph_json="{}", output_dir=str(out / "files"), filename_prefix=spec["id"].lower()),
                )
                end = host.run_task(execute, cancel_after=args.cancel_after, grace=args.cancel_grace, ping_every=args.ping_every)
                if isinstance(end, p.WorkerResult):
                    for port, desc in end.outputs.items():
                        results[f"{step['id']}.{port}"] = desc
                    suffix = f"-{round_no + 1}" if args.repeat > 1 else ""
                    (out / f"{step['id']}{suffix}.result.json").write_text(
                        json.dumps({k: v.to_wire() for k, v in end.outputs.items()}, indent=2, default=lambda b: f"<{len(b)} bytes>") + "\n",
                        encoding="utf-8")
                else:
                    status = 1
                    if end in ("worker_crashed", "killed_after_grace"):
                        break
    except InitRefused as e:
        say(f"host: init refused by the worker: {e}")
        status = 3
    finally:
        host.shutdown()
    return status


if __name__ == "__main__":
    sys.exit(main())
