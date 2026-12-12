"""Dev tooling: run a graph document (the FaceDetailer subgraph file) node by node through real worker executors,
one per plugin, with the engine's implicit mapping of a list fed into a single-value port. It reads the same
file the compiler inlines, so wiring mistakes (wrong port names, types, missing links) fail here."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from leaxer_worker import _protocol as p


def concrete(ty: str, arch: str) -> str:
    """`Model<A>` -> `Model<sdxl>`: the arch the gate runs with."""
    return ty.replace("<A>", f"<{arch}>")


class GraphRun:
    def __init__(self, document: Path, hosts: dict[str, Any], manifests: dict[str, dict], arch: str = "sdxl"):
        self.doc = json.loads(Path(document).read_text(encoding="utf-8"))
        self.hosts, self.arch = hosts, arch
        self.specs = {plugin: {n["id"]: n for n in m["nodes"]} for plugin, m in manifests.items()}
        self.values: dict[str, dict[str, Any]] = {}
        self.log: list[str] = []

    def spec_of(self, node: dict) -> tuple[str, dict]:
        plugin, rest = node["type"].split("@", 1)
        return plugin, self.specs[plugin][rest.split("/", 1)[1]]

    def order(self) -> list[str]:
        nodes = self.doc["nodes"]
        done: list[str] = []
        while len(done) < len(nodes):
            progressed = False
            for nid, node in nodes.items():
                deps = {ref["from"].split(":")[0] for ref in node.get("inputs", {}).values() if "from" in ref}
                if nid not in done and deps <= set(done):
                    done.append(nid)
                    progressed = True
            if not progressed:
                raise ValueError("the graph has a cycle or a link to a missing node")
        return done

    def resolve(self, nid: str, node: dict, spec: dict, bound: dict[str, Any]) -> dict[str, tuple[Any, str]]:
        """Input values by port: links first, then interface bindings, then the node's own constants; the spec default
        applies when nothing is given."""
        interface = {f"{nid}:{port}": inp["name"] for inp in self.doc["interface"]["inputs"] for ref in inp["bind"] for node_id, port in [ref.split(":")] if node_id == nid}
        by_port = {port.split(":")[1]: name for port, name in interface.items()}
        out: dict[str, tuple[Any, str]] = {}
        for port in spec["inputs"]:
            name, ty = port["name"], concrete(port["ty"], self.arch)
            ref = node.get("inputs", {}).get(name, {})
            if "from" in ref:
                src, sport = ref["from"].split(":")
                out[name] = (self.values[src][sport], ty)
            elif name in by_port and by_port[name] in bound:
                out[name] = (bound[by_port[name]], ty)
            elif "value" in ref:
                out[name] = (ref["value"], ty)
            elif name in by_port:
                default = next(i.get("default") for i in self.doc["interface"]["inputs"] if i["name"] == by_port[name])
                if default is not None:
                    out[name] = (default, ty)
        return out

    def call(self, host: Any, spec: dict, args: dict[str, tuple[Any, str]]) -> dict[str, Any]:
        inputs: dict[str, Any] = {}
        ports = {port["name"]: port for port in spec["inputs"]}
        for name, (value, ty) in args.items():
            if isinstance(value, p.ValueDesc):
                inputs[name] = value
            elif ty.startswith("List<"):
                inner = ty[5:-1]
                inputs[name] = [(v, inner) for v in value] if value else p.ValueDesc(ty=ty, repr=p.ValueReprList(items=[]))
            elif ty in ("Int", "Float", "String", "Bool") or ty.startswith("ModelFile<") or ty == "Seed":
                inputs[name] = value
            else:
                inputs[name] = (value, ty)
        for name, port in ports.items():
            if name in inputs and port["ty"] == "Seed":
                inputs[name] = value_seed(inputs[name])
        return host.run(spec["id"], inputs).outputs

    def run(self, bound: dict[str, Any]) -> dict[str, Any]:
        """`bound` maps interface input names to values (ModelFile descriptors included). Returns the interface outputs."""
        for nid in self.order():
            node = self.doc["nodes"][nid]
            plugin, spec = self.spec_of(node)
            host = self.hosts[plugin]
            args = self.resolve(nid, node, spec, bound)
            single = {n: ty for n, (_, ty) in args.items() if isinstance(args[n][0], list) and not ty.startswith("List<")}
            if single:
                length = len(args[next(iter(single))][0])
                outputs: dict[str, list] = {o["name"]: [] for o in spec["outputs"]}
                for k in range(length):
                    item = {n: ((v[k] if n in single else v), ty) for n, (v, ty) in args.items()}
                    for oname, value in self.call(host, spec, item).items():
                        outputs[oname].append(value)
                self.log.append(f"{nid} ({spec['id']}): mapped over {length} item(s)")
            else:
                outputs = self.call(host, spec, args)
                self.log.append(f"{nid} ({spec['id']})")
            self.values[nid] = outputs
        return {o["name"]: self.values[o["from"].split(":")[0]][o["from"].split(":")[1]] for o in self.doc["interface"]["outputs"]}


def value_seed(value: Any) -> Any:
    """A seed constant as the worker receives it: the resolved integer."""
    if isinstance(value, dict):
        return int(value.get("value", 0))
    return int(value)
