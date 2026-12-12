#!/usr/bin/env python3
"""Check example graphs against the generated plugin manifests (stdlib only).

For every node: the type resolves in a manifest, every input name is a port, constants fit the port
type (choices, ranges, model kind, file refs), required ports are linked or set, links go from a real
output to a compatible input (type variables unified per node, as the compiler does), interface binds
and outputs point at real ports, and subgraph bodies (including the Retry body) are checked too.

The Rust std / flow nodes have no generated manifest yet, so their ports come from the table below
(docs/contracts/std-nodes.md and graph-format.md section 4).

    python3 examples/check_ports.py [graph.graft.json ...]     (default: every example)
"""
import glob, json, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKS = {"graft.core": "python/plugins/graft-core", "graft.detect": "python/plugins/graft-detect"}
VAR = re.compile(r"^[A-Z]$")


def parse(t):
    t = t.strip()
    if "<" not in t:
        return (t, [])
    name, rest = t.split("<", 1)
    args, depth, cur = [], 0, ""
    for ch in rest[:-1]:
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
        if ch == "," and depth == 0:
            args.append(cur)
            cur = ""
        else:
            cur += ch
    args.append(cur)
    return (name, [parse(a) for a in args])


def show(p):
    return p[0] + ("<" + ",".join(show(a) for a in p[1]) + ">" if p[1] else "")


def family(a):
    return a.split(".")[0]


def unify(pat, con, env):
    """Match concrete type 'con' against pattern 'pat', binding variables in env. Returns an error or None."""
    if not pat[1] and VAR.match(pat[0]):
        cur = env.get(pat[0])
        if cur is None:
            env[pat[0]] = con
            return None
        return None if cur == con else f"{pat[0]} is {show(cur)} but this is {show(con)}"
    if pat[0] == "Float" and con[0] == "Int" and not con[1]:
        return None
    if pat[0] == "File" and con[0] == "File" and pat[1] and con[1]:
        a, b = pat[1][0][0], con[1][0][0]
        return None if a == b or a.endswith("/*") and b.startswith(a[:-1]) else f"file type {b} is not {a}"
    if pat[0] != con[0] or len(pat[1]) != len(con[1]):
        return f"{show(con)} does not fit {show(pat)}"
    for p, c in zip(pat[1], con[1]):
        e = unify(p, c, env)
        if e:
            return e
    return None


def subst(t, env):
    if not t[1] and VAR.match(t[0]):
        return env.get(t[0], t)
    return (t[0], [subst(a, env) for a in t[1]])


def port(name, ty, default=None, optional=False, variadic=False, choices=None, **kw):
    return {"name": name, "ty": ty, "default": default, "optional": optional, "variadic": variadic, "choices": choices, **kw}


STD = {
    "Seed": ([port("seed", "Seed")], [("seed", "Seed")]),
    "Wildcard": ([port("text", "String"), port("seed", "Seed")], [("text", "String")]),
    "StringTemplate": ([port("template", "String"), port("values", "String", variadic=True)], [("text", "String")]),
    "Compare": ([port("op", "String", choices=["eq", "ne", "lt", "le", "gt", "ge"]), port("a", "T"), port("b", "T")], [("result", "Bool")]),
    "ListLength": ([port("list", "List<T>")], [("length", "Int")]),
    "ListIndex": ([port("list", "List<T>"), port("index", "Int")], [("item", "T")]),
    "MakeList": ([port("items", "T", variadic=True)], [("list", "List<T>")]),
}
STD_T = {"Compare": ["Int", "Float", "String"]}


def load_specs():
    global SPECS
    specs, hashes = {}, {}
    SPECS = specs
    for plugin, rel in PACKS.items():
        m = json.load(open(os.path.join(ROOT, rel, "graft-plugin.json")))
        hashes[plugin] = m["manifest_hash"][:12]
        for n in m["nodes"]:
            ins = [port(i["name"], i["ty"], i.get("default"), i.get("optional", False), bool(i.get("variadic")), i["constraints"].get("choices"),
                        lo=i["constraints"].get("min"), hi=i["constraints"].get("max")) for i in n["inputs"]]
            binds = {t["name"]: t.get("bind") for t in n.get("type_params", [])}
            specs[f"{plugin}/{n['id']}"] = {"in": ins, "out": [(o["name"], o["ty"]) for o in n["outputs"]], "binds": binds}
        for s in m.get("subgraph_nodes", []):
            g = json.load(open(os.path.join(ROOT, rel, s["file"])))
            ins = []
            for i in g["interface"]["inputs"]:
                inner = [lookup_inner(g, b) for b in i["bind"]]
                opt = any(p is not None and (p["optional"] or p["default"] is not None) for p in inner) or "default" in i
                ins.append(port(i["name"], i["type"], i.get("default"), opt, False, i.get("constraints", {}).get("choices"),
                                lo=i.get("constraints", {}).get("min"), hi=i.get("constraints", {}).get("max")))
            outs = [(o["name"], out_type(g, o["from"], specs)) for o in g["interface"]["outputs"]]
            specs[f"{plugin}/{s['id']}"] = {"in": ins, "out": outs, "binds": {}}
    for k, (ins, outs) in STD.items():
        specs[f"graft.std/{k}"] = {"in": ins, "out": outs, "binds": {}, "one_of": STD_T.get(k)}
    return specs, hashes


def lookup_inner(g, ref):
    nid, pn = ref.split(":")
    n = g["nodes"].get(nid)
    spec = SPECS.get(plugin_of(n["type"]) if n else "")
    return None if not spec else next((p for p in spec["in"] if p["name"] == pn), None)


def plugin_of(ty):
    return ty.split("@")[0] + "/" + ty.split("/")[-1]


def out_type(g, ref, specs):
    nid, pn = ref.split(":")
    spec = specs.get(plugin_of(g["nodes"][nid]["type"]))
    return next((t for n, t in spec["out"] if n == pn), "?") if spec else "?"


SPECS = {}


class Checker:
    def __init__(self, doc):
        self.doc, self.errors, self.stats = doc, [], {"nodes": 0, "links": 0, "constants": 0, "binds": 0}

    def err(self, scope, msg):
        self.errors.append(f"{scope}: {msg}")

    def spec_of(self, scope, nid, n):
        ty = n["type"]
        if ty.startswith("graft.flow@"):
            return self.flow_spec(scope, nid, n)
        s = SPECS.get(plugin_of(ty))
        if s is None:
            self.err(f"{scope}/{nid}", f"unknown node type {ty}")
        return s

    def flow_spec(self, scope, nid, n):
        name = ty_name(n["type"])
        if name != "Retry":
            self.err(f"{scope}/{nid}", f"flow node {name} is not covered by this checker")
            return None
        body = n.get("props", {}).get("body")
        sg = self.doc.get("subgraphs", {}).get(body)
        if sg is None:
            self.err(f"{scope}/{nid}", f"Retry body {body!r} is not a subgraph of the document")
            return None
        if n.get("props", {}).get("on_exhausted") not in ("fail", "last"):
            self.err(f"{scope}/{nid}", "on_exhausted must be fail or last")
        names = {i["name"]: i["type"] for i in sg["inputs"]}
        if names.get("attempt") != "Int" or names.get("seed") != "Seed":
            self.err(f"{scope}/{nid}", "the body needs inputs attempt: Int and seed: Seed")
        outs = {o["name"]: o["type"] for o in sg["outputs"]}
        if outs.get("accept") != "Bool":
            self.err(f"{scope}/{nid}", "the body needs an output accept: Bool")
        ins = [port("max_attempts", "Int", 3, lo=1, hi=None), port("seed", "Seed", {"mode": "random", "value": 0})]
        ins += [port(i["name"], i["type"], i.get("default"), "default" in i) for i in sg["inputs"] if i["name"] not in ("attempt", "seed")]
        return {"in": ins, "out": [(k, v) for k, v in outs.items() if k != "accept"] + [("attempts", "Int")], "binds": {}}

    def run(self):
        self.scope("root", self.doc["nodes"], None)
        for sid, sg in self.doc.get("subgraphs", {}).items():
            inputs = {i["name"]: i["type"] for i in sg["inputs"]}
            self.scope(sid, sg["nodes"], inputs)
            for o in sg["outputs"]:
                t = self.out_ref(sid, sg["nodes"], o["from"])
                if t and t != "?" and not self.match(parse(o["type"]), parse(t), {}):
                    self.err(sid, f"output {o['name']} is {o['type']} but {o['from']} is {t}")
        self.interface()
        return self.errors

    def match(self, pat, con, env):
        return unify(pat, con, env) is None

    def scope(self, scope, nodes, sub_inputs):
        self.types = getattr(self, "types", {})
        order, seen = [], set()

        def visit(k, stack=()):
            if k in seen or k not in nodes:
                return
            if k in stack:
                self.err(scope, f"cycle through {k}")
                return
            for i in nodes[k]["inputs"].values():
                if "from" in i:
                    visit(i["from"].split(":")[0], stack + (k,))
            seen.add(k)
            order.append(k)

        for k in nodes:
            visit(k)
        out_types = {}
        for nid in order:
            n = nodes[nid]
            self.stats["nodes"] += 1
            spec = self.spec_of(scope, nid, n)
            if spec is None:
                continue
            env = {}
            where = f"{scope}/{nid} ({ty_name(n['type'])})"
            ports = {p["name"]: p for p in spec["in"]}
            for p in spec["in"]:
                if p["name"] in ports and n["inputs"].get(p["name"]) is None and not p["variadic"]:
                    if p["default"] is None and not p["optional"]:
                        self.err(where, f"required input {p['name']} is neither linked nor set")
            if spec.get("one_of"):
                env["_one_of"] = spec["one_of"]
            # constants first (they bind arch variables), then links
            for name, inp in n["inputs"].items():
                p = ports.get(name) or ports.get(name.rsplit(".", 1)[0])
                if p is None or (name != p["name"] and not (p["variadic"] and re.fullmatch(re.escape(p["name"]) + r"\.\d+", name))):
                    self.err(where, f"no input port {name!r}")
                    continue
                if "value" in inp:
                    self.constant(where, p, name, inp["value"], spec, env, n)
            for name, inp in n["inputs"].items():
                p = ports.get(name) or ports.get(name.rsplit(".", 1)[0])
                if p is None or "from" not in inp:
                    continue
                self.stats["links"] += 1
                src = self.link_type(scope, nodes, out_types, sub_inputs, inp["from"], where)
                if src is None:
                    continue
                e = unify(parse(p["ty"]), parse(src), env)
                if e:
                    self.err(where, f"input {name} <- {inp['from']}: {e}")
            if "_one_of" in env:
                t = env.get("T")
                if t and t[0] not in env["_one_of"]:
                    self.err(where, f"T = {show(t)} is not one of {env['_one_of']}")
            out_types[nid] = {name: show(subst(parse(ty), env)) for name, ty in spec["out"]}
        self.types[scope] = out_types

    def constant(self, where, p, name, v, spec, env, n):
        self.stats["constants"] += 1
        t = parse(p["ty"])
        base = t[0]
        ok = True
        if base == "Int":
            ok = isinstance(v, int) and not isinstance(v, bool)
        elif base == "Float":
            ok = isinstance(v, (int, float)) and not isinstance(v, bool)
        elif base == "Bool":
            ok = isinstance(v, bool)
        elif base == "String":
            ok = isinstance(v, str)
        elif base == "Seed":
            ok = isinstance(v, dict) and v.get("mode") in ("fixed", "random", "increment") and isinstance(v.get("value"), int)
        elif base == "ModelFile":
            ok = isinstance(v, dict) and v.get("kind") == t[1][0][0] and isinstance(v.get("name"), str)
            if ok and v.get("arch"):
                bind = next((b for b in spec["binds"].values() if b and b.get("from_model_file") == p["name"]), None)
                if bind:
                    env[next(k for k, b in spec["binds"].items() if b is bind)] = (family(v["arch"]), [])
        elif base == "File":
            ok = isinstance(v, dict) and isinstance(v.get("path"), str)
        if not ok:
            self.err(where, f"constant for {name} does not fit {p['ty']}: {json.dumps(v)[:60]}")
            return
        if p["choices"] and str(v) not in [str(c) for c in p["choices"]]:
            self.err(where, f"{name}={v!r} is not one of {p['choices']}")
        if base in ("Int", "Float"):
            if p.get("lo") is not None and v < p["lo"] or p.get("hi") is not None and v > p["hi"]:
                self.err(where, f"{name}={v} is outside [{p.get('lo')}, {p.get('hi')}]")
        for k, b in spec["binds"].items():
            if b and b.get("from_input") == p["name"]:
                env[k] = (str(v), [])

    def link_type(self, scope, nodes, out_types, sub_inputs, ref, where):
        nid, pn = ref.split(":")
        if nid == "$in":
            if sub_inputs is None or pn not in sub_inputs:
                self.err(where, f"{ref} is not an input of the subgraph")
                return None
            return sub_inputs[pn]
        if nid not in nodes:
            self.err(where, f"link source {nid} does not exist")
            return None
        t = out_types.get(nid)
        if t is None:
            return None
        if pn not in t:
            self.err(where, f"{nid} has no output {pn!r} (has {sorted(t)})")
            return None
        return t[pn]

    def out_ref(self, scope, nodes, ref):
        nid, pn = ref.split(":")
        t = self.types.get(scope, {}).get(nid)
        if t is None or pn not in t:
            self.err(scope, f"output reference {ref} does not exist")
            return None
        return t[pn]

    def interface(self):
        root = self.doc["nodes"]
        for i in self.doc.get("interface", {}).get("inputs", []):
            for b in i["bind"]:
                self.stats["binds"] += 1
                nid, pn = b.split(":")
                n = root.get(nid)
                spec = SPECS.get(plugin_of(n["type"])) if n and not n["type"].startswith("graft.flow@") else (self.flow_spec("interface", nid, n) if n else None)
                p = None if spec is None else next((q for q in spec["in"] if q["name"] == pn or q["variadic"] and pn.startswith(q["name"] + ".")), None)
                if p is None:
                    self.err("interface", f"input {i['name']} binds {b}, which is not a port")
                elif not self.match(parse(p["ty"]), parse(i["type"]), {}):
                    self.err("interface", f"input {i['name']}: {i['type']} does not fit {b} ({p['ty']})")
        for o in self.doc.get("interface", {}).get("outputs", []):
            self.stats["binds"] += 1
            if self.out_ref("root", root, o["from"]) is None:
                pass


def ty_name(t):
    return t.split("/")[-1]


def main():
    global SPECS
    SPECS, hashes = load_specs()
    print("manifests: " + ", ".join(f"{k} {v}" for k, v in hashes.items()) + "; std/flow from docs/contracts/std-nodes.md")
    files = sys.argv[1:] or sorted(glob.glob(os.path.join(ROOT, "examples", "*.graft.json")))
    bad = 0
    for f in files:
        doc = json.load(open(f))
        c = Checker(doc)
        errs = c.run()
        used = {n["type"].split("@")[0] for n in doc["nodes"].values()}
        for sg in doc.get("subgraphs", {}).values():
            used |= {n["type"].split("@")[0] for n in sg["nodes"].values()}
        for u in sorted(used - set(doc["requires"]["plugins"])):
            errs.append(f"requires does not list {u}")
        s = c.stats
        print(f"{os.path.basename(f)}: {s['nodes']} nodes, {s['links']} links, {s['constants']} constants, {s['binds']} interface binds -> " + ("ok" if not errs else f"{len(errs)} problem(s)"))
        for e in errs:
            print("   -", e)
        bad += bool(errs)
    sys.exit(1 if bad else 0)


main()
