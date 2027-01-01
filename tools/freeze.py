"""The freeze of 0.1.x: what plugins, workflows, scripts and agents rely on, against the snapshots of 0.1.0 and what was added since.

    python tools/freeze.py check [app|sdk] [--complete]   what a change breaks (exit 1), and what is new
    python tools/freeze.py update [app|sdk]               add what is new to the snapshots; refuses while something is broken
    python tools/freeze.py released                       the snapshots still hold everything the last 0.1.x release had

`app`: nodes, formats, command line, MCP tools and what they answer; it runs `cargo run --example surface` (or takes its output with --surface).
`sdk`: the signatures of `graft` and `graft_core.toolkit` (what is provisional there in a list of its own, which may change), the keys of `[tool.graft]` and `python -m graft`; needs an environment with PyTorch and the core pack's packages. Without
either word, both. --complete also fails when something new is not in the snapshots yet.

The rules are in tools/freeze_rules.py; the snapshots, and when they are refreshed, in python/graft-worker/tests/compat/snapshots."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import runpy
import subprocess
import sys
from pathlib import Path
from typing import Any

import freeze_rules as rules

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOTS = ROOT / "python" / "graft-worker" / "tests" / "compat" / "snapshots"
PARTS = {"sdk": ("sdk", "provisional", "project"), "app": ("nodes", "packs", "categories", "formats", "mcp", "commands", "results")}
REFRESH = "python tools/freeze.py update"
Json = dict[str, Any]


# --- the surface of this checkout --------------------------------------------------------------------------------------------


def some(**values: Any) -> Json:
    """Only what says something: no null, false or empty value."""
    return {k: v for k, v in values.items() if v is not None and v is not False and v not in ([], {})}


def port(spec: Json) -> Json:
    c = spec.get("constraints") or {}
    variadic = spec.get("variadic")
    out = {"type": spec["ty"]}
    if spec.get("default") is not None:
        out["default"] = spec["default"]
    return out | some(
        optional=spec.get("optional"), min=c.get("min"), max=c.get("max"), choices=c.get("choices"), choice_aliases=c.get("choice_aliases"),
        regex=c.get("regex"), extensions=c.get("extensions"), variadic=variadic and [variadic["min"], variadic.get("max")],
        link_only=spec.get("link_only"), const_only=spec.get("const_only"), lazy=spec.get("lazy"), requires=spec.get("requires"), caps_from=spec.get("caps_from"),
        arch_defaults=spec.get("arch_defaults"), when=spec.get("when"), aliases=spec.get("aliases"))


def type_param(spec: Json) -> Json:
    kind = spec["kind"]
    return some(bound=kind.get("arch", {}).get("bound"), one_of=kind.get("type", {}).get("one_of"), bind=spec.get("bind"))


def node(spec: Json) -> Json:
    return {"version": spec["version"]} | some(
        aliases=spec.get("aliases"), deprecated=bool(spec.get("deprecated")), output_node=spec.get("output_node"),
        inputs={i["name"]: port(i) for i in spec["inputs"]}, outputs={o["name"]: port(o) for o in spec["outputs"]},
        type_params={t["name"]: rule for t in spec.get("type_params", []) if (rule := type_param(t))},
        require_any=spec.get("require_any"), ports_from=spec.get("ports_from"), migrations=spec.get("migrations"),
        effect=spec.get("effect"), comfy=spec.get("comfy") and some(**spec["comfy"]))


def rule(spec: Json) -> Json:
    """A model rule without its description, which only the model browser shows."""
    return some(**{k: v for k, v in spec.items() if k != "description"})


def download(spec: Json) -> Json:
    """What a workflow that names the model relies on: where it goes, and that its files are the same ones."""
    files = "".join(f"{f['path']} {f['sha256']}\n" for f in sorted(spec["files"], key=lambda f: f["path"]))
    return some(kind=spec["kind"], arch=spec.get("arch"), folder=spec.get("folder"), files=hashlib.sha256(files.encode()).hexdigest()[:16])


def arch(spec: Json) -> Json:
    """`max_pixels` only says which sizes are offered."""
    return some(parent=spec.get("parent"), latent=some(**{k: v for k, v in (spec.get("latent") or {}).items() if k != "max_pixels"}))


def pack(manifest: Json) -> Json:
    ports = [p["ty"] for n in manifest["nodes"] for p in [*n["inputs"], *n["outputs"]]]
    kinds = {k for ty in ports for k in re.findall(r"Model(?:File|Dir)<([^<>]+)>", ty)} | {r["kind"] for r in manifest.get("model_rules", [])}
    types = {t["kind"] for t in manifest.get("opaque_types", [])} | {k for ty in ports for k in re.findall(r"Opaque<([^<>]+)>", ty)}
    return {"archs": {a["id"]: arch(a) for a in sorted(manifest["archs"], key=lambda a: a["id"])}, "model_kinds": sorted(kinds), "types": sorted(types)} | some(
        model_rules=[rule(r) for r in manifest.get("model_rules", [])], downloads={m["id"]: download(m) for m in manifest.get("models", [])})


def schema_type(s: Any) -> str:
    """A JSON schema in one line: `string | null`, `list<NodeId>`, `map<Input>`, `"a" | "b"`."""
    if not isinstance(s, dict):
        return "any"
    if "$ref" in s:
        return s["$ref"].rpartition("/")[2]
    if "const" in s:
        return json.dumps(s["const"])
    if "enum" in s:
        return " | ".join(json.dumps(v) for v in s["enum"])
    if parts := s.get("anyOf") or s.get("oneOf") or s.get("allOf"):
        return " | ".join(dict.fromkeys(t for p in parts for t in rules.top_level(schema_type(p), "|")))
    kinds = s.get("type")
    if isinstance(kinds, list):
        return " | ".join(schema_type(s | {"type": k}) for k in kinds)
    if kinds == "array":
        if "prefixItems" in s:
            return f"[{', '.join(schema_type(i) for i in s['prefixItems'])}]"
        item, count = schema_type(s.get("items")), s.get("minItems")
        return f"[{', '.join([item] * count)}]" if count and count == s.get("maxItems") else f"list<{item}>"
    if kinds == "object":
        if "properties" in s:
            needed = s.get("required", [])
            return "{" + ", ".join(f"{k}{'' if k in needed else '?'}: {schema_type(v)}" for k, v in s["properties"].items()) + "}"
        return f"map<{schema_type(s['additionalProperties'])}>" if isinstance(s.get("additionalProperties"), dict) else "object"
    return kinds or "any"


def schema_fields(s: Json) -> Json:
    """Name -> type and limits; the constant that tells a variant from the others is its name already."""
    out = {}
    for name, f in s.get("properties", {}).items():
        f = f if isinstance(f, dict) else {}
        if "const" in f:
            continue
        out[name] = {"type": schema_type(f)} | some(required=name in s.get("required", []), min=f.get("minimum"), max=f.get("maximum"))
        if f.get("default") is not None:
            out[name]["default"] = f["default"]
    return out


def variant(s: Json) -> str:
    """What tells one form of a tagged value from the others: the constant of its tag, or its only field."""
    fields = s["properties"]
    tags = [f["const"] for f in fields.values() if isinstance(f, dict) and "const" in f]
    return tags[0] if tags else " ".join(s.get("required") or fields)


def schema_shape(s: Json) -> Json:
    options = s.get("oneOf") or s.get("anyOf") or []
    if options and all("properties" in o for o in options):
        return {"variants": {variant(o): schema_fields(o) for o in options}}
    if options and all("const" in o or "enum" in o for o in options):
        return {"values": [v for o in options for v in o.get("enum", [o.get("const")])]}
    if "enum" in s:
        return {"values": s["enum"]}
    return {"fields": schema_fields(s)} if "properties" in s else {"type": schema_type(s)}


def answers(schemas: Json, skip: dict[str, set[str]] | None = None) -> Json:
    """What each command prints or tool answers, by the name of its type, and the shapes of those types. `skip`: forms of a type that it
    never prints."""
    out: Json = {"of": {}, "types": {}}
    for what, s in schemas.items():
        is_list = s.get("type") == "array"
        out["of"][what] = schema_type(s) if is_list else s["title"]
        for name, d in {**({} if is_list else {s["title"]: s}), **s.get("$defs", {})}.items():
            shape = schema_shape(d)
            if gone := (skip or {}).get(name):
                shape["variants"] = {k: v for k, v in shape["variants"].items() if k not in gone}
            if out["types"].setdefault(name, shape) != shape:
                raise SystemExit(f"two different types are called {name} in what Graft prints: give one another name (#[schemars(rename)])")
    used, todo = set(), [json.dumps(out["of"])]
    while todo:  # only what can be reached without the forms that were left out
        for name in set(re.findall(r"\w+", todo.pop())) & out["types"].keys() - used:
            used.add(name)
            todo.append(json.dumps(out["types"][name]))
    out["types"] = {name: shape for name, shape in sorted(out["types"].items()) if name in used}
    return out


# `graft run --json` prints these of no run (run_cmd.rs, `json_line`): they are the app's own, or pieces of a result that follows.
NOT_PRINTED = {
    "EngineEvent": {"doc_changed", "doc_opened", "doc_closed", "selection_changed", "models_changed", "folders_changed", "plugins_changed",
                    "recipes_changed", "model_download"},
    "RunEvent": {"node_preview", "node_audio", "node_text", "node_image"},
}


def definitions(edit_graph: Json, values: Json) -> Json:
    """Every type of a workflow file and a plugin manifest (the files under protocol/, which the Generated files job holds equal to the
    Rust types), the values a workflow stores for a model, a file and a seed, and the edits an agent writes. The app's own edits and the worker protocol are not promised: both ends are Graft's,
    and only the major version of the protocol is."""
    out: Json = {}
    for name in ("graph", "plugin-manifest"):
        s = json.loads((ROOT / "protocol" / f"{name}.schema.json").read_text(encoding="utf-8"))
        for key, d in {s["title"]: s, **s.get("$defs", {})}.items():
            if out.setdefault(key, schema_shape(d)) != schema_shape(d):
                raise SystemExit(f"two different types are called {key} in protocol/: give one another name (#[schemars(rename)])")
    out |= {name: schema_shape(d) for s in values.values() for name, d in {s["title"]: s, **s.get("$defs", {})}.items() if name not in out}
    return dict(sorted(({k: schema_shape(d) for k, d in edit_graph["$defs"].items()} | out).items()))


def app_surface(file: str | None) -> Json:
    if file:
        text = Path(file).read_text(encoding="utf-8")
    else:
        # Without `-p`: the same features as in a build of the tests, so nothing is built twice.
        text = subprocess.run(["cargo", "run", "--quiet", "--locked", "--example", "surface"], cwd=ROOT, check=True, stdout=subprocess.PIPE, encoding="utf-8").stdout
    app = json.loads(text)
    packs = sorted(app["packs"], key=lambda m: m["name"])
    return {
        "nodes": {m["name"]: {f"{n['id']}@{n['version'].split('.')[0]}": node(n) for n in sorted(m["nodes"], key=lambda n: (n["id"], n["version"]))} for m in packs},
        "packs": {m["name"]: pack(m) for m in packs},
        "categories": runpy.run_path(str(ROOT / "python/graft-sdk/src/graft/categories.py"))["CATEGORIES"],
        "formats": {"versions": app["versions"], "types": definitions(app["mcp"]["edit_graph"], app["values"])},
        "mcp": {name: schema_fields(s) for name, s in sorted(app["mcp"].items())},
        "commands": app["cli"],
        "results": {"exit_codes": app["exit_codes"], "commands": answers(app["prints"], NOT_PRINTED), "tools": answers(app["answers"])},
    }


def sdk_surface() -> Json:
    import public_api

    sys.path[:0] = [str(p) for p in public_api.SOURCES]
    api = public_api.Public()
    return {"sdk": public_api.surface(api), "provisional": public_api.provisional_surface(api), "project": project()}


def project() -> Json:
    """What an author writes into `[tool.graft]`, and the commands of `python -m graft`."""
    from graft import cli
    from graft import declaration_check as written

    tables = {"tool.graft": {"keys": sorted(written.TOOL_KEYS)}, "environment": {"keys": sorted(written.ENVIRONMENT_KEYS)}, "latent": {"keys": sorted(written.LATENT_FIELDS)}}
    tables |= {name: {"keys": sorted({*needed, *written.OTHER_FIELDS[name]}), "required": sorted(needed)} for name, needed in written.ENTRIES.items()}
    [sub] = [a for a in cli.parser()._actions if isinstance(a, argparse._SubParsersAction)]
    return {"tables": tables, "commands": {f"python -m graft {name}": {"args": arguments(p)} for name, p in sub.choices.items()}, "exit_codes": cli.EXIT_CODES}


def arguments(parser: argparse.ArgumentParser) -> Json:
    """In the form examples/surface.rs gives those of `graft`."""
    actions = [a for a in parser._actions if not isinstance(a, argparse._HelpAction)]
    places = [a for a in actions if not a.option_strings]
    out = {f"<{a.dest.upper()}>": {"value": True, "place": i} | some(required=a.required) for i, a in enumerate(places, 1)}
    for a in (a for a in actions if a.option_strings):
        name = max(a.option_strings, key=len)
        out[name] = {"value": a.nargs != 0} | some(aliases=[o for o in a.option_strings if o != name], required=a.required, default=a.default)
    return out


# --- the snapshot files ------------------------------------------------------------------------------------------------------


def dump(value: Any, indent: str = "") -> str:
    """JSON with an object on one line as long as it fits, so that a diff shows one port or argument per line."""
    flat = json.dumps(value, ensure_ascii=False)
    if isinstance(value, list) and value and isinstance(value[0], dict) and len(indent) + len(flat) > 150:
        return "[\n" + ",\n".join(f"{indent}  {json.dumps(v, ensure_ascii=False)}" for v in value) + f"\n{indent}]"
    if not isinstance(value, dict) or not value:
        return flat
    leaf = "type" in value or "def" in value or not any(isinstance(v, dict) and v for v in value.values())
    if indent and leaf and len(indent) + len(flat) <= 150:
        return flat
    inner = indent + "  "
    lines = [f"{inner}{json.dumps(k, ensure_ascii=False)}: {dump(v, inner)}" for k, v in value.items()]
    return "{\n" + ",\n".join(lines) + f"\n{indent}}}"


def files(surface: Json) -> dict[str, Json]:
    """Snapshot file name -> content; the nodes have a file for each pack."""
    out = {f"{name}.json": content for name, content in surface.items() if name != "nodes"}
    return out | {f"nodes/{name}.json": content for name, content in surface.get("nodes", {}).items()}


def from_files(found: dict[str, Json]) -> Json:
    out = {Path(name).stem: content for name, content in found.items() if not name.startswith("nodes/")}
    return out | {"nodes": {name[len("nodes/"):-len(".json")]: content for name, content in found.items() if name.startswith("nodes/")}}


def frozen(folder: Path | None = None) -> Json:
    folder = folder or SNAPSHOTS
    paths = [*folder.glob("*.json"), *folder.glob("nodes/*.json")]
    return from_files({p.relative_to(folder).as_posix(): json.loads(p.read_text(encoding="utf-8")) for p in sorted(paths)})


def write(surface: Json, folder: Path | None = None) -> None:
    for name, content in files(surface).items():
        path = (folder or SNAPSHOTS) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(dump(content) + "\n", encoding="utf-8", newline="\n")


def compare(old: Json, new: Json) -> tuple[list[rules.Break], list[str]]:
    """What the parts of `new` break of `old`, and what they have that `old` lacks."""
    broken = [b for part in new for b in rules.RULES[part](old.get(part, {}), new[part])]
    extra = [f"{part} {line}" for part in new for line in (rules.changed if part in rules.LOOSE else rules.added)(old.get(part, {}), new[part])]
    return broken, extra


def report(broken: list[rules.Break]) -> None:
    for b in broken:
        print(f"BROKEN {b}\n")
        if os.environ.get("GITHUB_ACTIONS"):
            print(f"::error title=0.1.x promise::{b.where}: {b.what}. Breaks {b.who}. Instead: {b.how}")
    if broken:
        print(f"{len(broken)} change(s) break what 0.1.x promises (docs/contracts/README.md, Compatibility in 0.1.x).\n"
              "What to do is said above each; docs/building.md, 'When the freeze check fails', has the whole story.")


# --- the last release --------------------------------------------------------------------------------------------------------


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, encoding="utf-8").stdout


def last_release() -> str | None:
    """The newest tag v0.1.N before this commit's own; a CI checkout has no tags, so the remote is asked."""
    tags = re.findall(r"refs/tags/(v0\.1\.\d+)$", git("ls-remote", "--tags", "origin", "v0.1.*"), re.M)
    here = git("tag", "--points-at", "HEAD").split()
    tags = sorted((t for t in tags if t not in here), key=lambda t: int(t.rpartition(".")[2]))
    if not tags:
        return None
    if not git("tag", "-l", tags[-1]):
        shallow = ["--depth=1"] if git("rev-parse", "--is-shallow-repository").strip() == "true" else []
        git("fetch", *shallow, "--no-tags", "origin", f"refs/tags/{tags[-1]}:refs/tags/{tags[-1]}")
    return tags[-1]


def frozen_at(tag: str) -> Json:
    folder = SNAPSHOTS.relative_to(ROOT).as_posix()
    names = [n for n in git("ls-tree", "-r", "--name-only", tag, f"{folder}/").splitlines() if n.endswith(".json")]
    return from_files({n[len(folder) + 1 :]: json.loads(git("show", f"{tag}:{n}")) for n in names})


def released() -> int:
    tag = last_release()
    if tag is None:
        print("no 0.1.x release yet: nothing is frozen")
        return 0
    old, new = frozen_at(tag), frozen()
    broken, _ = compare(old, {part: new.get(part, {}) for part in old})
    report(broken)
    print(f"the snapshots {'lack or change something of' if broken else 'hold everything of'} {tag}")
    return 1 if broken else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["check", "update", "released"])
    parser.add_argument("part", nargs="?", choices=["app", "sdk"])
    parser.add_argument("--surface", help="the output of the surface example, instead of running it")
    parser.add_argument("--complete", action="store_true")
    args = parser.parse_args(argv)
    if args.what == "released":
        return released()
    now: Json = {}
    if args.part != "sdk":
        now |= app_surface(args.surface)
    if args.part != "app":
        now |= sdk_surface()
    old = frozen()
    broken, extra = compare(old, now)
    report(broken)
    if broken:
        return 1
    if args.what == "update":
        write({part: now[part] if part in rules.LOOSE else rules.merged(old.get(part, {}), now[part]) for part in now})
        print(f"{len(extra)} addition(s) or change(s) written to {SNAPSHOTS.relative_to(ROOT).as_posix()}" if extra else "nothing is new")
        return 0
    for line in extra:
        print(f"new: {line}")
    if extra:
        print(f"{len(extra)} addition(s) or change(s) are not in the snapshots yet. Once they are final, run {REFRESH} and commit the snapshots: from then on 0.1.x keeps them, "
              "but for what is provisional.")
        if os.environ.get("GITHUB_ACTIONS"):
            print(f"::{'error' if args.complete else 'notice'} title=New in 0.1.x::{len(extra)} addition(s) are not in the snapshots: run {REFRESH}")
    else:
        print(f"nothing that 0.1.x promises changed ({', '.join(now)})")
    return 1 if extra and args.complete else 0


if __name__ == "__main__":
    raise SystemExit(main())
