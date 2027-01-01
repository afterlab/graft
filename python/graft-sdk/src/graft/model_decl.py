"""Models a plugin declares for download: `[[tool.graft.models]]` in pyproject.toml, written to the
manifest's `models` (contract: docs/contracts/plugin-manifest.md §2). Graft downloads them for the user
after consent (size, source and licence shown), resumably and hash-checked, into its model folder.

    [[tool.graft.models]]
    id = "tiny-encoder"                      # unique in the plugin
    title = "Tiny sentence encoder"
    kind = "sentence_encoder"                # the ModelDir<kind> / ModelFile<kind> ports that take it
    arch = "bert"                            # optional
    also = ["vae"]                           # optional: other kinds the same file is (a checkpoint with its VAE)
    needs = ["tiny-vocoder"]                 # optional: models of this plugin it does not run without (fetched with it)
    folder = true                            # a Hugging Face / diffusers-style folder (ModelDir)
    required = true                          # needed by the nodes (false: recommended)
    gated = false                            # the source wants accepted terms and a token
    license = { name = "apache-2.0", url = "https://...", note = "" }   # `graft.licences` has a sentence for the usual ones;
                                             # for another one: plain = "Non-commercial use only", terms = "non_commercial"
    huggingface = { repo = "owner/name", revision = "<commit sha>", patterns = ["*.json", "*.safetensors", "vocab.txt"] }
    files = [{ path = "config.json", size = 612, sha256 = "..." }, ...]

A single file may sit in a folder of its repo (`path = "split_files/vae/ae.safetensors"`): it is fetched from there and
installed by its file name. Graft refuses a declaration with a problem (it would never be offered), so every one of its
rules is an error here.

Plain URLs instead of `huggingface`: give each file a `url`. `python -m graft resolve-models <plugin>`
lists a Hugging Face repo's files matching the patterns with their sizes and sha256 (TOML to paste).
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path
from typing import Any

from graft import licences

KEYS = {"id", "title", "description", "kind", "arch", "also", "needs", "folder", "required", "gated", "license", "huggingface", "files"}
_ID = re.compile(r"^[a-z0-9][a-z0-9._-]{0,95}$")
_SHA = re.compile(r"^[0-9a-f]{64}$")
_REPO = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
_NAME = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z0-9_]+)*$")


class DeclError(Exception):
    pass


def glob_match(pattern: str, text: str) -> bool:
    """`*` within one path part, `**` across parts, `?` one character (the same rule as Graft's)."""
    rx = ""
    i = 0
    while i < len(pattern):
        c = pattern[i]
        if pattern.startswith("**/", i):
            rx += "(?:.*/)?"
            i += 3
            continue
        if pattern.startswith("**", i):
            rx += ".*"
            i += 2
            continue
        rx += {"*": "[^/]*", "?": "[^/]"}.get(c, re.escape(c))
        i += 1
    return re.fullmatch(rx, text) is not None


def _portable(path: str) -> bool:
    parts = path.split("/")
    return bool(path) and not path.startswith("/") and "\\" not in path and ":" not in parts[0] and all(p and p not in (".", "..") and not p.startswith(".") for p in parts)


def _license(at: str, lic: dict[str, Any]) -> dict[str, Any]:
    """The licence with its plain sentence and class: of the table, else the author's own (also when a later table knows the licence, its
    sentence is taken, so one licence reads the same everywhere). A sentence that says more than "free to use" is the note of the consent question too, when the author wrote none."""
    out = {k: v for k, v in lic.items() if k in ("name", "url", "note") and v}
    known = licences.plain(lic["name"])
    own = (lic.get("terms"), lic.get("plain"))
    if own != (None, None):
        if own[0] not in licences.TERMS or not isinstance(own[1], str) or not own[1].strip():
            raise DeclError(f"{at}: a licence with its own words has plain = \"...\" and terms = one of {', '.join(licences.TERMS)}")
        known = known or own
    if known is None:
        return out
    terms, plain = known
    if terms != "free":
        out.setdefault("note", plain)
    return {**out, "plain": plain, "terms": terms}


def models(tool: dict[str, Any], where: str) -> list[dict[str, Any]]:
    """The manifest's `models` from `[[tool.graft.models]]`, checked."""
    decls = tool.get("models", [])
    if not isinstance(decls, list):
        raise DeclError(f"{where}: [[tool.graft.models]] must be an array of tables")
    out, seen, installs = [], set(), {}
    for i, m in enumerate(decls):
        at = f"{where}: [[tool.graft.models]] entry {i}"
        if not isinstance(m, dict):
            raise DeclError(f"{at} must be a table")
        unknown = set(m) - KEYS
        if unknown:
            raise DeclError(f"{at} has unknown keys {', '.join(sorted(unknown))}")
        mid = m.get("id")
        if not isinstance(mid, str) or not _ID.match(mid) or mid in seen:
            raise DeclError(f"{at}: id must be unique, lower-case letters, digits, '.', '_' or '-'")
        seen.add(mid)
        if not isinstance(m.get("kind"), str) or not _NAME.match(m["kind"]):
            raise DeclError(f"{at}: kind must be lower-case parts joined by dots (acme_depth, acme_depth.text)")
        if m.get("arch") and (not isinstance(m["arch"], str) or not _NAME.match(m["arch"])):
            raise DeclError(f"{at}: arch must be a lower-case architecture id")
        for key in ("also", "needs"):
            if not isinstance(m.get(key, []), list) or not all(isinstance(v, str) and v for v in m.get(key, [])):
                raise DeclError(f"{at}: {key} must be a list of names")
        if not all(_NAME.match(kind) for kind in m.get("also", [])):
            raise DeclError(f"{at}: also lists kinds, lower-case parts joined by dots")
        folder = bool(m.get("folder", False))
        files = m.get("files")
        if not isinstance(files, list) or not files:
            raise DeclError(f"{at}: files = [{{ path, size, sha256 }}, ...] is required (python -m graft resolve-models lists them)")
        if not folder and len(files) != 1:
            raise DeclError(f"{at}: a single-file model has exactly one file (set folder = true)")
        hf = m.get("huggingface")
        norm_files = []
        for f in files:
            if not isinstance(f, dict) or not isinstance(f.get("path"), str) or not _portable(f["path"]):
                path = f.get("path") if isinstance(f, dict) else f
                raise DeclError(f"{at}: file path {path!r} must be relative, with '/' separators and no '..' or hidden parts")
            if any(f["path"].lower() == other["path"].lower() for other in norm_files):
                raise DeclError(f"{at}: file {f['path']} is listed twice")
            if not isinstance(f.get("size"), int) or f["size"] < 0:
                raise DeclError(f"{at}: {f['path']}: size must be the byte count")
            if not isinstance(f.get("sha256"), str) or not _SHA.match(f["sha256"]):
                raise DeclError(f"{at}: {f['path']}: sha256 must be 64 lower-case hex digits")
            url = f.get("url")
            if url is None and hf is None:
                raise DeclError(f"{at}: {f['path']} has no url and the model no huggingface source")
            if url is not None and not str(url).startswith("https://"):
                raise DeclError(f"{at}: {f['path']}: the url must be https")
            norm_files.append({"path": f["path"], "size": f["size"], "sha256": f["sha256"], **({"url": url} if url else {})})
        if hf is not None:
            if not isinstance(hf, dict) or not isinstance(hf.get("repo"), str) or not _REPO.match(hf["repo"]) or not isinstance(hf.get("revision"), str) or not hf["revision"]:
                raise DeclError(f"{at}: huggingface = {{ repo = \"owner/name\", revision = \"<commit>\", patterns = [...] }}")
            if re.search(r"[/\\ ]", hf["revision"]) and not hf["revision"].startswith("refs/"):
                raise DeclError(f"{at}: revision {hf['revision']!r} is not a commit, tag or branch")
            patterns = hf.get("patterns", [])
            for f in norm_files:
                if patterns and not any(glob_match(p, f["path"]) for p in patterns):
                    raise DeclError(f"{at}: {f['path']} matches none of the patterns")
            source = {"type": "hugging_face", "repo": hf["repo"], "revision": hf["revision"], **({"patterns": patterns} if patterns else {})}
        else:
            source = {"type": "url"}
        install = (m["kind"], (mid if folder else norm_files[0]["path"].rsplit("/", 1)[-1]).lower())
        if install in installs:
            raise DeclError(f"{at}: it would be installed over {installs[install]} (the same kind and file name)")
        installs[install] = mid
        lic = m.get("license")
        if lic is not None and (not isinstance(lic, dict) or not isinstance(lic.get("name"), str)):
            raise DeclError(f"{at}: license = {{ name = ..., url = ..., note = ... }}")
        lic = _license(at, lic) if lic is not None else None
        entry = {"id": mid, "title": m.get("title", mid), "kind": m["kind"], "source": source, "files": norm_files}
        for key in ("description", "arch", "also", "needs"):
            if m.get(key):
                entry[key] = m[key]
        for key in ("folder", "required", "gated"):
            if m.get(key):
                entry[key] = True
        if lic is not None:
            entry["license"] = lic
        out.append(entry)
    for entry in out:
        for other in entry.get("needs", []):
            if other not in seen or other == entry["id"]:
                raise DeclError(f"{where}: model {entry['id']} needs {other!r}, which is no other model of this plugin")
    return out


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "graft-sdk"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def resolve(plugin_dir: Path) -> str:
    """TOML `files = [...]` for every `[[tool.graft.models]]` with a Hugging Face source: the repo files
    matching its patterns at its revision, with size and sha256 (LFS files from the API, small files by
    downloading them). The revision is pinned to its commit."""
    import tomllib

    tool = tomllib.loads((plugin_dir / "pyproject.toml").read_text(encoding="utf-8")).get("tool", {}).get("graft", {})
    out = []
    for m in tool.get("models", []):
        hf = m.get("huggingface")
        if not hf:
            continue
        repo, rev, patterns = hf["repo"], hf["revision"], hf.get("patterns", ["*"])
        commit = json.loads(_get(f"https://huggingface.co/api/models/{repo}/revision/{rev}")).get("sha", rev)
        tree = json.loads(_get(f"https://huggingface.co/api/models/{repo}/tree/{commit}?recursive=true"))
        lines = [f"# {m.get('id')}: {repo}@{commit}", f'huggingface = {{ repo = "{repo}", revision = "{commit}", patterns = {json.dumps(patterns)} }}', "files = ["]
        for e in tree:
            if e.get("type") != "file" or not any(glob_match(p, e["path"]) for p in patterns):
                continue
            lfs = e.get("lfs")
            if lfs:
                sha, size = lfs["oid"], lfs["size"]
            else:
                data = _get(f"https://huggingface.co/{repo}/resolve/{commit}/{e['path']}")
                sha, size = hashlib.sha256(data).hexdigest(), len(data)
            lines.append(f'    {{ path = "{e["path"]}", size = {size}, sha256 = "{sha}" }},')
        lines.append("]")
        out.append("\n".join(lines))
    if not out:
        print("no [[tool.graft.models]] entry has a huggingface source", file=sys.stderr)
    return "\n\n".join(out) + "\n"
