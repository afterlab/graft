"""Sparse files from captured headers, and the registry scan over them (docs/porting-a-model.md, "Checks").

A captured header is the JSON header of a safetensors file (`<name>.safetensors.header.json`: the bytes after the
8-byte length, `__metadata__` included). `sparse_file` writes a file with that header whose data is a hole of the
declared size (nothing is downloaded or allocated); `scan` runs the registry's `scan` example over a folder of such
files (header reads only, no hashing) and returns what it detected per file.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Detected:
    name: str
    kind: str
    arch: str
    subtype: str
    dtype: str
    rule: str
    unsupported: str | None = None


def sparse_file(header_json: Path, out: Path) -> Path:
    """A safetensors file at `out` with the captured header and a hole for the data."""
    header = json.loads(Path(header_json).read_text(encoding="utf-8"))
    body = json.dumps(header, separators=(",", ":")).encode()
    body += b" " * (-len(body) % 8)
    size = max((v["data_offsets"][1] for k, v in header.items() if k != "__metadata__"), default=0)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        f.write(struct.pack("<Q", len(body)))
        f.write(body)
        f.truncate(8 + len(body) + size)
    return out


def scan_bin() -> Path:
    """The integration `scan` example: `GRAFT_SCAN_BIN`, else `$CARGO_TARGET_DIR/debug/examples/scan`."""
    env = os.environ.get("GRAFT_SCAN_BIN")
    if env:
        return Path(env)
    target = Path(os.environ.get("CARGO_TARGET_DIR", "target"))
    path = target / "debug" / "examples" / "scan"
    if not path.exists():
        raise FileNotFoundError(f"no scan binary at {path}: cargo build -p graft-registry --example scan, or set GRAFT_SCAN_BIN")
    return path


_ENTRY = re.compile(r"^(\S.*?)  \[")
_FIELDS = re.compile(r"(\w+)=(\S*)")


def scan(root: Path, *, layout: str = "flat", plugins: list[Path] | None = None) -> dict[str, Detected]:
    """Run the scan over `root` (`flat` or `comfy` folder layout) with a throwaway index; name -> detection. `plugins` are
    plugin folders whose `graft-plugin.json` model rules are applied after the built-in ones (`scan --plugins`)."""
    index = Path(tempfile.mkdtemp(prefix="graft-scan-")) / "index.json"
    spec = f"{root}:flat" if layout == "flat" else str(root)
    cmd = [str(scan_bin()), "--root", spec, "--no-hash", "--index", str(index)]
    if plugins:
        cmd += ["--plugins", *map(str, plugins)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    shutil.rmtree(index.parent, ignore_errors=True)
    if proc.returncode != 0:
        raise RuntimeError(f"scan failed ({proc.returncode}): {proc.stderr[-2000:]}")
    out: dict[str, Detected] = {}
    current: dict | None = None
    for line in proc.stdout.splitlines():
        if line.startswith("summary by kind"):
            break
        m = _ENTRY.match(line)
        if m and not line.startswith(" "):
            current = {"name": m[1]}
            continue
        if current is None:
            continue
        s = line.strip()
        if s.startswith("kind="):
            f = dict(_FIELDS.findall(s))
            current.update(kind=f.get("kind", "-"), arch=f.get("arch", "-"), subtype=f.get("subtype", "-"), dtype=f.get("dtype", "-"))
        elif s.startswith("rule: "):
            current["rule"] = s[6:]
            out[current["name"]] = Detected(**{k: current.get(k, "-") for k in ("name", "kind", "arch", "subtype", "dtype", "rule")})
        elif s.startswith("UNSUPPORTED: ") and current["name"] in out:
            out[current["name"]].unsupported = s[len("UNSUPPORTED: "):]
    return out


def scan_headers(headers: list[Path], workdir: Path | None = None, plugins: list[Path] | None = None) -> dict[str, Detected]:
    """Sparse files for every captured header, scanned together (file name = header name without .header.json)."""
    workdir = workdir or Path(tempfile.mkdtemp(prefix="graft-sparse-"))
    for h in headers:
        sparse_file(h, workdir / h.name.removesuffix(".header.json"))
    try:
        return scan(workdir, plugins=plugins)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
