"""What a saved image can say about its run: the facts SaveImage reads out of the resolved graph and the run
manifest the host hands to an output node (seed, model, LoRAs, prompts, sampler settings), the filename tokens built
from them, and the A1111-style `parameters` text. Everything is best effort: a graph this module cannot follow gives
empty fields, never an error."""

from __future__ import annotations

import json
import re
from collections import deque
from datetime import datetime
from typing import Any

import graft as g

COUNTER = "\x01"  # stands for %counter% between expansion and numbering
_TOKEN = re.compile(r"%([A-Za-z]+)(?::([^%]*))?%")
_DATE_PARTS = re.compile(r"yyyy|yy|MM|dd|HH|mm|ss")
_STRFTIME = {"yyyy": "%Y", "yy": "%y", "MM": "%m", "dd": "%d", "HH": "%H", "mm": "%M", "ss": "%S"}
_SEP = re.compile(r"[\\/]+")
_NOT_BASE = {"lora", "vae", "clip", "text_encoder", "controlnet", "upscale", "detector", "sam", "lut", "embedding"}
_CFG_FROM_0 = {"LoadZImageModel", "LoadKrea2Model"}
_SAMPLER_NAMES = {
    "euler": "Euler", "euler_ancestral": "Euler a", "heun": "Heun", "dpm_2": "DPM2", "dpm_2_ancestral": "DPM2 a",
    "lms": "LMS", "dpm_fast": "DPM fast", "dpm_adaptive": "DPM adaptive", "dpmpp_2s_ancestral": "DPM++ 2S a",
    "dpmpp_sde": "DPM++ SDE", "dpmpp_2m": "DPM++ 2M", "dpmpp_2m_sde": "DPM++ 2M SDE", "dpmpp_3m_sde": "DPM++ 3M SDE",
    "ddim": "DDIM", "uni_pc": "UniPC", "lcm": "LCM",
}
_SCHEDULE_NAMES = {"karras": "Karras", "exponential": "Exponential", "sgm_uniform": "SGM Uniform", "simple": "Simple",
                   "normal": "Normal", "beta": "Beta", "ddim_uniform": "DDIM", "uniform": "Uniform"}


def _loads(text: str | None) -> dict:
    try:
        value = json.loads(text) if text else {}
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def _kind(node: dict) -> str:
    return str(node.get("type", "")).rsplit("/", 1)[-1]


def _ref(value: Any) -> dict | None:
    """A model reference value (name, kind) or None."""
    return value if isinstance(value, dict) and "name" in value and "kind" in value else None


class RunInfo:
    """Read access to one run: the resolved graph, the manifest and the SaveImage node being executed."""

    def __init__(self, graph_json: str | None, manifest_json: str | None, filename_prefix: str | None = None, fmt: str | None = None) -> None:
        graph, manifest = _loads(graph_json), _loads(manifest_json)
        self.nodes: dict[str, dict] = graph.get("nodes") if isinstance(graph.get("nodes"), dict) else {}
        self.seeds: dict[str, int] = manifest.get("seeds") if isinstance(manifest.get("seeds"), dict) else {}
        self.models: list[dict] = [m for m in manifest.get("models") or [] if isinstance(m, dict)]
        self.app_version: str = str((manifest.get("app") or {}).get("version") or "")
        self.save_id = self._find_save(filename_prefix, fmt)
        self._sampler: str | None = None
        self._sampler_done = False

    # -- the graph --

    def _find_save(self, prefix: str | None, fmt: str | None) -> str | None:
        saves = [n for n, node in self.nodes.items() if _kind(node) == "SaveImage"]
        for n in saves:  # the sink gives no node id: match what it does give
            ins = self.nodes[n].get("inputs") or {}
            if (ins.get("filename_prefix") or {}).get("value") == prefix and (ins.get("format") or {}).get("value", "png") == fmt:
                return n
        return saves[0] if saves else None

    def value(self, nid: str, name: str, depth: int = 0) -> Any:
        """The literal an input holds or the value that arrives through its link; None when it cannot be known."""
        node = self.nodes.get(nid)
        spec = ((node or {}).get("inputs") or {}).get(name)
        if not isinstance(spec, dict) or depth > 24:
            return None
        if "value" in spec:
            v = spec["value"]
            if isinstance(v, dict) and "mode" in v and "value" in v:  # a seed widget
                return self.seeds.get(nid, v["value"]) if name == "seed" else v["value"]
            return v
        src = spec.get("from")
        if isinstance(src, str) and ":" in src:
            sid, port = src.split(":", 1)
            return self.output(sid, port, depth + 1)
        return None

    def output(self, nid: str, port: str, depth: int = 0) -> Any:
        node = self.nodes.get(nid)
        if node is None:
            return None
        if port == "seed" and nid in self.seeds:
            return self.seeds[nid]
        if _kind(node) == "StringTemplate":
            template = self.value(nid, "template", depth)
            if not isinstance(template, str):
                return None
            vals = {k.split(".", 1)[1]: self.value(nid, k, depth) for k in (node.get("inputs") or {}) if k.startswith("values.")}
            if any(v is None for v in vals.values()):
                return None
            return re.sub(r"\{(\w+)\}", lambda m: str(vals.get(m.group(1), m.group(0))), template)
        return self.value(nid, port, depth) if port in (node.get("inputs") or {}) else None

    def _upstream(self, start: str):
        """Node ids from `start` outwards through every link, nearest first."""
        seen, queue = {start}, deque([start])
        while queue:
            nid = queue.popleft()
            yield nid
            for spec in ((self.nodes.get(nid) or {}).get("inputs") or {}).values():
                src = spec.get("from") if isinstance(spec, dict) else None
                if isinstance(src, str):
                    sid = src.split(":", 1)[0]
                    if sid in self.nodes and sid not in seen:
                        seen.add(sid)
                        queue.append(sid)

    @property
    def sampler(self) -> str | None:
        """The sampler node nearest the SaveImage node (the last pass of a hires or detail chain)."""
        if not self._sampler_done:
            self._sampler_done = True
            if self.save_id:
                for nid in self._upstream(self.save_id):
                    ins = self.nodes[nid].get("inputs") or {}
                    if _kind(self.nodes[nid]).startswith("Sampler") or {"steps", "cfg", "sampler"} <= set(ins):
                        self._sampler = nid
                        break
        return self._sampler

    # -- facts --

    def seed(self) -> int | None:
        s = self.value(self.sampler, "seed") if self.sampler else None
        return int(s) if isinstance(s, (int, float)) and not isinstance(s, bool) else None

    def model_chain(self) -> tuple[dict | None, list[tuple[dict, float | None]]]:
        """The base model reference and the LoRAs (reference, strength) on the sampler's model path."""
        base, loras = None, []
        for nid in self._model_path():
            for spec in (self.nodes[nid].get("inputs") or {}).values():
                ref = _ref(spec.get("value")) if isinstance(spec, dict) else None
                if ref is None:
                    continue
                if ref["kind"] == "lora":
                    strength = self.value(nid, "strength_model")
                    loras.append((ref, float(strength) if isinstance(strength, (int, float)) else None))
                elif ref["kind"] not in _NOT_BASE and base is None:
                    base = ref
        return base, loras

    def cfg(self) -> float | None:
        """The sampler's CFG as other programs count it, 1 being one pass: the first major of two loaders counts from 0."""
        value = self.value(self.sampler, "cfg") if self.sampler else None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        older = any(str(self.nodes[n].get("type") or "").startswith("graft.core@1.") and _kind(self.nodes[n]) in _CFG_FROM_0
                    for n in self._model_path())
        return value + 1 if older else value

    def _model_path(self):
        """The sampler and the nodes its model comes through."""
        nid, seen = self.sampler, set()
        while nid and nid not in seen and nid in self.nodes:
            seen.add(nid)
            yield nid
            link = ((self.nodes[nid].get("inputs") or {}).get("model") or {})
            src = link.get("from") if isinstance(link, dict) else None
            nid = src.split(":", 1)[0] if isinstance(src, str) else None

    def prompt(self, port: str) -> str:
        spec = ((self.nodes.get(self.sampler or "") or {}).get("inputs") or {}).get(port)
        src = spec.get("from") if isinstance(spec, dict) else None
        seen, nid = set(), src.split(":", 1)[0] if isinstance(src, str) else None
        while nid and nid not in seen and nid in self.nodes:
            seen.add(nid)
            ins = self.nodes[nid].get("inputs") or {}
            if "text" in ins:
                text = self.value(nid, "text")
                return text if isinstance(text, str) else ""
            nxt = next((s["from"] for k, s in ins.items() if isinstance(s, dict) and "from" in s and k.startswith("conditioning")), None)
            nid = nxt.split(":", 1)[0] if isinstance(nxt, str) else None
        return ""

    def autov2(self, name: str) -> str | None:
        """First 10 hex digits of the model's SHA-256 (the AutoV2 hash), from the manifest."""
        for m in self.models:
            if m.get("name") == name and m.get("sha256"):
                return str(m["sha256"]).split(":")[-1][:10].lower()
        return None

    def node_input(self, title: str, name: str) -> Any:
        for nid, node in self.nodes.items():
            if node.get("title") == title or nid == title:
                if name not in (node.get("inputs") or {}):
                    raise g.UserError(f"filename token %node:{title}.{name}%: node {title!r} has no input {name!r}")
                return self.value(nid, name)
        raise g.UserError(f"filename token %node:{title}.{name}%: no node is titled {title!r}")

    # -- outputs --

    def parameters(self, width: int, height: int) -> str:
        """The A1111 `parameters` text: prompt, negative prompt, then the settings line."""
        s = self.sampler
        base, loras = self.model_chain()
        fields = []

        def add(key: str, value: Any) -> None:
            if value not in (None, ""):
                fields.append(f"{key}: {value}")

        if s:
            add("Steps", self.value(s, "steps"))
            sampler = self.value(s, "sampler")
            add("Sampler", _SAMPLER_NAMES.get(sampler, sampler) if isinstance(sampler, str) else None)
            schedule = self.value(s, "scheduler")
            add("Schedule type", _SCHEDULE_NAMES.get(schedule, schedule) if isinstance(schedule, str) else None)
            cfg = self.cfg()
            add("CFG scale", None if cfg is None else f"{cfg:g}")
            add("Seed", self.seed())
        fields.append(f"Size: {width}x{height}")
        if base:
            add("Model hash", self.autov2(base["name"]))
            add("Model", _stem(base["name"]))
        denoise = self.value(s, "denoise") if s else None
        if isinstance(denoise, (int, float)) and 0 < denoise < 1:
            add("Denoising strength", f"{denoise:g}")
        hashes = [f"{_stem(r['name'])}: {self.autov2(r['name'])}" for r, _ in loras if self.autov2(r["name"])]
        if hashes:
            fields.append('Lora hashes: "' + ", ".join(hashes) + '"')
        add("Version", f"Graft {self.app_version}" if self.app_version else "Graft")
        lines = [self.prompt("positive").strip()]
        negative = self.prompt("negative").strip()
        if negative:
            lines.append(f"Negative prompt: {negative}")
        lines.append(", ".join(fields))
        return "\n".join(lines)

    def tokens(self, prefix: str, width: int, height: int, now: datetime) -> str:
        """`prefix` with every %token% replaced by a name-safe value; %counter% becomes COUNTER."""
        base, loras = self.model_chain()

        def one(m: re.Match) -> str:
            name, arg = m.group(1).lower(), m.group(2)
            if name == "date":
                return _clean(_strftime(now, arg or "yyyy-MM-dd"))
            if name == "time":
                return _clean(_strftime(now, arg or "HHmmss"))
            if name == "seed":
                return _clean(self.seed())
            if name == "model":
                return _clean(_stem(base["name"]) if base else None)
            if name == "lora":
                return _clean("+".join(_stem(r["name"]) for r, _ in loras)[:80] if loras else None)
            if name == "width":
                return str(width)
            if name == "height":
                return str(height)
            if name == "counter":
                return COUNTER
            if name == "node" and arg and "." in arg:
                title, _, field = arg.rpartition(".")
                return _clean(_plain(self.node_input(title, field)))
            return m.group(0)  # not a token: stays text (and is made name-safe later)

        return _TOKEN.sub(one, prefix)


def _strftime(now: datetime, pattern: str) -> str:
    return now.strftime(_DATE_PARTS.sub(lambda m: _STRFTIME[m.group(0)], pattern))


def _stem(name: str) -> str:
    return re.sub(r"\.[A-Za-z0-9]+$", "", _SEP.split(name)[-1])


def _plain(value: Any) -> Any:
    ref = _ref(value)
    return _stem(ref["name"]) if ref else value


def _clean(value: Any) -> str:
    """A token value as one safe file-name piece: no separators, no characters Windows refuses."""
    text = "none" if value in (None, "") else (f"{value:g}" if isinstance(value, float) else str(value))
    return re.sub(r"[^A-Za-z0-9._ +-]+", "_", text).strip(" .")[:64] or "none"
