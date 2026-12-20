"""Plugin import by path. The host sends each plugin's root and the hashes it knows; the worker imports the
plugin's modules from `<root>/src`, re-derives the declarations and refuses a plugin whose interface differs: the
node ids, versions, entries, port names and types a run depends on. Any other difference (a text, a default) only
gives a warning that the manifest is stale: rebuild it with `python -m graft build-manifest`.

Each plugin loads on its own. One that fails is left out, with those that need it, and the others are served."""

from __future__ import annotations

import importlib
import traceback
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import graft
from graft import declarations, manifest

from graft_worker import _protocol as p
from graft_worker import errors, preview
from graft_worker.rollback import Registrations


class PluginRefused(Exception):
    def __init__(self, kind: str, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        self.info = p.ErrorInfo(kind=kind, message=message, detail=None, hint=hint)


@dataclass
class NodeEntry:
    node_type: str
    spec: dict[str, Any]
    fn: Callable[..., dict[str, Any]]
    plugin: str

    @property
    def entry(self) -> str:
        return self.spec["implementations"][0]["entry"]


def node_type_id(plugin: str, spec: dict[str, Any]) -> str:
    """Full id `<plugin>@<major>.<minor>/<id>` (contracts/plugin-manifest.md)."""
    return f"{plugin}@{spec['version']}/{spec['id']}"


def _requires(load: p.PluginLoad) -> list[str]:
    try:
        return list(manifest.read_tool_table(Path(load.root))[1].get("requires", {}))
    except (manifest.ManifestError, OSError, ValueError):
        return []  # loading it says what is wrong


def _in_order(needs: dict[str, list[str]]) -> list[str]:
    """Every plugin after those it needs; Graft's own packs first, so that a name two plugins register stays Graft's; else as the host sent them."""
    out: dict[str, None] = {}
    entered: set[str] = set()

    def add(name: str) -> None:
        if name in needs and name not in entered:
            entered.add(name)
            for other in needs[name]:
                add(other)
            out[name] = None

    for name in sorted(needs, key=lambda name: not name.startswith("graft.")):
        add(name)
    return list(out)


def _failure(name: str, exc: BaseException) -> p.ErrorInfo:
    """Why a plugin is left out; the message names it."""
    if isinstance(exc, PluginRefused):
        if exc.__cause__ is not None:
            exc.info.detail = "".join(traceback.format_exception(exc.__cause__))[-errors.DETAIL_LIMIT:]
        return exc.info
    info = errors.error_info(exc)
    info.message = f"plugin {name}: {info.message}"[:300]
    return info


class PluginSet:
    """The nodes this worker serves, by implementation entry."""

    def __init__(self) -> None:
        self.by_entry: dict[str, NodeEntry] = {}
        self.warnings: list[str] = []
        self.failed: dict[str, p.ErrorInfo] = {}  # plugin -> why it is left out
        self._roots: dict[str, Path] = {}  # the plugins that loaded

    def load_all(self, loads: Iterable[p.PluginLoad], note: Callable[[str], None]) -> None:
        """Load every plugin that loads; the others go to `failed` and leave nothing behind."""
        by_name = {load.name: load for load in loads}
        needs = {name: _requires(load) for name, load in by_name.items()}
        registrations = Registrations(load.root for load in by_name.values())
        for name in _in_order(needs):
            note(f"importing plugin {name}")
            before = registrations.snapshot()
            try:
                if missing := [other for other in needs[name] if other in self.failed]:
                    raise PluginRefused("dependency", f"plugin {name} needs {missing[0]}, which could not be loaded")
                self.load(by_name[name])
            except (Exception, SystemExit) as e:  # noqa: BLE001 - whatever its code does, the other plugins are served
                registrations.restore(before)
                self.failed[name] = _failure(name, e)
                note(f"plugin {name} is left out: {self.failed[name].message}")

    def init_error(self) -> p.ErrorInfo | None:
        """What to answer when there were plugins and none of them loaded."""
        if self.by_entry or not self.failed:
            return None
        first, *others = self.failed.values()
        detail = "\n".join([*(e.message for e in others), *([first.detail] if first.detail else [])])
        return p.ErrorInfo(kind=first.kind, message=first.message, detail=detail or None, hint=first.hint)

    def node_types(self) -> list[str]:
        return sorted(n.node_type for n in self.by_entry.values())

    def function(self, plugin: str, entry: str) -> Callable[..., Any]:
        """The function `module:function` of a plugin that loaded, from the plugin's own `src`."""
        module, _, name = entry.partition(":")
        package = module.partition(".")[0]
        root = self._roots.get(plugin)
        if root is None or not package or not any((root / "src" / at).exists() for at in (package, f"{package}.py")):
            raise graft.Unsupported(f"this worker has no {entry} in {plugin}")
        fn = getattr(importlib.import_module(module), name, None)
        if not callable(fn):
            raise graft.Unsupported(f"{plugin} has no function {entry}")
        return fn

    def load(self, load: p.PluginLoad) -> None:
        root = Path(load.root)
        try:
            built = manifest.collect(root)
        except manifest.ManifestError as e:
            raise PluginRefused("internal", f"plugin {load.name}: {e}") from e
        except ImportError as e:
            raise PluginRefused("dependency", f"plugin {load.name} cannot be imported: {e}",
                                "The plugin's environment lacks a package it imports.") from e
        if built["name"] != load.name:
            raise PluginRefused("internal", f"plugin at {root.name} declares itself {built['name']}, the host expected {load.name}")
        stale = built["manifest_hash"] != load.manifest_hash
        if manifest.interface_hash(built["nodes"]) != load.interface_hash if load.interface_hash else stale:
            raise PluginRefused(
                "dependency",
                f"plugin {load.name}: its declarations changed since the manifest was built "
                f"(host {load.manifest_hash[:12]}, plugin {built['manifest_hash'][:12]})",
                "Rebuild the manifest: python -m graft build-manifest <plugin dir>.",
            )
        if taken := preview.load_matrices(root):
            self.warnings.append(f"plugin {load.name}: its latent previews for {', '.join(taken)} are not used, another plugin that loaded first has some")
        if stale:
            self.warnings.append(f"plugin {load.name}: a text or a default changed since its manifest was built; rebuild it")
        if built["version"] != load.version:
            self.warnings.append(f"plugin {load.name}: host knows version {load.version}, plugin is {built['version']}")
        self._roots[load.name] = root
        fns = {d.spec["implementations"][0]["entry"]: d.fn for d in declarations()}
        for spec in built["nodes"]:
            entry = spec["implementations"][0]["entry"]
            self.by_entry[entry] = NodeEntry(node_type_id(load.name, spec), spec, fns[entry], load.name)
