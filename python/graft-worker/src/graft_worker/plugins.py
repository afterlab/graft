"""Plugin import by path. The host sends each plugin's root and the manifest hash it knows; the worker
imports the plugin's modules from `<root>/src`, re-derives the declarations and refuses a plugin whose
hash differs (the manifest on disk is stale: rebuild it with `python -m graft build-manifest`)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from graft import declarations, manifest

from graft_worker import _protocol as p
from graft_worker import preview


class PluginRefused(Exception):
    def __init__(self, kind: str, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        self.info = p.ErrorInfo(kind=kind, message=message, detail=None, hint=hint)


class PluginImportFailed(PluginRefused):
    """The plugin could not be imported; no nodes were registered for it."""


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


class PluginSet:
    """The nodes this worker serves, by implementation entry."""

    def __init__(self) -> None:
        self.by_entry: dict[str, NodeEntry] = {}
        self.warnings: list[str] = []

    def node_types(self) -> list[str]:
        return sorted(n.node_type for n in self.by_entry.values())

    def load(self, load: p.PluginLoad) -> None:
        root = Path(load.root)
        try:
            built = manifest.collect(root)
        except manifest.ManifestError as e:
            raise PluginRefused("internal", f"plugin {load.name}: {e}") from e
        except ImportError as e:
            raise PluginImportFailed("dependency", f"plugin {load.name} cannot be imported: {e}",
                                     "The plugin's environment lacks a package it imports.") from e
        if built["name"] != load.name:
            raise PluginRefused("internal", f"plugin at {root.name} declares itself {built['name']}, the host expected {load.name}")
        if built["manifest_hash"] != load.manifest_hash:
            raise PluginRefused(
                "dependency",
                f"plugin {load.name}: its declarations changed since the manifest was built "
                f"(host {load.manifest_hash[:12]}, plugin {built['manifest_hash'][:12]})",
                "Rebuild the manifest: python -m graft build-manifest <plugin dir>.",
            )
        if built["version"] != load.version:
            self.warnings.append(f"plugin {load.name}: host knows version {load.version}, plugin is {built['version']}")
        fns = {d.spec["implementations"][0]["entry"]: d.fn for d in declarations()}
        for spec in built["nodes"]:
            entry = spec["implementations"][0]["entry"]
            self.by_entry[entry] = NodeEntry(node_type_id(load.name, spec), spec, fns[entry], load.name)
        preview.load_matrices(root)
