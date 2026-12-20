//! `graft plugin new`: the files of a minimal working plugin. The environment brings the SDK and the
//! worker itself, so the plugin lists only what its own nodes import (here: nothing). The build step
//! writes its `uv.lock`.

use serde_json::json;
use std::path::{Path, PathBuf};

/// sha256 of `[]`: the `manifest_hash` of a manifest without nodes, until the SDK builds the real one.
const EMPTY_NODES_HASH: &str = "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945";

/// The tests that fit any plugin as they are: the same files the sample plugins have.
const TEST_CHECK: &str = include_str!("../../../examples/plugins/hello-image/tests/test_check.py");
const TEST_IMPORTS: &str =
    include_str!("../../../examples/plugins/hello-image/tests/test_imports.py");

/// The PyTorch builds of the built-in packs, the best one for the machine first.
const TORCH_INDEXES: [&str; 4] = ["cu130", "cu128", "cu126", "cpu"];

pub struct Names {
    /// `acme.hello`
    pub plugin: String,
    /// `acme_hello`
    pub package: String,
    /// `acme-hello`
    pub dist: String,
    /// `Acme Hello`
    pub title: String,
}

impl Names {
    pub fn new(plugin: &str) -> Self {
        let title = plugin
            .split(['.', '_'])
            .filter(|w| !w.is_empty())
            .map(capitalised)
            .collect::<Vec<_>>()
            .join(" ");
        Self {
            plugin: plugin.into(),
            package: plugin.replace('.', "_"),
            dist: plugin.replace(['.', '_'], "-"),
            title,
        }
    }
}

fn capitalised(word: &str) -> String {
    let mut chars = word.chars();
    chars
        .next()
        .map(|c| c.to_uppercase().collect::<String>() + chars.as_str())
        .unwrap_or_default()
}

/// Every file of the new plugin as (relative path, content). With `toolkit` it runs beside the built-in packs.
pub fn files(n: &Names, toolkit: bool) -> Vec<(PathBuf, String)> {
    let mut environment =
        json!({"kind": "python", "python": "3.13", "group": n.plugin, "lock": "uv.lock"});
    let mut requires = json!({});
    if toolkit {
        environment["group"] = json!("torch");
        environment["torch"] = json!({"indexes": TORCH_INDEXES});
        requires = json!({"graft.core": "^0.1"});
    }
    let stub = json!({
        "manifest_version": 1, "name": n.plugin, "version": "0.1.0", "title": n.title, "license": "", "sdk": ">=0.1, <0.2", "requires": requires,
        "environment": environment,
        "archs": [], "opaque_types": [], "nodes": [], "subgraph_nodes": [], "manifest_hash": EMPTY_NODES_HASH, "code_hash": ""
    });
    vec![
        ("pyproject.toml".into(), pyproject(n, toolkit)),
        (
            "graft-plugin.json".into(),
            serde_json::to_string_pretty(&stub).unwrap_or_default() + "\n",
        ),
        (
            Path::new("src").join(&n.package).join("__init__.py"),
            format!("\"\"\"{}.\"\"\"\n", n.title),
        ),
        (
            Path::new("src").join(&n.package).join("nodes.py"),
            NODES.into(),
        ),
        ("tests/test_nodes.py".into(), test_nodes_py(n)),
        ("tests/test_check.py".into(), TEST_CHECK.into()),
        ("tests/test_imports.py".into(), TEST_IMPORTS.into()),
        ("example.graft".into(), example_graph(n)),
        ("README.md".into(), readme(n)),
        (".gitignore".into(), "__pycache__/\n*.pyc\n.venv/\n".into()),
    ]
}

/// What `[tool.graft]` says about where the plugin runs, for a plugin of its own and for one on the toolkit.
const OWN_ENVIRONMENT: &str = r#"# A group of its own keeps this plugin's environment small. To use PyTorch or graft_core.toolkit, run beside Graft's own packs instead:
#   requires = { "graft.core" = "^0.1" }
# The plugin then runs in the environment of the built-in packs, with the package versions there.
# The Python version must match the one Graft installs.
environment = { group = "{plugin}", python = "3.13" }"#;

const TOOLKIT_ENVIRONMENT: &str = r#"# graft_core.toolkit is part of the core pack: the plugin runs in that pack's environment, with the package versions there.
requires = { "graft.core" = "^0.1" }
environment = { group = "torch", python = "3.13", torch_indexes = {indexes} }"#;

/// Where the core pack's PyTorch comes from, so that `uv lock` locks the same one.
const TORCH_SOURCE: &str = r#"
[tool.uv.sources]
torch = [{ index = "pytorch-cu130", marker = "sys_platform == 'linux' or sys_platform == 'win32'" }]

[[tool.uv.index]]
name = "pytorch-cu130"
url = "https://download.pytorch.org/whl/cu130"
explicit = true
"#;

fn pyproject(n: &Names, toolkit: bool) -> String {
    let (environment, dependencies, source) = if toolkit {
        let indexes = json!(TORCH_INDEXES).to_string().replace(',', ", ");
        let environment = TOOLKIT_ENVIRONMENT.replace("{indexes}", &indexes);
        (environment, r#"["torch>=2.9"]"#, TORCH_SOURCE)
    } else {
        (OWN_ENVIRONMENT.replace("{plugin}", &n.plugin), "[]", "")
    };
    format!(
        r#"[project]
name = "{dist}"
version = "0.1.0"
description = "{title}: Graft nodes."
requires-python = ">=3.13,<3.14"
# Graft's environment brings graft-sdk and graft-worker itself. List what the nodes import besides them,
# each with the range of versions that works ("numpy>=2.2", not "numpy" or "numpy==2.3.1"): uv.lock keeps
# the versions you tested with, the ranges say where the plugin may run. `uv lock` then updates uv.lock,
# and `graft env sync {plugin}` builds.
dependencies = {dependencies}

[tool.graft]
name = "{plugin}"
title = "{title}"
# Modules imported to collect the node declarations (`python -m graft build-manifest .`).
modules = ["{package}.nodes"]
{environment}
{source}
[build-system]
requires = ["hatchling>=1.27"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/{package}"]
"#,
        dist = n.dist,
        title = n.title,
        plugin = n.plugin,
        package = n.package
    )
}

const NODES: &str = r#""""The example node. Declarations only record; the body runs in the plugin's worker process."""

from __future__ import annotations

import graft as g
from graft import In, Out


@g.node(
    id="Greeting",
    version="1.0",
    title="Greeting",
    category="text",
    description="Say hello to a name, once or several times; optionally in capitals.",
    inputs=[
        In("name", "String", default="world", description="Who to greet."),
        In("repeat", "Int", default=1, min=1, max=20, description="How many times to say it."),
        In("shout", "Bool", default=False, description="Upper-case the text."),
    ],
    outputs=[Out("text", "String")],
    device="cpu",
)
def greeting(ctx: g.Context, *, name, repeat, shout):
    ctx.log.info("greeting %r x%d", name, repeat)
    text = " ".join([f"Hello, {name}!"] * repeat)
    return {"text": text.upper() if shout else text}
"#;

fn test_nodes_py(n: &Names) -> String {
    format!(
        r#""""The nodes, called as plain functions with a stand-in for the context."""

from __future__ import annotations

import logging
import unittest
from types import SimpleNamespace

from {package}.nodes import greeting

CTX = SimpleNamespace(log=logging.getLogger("test"))


class Nodes(unittest.TestCase):
    def test_greeting(self):
        self.assertEqual(greeting(CTX, name="Graft", repeat=2, shout=False)["text"], "Hello, Graft! Hello, Graft!")
        self.assertEqual(greeting(CTX, name="Graft", repeat=1, shout=True)["text"], "HELLO, GRAFT!")


if __name__ == "__main__":
    unittest.main()
"#,
        package = n.package
    )
}

fn example_graph(n: &Names) -> String {
    let graph = json!({
        "format": "graft.graph", "version": 1, "id": graft_graph::GraphDoc::new("").id,
        "meta": {"title": format!("{} example", n.title), "description": "The Greeting node into a text preview. Run it: graft run example.graft"},
        "requires": {"plugins": {n.plugin.clone(): "^0.1"}},
        "nodes": {
            "n_greeting": {"type": format!("{}@1.0/Greeting", n.plugin), "inputs": {"name": {"value": "Graft"}, "repeat": {"value": 2}}},
            "n_preview": {"type": "graft.std@1.0/PreviewText", "inputs": {"text": {"from": "n_greeting:text"}}}
        }
    });
    serde_json::to_string_pretty(&graph).unwrap_or_default() + "\n"
}

fn readme(n: &Names) -> String {
    format!(
        r#"# {title}

A Graft plugin (`{plugin}`) with one example node, `Greeting`.

## Try it

```sh
graft plugin add .                 # install a copy into Graft's plugin folder (--link: use this folder)
graft plugin list
graft run example.graft       # Greeting -> Preview text
```

## Change it

Edit `src/{package}/nodes.py`: declare more nodes with `@g.node(...)`, import more modules in
`pyproject.toml` (`[tool.graft] modules`), list extra Python packages in `dependencies`, each with the
range of versions that works (then run `uv lock` so `uv.lock` pins the ones you tested with). Then

```sh
graft plugin reload                # rebuilds graft-plugin.json when the code changed, restarts the worker
```

Reload also works in a running Graft app and over MCP (`reload_plugins`): open graphs pick up the new
node specs without a restart. `graft plugin add --link .` installs this folder as it is, so edits are
seen at the next reload; a copy needs `graft plugin update {plugin}` first.

`graft-plugin.json` is generated: build it with `python -m graft build-manifest .` (inside the plugin's
environment) or let `graft plugin reload` do it, and commit it so `graft plugin add <git url>` works.

## Test it

`PYTHONPATH=src python -m unittest discover -s tests`, with the Python of the plugin's environment, runs the nodes and `graft check` without
the app. `graft env status --json` has that Python's path.
"#,
        title = n.title,
        plugin = n.plugin,
        package = n.package
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The first build reads where the plugin runs from the stub; the author's file must say the same.
    #[test]
    fn the_stub_and_the_project_name_one_environment() {
        for toolkit in [false, true] {
            let files = files(&Names::new("acme.hello"), toolkit);
            let text = |name: &str| {
                &files
                    .iter()
                    .find(|(p, _)| p == Path::new(name))
                    .expect(name)
                    .1
            };
            let stub: serde_json::Value =
                serde_json::from_str(text("graft-plugin.json")).expect("JSON");
            let project: toml::Table = text("pyproject.toml").parse().expect("TOML");
            let tool = &project["tool"]["graft"];
            let env = &tool["environment"];
            assert_eq!(stub["environment"]["group"], json!(env["group"]));
            assert_eq!(stub["environment"]["python"], json!(env["python"]));
            let of_tool = |key: &str| tool.get(key).map(|v| json!(v)).unwrap_or(json!({}));
            assert_eq!(stub["requires"], of_tool("requires"));
            let indexes = env.get("torch_indexes").map(|v| json!(v));
            assert_eq!(
                stub["environment"]["torch"]["indexes"],
                indexes.unwrap_or_default()
            );
            assert_eq!(stub["requires"].get("graft.core").is_some(), toolkit);
        }
    }
}
