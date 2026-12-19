//! Environment planning: which Python plugins share an environment. Plugins of the same kind, group
//! and Python version share one when their locked pins agree; a plugin whose lock pins a package
//! at a different version than the environment it would join gets an environment of its own, with
//! a note naming the clash (shown in the UI).

use super::{EnvId, EnvInfo, EnvPlugin, EnvState};
use graft_types::{PluginManifest, WorkerKind};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
};

/// One locked package version a plugin's lock resolved, reachable from its runtime dependencies.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Pin {
    pub name: String,
    pub version: String,
    /// Set when the lock holds several versions of the package (one per platform marker).
    pub marker: Option<String>,
    pub registry: Option<String>,
}

impl Pin {
    pub(crate) fn requirement(&self) -> String {
        match &self.marker {
            Some(m) => format!("{}=={} ; {m}", self.name, self.version),
            None => format!("{}=={}", self.name, self.version),
        }
    }

    /// Same package, different version, on platforms that may overlap.
    fn clashes(&self, other: &Pin) -> bool {
        self.name == other.name
            && self.version != other.version
            && (self.marker.is_none() || other.marker.is_none() || self.marker == other.marker)
    }
}

/// PEP 503 name normalisation.
pub(crate) fn normalize(name: &str) -> String {
    name.trim().to_ascii_lowercase().replace(['_', '.'], "-")
}

/// Pins from a `uv.lock`: every registry package reachable from the root project's runtime
/// dependencies (optional extras of the root are not followed; extras requested by a dependency
/// are). Local path, editable and virtual sources are never pinned.
pub(crate) fn locked_pins(lock: &Path) -> Result<Vec<Pin>, String> {
    let text = std::fs::read_to_string(lock).map_err(|e| format!("{}: {e}", lock.display()))?;
    let doc: toml::Table = toml::from_str(&text).map_err(|e| format!("{}: {e}", lock.display()))?;
    let packages: Vec<&toml::Table> = doc
        .get("package")
        .and_then(|p| p.as_array())
        .map(|a| a.iter().filter_map(|p| p.as_table()).collect())
        .unwrap_or_default();
    let name_of = |p: &toml::Table| {
        p.get("name")
            .and_then(|v| v.as_str())
            .map(normalize)
            .unwrap_or_default()
    };
    let version_of = |p: &toml::Table| {
        p.get("version")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string()
    };
    let mut by_name: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (i, p) in packages.iter().enumerate() {
        by_name.entry(name_of(p)).or_default().push(i);
    }
    let local = |p: &toml::Table| {
        p.get("source").and_then(|s| s.as_table()).is_some_and(|s| {
            ["editable", "virtual", "path", "directory"]
                .iter()
                .any(|k| s.contains_key(*k))
        })
    };
    let root = packages
        .iter()
        .position(|p| {
            p.get("source").and_then(|s| s.as_table()).is_some_and(|s| {
                ["editable", "virtual"]
                    .iter()
                    .any(|k| s.get(*k).and_then(|v| v.as_str()) == Some("."))
            })
        })
        .ok_or_else(|| format!("{}: no root project", lock.display()))?;

    let mut seen: BTreeSet<usize> = BTreeSet::new();
    let mut stack: Vec<(usize, Vec<String>)> = vec![(root, Vec::new())];
    while let Some((idx, extras)) = stack.pop() {
        let pkg = packages[idx];
        let mut deps: Vec<&toml::Value> = pkg
            .get("dependencies")
            .and_then(|d| d.as_array())
            .map(|a| a.iter().collect())
            .unwrap_or_default();
        if let Some(opt) = pkg.get("optional-dependencies").and_then(|o| o.as_table()) {
            for extra in &extras {
                deps.extend(
                    opt.get(extra)
                        .and_then(|d| d.as_array())
                        .into_iter()
                        .flatten(),
                );
            }
        }
        for dep in deps.into_iter().filter_map(|d| d.as_table()) {
            let name = dep
                .get("name")
                .and_then(|v| v.as_str())
                .map(normalize)
                .unwrap_or_default();
            let want_version = dep.get("version").and_then(|v| v.as_str());
            let dep_extras: Vec<String> = dep
                .get("extra")
                .and_then(|e| e.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            for &target in by_name.get(&name).into_iter().flatten() {
                if want_version.is_some_and(|v| v != version_of(packages[target])) {
                    continue;
                }
                if seen.insert(target) || !dep_extras.is_empty() {
                    stack.push((target, dep_extras.clone()));
                }
            }
        }
    }

    let mut pins = Vec::new();
    for idx in seen {
        let pkg = packages[idx];
        if idx == root || local(pkg) {
            continue;
        }
        let source = pkg.get("source").and_then(|s| s.as_table());
        let Some(registry) = source
            .and_then(|s| s.get("registry"))
            .and_then(|r| r.as_str())
        else {
            continue; // git and URL sources come from the plugin's own [tool.uv.sources]
        };
        let name = name_of(pkg);
        let marker = (by_name.get(&name).map_or(0, Vec::len) > 1)
            .then(|| pkg.get("resolution-markers").and_then(|m| m.as_array()))
            .flatten()
            .map(|ms| {
                ms.iter()
                    .filter_map(|m| m.as_str())
                    .map(|m| format!("({m})"))
                    .collect::<Vec<_>>()
                    .join(" or ")
            })
            .filter(|m| !m.is_empty());
        let pin = Pin {
            name,
            version: version_of(pkg),
            marker,
            registry: Some(registry.to_string()),
        };
        if !pins.contains(&pin) {
            pins.push(pin);
        }
    }
    Ok(pins)
}

struct Draft {
    kind: WorkerKind,
    group: String,
    python: String,
    plugins: Vec<EnvPlugin>,
    pins: Vec<Pin>,
    torch_indexes: Vec<String>,
    notes: Vec<String>,
}

/// Group the Python-side plugins into environments (state `Missing`; the manager fills in what it
/// knows from disk). Rust plugins (no `environment`) are skipped.
pub(crate) fn group(plugins: &[(PluginManifest, PathBuf)], data_dir: &Path) -> Vec<EnvInfo> {
    let mut sorted: Vec<&(PluginManifest, PathBuf)> = plugins
        .iter()
        .filter(|(m, _)| m.environment.is_some())
        .collect();
    // Graft's own plugins claim a group first, so a third-party plugin that clashes with them is
    // the one split off; the rest by name, so the plan is deterministic.
    sorted.sort_by_key(|(m, _)| (!m.name.as_str().starts_with("graft."), m.name.to_string()));
    let mut drafts: Vec<Draft> = Vec::new();
    for (manifest, root) in sorted {
        let Some(spec) = &manifest.environment else {
            continue;
        };
        let python = spec.python.clone().unwrap_or_else(|| "3.13".into());
        let lock = root.join(spec.lock.as_deref().unwrap_or("uv.lock"));
        let mut notes = Vec::new();
        let pins = match spec.kind {
            WorkerKind::Python => locked_pins(&lock).unwrap_or_else(|e| {
                // Detail for the Log, not the setup screen: the build still works, unpinned.
                tracing::info!(
                    "{}: lock not read ({e}); its packages are resolved unpinned",
                    manifest.name
                );
                Vec::new()
            }),
            _ => Vec::new(),
        };
        let plugin = EnvPlugin {
            name: manifest.name.to_string(),
            version: manifest.version.to_string(),
            root: root.clone(),
            lock,
            manifest_hash: manifest.manifest_hash.clone(),
            interface_hash: Some(manifest.interface_hash.clone()).filter(|h| !h.is_empty()),
        };
        let same = |d: &Draft| d.kind == spec.kind && d.group == spec.group && d.python == python;
        let clash = |d: &Draft| {
            d.pins.iter().find_map(|a| {
                pins.iter()
                    .find(|b| a.clashes(b))
                    .map(|b| (a.clone(), b.clone()))
            })
        };
        let target = drafts.iter().position(|d| same(d) && clash(d).is_none());
        if target.is_none()
            && let Some((d, (theirs, ours))) = drafts
                .iter()
                .filter(|d| same(d))
                .find_map(|d| clash(d).map(|c| (d, c)))
        {
            notes.push(format!(
                "{} has its own environment: it locks {} {} where group '{}' ({}) locks {}",
                manifest.name,
                ours.name,
                ours.version,
                spec.group,
                d.plugins[0].name,
                theirs.version
            ));
        }
        let indexes = spec
            .torch
            .as_ref()
            .map(|t| t.indexes.clone())
            .unwrap_or_default();
        match target {
            Some(i) => {
                let d = &mut drafts[i];
                d.plugins.push(plugin);
                for p in pins {
                    if !d.pins.contains(&p) {
                        d.pins.push(p);
                    }
                }
                for ix in indexes {
                    if !d.torch_indexes.contains(&ix) {
                        d.torch_indexes.push(ix);
                    }
                }
                d.notes.extend(notes);
            }
            None => drafts.push(Draft {
                kind: spec.kind,
                group: spec.group.clone(),
                python,
                plugins: vec![plugin],
                pins,
                torch_indexes: indexes,
                notes,
            }),
        }
    }
    drafts.into_iter().map(|d| finish(d, data_dir)).collect()
}

fn finish(d: Draft, data_dir: &Path) -> EnvInfo {
    let names: Vec<&str> = d.plugins.iter().map(|p| p.name.as_str()).collect();
    let key = format!("{:?}|{}|{}|{}", d.kind, d.group, d.python, names.join(","));
    let id = EnvId(blake3::hash(key.as_bytes()).to_hex()[..8].to_string());
    let dir = data_dir.join("e").join(&id.0);
    EnvInfo {
        python: crate::platform::venv_python(&dir),
        dir,
        id,
        group: d.group,
        kind: d.kind,
        python_version: d.python,
        plugins: d.plugins,
        torch_indexes: d.torch_indexes,
        torch_index: None,
        lock_hash: String::new(),
        notes: d.notes,
        state: EnvState::Missing,
    }
}
