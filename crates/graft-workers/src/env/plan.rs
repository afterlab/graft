//! Environment planning: which Python plugins share an environment.
//!
//! A plugin that builds on another one (`requires`, directly or through a third) runs beside it, always: it joins that
//! plugin's environment and takes its group and Python. Its `uv.lock` is what it was tested with, its
//! `[project].dependencies` are what it needs. In a shared environment the versions Graft's own plugins lock win; the
//! other plugins' locks fill in what is left. A plugin whose ranges exclude a version that is there is turned off,
//! with a reason that names the package and both sides.
//!
//! Other plugins of the same kind, group and Python version share an environment when their locked pins agree; one
//! whose lock pins a package at another version gets an environment of its own, with a note naming the clash.

use super::{
    EnvId, EnvInfo, EnvPlugin, EnvState,
    project::TORCH_INDEX_PREFIX,
    ranges::{self, Need},
    sizes::{marker_holds, python_tuple},
};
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

    /// Installed on this system.
    fn applies(&self, python: &str) -> bool {
        self.marker
            .as_deref()
            .is_none_or(|m| marker_holds(m, python_tuple(python)))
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
    locked(lock).map(|(pins, _)| pins)
}

/// [`locked_pins`], and the names among them that something else than PyTorch asks for: the packages that are still
/// reached when those of a PyTorch index (torch, torchvision) are not followed.
pub(crate) fn locked(lock: &Path) -> Result<(Vec<Pin>, BTreeSet<String>), String> {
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

    let registry_of = |p: &toml::Table| {
        p.get("source")
            .and_then(|s| s.get("registry"))
            .and_then(|r| r.as_str())
            .map(str::to_string)
    };
    // By name: the lock holds another torch, from PyPI, for the systems the PyTorch index has no wheels for.
    let of_torch: BTreeSet<String> = packages
        .iter()
        .filter(|p| registry_of(p).is_some_and(|r| r.starts_with(TORCH_INDEX_PREFIX)))
        .map(|p| name_of(p))
        .collect();
    let reach = |through_torch: bool| {
        let mut seen: BTreeSet<usize> = BTreeSet::new();
        let mut stack: Vec<(usize, Vec<String>)> = vec![(root, Vec::new())];
        while let Some((idx, extras)) = stack.pop() {
            let pkg = packages[idx];
            if !through_torch && of_torch.contains(&name_of(pkg)) {
                continue;
            }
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
        seen
    };
    let apart = reach(false).iter().map(|i| name_of(packages[*i])).collect();

    let mut pins = Vec::new();
    for idx in reach(true) {
        let pkg = packages[idx];
        if idx == root || local(pkg) {
            continue;
        }
        let Some(registry) = registry_of(pkg) else {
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
            registry: Some(registry),
        };
        if !pins.contains(&pin) {
            pins.push(pin);
        }
    }
    Ok((pins, apart))
}

/// A plugin with a Python side, read for planning.
struct Part {
    plugin: EnvPlugin,
    kind: WorkerKind,
    group: String,
    python: String,
    /// One of Graft's own: its versions win, and it never has to fit.
    own: bool,
    pins: Vec<Pin>,
    /// The names among them that not only PyTorch asks for ([`locked`]).
    apart: BTreeSet<String>,
    needs: Vec<Need>,
    requires_python: String,
    torch_indexes: Vec<String>,
    /// Built only on demand, after a question about this package ([`graft_types::OnDemand`]).
    on_demand: Option<graft_types::OnDemand>,
    /// The Python plugins it requires, directly or through plugins without a Python side.
    builds_on: Vec<String>,
    /// Its `pyproject.toml` cannot be read.
    unread: Option<String>,
}

/// Graft's own plugins; nobody else may use the prefix.
pub(crate) fn is_own(plugin: &str) -> bool {
    plugin.starts_with("graft.")
}

impl Part {
    fn new(
        manifest: &PluginManifest,
        root: &Path,
        all: &BTreeMap<&str, &PluginManifest>,
    ) -> Option<Self> {
        let spec = manifest.environment.as_ref()?;
        let python = spec.python.clone().unwrap_or_else(|| "3.13".into());
        let lock = root.join(spec.lock.as_deref().unwrap_or("uv.lock"));
        let mut part = Self {
            plugin: EnvPlugin {
                name: manifest.name.to_string(),
                version: manifest.version.to_string(),
                root: root.to_path_buf(),
                lock,
                manifest_hash: manifest.manifest_hash.clone(),
                interface_hash: Some(manifest.interface_hash.clone()).filter(|h| !h.is_empty()),
            },
            kind: spec.kind,
            group: spec.group.clone(),
            own: is_own(manifest.name.as_str()),
            pins: Vec::new(),
            apart: BTreeSet::new(),
            needs: Vec::new(),
            requires_python: String::new(),
            torch_indexes: spec
                .torch
                .as_ref()
                .map(|t| t.indexes.clone())
                .unwrap_or_default(),
            on_demand: spec.on_demand.clone(),
            builds_on: Vec::new(),
            unread: None,
            python,
        };
        if spec.kind != WorkerKind::Python {
            return Some(part);
        }
        part.builds_on = python_plugins_below(manifest, all);
        (part.pins, part.apart) = locked(&part.plugin.lock).unwrap_or_else(|e| {
            // Detail for the Log, not the setup screen: the build still works, unpinned.
            tracing::info!(
                "{}: lock not read ({e}); its packages are resolved unpinned",
                manifest.name
            );
            Default::default()
        });
        match super::project::read_pyproject(root) {
            Ok(doc) => {
                part.needs = ranges::needs(&doc, python_tuple(&part.python));
                part.requires_python = doc
                    .get("project")
                    .and_then(|p| p.get("requires-python"))
                    .and_then(|v| v.as_str())
                    .unwrap_or_default()
                    .to_string();
            }
            Err(e) => part.unread = Some(e.to_string()),
        }
        Some(part)
    }

    fn name(&self) -> &str {
        &self.plugin.name
    }

    /// Its locked versions of a package on this system (one per platform marker in the lock).
    fn pins_of(&self, package: &str) -> Vec<Pin> {
        self.pins
            .iter()
            .filter(|p| p.name == package)
            .cloned()
            .collect()
    }

    fn admits(&self, package: &str, version: &str) -> bool {
        self.needs
            .iter()
            .all(|n| n.name != package || n.admits(version))
    }
}

/// The nearest plugins with a Python worker that `manifest` requires: a plugin of graphs or Rust nodes in between
/// passes on what it requires itself.
fn python_plugins_below(
    manifest: &PluginManifest,
    all: &BTreeMap<&str, &PluginManifest>,
) -> Vec<String> {
    let mut seen: BTreeSet<&str> = BTreeSet::from([manifest.name.as_str()]);
    let mut stack: Vec<&str> = manifest.requires.keys().map(String::as_str).collect();
    let mut out = BTreeSet::new();
    while let Some(name) = stack.pop() {
        let Some(m) = all.get(name).filter(|_| seen.insert(name)) else {
            continue;
        };
        match &m.environment {
            Some(e) if e.kind == WorkerKind::Python => {
                out.insert(name.to_string());
            }
            _ => stack.extend(m.requires.keys().map(String::as_str)),
        }
    }
    out.into_iter().collect()
}

/// The versions an environment holds of one package, and whose lock they come from.
struct Held {
    by: String,
    own: bool,
    pins: Vec<Pin>,
}

#[derive(Default)]
struct Draft {
    parts: Vec<Part>,
    pins: BTreeMap<String, Held>,
    notes: Vec<String>,
}

/// What building an environment found out about a plugin, so that the next plan knows it without uv.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Fit {
    /// Its locked versions do not go with the others there: uv picks versions within its ranges.
    Ranges,
    /// No versions go together at all, with uv's explanation.
    None(String),
}

/// By plugin: what was found ([`Fit`]) and for what ([`Draft::key`]). Anything that changes there (the plugin, Graft's
/// versions, a plugin before it) makes the entry count no more.
pub(crate) type Fits = BTreeMap<String, (String, Fit)>;

impl Draft {
    /// What decides whether `p` fits: the versions that are there, and what it locks and needs.
    fn key(&self, p: &Part) -> String {
        let there: Vec<&Pin> = self.pins.values().flat_map(|h| &h.pins).collect();
        let needs: Vec<&Need> = self.parts.iter().flat_map(|q| &q.needs).collect();
        let text = format!("{there:?}{needs:?}{:?}{:?}", p.pins, p.needs);
        blake3::hash(text.as_bytes()).to_hex()[..16].to_string()
    }

    fn own(&self) -> bool {
        self.parts.iter().any(|p| p.own)
    }

    /// Takes `p` in beside the plugins that are here, or says why it cannot run here. The second value: versions of
    /// other plugins (never Graft's) that give way to `p`'s, because only those suit both.
    fn fits(&self, p: &Part, fits: &Fits) -> Result<Vec<String>, String> {
        let mut give_way = Vec::new();
        if p.own {
            return Ok(give_way);
        }
        if let Some(e) = &p.unread {
            return Err(format!("its pyproject.toml cannot be read: {e}"));
        }
        let python = &self.parts[0].python;
        // The patch version is uv's to choose.
        if !["0", "99"]
            .iter()
            .any(|patch| ranges::admits(&p.requires_python, &format!("{python}.{patch}")))
        {
            return Err(format!(
                "it needs Python {}, and {} runs with Python {python}. {}",
                p.requires_python,
                self.whose(),
                advice(
                    p.name(),
                    &format!("allow Python {python} in requires-python")
                )
            ));
        }
        for need in &p.needs {
            let Some(held) = self.pins.get(&need.name) else {
                continue;
            };
            let Some(pin) = held.pins.iter().find(|pin| pin.applies(&p.python)) else {
                continue;
            };
            if need.admits(&pin.version) {
                continue;
            }
            let mine = p.pins_of(&need.name);
            let suits_all = |m: &Pin| {
                self.parts.iter().all(|q| q.admits(&m.name, &m.version))
                    && p.admits(&m.name, &m.version)
            };
            if !held.own && !mine.is_empty() && mine.iter().all(suits_all) {
                give_way.push(need.name.clone());
                continue;
            }
            let (package, version) = (&need.name, public(&pin.version));
            let there = if held.own {
                format!("Graft has {package} {version}")
            } else {
                format!("{}, which runs beside it, has {package} {version}", held.by)
            };
            return Err(if need.own_copy {
                format!(
                    "it brings a {package} of its own, and {there}. {}",
                    advice(
                        p.name(),
                        &format!(
                            "depend on {package} with a version range that holds {version}, without a source of its own"
                        )
                    )
                )
            } else {
                format!(
                    "it needs {package} {}, and {there}. {}",
                    need.range,
                    advice(
                        p.name(),
                        &format!(
                            "test with {package} {version} and allow it in [project].dependencies"
                        )
                    )
                )
            });
        }
        match fits.get(p.name()) {
            Some((key, Fit::None(why))) if *key == self.key(p) => Err(format!(
                "its packages and those of {} have no versions that go together: {why} {}",
                self.whose(),
                advice(
                    p.name(),
                    "widen the ranges in [project].dependencies, or use a newer version of the package that is in the way"
                )
            )),
            _ => Ok(give_way),
        }
    }

    fn whose(&self) -> &str {
        if self.own() {
            "Graft"
        } else {
            self.parts[0].name()
        }
    }

    /// Adds a plugin that [`Self::fits`]. `beside`: it builds on another one here, so its pins only fill names nobody
    /// pinned (those that share an environment by group agree on every version).
    fn add(&mut self, p: Part, beside: bool, give_way: Vec<String>, fits: &Fits) {
        let by_range = matches!(fits.get(p.name()), Some((key, Fit::Ranges)) if beside && *key == self.key(&p));
        for package in give_way {
            self.pins.remove(&package);
        }
        let before: BTreeSet<String> = self.pins.keys().cloned().collect();
        for pin in p.pins.iter().filter(|_| !by_range) {
            if beside && !p.own && before.contains(&pin.name) {
                continue;
            }
            let held = self.pins.entry(pin.name.clone()).or_insert_with(|| Held {
                by: p.name().to_string(),
                own: p.own,
                pins: Vec::new(),
            });
            if !held.pins.iter().any(|h| h.marker == pin.marker) {
                held.pins.push(pin.clone());
            }
        }
        self.parts.push(p);
    }

    /// Why a plugin that builds on nothing here goes elsewhere: the first package they lock differently.
    fn clash(&self, p: &Part, fits: &Fits) -> Option<String> {
        let pins = || self.pins.values().flat_map(|h| &h.pins);
        if let Some((theirs, ours)) =
            pins().find_map(|a| p.pins.iter().find(|b| a.clashes(b)).map(|b| (a, b)))
        {
            return Some(format!(
                "it locks {} {} where group '{}' ({}) locks {}",
                ours.name,
                ours.version,
                p.group,
                self.parts[0].name(),
                theirs.version
            ));
        }
        self.fits(p, fits).err()
    }
}

/// A version without its local part (`2.9.1+cu130` is 2.9.1 to a reader).
pub(crate) fn public(version: &str) -> &str {
    version.split('+').next().unwrap_or(version)
}

fn advice(plugin: &str, author: &str) -> String {
    format!("Look for a newer version of {plugin}. Its author can {author}.")
}

/// The environments, and the plugins that can be in none, with the reason.
pub(crate) struct Plan {
    pub envs: Vec<EnvInfo>,
    pub off: Vec<(String, String)>,
    /// What [`Fits`] goes by, for each plugin beside others.
    pub keys: BTreeMap<String, String>,
}

/// Groups the Python-side plugins into environments (state `Missing`; the manager fills in what it knows from disk).
/// Plugins without an `environment` only pass on what they require.
pub(crate) fn group(plugins: &[(PluginManifest, PathBuf)], data_dir: &Path, fits: &Fits) -> Plan {
    let mut off: Vec<(String, String)> = Vec::new();
    loop {
        // Without the plugins turned off and those that build on them (the registry says so of each).
        let parts = in_order(parts(plugins), &off);
        match arrange(parts, fits) {
            Ok((drafts, keys)) => {
                let envs = drafts.into_iter().filter(|d| !d.parts.is_empty());
                return Plan {
                    envs: envs.map(|d| finish(d, data_dir)).collect(),
                    off,
                    keys,
                };
            }
            Err(refused) => off.push(refused),
        }
    }
}

fn parts(plugins: &[(PluginManifest, PathBuf)]) -> Vec<Part> {
    let all: BTreeMap<&str, &PluginManifest> =
        plugins.iter().map(|(m, _)| (m.name.as_str(), m)).collect();
    plugins
        .iter()
        .filter_map(|(m, root)| Part::new(m, root, &all))
        .collect()
}

/// Graft's own plugins, then those that build on others or are built on, then the rest; each after the ones it builds
/// on, else by name. So Graft's versions are there first, and a plugin that can be elsewhere takes no place from one
/// that cannot.
fn in_order(mut parts: Vec<Part>, off: &[(String, String)]) -> Vec<Part> {
    let mut gone: BTreeSet<String> = off.iter().map(|(n, _)| n.clone()).collect();
    loop {
        let n = gone.len();
        for p in &parts {
            if p.builds_on.iter().any(|b| gone.contains(b)) {
                gone.insert(p.name().to_string());
            }
        }
        if gone.len() == n {
            break;
        }
    }
    parts.retain(|p| !gone.contains(p.name()));
    let built_on: BTreeSet<String> = parts.iter().flat_map(|p| p.builds_on.clone()).collect();
    parts.sort_by_key(|p| {
        let linked = !p.builds_on.is_empty() || built_on.contains(p.name());
        (!p.own, !linked, p.name().to_string())
    });

    fn visit(
        name: &str,
        parts: &BTreeMap<&str, &Part>,
        out: &mut Vec<String>,
        seen: &mut BTreeSet<String>,
    ) {
        let Some(p) = parts.get(name).filter(|_| seen.insert(name.to_string())) else {
            return;
        };
        for below in &p.builds_on {
            visit(below, parts, out, seen);
        }
        out.push(name.to_string());
    }
    let by_name: BTreeMap<&str, &Part> = parts.iter().map(|p| (p.name(), p)).collect();
    let (mut order, mut seen) = (Vec::new(), BTreeSet::new());
    for p in &parts {
        visit(p.name(), &by_name, &mut order, &mut seen);
    }
    let at: BTreeMap<String, usize> = order.into_iter().enumerate().map(|(i, n)| (n, i)).collect();
    parts.sort_by_key(|p| at[p.name()]);
    parts
}

/// The names of `plugins` with a Python side in the order they are placed.
pub(crate) fn placed_order(plugins: &[(PluginManifest, PathBuf)]) -> Vec<String> {
    let parts = in_order(parts(plugins), &[]);
    parts.into_iter().map(|p| p.plugin.name).collect()
}

type Arranged = (Vec<Draft>, BTreeMap<String, String>);

/// One pass: every plugin in an environment, or the first one that fits nowhere, with the reason.
fn arrange(parts: Vec<Part>, fits: &Fits) -> Result<Arranged, (String, String)> {
    let mut drafts: Vec<Draft> = Vec::new();
    let mut at: BTreeMap<String, usize> = BTreeMap::new();
    let mut keys = BTreeMap::new();
    for p in parts {
        // In a circle the first one finds nothing to join yet; the last one brings them together.
        let homes: BTreeSet<usize> = p
            .builds_on
            .iter()
            .filter_map(|name| at.get(name).copied())
            .collect();
        let name = p.name().to_string();
        if let Some(&home) = homes.iter().min_by_key(|i| (!drafts[**i].own(), **i)) {
            for other in homes.into_iter().filter(|i| *i != home) {
                let moving = std::mem::take(&mut drafts[other]);
                drafts[home].notes.extend(moving.notes);
                for q in moving.parts {
                    let give_way = drafts[home].fits(&q, fits).map_err(|why| {
                        let why = format!(
                            "it builds on {}, which cannot run in one environment with {}: {why}",
                            q.name(),
                            drafts[home].whose()
                        );
                        (name.clone(), why)
                    })?;
                    keys.insert(q.name().to_string(), drafts[home].key(&q));
                    at.insert(q.name().to_string(), home);
                    drafts[home].add(q, true, give_way, fits);
                }
            }
            let give_way = drafts[home]
                .fits(&p, fits)
                .map_err(|why| (name.clone(), why))?;
            keys.insert(name.clone(), drafts[home].key(&p));
            at.insert(name, home);
            drafts[home].add(p, true, give_way, fits);
            continue;
        }
        let same = |d: &Draft| {
            d.parts
                .first()
                .is_some_and(|q| q.kind == p.kind && q.group == p.group && q.python == p.python)
        };
        let mut note = None;
        let mut home = None;
        for (i, d) in drafts.iter().enumerate().filter(|(_, d)| same(d)) {
            match d.clash(&p, fits) {
                None => {
                    home = Some(i);
                    break;
                }
                Some(why) => note = note.or(Some(why)),
            }
        }
        let i = home.unwrap_or_else(|| {
            drafts.push(Draft {
                notes: note
                    .map(|why| format!("{name} has its own environment: {why}"))
                    .into_iter()
                    .collect(),
                ..Draft::default()
            });
            drafts.len() - 1
        });
        if home.is_some() {
            keys.insert(name.clone(), drafts[i].key(&p));
        }
        at.insert(name, i);
        drafts[i].add(p, false, Vec::new(), fits);
    }
    Ok((drafts, keys))
}

/// The versions an environment is built with, from its plugins' locks.
#[derive(Clone, Debug, Default)]
pub(crate) struct Pins {
    pub list: Vec<Pin>,
    /// The packages Graft's own plugins lock.
    pub own: BTreeSet<String>,
    /// The packages some plugin needs for more than PyTorch; the others are PyTorch's own ([`locked`]).
    pub apart: BTreeSet<String>,
}

fn finish(mut d: Draft, data_dir: &Path) -> EnvInfo {
    // The group and Python are those of the plugin the others joined.
    let (kind, group, python) = {
        let first = &d.parts[0];
        (first.kind, first.group.clone(), first.python.clone())
    };
    // The environment's name and text follow the plugins' names, not the order they were placed in.
    d.parts.sort_by_key(|p| (!p.own, p.name().to_string()));
    let mut pins = Pins::default();
    let mut torch_indexes = Vec::new();
    // One plugin built on demand makes its whole environment so (a plugin that builds on it shares it).
    let on_demand = d.parts.iter().find_map(|p| p.on_demand.clone());
    for p in &d.parts {
        pins.apart.extend(p.apart.iter().cloned());
        for pin in &p.pins {
            let chosen = d.pins.get(&pin.name).is_some_and(|h| {
                h.pins
                    .iter()
                    .any(|c| c.version == pin.version && c.marker == pin.marker)
            });
            let written = |l: &Pin| l.name == pin.name && l.marker == pin.marker;
            if chosen && !pins.list.iter().any(written) {
                pins.list.push(pin.clone());
            }
        }
        for ix in &p.torch_indexes {
            if !torch_indexes.contains(ix) {
                torch_indexes.push(ix.clone());
            }
        }
    }
    let own = d.pins.into_iter().filter(|(_, h)| h.own);
    pins.own = own.map(|(name, _)| name).collect();
    let plugins: Vec<EnvPlugin> = d.parts.into_iter().map(|p| p.plugin).collect();
    let names: Vec<&str> = plugins.iter().map(|p| p.name.as_str()).collect();
    let key = format!("{kind:?}|{group}|{python}|{}", names.join(","));
    let id = EnvId(blake3::hash(key.as_bytes()).to_hex()[..8].to_string());
    let dir = data_dir.join("e").join(&id.0);
    EnvInfo {
        python: crate::platform::venv_python(&dir),
        dir,
        id,
        group,
        kind,
        python_version: python,
        plugins,
        pins,
        torch_indexes,
        torch_index: None,
        lock_hash: String::new(),
        notes: d.notes,
        on_demand,
        state: EnvState::Missing,
    }
}

#[cfg(test)]
#[path = "plan_tests.rs"]
pub(super) mod tests;
