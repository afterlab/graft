//! Building a [`NodeRegistry`]: discovery, manifest checks, version clashes, requirements.

use super::{
    DisabledPlugin, LoadedPlugin, NodeRegistry, PluginDiagnostic, PluginManifestFile, Severity,
    SubgraphNode, builtin_impl_hash, impl_hash, lock_hash, plugin_dirs, python_code_hash,
    read_plugin_manifest, running_hash, source_tree_hash,
};
use crate::RegistryError;
use graft_types::*;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Component, Path, PathBuf},
    sync::Arc,
};

#[derive(Clone, Debug, Default)]
pub struct LoadOptions {
    /// The SDK version this build speaks; a plugin whose `sdk` range excludes it is disabled. A
    /// pre-release counts as its release: `>=0.1` takes `0.1.0-alpha.7`, which semver itself refuses.
    /// `None` skips the check.
    pub sdk_version: Option<semver::Version>,
    /// The folder of rebuilt manifests (see [`super::cached_manifest_path`]): a plugin folder whose own
    /// manifest is out of date loads the current copy from here when there is one.
    pub manifest_cache: Option<PathBuf>,
    /// The folder of the `graft-sdk` project the workers run: its code is part of what a plugin's results
    /// depend on.
    pub sdk_root: Option<PathBuf>,
}

struct Candidate {
    manifest: PluginManifest,
    root: Option<PathBuf>,
}

impl NodeRegistry {
    pub fn load_with(
        builtin: Vec<PluginManifest>,
        roots: &[PathBuf],
        opts: &LoadOptions,
    ) -> Result<Self, RegistryError> {
        let mut reg = Self::default();
        let mut cands: Vec<Candidate> = builtin
            .into_iter()
            .map(|manifest| Candidate {
                manifest,
                root: None,
            })
            .collect();
        for root in roots {
            for dir in plugin_dirs(root) {
                match read_plugin_manifest(&dir, opts.manifest_cache.as_deref()) {
                    Ok(PluginManifestFile {
                        manifest,
                        fresh,
                        cached,
                        notes,
                        ..
                    }) => {
                        for (severity, text) in notes {
                            reg.note(severity, Some(&manifest.name), text);
                        }
                        if !fresh {
                            reg.note(Severity::Warning, Some(&manifest.name), "manifest_hash does not match its nodes: the manifest is stale, rebuild it with the SDK".into());
                        }
                        if let Some(copy) = cached {
                            reg.note(Severity::Info, Some(&manifest.name), format!("the manifest in its folder is out of date; using the one Graft rebuilt in {}", copy.display()));
                        }
                        cands.push(Candidate {
                            manifest,
                            root: Some(dir),
                        });
                    }
                    Err(e) => reg.diagnostics.push(PluginDiagnostic {
                        severity: Severity::Error,
                        plugin: None,
                        root: Some(dir.clone()),
                        message: format!("{}: cannot read manifest: {e}", dir.display()),
                    }),
                }
            }
        }
        let valid = reg.validate(cands, opts);
        let mut active = reg.pick_versions(valid);
        reg.enforce_requirements(&mut active);
        reg.install(active, opts)?;
        reg.index_aliases();
        reg.update_subgraphs();
        reg.attribute_roots();
        Ok(reg)
    }

    fn note(&mut self, severity: Severity, plugin: Option<&PluginName>, message: String) {
        self.diagnostics.push(PluginDiagnostic {
            severity,
            plugin: plugin.cloned(),
            root: None,
            message,
        });
    }

    /// Gives every note that names a plugin the folder of that plugin, so a list of installed
    /// plugins can show what is wrong with each one.
    fn attribute_roots(&mut self) {
        let roots: BTreeMap<PluginName, PathBuf> = self
            .plugins
            .iter()
            .filter_map(|(n, p)| Some((n.clone(), p.root.clone()?)))
            .chain(
                self.disabled
                    .iter()
                    .filter_map(|d| Some((d.name.clone(), d.root.clone()?))),
            )
            .collect();
        for d in &mut self.diagnostics {
            if d.root.is_none()
                && let Some(name) = &d.plugin
            {
                d.root = roots.get(name).cloned();
            }
        }
    }

    fn disable(&mut self, c: Candidate, reason: String) {
        self.note(
            Severity::Error,
            Some(&c.manifest.name),
            format!("disabled: {reason}"),
        );
        self.disabled.push(DisabledPlugin {
            name: c.manifest.name,
            version: c.manifest.version,
            root: c.root,
            reason,
        });
    }

    /// Per-manifest checks that need no other plugin.
    fn validate(&mut self, cands: Vec<Candidate>, opts: &LoadOptions) -> Vec<Candidate> {
        let mut ok = Vec::new();
        for c in cands {
            let m = &c.manifest;
            let problem = if m.manifest_version > MANIFEST_VERSION {
                Some(format!(
                    "{} (manifest version {}; this one reads {MANIFEST_VERSION})",
                    super::manifest::NEWER,
                    m.manifest_version
                ))
            } else if m.manifest_version != MANIFEST_VERSION {
                Some(format!(
                    "manifest version {} (this build reads {MANIFEST_VERSION})",
                    m.manifest_version
                ))
            } else if !is_plugin_name(m.name.as_str()) {
                Some(format!(
                    "{:?} is not a dotted lower-case plugin name",
                    m.name.as_str()
                ))
            } else {
                opts.sdk_version
                    .as_ref()
                    .filter(|v| {
                        !m.sdk
                            .matches(&semver::Version::new(v.major, v.minor, v.patch))
                    })
                    .map(|v| format!("needs SDK {}, this build speaks {v}", m.sdk))
            };
            match problem {
                Some(reason) => self.disable(c, reason),
                None => ok.push(c),
            }
        }
        ok
    }

    /// One version of each plugin name: the highest, the earliest found on a tie (built-ins first).
    fn pick_versions(&mut self, cands: Vec<Candidate>) -> Vec<Candidate> {
        let mut best: BTreeMap<PluginName, Candidate> = BTreeMap::new();
        for c in cands {
            match best.get(&c.manifest.name) {
                Some(cur) if cur.manifest.version >= c.manifest.version => {
                    let msg = format!(
                        "version {} is shadowed by {}",
                        c.manifest.version, cur.manifest.version
                    );
                    self.note(Severity::Info, Some(&c.manifest.name), msg);
                }
                Some(_) => {
                    let old = best.insert(c.manifest.name.clone(), c).expect("present");
                    self.note(
                        Severity::Info,
                        Some(&old.manifest.name),
                        format!(
                            "version {} is shadowed by a newer one",
                            old.manifest.version
                        ),
                    );
                }
                None => {
                    best.insert(c.manifest.name.clone(), c);
                }
            }
        }
        best.into_values().collect()
    }

    /// Disables plugins whose `requires` are missing or out of range, until nothing changes (a
    /// disabled plugin takes its dependents with it).
    fn enforce_requirements(&mut self, active: &mut Vec<Candidate>) {
        loop {
            let versions: BTreeMap<String, semver::Version> = active
                .iter()
                .map(|c| (c.manifest.name.to_string(), c.manifest.version.clone()))
                .collect();
            let off = &self.disabled;
            let found = active
                .iter()
                .enumerate()
                .find_map(|(i, c)| Some((i, unmet(&c.manifest, &versions, off)?)));
            let Some((pos, reason)) = found else {
                return;
            };
            self.disable(active.remove(pos), reason);
        }
    }

    /// This registry without the plugins a worker could not load (name and reason) and without those that
    /// need them. Reading the plugin folders again brings them back.
    pub fn without(&self, failed: &[(PluginName, String)]) -> Self {
        let mut reg = self.clone();
        let mut gone: Vec<(PluginName, String)> = failed.to_vec();
        while let Some((name, reason)) = gone.pop() {
            let Some(p) = reg.plugins.remove(&name) else {
                continue;
            };
            reg.nodes.retain(|(plugin, _), _| plugin != &name);
            reg.subgraph_nodes.retain(|s| s.plugin != name);
            reg.renamed.retain(|(plugin, _), _| plugin != &name);
            let needs = |q: &&LoadedPlugin| q.manifest.requires.contains_key(name.as_str());
            for q in reg.plugins.values().filter(needs) {
                // A reason the worker gave for this one says more.
                if !gone.iter().any(|(n, _)| n == &q.manifest.name) {
                    let why = format!("it needs {name}, which could not be loaded");
                    gone.push((q.manifest.name.clone(), why));
                }
            }
            let manifest = (*p.manifest).clone();
            reg.disable(
                Candidate {
                    manifest,
                    root: p.root,
                },
                reason,
            );
        }
        reg.archs = ArchRegistry::from_manifests(reg.plugins.values().map(|p| &*p.manifest)).0;
        reg.attribute_roots();
        reg
    }

    fn install(&mut self, active: Vec<Candidate>, opts: &LoadOptions) -> Result<(), RegistryError> {
        let (archs, errors) = ArchRegistry::from_manifests(active.iter().map(|c| &c.manifest));
        self.archs = archs;
        for e in errors {
            self.note(
                Severity::Warning,
                None,
                format!("architecture refused: {e}"),
            );
        }
        let labels = category_labels(&active);
        let families = plugin_families(&active);
        let samplers = plugin_samplers(&active);
        let sdk = opts.sdk_root.as_deref().and_then(python_code_hash);
        // The Python plugins' own hashes: a plugin calls the code of those it requires.
        let mut own = BTreeMap::new();
        let mut hashed = Vec::new();
        for c in active {
            if let Some(root) = &c.root {
                match self.hash_plugin(root, &c.manifest) {
                    Ok(h) => own.insert(c.manifest.name.clone(), (h, c.manifest.requires.clone())),
                    Err(e) => {
                        self.disable(c, format!("cannot hash plugin files: {e}"));
                        continue;
                    }
                };
            }
            hashed.push(c);
        }
        for c in hashed {
            let impl_hash = match own.get(&c.manifest.name) {
                Some((hash, _)) => {
                    let required = required(&c.manifest.name, &own);
                    running_hash(hash, sdk.as_deref(), required)
                }
                None => builtin_impl_hash(&c.manifest),
            };
            self.add_nodes(&c.manifest, &labels, &families, &samplers);
            self.add_subgraph_nodes(&c);
            let name = c.manifest.name.clone();
            self.plugins.insert(
                name,
                LoadedPlugin {
                    manifest: Arc::new(c.manifest),
                    root: c.root,
                    impl_hash,
                },
            );
        }
        Ok(())
    }

    /// Former ids, once every node is known: an id in use stays that node's, and of two claims the first holds.
    fn index_aliases(&mut self) {
        let nodes = self.nodes.iter().flat_map(|((plugin, id), versions)| {
            let aliases = versions.iter().rev().flat_map(|s| &s.aliases);
            aliases.map(move |a| (plugin, a, id))
        });
        let graphs = self.subgraph_nodes.iter().flat_map(|s| {
            let aliases = s.spec.aliases.iter();
            aliases.map(move |a| (&s.plugin, a, &s.id))
        });
        let mut renamed = BTreeMap::new();
        for (plugin, alias, id) in nodes.chain(graphs) {
            let key = (plugin.clone(), alias.clone());
            let used = self.nodes.contains_key(&key)
                || self
                    .subgraph_nodes
                    .iter()
                    .any(|s| &s.plugin == plugin && &s.id == alias);
            if !used {
                renamed.entry(key).or_insert_with(|| id.clone());
            }
        }
        self.renamed = renamed;
    }

    /// The graphs behind subgraph nodes are documents too: their nodes get current names and versions, once.
    fn update_subgraphs(&mut self) {
        let mut docs: Vec<_> = self.subgraph_nodes.iter().map(|s| s.doc.clone()).collect();
        for doc in &mut docs {
            let mut now = (**doc).clone();
            if !graft_graph::migrate_node_document(&mut now, self).is_empty() {
                *doc = Arc::new(now);
            }
        }
        for (node, doc) in self.subgraph_nodes.iter_mut().zip(docs) {
            node.doc = doc;
        }
    }

    fn hash_plugin(&mut self, root: &Path, m: &PluginManifest) -> Result<String, RegistryError> {
        let source = source_tree_hash(root)?;
        let lock = match lock_hash(root, m) {
            Ok(l) => l,
            Err(RegistryError::Io(e)) if e.kind() == std::io::ErrorKind::NotFound => {
                if has_own_dependencies(root) {
                    self.note(Severity::Warning, Some(&m.name), "its environment lock file is missing: environments cannot be built reproducibly".into());
                }
                None
            }
            Err(e) => return Err(e),
        };
        Ok(impl_hash(m, &source, lock.as_deref()))
    }

    fn add_nodes(
        &mut self,
        m: &PluginManifest,
        labels: &BTreeMap<String, String>,
        families: &[ArchSpec],
        samplers: &[(String, String)],
    ) {
        for spec in &m.nodes {
            if let Some((port, ty, var)) = spec.undeclared_var() {
                let msg = format!(
                    "node {}@{} is disabled: its port {port} has the type {ty}, and {var} is neither a type this Graft knows nor one of the node's type_params",
                    spec.id, spec.version
                );
                self.note(Severity::Error, Some(&m.name), msg);
                continue;
            }
            if m.environment.is_some() {
                self.warn_of_reserved(m, spec);
            }
            let versions = self
                .nodes
                .entry((m.name.clone(), spec.id.clone()))
                .or_default();
            if versions.iter().any(|v| v.version == spec.version) {
                self.diagnostics.push(PluginDiagnostic {
                    severity: Severity::Warning,
                    plugin: Some(m.name.clone()),
                    root: None,
                    message: format!(
                        "node {}@{} is declared twice; the first declaration is used",
                        spec.id, spec.version
                    ),
                });
                continue;
            }
            let mut spec = spec.clone();
            if let Some(problem) = view_problem(&spec) {
                self.diagnostics.push(PluginDiagnostic {
                    severity: Severity::Warning,
                    plugin: Some(m.name.clone()),
                    root: None,
                    message: format!("node {}@{}: view ignored: {problem}", spec.id, spec.version),
                });
                spec.view = None;
            }
            if let Some(problem) = spec.when_problem() {
                let msg = format!(
                    "node {}@{}: every output is always shown: {problem}",
                    spec.id, spec.version
                );
                self.note(Severity::Warning, Some(&m.name), msg);
                spec.outputs.iter_mut().for_each(|o| o.when.clear());
            }
            for (end, _) in format!("{}/", spec.category).match_indices('/') {
                let path = &spec.category[..end];
                if spec.category_label(path).is_none()
                    && let Some(label) = labels.get(path)
                {
                    spec.category_labels.insert(path.to_owned(), label.clone());
                }
            }
            offer_families(&mut spec, families);
            let group = m.environment.as_ref().map(|e| e.group.as_str());
            offer_samplers(
                &mut spec,
                samplers.iter().filter(|s| Some(s.0.as_str()) == group),
            );
            let versions = self
                .nodes
                .entry((m.name.clone(), spec.id.clone()))
                .or_default();
            versions.push(Arc::new(spec));
            versions.sort_by_key(|s| s.version);
        }
    }

    /// Names a plugin took that belong to Graft. Its nodes run as they did; `graft check` refuses them to its author.
    fn warn_of_reserved(&mut self, m: &PluginManifest, spec: &NodeSpec) {
        if let Some(var) = spec.wordy_var() {
            let msg = format!(
                "node {}@{} calls a type variable {var}: a later Graft may have a type of that name, and the node then means that one. Its author can call it by one letter (A, T2)",
                spec.id, spec.version
            );
            self.note(Severity::Warning, Some(&m.name), msg);
        }
        if let Some(port) = spec.secret_port() {
            let msg = format!(
                "node {}@{}: its port {port} has Graft's own type for secrets, so the node gets the name of the variable and not its value",
                spec.id, spec.version
            );
            self.note(Severity::Warning, Some(&m.name), msg);
        }
    }

    fn add_subgraph_nodes(&mut self, c: &Candidate) {
        let m = &c.manifest;
        for s in &m.subgraph_nodes {
            let Some(root) = &c.root else {
                self.note(
                    Severity::Warning,
                    Some(&m.name),
                    format!("subgraph node {} needs a plugin folder", s.id),
                );
                continue;
            };
            let rel = Path::new(&s.file);
            if rel.is_absolute()
                || rel
                    .components()
                    .any(|c| matches!(c, Component::ParentDir | Component::Prefix(_)))
            {
                self.note(
                    Severity::Error,
                    Some(&m.name),
                    format!(
                        "subgraph node {}: file path {:?} leaves the plugin folder",
                        s.id, s.file
                    ),
                );
                continue;
            }
            let file = root.join(rel);
            if !file.is_file() {
                self.note(
                    Severity::Warning,
                    Some(&m.name),
                    format!("subgraph node {}: file {} is missing", s.id, s.file),
                );
                continue;
            }
            let doc = match read_graph(&file) {
                Ok(doc) => Arc::new(doc),
                Err(e) => {
                    self.note(
                        Severity::Error,
                        Some(&m.name),
                        format!("subgraph node {}: {e}", s.id),
                    );
                    continue;
                }
            };
            self.subgraph_nodes.push(SubgraphNode {
                plugin: m.name.clone(),
                id: s.id.clone(),
                version: s.version,
                spec: s.clone(),
                file,
                doc,
            });
        }
    }
}

#[cfg(test)]
#[path = "load_tests.rs"]
mod tests;

/// True when the plugin's `pyproject.toml` lists a dependency besides the SDK and worker runtime that every
/// environment brings itself: only then does a missing lock file matter.
fn has_own_dependencies(root: &Path) -> bool {
    let Ok(text) = std::fs::read_to_string(root.join("pyproject.toml")) else {
        return true;
    };
    let Ok(doc) = text.parse::<toml::Table>() else {
        return true;
    };
    let deps = doc
        .get("project")
        .and_then(|p| p.get("dependencies"))
        .and_then(|d| d.as_array());
    deps.into_iter()
        .flatten()
        .filter_map(|d| d.as_str())
        .any(|req| {
            let end = req
                .find(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.')))
                .unwrap_or(req.len());
            !matches!(
                req[..end].to_ascii_lowercase().replace('_', "-").as_str(),
                "graft-sdk" | "graft-worker"
            )
        })
}

/// The label of every category path that some plugin names, Graft's own first: a node whose plugin gives its
/// category no label (`image/io`) is listed under the one the others use ("Load and Save"), not beside it.
fn category_labels(active: &[Candidate]) -> BTreeMap<String, String> {
    let mut plugins: Vec<&PluginManifest> = active.iter().map(|c| &c.manifest).collect();
    plugins.sort_by_key(|m| !m.name.as_str().starts_with("graft."));
    let mut labels = BTreeMap::new();
    for (path, label) in plugins.iter().flat_map(|m| &m.category_labels) {
        labels.entry(path.clone()).or_insert_with(|| label.clone());
    }
    labels
}

/// The model families of the plugins that are not Graft's own (whose nodes name theirs already), and those of Graft's own
/// packs that read their text encoder or VAE through the core loaders (SANA-Video 2.5 in graft.ltx).
fn plugin_families(active: &[Candidate]) -> Vec<ArchSpec> {
    let mut out = Vec::new();
    for c in active {
        let own = c.manifest.name.as_str().starts_with("graft.");
        let roots = c.manifest.archs.iter().filter(|a| a.parent.is_none());
        out.extend(
            roots
                .filter(|a| !own || a.text_encoder.is_some() || a.vae)
                .cloned(),
        );
    }
    out
}

/// The samplers of the installed plugins, each with the environment it runs in.
fn plugin_samplers(active: &[Candidate]) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for m in active.iter().map(|c| &c.manifest) {
        let own = format!("{}/", m.name);
        let group = m.environment.as_ref().map_or("", |e| &e.group);
        let named = m.samplers.iter().filter(|s| s.name.starts_with(&own));
        out.extend(named.map(|s| (group.to_owned(), s.name.clone())));
    }
    out
}

/// Adds the samplers of plugins to each list of samplers (`constraints.plugin_choices`). `samplers`: those of the
/// node's own environment, as a worker cannot call into another one.
fn offer_samplers<'s>(
    spec: &mut NodeSpec,
    samplers: impl Iterator<Item = &'s (String, String)> + Clone,
) {
    let lists = spec.inputs.iter_mut().map(|p| &mut p.constraints);
    for list in lists.filter(|c| c.plugin_choices.as_deref() == Some("samplers")) {
        list.choices
            .extend(samplers.clone().map(|(_, name)| name.clone()));
    }
}

/// Adds the families that fit to each choice of families (`constraints.arch_choices`), and the encoders they read to the
/// model picker that follows that choice.
fn offer_families(spec: &mut NodeSpec, families: &[ArchSpec]) {
    let mut encoders_of = None;
    for port in &mut spec.inputs {
        let Some(what) = port.constraints.arch_choices.as_deref() else {
            continue;
        };
        if what == "text_encoder" {
            encoders_of = Some(port.name.clone());
        }
        for f in families {
            let picture = |l: &LatentSpec| matches!(l.kind, LatentKind::Image | LatentKind::Video);
            let fits = match what {
                "latent" => f.latent.as_ref().is_some_and(picture),
                "text_encoder" => f.text_encoder.is_some(),
                "vae" => f.vae,
                _ => false,
            };
            let id = f.id.to_string();
            if fits && !port.constraints.choices.contains(&id) {
                port.constraints.choices.push(id);
            }
        }
    }
    for port in &mut spec.inputs {
        if let Some(WidgetHint::Model {
            archs,
            arch_from: Some(from),
            ..
        }) = &mut port.widget
            && Some(&from.input) == encoders_of.as_ref()
        {
            for (f, encoder) in families
                .iter()
                .filter_map(|f| Some((f, f.text_encoder.as_ref()?)))
            {
                from.archs.insert(f.id.to_string(), encoder.clone());
                if !archs.contains(encoder) {
                    archs.push(encoder.clone());
                }
            }
        }
    }
}

/// Why a node's `view` cannot be drawn: a compare must name two of the node's outputs and, for the
/// mode, one of its inputs; an audio range one output and two inputs.
fn view_problem(spec: &graft_types::NodeSpec) -> Option<String> {
    let output = |p: &graft_types::PortName| spec.outputs.iter().any(|o| &o.name == p);
    let (a, b, mode_input) = match spec.view.as_ref()? {
        graft_types::NodeView::Compare {
            a, b, mode_input, ..
        } => (a, b, mode_input),
        graft_types::NodeView::Stems { sources } => {
            return sources
                .iter()
                .find(|p| !output(p))
                .map(|p| format!("stems names {p}, which is not an output"))
                .or_else(|| {
                    sources
                        .is_empty()
                        .then(|| "stems names no output".to_owned())
                });
        }
        graft_types::NodeView::AudioRange { source, start, end } => {
            if !output(source) {
                return Some(format!(
                    "audio_range names {source}, which is not an output"
                ));
            }
            return [start, end]
                .into_iter()
                .find(|p| spec.input_port(p).is_none())
                .map(|p| format!("audio_range names {p}, which is not an input"));
        }
    };
    if let Some(p) = [a, b].into_iter().find(|p| !output(p)) {
        return Some(format!("compare names {p}, which is not an output"));
    }
    match mode_input {
        Some(m) if spec.input_port(m).is_none() => {
            Some(format!("compare mode_input {m} is not an input"))
        }
        _ => None,
    }
}

/// The plugins `name` requires, directly or through another, with their own hashes, in name order.
fn required<'a>(
    name: &PluginName,
    own: &'a BTreeMap<PluginName, (String, BTreeMap<String, String>)>,
) -> BTreeMap<&'a PluginName, &'a String> {
    let mut found = BTreeMap::new();
    let mut todo = vec![name];
    while let Some((_, requires)) = todo.pop().and_then(|n| own.get(n)) {
        for (dep, (hash, _)) in own
            .iter()
            .filter(|(n, _)| requires.contains_key(n.as_str()))
        {
            if dep != name && found.insert(dep, hash).is_none() {
                todo.push(dep);
            }
        }
    }
    found
}

/// The reason a plugin's requirements are not met by the active set, if they are not. `off`: the plugins that are
/// installed and turned off.
fn unmet(
    m: &PluginManifest,
    active: &BTreeMap<String, semver::Version>,
    off: &[DisabledPlugin],
) -> Option<String> {
    let mut missing = BTreeSet::new();
    for (dep, range) in &m.requires {
        let req = match semver::VersionReq::parse(range) {
            Ok(r) => r,
            Err(e) => {
                return Some(format!(
                    "requirement {dep} {range:?} is not a version range: {e}"
                ));
            }
        };
        match active.get(dep) {
            None if off.iter().any(|d| d.name.as_str() == dep) => {
                missing.insert(format!("it needs {dep}, which is turned off"));
            }
            None => {
                missing.insert(format!("{dep} {range} is not installed"));
            }
            Some(v) if !req.matches(v) => {
                missing.insert(format!("{dep} {range} is required but {v} is installed"));
            }
            Some(_) => {}
        }
    }
    (!missing.is_empty()).then(|| missing.into_iter().collect::<Vec<_>>().join("; "))
}

/// Subgraph-node documents are small; anything larger is refused rather than read.
const MAX_GRAPH_BYTES: u64 = 16 << 20;

fn read_graph(file: &Path) -> Result<graft_graph::GraphDoc, String> {
    let len = std::fs::metadata(file).map_err(|e| e.to_string())?.len();
    if len > MAX_GRAPH_BYTES {
        return Err(format!(
            "the graph file is {len} bytes, more than the {MAX_GRAPH_BYTES} allowed"
        ));
    }
    let text = std::fs::read_to_string(file).map_err(|e| e.to_string())?;
    graft_graph::GraphDoc::load(&text).map_err(|e| e.to_string())
}

/// A dotted lower-case plugin name (`acme.tools`).
pub fn is_plugin_name(s: &str) -> bool {
    !s.is_empty()
        && s.split('.').all(|seg| {
            seg.starts_with(|c: char| c.is_ascii_lowercase())
                && seg
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
        })
}
