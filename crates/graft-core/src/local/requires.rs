//! `requires.plugins`: recorded on save (source, version, commit of every plugin a workflow uses),
//! checked on open (missing or different plugins), installed by sync, and vendored into bundles. What a bundle
//! brings stays beside its workflow: only an install whose repository cannot be reached asks whether to use it.

use super::{
    LocalEngine,
    gitplug::{GitInstall, NoPlan, Planned, install_source},
};
use crate::{
    GraphSource, Result,
    gitsrc::{GitSource, store},
    plugin_git::*,
    util::other,
};
use graft_graph::{GraphDoc, Origin, PluginPin, PluginRequirement, Requires};
use graft_types::NodeTypeRef;
use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
};

/// Folder inside a bundle that holds vendored plugin sources.
pub(crate) const VENDOR_DIR: &str = "plugins";

/// Plugin names the document's nodes use (every scope).
pub(crate) fn used_plugins(doc: &GraphDoc) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let scopes = std::iter::once(&doc.nodes).chain(doc.subgraphs.values().map(|s| &s.nodes));
    for nodes in scopes {
        for node in nodes.values() {
            if let NodeTypeRef::Plugin { plugin, .. } = &node.ty {
                out.insert(plugin.to_string());
            }
        }
    }
    out
}

impl LocalEngine {
    fn is_builtin(&self, name: &str, root: Option<&Path>) -> bool {
        let Some(root) = root else { return true };
        if root.starts_with(self.config.user_plugin_dir()) {
            return false;
        }
        name.starts_with("graft.")
            || crate::builtin_pack_roots()
                .iter()
                .any(|b| root.starts_with(b))
    }

    /// What `requires.plugins` should say for `doc`: one pin per plugin its nodes use, from what is
    /// installed now. A plugin that is not installed keeps the entry the document had.
    pub(crate) fn requires_for(&self, doc: &GraphDoc) -> Requires {
        let reg = self.nodes.get();
        let mut out = Requires {
            extra: doc.requires.extra.clone(),
            ..Requires::default()
        };
        for name in used_plugins(doc) {
            let loaded = reg.plugins().find(|p| p.manifest.name.as_str() == name);
            let old = doc.requires.plugins.get(&name);
            // A part of Graft that lacks a node of the workflow: the entry says which Graft has it.
            let lacks = || doc.requires.part_of_graft(&name) && self.lacks_node_of(doc, &name);
            let Some(p) = loaded.filter(|_| !(old.is_some() && lacks())) else {
                if let Some(old) = old {
                    out.plugins.insert(name, old.clone());
                }
                continue;
            };
            let version = p.manifest.version.to_string();
            let root = p.root.as_deref();
            let mut pin = if let Some((_, e)) = root.and_then(|r| self.store_entry_of(r)) {
                PluginPin {
                    source: e.source.clone(),
                    version: e.label(),
                    commit: Some(e.commit.clone()),
                    url: e.url.clone(),
                    hash: Some(e.hash.clone()),
                    extra: Default::default(),
                }
            } else if self.is_builtin(&name, root) {
                PluginPin {
                    source: "builtin".into(),
                    version,
                    commit: None,
                    url: None,
                    hash: None,
                    extra: Default::default(),
                }
            } else {
                match self
                    .source_for(root)
                    .filter(|s| s.kind == crate::SourceKind::Git)
                {
                    // A folder cloned by an older build: its location and commit.
                    Some(s) => PluginPin {
                        source: GitSource::parse(&s.location)
                            .map_or(s.location.clone(), |g| g.id()),
                        version,
                        commit: s.commit.clone(),
                        url: None,
                        hash: None,
                        extra: Default::default(),
                    },
                    None => PluginPin {
                        source: "local".into(),
                        version,
                        commit: None,
                        url: None,
                        hash: None,
                        extra: Default::default(),
                    },
                }
            };
            // Unknown fields belong to the version they were saved with.
            if let Some(old) = doc.requires.plugins.get(&name).and_then(|r| r.pin()) {
                pin.extra = old.extra.clone();
                if pin != *old {
                    pin.extra.clear();
                }
            }
            out.plugins.insert(name, PluginRequirement::Pinned(pin));
        }
        out
    }

    /// A node of `plugin` the workflow uses does not exist here.
    fn lacks_node_of(&self, doc: &GraphDoc, plugin: &str) -> bool {
        let reg = self.nodes.get();
        let scopes = std::iter::once(&doc.nodes).chain(doc.subgraphs.values().map(|s| &s.nodes));
        scopes.flat_map(|nodes| nodes.values()).any(|node| {
            matches!(&node.ty, NodeTypeRef::Plugin { plugin: p, .. } if p.as_str() == plugin)
                && graft_graph::SpecSource::spec(&*reg, &node.ty).is_none()
        })
    }

    /// What an export records: the pins `doc` records with a commit stay as they are (the recipient
    /// gets the version the author saved, not whatever is installed here); the others come from
    /// [`Self::requires_for`].
    pub(crate) fn requires_kept(&self, doc: &GraphDoc) -> Requires {
        let mut out = self.requires_for(doc);
        for (name, req) in out.plugins.iter_mut() {
            if let Some(recorded) = doc
                .requires
                .plugins
                .get(name)
                .filter(|r| r.pin().is_some_and(|p| p.commit.is_some()))
            {
                *req = recorded.clone();
            }
        }
        out
    }

    /// Writes [`Self::requires_for`] into `doc` (before a save).
    pub fn stamp_requires(&self, doc: &mut GraphDoc) {
        doc.requires = self.requires_for(doc);
    }

    /// Which recorded plugins are missing or installed differently. Never one that is part of Graft, whatever version
    /// saved the workflow: nobody can install it.
    pub fn check_requires(&self, requires: &Requires) -> PluginCheck {
        let infos = self.plugin_infos();
        let mut check = PluginCheck::default();
        for (name, req) in &requires.plugins {
            let installed = infos.iter().find(|p| &p.name == name && p.active);
            if requires.part_of_graft(name) {
                if installed.is_some() {
                    check.satisfied.push(name.clone());
                }
                continue;
            }
            let pin = match req {
                PluginRequirement::Range(range) => {
                    if installed.is_some() {
                        check.satisfied.push(name.clone());
                    } else {
                        check.needs.push(PluginNeed {
                            name: name.clone(),
                            state: NeedState::Missing,
                            source: String::new(),
                            version: range.clone(),
                            commit: None,
                            url: None,
                            hash: None,
                            installed_version: None,
                            installed_commit: None,
                            in_store: false,
                            install: None,
                        });
                    }
                    continue;
                }
                PluginRequirement::Pinned(pin) => pin,
            };
            let need = |state, install: Option<String>, in_store| PluginNeed {
                name: name.clone(),
                state,
                source: pin.source.clone(),
                version: pin.version.clone(),
                commit: pin.commit.clone(),
                url: pin.url.clone(),
                hash: pin.hash.clone(),
                installed_version: installed.map(|p| {
                    p.source
                        .as_ref()
                        .and_then(|s| s.tag.clone().or(s.branch.clone()))
                        .unwrap_or_else(|| p.version.clone())
                }),
                installed_commit: installed
                    .and_then(|p| p.source.as_ref().and_then(|s| s.commit.clone())),
                in_store,
                install,
            };
            let git = (pin.source != "builtin" && pin.source != "local")
                .then(|| GitSource::parse_with_url(&pin.source, pin.url.as_deref()).ok())
                .flatten();
            let (Some(src), Some(commit)) = (git, pin.commit.as_deref()) else {
                // Built-in, local or unreadable: present is enough.
                match installed {
                    Some(_) => check.satisfied.push(name.clone()),
                    None => check.needs.push(need(NeedState::Missing, None, false)),
                }
                continue;
            };
            let same = installed.and_then(|p| p.source.as_ref()).is_some_and(|s| {
                s.commit.as_deref() == Some(commit)
                    && GitSource::parse(&s.location).is_ok_and(|g| g.id() == src.id())
                    // The commit says nothing about files that came out of a bundle: they are the same when their hash is.
                    && (s.bundle.is_none() || s.hash == pin.hash)
            });
            if same {
                check.satisfied.push(name.clone());
                continue;
            }
            let in_store = store::has(&self.config.data_dir, &src, commit);
            let cmd = format!("graft plugin add {}@{commit}", install_source(&src));
            check.needs.push(need(
                if installed.is_some() {
                    NeedState::Different
                } else {
                    NeedState::Missing
                },
                Some(cmd),
                in_store,
            ));
        }
        check
    }

    pub(crate) async fn graph_for(&self, src: &GraphSource) -> Result<GraphDoc> {
        match src {
            GraphSource::Graph { graph, .. } => Ok(graph.clone()),
            GraphSource::Doc { doc } => Ok(self.graph_of(doc)?.1),
            GraphSource::Recipe { slug } => Ok(self.recipe_graph(slug)?.0),
        }
    }

    /// The folder of the workflow `src`. One that is handed over whole, without its folder, may be open here.
    fn folder_of(&self, src: &GraphSource, graph: &GraphDoc) -> Option<PathBuf> {
        match src {
            GraphSource::Doc { doc } => self.doc_dir(doc),
            GraphSource::Graph { dir: Some(dir), .. } => std::path::absolute(dir).ok(),
            GraphSource::Graph { dir: None, .. } => self.list_docs().into_iter().find_map(|d| {
                let same = self
                    .graph_of(&d.doc)
                    .is_ok_and(|(_, open)| open.id == graph.id && open.requires == graph.requires);
                same.then(|| self.doc_dir(&d.doc)).flatten()
            }),
            GraphSource::Recipe { .. } => None,
        }
    }

    /// Installs every plugin a workflow needs, at the commit it records, from its repository (one question for all of
    /// them). One whose repository cannot be reached is asked about on its own when the workflow's bundle has a copy.
    pub(crate) async fn sync_plugins_req(&self, req: PluginSync) -> Result<SyncReport> {
        let graph = self.graph_for(&req.graph).await?;
        let check = self.check_requires(&graph.requires);
        let mut report = SyncReport::default();
        // What Graft cannot install from the workflow, with what the user can do.
        report.failed.extend(
            check
                .needs
                .iter()
                .filter(|n| n.install.is_none())
                .map(|n| (n.name.clone(), n.why_manual())),
        );
        let folder = self.folder_of(&req.graph, &graph);
        let (mut plans, mut copies) = (Vec::new(), Vec::new());
        for need in check.needs.iter().filter(|n| n.install.is_some()) {
            let src =
                GitSource::parse_with_url(&need.source, need.url.as_deref()).map_err(other)?;
            let install = GitInstall {
                src,
                version: Some(need.version.clone()),
                commit: need.commit.clone(),
                recorded_hash: need.hash.clone(),
                replace: true,
                pin: false,
            };
            let why = match self.plan_or_why(install.clone()).await? {
                Ok(p) => {
                    plans.push(p);
                    continue;
                }
                Err(why) => why,
            };
            let copy = match (&why, &folder) {
                (NoPlan::Unreachable(_), Some(folder)) => self.plan_copy(folder, install).await,
                _ => Ok(None),
            };
            match copy {
                Ok(Some(copy)) => copies.push((need.name.clone(), copy, why.to_string())),
                Ok(None) => report.failed.push((need.name.clone(), why.to_string())),
                Err(e) => report
                    .failed
                    .push((need.name.clone(), format!("{why}; {e}"))),
            }
        }
        let mut names = Vec::new();
        if !plans.is_empty() {
            self.consent(&req.origin, req.approved, &plans).await?;
            names = self.place(plans).await?.0;
        }
        for (name, planned, why) in copies {
            match self.install_copy(&req.origin, planned, &why).await {
                Ok(placed) => names.extend(placed),
                Err(e) => report.failed.push((name, format!("{why}; {e}"))),
            }
        }
        let infos = self.plugin_infos();
        report.installed = names
            .iter()
            .filter_map(|n| infos.iter().find(|p| &p.name == n).cloned())
            .collect();
        report.remaining = self.check_requires(&graph.requires);
        Ok(report)
    }

    async fn install_copy(
        &self,
        origin: &Origin,
        planned: Planned,
        why: &str,
    ) -> Result<Vec<String>> {
        if let Some(copy) = &planned.copy {
            self.consent_to_copy(origin, &planned, copy, why).await?;
        }
        Ok(self.place(vec![planned]).await?.0)
    }

    /// The vendored files of every git plugin the document pins: `(path inside the bundle, file)`.
    pub(crate) fn vendor_files(&self, requires: &Requires) -> Result<Vec<(String, PathBuf)>> {
        let mut files = Vec::new();
        for (name, req) in &requires.plugins {
            let Some(pin) = req.pin() else { continue };
            let (Ok(src), Some(commit)) = (
                GitSource::parse_with_url(&pin.source, pin.url.as_deref()),
                pin.commit.as_deref(),
            ) else {
                continue;
            };
            let Some(dir) = self.code_of(&src, commit, pin.hash.as_deref()) else {
                let short: String = commit.chars().take(12).collect();
                return Err(other(format!(
                    "{name} {} (commit {short}), which the workflow records, is not in the plugin store, so its source cannot be vendored: `graft plugin sync <workflow>` fetches it (or export without vendoring)",
                    pin.version
                )));
            };
            let rel = src.named_rel(commit);
            let prefix = std::iter::once(VENDOR_DIR.to_owned())
                .chain(
                    rel.components()
                        .map(|c| c.as_os_str().to_string_lossy().into_owned()),
                )
                .collect::<Vec<_>>()
                .join("/");
            walk(&dir, &dir, &prefix, &mut files)
                .map_err(|e| crate::util::io_err(dir.display(), e))?;
        }
        Ok(files)
    }

    /// Where the code a workflow records lies here: out of a bundle under its hash, else in the store.
    fn code_of(&self, src: &GitSource, commit: &str, hash: Option<&str>) -> Option<PathBuf> {
        let data = &self.config.data_dir;
        let of_bundle = hash.and_then(|h| store::bundle_dir(data, h));
        let before = store::store_root(data).join(src.named_rel(commit));
        let places = [Some(store::entry_dir(data, src, commit)), Some(before)];
        let mut places = of_bundle.into_iter().chain(places.into_iter().flatten());
        places.find(|dir| dir.is_dir())
    }
}

fn walk(
    root: &Path,
    dir: &Path,
    prefix: &str,
    out: &mut Vec<(String, PathBuf)>,
) -> std::io::Result<()> {
    let mut entries: Vec<_> = std::fs::read_dir(dir)?.flatten().collect();
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        let ty = entry.file_type()?;
        if ty.is_dir() {
            if name != "__pycache__" {
                walk(root, &path, prefix, out)?;
            }
        } else if ty.is_file() && !name.ends_with(".pyc") {
            let rel = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("/");
            out.push((format!("{prefix}/{rel}"), path));
        }
    }
    Ok(())
}
