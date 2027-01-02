//! Portable documents (Linux <-> Windows): a saved document names its input files relative to its
//! own folder, with `/` separators and their SHA-256. Saving copies inputs that live elsewhere into a
//! content-addressed store next to the document (`inputs/<hash prefix>/<name>`); opening resolves
//! them against the document's folder; a file that cannot be found is `file.missing` with a Locate
//! action. Models are never copied: they stay hash references resolved by the registry.

use super::LocalEngine;
use crate::{
    DocId, Result,
    util::{io_err, other},
};
use graft_graph::{
    Applied, Diagnostic, EditOp, FileSite, GraphDoc, Origin, Scope, Severity, Transaction,
    file_sites, rewrite_ops,
};
use graft_types::{FileRef, InPortRef, Reach, Sha256, reach::OUTSIDE};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// The folder next to a document that holds the inputs copied into it.
pub(crate) const INPUTS_DIR: &str = "inputs";

/// One `File` constant of a node input, the target of a Locate.
#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FileTarget {
    pub scope: Scope,
    pub to: InPortRef,
    /// The element, when the input holds a list of files.
    #[serde(default)]
    pub index: Option<usize>,
}

/// `inputs/<first 16 hex digits of the hash>/<file name>`: two inputs with one name never collide,
/// and one file is stored once however often it is used.
pub(crate) fn store_path(sha: &Sha256, name: &str) -> String {
    let prefix: String = sha.as_str().chars().take(16).collect();
    format!("{INPUTS_DIR}/{prefix}/{name}")
}

/// The last component of a path written on any platform, safe as a file name everywhere.
pub fn file_name(path: &str) -> String {
    let last = FileRef::portable_path(path)
        .rsplit('/')
        .next()
        .unwrap_or_default()
        .to_owned();
    let clean: String = last
        .chars()
        .map(|c| {
            if c.is_control() || r#"<>:"|?*"#.contains(c) {
                '_'
            } else {
                c
            }
        })
        .collect();
    let clean = clean.trim_matches([' ', '.']).to_owned();
    if clean.is_empty() {
        "input".to_owned()
    } else {
        clean
    }
}

/// `path` relative to `dir` with `/` separators, when it lies inside it.
fn relative_inside(dir: &Path, path: &Path) -> Option<String> {
    let (dir, path) = (dir.canonicalize().ok()?, path.canonicalize().ok()?);
    let rel = path.strip_prefix(&dir).ok()?;
    let parts: Option<Vec<&str>> = rel.components().map(|c| c.as_os_str().to_str()).collect();
    let rel = parts?.join("/");
    FileRef::is_portable(&rel).then_some(rel)
}

/// A copy that is there whole or not at all.
fn copy_whole(src: &Path, dest: &Path) -> Result<()> {
    let parent = dest.parent().unwrap_or(dest);
    std::fs::create_dir_all(parent).map_err(|e| io_err(parent.display(), e))?;
    let tmp = dest.with_extension("graft-copy");
    std::fs::copy(src, &tmp)
        // Retried on Windows: a scanner reads a freshly copied file before it can be renamed.
        .and_then(|_| graft_types::fs_util::rename(&tmp, dest))
        .map(drop)
        .map_err(|e| io_err(dest.display(), e))
}

impl LocalEngine {
    /// Where an input file is on this machine: an absolute path as given; a relative one under the
    /// document's folder, else under the engine's shared inputs folder (documents without a folder). One that `reach` does
    /// not hold is not looked for.
    pub(crate) fn find_input(
        &self,
        file: &FileRef,
        doc_dir: Option<&Path>,
        reach: Option<&Reach>,
    ) -> Option<PathBuf> {
        let fallback = self.config.data_dir.join(INPUTS_DIR);
        let candidates: Vec<PathBuf> = if Path::new(&file.path).is_absolute() {
            vec![PathBuf::from(&file.path)]
        } else {
            doc_dir
                .into_iter()
                .chain([fallback.as_path()])
                .map(|d| file.resolve_in(d))
                .collect()
        };
        candidates
            .into_iter()
            .filter(|p| reach.is_none_or(|r| r.allows(p)))
            .find(|p| self.file_hashes.is_file(p))
    }

    pub(crate) fn sha_of(&self, path: &Path) -> Result<Sha256> {
        let probe = FileRef {
            path: path.to_string_lossy().into_owned(),
            sha256: None,
        };
        self.file_hashes
            .hash_of(&probe)
            .map_err(|e| other(format!("{}: {e}", path.display())))
    }

    /// The portable reference to `src` for a document in `doc_dir`: relative when the file is inside
    /// the folder already, else copied into the input store first.
    pub(crate) fn store_input(&self, src: &Path, doc_dir: &Path) -> Result<FileRef> {
        let sha = self.sha_of(src)?;
        if let Some(rel) = relative_inside(doc_dir, src) {
            return Ok(FileRef {
                path: rel,
                sha256: Some(sha),
            });
        }
        let rel = store_path(&sha, &file_name(&src.to_string_lossy()));
        let dest = FileRef {
            path: rel.clone(),
            sha256: None,
        }
        .resolve_in(doc_dir);
        if !(dest.is_file() && self.sha_of(&dest).is_ok_and(|s| s == sha)) {
            copy_whole(src, &dest)?;
        }
        Ok(FileRef {
            path: rel,
            sha256: Some(sha),
        })
    }

    /// What saving `doc` into `doc_dir` changes: every input that can be found becomes a portable
    /// reference (copied when needed); one that cannot keeps a portable name and its hash so Locate
    /// can find it later. Returns the changes and the inputs that are missing.
    pub(crate) fn collect_inputs(
        &self,
        doc: &GraphDoc,
        doc_dir: &Path,
        old_dir: Option<&Path>,
        reach: Option<&Reach>,
    ) -> Result<(Vec<(FileSite, FileRef)>, Vec<FileSite>)> {
        let (mut changes, mut missing) = (Vec::new(), Vec::new());
        // The folder it is saved into is its own now.
        let new = reach.map(|r| r.clone().with([doc_dir.to_owned()]));
        for site in file_sites(doc, &*self.specs(), &*self.model_types()) {
            let new = match self
                .find_input(&site.file, old_dir, reach)
                .or_else(|| self.find_input(&site.file, Some(doc_dir), new.as_ref()))
            {
                Some(src) => {
                    let stored = self.store_input(&src, doc_dir)?;
                    // What its user chose stays chosen where the copy lies.
                    if reach.is_some_and(|r| r.chose(&src)) {
                        let copy = [stored.resolve_in(doc_dir)].into();
                        let place = super::elsewhere::place(&site.scope, &site.to);
                        self.publish_trust().grant(&doc.id, &place, &copy, None);
                    }
                    stored
                }
                None => {
                    missing.push(site.clone());
                    let path = FileRef::portable_path(&site.file.path);
                    let path = if FileRef::is_portable(&path) {
                        path
                    } else {
                        format!("{INPUTS_DIR}/{}", file_name(&site.file.path))
                    };
                    FileRef {
                        path,
                        sha256: site.file.sha256.clone(),
                    }
                }
            };
            if new != site.file {
                changes.push((site, new));
            }
        }
        Ok((changes, missing))
    }

    /// Files of assets that the workflow brings along (`graft_types::BoundFile::path`) go with it into another folder, to
    /// the same place there. Those a copy names in full ([`graft_graph::name_inputs_in_full`]) are put into the input store
    /// beside it: the edits that name them there.
    pub(crate) fn take_assets_along(
        &self,
        doc: &GraphDoc,
        doc_dir: &Path,
        old_dir: Option<&Path>,
        reach: Option<&Reach>,
    ) -> Result<Vec<EditOp>> {
        let allowed = |path: &Path| reach.is_none_or(|r| r.allows(path));
        let mut named = Vec::new();
        for (name, binding) in &doc.assets {
            let mut new = binding.clone();
            for path in new.files.iter_mut().filter_map(|f| f.path.as_mut()) {
                let src = PathBuf::from(&*path);
                if src.is_absolute() && allowed(&src) && self.file_hashes.is_file(&src) {
                    *path = self.store_input(&src, doc_dir)?.path;
                }
            }
            if new != *binding {
                named.push(EditOp::BindAsset {
                    name: name.clone(),
                    id: new.id.clone(),
                    version: new.version,
                    asset: Some(new),
                });
            }
        }
        let Some(old_dir) = old_dir.filter(|d| *d != doc_dir) else {
            return Ok(named);
        };
        let files = doc.assets.values().flat_map(|a| &a.files);
        for path in files.filter_map(|f| f.path.as_ref()) {
            if !FileRef::is_portable(path) {
                continue;
            }
            let file = FileRef {
                path: path.clone(),
                sha256: None,
            };
            let (src, dest) = (file.resolve_in(old_dir), file.resolve_in(doc_dir));
            if allowed(&src) && self.file_hashes.is_file(&src) && !dest.is_file() {
                copy_whole(&src, &dest)?;
            }
        }
        Ok(named)
    }

    /// A copy of the file a missing input names, in the document's input store: by hash (its store
    /// folder), else by file name.
    fn candidate(&self, file: &FileRef, doc_dir: &Path, reach: Option<&Reach>) -> Option<FileRef> {
        let allowed = |path: &Path| reach.is_none_or(|r| r.allows(path));
        let name = file_name(&file.path);
        if let Some(sha) = &file.sha256 {
            let rel = store_path(sha, &name);
            let stored = FileRef {
                path: rel.clone(),
                sha256: None,
            };
            let stored = stored.resolve_in(doc_dir);
            if allowed(&stored) && self.file_hashes.is_file(&stored) {
                return Some(FileRef {
                    path: rel,
                    sha256: Some(sha.clone()),
                });
            }
        }
        let store = doc_dir.join(INPUTS_DIR);
        let mut dirs = vec![store.clone()];
        dirs.extend(
            std::fs::read_dir(&store)
                .ok()?
                .flatten()
                .map(|e| e.path())
                .filter(|p| allowed(p) && p.is_dir()),
        );
        let hit = dirs
            .into_iter()
            .map(|d| d.join(&name))
            .find(|p| allowed(p) && self.file_hashes.is_file(p))?;
        let rel = relative_inside(doc_dir, &hit)?;
        Some(FileRef {
            path: rel,
            sha256: self.sha_of(&hit).ok(),
        })
    }

    /// `file.missing` (with a fix when a copy is found next to the document) and `file.hash_changed`
    /// for the inputs of a document in `doc_dir`.
    pub(crate) fn file_diagnostics(
        &self,
        doc: &GraphDoc,
        doc_dir: Option<&Path>,
        reach: Option<&Reach>,
    ) -> Vec<Diagnostic> {
        let mut out = Vec::new();
        let found_at =
            |site: &FileSite, severity, code: &str, message: String, hint: &str| Diagnostic {
                severity,
                code: code.to_owned(),
                message,
                scope: site.scope.clone(),
                node: Some(site.to.node.clone()),
                port: Some(site.to.port.clone()),
                port_label: None,
                hint: Some(hint.to_owned()),
                fix: None,
                download: None,
                id: None,
            };
        // Folders and fonts a workflow from elsewhere names outside its own.
        for site in reach.map(|_| self.path_sites(doc)).unwrap_or_default() {
            let spec = doc.node(&site.scope, &site.to.node);
            let spec = spec.and_then(|n| self.specs().spec(&n.ty));
            let refused = reach
                .zip(spec)
                .is_some_and(|(r, spec)| r.refuses(&spec, &site.to.port, &site.file.path, doc_dir));
            if refused {
                let why = format!("{}: {} {OUTSIDE}", site.label(), site.file.path.trim());
                let hint = "Choose the folder";
                out.push(found_at(
                    &site,
                    Severity::Warning,
                    "file.missing",
                    why,
                    hint,
                ));
            }
        }
        for site in file_sites(doc, &*self.specs(), &*self.model_types()) {
            let diag = |severity, code: &str, message: String, hint: &str| {
                found_at(&site, severity, code, message, hint)
            };
            match self.find_input(&site.file, doc_dir, reach) {
                None => {
                    let whole = site.file.resolve_in(doc_dir.unwrap_or(Path::new("")));
                    let inside =
                        match FileRef::is_portable(&FileRef::portable_path(&site.file.path)) {
                            true => doc_dir.is_none() || reach.is_none_or(|r| r.allows(&whole)),
                            false => reach.is_none_or(|r| r.allows(&whole)),
                        };
                    let why = match inside {
                        true => format!("input file {} is missing", site.file.path),
                        false => {
                            let why = reach.map_or(OUTSIDE, |r| r.why_not(&whole));
                            format!("{} {why}", site.file.path)
                        }
                    };
                    let mut d = diag(
                        Severity::Warning,
                        "file.missing",
                        format!("{}: {why}", site.label()),
                        "Locate the file",
                    );
                    let near = doc_dir.and_then(|dir| self.candidate(&site.file, dir, reach));
                    if let Some(found) = near {
                        let label = format!("Use {}", found.path);
                        d.fix = Some(Transaction {
                            ops: rewrite_ops(doc, &[(site.clone(), found)]),
                            label: Some(label),
                            coalesce: None,
                        });
                    }
                    out.push(d);
                }
                Some(path) => {
                    if let (Some(want), Ok(have)) = (&site.file.sha256, self.sha_of(&path))
                        && *want != have
                    {
                        let message = format!(
                            "{}: {} has different content than when it was added",
                            site.label(),
                            site.file.path
                        );
                        out.push(diag(
                            Severity::Warning,
                            "file.hash_changed",
                            message,
                            "Locate the original file, or keep this one",
                        ));
                    }
                }
            }
        }
        out
    }

    /// The folder a document's relative inputs resolve against (its file's folder).
    pub(crate) fn doc_dir(&self, doc: &DocId) -> Option<PathBuf> {
        self.with_session(doc, |s| {
            s.path().and_then(|p| p.parent()).map(PathBuf::from)
        })
        .flatten()
    }

    /// "Locate": points a `File` input at a file the user picked. A saved document stores it next to
    /// itself at once; an unsaved one keeps the absolute path until it is saved. An input that names a folder takes the
    /// picked folder where it is. A workflow from elsewhere may read what was picked from now on.
    pub(crate) fn locate_input(
        &self,
        doc: &DocId,
        target: &FileTarget,
        picked: &Path,
        origin: Origin,
    ) -> Result<Applied> {
        let (revision, graph) = self.graph_of(doc)?;
        let abs = std::path::absolute(picked).map_err(|e| io_err(picked.display(), e))?;
        // `copy`: where the workflow has it from now on.
        let chosen = |copy: Option<PathBuf>| {
            let place = super::elsewhere::place(&target.scope, &target.to);
            let chosen = copy.into_iter().chain([abs.clone()]).collect();
            self.publish_trust().grant(&graph.id, &place, &chosen, None);
        };
        let of = |s: &FileSite| s.scope == target.scope && s.to == target.to;
        if let Some(site) = self.path_sites(&graph).into_iter().find(of) {
            let dir = self.doc_dir(doc);
            let inside = dir.as_deref().and_then(|dir| relative_inside(dir, &abs));
            let text = inside.unwrap_or_else(|| abs.to_string_lossy().into_owned());
            let tx = Transaction {
                ops: vec![EditOp::SetInput {
                    scope: site.scope,
                    to: site.to,
                    value: text.into(),
                }],
                label: Some(format!("Locate {}", file_name(&abs.to_string_lossy()))),
                coalesce: None,
            };
            chosen(None);
            return self.edit(doc, tx, Some(revision), origin);
        }
        let site = file_sites(&graph, &*self.specs(), &*self.model_types())
            .into_iter()
            .find(|s| s.scope == target.scope && s.to == target.to && s.index == target.index)
            .ok_or_else(|| other(format!("{} is not a file input", target.to)))?;
        let new = match self.doc_dir(doc) {
            Some(dir) => self.store_input(picked, &dir)?,
            None => FileRef {
                path: abs.to_string_lossy().into_owned(),
                sha256: Some(self.sha_of(&abs)?),
            },
        };
        chosen(self.doc_dir(doc).map(|dir| new.resolve_in(&dir)));
        let label = format!("Locate {}", file_name(&new.path));
        let tx = Transaction {
            ops: rewrite_ops(&graph, &[(site, new)]),
            label: Some(label),
            coalesce: None,
        };
        self.edit(doc, tx, Some(revision), origin)
    }
}
