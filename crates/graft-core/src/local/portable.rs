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
use graft_types::{FileRef, InPortRef, Sha256};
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
    /// document's folder, else under the engine's shared inputs folder (documents without a folder).
    pub(crate) fn find_input(&self, file: &FileRef, doc_dir: Option<&Path>) -> Option<PathBuf> {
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
        candidates.into_iter().find(|p| p.is_file())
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
    ) -> Result<(Vec<(FileSite, FileRef)>, Vec<FileSite>)> {
        let (mut changes, mut missing) = (Vec::new(), Vec::new());
        for site in file_sites(doc, &*self.specs(), &*self.model_types()) {
            let new = match self
                .find_input(&site.file, old_dir)
                .or_else(|| self.find_input(&site.file, Some(doc_dir)))
            {
                Some(src) => self.store_input(&src, doc_dir)?,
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
    ) -> Result<Vec<EditOp>> {
        let mut named = Vec::new();
        for (name, binding) in &doc.assets {
            let mut new = binding.clone();
            for path in new.files.iter_mut().filter_map(|f| f.path.as_mut()) {
                let src = PathBuf::from(&*path);
                if src.is_absolute() && src.is_file() {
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
            if src.is_file() && !dest.is_file() {
                copy_whole(&src, &dest)?;
            }
        }
        Ok(named)
    }

    /// A copy of the file a missing input names, in the document's input store: by hash (its store
    /// folder), else by file name.
    fn candidate(&self, file: &FileRef, doc_dir: &Path) -> Option<FileRef> {
        let name = file_name(&file.path);
        if let Some(sha) = &file.sha256 {
            let rel = store_path(sha, &name);
            if (FileRef {
                path: rel.clone(),
                sha256: None,
            })
            .resolve_in(doc_dir)
            .is_file()
            {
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
                .filter(|p| p.is_dir()),
        );
        let hit = dirs
            .into_iter()
            .map(|d| d.join(&name))
            .find(|p| p.is_file())?;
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
    ) -> Vec<Diagnostic> {
        let mut out = Vec::new();
        for site in file_sites(doc, &*self.specs(), &*self.model_types()) {
            let diag = |severity, code: &str, message: String, hint: &str| Diagnostic {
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
            match self.find_input(&site.file, doc_dir) {
                None => {
                    let mut d = diag(
                        Severity::Warning,
                        "file.missing",
                        format!("{}: input file {} is missing", site.label(), site.file.path),
                        "Locate the file",
                    );
                    if let Some(found) = doc_dir.and_then(|dir| self.candidate(&site.file, dir)) {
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
    /// itself at once; an unsaved one keeps the absolute path until it is saved.
    pub(crate) fn locate_input(
        &self,
        doc: &DocId,
        target: &FileTarget,
        picked: &Path,
        origin: Origin,
    ) -> Result<Applied> {
        let (revision, graph) = self.graph_of(doc)?;
        let site = file_sites(&graph, &*self.specs(), &*self.model_types())
            .into_iter()
            .find(|s| s.scope == target.scope && s.to == target.to && s.index == target.index)
            .ok_or_else(|| other(format!("{} is not a file input", target.to)))?;
        let new = match self.doc_dir(doc) {
            Some(dir) => self.store_input(picked, &dir)?,
            None => {
                let abs = std::path::absolute(picked).map_err(|e| io_err(picked.display(), e))?;
                FileRef {
                    path: abs.to_string_lossy().into_owned(),
                    sha256: Some(self.sha_of(&abs)?),
                }
            }
        };
        let label = format!("Locate {}", file_name(&new.path));
        let tx = Transaction {
            ops: rewrite_ops(&graph, &[(site, new)]),
            label: Some(label),
            coalesce: None,
        };
        self.edit(doc, tx, Some(revision), origin)
    }
}
