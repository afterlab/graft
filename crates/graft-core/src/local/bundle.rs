//! Export and import of portable workflow bundles ([`crate::bundle`]).

use super::{
    LocalEngine,
    portable::{file_name, store_path},
};
use crate::{
    CoreError, DocId, DocSource, Result,
    bundle::{self, BundleFile, BundleReport},
    util::{io_err, other},
};
use graft_graph::{Diagnostics, Severity, file_sites, rewrite_in_place};
use graft_types::FileRef;
use std::path::{Path, PathBuf};

impl LocalEngine {
    /// "Export workflow": the document plus every input file it names, into `target` (a `.zip` or a
    /// new folder). Refused with `file.missing` diagnostics when an input cannot be found.
    pub(crate) fn export_bundle(&self, doc: &DocId, target: &Path) -> Result<BundleReport> {
        self.export_bundle_with(doc, target, &crate::ExportOptions::default())
    }

    /// [`Self::export_bundle`]; `vendor_plugins` also puts the source of every git plugin the
    /// workflow pins into the bundle (`plugins/<host>/<path>@<commit>/`), at the commit it records.
    /// Either way the document records the plugins it uses (source, version, commit): what it
    /// recorded already stays, whatever is installed now; a plugin it does not record yet is recorded
    /// as installed.
    pub(crate) fn export_bundle_with(
        &self,
        doc: &DocId,
        target: &Path,
        opts: &crate::ExportOptions,
    ) -> Result<BundleReport> {
        let (_, mut graph) = self.graph_of(doc)?;
        graph.requires = self.requires_kept(&graph);
        let dir = self.doc_dir(doc);
        let missing: Vec<_> = self
            .file_diagnostics(&graph, dir.as_deref())
            .into_iter()
            .filter(|d| d.code == "file.missing")
            .collect();
        if !missing.is_empty() {
            return Err(CoreError::Invalid {
                diagnostics: Diagnostics(missing),
            });
        }
        let (mut changes, mut files, mut report) =
            (Vec::new(), Vec::<(String, PathBuf)>::new(), Vec::new());
        for site in file_sites(&graph, &*self.specs(), &*self.model_types()) {
            let src = self
                .find_input(&site.file, dir.as_deref())
                .ok_or_else(|| other(format!("{} vanished", site.file.path)))?;
            let sha = self.sha_of(&src)?;
            let rel = store_path(&sha, &file_name(&src.to_string_lossy()));
            if !files.iter().any(|(r, _)| *r == rel) {
                let bytes = std::fs::metadata(&src).map_or(0, |m| m.len());
                report.push(BundleFile {
                    path: rel.clone(),
                    sha256: sha.clone(),
                    bytes,
                });
                files.push((rel.clone(), src));
            }
            changes.push((
                site,
                FileRef {
                    path: rel,
                    sha256: Some(sha),
                },
            ));
        }
        rewrite_in_place(&mut graph, &changes);
        let mut plugins = Vec::new();
        if opts.vendor_plugins {
            files.extend(self.vendor_files(&graph.requires)?);
            for (name, req) in &graph.requires.plugins {
                if let Some(pin) = req.pin().filter(|p| p.commit.is_some()) {
                    plugins.push(format!(
                        "{name} {} {} {}",
                        pin.source,
                        pin.version,
                        pin.commit.as_deref().unwrap_or_default()
                    ));
                }
            }
        }
        let target = std::path::absolute(target).map_err(|e| io_err(target.display(), e))?;
        let doc = graph.to_json_pretty();
        bundle::write(&target, &doc, &files).map_err(|e| io_err(target.display(), e))?;
        let sha = {
            use sha2::Digest;
            graft_types::Sha256::new(format!("{:x}", sha2::Sha256::digest(doc.as_bytes())))
        };
        report.insert(
            0,
            BundleFile {
                path: bundle::BUNDLE_DOC.to_owned(),
                sha256: sha,
                bytes: doc.len() as u64,
            },
        );
        let bytes = report.iter().map(|f| f.bytes).sum();
        Ok(BundleReport {
            path: target,
            files: report,
            bytes,
            plugins,
        })
    }

    /// Opens a bundle: a folder opens its `workflow.graft` in place; a zip is unpacked first
    /// (into `dest`, or a new folder named after it next to it). Inputs whose content no longer
    /// matches their hash are logged and reported by `validate` (`file.hash_changed`).
    pub(crate) fn import_bundle(&self, path: &Path, dest: Option<PathBuf>) -> Result<DocId> {
        let doc_path = if path.is_dir() {
            // A folder of the first releases holds an older document name.
            graft_types::docfile::bundle_doc_in(path)
        } else if bundle::is_zip(path) {
            let dest = dest.unwrap_or_else(|| bundle::default_dest(path));
            bundle::unpack(path, &dest).map_err(|e| io_err(path.display(), e))?
        } else {
            return Err(other(format!(
                "{} is neither a bundle folder nor a .zip",
                path.display()
            )));
        };
        let id = self.open(DocSource::Path {
            path: doc_path.clone(),
        })?;
        let (_, graph) = self.graph_of(&id)?;
        if let Some(dir) = doc_path.parent() {
            self.adopt_vendored(dir, &graph.requires);
        }
        for d in self
            .file_diagnostics(&graph, doc_path.parent())
            .iter()
            .filter(|d| d.severity >= Severity::Warning)
        {
            tracing::warn!("{}: {}", doc_path.display(), d.message);
        }
        Ok(id)
    }
}
