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
use graft_graph::{Diagnostics, GraphDoc, Severity, file_sites, rewrite_in_place};
use graft_types::{FileRef, FileState, Reach, Sha256};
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
        let (_, graph) = self.graph_of(doc)?;
        let dir = self.doc_dir(doc);
        self.export_graph(graph, dir.as_deref(), target, opts)
    }

    /// [`Self::export_bundle_with`] of a workflow as the window has it, whose file lies in `dir`.
    pub fn export_graph(
        &self,
        mut graph: GraphDoc,
        dir: Option<&Path>,
        target: &Path,
        opts: &crate::ExportOptions,
    ) -> Result<BundleReport> {
        graph.drop_unused_assets();
        graph.requires = self.requires_kept(&graph);
        // What was chosen in an open document of it a moment ago counts.
        for doc in self.document_ids() {
            if self.with_session(&doc, |s| s.snapshot().id == graph.id) == Some(true) {
                self.reach_of(&doc);
            }
        }
        let reach = self.reach(&graph.id, dir);
        let reach = reach.as_deref();
        let missing: Vec<_> = self
            .file_diagnostics(&graph, dir, reach)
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
                .find_input(&site.file, dir, reach)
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
        let assets = self.pack_assets(&mut graph.assets, opts, dir, reach)?;
        for (rel, src, sha256) in assets {
            if !files.iter().any(|(r, _)| *r == rel) {
                let bytes = std::fs::metadata(&src).map_or(0, |m| m.len());
                report.push(BundleFile {
                    path: rel.clone(),
                    sha256,
                    bytes,
                });
                files.push((rel, src));
            }
        }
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

    /// The table of assets as it travels: with their files (and where each goes in the bundle), their words and what is
    /// known of their LoRAs, or with nothing but name, identity, version, type, labels and hashes.
    fn pack_assets(
        &self,
        table: &mut graft_graph::assets::AssetTable,
        opts: &crate::ExportOptions,
        dir: Option<&Path>,
        reach: Option<&Reach>,
    ) -> Result<Vec<(String, PathBuf, Sha256)>> {
        let mut files = Vec::new();
        if table.is_empty() {
            return Ok(files);
        }
        let names: Vec<String> = table.keys().map(|n| format!("@{n}")).collect();
        let names = names.join(", ");
        let Some(include) = opts.assets else {
            return Err(other(format!(
                "this workflow uses assets ({names}). Say whether their files go along: include them, or leave them out, and \
                 then only names and fingerprints travel"
            )));
        };
        for (name, binding) in table.iter_mut() {
            let asset = self.asset_library().get(&binding.id);
            if !include || opts.leave_assets.contains(name) {
                for f in &mut binding.files {
                    f.path = None;
                    f.extra.remove("said");
                }
                (binding.called, binding.description) = (None, None);
                binding.loras.clear();
                continue;
            }
            let versions = || asset.iter().flat_map(|a| &a.versions);
            for file in &mut binding.files {
                let known = versions()
                    .flat_map(|v| &v.files)
                    .find(|f| f.sha256 == file.sha256);
                let brought = file.path.as_ref().and_then(|path| {
                    let file = FileRef {
                        path: path.clone(),
                        sha256: None,
                    };
                    self.find_input(&file, dir, reach)
                });
                let src = match known.map(|f| self.asset_library().file_state(f)) {
                    Some(FileState::Ready { path }) => path,
                    _ => brought.ok_or_else(|| {
                        other(format!(
                            "@{name}: the file of {} is not where it was, or was changed. Find it in Assets, or export \
                             without the assets",
                            file.label
                        ))
                    })?,
                };
                if let Some(said) = known.and_then(|f| f.said.clone()) {
                    file.extra.insert("said".into(), said.into());
                }
                let ending = src.extension().map(|e| e.to_string_lossy().to_lowercase());
                let ending = ending.map(|e| format!(".{e}")).unwrap_or_default();
                let to = file_name(&format!("{name}-{}{ending}", file.label));
                let rel = store_path(&file.sha256, &to);
                file.path = Some(rel.clone());
                files.push((rel, src, file.sha256.clone()));
            }
            if let Some(v) = versions().find(|v| v.n == binding.version) {
                binding.called = Some(v.called.clone());
                binding.description = Some(v.description.clone());
                binding.loras = v.loras.clone();
            }
        }
        Ok(files)
    }

    /// Opens a bundle: a folder opens its `workflow.graft` in place; a zip is unpacked first
    /// (into `dest`, or a new folder named after it next to it). Inputs whose content no longer
    /// matches their hash are logged and reported by `validate` (`file.hash_changed`). Plugin sources it brings stay beside
    /// the workflow; nothing of them is installed or goes into the plugin store.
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
        for d in self
            .file_diagnostics(&graph, doc_path.parent(), self.reach_of(&id).as_deref())
            .iter()
            .filter(|d| d.severity >= Severity::Warning)
        {
            tracing::warn!("{}: {}", doc_path.display(), d.message);
        }
        Ok(id)
    }
}
