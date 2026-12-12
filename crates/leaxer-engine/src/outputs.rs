//! Output records: every file an output node produced (`File` values, also inside lists), with its
//! size, dimensions and sidecar manifest path. A fresh PNG that lacks the `leaxer.manifest` /
//! `leaxer.graph` chunks gets them embedded (core `SaveImage` writes them itself).

use crate::{exec::{JobCtx, Outs}, jobs::*, manifest::*, png_meta, value::{Val, Value}};
use leaxer_compile::PlanNode;
use leaxer_protocol::ValueRepr;
use leaxer_types::{ConstValue, Type, TypeExpr};
use serde_json::Value as Json;
use std::path::{Path, PathBuf};

const OCTET: &str = "application/octet-stream";

/// One output file: path, concrete mime, the file metadata the producer gave (`FileValue.meta`).
struct Found {
    path: PathBuf,
    mime: String,
    meta: Json,
}

/// A declared mime that names one type (`image/png`), not a pattern (`video/*`).
fn concrete(mime: &str) -> Option<&str> {
    (!mime.contains('*')).then_some(mime)
}

/// The `File` mime a port declares, also inside a list (`List<File<image/png>>`).
fn declared_mime(ty: Option<&Type>) -> Option<String> {
    match ty? {
        Type::File(m) => Some(m.as_str().to_owned()),
        Type::List(e) => declared_mime(Some(e)),
        _ => None,
    }
}

fn files(v: &Value, declared: Option<&str>, out: &mut Vec<Found>) {
    match &v.v {
        Val::Worker { desc, .. } => {
            if let ValueRepr::File { path, meta, .. } = &desc.repr {
                let own = match &desc.ty {
                    Type::File(m) => Some(m.as_str()),
                    _ => None,
                };
                // The producer's concrete mime wins over the declared pattern (`File<video/*>` → `video/mp4`).
                let mime = meta.get("mime").and_then(Json::as_str).or_else(|| own.and_then(concrete)).or(declared.and_then(concrete)).unwrap_or(OCTET);
                out.push(Found { path: PathBuf::from(path), mime: mime.to_owned(), meta: meta.clone() });
            }
        }
        // A Rust node's file (PreviewText, PreviewAny): typed by the port.
        Val::Const(ConstValue::File(f)) => out.push(Found { path: PathBuf::from(&f.path), mime: declared.and_then(concrete).unwrap_or(OCTET).to_owned(), meta: Json::Null }),
        Val::List(items) => items.iter().for_each(|i| files(i, declared, out)),
        _ => {}
    }
}

fn meta_u32(meta: &Json, key: &str) -> Option<u32> {
    meta.get(key).and_then(Json::as_u64).and_then(|n| u32::try_from(n).ok())
}

/// Records the files of an output node and announces them (`node_outputs`) at once, so inline previews
/// update before the job ends; `fresh` is false for a cache hit (the file exists already).
pub(crate) fn record(job: &JobCtx, n: &PlanNode, node: &str, outs: &Outs, fresh: bool) {
    let mut recorded = Vec::new();
    for (port, v) in outs {
        let ty = n.spec.outputs.iter().find(|o| &o.name == port).and_then(|o| match &o.ty {
            TypeExpr::Concrete(t) => Some(t.clone()),
            _ => None,
        });
        let declared = declared_mime(ty.as_ref());
        let mut found = Vec::new();
        files(v, declared.as_deref(), &mut found);
        for (index, Found { path, mime, meta }) in found.into_iter().enumerate() {
            if fresh && mime == "image/png" {
                embed(job, node, &path);
            }
            let bytes = std::fs::metadata(&path).map_or(0, |m| m.len());
            let (width, height) = match (meta_u32(&meta, "width"), meta_u32(&meta, "height")) {
                (Some(w), Some(h)) => (Some(w), Some(h)),
                _ if mime == "image/png" => png_meta::dimensions(&path).map_or((None, None), |(w, h)| (Some(w), Some(h))),
                _ => (None, None),
            };
            let duration_ms = meta.get("duration_ms").and_then(Json::as_u64);
            let kind = if path.starts_with(&job.rt.config.temp_dir) { OutputKind::Preview } else { OutputKind::Saved };
            let rec = OutputRecord {
                job: job.id().clone(),
                node: node.to_owned(),
                port: port.as_str().to_owned(),
                index: index as u32,
                manifest: sidecar_path(&path),
                path,
                mime,
                bytes,
                width,
                height,
                duration_ms,
                kind,
                meta,
            };
            recorded.push(rec.clone());
            crate::lock(&job.outputs).push((rec, fresh));
        }
    }
    if !recorded.is_empty() {
        job.emit(RunEvent::NodeOutputs { job: job.id().clone(), node: node.to_owned(), outputs: recorded });
    }
}

fn embed(job: &JobCtx, node: &str, path: &Path) {
    match png_meta::read_text_chunks(path) {
        Ok(t) if t.contains_key(PNG_KEY_MANIFEST) => {}
        Ok(_) => {
            let manifest = serde_json::to_string(&*crate::lock(&job.manifest)).unwrap_or_default();
            if let Err(e) = png_meta::embed(path, &[(PNG_KEY_MANIFEST, &manifest), (PNG_KEY_GRAPH, &job.graph_json)]) {
                job.log("warning", node, format!("could not embed the manifest into {}: {e}", path.display()));
            }
        }
        Err(e) => job.log("warning", node, format!("{} is not a readable PNG: {e}", path.display())),
    }
}

/// SHA-256 of a file, hex.
pub(crate) fn sha256_file(path: &Path) -> std::io::Result<String> {
    use sha2::Digest;
    let mut h = sha2::Sha256::new();
    let mut f = std::fs::File::open(path)?;
    std::io::copy(&mut f, &mut h)?;
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// At the end of a job: output hashes and timings into the manifest, sidecars for fresh outputs.
pub(crate) fn finish(job: &JobCtx) -> Vec<OutputRecord> {
    let outs: Vec<(OutputRecord, bool)> = crate::lock(&job.outputs).clone();
    let mut m = crate::lock(&job.manifest).clone();
    m.timings.total_ms = job.started.elapsed().as_millis() as u64;
    for (rec, _) in &outs {
        let sha256 = sha256_file(&rec.path).unwrap_or_default();
        let file = rec.path.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default();
        m.outputs.push(OutputEntry { node: rec.node.clone(), port: rec.port.clone(), index: rec.index, file, sha256 });
    }
    for (rec, fresh) in &outs {
        if *fresh && let Err(e) = std::fs::write(&rec.manifest, serde_json::to_vec_pretty(&m).unwrap_or_default()) {
            job.log("warning", &rec.node, format!("could not write {}: {e}", rec.manifest.display()));
        }
    }
    *crate::lock(&job.manifest) = m;
    outs.into_iter().map(|(r, _)| r).collect()
}
