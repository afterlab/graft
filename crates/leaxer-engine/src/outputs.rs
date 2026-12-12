//! Output records: every file an output node produced (`File` values, also inside lists), with its
//! size, dimensions and sidecar manifest path. A fresh PNG that lacks the `leaxer.manifest` /
//! `leaxer.graph` chunks gets them embedded (core `SaveImage` writes them itself).

use crate::{exec::{JobCtx, Outs}, jobs::*, manifest::*, png_meta, value::{Val, Value}};
use leaxer_protocol::ValueRepr;
use leaxer_types::Type;
use std::path::{Path, PathBuf};

fn files(v: &Value, out: &mut Vec<(PathBuf, String)>) {
    match &v.v {
        Val::Worker { desc, .. } => {
            if let ValueRepr::File { path, .. } = &desc.repr {
                let mime = match &desc.ty {
                    Type::File(m) => m.as_str().to_owned(),
                    _ => "application/octet-stream".to_owned(),
                };
                out.push((PathBuf::from(path), mime));
            }
        }
        Val::List(items) => items.iter().for_each(|i| files(i, out)),
        _ => {}
    }
}

/// Records the files of an output node; `fresh` is false for a cache hit (the file exists already).
pub(crate) fn record(job: &JobCtx, node: &str, outs: &Outs, fresh: bool) {
    for (port, v) in outs {
        let mut found = Vec::new();
        files(v, &mut found);
        for (index, (path, declared)) in found.into_iter().enumerate() {
            let mime = concrete_mime(&declared, &path);
            if fresh && mime == "image/png" {
                embed(job, node, &path);
            }
            let bytes = std::fs::metadata(&path).map_or(0, |m| m.len());
            let (width, height) = if mime == "image/png" { png_meta::dimensions(&path).map_or((None, None), |(w, h)| (Some(w), Some(h))) } else { (None, None) };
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
                duration_ms: None,
                kind,
            };
            crate::lock(&job.outputs).push((rec, fresh));
        }
    }
}

/// The media type of a file whose port declares a pattern (`File<image/*>`): taken from the file's
/// extension when it names a type of the declared family, so PNG outputs get their manifest chunks,
/// dimensions and thumbnails. Anything else keeps the declared type.
fn concrete_mime(declared: &str, path: &Path) -> String {
    let Some(family) = declared.strip_suffix("/*") else { return declared.to_owned() };
    let ext = path.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase);
    let known = match ext.as_deref() {
        Some("png") => "image/png",
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("webp") => "image/webp",
        Some("gif") => "image/gif",
        Some("mp4") => "video/mp4",
        Some("webm") => "video/webm",
        Some("wav") => "audio/wav",
        Some("flac") => "audio/flac",
        Some("mp3") => "audio/mpeg",
        _ => return declared.to_owned(),
    };
    if family == "*" || known.starts_with(&format!("{family}/")) { known.to_owned() } else { declared.to_owned() }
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
