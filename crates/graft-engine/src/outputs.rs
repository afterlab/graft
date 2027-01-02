//! Output records: every file an output node produced (`File` values, also inside lists), with its
//! concrete mime, size, dimensions and sidecar manifest path. When the job ends every fresh PNG gets the
//! finished run manifest (outputs, timings) and the graph as its `graft.manifest` / `graft.graph`
//! chunks, replacing the provisional manifest core `SaveImage` wrote while the job was still running.
//! A node whose view plays `Audio` outputs (`stems`, `audio_range`) records, for those ports, the
//! temp WAV the worker wrote of each sound (`ValueMeta::Audio.preview`) as a preview output.

use crate::{
    exec::{JobCtx, Outs},
    jobs::*,
    manifest::*,
    png_meta,
    records::Kept,
    value::{Val, Value},
};
use graft_compile::PlanNode;
use graft_protocol::{ValueMeta, ValueRepr};
use graft_types::{ConstValue, NodeView, PortName, Type, TypeExpr, fs_util::sha256_file};
use serde_json::Value as Json;
use std::path::{Path, PathBuf};

const OCTET: &str = "application/octet-stream";
/// Text outputs up to this size are carried in their record (`OutputRecord.text`).
const TEXT_INLINE: u64 = 64 * 1024;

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

/// The type a file's extension names, when it belongs to the family of the pattern (`image/*` with
/// `.png` → `image/png`; `*/*` accepts every known type).
fn by_extension(pattern: &str, path: &Path) -> Option<&'static str> {
    let family = pattern.strip_suffix("/*")?;
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    let known = match ext.as_str() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "gif" => "image/gif",
        "mp4" => "video/mp4",
        "webm" => "video/webm",
        "wav" => "audio/wav",
        "flac" => "audio/flac",
        "mp3" => "audio/mpeg",
        _ => return None,
    };
    (family == "*"
        || known
            .strip_prefix(family)
            .is_some_and(|rest| rest.starts_with('/')))
    .then_some(known)
}

/// The concrete mime of an output file: the producer's `FileValue.meta.mime`, then a concrete type (the
/// value's own, then the port's), then the type the extension names inside the declared pattern
/// (`File<image/*>` + `.png` → `image/png`), else `application/octet-stream`.
fn file_mime(meta: &Json, own: Option<&str>, declared: Option<&str>, path: &Path) -> String {
    let pattern = || {
        own.filter(|m| m.contains('*'))
            .or(declared.filter(|m| m.contains('*')))
    };
    meta.get("mime")
        .and_then(Json::as_str)
        .or_else(|| own.and_then(concrete))
        .or_else(|| declared.and_then(concrete))
        .or_else(|| pattern().and_then(|p| by_extension(p, path)))
        .unwrap_or(OCTET)
        .to_owned()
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
                let path = PathBuf::from(path);
                let mime = file_mime(meta, own, declared, &path);
                out.push(Found {
                    path,
                    mime,
                    meta: meta.clone(),
                });
            }
        }
        // A Rust node's file (PreviewText, PreviewAny): typed by the port.
        Val::Const(ConstValue::File(f)) => {
            let path = PathBuf::from(&f.path);
            let mime = file_mime(&Json::Null, None, declared, &path);
            out.push(Found {
                path,
                mime,
                meta: Json::Null,
            });
        }
        Val::List(items) => items.iter().for_each(|i| files(i, declared, out)),
        _ => {}
    }
}

/// The temp WAVs a worker wrote of the `Audio` values of a port a node view plays.
fn audio_previews(v: &Value, out: &mut Vec<Found>) {
    match &v.v {
        Val::Worker { desc, .. } => {
            if let ValueMeta::Audio {
                preview: Some(p),
                sample_rate,
                channels,
                duration_ms,
                ..
            } = &desc.meta
            {
                let path = PathBuf::from(p);
                if path.is_file() {
                    let meta = serde_json::json!({
                        "mime": "audio/wav",
                        "sample_rate": sample_rate,
                        "channels": channels,
                        "duration_ms": duration_ms,
                    });
                    out.push(Found {
                        path,
                        mime: "audio/wav".into(),
                        meta,
                    });
                }
            }
        }
        Val::List(items) => items.iter().for_each(|i| audio_previews(i, out)),
        _ => {}
    }
}

/// The output ports a node's view plays as sound (`stems` sources, an `audio_range` source).
fn view_audio_ports(n: &PlanNode) -> Vec<&PortName> {
    match &n.spec.view {
        Some(NodeView::Stems { sources }) => sources.iter().collect(),
        Some(NodeView::AudioRange { source, .. }) => vec![source],
        _ => Vec::new(),
    }
}

/// Whether a node records outputs: an output node, or one whose view plays its `Audio` outputs.
pub(crate) fn records(n: &PlanNode) -> bool {
    n.spec.output_node || !view_audio_ports(n).is_empty()
}

fn meta_u32(meta: &Json, key: &str) -> Option<u32> {
    meta.get(key)
        .and_then(Json::as_u64)
        .and_then(|n| u32::try_from(n).ok())
}

/// Records the files of an output node and announces them (`node_outputs`) at once, so inline previews
/// update before the job ends; `fresh` is false for a cache hit (the file exists already). `element` is
/// the index of the list element (map, loop iteration) the node ran for, `None` outside regions.
pub(crate) fn record(
    job: &JobCtx,
    n: &PlanNode,
    node: &str,
    outs: &Outs,
    fresh: bool,
    element: Option<u64>,
) {
    let mut recorded = Vec::new();
    // A node added to preview a port makes that port's result. Of a mapped list it is there once per element.
    let of = job.shown.get(node.split('[').next().unwrap_or(node));
    let viewed = view_audio_ports(n);
    for (port, v) in outs {
        let plays = viewed.contains(&port);
        if !n.spec.output_node && !plays {
            continue;
        }
        let ty = n
            .spec
            .outputs
            .iter()
            .find(|o| &o.name == port)
            .and_then(|o| match &o.ty {
                TypeExpr::Concrete(t) => Some(t.clone()),
                _ => None,
            });
        let declared = declared_mime(ty.as_ref());
        let mut found = Vec::new();
        files(v, declared.as_deref(), &mut found);
        let files_found = found.len();
        if plays {
            audio_previews(v, &mut found);
        }
        // A node run once per element of a mapped list numbers its files by that element, so the
        // records sort in list order whatever order the elements finish in.
        let per_run = found.len() as u64;
        for (i, Found { path, mime, meta }) in found.into_iter().enumerate() {
            let index = element.map_or(i as u64, |e| e * per_run + i as u64);
            let bytes = std::fs::metadata(&path).map_or(0, |m| m.len());
            let (width, height) = match (meta_u32(&meta, "width"), meta_u32(&meta, "height")) {
                (Some(w), Some(h)) => (Some(w), Some(h)),
                _ if mime == "image/png" => {
                    png_meta::dimensions(&path).map_or((None, None), |(w, h)| (Some(w), Some(h)))
                }
                _ => (None, None),
            };
            let duration_ms = meta.get("duration_ms").and_then(Json::as_u64);
            let kind = if i >= files_found || path.starts_with(&job.rt.config.temp_dir) {
                OutputKind::Preview
            } else {
                OutputKind::Saved
            };
            let text = (mime == "text/plain" && bytes <= TEXT_INLINE)
                .then(|| std::fs::read_to_string(&path).ok())
                .flatten();
            let rec = OutputRecord {
                job: job.id().clone(),
                node: of.map_or(node, |of| &of.0).to_owned(),
                port: of.map_or(port.as_str(), |of| &of.1).to_owned(),
                index: u32::try_from(index).unwrap_or(u32::MAX),
                manifest: manifest_place(job, &path, fresh),
                path,
                mime,
                bytes,
                width,
                height,
                duration_ms,
                kind,
                meta,
                text,
                removed: false,
            };
            recorded.push(rec.clone());
            crate::lock(&job.outputs).push((rec, fresh));
        }
    }
    if !recorded.is_empty() {
        let storage = &job.rt.storage;
        storage.reads(job.id(), recorded.iter().map(|r| r.path.as_path()));
        if let Some(doc) = &job.doc {
            storage.shows(doc, of.map_or(node, |of| &of.0), job.id(), &recorded);
        }
        job.emit(RunEvent::NodeOutputs {
            job: job.id().clone(),
            node: of.map_or(node, |of| &of.0).to_owned(),
            outputs: recorded,
        });
    }
}

/// Writes the finished manifest and the graph into a PNG output (pixels unchanged, chunks replaced).
fn embed(job: &JobCtx, rec: &OutputRecord, manifest: &str) {
    if let Err(e) = png_meta::embed(
        &rec.path,
        &[
            (PNG_KEY_MANIFEST, manifest),
            (PNG_KEY_GRAPH, &job.graph_json),
        ],
    ) {
        job.log(
            "warning",
            &rec.node,
            format!(
                "could not embed the manifest into {}: {e}",
                rec.path.display()
            ),
        );
    }
}

/// Whether the manifest of a fresh output goes beside it: previews have it in the session's own folder, saved outputs only
/// when the person asked for it.
fn beside(job: &JobCtx, path: &Path) -> bool {
    path.starts_with(&job.rt.config.temp_dir) || (job.beside && writes(job, path))
}

/// Whether the run may leave something about the file at `path`: one that holds files only about those of the session.
/// What it shows from elsewhere is not its own.
fn writes(job: &JobCtx, path: &Path) -> bool {
    !job.holding.hold.files || path.starts_with(&job.rt.config.temp_dir)
}

/// Where the manifest of an output is to be read. A cached output has that of the run that made it.
fn manifest_place(job: &JobCtx, path: &Path, fresh: bool) -> PathBuf {
    let sidecar = sidecar_path(path);
    let fresh = fresh && writes(job, path);
    if fresh && beside(job, path) || !fresh && sidecar.exists() {
        return sidecar;
    }
    let records = &job.rt.records;
    let earlier = (!fresh).then(|| records.plain_of(path)).flatten();
    earlier.map_or_else(
        || records.plain(&job.id().0),
        |plain| crate::records::present(&plain),
    )
}

/// At the end of a job: output hashes and timings into the manifest, that manifest into fresh PNGs, then
/// into Graft's records, and beside fresh outputs where it goes there. A run that holds files leaves all that alone but for
/// its previews. A PNG cannot carry its own hash, so the embedded copy lists the fresh PNG outputs with an empty `sha256`;
/// the records, the sidecars and the job's manifest have every hash, taken after embedding.
pub(crate) fn finish(job: &JobCtx) -> Vec<OutputRecord> {
    let mut outs: Vec<(OutputRecord, bool)> = crate::lock(&job.outputs).clone();
    let mut m = crate::lock(&job.manifest).clone();
    m.timings.total_ms = job.started.elapsed().as_millis() as u64;
    let embeds = |rec: &OutputRecord, fresh: bool| {
        fresh && rec.mime == "image/png" && writes(job, &rec.path)
    };
    let first = m.outputs.len();
    for (rec, fresh) in &outs {
        let sha256 = if embeds(rec, *fresh) {
            String::new()
        } else {
            sha256_file(&rec.path, None).unwrap_or_default()
        };
        let file = rec
            .path
            .file_name()
            .map(|f| f.to_string_lossy().into_owned())
            .unwrap_or_default();
        m.outputs.push(OutputEntry {
            node: rec.node.clone(),
            port: rec.port.clone(),
            index: rec.index,
            file,
            sha256,
        });
    }
    if outs.iter().any(|(rec, fresh)| embeds(rec, *fresh)) {
        let manifest = serde_json::to_string(&m).unwrap_or_default();
        for (i, (rec, fresh)) in outs.iter_mut().enumerate() {
            if embeds(rec, *fresh) {
                embed(job, rec, &manifest);
                rec.bytes = std::fs::metadata(&rec.path).map_or(rec.bytes, |md| md.len());
                m.outputs[first + i].sha256 = sha256_file(&rec.path, None).unwrap_or_default();
            }
        }
    }
    let text = serde_json::to_string_pretty(&m).unwrap_or_default();
    let plain = job.rt.records.plain(&job.id().0);
    let hashes = m.outputs[first..].iter().map(|o| o.sha256.as_str());
    let kept: Vec<Kept> = outs
        .iter()
        .zip(hashes)
        .filter(|((rec, fresh), sha256)| {
            let saved = !rec.path.starts_with(&job.rt.config.temp_dir);
            // A file from the cache that nobody knows any more is known by this run.
            saved
                && writes(job, &rec.path)
                && !sha256.is_empty()
                && (*fresh || rec.manifest == plain)
        })
        .map(|((rec, _), sha256)| Kept {
            path: &rec.path,
            sha256,
        })
        .collect();
    if let Some(one) = outs
        .iter()
        .find(|(r, _)| kept.iter().any(|k| k.path == r.path))
        && let Err(e) = job.rt.records.keep(&job.id().0, &text, &kept)
    {
        job.log(
            "warning",
            &one.0.node,
            format!("could not keep the details of this run: {e}"),
        );
    }
    for (rec, fresh) in &outs {
        if *fresh
            && beside(job, &rec.path)
            && let Err(e) = std::fs::write(&rec.manifest, &text)
        {
            job.log(
                "warning",
                &rec.node,
                format!("could not write {}: {e}", rec.manifest.display()),
            );
        }
    }
    *crate::lock(&job.manifest) = m;
    outs.into_iter().map(|(r, _)| r).collect()
}

#[cfg(test)]
#[path = "outputs_tests.rs"]
mod tests;
