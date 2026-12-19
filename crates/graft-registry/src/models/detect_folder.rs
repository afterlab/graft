//! Detection of a model folder as a whole: its `config.json` (or `model_index.json`), the tensors of
//! every safetensors and GGUF shard (names in a sub-model folder carry its path, `text_encoder/…`),
//! and the plugins' folder rules. No built-in node loads folders, so a folder no rule (and no plugin
//! declaration) claims is listed with its kind from the folder hint and an `unsupported` fingerprint,
//! unless a weights file inside it is recognised: then only that file is listed (`scan`).

use super::{
    Detected, FolderSummary, Header,
    declared::{DeclaredEntry, from_declaration, with_declared},
    detect_plugin::PluginModelRule,
    header::{read_gguf_header, read_safetensors_header},
    hint::FolderHint,
    walk::{Candidate, is_weights},
};
use std::path::Path;

/// `config.json` files larger than this are not read.
const MAX_CONFIG: u64 = 4 << 20;
/// Shards whose headers are read at most.
const MAX_SHARDS: usize = 512;

pub(super) fn detect_folder(
    c: &Candidate,
    hint: &FolderHint,
    rules: &[PluginModelRule],
    declared: &[DeclaredEntry],
) -> (Detected, FolderSummary) {
    let config = read_json(&c.path.join("config.json"))
        .or_else(|| read_json(&c.path.join("model_index.json")));
    let rels: Vec<String> = c.files.iter().map(|f| f.rel.clone()).collect();
    let mut header = Header::default();
    let mut unreadable = 0usize;
    let mut shards = 0u32;
    for f in c.files.iter().filter(|f| is_weights(&f.rel)) {
        shards += 1;
        if shards as usize > MAX_SHARDS {
            continue;
        }
        let path = f
            .rel
            .split('/')
            .fold(c.path.clone(), |p, part| p.join(part));
        let read = match Path::new(&f.rel)
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("safetensors") => Some(read_safetensors_header(&path)),
            Some("gguf") => Some(read_gguf_header(&path)),
            _ => None,
        };
        match read {
            Some(Ok(h)) => {
                let prefix = f
                    .rel
                    .rsplit_once('/')
                    .map(|(dir, _)| format!("{dir}/"))
                    .unwrap_or_default();
                for (name, meta) in h.tensors {
                    header.tensors.insert(format!("{prefix}{name}"), meta);
                }
            }
            Some(Err(_)) => unreadable += 1,
            None => {}
        }
    }
    let components: Vec<String> = rels
        .iter()
        .filter_map(|r| r.strip_suffix("/config.json"))
        .filter(|d| !d.contains('/'))
        .map(str::to_owned)
        .collect();
    let summary = FolderSummary {
        files: c.files.len() as u32,
        shards,
        components,
        config: config.as_ref().and_then(config_label),
    };
    let name = c.name();
    let mut known = rules
        .iter()
        .filter_map(|r| r.apply_folder(&header, config.as_ref(), &rels))
        .reduce(Detected::and);
    if let Some(said) = from_declaration(&name, true, declared) {
        known = Some(with_declared(known, said));
    }
    let mut d = known.unwrap_or_else(|| {
        let kind = hint.kind.clone().unwrap_or_else(|| "folder".into());
        let what = summary.config.clone().unwrap_or_else(|| "no config".into());
        let why = format!(
            "model folder ({what}, {} shards, {} tensors) that no plugin rule recognises",
            summary.shards,
            header.tensors.len()
        );
        Detected::new(kind, "model folder: kind from the folder").unsupported(why)
    });
    if unreadable > 0 && d.unsupported.is_none() {
        d.unsupported = Some(format!(
            "{unreadable} shard(s) cannot be read (an unfinished download?)"
        ));
    }
    d.dtype = header.dominant_dtype();
    if d.subtype.is_none() {
        d.subtype = hint.subtype.clone();
    }
    for o in &mut d.also {
        o.unsupported = d.unsupported.clone();
    }
    (d, summary)
}

fn read_json(path: &Path) -> Option<serde_json::Value> {
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() || meta.len() > MAX_CONFIG {
        return None;
    }
    serde_json::from_slice(&std::fs::read(path).ok()?).ok()
}

/// `bert · BertModel`, `StableDiffusionXLPipeline`.
fn config_label(v: &serde_json::Value) -> Option<String> {
    if let Some(class) = v.get("_class_name").and_then(|c| c.as_str()) {
        return Some(class.to_owned());
    }
    let model_type = v.get("model_type").and_then(|m| m.as_str());
    let arch = v
        .get("architectures")
        .and_then(|a| a.get(0))
        .and_then(|a| a.as_str());
    match (model_type, arch) {
        (Some(m), Some(a)) => Some(format!("{m} · {a}")),
        (Some(m), None) => Some(m.to_owned()),
        (None, Some(a)) => Some(a.to_owned()),
        (None, None) => None,
    }
}
