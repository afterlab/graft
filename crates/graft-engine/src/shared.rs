//! What of a run goes into the files it saves: the workflow inside a picture names files by name and hash, without the
//! folders they lie in. Graft's own records keep the paths ([`crate::Records::graph_of_picture`]).

use crate::{manifest::RunManifest, runtime::Inner};
use graft_graph::{GraphDoc, last_part, names_for_sharing, value_for_sharing};
use graft_types::{FileRef, Reach, Sha256};
use serde_json::Value;
use std::{collections::BTreeMap, path::PathBuf, sync::Arc};

#[derive(Default)]
pub(crate) struct Shared {
    pub graph_json: String,
    graph: Value,
    /// What was shortened, by the text as it was.
    named: BTreeMap<String, String>,
    home: Option<PathBuf>,
}

impl Shared {
    pub(crate) fn of(inner: &Inner, mut doc: GraphDoc, reads: Option<Arc<Reach>>) -> Self {
        let home = std::env::home_dir();
        let files = inner.hashes.at(PathBuf::new()).reading(reads);
        let hash = |path: &str| -> Option<Sha256> {
            let file = FileRef {
                path: path.to_owned(),
                sha256: None,
            };
            files.hash_of(&file).ok()
        };
        let named = names_for_sharing(&mut doc, &*inner.nodes, home.as_deref(), &hash);
        Self {
            graph_json: serde_json::to_string(&doc).unwrap_or_default(),
            graph: serde_json::to_value(&doc).unwrap_or_default(),
            named,
            home,
        }
    }

    /// The manifest as it goes into a file.
    pub(crate) fn manifest(&self, full: &RunManifest) -> String {
        let mut m = full.clone();
        m.graph = self.graph.clone();
        for value in m.values.values_mut() {
            value_for_sharing(value, self.home.as_deref(), &self.named, &|_| None);
        }
        serde_json::to_string(&m).unwrap_or_default()
    }
}

/// Puts back into `shared`, read from a picture, the paths that `full`, the record of the same picture, has.
pub(crate) fn full_again(shared: &mut Value, full: &Value) {
    match (shared, full) {
        (Value::String(s), Value::String(f)) if s != f && last_part(f) == *s => s.clone_from(f),
        (Value::Array(shared), Value::Array(full)) => {
            for (s, f) in shared.iter_mut().zip(full) {
                full_again(s, f);
            }
        }
        (Value::Object(shared), Value::Object(full)) => {
            // A file of an asset has no path inside a picture.
            if !shared.contains_key("path")
                && shared.get("sha256").is_some()
                && shared.get("sha256") == full.get("sha256")
                && let Some(path) = full.get("path")
            {
                shared.insert("path".into(), path.clone());
            }
            for (key, s) in shared {
                if let Some(f) = full.get(key) {
                    full_again(s, f);
                }
            }
        }
        _ => {}
    }
}
