//! "On this PC": the language models in the model folders that are not downloads of the list.

use super::{Fit, MODELS, Pc, own_needs};
use graft_core::{LocalEngine, ModelQuery, language_model};
use std::path::PathBuf;

/// A language model that is here already.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Found {
    pub path: PathBuf,
    /// `Qwen3-VL 8B`.
    pub title: String,
    pub size: u64,
    pub sees: bool,
    pub fit: Fit,
}

/// Every language model of the index the assistant can write with, by title. Reads the headers of the files that may be
/// one: not for the window's own thread.
pub fn found(engine: &LocalEngine, pc: &Pc) -> Vec<Found> {
    let query = ModelQuery {
        folder: Some(false),
        ..ModelQuery::default()
    };
    let listed = |name: &str| {
        let of = |id: &str| name.contains(&format!("llm/{id}/"));
        MODELS.iter().any(|m| of(&m.id))
    };
    let mut out: Vec<Found> = engine
        .models()
        .list(&query)
        .into_iter()
        .filter(|e| e.detected.may_write() && !listed(&e.name))
        .filter_map(|e| {
            let model = language_model(&e.path).ok()?;
            let (short, long) = own_needs(e.size);
            Some(Found {
                path: e.path,
                title: model.title,
                size: e.size,
                sees: model.sees,
                fit: pc.fit(short, long, e.size),
            })
        })
        .collect();
    out.sort_by(|a, b| (&a.title, a.size, &a.path).cmp(&(&b.title, b.size, &b.path)));
    out
}
