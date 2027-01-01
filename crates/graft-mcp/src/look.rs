//! `view_result`: results as one picture, and what made them.

use crate::{
    args::{self, parse},
    call::Call,
    reply::{Reply, ToolResult, bad_args},
};
use graft_core::graph::EditOp;
use graft_core::{JobId, MOST_RESULTS, OutputKind, PromptFact, ResultRef, SourceResult, not_built};
use serde::Serialize;
use serde_json::{Map, Value};
use std::{collections::BTreeMap, path::PathBuf};

/// The picture is the image block after it; there is none when every result is a text.
#[derive(Serialize, schemars::JsonSchema)]
pub struct ViewedResults {
    pub results: Vec<ViewedResult>,
    /// The picture's width and height in pixels.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size: Option<[u32; 2]>,
}

#[derive(Serialize, schemars::JsonSchema)]
pub struct ViewedResult {
    /// Its number in the picture.
    pub number: usize,
    /// The name it was asked for by.
    pub of: ResultRef,
    pub job: JobId,
    pub node: String,
    pub port: String,
    pub kind: OutputKind,
    pub mime: String,
    pub path: PathBuf,
    pub bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
    /// The seconds of a film that are shown.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub at: Vec<f64>,
    /// How large it is drawn: 1 is every pixel.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scale: Option<f64>,
    /// Why there is nothing to see of it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub not_shown: Option<String>,
    /// Of a text: this page of it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<crate::texts::TextPage>,
    /// What there is to know of a sound: its loudest point, silent parts.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub sound: BTreeMap<String, Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub run_ms: Option<u64>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub prompts: Vec<PromptFact>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub seeds: BTreeMap<String, u64>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub models: Vec<String>,
    /// What the run was given in place of the values of the workflow.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub values: BTreeMap<String, Value>,
    /// The edits that take these values over, for `edit_graph`.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub take_over: Vec<EditOp>,
    /// With `details`.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub settings: BTreeMap<String, Value>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub node_ms: BTreeMap<String, u64>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub cached: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub sources: Vec<SourceResult>,
}

pub async fn view_result(_: &Call<'_>, a: Option<Map<String, Value>>) -> ToolResult {
    let a: args::ViewResult = parse("view_result", a)?;
    check(&a)?;
    let _ = (a.details, a.offset);
    Err(Reply::from(not_built("view_result")))
}

fn check(a: &args::ViewResult) -> Result<(), Reply> {
    let wrong = |why: String| Err(bad_args("view_result", why));
    if !(1..=MOST_RESULTS).contains(&a.of.len()) {
        return wrong(format!("of: give 1 to {MOST_RESULTS} results"));
    }
    if let Some([x, y, w, h]) = a.crop {
        let inside = |from: f64, size: f64| from >= 0.0 && size > 0.0 && from + size <= 1.0 + 1e-6;
        if !inside(x, w) || !inside(y, h) {
            return wrong("crop is [x, y, width, height], each from 0 to 1 of the picture".into());
        }
    }
    if a.at.is_some_and(|at| !at.is_finite() || at < 0.0) {
        return wrong("at is a time in seconds".into());
    }
    if a.max_side.is_some_and(|m| !(64..=4096).contains(&m)) {
        return wrong("max_side is 64 to 4096".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn what_cannot_be_looked_at_is_refused_by_its_name() {
        let ask = |args: Value| {
            let args = args.as_object().cloned();
            let a = parse::<args::ViewResult>("view_result", args)?;
            check(&a)
        };
        let whole = json!({"of": ["output:1", "j1/save:images"], "crop": [0.5, 0, 0.5, 1], "at": 1.5, "details": true,
            "offset": 0, "max_side": 4096});
        assert!(ask(whole).is_ok());
        for wrong in [
            json!({}),
            json!({"of": []}),
            json!({"of": vec!["output:1"; 10]}),
            json!({"of": ["../secret.png"]}),
            json!({"of": ["output:1"], "crop": [0.6, 0, 0.5, 1]}),
            json!({"of": ["output:1"], "crop": [0, 0, 0, 1]}),
            json!({"of": ["output:1"], "crop": [0, 0, 1]}),
            json!({"of": ["output:1"], "at": -1}),
            json!({"of": ["output:1"], "max_side": 5000}),
            json!({"of": ["output:1"], "zoom": 2}),
        ] {
            assert!(ask(wrong.clone()).is_err(), "{wrong}");
        }
    }
}
