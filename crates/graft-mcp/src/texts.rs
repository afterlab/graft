//! One long text of a workflow, whole, in pages (`get_graph text`).

use crate::{
    args,
    call::Call,
    reply::{Reply, ToolResult, bad_args},
};
use graft_core::not_built;
use serde::Serialize;

/// A page of a text, counted in characters.
#[derive(Clone, Serialize, schemars::JsonSchema)]
pub struct TextPage {
    pub text: String,
    /// How long the whole text is.
    pub chars: usize,
    /// Where this page begins.
    pub offset: usize,
    /// The `offset` of the next page; none on the last one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next: Option<usize>,
}

/// `text` and `offset` of `get_graph`; `scope` and `doc` say where.
pub(crate) async fn page(_: &Call<'_>, a: args::GetGraph) -> ToolResult {
    let only = args::GetGraph {
        doc: a.doc.clone(),
        scope: a.scope.clone(),
        text: a.text.clone(),
        offset: a.offset,
        ..args::GetGraph::default()
    };
    if a.text.is_none() || a != only {
        return Err(bad_args(
            "get_graph",
            "text (node:port) goes with doc, scope and offset only",
        ));
    }
    Err(Reply::from(not_built("get_graph with text")))
}
