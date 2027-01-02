//! One long text of a workflow, whole, in pages (`get_graph text`).

use crate::{
    args, assets,
    call::Call,
    lines::VALUE,
    reply::{Reply, ToolResult, bad_args},
};
use graft_core::{
    DocId,
    graph::{GraphDoc, GraphQuery, Input, InputValue, Scope},
    types::{InPortRef, NodeId, PortName},
};
use serde::Serialize;
use serde_json::Value;
use std::collections::BTreeMap;

/// Characters of a page for a client of the MCP server.
pub const PAGE: usize = 20_000;
/// Characters of a page for the Assistant, whose room is smaller.
pub const SHORT_PAGE: usize = 6_000;

/// A page of a text, counted in characters.
#[derive(Clone, Debug, PartialEq, Serialize, schemars::JsonSchema)]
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

/// The page of `text` that begins at character `offset`, with at most `most` of them. Says why there is none.
pub fn page_of(text: &str, offset: usize, most: usize) -> Result<TextPage, String> {
    let chars = text.chars().count();
    if offset > chars {
        return Err(format!(
            "the text has {chars} characters, so none begins at offset {offset}"
        ));
    }
    let page: String = text.chars().skip(offset).take(most).collect();
    let end = offset + page.chars().count();
    Ok(TextPage {
        text: page,
        chars,
        offset,
        next: (end < chars).then_some(end),
    })
}

/// `text` and `offset` of `get_graph`; `scope` and `doc` say where.
pub(crate) async fn page(c: &Call<'_>, a: args::GetGraph) -> ToolResult {
    let only = args::GetGraph {
        doc: a.doc.clone(),
        scope: a.scope.clone(),
        text: a.text.clone(),
        offset: a.offset,
        ..args::GetGraph::default()
    };
    let Some(at) = a.text.clone().filter(|_| a == only) else {
        return Err(bad_args(
            "get_graph",
            "text (node:port) goes with doc, scope and offset only",
        ));
    };
    let scope = match &a.scope {
        Some(s) => s.parse().map_err(|e| bad_args("get_graph", e))?,
        None => Scope::Root,
    };
    let doc = c.doc(a.doc).await?;
    let page = read(c, &doc, &scope, &at, a.offset.unwrap_or(0), PAGE).await?;
    Ok(Reply::json(&page))
}

/// A page of what stands at `at` (`node:port`, or `node:props.name`) in `scope`, as the lines of the workflow write it
/// before they cut it: a text as it is, anything else as JSON.
pub async fn read(
    c: &Call<'_>,
    doc: &DocId,
    scope: &Scope,
    at: &str,
    offset: usize,
    most: usize,
) -> Result<TextPage, Reply> {
    let graph = c.engine.get_graph(doc.clone()).await?.1;
    let value = value_at(c, doc, &graph, scope, at).await?;
    let mut text = match value {
        Value::String(s) => s,
        v => v.to_string(),
    };
    // The whole text first: half a path on a page is no path any more that could be told.
    if c.assets.leaves() {
        text = assets::without_places_of(c.engine, c.assets, &text, None).await;
    }
    page_of(&text, offset, most).map_err(Reply::error)
}

async fn value_at(
    c: &Call<'_>,
    doc: &DocId,
    graph: &GraphDoc,
    scope: &Scope,
    at: &str,
) -> Result<Value, Reply> {
    let to: InPortRef = (at.parse()).map_err(|_| bad_args("get_graph", "text is node:port"))?;
    if !graph.has_scope(scope) {
        return Err(Reply::error(format!("there is no scope {scope}")));
    }
    let Some(node) = graph.node(scope, &to.node) else {
        let others = graph.scopes().filter(|s| graph.node(s, &to.node).is_some());
        let others: Vec<String> = others.map(|s| s.to_string()).collect();
        return Err(Reply::error(match others.is_empty() {
            true => format!("there is no node {} in {scope}", to.node),
            false => format!(
                "there is no node {} in {scope}; it is in {}: say so with scope",
                to.node,
                others.join(", ")
            ),
        }));
    };
    if let Some(Input::Const { value }) = node.inputs.get(&to.port) {
        return Ok(value.clone());
    }
    let prop = to.port.as_str().strip_prefix("props.");
    if let Some(value) = prop.and_then(|name| node.props.get(name)) {
        return Ok(value.clone());
    }
    let query = GraphQuery {
        scope: Some(scope.clone()),
        nodes: vec![to.node.to_string()],
        values: true,
        ..GraphQuery::default()
    };
    let mut values = c.engine.read_graph(doc.clone(), query).await?.values;
    let ports = values.get_mut(&scope.to_string());
    let mut ports = ports.and_then(|v| v.remove(&to.node)).unwrap_or_default();
    match ports.remove(&to.port) {
        Some(InputValue { value: Some(v), .. }) => Ok(v),
        Some(InputValue {
            from: Some(from), ..
        }) => Err(Reply::error(format!(
            "{to} reads {from}, and only a run makes what comes from there: view_result shows it"
        ))),
        Some(_) => Err(Reply::error(format!("{to} has no value"))),
        None => {
            let mut names: Vec<String> = ports.keys().map(PortName::to_string).collect();
            names.extend(node.inputs.keys().map(PortName::to_string));
            names.extend(node.props.keys().map(|p| format!("props.{p}")));
            names.sort();
            names.dedup();
            Err(Reply::error(format!(
                "{} has no input {}; it has {}",
                to.node,
                to.port,
                names.join(", ")
            )))
        }
    }
}

/// Values the lines would cut, without the places of the files of assets: cut first, half a path would be left of one.
pub(crate) async fn hide_places(
    c: &Call<'_>,
    graph: &mut GraphDoc,
    values: &mut BTreeMap<String, BTreeMap<NodeId, BTreeMap<PortName, InputValue>>>,
) {
    if !c.assets.leaves() {
        return;
    }
    let mut long = Vec::new();
    let scopes: Vec<Scope> = graph.scopes().collect();
    for scope in scopes {
        for (id, node) in graph.scope_nodes(&scope).into_iter().flat_map(|n| n.iter()) {
            let inputs = node.inputs.values().any(|i| match i {
                Input::Const { value } => is_long(value),
                Input::Link { .. } => false,
            });
            if inputs || node.props.values().any(is_long) {
                long.push((scope.clone(), id.clone()));
            }
        }
    }
    for (scope, id) in long {
        let Some(node) = graph.node_mut(&scope, &id) else {
            continue;
        };
        let consts = node.inputs.values_mut().filter_map(|i| match i {
            Input::Const { value } => Some(value),
            Input::Link { .. } => None,
        });
        for value in consts.chain(node.props.values_mut()).filter(|v| is_long(v)) {
            hide(c, value).await;
        }
    }
    let known = values.values_mut().flat_map(|n| n.values_mut());
    for value in known
        .flat_map(|p| p.values_mut())
        .filter_map(|v| v.value.as_mut())
    {
        if is_long(value) {
            hide(c, value).await;
        }
    }
}

fn is_long(value: &Value) -> bool {
    match value {
        Value::String(s) => s.len() > VALUE,
        v => (v.is_object() || v.is_array()) && v.to_string().len() > VALUE,
    }
}

async fn hide(c: &Call<'_>, value: &mut Value) {
    let text = match &*value {
        Value::String(s) => s.clone(),
        v => v.to_string(),
    };
    let clean = assets::without_places_of(c.engine, c.assets, &text, None).await;
    *value = match value {
        Value::String(_) => Value::String(clean),
        _ => serde_json::from_str(&clean).unwrap_or(Value::String(clean)),
    };
}

#[cfg(test)]
mod tests {
    use super::page_of;

    #[test]
    fn pages_put_together_are_the_text() {
        let text = "Füchse 🦊 im Schnee, 雪の中の狐. ".repeat(40);
        for most in [1, 7, 100, 5_000] {
            let (mut out, mut offset, mut pages) = (String::new(), 0, 0);
            loop {
                let page = page_of(&text, offset, most).unwrap();
                assert!(page.text.chars().count() <= most && page.offset == offset);
                assert_eq!(page.chars, text.chars().count());
                out += &page.text;
                pages += 1;
                match page.next {
                    Some(next) => offset = next,
                    None => break,
                }
            }
            assert_eq!(out, text);
            assert_eq!(pages, text.chars().count().div_ceil(most));
        }
        assert_eq!(page_of("", 0, 10).unwrap().next, None);
        assert!(page_of("ab", 3, 10).unwrap_err().contains("2 characters"));
    }
}
