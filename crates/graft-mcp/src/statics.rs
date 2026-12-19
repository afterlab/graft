//! The document, node and model tools (everything except runs and outputs).

use crate::{
    args::{self, parse},
    call::Call,
    reply::{Reply, ToolResult, bad_args, type_key},
};
use graft_core::{
    DocSource, GraphSource, ModelQuery, NodeQuery,
    graph::{EditOp, SelectOp, Transaction},
    types::{NodeSpec, NodeTypeRef, Type, TypeExpr},
};
use serde_json::{Map, Value, json};

type Args = Option<Map<String, Value>>;

pub async fn search_nodes(c: &Call<'_>, a: Args) -> ToolResult {
    let q: NodeQuery = parse("search_nodes", a)?;
    let rows: Vec<Value> = c
        .engine
        .search_nodes(q)
        .await?
        .into_iter()
        .map(|n| {
            json!({"type": n.ty, "title": n.title, "category": n.category,
                "description": n.description, "signature": n.signature})
        })
        .collect();
    Ok(Reply::json(&rows))
}

pub async fn describe_node(c: &Call<'_>, a: Args) -> ToolResult {
    let a: args::DescribeNode = parse("describe_node", a)?;
    let ty: NodeTypeRef = graft_core::resolve_node_type(&**c.engine, &a.ty)
        .await
        .map_err(|e| bad_args("describe_node", e))?;
    let spec = c.engine.describe_node(ty.clone()).await?;
    // A node asked for by an id it had before is shown under its own.
    let ty = match ty {
        NodeTypeRef::Plugin { plugin, name, .. } if name != spec.id => NodeTypeRef::Plugin {
            plugin,
            version: spec.version,
            name: spec.id.clone(),
        },
        ty => ty,
    };
    let (add, needs) = add_node_op(&ty, &spec);
    let mut v = serde_json::to_value(&spec).map_err(|e| Reply::error(e.to_string()))?;
    // Types are `type` here, as in graph documents and interface ports (a manifest says `ty`).
    type_key(&mut v);
    if let Some(o) = v.as_object_mut() {
        o.insert("type".into(), json!(ty.to_string()));
        o.insert("add_node".into(), add);
        if !needs.is_empty() {
            o.insert("needs".into(), Value::Object(needs));
        }
    }
    Ok(Reply::json(&v))
}

/// A ready `add_node` op for the type with its default inputs (constants only), and the inputs it still
/// needs: a placeholder for each, in the form `add_node` takes it.
fn add_node_op(ty: &NodeTypeRef, spec: &NodeSpec) -> (Value, Map<String, Value>) {
    let (mut inputs, mut needs) = (Map::new(), Map::new());
    for p in &spec.inputs {
        match p.default.clone().filter(|d| !d.is_null()) {
            Some(d) if p.variadic.is_none() && !p.link_only => {
                inputs.insert(p.name.to_string(), json!({"value": d}));
            }
            Some(_) => {}
            None if p.optional => {}
            None => {
                let least = p.variadic.map_or(1, |v| v.min);
                for i in 0..least {
                    let name = match p.variadic {
                        Some(_) => format!("{}.{i}", p.name),
                        None => p.name.to_string(),
                    };
                    needs.insert(name, placeholder(&p.ty, p.link_only));
                }
            }
        }
    }
    let mut id = String::new();
    let name: Vec<char> = spec.id.chars().collect();
    for (i, ch) in name.iter().enumerate() {
        // A new word starts at a capital, but a row of them is one word: VAEDecode is vae_decode.
        let next = name.get(i + 1).is_some_and(|c| c.is_lowercase());
        if ch.is_uppercase() && i > 0 && (!name[i - 1].is_uppercase() || next) {
            id.push('_');
        }
        id.extend(ch.to_lowercase());
    }
    // A node id has at most 32 characters: the last words of a long name go.
    while id.len() > 32 {
        let cut = id.rfind('_').unwrap_or(32);
        id.truncate(cut.min(32));
    }
    let op = json!({"op": "add_node", "scope": "root", "id": id, "type": ty.to_string(), "inputs": inputs});
    (op, needs)
}

/// How an input without a default is given, with words in angle brackets for what the agent fills in.
fn placeholder(ty: &TypeExpr, link_only: bool) -> Value {
    match ty.concrete().filter(|_| !link_only) {
        Some(Type::ModelFile(kind)) => {
            json!({"value": {"name": "<name from list_models>", "kind": kind}})
        }
        Some(Type::ModelDir(kind)) => {
            json!({"value": {"name": "<name from list_models>", "kind": kind, "folder": true}})
        }
        Some(Type::File(_)) => json!({"value": {"path": "<file>"}}),
        Some(t @ (Type::Int | Type::Float | Type::String | Type::Bool | Type::Seed)) => {
            json!({"value": format!("<{t}>")})
        }
        _ => json!({"from": format!("<node:port of type {ty}>")}),
    }
}

pub async fn list_documents(c: &Call<'_>, a: Args) -> ToolResult {
    let _: args::NoArgs = parse("list_documents", a)?;
    Ok(Reply::json(&c.engine.list_documents().await?))
}

pub async fn open_graph(c: &Call<'_>, a: Args) -> ToolResult {
    let a: args::OpenGraph = parse("open_graph", a)?;
    let src = match (a.path, a.new_title, a.png) {
        (Some(path), None, None) => DocSource::Path { path },
        (None, Some(title), None) => DocSource::New { title },
        (None, None, Some(path)) => DocSource::Png { path },
        _ => {
            return Err(bad_args(
                "open_graph",
                "give exactly one of path, new_title or png",
            ));
        }
    };
    let doc = c.engine.open_document(src).await?;
    Ok(Reply::json(&json!({"doc": doc})))
}

pub async fn get_graph(c: &Call<'_>, a: Args) -> ToolResult {
    let a: args::GetGraph = parse("get_graph", a)?;
    let doc = c.doc(a.doc).await?;
    let (revision, graph) = c.engine.get_graph(doc.clone()).await?;
    let frames = frame_modes(&graph);
    let named = named_wires(&graph);
    let mut graph = serde_json::to_value(&graph).map_err(|e| Reply::error(e.to_string()))?;
    // Set/Get pairs are edges the compiler resolves; list them so they read as links.
    if !named.is_empty()
        && let Some(o) = graph.as_object_mut()
    {
        o.insert("named_wires".into(), json!(named));
    }
    if !a.include_layout
        && let Some(o) = graph.as_object_mut()
    {
        o.remove("layout");
        // Layout is left out, but what bypassed and muted frames do to their nodes changes a run.
        if !frames.is_empty() {
            o.insert("frame_modes".into(), json!(frames));
        }
    }
    Ok(Reply::json(
        &json!({"doc": doc, "revision": revision, "graph": graph}),
    ))
}

/// Every named wire (graft.std Set and Get): its scope, name, the Sets that give it (more than one is
/// an error) and the Gets that read it; each Get's `value` stands for what feeds the Set's `value`.
fn named_wires(graph: &graft_core::graph::GraphDoc) -> Vec<serde_json::Value> {
    use graft_core::graph::named::ScopeWires;
    let mut out = Vec::new();
    for scope in graph.scopes() {
        let Some(nodes) = graph.scope_nodes(&scope) else {
            continue;
        };
        let wires = ScopeWires::of(nodes);
        let names: std::collections::BTreeSet<&String> =
            wires.sets.keys().chain(wires.gets.values()).collect();
        for name in names {
            let sets = wires.sets.get(name).cloned().unwrap_or_default();
            let gets: Vec<_> = wires.gets_of(name).collect();
            out.push(json!({"scope": scope.to_string(), "name": name, "sets": sets, "gets": gets}));
        }
    }
    out
}

/// Every bypassed or muted frame: its scope, id, title, mode and the nodes whose mode it sets.
fn frame_modes(graph: &graft_core::graph::GraphDoc) -> Vec<serde_json::Value> {
    let mut out = Vec::new();
    for scope in graph.scopes() {
        let Some(layout) = graph.scope_layout(&scope) else {
            continue;
        };
        for (id, f) in layout.frames.iter().filter(|(_, f)| !f.mode.is_active()) {
            let nodes: Vec<String> = graph
                .scope_nodes(&scope)
                .into_iter()
                .flat_map(|n| n.keys())
                .filter(|n| layout.frame_mode_of(n).is_some_and(|(fid, _)| &fid == id))
                .map(ToString::to_string)
                .collect();
            out.push(json!({"scope": scope.to_string(), "frame": id, "title": f.title, "mode": f.mode, "nodes": nodes}));
        }
    }
    out
}

pub async fn edit_graph(c: &Call<'_>, a: Args) -> ToolResult {
    let a: args::EditGraph = parse("edit_graph", a)?;
    let doc = c.doc(a.doc).await?;
    let mut ops = Vec::with_capacity(a.ops.len());
    for (i, v) in a.ops.into_iter().enumerate() {
        ops.push(
            serde_json::from_value::<EditOp>(normalize_op(v))
                .map_err(|e| bad_args("edit_graph", format!("ops[{i}]: {e}")))?,
        );
    }
    let tx = Transaction {
        ops,
        label: a.label,
        coalesce: None,
    };
    let applied = c
        .engine
        .edit_graph(doc.clone(), tx, a.base_revision, c.origin())
        .await?;
    Ok(Reply::json(&json!({
        "doc": doc,
        "revision": applied.revision,
        "id_map": applied.id_map,
        "changes": applied.changes,
        "diagnostics": applied.diagnostics,
    })))
}

/// Ops without a scope field: every other op is given `"scope": "root"` when it names none.
const UNSCOPED: &[&str] = &[
    "set_subgraph_interface",
    "remove_subgraph",
    "expose_input",
    "unexpose_input",
    "expose_output",
    "unexpose_output",
    "set_meta",
    "set_run_count",
    "set_requires",
    "set_bank",
    "restore",
];

/// Older clients' `ty` is read as `type`; a missing scope is the root.
fn normalize_op(mut v: Value) -> Value {
    if let Some(o) = v.as_object_mut() {
        if !o.contains_key("type")
            && let Some(t) = o.remove("ty")
        {
            o.insert("type".into(), t);
        }
        let op = o.get("op").and_then(Value::as_str).unwrap_or_default();
        if !o.contains_key("scope") && !op.is_empty() && !UNSCOPED.contains(&op) {
            o.insert("scope".into(), json!("root"));
        }
    }
    v
}

/// The wire form is `{"op": "set", "items": [...]}`; the `op` argument may hold that whole object
/// or just the op name with `items` as its own argument.
pub async fn set_selection(c: &Call<'_>, a: Args) -> ToolResult {
    let a: args::SetSelection = parse("set_selection", a)?;
    let op_value = match (a.op, a.items) {
        (obj @ Value::Object(_), None) => obj,
        (Value::String(op), items) => json!({"op": op, "items": items}),
        _ => {
            return Err(bad_args(
                "set_selection",
                "op is a name (with items beside it) or the whole {op, items} object",
            ));
        }
    };
    let op: SelectOp =
        serde_json::from_value(op_value).map_err(|e| bad_args("set_selection", e))?;
    let doc = c.doc(a.doc).await?;
    let selection = c.engine.set_selection(doc, op, c.origin()).await?;
    Ok(Reply::json(&json!({"selection": selection})))
}

pub async fn validate_graph(c: &Call<'_>, a: Args) -> ToolResult {
    let a: args::Validate = parse("validate_graph", a)?;
    let src = match a.graph {
        Some(graph) => GraphSource::Graph { graph },
        None => GraphSource::Doc {
            doc: c.doc(a.doc).await?,
        },
    };
    let diagnostics = c.engine.validate(src).await?;
    Ok(Reply::json(
        &json!({"ok": !diagnostics.has_errors(), "diagnostics": diagnostics}),
    ))
}

pub(crate) async fn save_graph(c: &Call<'_>, a: Args) -> ToolResult {
    let a: args::Save = parse("save_graph", a)?;
    let doc = c.doc(a.doc).await?;
    let path = c.engine.save_document(doc, a.path).await?;
    Ok(Reply::json(&json!({"path": path})))
}

/// Closes a document without saving (the user is asked about unsaved changes only in the app).
pub async fn close_document(c: &Call<'_>, a: Args) -> ToolResult {
    let a: args::DocOnly = parse("close_document", a)?;
    let doc = c.doc(a.doc).await?;
    c.engine.close_document(doc.clone()).await?;
    Ok(Reply::json(&json!({"closed": doc})))
}

pub async fn set_active_document(c: &Call<'_>, a: Args) -> ToolResult {
    let a: args::DocOnly = parse("set_active_document", a)?;
    let doc = c.doc(a.doc).await?;
    c.engine.set_active_document(doc.clone()).await?;
    Ok(Reply::json(&json!({"active": doc})))
}

/// Writes the document and every input file it names as a portable bundle.
pub async fn export_workflow(c: &Call<'_>, a: Args) -> ToolResult {
    let a: args::ExportWorkflow = parse("export_workflow", a)?;
    let doc = c.doc(a.doc).await?;
    let report = c
        .engine
        .export_workflow_with(
            doc,
            a.path,
            graft_core::ExportOptions {
                vendor_plugins: a.vendor_plugins,
            },
        )
        .await?;
    Ok(Reply::json(&report))
}

/// Every installed plugin with its environment, node count and problems.
pub async fn list_plugins(c: &Call<'_>, a: Args) -> ToolResult {
    let _: args::NoArgs = parse("list_plugins", a)?;
    Ok(Reply::json(&c.engine.list_plugins().await?))
}

/// Re-reads the plugins: manifests whose code changed are rebuilt, open documents see the new node
/// specs, the workers of changed plugins restart. Returns what changed and every manifest problem.
pub async fn reload_plugins(c: &Call<'_>, a: Args) -> ToolResult {
    let a: args::ReloadPlugins = parse("reload_plugins", a)?;
    let report = c
        .engine
        .reload_plugins(graft_core::ReloadOptions {
            plugins: a.plugins,
            regenerate: a.regenerate,
        })
        .await?;
    Ok(Reply::json(&report))
}

/// The variables' names, kinds and whether they are set; never a value.
pub async fn list_variables(c: &Call<'_>, _: Args) -> ToolResult {
    Ok(Reply::json(&c.engine.list_variables().await?))
}

/// Registry entries as the agent needs them (the display path is the host path the user sees).
pub async fn list_models(c: &Call<'_>, a: Args) -> ToolResult {
    let q: ModelQuery = parse("list_models", a)?;
    let models = c.engine.list_models(q).await?;
    let rows: Vec<Value> = models
        .iter()
        .map(|m| {
            json!({
                "name": m.name,
                "kind": m.detected.kind,
                "arch": m.detected.arch,
                "prediction": m.detected.prediction,
                "dtype": m.detected.dtype,
                "adapter": m.detected.adapter,
                "unsupported": m.detected.unsupported,
                "size": m.size,
                "sha256": m.sha256,
                "folder": m.is_folder(),
                "path": m.path,
            })
        })
        .collect();
    Ok(Reply::json(&rows))
}
