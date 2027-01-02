//! The document, node and model tools (everything except runs and outputs).

use crate::{
    args::{self, parse},
    arranged::Cards,
    assets,
    call::Call,
    edit_ops, jobs,
    lines::{Beside, Types, Which, lines_with},
    names,
    reply::{Reply, ToolResult, bad_args, type_key},
    results::*,
    texts, workflows,
};
use graft_core::{
    CheckReport, CheckRequest, CoreError, DocId, DocSource, GraphSource, ModelFind, ModelQuery,
    NodeQuery,
    graph::{
        Applied, CheckLevel, EditError, EditOp, GraphDoc, Grouping, Kept, Scope, SelectOp,
        Transaction, summarize,
    },
    templates::{self, Hit, Template, own},
    types::{NodeId, NodeSpec, NodeTypeRef, Type, TypeExpr},
};
use rmcp::model::ContentBlock;
use serde::Deserialize;
use serde_json::{Map, Value, json};

type Args = Option<Map<String, Value>>;

pub async fn search_nodes(c: &Call<'_>, a: Args) -> ToolResult {
    let q: NodeQuery = parse("search_nodes", a)?;
    let found = c.engine.search_nodes(q).await?.into_iter();
    Ok(Reply::json(&found.map(NodeHit::from).collect::<Vec<_>>()))
}

pub async fn describe_node(c: &Call<'_>, a: Args) -> ToolResult {
    let a: args::DescribeNode = parse("describe_node", a)?;
    if let Some(id) = a.ty.strip_prefix("@sub/") {
        let doc = c.doc(a.doc).await?;
        let about = c.engine.describe_subgraph(doc, id.to_owned()).await?;
        return Ok(Reply::json(&about));
    }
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
    let (add_node, needs) = add_node_op(&ty, &spec);
    let mut v = serde_json::to_value(NodeDescription {
        spec,
        r#type: ty.to_string(),
        add_node,
        needs,
    })
    .map_err(|e| Reply::error(e.to_string()))?;
    // Types are `type` here, as in graph documents and interface ports (a manifest says `ty`).
    type_key(&mut v);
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
    let a: args::ListDocuments = parse("list_documents", a)?;
    if a.saved {
        return workflows::saved(c).await;
    }
    Ok(Reply::json(&c.engine.list_documents().await?))
}

pub async fn open_graph(c: &Call<'_>, a: Args) -> ToolResult {
    let a: args::OpenGraph = parse("open_graph", a)?;
    let src = match (a.path, a.new_title, a.png, a.copy) {
        (Some(path), None, None, None) => return workflows::open_file(c, path).await,
        (None, Some(title), None, None) => DocSource::New { title },
        (None, None, Some(path), None) => DocSource::Png { path },
        (None, None, None, Some(doc)) => return workflows::copy(c, doc).await,
        _ => {
            return Err(bad_args(
                "open_graph",
                "give exactly one of path, new_title, png or copy",
            ));
        }
    };
    let doc = c.engine.open_document(src).await?;
    Ok(Reply::json(&Opened {
        doc,
        left_out: Vec::new(),
    }))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TemplateQuery {
    #[serde(default)]
    query: String,
    limit: Option<usize>,
}

/// The user's own templates.
async fn own_templates(c: &Call<'_>) -> Vec<own::Own> {
    let Some(dir) = c.engine.templates_folder() else {
        return Vec::new();
    };
    let read = tokio::task::spawn_blocking(move || own::list(&dir).templates);
    read.await.unwrap_or_default()
}

/// The user's own templates and the shipped workflows that fit the words, the best first.
pub async fn list_templates(c: &Call<'_>, a: Args) -> ToolResult {
    let q: TemplateQuery = parse("list_templates", a)?;
    let (mine, all) = (own_templates(c).await, templates::templates());
    let mut found = templates::search_all(&mine, &all, &q.query);
    found.truncate(q.limit.unwrap_or(usize::MAX));
    Ok(Reply::json(
        &found.into_iter().map(TemplateRow::from).collect::<Vec<_>>(),
    ))
}

/// Opens a template as a new document: one of the user's own or a shipped workflow. A name that fits none is answered with
/// the closest. Graft's own answer to their names first, as they always did; `yours/…` always means the user's.
pub async fn open_template(c: &Call<'_>, a: Args) -> ToolResult {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Name {
        name: String,
    }
    let name = parse::<Name>("open_template", a)?.name;
    let (mine, all) = (own_templates(c).await, templates::templates());
    let same = |t: &&Template| {
        [&t.name, &t.title]
            .iter()
            .any(|n| n.eq_ignore_ascii_case(&name))
    };
    let named = |t: &&own::Own| {
        let bare = name.strip_prefix(own::YOURS).unwrap_or(&name);
        t.title.to_lowercase() == bare.to_lowercase()
    };
    let graph = if let Some(t) = all.iter().find(same) {
        // The engine fills its model inputs with the installed files, as for every document it opens.
        t.new_document()
    } else if let Some(t) = mine.iter().find(named) {
        // Without the reason's own words, which may name files.
        t.new_document()
            .map_err(|_| Reply::error("this template of the user's cannot be read any more"))?
    } else {
        let close: Vec<String> = templates::search_all(&mine, &all, &name)
            .into_iter()
            .take(8)
            .map(|hit| match hit {
                Hit::Shipped(t) => format!("{} ({})", t.name, t.title),
                Hit::Own(t) => format!("{} (the user's own)", t.name()),
            })
            .collect();
        return Err(Reply::error(if close.is_empty() {
            format!("no template is called {name:?}, and none fits these words")
        } else {
            format!(
                "no template is called {name:?}; the closest: {}",
                close.join(", ")
            )
        }));
    };
    let doc = c.engine.open_document(DocSource::Json { graph }).await?;
    Ok(Reply::json(&Opened {
        doc,
        left_out: Vec::new(),
    }))
}

pub async fn get_graph(c: &Call<'_>, a: Args) -> ToolResult {
    let a: args::GetGraph = parse("get_graph", a)?;
    if a.text.is_some() || a.offset.is_some() {
        return texts::page(c, a).await;
    }
    let part = a.part()?;
    let lines = a.form == args::GraphForm::Lines;
    if [
        a.since.is_some(),
        a.edit.is_some(),
        a.against.is_some(),
        part.is_some() || lines || a.include_layout,
    ]
    .iter()
    .filter(|asked| **asked)
    .count()
        > 1
        && (a.since.is_some() || a.edit.is_some() || a.against.is_some())
    {
        return Err(bad_args(
            "get_graph",
            "since, edit and against answer with changes: give one of them, without what chooses a part of the graph",
        ));
    }
    let doc = c.doc(a.doc).await?;
    if let Some(since) = a.since {
        let mut since = c.engine.changes_since(doc.clone(), since).await?;
        names::problems(c.assets, &mut since.problems_new);
        return Ok(Reply::json(&SinceAnswer { doc, since }));
    }
    if let Some(edit) = a.edit {
        let edit = c.engine.edit_changes(doc.clone(), edit).await?;
        return Ok(Reply::json(&EditAnswer { doc, edit }));
    }
    if let Some(other) = a.against {
        return workflows::against(c, doc, other).await;
    }
    let (mut cut, mut places, mut values) = Default::default();
    // Of a part: the workflow it is from, for the Sets and Gets that are not in the part.
    let mut whole = None;
    let (revision, mut graph) = match part {
        Some(query) => {
            let p = c.engine.read_graph(doc.clone(), query).await?;
            (cut, places, values) = (p.cut, p.scopes, p.values);
            if !lines {
                whole = Some(c.engine.get_graph(doc.clone()).await?.1);
            }
            (p.revision, p.graph)
        }
        None => c.engine.get_graph(doc.clone()).await?,
    };
    // Without the layout, what bypassed and muted frames do to their nodes still changes a run.
    let frame_modes = if a.include_layout {
        Vec::new()
    } else {
        frame_modes(&graph)
    };
    let arrangement = match a.include_layout {
        true => {
            let scopes: Vec<_> = graph.scopes().collect();
            let cards = Cards::of(c, &doc, &graph, &scopes).await;
            scopes.iter().map(|s| cards.look(&graph, s)).collect()
        }
        false => Vec::new(),
    };
    if lines {
        texts::hide_places(c, &mut graph, &mut values).await;
        let beside = Beside {
            whole: Some("get_graph"),
            values,
            places: &places,
            cut: &cut,
        };
        let types = Types::of(c, &graph).await;
        return Ok(Reply::json(&GraphLines {
            lines: lines_with(&graph, &types, &Which::All, &beside),
            doc,
            revision,
            arrangement,
        }));
    }
    let answer = GraphAnswer {
        arrangement,
        doc,
        revision,
        graph: GraphView {
            // Set/Get pairs are edges the compiler resolves; list them so they read as links.
            named_wires: named_wires(whole.as_ref().unwrap_or(&graph), &graph),
            frame_modes,
            graph,
        },
        cut,
        scopes: places,
        values,
    };
    let mut v = serde_json::to_value(&answer).map_err(|e| Reply::error(e.to_string()))?;
    if !a.include_layout
        && let Some(graph) = v["graph"].as_object_mut()
    {
        graph.remove("layout");
    }
    if c.assets.leaves() {
        crate::assets::hide(&mut v["graph"]);
    }
    Ok(Reply::json(&v))
}

/// Every named wire (graft.std Set and Get): its scope, name, the Sets that give it (more than one is
/// an error) and the Gets that read it; each Get's `value` stands for what feeds the Set's `value`. Of a `part` those one
/// of its nodes is on.
fn named_wires(graph: &GraphDoc, part: &GraphDoc) -> Vec<NamedWire> {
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
            let sets = wires.sets.get(name).into_iter().flatten();
            let mut on = sets.chain(wires.gets_of(name));
            if !on.any(|id| part.node(&scope, id).is_some()) {
                continue;
            }
            let sets = wires.sets.get(name).into_iter().flatten();
            out.push(NamedWire {
                scope: scope.to_string(),
                name: name.clone(),
                sets: sets.map(ToString::to_string).collect(),
                gets: wires.gets_of(name).map(ToString::to_string).collect(),
            });
        }
    }
    out
}

/// Every bypassed or muted frame: its scope, id, title, mode and the nodes whose mode it sets.
fn frame_modes(graph: &GraphDoc) -> Vec<FrameState> {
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
            out.push(FrameState {
                scope: scope.to_string(),
                frame: id.to_string(),
                title: f.title.clone(),
                mode: json!(f.mode),
                nodes,
            });
        }
    }
    out
}

/// The ops of an edit as `edit_graph` reads them.
pub async fn edit_ops_of(c: &Call<'_>, given: &[Value]) -> Result<Vec<EditOp>, Reply> {
    let mut ops = Vec::with_capacity(given.len());
    for (i, v) in given.iter().enumerate() {
        let mut op = normalize_op(v.clone());
        let name = op["op"].as_str().unwrap_or_default().to_owned();
        // Without a name the form is wrong; otherwise a refusal is about the asset or the user's answer.
        let named = op["name"].is_string();
        (assets::fill_bind(c, &mut op).await)
            .map_err(|r| if named { r } else { with_form(r, &name) })?;
        ops.push(
            serde_json::from_value::<EditOp>(op)
                .map_err(|e| with_form(bad_args("edit_graph", format!("ops[{i}]: {e}")), &name))?,
        );
    }
    Ok(ops)
}

pub async fn edit_graph(c: &Call<'_>, a: Args) -> ToolResult {
    let a: args::EditGraph = parse("edit_graph", a)?;
    let given = match (a.ops, a.undo) {
        (Some(ops), None) => ops,
        (None, Some(edit)) => {
            let doc = c.doc(a.doc).await?;
            let undone = c
                .engine
                .undo_edit(
                    doc.clone(),
                    edit,
                    a.base_revision,
                    c.origin(),
                    c.turn.clone(),
                    a.preview,
                )
                .await?;
            return Ok(edited(c, doc, undone.applied, undone.kept, a.preview, &[]).await);
        }
        _ => {
            return Err(bad_args(
                "edit_graph",
                "give ops, or undo with the id of an edit",
            ));
        }
    };
    let doc = c.doc(a.doc).await?;
    let ops = edit_ops_of(c, &given).await?;
    let tx = Transaction {
        ops,
        label: a.label,
        coalesce: c.turn.clone(),
    };
    let engine = c.engine;
    let applied = match a.preview {
        true => {
            engine
                .preview_edit(doc.clone(), tx, a.base_revision, c.origin())
                .await
        }
        false => {
            engine
                .edit_graph(doc.clone(), tx, a.base_revision, c.origin())
                .await
        }
    };
    let applied = applied.map_err(|e| {
        // Which op it was, as far as the error tells.
        let at = match &e {
            CoreError::Edit {
                edit: EditError::InvalidOp { index, .. },
            } => Some(*index),
            CoreError::Edit {
                edit: EditError::StaleRevision { .. },
            } => None,
            CoreError::Edit { .. } if given.len() == 1 => Some(0),
            _ => None,
        };
        let op = at.and_then(|i| given.get(i)?["op"].as_str());
        let refusal = Reply::from(e);
        match op.filter(|op| !edit_ops::is_common(op)) {
            Some(op) => with_form(refusal, op),
            None => refusal,
        }
    })?;
    Ok(edited(c, doc, applied, Vec::new(), a.preview, &given).await)
}

/// A refusal with the fields of the op it is about and a correct one, so that the next try is right.
fn with_form(mut refusal: Reply, op: &str) -> Reply {
    if let Some(form) = edit_ops::form(op)
        && let Some(ContentBlock::Text(t)) = refusal.content.first_mut()
    {
        t.text.push('\n');
        t.text.push_str(&form);
    }
    refusal
}

async fn edited(
    c: &Call<'_>,
    doc: DocId,
    mut applied: Applied,
    kept: Vec<Kept>,
    preview: bool,
    ops: &[Value],
) -> Reply {
    names::problems(c.assets, &mut applied.diagnostics);
    Reply::json(&Edited {
        // The names of a preview are not in the document.
        assets: match preview {
            true => Vec::new(),
            false => names::after_edit(c, &doc, ops).await,
        },
        doc,
        revision: applied.revision,
        id_map: applied.id_map,
        changes: applied.changes,
        diagnostics: applied.diagnostics,
        fitting: applied.fitting,
        applied: preview.then_some(false),
        edit: applied.edit,
        summary: applied.summary,
        kept,
    })
}

/// Ops without a scope field: every other op is given `"scope": "root"` when it names none.
const UNSCOPED: &[&str] = &[
    "set_subgraph_interface",
    "change_sockets",
    "remove_subgraph",
    "expose_input",
    "unexpose_input",
    "expose_output",
    "unexpose_output",
    "set_meta",
    "set_run_count",
    "set_requires",
    "set_bank",
    "bind_asset",
    "unbind_asset",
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
    Ok(Reply::json(&Selected { selection }))
}

/// The groups of `validate_graph`, about 800 tokens.
const SUMMARY_BYTES: usize = 2_500;

pub async fn validate_graph(c: &Call<'_>, a: Args) -> ToolResult {
    let mut a: args::Validate = parse("validate_graph", a)?;
    let src = c
        .source(a.doc.take(), a.path.take(), a.graph.take())
        .await?;
    let plain = a.is_plain();
    // What the run would do is long: it is told to who asks how far a run would get.
    let path = a.targets.is_some()
        || !a.hold.is_empty()
        || a.level.is_some_and(|l| l >= CheckLevel::Execution);
    let req = CheckRequest {
        source: src.clone(),
        level: a.level,
        targets: jobs::targets("validate_graph", a.targets.take())?,
        hold: jobs::hold(&a.hold),
    };
    let mut found = match c.engine.check(req).await {
        // The app that is running may be from before 0.1.6.
        Err(CoreError::Other { message }) if plain && message.contains("older than this") => {
            CheckReport {
                problems: c.engine.validate(src.clone()).await?,
                ..CheckReport::default()
            }
        }
        found => found?,
    };
    found.path = found.path.filter(|_| path);
    names::problems(c.assets, &mut found.problems.0);
    let ok = !found.problems.has_errors();
    let doc = match &src {
        GraphSource::Graph { graph, .. } => Some(graph.clone()),
        GraphSource::Doc { doc } => (c.engine.get_graph(doc.clone()).await.ok()).map(|(_, g)| g),
        GraphSource::Recipe { .. } => None,
    };
    let summary = doc.map(|doc| {
        let near: Vec<(Scope, NodeId)> = (found.problems.0.iter())
            .filter(|d| a.node.is_some() && a.lists(d))
            .filter_map(|d| Some((d.scope.clone(), d.node.clone()?)))
            .collect();
        let how = Grouping {
            near: &near,
            fresh: &[],
            bytes: Some(SUMMARY_BYTES),
        };
        summarize(&doc, &found.problems.0, how)
    });
    found.problems.0.retain(|d| a.lists(d));
    let past = a.offset.min(found.problems.0.len());
    found.problems.0.drain(..past);
    let limit = a.limit.unwrap_or(usize::MAX);
    found.problems.0.truncate(limit);
    if let Some(path) = &mut found.path {
        path.more_runs = path.runs.len().saturating_sub(limit);
        path.more_not_run = path.not_run.len().saturating_sub(limit);
        path.runs.truncate(limit);
        path.not_run.truncate(limit);
    }
    Ok(Reply::json(&Validated {
        assets: names::became(c, src).await,
        ok,
        diagnostics: found.problems,
        summary,
        path: found.path,
        unproven: found.unproven,
    }))
}

/// An agent's save or export replaces only what this workflow wrote: its own file, or one that holds the same workflow.
/// A folder that is there is the engine's to refuse: it replaces nothing in one.
async fn may_replace(c: &Call<'_>, doc: &DocId, target: &std::path::Path) -> Result<(), Reply> {
    let target = std::path::absolute(target).unwrap_or_else(|_| target.to_path_buf());
    if target.symlink_metadata().is_err() || target.is_dir() {
        return Ok(());
    }
    let open = c.engine.list_documents().await?;
    let own = open.into_iter().find(|d| d.doc == *doc);
    if own.and_then(|d| d.path).is_some_and(|own| own == target) {
        return Ok(());
    }
    let (_, graph) = c.engine.get_graph(doc.clone()).await?;
    let same = tokio::task::spawn_blocking({
        let target = target.clone();
        move || graft_core::workflow_id_in(&target)
    });
    if same.await.ok().flatten().as_ref() == Some(&graph.id) {
        return Ok(());
    }
    Err(Reply::error(format!(
        "{} is there already and is not of this workflow: take another name",
        target.display()
    )))
}

pub(crate) async fn save_graph(c: &Call<'_>, a: Args) -> ToolResult {
    let a: args::Save = parse("save_graph", a)?;
    let doc = c.doc(a.doc).await?;
    if let Some(path) = &a.path {
        may_replace(c, &doc, &graft_core::types::docfile::save_path(path)).await?;
    }
    let path = c.engine.save_document(doc, a.path).await?;
    Ok(Reply::json(&Saved { path }))
}

/// Closes a document without saving (the user is asked about unsaved changes only in the app).
pub async fn close_document(c: &Call<'_>, a: Args) -> ToolResult {
    let a: args::DocOnly = parse("close_document", a)?;
    let doc = c.doc(a.doc).await?;
    workflows::close(c, doc).await
}

pub async fn set_active_document(c: &Call<'_>, a: Args) -> ToolResult {
    let a: args::DocOnly = parse("set_active_document", a)?;
    let doc = c.doc(a.doc).await?;
    c.engine.set_active_document(doc.clone()).await?;
    Ok(Reply::json(&Activated { active: doc }))
}

/// Writes the document and every input file it names as a portable bundle.
pub async fn export_workflow(c: &Call<'_>, a: Args) -> ToolResult {
    let a: args::ExportWorkflow = parse("export_workflow", a)?;
    let doc = c.doc(a.doc).await?;
    may_replace(c, &doc, &a.path).await?;
    // The files of assets go along only when the user exports it.
    let options = graft_core::ExportOptions {
        vendor_plugins: a.vendor_plugins,
        assets: Some(false),
        ..Default::default()
    };
    let mut report = (c.engine)
        .export_workflow_with(doc, a.path, options)
        .await?;
    assets::hide_files(c, &mut report).await;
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
    let a: args::ListModels = parse("list_models", a)?;
    let query = ModelQuery {
        kind: a.kind,
        arch: a.arch,
        query: a.query,
        folder: a.folder,
    };
    let mut rows: Vec<ModelRow> = match a.resolve.is_some() || a.rescan {
        true => {
            let req = ModelFind {
                query,
                resolve: a.resolve,
                rescan: a.rescan,
            };
            let found = c.engine.find_models(req).await?;
            found.into_iter().map(ModelRow::from).collect()
        }
        false => crate::models::rows(c, query).await?,
    };
    rows.truncate(a.limit.unwrap_or(usize::MAX));
    Ok(Reply::named("models", &rows))
}
