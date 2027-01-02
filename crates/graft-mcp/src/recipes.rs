//! Recipe tools: every published recipe (recipes folder, or an open document with
//! `meta.recipe.publish`) that declares an interface becomes a typed tool `recipe_<slug>`.
//! Interface inputs only use constant-capable types (`types.md` §5); anything else is left out.

use crate::{
    call::Call,
    jobs::{keep_back, mcp_request, report, start},
    outputs::outputs_reply,
    reply::{Reply, ToolResult, bad_args},
    tools::schema_object,
    wait::wait_for,
};
use graft_core::{
    DocId, EngineApi, EngineEvent, GraphSource, ModelQuery, RunTargets,
    graph::{GraphDoc, Interface, InterfacePort, Revision},
    types::{Constraints, Type, TypeExpr},
};
use rmcp::model::{Tool, ToolAnnotations};
use serde_json::{Map, Value, json};
use std::{
    collections::{BTreeMap, HashMap, hash_map::DefaultHasher},
    hash::{Hash, Hasher},
    sync::Arc,
    time::Duration,
};

pub(crate) const PREFIX: &str = "recipe_";

#[derive(Clone, Debug)]
pub struct RecipeTool {
    pub slug: String,
    pub title: String,
    pub description: String,
    pub source: GraphSource,
    pub interface: Interface,
}

fn slug_ok(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

fn has_interface(i: &Interface) -> bool {
    !i.inputs.is_empty() || !i.outputs.is_empty()
}

/// Recipes from the folder, then published open documents (a document replaces the recipe of the
/// same slug: it holds the latest edits).
pub async fn collect(engine: &Arc<dyn EngineApi>, known: &Known) -> Vec<RecipeTool> {
    let mut by_slug: BTreeMap<String, RecipeTool> = BTreeMap::new();
    match engine.list_recipes().await {
        Ok(list) => {
            for r in list
                .into_iter()
                .filter(|r| slug_ok(&r.slug) && has_interface(&r.interface))
            {
                by_slug.insert(
                    r.slug.clone(),
                    RecipeTool {
                        slug: r.slug.clone(),
                        title: r.title,
                        description: r.description,
                        source: GraphSource::Recipe { slug: r.slug },
                        interface: r.interface,
                    },
                );
            }
        }
        Err(e) => tracing::warn!("recipes not listed: {}", crate::reply::code(e)),
    }
    let documents = engine.list_documents().await.unwrap_or_default();
    let mut read = known.0.lock().await;
    read.retain(|doc, _| documents.iter().any(|d| d.doc == *doc));
    for d in documents {
        // A Graft of a release before does not say which are recipes.
        if d.recipe == Some(false) {
            read.remove(&d.doc);
            continue;
        }
        let had = read.get(&d.doc).filter(|(at, _)| *at == d.revision);
        let found = match had {
            Some((_, found)) => found.clone(),
            None => {
                let Ok((at, graph)) = engine.get_graph(d.doc.clone()).await else {
                    continue;
                };
                let found = published(&d.doc, &graph);
                read.insert(d.doc, (at, found.clone()));
                found
            }
        };
        if let Some(tool) = found {
            by_slug.insert(tool.slug.clone(), tool);
        }
    }
    by_slug.into_values().collect()
}

/// The open workflows that were read for their recipes, as long as they have the same revision.
#[derive(Debug, Default)]
pub struct Known(tokio::sync::Mutex<HashMap<DocId, (Revision, Option<RecipeTool>)>>);

fn published(doc: &DocId, graph: &GraphDoc) -> Option<RecipeTool> {
    let meta = graph.meta.recipe.as_ref();
    let meta = meta.filter(|m| m.publish && slug_ok(&m.slug))?;
    has_interface(&graph.interface).then(|| RecipeTool {
        slug: meta.slug.clone(),
        title: graph.meta.title.clone(),
        description: meta.description.clone(),
        source: GraphSource::Doc { doc: doc.clone() },
        interface: graph.interface.clone(),
    })
}

/// `kind` is the model kind, or `dir:<kind>` for model folders.
async fn model_names(engine: &Arc<dyn EngineApi>, kind: &str) -> Vec<String> {
    let (kind, folder) = match kind.strip_prefix("dir:") {
        Some(k) => (k, true),
        None => (kind, false),
    };
    let q = ModelQuery {
        kind: Some(kind.to_owned()),
        folder: Some(folder),
        ..ModelQuery::default()
    };
    engine
        .list_models(q)
        .await
        .map(|m| m.into_iter().map(|e| e.name).collect())
        .unwrap_or_default()
}

/// Names of the models each `ModelFile<kind>` input of the interface may take.
async fn models_for(
    engine: &Arc<dyn EngineApi>,
    iface: &Interface,
) -> BTreeMap<String, Vec<String>> {
    let mut out = BTreeMap::new();
    for i in &iface.inputs {
        let mut ty = &i.port.ty;
        while let TypeExpr::List(inner) = ty {
            ty = inner;
        }
        if let TypeExpr::Concrete(t) = ty {
            let mut t = t;
            while let Type::List(inner) = t {
                t = inner;
            }
            if let Some((kind, folder)) = t.model_kind() {
                let k = if folder {
                    format!("dir:{kind}")
                } else {
                    kind.as_str().to_owned()
                };
                if !out.contains_key(&k) {
                    let names = model_names(engine, &k).await;
                    out.insert(k, names);
                }
            }
        }
    }
    out
}

fn number(v: f64) -> Value {
    if v.fract() == 0.0 && v.abs() < 9e15 {
        json!(v as i64)
    } else {
        json!(v)
    }
}

/// JSON schema of one constant-capable type; `None` for a type with no constant form.
fn type_schema(t: &Type, c: &Constraints, models: &BTreeMap<String, Vec<String>>) -> Option<Value> {
    let mut s = Map::new();
    let mut put = |k: &str, v: Value| {
        s.insert(k.into(), v);
    };
    match t {
        Type::Int | Type::Float => {
            put(
                "type",
                json!(if matches!(t, Type::Int) {
                    "integer"
                } else {
                    "number"
                }),
            );
            if let Some(m) = c.min {
                put("minimum", number(m));
            }
            if let Some(m) = c.max {
                put("maximum", number(m));
            }
        }
        Type::String => {
            put("type", json!("string"));
            if !c.choices.is_empty() {
                put("enum", json!(c.choices));
            }
        }
        Type::Bool => put("type", json!("boolean")),
        Type::Seed => put(
            "oneOf",
            json!([{"type": "integer", "minimum": 0}, {"type": "string", "enum": ["random"]}]),
        ),
        Type::File(mime) => {
            put("type", json!("string"));
            let ext = if c.extensions.is_empty() {
                String::new()
            } else {
                format!(" ({})", c.extensions.join(", "))
            };
            put(
                "description",
                json!(format!("Path of a file of type {mime}{ext}.")),
            );
        }
        Type::ModelFile(kind) | Type::ModelDir(kind) => {
            let folder = matches!(t, Type::ModelDir(_));
            let key = if folder {
                format!("dir:{kind}")
            } else {
                kind.to_string()
            };
            let what = if folder { "model folder" } else { "model" };
            put("type", json!("string"));
            match models.get(&key).filter(|n| !n.is_empty()) {
                Some(names) => put("enum", json!(names)),
                None => put(
                    "description",
                    json!(format!("A {kind} {what} name (none registered right now).")),
                ),
            }
        }
        Type::List(inner) => {
            put("type", json!("array"));
            put(
                "items",
                type_schema(inner, &Constraints::default(), models)?,
            );
        }
        _ => return None,
    }
    Some(Value::Object(s))
}

/// A stored constant as the tool argument that means it (the inverse of [`constant`]); `None` when no
/// argument does (an `increment` seed).
fn argument(t: &Type, v: &Value) -> Option<Value> {
    match t {
        Type::Seed => match v.get("mode").and_then(Value::as_str) {
            Some("random") => Some(json!("random")),
            Some("fixed") => v.get("value").cloned(),
            Some(_) => None,
            None => Some(v.clone()),
        },
        Type::ModelFile(_) | Type::ModelDir(_) => v
            .get("name")
            .cloned()
            .or_else(|| v.is_string().then(|| v.clone())),
        Type::File(_) => v
            .get("path")
            .cloned()
            .or_else(|| v.is_string().then(|| v.clone())),
        Type::List(inner) => v
            .as_array()
            .map(|items| Value::Array(items.iter().filter_map(|i| argument(inner, i)).collect())),
        _ => Some(v.clone()),
    }
}

fn port_schema(p: &InterfacePort, models: &BTreeMap<String, Vec<String>>) -> Option<Value> {
    let TypeExpr::Concrete(t) = &p.ty else {
        return None;
    };
    let mut s = type_schema(t, &p.constraints, models)?;
    let o = s.as_object_mut()?;
    if graft_core::graph::size::is_size_input(p) {
        // Any WxH within the node's limits, not only the presets.
        o.remove("enum");
        o.insert("pattern".into(), json!("^[0-9]+x[0-9]+$"));
        let presets: Vec<&String> = p
            .constraints
            .choices
            .iter()
            .filter(|c| *c != "custom")
            .collect();
        o.insert("examples".into(), json!(presets));
        o.insert(
            "description".into(),
            json!("Width x height, e.g. 1920x1080: a preset or any size the node takes."),
        );
    }
    if let Some(d) = p.default.as_ref().and_then(|d| argument(t, d)) {
        o.insert("default".into(), d);
    }
    if let Some(l) = &p.label {
        let prior = o
            .get("description")
            .and_then(Value::as_str)
            .map(|d| format!(" {d}"))
            .unwrap_or_default();
        o.insert("description".into(), json!(format!("{l}.{prior}")));
    }
    Some(s)
}

/// The tool definitions for the current recipes.
pub async fn definitions(engine: &Arc<dyn EngineApi>, recipes: &[RecipeTool]) -> Vec<Tool> {
    let mut tools = Vec::with_capacity(recipes.len());
    for r in recipes {
        let models = models_for(engine, &r.interface).await;
        let mut props = Map::new();
        let mut skipped = Vec::new();
        for i in &r.interface.inputs {
            match port_schema(&i.port, &models) {
                Some(s) => {
                    props.insert(i.port.name.to_string(), s);
                }
                None => skipped.push(i.port.name.to_string()),
            }
        }
        let mut desc = format!("Run the recipe \"{}\".", r.title);
        if !r.description.is_empty() {
            desc.push_str(&format!(" {}", r.description.trim_end_matches('.')));
            desc.push('.');
        }
        desc.push_str(" Runs it, waits, and returns its outputs like get_outputs (image blocks plus paths, text inline). Every input is optional: the graph's own value is the default.");
        if !skipped.is_empty() {
            desc.push_str(&format!(
                " Inputs without a constant form are not offered: {}.",
                skipped.join(", ")
            ));
        }
        let schema = json!({"type": "object", "properties": props, "additionalProperties": false});
        let tool = Tool::new(format!("{PREFIX}{}", r.slug), desc, schema_object(schema))
            .annotate(ToolAnnotations::new().read_only(false).open_world(false));
        tools.push(tool);
    }
    tools
}

/// An argument as the engine stores a constant of that type (`types.md` §5).
fn constant(t: &Type, v: Value) -> Value {
    match (t, v) {
        (Type::Seed, Value::String(s)) if s == "random" => json!({"mode": "random"}),
        (Type::Seed, v @ Value::Number(_)) => json!({"mode": "fixed", "value": v}),
        (Type::ModelFile(kind), Value::String(name)) => {
            json!({"name": name, "kind": kind.as_str()})
        }
        (Type::ModelDir(kind), Value::String(name)) => {
            json!({"name": name, "kind": kind.as_str(), "folder": true})
        }
        (Type::File(_), Value::String(path)) => json!({"path": path}),
        (Type::List(inner), Value::Array(items)) => {
            Value::Array(items.into_iter().map(|i| constant(inner, i)).collect())
        }
        (_, v) => v,
    }
}

pub async fn call(c: &Call<'_>, slug: &str, args: Option<Map<String, Value>>) -> ToolResult {
    let tool = format!("{PREFIX}{slug}");
    let recipes = collect(c.engine, c.assets.recipes()).await;
    let Some(r) = recipes.iter().find(|r| r.slug == slug) else {
        return Err(Reply::error(format!(
            "{tool} is not published any more; call tools/list again"
        )));
    };
    let args = args.unwrap_or_default();
    let mut inputs = BTreeMap::new();
    for (name, v) in args {
        let Some(port) = r
            .interface
            .inputs
            .iter()
            .find(|i| i.port.name.as_str() == name)
        else {
            let known: Vec<_> = r
                .interface
                .inputs
                .iter()
                .map(|i| i.port.name.to_string())
                .collect();
            return Err(bad_args(
                &tool,
                format!(
                    "unknown input {name:?}; this recipe takes: {}",
                    known.join(", ")
                ),
            ));
        };
        let value = match &port.port.ty {
            TypeExpr::Concrete(t) => constant(t, v),
            _ => v,
        };
        inputs.insert(name, value);
    }
    let targets = if r.interface.outputs.is_empty() {
        RunTargets::AllOutputs
    } else {
        RunTargets::Interface
    };
    let events = c.engine.subscribe();
    let jobs = start(c, mcp_request(c, r.source.clone(), inputs, targets, 1)).await?;
    let mut outcome = wait_for(c, events, &jobs, None).await?;
    if outcome
        .snapshots
        .iter()
        .any(|s| s.status != graft_core::JobStatus::Succeeded)
    {
        keep_back(c, &mut outcome.snapshots).await;
        return Ok(report(&jobs, &outcome));
    }
    let mut reply = outputs_reply(c, jobs[0].clone(), true, 512).await?;
    if !outcome.approvals.is_empty() {
        reply.content.push(rmcp::model::ContentBlock::text(
            json!({"approvals": outcome.approvals}).to_string(),
        ));
    }
    Ok(reply)
}

/// A hash of the recipe tool list: it changes when a tool appears, vanishes or changes its schema.
pub fn fingerprint(tools: &[Tool]) -> u64 {
    let mut h = DefaultHasher::new();
    for t in tools {
        t.name.hash(&mut h);
        t.description.hash(&mut h);
        serde_json::to_string(&*t.input_schema)
            .unwrap_or_default()
            .hash(&mut h);
    }
    h.finish()
}

fn affects_recipes(e: &EngineEvent) -> bool {
    match e {
        EngineEvent::RecipesChanged
        | EngineEvent::ModelsChanged
        | EngineEvent::DocOpened { .. }
        | EngineEvent::DocClosed { .. } => true,
        EngineEvent::DocChanged { changes, .. } => {
            changes.meta_changed || changes.interface_changed
        }
        _ => false,
    }
}

/// Watches the engine and sends `notifications/tools/list_changed` when the recipe tools changed.
/// Ends when the client goes away.
pub async fn watch(
    engine: Arc<dyn EngineApi>,
    peer: rmcp::Peer<rmcp::RoleServer>,
    last: Arc<std::sync::Mutex<u64>>,
    known: Arc<Known>,
) {
    let events = engine.subscribe();
    while let Ok(first) = events.recv().await {
        if !affects_recipes(&first) {
            continue;
        }
        // A burst of events (opening a document, a recipe save) is one refresh.
        tokio::time::sleep(Duration::from_millis(150)).await;
        let mut all = matches!(first, EngineEvent::RecipesChanged);
        while let Ok(more) = events.try_recv() {
            all |= matches!(more, EngineEvent::RecipesChanged);
        }
        // Another Graft can be at the other end now, whose revisions are its own.
        if all {
            known.0.lock().await.clear();
        }
        let tools = definitions(&engine, &collect(&engine, &known).await).await;
        let fp = fingerprint(&tools);
        let changed = {
            let mut g = last.lock().expect("fingerprint lock");
            std::mem::replace(&mut *g, fp) != fp
        };
        if changed && peer.notify_tool_list_changed().await.is_err() {
            break;
        }
    }
}
