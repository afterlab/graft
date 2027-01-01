//! The static tool definitions: names, descriptions (written for the agent) and input schemas.

use graft_core::graph::{Item, Transaction};
use rmcp::model::{JsonObject, Tool, ToolAnnotations};
use schemars::JsonSchema;
use serde_json::{Map, Value, json};
use std::{collections::BTreeSet, sync::Arc};

pub(crate) fn schema_object(v: Value) -> Arc<JsonObject> {
    match v {
        Value::Object(m) => Arc::new(m),
        _ => Arc::new(Map::new()),
    }
}

fn tool(name: &'static str, description: &str, schema: Value, read_only: bool) -> Tool {
    Tool::new(name, description.to_owned(), schema_object(schema)).annotate(
        ToolAnnotations::new()
            .read_only(read_only)
            .open_world(false),
    )
}

/// A schemars schema as plain JSON; its `$defs` are moved into `defs` so several can share one root.
fn schema_of<T: JsonSchema>(defs: &mut Map<String, Value>) -> Value {
    let mut v = serde_json::to_value(schemars::schema_for!(T)).unwrap_or(Value::Null);
    if let Some(o) = v.as_object_mut() {
        o.remove("$schema");
        if let Some(Value::Object(d)) = o.remove("$defs") {
            defs.extend(d);
        }
    }
    v
}

/// What an agent reads before it writes its first edit. The examples build on each other from an empty
/// document (`tests/agent.rs` sends them as they stand).
const EDIT_GRAPH: &str = r#"Edit a document: the ops run in order as one undoable step, all or nothing (a refusal names the op and changes nothing). The user sees the edit live.
scope is the graph an op works in: "root" (the top graph) or a subgraph id. Every op takes it, except expose_*, unexpose_*, set_meta and the subgraph ops that take an id.
A port is "node:port". A node input is {"value": v} or {"from": "node:port"}. Choose the node ids yourself; later ops can use them, in the same call too. describe_node gives a type's ports and a ready add_node op; list_models gives the name of a model input. Positions may be left out. A graph makes something when it ends in an output node (SaveImage).
Returns revision, id_map (the ids given), changes and diagnostics (what is still missing); when a model was wired into a Sampler, also fitting: the steps, CFG, sampler and scheduler that fit that model and, in ops, the set_input edits that give them (send them as the next edit; this one sets none).
Examples:
{"op":"add_node","scope":"root","id":"ckpt","type":"graft.core@1.0/LoadCheckpoint","inputs":{"ckpt":{"value":{"name":"NAME","kind":"checkpoint"}}}}
{"op":"add_node","scope":"root","id":"pos","type":"graft.core@1.0/TextEncodeSDXL","inputs":{"clip":{"from":"ckpt:clip"},"text":{"value":"a red fox"}}}
{"op":"add_node","scope":"root","id":"latent","type":"graft.core@1.0/EmptyLatent","inputs":{"arch":{"value":"sdxl"}}}
{"op":"add_node","scope":"root","id":"sampler","type":"graft.core@1.0/Sampler","inputs":{"model":{"from":"ckpt:model"},"positive":{"from":"pos:conditioning"}}}
{"op":"connect","scope":"root","from":"latent:latent","to":"sampler:latent"}
{"op":"set_input","scope":"root","to":"sampler:steps","value":20}
{"op":"add_node","scope":"root","id":"decode","type":"graft.core@1.0/VAEDecode","inputs":{"vae":{"from":"ckpt:vae"},"latent":{"from":"sampler:latent"}}}
{"op":"add_node","scope":"root","id":"save","type":"graft.core@1.0/SaveImage","inputs":{"images":{"from":"decode:image"}}}
{"op":"expose_input","input":{"name":"prompt","type":"String","bind":["pos:text"]}}
{"op":"expose_output","output":{"name":"image","from":"decode:image"}}"#;

const TIDY_WORKFLOW: &str = r#"Tidy a document's arrangement in one undoable step; links, inputs, modes, titles, interface and subgraphs never change. Locked nodes and frames stay. A frame goes with its nodes; one left empty, or that would cut through another, is removed.
moves: {"ids": [...], "to": [x, y]} puts the group's top-left corner there; "by": [dx, dy] moves each by a step.
layout: each stage a band, inside it the data flows left to right (a node right of every node of its stage it reads from). stages: ordered {"name", "nodes"}; without them all is one stage. stages_as: "columns" (default, side by side) or "rows". nodes: only these, where they were. Each named stage gets a frame with its title (the old one that held most of it, with its color); frames: false for none.
frames: one {"do"} each: add (title, nodes, color), rename (id, title), color, fit, move (to or by, with its contents), remove (its nodes stay). id may be the title.
name: what the tab shows. No file yet: the title, in the same step. Saved: the file is renamed in its folder after the user is asked (not in Undo); shipped examples keep theirs.
Example: {"layout": {"stages": [{"name": "Models", "nodes": ["ckpt"]}, {"name": "Sampling", "nodes": ["pos", "sampler"]}, {"name": "Output", "nodes": ["decode", "save"]}]}, "name": "Portrait"}
Returns revision, moved, stages, what stayed (locked, locked_frames), what became of each frame (frames), title, renamed or not_renamed (why), and arrangement as in get_graph: mend its issues."#;

fn tidy_schema() -> Value {
    let ids = json!({"type": "array", "items": {"type": "string"}});
    // [x, y]; another number of them is refused.
    let point = json!({"type": "array", "items": {"type": "number"}});
    object(
        json!({
            "doc": {"type": "string", "description": DOC},
            "scope": {"type": "string", "description": "root (default) or a subgraph id"},
            "moves": {"type": "array", "items": object(json!({"ids": ids, "to": point, "by": point}), &["ids"])},
            "layout": object(
                json!({
                    "nodes": ids,
                    "stages": {"type": "array", "items": object(json!({"name": {"type": "string"}, "nodes": ids}), &["nodes"])},
                    "frames": {"type": "boolean", "default": true},
                    "stages_as": {"type": "string", "enum": ["rows", "columns"], "default": "columns"},
                }),
                &[],
            ),
            "frames": {"type": "array", "items": object(
                json!({
                    "do": {"type": "string", "enum": ["add", "rename", "color", "fit", "move", "remove"]},
                    "id": {"type": "string"}, "title": {"type": "string"}, "nodes": ids, "color": {"type": "string", "description": "label1..label8"}, "to": point, "by": point,
                }),
                &["do"],
            )},
            "name": {"type": "string"},
            "label": {"type": "string", "description": "The undo step's name"},
            "base_revision": {"type": "integer", "minimum": 0},
        }),
        &[],
    )
}

/// Ops only the app sends. They are read here too, but every client loads this schema, so it leaves them out.
const APP_OPS: &[&str] = &[
    "paste",
    "restore",
    "set_requires",
    "set_run_count",
    "set_viewport",
    "unbind_asset",
];

const DOC: &str = "Document id; default: the active one.";

fn object(props: Value, required: &[&str]) -> Value {
    let mut schema = json!({"type": "object", "properties": props, "additionalProperties": false});
    if !required.is_empty() {
        schema["required"] = json!(required);
    }
    schema
}

fn edit_graph_schema() -> Value {
    let mut defs = Map::new();
    let tx = schema_of::<Transaction>(&mut defs);
    let ops = tx
        .pointer("/properties/ops")
        .cloned()
        .unwrap_or_else(|| json!({"type": "array", "items": {"type": "object"}}));
    shorten(&mut defs);
    let mut s = object(
        json!({
            "doc": {"type": "string", "description": DOC},
            "base_revision": {"type": "integer", "minimum": 0, "description": "The revision you read. The edit is refused with stale_revision when the document moved on."},
            "label": {"type": "string", "description": "The undo step's name, e.g. 'add hires fix'."},
            "ops": ops,
        }),
        &["ops"],
    );
    s["$defs"] = Value::Object(defs);
    s
}

/// Cuts the edit schema down to what an agent writes: the app's own ops, the widget of an interface
/// input (it follows from the type), the content of the assets that names stand for (the engine fills it in) and null
/// defaults go, then every definition nothing names any more.
fn shorten(defs: &mut Map<String, Value>) {
    if let Some(ops) = defs
        .get_mut("EditOp")
        .and_then(|e| e.get_mut("oneOf"))
        .and_then(Value::as_array_mut)
    {
        ops.retain(|op| {
            let name = op.pointer("/properties/op/const").and_then(Value::as_str);
            !name.is_some_and(|n| APP_OPS.contains(&n))
        });
        for op in ops {
            if op.pointer("/properties/op/const") == Some(&json!("bind_asset"))
                && let Some(p) = op.get_mut("properties").and_then(Value::as_object_mut)
            {
                p.remove("asset");
            }
        }
    }
    for port in ["InterfaceInput", "InterfacePort"] {
        if let Some(p) = defs
            .get_mut(port)
            .and_then(|p| p.get_mut("properties"))
            .and_then(Value::as_object_mut)
        {
            p.remove("widget");
        }
    }
    // What these say is for who writes Graft or a plugin.
    for at in [
        "/InterfacePort",
        "/InterfaceInput",
        "/InterfacePort/properties/aliases",
        "/InterfaceInput/properties/aliases",
        "/InterfaceOutput/properties/aliases",
        "/Constraints/properties/arch_choices",
        "/Constraints/properties/plugin_choices",
        "/Constraints/properties/choice_aliases",
        // What the names and the values say already.
        "/Bank/anyOf/1/properties/sources",
        "/Frame/properties/locked",
        "/Frame/properties/mode",
        "/FrameMode",
        "/FrameMode/oneOf/1",
        "/FrameMode/oneOf/2",
        "/Input",
        "/ModelSource/oneOf/2",
        "/NodeLayout/properties/height",
        "/NodeLayout/properties/rows",
        "/NodeLayout/properties/locked",
        "/GraphMeta/properties/recipe",
        "/SubgraphOutput/properties/from",
        "/Note",
        "/Note/properties/rect",
    ] {
        let name = at[1..].split('/').next().unwrap_or_default();
        let rest = &at[1 + name.len()..];
        if let Some(Value::Object(o)) = defs.get_mut(name).and_then(|d| d.pointer_mut(rest)) {
            o.remove("description");
        }
    }
    defs.values_mut().for_each(drop_nulls);
    let mut used = BTreeSet::new();
    let mut next = vec!["EditOp".to_owned()];
    while let Some(name) = next.pop() {
        if let Some(d) = defs.get(&name).filter(|_| used.insert(name.clone())) {
            refs(d, &mut next);
        }
    }
    defs.retain(|name, _| used.contains(name));
}

/// Drops `"default": null` and number formats: they say nothing about what to send.
fn drop_nulls(v: &mut Value) {
    match v {
        Value::Object(o) => {
            if o.get("default").is_some_and(Value::is_null) {
                o.remove("default");
            }
            if o.get("format").is_some_and(Value::is_string) {
                o.remove("format");
            }
            o.values_mut().for_each(drop_nulls);
        }
        Value::Array(a) => a.iter_mut().for_each(drop_nulls),
        _ => {}
    }
}

/// The definitions a schema names.
fn refs(v: &Value, out: &mut Vec<String>) {
    match v {
        Value::Object(o) => {
            if let Some(name) =
                (o.get("$ref").and_then(Value::as_str)).and_then(|r| r.strip_prefix("#/$defs/"))
            {
                out.push(name.to_owned());
            }
            o.values().for_each(|v| refs(v, out));
        }
        Value::Array(a) => a.iter().for_each(|v| refs(v, out)),
        _ => {}
    }
}

fn set_selection_schema() -> Value {
    let mut defs = Map::new();
    let item = schema_of::<Item>(&mut defs);
    let mut s = object(
        json!({
            "doc": {"type": "string", "description": DOC},
            "op": {"description": "set | add | remove | toggle | clear | all. (The whole {\"op\": ..., \"items\": ...} object is accepted here too.)", "anyOf": [{"type": "string", "enum": ["set", "add", "remove", "toggle", "clear", "all"]}, {"type": "object"}]},
            "items": {"description": "For set/add/remove/toggle: the items. For all: the scope (\"root\" or a subgraph id).", "anyOf": [{"type": "array", "items": item}, {"type": "string"}]},
        }),
        &["op"],
    );
    s["$defs"] = Value::Object(defs);
    s
}

/// The static tools, in the order of `STATIC_TOOLS`.
pub fn static_tools() -> Vec<Tool> {
    let graph_arg = json!({"type": "object", "description": "A whole graph document (graft.graph JSON), instead of an open document."});
    let [
        (list, list_words, list_schema),
        (edit, edit_words, edit_schema),
    ] = crate::assets::definitions(true);
    vec![
        tool(
            "search_nodes",
            "Find node types by title, id or category; filter by an accepted or produced port type. Each hit: type (the id describe_node and add_node take), title, category, description, port signature.",
            object(
                json!({
                    "query": {"type": "string", "description": "Fuzzy text; empty lists everything (use limit)."},
                    "category": {"type": "string"},
                    "accepts": {"type": "string", "description": "Only nodes with an input accepting this type, e.g. 'Latent<flux1>'."},
                    "produces": {"type": "string", "description": "Only nodes with an output of this type."},
                    "limit": {"type": "integer", "minimum": 1, "description": "The best hits first; 10 is usually enough."},
                }),
                &[],
            ),
            true,
        ),
        tool(
            "describe_node",
            "The full spec of one node type: its ports (name, type, default, constraints), docs, add_node (a ready edit_graph op with the default inputs: set its id and values and send it) and needs (the inputs to add to it, each in the form edit_graph takes). Read it before you add a node.",
            object(
                json!({"type": {"type": "string", "description": "Full type id ('graft.core@1.0/Sampler') or a unique short one ('Sampler')."}}),
                &["type"],
            ),
            true,
        ),
        tool(
            "list_documents",
            "The open documents: id, title, path, revision, dirty, and which one the user has active.",
            object(json!({}), &[]),
            true,
        ),
        tool(
            "open_graph",
            "Open a workflow file (path; .graft, or an older .graft.json), restore the graph embedded in a Graft PNG (png), or start an empty one (new_title). Give exactly one. Returns the document id.",
            object(
                json!({"path": {"type": "string"}, "new_title": {"type": "string"}, "png": {"type": "string"}}),
                &[],
            ),
            false,
        ),
        tool(
            "list_templates",
            "The workflows Graft ships with: name (for open_template), title, description, tags and the models each loads. Starting from one is the surest way to a working graph.",
            object(
                json!({
                    "query": {"type": "string", "description": "Words for what it should make or the model, e.g. 'upscale photo'; empty lists all."},
                    "limit": {"type": "integer", "minimum": 1, "description": "The best hits first."},
                }),
                &[],
            ),
            true,
        ),
        tool(
            "open_template",
            "Open a shipped workflow as a new document, with the installed models filled in. Returns the document id; the next edits go to it.",
            object(
                json!({"name": {"type": "string", "description": "A name from list_templates, e.g. 'sdxl-text-to-image'."}}),
                &["name"],
            ),
            false,
        ),
        tool(
            "get_graph",
            "The document's graph and revision. include_layout adds node positions and arrangement (per scope: nodes [x, y, width, height] as drawn, frames, issues: overlaps, empty frames, nodes half in one, long wires; empty when tidy); without it, bypassed and muted frames as frame_modes with their nodes (a frame's mode overrides its nodes' own). Named wires (graft.std Set and Get) are listed as named_wires (scope, name, sets, gets): each Get's value is what feeds its Set's value, as if linked.",
            object(
                json!({"doc": {"type": "string", "description": DOC}, "include_layout": {"type": "boolean", "default": false}}),
                &[],
            ),
            true,
        ),
        tool("edit_graph", EDIT_GRAPH, edit_graph_schema(), false),
        tool("tidy_workflow", TIDY_WORKFLOW, tidy_schema(), false),
        tool(
            "view_workflow",
            "The document's canvas as a picture, with the issues of its arrangement. Results and asset pictures you were not shown are blank. nodes: only around these, larger.",
            object(
                json!({"doc": {"type": "string"}, "scope": {"type": "string"}, "nodes": {"type": "array", "items": {"type": "string"}}, "max_side": {"type": "integer", "minimum": 256, "maximum": 4096, "default": 1568}}),
                &[],
            ),
            true,
        ),
        tool(
            "set_selection",
            "Select nodes, reroutes, frames or links in the editor to point the user at something. Not an edit: not recorded in undo history.",
            set_selection_schema(),
            false,
        ),
        tool(
            "validate_graph",
            "Check a document (doc), a workflow file (path) or a whole graph given inline, without running it. Returns ok and the diagnostics, each with code, message, node, port and an optional one-click fix.",
            object(
                json!({"doc": {"type": "string", "description": DOC}, "path": {"type": "string"}, "graph": graph_arg}),
                &[],
            ),
            true,
        ),
        tool(
            "save_graph",
            "Save a document to its path, or to a new path. Workflows are saved as .graft. Returns the path written.",
            object(
                json!({"doc": {"type": "string", "description": DOC}, "path": {"type": "string"}}),
                &[],
            ),
            false,
        ),
        tool(
            "run",
            "Queue a run of a document (doc), a workflow file (path) or an inline graph. Returns the job ids; with wait=true the final status (with progress notifications if you pass a token; cancelling the request cancels the job). Risky actions (environment builds, side-effect nodes) need approval: see the server instructions.",
            object(
                json!({
                    "doc": {"type": "string", "description": DOC},
                    "path": {"type": "string"},
                    "graph": graph_arg,
                    "inputs": {"type": "object", "description": "Interface input values by name, e.g. {\"prompt\": \"a red fox\"}. A size input takes any \"WxH\" (\"1920x1080\"), not only its presets; the picture comes out at exactly that size."},
                    "targets": {"description": "Node ids to compute, or \"interface\" for the interface outputs. Default: every output node.", "anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "string", "enum": ["interface", "all_outputs"]}]},
                    "count": {"type": "integer", "minimum": 1, "maximum": graft_core::MAX_RUN_COUNT, "default": 1, "description": "Runs: random seeds change, increment seeds advance by one, fixed seeds stay."},
                    "wait": {"type": "boolean", "default": false},
                }),
                &[],
            ),
            false,
        ),
        tool(
            "job_status",
            "Per-node states, progress, errors and outputs of a job. With wait=true it blocks until the job ends (or timeout_s passes), sending progress notifications.",
            object(
                json!({"job_id": {"type": "string"}, "wait": {"type": "boolean", "default": false}, "timeout_s": {"type": "number", "minimum": 0}}),
                &["job_id"],
            ),
            true,
        ),
        tool(
            "cancel_job",
            "Cancel a queued or running job. Produced values stay cached.",
            object(json!({"job_id": {"type": "string"}}), &["job_id"]),
            false,
        ),
        tool(
            "queue",
            "How many runs go and wait, and why none starts. pause: only when the user asks. resume: not a pause the user made.",
            object(
                json!({"action": {"type": "string", "enum": ["status", "pause", "resume"], "default": "status"}}),
                &[],
            ),
            false,
        ),
        tool(
            "get_outputs",
            "What a job made: JSON {job_id, max_side, outputs: [{node, port, index, kind, path, manifest, mime, bytes, width, height, text?, image_block?}]}, then a PNG preview per picture, at most max_side (image_block is its index). The full-size file is at path, its settings at manifest; other media come by path only.",
            object(
                json!({"job_id": {"type": "string"}, "thumbnails": {"type": "boolean", "default": true}, "max_side": {"type": "integer", "minimum": 16, "maximum": 2048, "default": 512}}),
                &["job_id"],
            ),
            true,
        ),
        tool(list, &list_words, list_schema, true),
        tool(edit, &edit_words, edit_schema, false),
        tool(
            "list_outputs",
            "Saved files of every run, newest first, with their keep or reject mark, and the counts.",
            object(
                json!({"mark": {"enum": ["keep", "reject", "unmarked"]}, "limit": {"type": "integer", "default": 50}}),
                &[],
            ),
            true,
        ),
        tool(
            "mark_outputs",
            "Mark saved files for the user's Outputs panel. Nothing is deleted: that stays with the user.",
            object(
                json!({"paths": {"type": "array", "items": {"type": "string"}}, "mark": {"enum": ["keep", "reject", "none"]}}),
                &["paths", "mark"],
            ),
            false,
        ),
        tool(
            "close_document",
            "Close an open document without saving it (save_graph first keeps its changes).",
            object(json!({"doc": {"type": "string", "description": DOC}}), &[]),
            false,
        ),
        tool(
            "set_active_document",
            "Make a document the one the user is looking at (the default target of every other tool).",
            object(json!({"doc": {"type": "string", "description": DOC}}), &[]),
            false,
        ),
        tool(
            "export_workflow",
            "Write a document and every input file it names as a portable bundle: a .zip file or a new folder (path). The files of assets stay out (the user can export with them). Refused, naming the files, when an input file is missing. Returns the bundle path and the files stored.",
            object(
                json!({"doc": {"type": "string", "description": DOC}, "path": {"type": "string", "description": "A .zip file to write, or a folder that does not exist yet."}, "vendor_plugins": {"type": "boolean", "default": false, "description": "Also carry the source of every git plugin the workflow uses, so it opens and installs offline."}}),
                &["path"],
            ),
            false,
        ),
        tool(
            "list_plugins",
            "The installed plugins: name, version, where they come from, their Python environment and its state, node count, and problems per plugin.",
            object(json!({}), &[]),
            true,
        ),
        tool(
            "reload_plugins",
            "Re-read the plugins after editing one: changed manifests are rebuilt, open documents see the new nodes at once, changed workers restart on the next run. Returns what changed and every manifest problem.",
            object(
                json!({
                    "plugins": {"type": "array", "items": {"type": "string"}, "description": "Only these plugins. Default: every one whose manifest is out of date."},
                    "regenerate": {"type": "boolean", "default": true, "description": "false only re-reads the manifests as they are."},
                }),
                &[],
            ),
            false,
        ),
        tool(
            "plugin_versions",
            "The tags and branches of a plugin's git repository. source: a git path (owner/repo, host/path, optional //subdir) or a URL.",
            object(json!({"source": {"type": "string"}}), &["source"]),
            true,
        ),
        tool(
            "plugin_capabilities",
            "What a plugin at an exact commit can do, read from its files without running it: outside effects, pickle loading, network, other programs, native libraries, Python environment, downloads; each marked risky or not. source and version as for install_plugin.",
            object(
                json!({"source": {"type": "string"}, "version": {"type": "string"}}),
                &["source"],
            ),
            true,
        ),
        tool(
            "plugin_gc",
            "Plugin versions nothing uses, with their size. apply: true deletes them (a workflow that records one fetches it again).",
            object(json!({"apply": {"type": "boolean", "default": false}}), &[]),
            false,
        ),
        tool(
            "check_plugins",
            "The plugins a workflow records (requires.plugins: source, version, commit) that are missing or installed at another commit, each with the exact `graft plugin add …@<commit>` command. Give doc, path (a graph file) or graph.",
            object(
                json!({"doc": {"type": "string", "description": DOC}, "path": {"type": "string"}, "graph": {"type": "object"}}),
                &[],
            ),
            true,
        ),
        tool(
            "install_plugin",
            "Install a plugin from git at a version (latest, v1 / v1.2 = newest matching tag, a tag, a branch or a commit); it is resolved to an exact commit first. The user is asked in the app; headless it is refused, with the command to run. replace: switch an installed plugin of the same name to this version.",
            object(
                json!({"source": {"type": "string"}, "version": {"type": "string"}, "replace": {"type": "boolean", "default": false}}),
                &["source"],
            ),
            false,
        ),
        tool(
            "sync_plugins",
            "Install every plugin a workflow records that is missing or different, at the recorded commits (the user is asked once; refused headless). Returns what was installed and what is still missing.",
            object(
                json!({"doc": {"type": "string", "description": DOC}, "path": {"type": "string"}, "graph": {"type": "object"}}),
                &[],
            ),
            false,
        ),
        tool(
            "list_models",
            "The model files and folders on this PC: name, kind, arch, prediction, dtype, adapter, size, sha256 (once hashed), folder. As a node input: {\"value\": {\"name\": name, \"kind\": kind}} for a ModelFile<kind> port, with \"folder\": true for a ModelDir<kind> port.",
            object(
                json!({"kind": {"type": "string"}, "arch": {"type": "string"}, "query": {"type": "string"}, "folder": {"type": "boolean", "description": "true: only model folders; false: only files."}}),
                &[],
            ),
            true,
        ),
        tool(
            "list_variables",
            "The variables a Variable node can name (the user sets them in Preferences > Variables): name, whether it is a secret, whether it is set. Never its value. A secret fits only the Key input of HTTP request and the key inputs of Upload to object storage, and goes only to the sites the user allowed.",
            object(json!({}), &[]),
            true,
        ),
        tool(
            "list_declared_models",
            "Every model file plugins declare: id, title, kind, arch, size, what is left to download, source, licence, gated, installed. download_models gets one.",
            object(json!({}), &[]),
            true,
        ),
        tool(
            "list_model_cards",
            "The model library, to choose a model: use, version for this PC, fit, size, licence. Try one: open_template, then prepare_workflow.",
            object(
                json!({"section": {"type": "string", "description": "pictures, video, music, speech, language, upscale, control, 3d"}}),
                &[],
            ),
            true,
        ),
        tool(
            "installed_models",
            "The models on this PC: size, last use, workflows that use them, copies, the trash. trash moves some there once the user agreed.",
            object(
                json!({
                    "unused_days": {"type": "integer", "description": "Only what no run used for that long."},
                    "trash": {"type": "array", "items": {"type": "string"}, "description": "Names, or cards; shared parts stay."},
                    "restore": {"type": "string", "description": "An id of in_trash."},
                }),
                &[],
            ),
            false,
        ),
        tool(
            "download_models",
            "Download a model a plugin declares (without model: every missing one of the plugin), resumable and hash-checked. The user is always asked first; headless without a remembered approval it is denied. Returns each model's outcome.",
            object(
                json!({"plugin": {"type": "string"}, "model": {"type": "string", "description": "An id of list_declared_models."}}),
                &["plugin"],
            ),
            false,
        ),
        tool(
            "prepare_workflow",
            "Everything a workflow needs before it can run: the missing models of all inputs, Graft's Python parts, missing packs. Alone it changes nothing and answers plan: each download with size, source, licence, why that file fits this PC and the others that would do; what no plugin has a source for (unknown); other problems; free disk space (blocked: why nothing can be downloaded now). With start the user is asked once for the whole list; then it downloads in the background and fills the inputs in: the answer is preparation, with its id. Call again with id for its state.",
            object(
                json!({
                    "doc": {"type": "string", "description": DOC},
                    "path": {"type": "string", "description": "A workflow file: only its files are downloaded, nothing is filled in."},
                    "graph": graph_arg,
                    "start": {"type": "boolean", "default": false, "description": "Ask the user and begin."},
                    "skip": {"type": "array", "items": {"type": "string"}, "description": "Model ids of the plan to leave out."},
                    "instead": {"type": "array", "items": {"type": "string"}, "description": "Model ids from a row's others, taken in place of its own."},
                    "then_run": {"type": "boolean", "default": false, "description": "Run the workflow once it is ready."},
                    "wait": {"type": "boolean", "default": false, "description": "Answer when it is over or paused, with progress notifications. Giving the call up does not stop the download."},
                    "id": {"type": "string", "description": "One that has begun: preparation.id or list_downloads."},
                    "action": {"type": "string", "enum": ["pause", "resume", "cancel"], "description": "With id. resume also retries files that failed."},
                }),
                &[],
            ),
            false,
        ),
        tool(
            "list_downloads",
            "Every model download: id, state, files, problems, how much is here, time left. Pause, resume or cancel: prepare_workflow (id, action).",
            object(json!({}), &[]),
            true,
        ),
    ]
}
