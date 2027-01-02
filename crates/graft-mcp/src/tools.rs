//! The static tool definitions: names, descriptions (written for the agent) and input schemas.

use graft_core::graph::Item;
use rmcp::model::{JsonObject, Tool, ToolAnnotations};
use schemars::JsonSchema;
use serde_json::{Map, Value, json};
use std::sync::Arc;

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
pub(crate) fn schema_of<T: JsonSchema>(defs: &mut Map<String, Value>) -> Value {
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
const EDIT_GRAPH: &str = r#"Edit a document: the ops run in order as one undoable step, all or nothing (a refusal names the op).
Choose node ids yourself; later ops can use them. An input is {"value": v} or {"from": "node:port"}. describe_node gives a ready add_node op, list_models the name of a model. A graph makes something when it ends in an output node (SaveImage).
Returns revision, edit (its id, for undo and get_graph), id_map, changes, diagnostics (what it made wrong), summary {nodes_modified, links_changed, problems_resolved, problems_introduced, problems_remaining}, and fitting: ops that give a newly wired Sampler the settings of its model; send them as the next edit.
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
    let point = json!({"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2});
    object(
        json!({
            "doc": {"type": "string"},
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

fn object(props: Value, required: &[&str]) -> Value {
    let mut schema = json!({"type": "object", "properties": props, "additionalProperties": false});
    if !required.is_empty() {
        schema["required"] = json!(required);
    }
    schema
}

/// The common ops with their fields, the others by name ([`crate::edit_ops`]).
fn edit_graph_schema() -> Value {
    let mut s = edit_arguments();
    s["$defs"] = crate::edit_ops::short();
    s
}

/// `edit_graph` with every op it takes written out: what 0.1.x promises (`tools/freeze.py`), too long for a client.
pub fn whole_edit_graph_schema() -> Value {
    let mut s = edit_arguments();
    s["$defs"] = Value::Object(crate::edit_ops::whole());
    s
}

fn edit_arguments() -> Value {
    object(
        json!({
            "doc": {"type": "string"},
            "base_revision": {"type": "integer", "minimum": 0, "description": "The revision you read; refused when the document moved on."},
            "label": {"type": "string"},
            "ops": {"type": "array", "items": {"$ref": "#/$defs/EditOp"}},
            "preview": {"type": "boolean", "description": "Answer as if done; change nothing."},
            "undo": {"type": "string", "description": "An edit of yours to take back, instead of ops. What was changed since stays and is named in kept."},
        }),
        &[],
    )
}

/// A client gets the one form of an item in place of the four.
fn set_selection_schema() -> Value {
    let id = json!({"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 2});
    let kinds = json!({"enum": ["node", "reroute", "frame", "link"]});
    let item = object(json!({"kind": kinds, "id": id}), &["kind", "id"]);
    let ops = json!({"enum": ["set", "add", "remove", "toggle", "clear", "all"]});
    let items = json!({
        "description": "id is [scope, id], of a link [scope, \"node:port\" it ends at]. For all: the scope instead.",
        "anyOf": [{"type": "array", "items": item}, {"type": "string"}],
    });
    object(
        json!({"doc": {"type": "string"}, "op": ops, "items": items}),
        &["op"],
    )
}

/// `set_selection` with every form it takes written out: what 0.1.x promises (`tools/freeze.py`).
pub fn whole_set_selection_schema() -> Value {
    let mut defs = Map::new();
    let item = schema_of::<Item>(&mut defs);
    let mut s = object(
        json!({
            "doc": {"type": "string"},
            "op": {"description": "set | add | remove | toggle | clear | all. (The whole {\"op\": ..., \"items\": ...} object is accepted here too.)", "anyOf": [{"type": "string", "enum": ["set", "add", "remove", "toggle", "clear", "all"]}, {"type": "object"}]},
            "items": {"description": "For set/add/remove/toggle: the items. For all: the scope (\"root\" or a subgraph id).", "anyOf": [{"type": "array", "items": item}, {"type": "string"}]},
        }),
        &["op"],
    );
    s["$defs"] = Value::Object(defs);
    s
}

/// The tool with the short form of its structured answer: the fields a program can count on. Every field is in
/// [`crate::results`].
fn answers(tool: Tool, fields: Value, required: &[&str]) -> Tool {
    let schema = json!({"type": "object", "properties": fields, "required": required});
    tool.with_raw_output_schema(schema_object(schema))
}

/// The static tools, in the order of `STATIC_TOOLS`. Every client loads the list, so a word that holds for several tools
/// (`doc`, `scope`, ports, revisions, questions to the user) stands once, in the server's instructions.
pub fn static_tools() -> Vec<Tool> {
    let [
        (list, list_words, list_schema),
        (edit, edit_words, edit_schema),
    ] = crate::assets::definitions(true);
    vec![
        tool(
            "search_nodes",
            "Find node types by words, category, or the type of a port. Each hit: type, title, category, description, signature.",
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
            "One node type: ports (name, type, default, constraints), docs, add_node (a ready edit_graph op) and needs (the inputs to add to it). For a subgraph of the document (@sub/id) also what its sockets lead to inside, the subgraphs it uses, and each place that calls it with the values it gets there.",
            object(
                json!({
                    "type": {"type": "string", "description": "'Sampler', 'graft.core@1.0/Sampler' or '@sub/sg_detail'."},
                    "doc": {"type": "string"},
                }),
                &["type"],
            ),
            true,
        ),
        tool(
            "list_documents",
            "The open documents: id, title, path, revision, dirty, and which one the user has active.",
            object(
                json!({"saved": {"type": "boolean", "description": "The files of the workflows folder instead."}}),
                &[],
            ),
            true,
        ),
        tool(
            "open_graph",
            "Open a workflow file (path, also one of ComfyUI), the graph in a Graft PNG (png), an empty one (new_title), or a copy of an open document in a tab beside it (copy: its id). Give one. Returns doc.",
            object(
                json!({
                    "path": {"type": "string"},
                    "new_title": {"type": "string"},
                    "png": {"type": "string"},
                    "copy": {"type": "string"},
                }),
                &[],
            ),
            false,
        ),
        tool(
            "list_templates",
            "The workflows Graft ships with and the user's own templates (yours): name (for open_template), title, description, tags and the models each loads. Starting from one is the surest way to a working graph.",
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
            "Open a template, shipped or the user's own, as a new document, with the installed models filled in. Returns the document id; the next edits go to it.",
            object(
                json!({
                    "name": {"type": "string", "description": "A name from list_templates, e.g. 'sdxl-text-to-image'."},
                }),
                &["name"],
            ),
            false,
        ),
        answers(
            tool(
                "get_graph",
                "The document's graph and revision; with any filter only that part, and links to what is left out in cut. Named wires (Set and Get) are in named_wires, bypassed and muted frames in frame_modes; a frame's mode overrides its nodes'. include_layout adds arrangement: places, frames and what is untidy.",
                object(
                    json!({
                        "doc": {"type": "string"},
                        "include_layout": {"type": "boolean", "default": false},
                        "as": {"enum": ["json", "lines"], "description": "lines: one short line per node, half the size."},
                        "scope": {"type": "string", "description": "root or a subgraph id; depth: how many levels of subgraphs inside it."},
                        "depth": {"type": "integer", "minimum": 0},
                        "nodes": {"type": "array", "items": {"type": "string"}},
                        "types": {"type": "array", "items": {"type": "string"}, "description": "Short or full type names."},
                        "find": {"enum": ["models", "files", "outputs", "effects", "unconnected", "off"]},
                        "upstream": {"type": "string", "description": "node or node:port: what it reads, through subgraphs, switches and named wires."},
                        "downstream": {"type": "string", "description": "What reads it."},
                        "active": {"type": "boolean", "description": "Only what a run would use now."},
                        "values": {"type": "boolean", "description": "Also the defaults."},
                        "since": {"type": "integer", "description": "Only what changed after this revision."},
                        "edit": {"type": "string", "description": "Only what this edit changed."},
                        "against": {"type": "string", "description": "Only what differs from another open document, a file, or saved (its own file)."},
                        "text": {"type": "string", "description": "node:port: this one text whole, in pages; offset: the next of the page before."},
                        "offset": {"type": "integer", "minimum": 0},
                    }),
                    &[],
                ),
                true,
            ),
            json!({
                "doc": {"type": "string"},
                "revision": {"type": "integer"},
                "graph": {"type": "object"},
                "cut": {"type": "array", "items": {"type": "object"}},
                "changes": {"type": "object"},
            }),
            &["doc", "revision"],
        ),
        answers(
            tool("edit_graph", EDIT_GRAPH, edit_graph_schema(), false),
            json!({
                "doc": {"type": "string"},
                "applied": {"type": "boolean"},
                "revision": {"type": "integer"},
                "edit": {"type": "string"},
                "changes": {"type": "object"},
                "diagnostics": {"type": "array", "items": {"type": "object"}},
                "summary": {"type": "object"},
            }),
            &["doc", "revision"],
        ),
        tool("tidy_workflow", TIDY_WORKFLOW, tidy_schema(), false),
        tool(
            "view_workflow",
            "The document's canvas as a picture, with the issues of its arrangement. Results and asset pictures you were not shown are blank. nodes: only around these, larger.",
            object(
                json!({
                    "doc": {"type": "string"},
                    "scope": {"type": "string"},
                    "nodes": {"type": "array", "items": {"type": "string"}},
                    "max_side": {"type": "integer", "minimum": 256, "maximum": 4096, "default": 1568},
                }),
                &[],
            ),
            true,
        ),
        tool(
            "set_selection",
            "Select nodes, reroutes, frames or links in the editor to show them to the user. No edit.",
            set_selection_schema(),
            false,
        ),
        answers(
            tool(
                "validate_graph",
                "Check a document (doc), a workflow file (path) or a whole graph, without running it. Returns ok, summary (the problems in groups: code, count, where, examples), diagnostics (id, code, message, node, port, fix), and for execution: path (what would run, be held or be skipped and why) and unproven (what only a run can show). Give limit for a large workflow.",
                object(
                    json!({
                        "doc": {"type": "string"},
                        "path": {"type": "string"},
                        "graph": {"type": "object"},
                        "level": {"enum": ["structural", "semantic", "execution", "resource"], "description": "Up to this level; default: all."},
                        "targets": {"type": "array", "items": {"type": "string"}, "description": "Judge a run of these nodes only."},
                        "hold": {"type": "array", "items": {"enum": ["requests", "files"]}, "description": "Judge a run with this hold."},
                        "severity": {"enum": ["error", "warning", "info"]},
                        "code": {"type": "string"},
                        "scope": {"type": "string"},
                        "node": {"type": "string"},
                        "ids": {"type": "array", "items": {"type": "string"}},
                        "offset": {"type": "integer", "minimum": 0},
                        "limit": {"type": "integer", "minimum": 0},
                    }),
                    &[],
                ),
                true,
            ),
            json!({
                "ok": {"type": "boolean"},
                "summary": {"type": "object"},
                "diagnostics": {"type": "array", "items": {"type": "object"}},
                "path": {"type": "object"},
                "unproven": {"type": "array", "items": {"type": "object"}},
            }),
            &["ok", "diagnostics"],
        ),
        tool(
            "save_graph",
            "Save a document to its path, or to a new path. Workflows are saved as .graft. Returns the path written.",
            object(
                json!({
                    "doc": {"type": "string"},
                    "path": {"type": "string"},
                }),
                &[],
            ),
            false,
        ),
        answers(
            tool(
                "run",
                "Queue a run. To test your own edit: targets (only these and what they read) and hold both. Returns job_ids, or with wait how the jobs ended.",
                object(
                    json!({
                        "doc": {"type": "string"},
                        "path": {"type": "string"},
                        "graph": {"type": "object"},
                        "inputs": {"type": "object", "description": "Interface inputs by name."},
                        "targets": {"description": "Node ids to compute; node:port: a preview of what it gives, nothing saved; \"interface\": the interface outputs. Default: every output node.", "anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "string", "enum": ["interface", "all_outputs"]}]},
                        "count": {"type": "integer", "minimum": 1, "maximum": 9999, "default": 1},
                        "wait": {"type": "boolean", "default": false},
                        "hold": {"type": "array", "items": {"enum": ["requests", "files"]}, "description": "The engine does not send or upload (requests), saves nothing outside its temporary previews (files). Held nodes and what needs them are skipped and named in held."},
                        "sets": {"type": "array", "items": {"type": "object"}, "maxItems": 64, "description": "One run per set of other values, e.g. [{\"sampler:steps\": 20}, {\"sampler:steps\": 30}]; in a subgraph \"sg_1/sampler:steps\". The document stays as it is."},
                        "seed": {"enum": ["same", "each"], "description": "same (default): all sets share one."},
                    }),
                    &[],
                ),
                false,
            ),
            json!({
                "job_ids": {"type": "array", "items": {"type": "string"}},
                "status": {"type": "string"},
                "jobs": {"type": "array", "items": {"type": "object"}},
                "held": {"type": "array", "items": {"type": "object"}},
            }),
            &["job_ids"],
        ),
        answers(
            tool(
                "job_status",
                "Per-node states, progress, errors and outputs of a job. With wait=true it blocks until the job ends (or timeout_s passes), sending progress notifications.",
                object(
                    json!({
                        "job_id": {"type": "string"},
                        "wait": {"type": "boolean", "default": false},
                        "timeout_s": {"type": "number", "minimum": 0},
                        "brief": {"type": "boolean", "description": "Only status, failed or held nodes, error, outputs."},
                        "log": {"type": "integer", "minimum": 1, "maximum": 200, "description": "Instead: the first cause, warnings and up to so many log lines."},
                    }),
                    &["job_id"],
                ),
                true,
            ),
            json!({
                "job": {"type": "string"},
                "status": {"type": "string"},
                "nodes": {"type": "object"},
                "error": {},
                "outputs": {"type": "array", "items": {"type": "object"}},
                "held": {"type": "array", "items": {"type": "object"}},
            }),
            &["job", "status"],
        ),
        tool(
            "cancel_job",
            "Cancel a queued or running job; one of the user's only after their yes. Produced values stay cached.",
            object(
                json!({
                    "job_id": {"type": "string"},
                }),
                &["job_id"],
            ),
            false,
        ),
        tool(
            "queue",
            "status: how many runs go and wait, and why none starts. list: batches and runs with state, step, error and time left. retry: failed or cancelled ones again, same seeds and values. first: before all others. cancel. The user is asked before anything happens to runs of theirs. pause: only when the user asks. resume: not a pause the user made.",
            object(
                json!({
                    "action": {"type": "string", "enum": ["status", "list", "retry", "first", "cancel", "pause", "resume"], "default": "status"},
                    "jobs": {"type": "array", "items": {"type": "string"}, "description": "Job ids, or batch:<id>. Default: list all; else those you began."},
                    "state": {"enum": ["queued", "running", "succeeded", "failed", "cancelled"]},
                    "limit": {"type": "integer", "minimum": 1, "default": 20},
                }),
                &[],
            ),
            false,
        ),
        tool(
            "get_outputs",
            "What a job made: each output with node, port, path, manifest, mime, size, text; then a PNG preview per picture (image_block is its index), at most max_side.",
            object(
                json!({
                    "job_id": {"type": "string"},
                    "thumbnails": {"type": "boolean", "default": true},
                    "max_side": {"type": "integer", "minimum": 16, "maximum": 2048, "default": 512},
                }),
                &["job_id"],
            ),
            true,
        ),
        tool(
            "view_result",
            "Look at results: pictures, moments of a film, a sound as a curve, texts; 2 to 9 side by side, numbered, in one picture. For each: size, run time, prompts, seeds, models, and the values its run was given; take_over: the edits that take these and the seeds over.",
            object(
                json!({
                    "of": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 9, "description": "output:1 (the newest), a job, job/node, job/node:port, or a path of list_outputs."},
                    "crop": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4, "description": "[x, y, width, height] from 0 to 1: the same part of each, at full size."},
                    "at": {"type": "number", "description": "Seconds into a film; default: 6 moments, fewer for several films."},
                    "details": {"type": "boolean", "description": "Also changed settings, whole prompts, node times, source files."},
                    "offset": {"type": "integer", "minimum": 0, "description": "Where a long text goes on."},
                    "max_side": {"type": "integer", "minimum": 64, "maximum": 4096, "default": 1568},
                }),
                &["of"],
            ),
            true,
        ),
        tool(list, &list_words, list_schema, true),
        tool(edit, &edit_words, edit_schema, false),
        tool(
            "list_outputs",
            "Saved files of every run, newest first, with their keep or reject mark, and the counts.",
            object(
                json!({
                    "mark": {"enum": ["keep", "reject", "unmarked"]},
                    "limit": {"type": "integer", "default": 50},
                    "query": {"type": "string", "description": "Words of the file name or the workflow."},
                    "offset": {"type": "integer", "minimum": 0},
                }),
                &[],
            ),
            true,
        ),
        tool(
            "mark_outputs",
            "Mark saved files for the user's Outputs panel. Nothing is deleted: that stays with the user.",
            object(
                json!({
                    "paths": {"type": "array", "items": {"type": "string"}},
                    "mark": {"enum": ["keep", "reject", "none"]},
                }),
                &["paths", "mark"],
            ),
            false,
        ),
        tool(
            "close_document",
            "Close an open document without saving it. Unsaved changes are kept for Graft's next start.",
            object(
                json!({
                    "doc": {"type": "string"},
                }),
                &[],
            ),
            false,
        ),
        tool(
            "set_active_document",
            "Make a document the one the user is looking at (the default target of every other tool).",
            object(
                json!({
                    "doc": {"type": "string"},
                }),
                &[],
            ),
            false,
        ),
        tool(
            "export_workflow",
            "Write a document and its input files as a bundle: a .zip or a new folder (path). Files of assets stay out. Refused when an input file is missing.",
            object(
                json!({
                    "doc": {"type": "string"},
                    "path": {"type": "string"},
                    "vendor_plugins": {"type": "boolean", "default": false, "description": "Also the source of its git plugins."},
                }),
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
            "Re-read the plugins after editing one; documents see the new nodes at once. Returns what changed and every problem.",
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
            object(
                json!({
                    "source": {"type": "string"},
                }),
                &["source"],
            ),
            true,
        ),
        tool(
            "plugin_capabilities",
            "What a plugin at a commit can do, read from its files without running it: outside effects, pickle, network, programs, native code, downloads; each risky or not.",
            object(
                json!({
                    "source": {"type": "string"},
                    "version": {"type": "string"},
                }),
                &["source"],
            ),
            true,
        ),
        tool(
            "plugin_gc",
            "Plugin versions nothing uses, with their size. apply: true deletes them (a workflow that records one fetches it again).",
            object(
                json!({
                    "apply": {"type": "boolean", "default": false},
                }),
                &[],
            ),
            false,
        ),
        tool(
            "check_plugins",
            "The plugins a workflow records that are missing or at another commit, each with the command that installs it. Give doc, path or graph.",
            object(
                json!({
                    "doc": {"type": "string"},
                    "path": {"type": "string"},
                    "graph": {"type": "object"},
                }),
                &[],
            ),
            true,
        ),
        tool(
            "install_plugin",
            "Install a plugin from git at a version (latest, v1, a tag, branch or commit). The user is asked. replace: switch an installed one of the same name.",
            object(
                json!({
                    "source": {"type": "string"},
                    "version": {"type": "string"},
                    "replace": {"type": "boolean", "default": false},
                }),
                &["source"],
            ),
            false,
        ),
        tool(
            "sync_plugins",
            "Install the plugins a workflow records that are missing or different, at the recorded commits. The user is asked once.",
            object(
                json!({
                    "doc": {"type": "string"},
                    "path": {"type": "string"},
                    "graph": {"type": "object"},
                }),
                &[],
            ),
            false,
        ),
        answers(
            tool(
                "list_models",
                "The model files and folders on this PC: name, kind, arch, prediction, dtype, size, sha256; when one is left, also its trigger_words and defaults. As a node input: {\"value\": {\"name\": name, \"kind\": kind}}, with \"folder\": true for a ModelDir port.",
                object(
                    json!({
                        "kind": {"type": "string"},
                        "arch": {"type": "string"},
                        "query": {"type": "string"},
                        "folder": {"type": "boolean"},
                        "resolve": {"type": "string", "description": "A name from a workflow: rows get match: exact, compatible or similar."},
                        "rescan": {"type": "boolean"},
                        "limit": {"type": "integer", "minimum": 1},
                    }),
                    &[],
                ),
                true,
            ),
            json!({
                "models": {"type": "array", "items": {"type": "object"}},
            }),
            &["models"],
        ),
        answers(
            tool(
                "import_model",
                "Bring a model file of the user's into Graft's model folders. Without start only what it is, read from its header (never unpickled): kind, arch, dtype, the same file if it is here already, the folders it can go to and the name it gets. start asks the user, then does it and answers with its row of list_models. Nothing is overwritten.",
                object(
                    json!({
                        "path": {"type": "string"},
                        "kind": {"type": "string", "description": "Needed when the header does not say."},
                        "folder": {"type": "string", "description": "One of folders; default: the one for its kind."},
                        "name": {"type": "string"},
                        "how": {"enum": ["copy", "move", "link"], "default": "copy"},
                        "start": {"type": "boolean", "default": false},
                    }),
                    &["path"],
                ),
                false,
            ),
            json!({
                "found": {"type": "object"},
                "folders": {"type": "array", "items": {"type": "object"}},
                "same": {"type": "array", "items": {"type": "object"}},
                "model": {"type": "object"},
            }),
            &["found"],
        ),
        tool(
            "list_variables",
            "The variables a Variable node can name: name, secret, set; never a value. A secret fits only the key inputs of HTTP request and Upload, and goes only to the sites the user allowed.",
            object(json!({}), &[]),
            true,
        ),
        tool(
            "list_declared_models",
            "The model files plugins declare, for download_models: id, title, kind, arch, size, source, licence, gated, installed.",
            object(
                json!({
                    "kind": {"type": "string"},
                    "arch": {"type": "string"},
                    "query": {"type": "string"},
                    "missing": {"type": "boolean"},
                    "limit": {"type": "integer", "minimum": 1},
                }),
                &[],
            ),
            true,
        ),
        tool(
            "list_model_cards",
            "The model library, to choose a model: use, version for this PC, fit, size, licence. Try one: open_template, then prepare_workflow.",
            object(
                json!({
                    "section": {"type": "string", "description": "pictures, video, music, speech, language, upscale, control, 3d"},
                    "limit": {"type": "integer", "minimum": 1},
                }),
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
            "Download a model a plugin declares (without model: all missing ones of it), resumable and hash-checked. The user is asked.",
            object(
                json!({
                    "plugin": {"type": "string"},
                    "model": {"type": "string", "description": "An id of list_declared_models."},
                }),
                &["plugin"],
            ),
            false,
        ),
        tool(
            "prepare_workflow",
            "What a workflow needs before it can run: missing models, Python parts, packs. Alone it changes nothing and answers plan (each download with size, source, licence, why it fits, others; unknown; problems; free space). start asks the user once, downloads in the background and fills the inputs in: preparation, with its id.",
            object(
                json!({
                    "doc": {"type": "string"},
                    "path": {"type": "string", "description": "A workflow file: downloads only, nothing is filled in."},
                    "graph": {"type": "object"},
                    "start": {"type": "boolean", "default": false},
                    "skip": {"type": "array", "items": {"type": "string"}, "description": "Model ids of the plan to leave out."},
                    "instead": {"type": "array", "items": {"type": "string"}, "description": "Model ids from a row's others, taken in place of its own."},
                    "then_run": {"type": "boolean", "default": false, "description": "Run the workflow once it is ready."},
                    "wait": {"type": "boolean", "default": false, "description": "Answer when it is over or paused."},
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
        tool(
            "memory",
            "The card, RAM and free disk space now, the loaded models and the kept results. free gives memory back: never what runs now, and the user is asked when runs of theirs wait.",
            object(
                json!({
                    "free": {"type": "array", "items": {"type": "string"}, "description": "Names of loaded models, all, or results."},
                }),
                &[],
            ),
            false,
        ),
    ]
}
