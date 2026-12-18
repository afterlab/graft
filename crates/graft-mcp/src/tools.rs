//! The static tool definitions: names, descriptions (written for the agent) and input schemas.

use graft_core::graph::{Item, Transaction};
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

const DOC: &str = "Document id (see list_documents). Default: the document the user has active.";

fn object(props: Value, required: &[&str]) -> Value {
    json!({"type": "object", "properties": props, "required": required, "additionalProperties": false})
}

fn edit_graph_schema() -> Value {
    let mut defs = Map::new();
    let tx = schema_of::<Transaction>(&mut defs);
    let ops = tx
        .pointer("/properties/ops")
        .cloned()
        .unwrap_or_else(|| json!({"type": "array", "items": {"type": "object"}}));
    let mut s = object(
        json!({
            "doc": {"type": "string", "description": DOC},
            "base_revision": {"type": "integer", "minimum": 0, "description": "The revision you read (get_graph). The edit is refused with stale_revision when the document moved on."},
            "label": {"type": "string", "description": "Shown in the editor's undo history and toasts, e.g. 'add hires fix'."},
            "ops": ops,
        }),
        &["ops"],
    );
    s["$defs"] = Value::Object(defs);
    s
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
pub(crate) fn static_tools() -> Vec<Tool> {
    let graph_arg = json!({"type": "object", "description": "A whole graph document (graft.graph JSON), instead of an open document."});
    vec![
        tool(
            "search_nodes",
            "Find node types by title, id or category; filter by an accepted or produced port type. Each hit: type (the full type id for add_node), title, category, description, port signature.",
            object(
                json!({
                    "query": {"type": "string", "description": "Fuzzy text; empty lists everything (use limit)."},
                    "category": {"type": "string"},
                    "accepts": {"type": "string", "description": "Only nodes with an input accepting this type, e.g. 'Latent<flux1>'."},
                    "produces": {"type": "string", "description": "Only nodes with an output of this type."},
                    "limit": {"type": "integer", "minimum": 1},
                }),
                &[],
            ),
            true,
        ),
        tool(
            "describe_node",
            "The full spec of one node type: ports (name, type, default, constraints, widget), docs, and add_node: a ready edit_graph op for it with its default inputs (set id and values, then send it). Read it before setting inputs.",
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
            "get_graph",
            "The document's graph and revision. Layout (node positions) is omitted unless include_layout is true; then bypassed and muted frames are listed as frame_modes with the nodes they bypass or mute (a frame's mode overrides its nodes' own). Named wires (graft.std Set and Get) are listed as named_wires (scope, name, sets, gets): each Get's value is what feeds its Set's value, as if linked.",
            object(
                json!({"doc": {"type": "string", "description": DOC}, "include_layout": {"type": "boolean", "default": false}}),
                &[],
            ),
            true,
        ),
        tool(
            "edit_graph",
            concat!(
                "Apply edit ops to a document as one atomic, undoable transaction (all or nothing; a refusal names the failing op and changes nothing). ",
                "Every op is {\"op\": name, ...}. Node ops take scope: \"root\" (the top graph) or a subgraph id; omitted means \"root\". ",
                "Ports are \"node:port\"; a node input is {\"value\": v} or {\"from\": \"node:port\"}. Later ops may use ids earlier ops chose. ",
                "Returns revision, id_map, changes, diagnostics; the user sees the edit live. Examples:\n",
                "{\"op\":\"add_node\",\"scope\":\"root\",\"id\":\"latent\",\"type\":\"graft.core@1.0/EmptyLatent\",\"inputs\":{\"arch\":{\"value\":\"flux1\"}}}\n",
                "{\"op\":\"connect\",\"scope\":\"root\",\"from\":\"latent:latent\",\"to\":\"sampler:latent\"}\n",
                "{\"op\":\"set_input\",\"scope\":\"root\",\"to\":\"sampler:steps\",\"value\":20}\n",
                "{\"op\":\"expose_input\",\"input\":{\"name\":\"steps\",\"type\":\"Int\",\"bind\":[\"sampler:steps\"]}}\n",
                "{\"op\":\"expose_output\",\"output\":{\"name\":\"image\",\"from\":\"decode:image\"}}"
            ),
            edit_graph_schema(),
            false,
        ),
        tool(
            "set_selection",
            "Select nodes, reroutes, frames or links in the editor to point the user at something. Not an edit: not recorded in undo history.",
            set_selection_schema(),
            false,
        ),
        tool(
            "validate_graph",
            "Check a document (or a whole graph given inline) without running it. Returns ok and the diagnostics, each with code, message, node, port and an optional one-click fix.",
            object(
                json!({"doc": {"type": "string", "description": DOC}, "graph": graph_arg}),
                &[],
            ),
            true,
        ),
        tool(
            "save_graph",
            "Save a document to its path, or to a new path. Workflows are saved as .graft; a path ending in .graft.json is saved as .graft next to it. Returns the path written.",
            object(
                json!({"doc": {"type": "string", "description": DOC}, "path": {"type": "string"}}),
                &[],
            ),
            false,
        ),
        tool(
            "run",
            "Queue a run of a document (or an inline graph). Returns the job ids; with wait=true it waits and returns the final status (progress notifications are sent when you pass a progress token; cancelling the request cancels the job). Risky actions (environment builds, side-effect nodes) need approval: see the server instructions; model files load without one, pickle formats included.",
            object(
                json!({
                    "doc": {"type": "string", "description": DOC},
                    "graph": graph_arg,
                    "inputs": {"type": "object", "description": "Interface input values by name. A size input takes \"WxH\" (\"1920x1080\") as well as its presets."},
                    "targets": {"description": "Node ids to compute, or \"interface\" for the interface outputs. Default: every output node.", "anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "string", "enum": ["interface", "all_outputs"]}]},
                    "count": {"type": "integer", "minimum": 1, "maximum": graft_core::MAX_RUN_COUNT, "default": 1, "description": "Queue N runs: random seeds change every run, increment seeds advance by one, fixed seeds stay."},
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
            "get_outputs",
            "The outputs of a job: first a JSON text block {job_id, max_side, outputs: [{node, port, index, kind, path, manifest, mime, bytes, width, height, text?, image_block?}]}, then one PNG image block per image output, a preview no larger than max_side (image_block is its index). The full-size file is at path; other media come by path only.",
            object(
                json!({"job_id": {"type": "string"}, "thumbnails": {"type": "boolean", "default": true}, "max_side": {"type": "integer", "minimum": 16, "maximum": 2048, "default": 512}}),
                &["job_id"],
            ),
            true,
        ),
        tool(
            "close_document",
            "Close an open document (it is not saved: call save_graph first to keep its changes). The next document becomes active.",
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
            "Write a document and every input file it names as a portable bundle: a .zip file or a new folder (path). Refused, naming the files, when an input file is missing. Returns the bundle path and the files stored.",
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
            "Re-read the plugins after editing one: manifests whose code changed are rebuilt (in the plugin's own environment), open documents see the new node specs at once (describe_node, search_nodes, validate_graph), and the workers of changed plugins restart on the next run. Returns what changed and every manifest problem per plugin.",
            object(
                json!({
                    "plugins": {"type": "array", "items": {"type": "string"}, "description": "Only rebuild these plugins' manifests (plugin names). Default: every plugin whose manifest is out of date."},
                    "regenerate": {"type": "boolean", "default": true, "description": "false only re-reads the manifests as they are."},
                }),
                &[],
            ),
            false,
        ),
        tool(
            "plugin_versions",
            "The tags and branches of a plugin's git repository. source: a git path (github.com/owner/repo, owner/repo, host/path, optional //subdir) or a URL (https, ssh, git, file).",
            object(json!({"source": {"type": "string"}}), &["source"]),
            true,
        ),
        tool(
            "plugin_capabilities",
            "What a plugin at an exact commit can do, read from its files without running anything: nodes that act outside Graft, pickle model loading, network use, other programs, native libraries, its Python environment, model downloads. Each is marked risky or not; the user sees them in the one install question. source and version as for install_plugin; the commit is fetched into the plugin store (inert) when needed.",
            object(
                json!({"source": {"type": "string"}, "version": {"type": "string"}}),
                &["source"],
            ),
            true,
        ),
        tool(
            "plugin_gc",
            "Plugin versions in the store that plugins.lock does not name and no open document records, with their size. apply: true deletes them (they are unused copies; a workflow that records one fetches it again).",
            object(json!({"apply": {"type": "boolean", "default": false}}), &[]),
            false,
        ),
        tool(
            "check_plugins",
            "The plugins a workflow records (requires.plugins: source, version, commit) that are missing or installed at another commit, each with the exact `graft plugin add …@<commit>` command. Give doc (default: the active document), path (a graph file) or graph.",
            object(
                json!({"doc": {"type": "string", "description": DOC}, "path": {"type": "string"}, "graph": {"type": "object"}}),
                &[],
            ),
            true,
        ),
        tool(
            "install_plugin",
            "Install a plugin from git at a version (latest, v1 / v1.2 = newest matching tag, a tag, a branch or a commit); it is resolved to an exact commit first. The user is always asked in the app (repository, version, commit); a headless engine refuses and the answer names the command the user can run. replace: switch an installed plugin of the same name to this version.",
            object(
                json!({"source": {"type": "string"}, "version": {"type": "string"}, "replace": {"type": "boolean", "default": false}}),
                &["source"],
            ),
            false,
        ),
        tool(
            "sync_plugins",
            "Install every plugin a workflow records that is missing or different, exactly at the recorded commits (one question to the user in the app; refused headless). Returns what was installed and what is still missing.",
            object(
                json!({"doc": {"type": "string", "description": DOC}, "path": {"type": "string"}, "graph": {"type": "object"}}),
                &[],
            ),
            false,
        ),
        tool(
            "list_models",
            "The model files and model folders the registry knows: name, kind, arch, prediction, dtype, adapter, size, sha256 (once hashed; a folder's is the content hash over its files), folder. Use the name in ModelRef inputs (ModelFile<kind> ports take files, ModelDir<kind> ports folders).",
            object(
                json!({"kind": {"type": "string"}, "arch": {"type": "string"}, "query": {"type": "string"}, "folder": {"type": "boolean", "description": "true: only model folders; false: only files."}}),
                &[],
            ),
            true,
        ),
        tool(
            "list_variables",
            "The variables a Variable node can name (the user sets them in Preferences > Variables): name, whether it is a secret, whether it is set. Values are never given. A secret's output fits only the Key input of HTTP request and the key inputs of Upload to object storage, and is sent only to the sites the user allowed for it.",
            object(json!({}), &[]),
            true,
        ),
        tool(
            "list_declared_models",
            "Models the installed plugins declare for download: plugin, model id, title, kind, arch, folder, size, what is left to download, source, licence, gated, and whether it is installed. A workflow input that is missing but declared can be downloaded with download_models.",
            object(json!({}), &[]),
            true,
        ),
        tool(
            "download_models",
            "Download a model a plugin declares (or, without model, every missing one of the plugin) into Graft's model folder: resumable, hash-checked, after a disk-space check. The user is always asked first (size, source and licence are shown in the app); headless without a remembered approval the call is denied with an explanation. Sends progress notifications; returns each model's outcome.",
            object(
                json!({"plugin": {"type": "string"}, "model": {"type": "string", "description": "The declared model id (list_declared_models); default every missing model of the plugin."}}),
                &["plugin"],
            ),
            false,
        ),
    ]
}
