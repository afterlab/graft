//! The tools of the assistant, as the model reads them. They run through Graft's MCP code; the definitions here are
//! shorter than the MCP ones, because the model reads them before every answer.

use serde_json::{Value, json};

/// The names, in the order the model reads them. Nothing else can be called.
pub const TOOLS: [&str; 18] = [
    "search_nodes",
    "describe_node",
    "get_graph",
    "edit_graph",
    "tidy_workflow",
    "view_workflow",
    "validate_graph",
    "set_selection",
    "list_models",
    "import_model",
    "download_models",
    "prepare_workflow",
    "run",
    "open_template",
    "list_outputs",
    "mark_outputs",
    "list_assets",
    "edit_asset",
];

/// The ops of `edit_graph` the model is shown.
pub const OPS: [&str; 9] = [
    "add_node",
    "remove_nodes",
    "connect",
    "disconnect",
    "set_input",
    "reset_input",
    "replace_node",
    "set_node_mode",
    "set_node_title",
];

/// Fields that are not named are refused: a step reads it so (docs/contracts/assistant-step.md), and the tools check it.
fn object(properties: Value, required: &[&str]) -> Value {
    let mut out = json!({"type": "object", "properties": properties});
    if !required.is_empty() {
        out["required"] = json!(required);
    }
    out
}

fn text() -> Value {
    json!({"type": "string"})
}

fn texts() -> Value {
    json!({"type": "array", "items": {"type": "string"}})
}

fn port(example: &str) -> Value {
    json!({"type": "string", "description": format!("node:port, e.g. {example}")})
}

/// One op: its name, and its fields.
fn op(name: &str, mut fields: Value, required: &[&str]) -> Value {
    fields["op"] = json!({"const": name});
    let required: Vec<&str> = ["op"].iter().chain(required).copied().collect();
    object(fields, &required)
}

fn edit_graph() -> Value {
    // A value or a link; what fits is checked by the tool, whose refusal says more than a schema.
    let input = json!({"anyOf": [
        object(json!({"value": {}}), &["value"]),
        object(json!({"from": port("ckpt:model")}), &["from"]),
    ]});
    let ops = json!([
        op(
            "add_node",
            json!({
                "id": text(),
                "type": text(),
                "title": text(),
                "inputs": {"type": "object", "additionalProperties": input},
            }),
            &["id", "type"],
        ),
        op(
            "remove_nodes",
            json!({"ids": texts(), "reconnect": {"type": "boolean"}}),
            &["ids"]
        ),
        op(
            "connect",
            json!({"from": text(), "to": port("sampler:model")}),
            &["from", "to"]
        ),
        op("disconnect", json!({"to": text()}), &["to"]),
        op(
            "set_input",
            json!({"to": port("sampler:steps"), "value": {}}),
            &["to", "value"]
        ),
        op("reset_input", json!({"to": text()}), &["to"]),
        op(
            "replace_node",
            json!({"id": text(), "type": text()}),
            &["id", "type"]
        ),
        op(
            "set_node_mode",
            json!({"ids": texts(), "mode": {"enum": ["active", "bypass", "muted"]}}),
            &["ids", "mode"],
        ),
        op(
            "set_node_title",
            json!({"id": text(), "title": text()}),
            &["id", "title"]
        ),
    ]);
    object(
        json!({
            "label": text(),
            // A subgraph's id; left out it is the top graph. An op may still name its own.
            "scope": text(),
            "ops": {"type": "array", "minItems": 1, "items": {"anyOf": ops}},
            "preview": {"type": "boolean"},
            "undo": {"type": "string", "description": "an edit's id, in place of ops"},
        }),
        &[],
    )
}

const EDIT_GRAPH: &str = r#"Change the workflow. The ops run in order, all or nothing; you choose the ids of new nodes. An input of add_node is {"value": v} or {"from": "node:port"}; set_input sets a value, connect makes a link. preview: says what it would do.
A picture made larger before it is saved:
{"ops":[{"op":"add_node","id":"big","type":"ImageScale","inputs":{"image":{"from":"decode:image"}}},{"op":"connect","from":"big:image","to":"save:images"},{"op":"set_input","to":"sampler:steps","value":30}]}
A size no preset has: set_input n_latent:preset "custom", then n_latent:width and n_latent:height.
A model file: {"value": {"name": "checkpoints/sdxl-base.safetensors", "kind": "checkpoint"}}, the name as list_models gives it."#;

const TIDY: &str = "Arrange the workflow: each stage a band, left to right, a frame round each named one, and the tab's name. Only places change.";

fn tidy() -> Value {
    // [x, y]; the tool refuses another number of them.
    let point = json!({"type": "array", "items": {"type": "number"}});
    object(
        json!({
            "stages": {"type": "array", "description": "In order, each node once.", "items": object(json!({"name": text(), "nodes": texts()}), &["name", "nodes"])},
            "stages_as": {"enum": ["rows", "columns"]},
            "nodes": {"type": "array", "items": {"type": "string"}, "description": "Only these, where they are."},
            "moves": {"type": "array", "items": object(json!({"ids": texts(), "to": point, "by": point}), &["ids"])},
            "frames": {"type": "array", "items": object(json!({"do": {"enum": ["add", "rename", "color", "fit", "move", "remove"]}, "id": {"type": "string", "description": "or title"}, "title": text(), "nodes": texts(), "color": {"type": "string", "description": "label1..label8"}, "by": point}), &["do"])},
            "name": text(),
            "scope": text(),
        }),
        &[],
    )
}

/// The definitions, as a step takes them: name, description, parameters.
pub fn definitions() -> Vec<Value> {
    let tool = |name: &str, description: &str, parameters: Value| json!({"name": name, "description": description, "parameters": parameters});
    let mut all = vec![
        tool(
            "search_nodes",
            "Find node types by two or three words of what they do (\"load image\", \"upscale model\"), or by the type of a port they accept or produce, e.g. \"Latent<sdxl>\".",
            object(
                json!({"query": text(), "accepts": text(), "produces": text()}),
                &[],
            ),
        ),
        tool(
            "describe_node",
            "The inputs and outputs of a node type, with defaults, limits, choices. For a subgraph (@sub/id): its sockets and where they lead, what it uses, and its calls with the values they give.",
            object(json!({"type": text()}), &["type"]),
        ),
        tool(
            "get_graph",
            "The workflow, or a part of it. The newest message has a small one whole; of a large one ask only for what you need.",
            object(
                json!({
                    "scope": {"type": "string", "description": "root or a subgraph id"},
                    "nodes": {"type": "array", "items": {"type": "string"}, "description": "These and what they are linked to."},
                    "types": texts(),
                    "find": {"enum": ["models", "files", "outputs", "effects", "unconnected", "off"]},
                    "upstream": {"type": "string", "description": "node or node:port: all it reads"},
                    "downstream": text(),
                    "since": {"type": "integer", "description": "a revision: what changed after it"},
                    "layout": {"type": "boolean", "description": "Also places and frames."},
                }),
                &[],
            ),
        ),
        tool("edit_graph", EDIT_GRAPH, edit_graph()),
        tool("tidy_workflow", TIDY, tidy()),
        tool(
            "view_workflow",
            "A picture of the canvas, and what is wrong in it. nodes: only round these.",
            object(json!({"nodes": texts()}), &[]),
        ),
        tool(
            "validate_graph",
            "The problems in groups, or those you name (group, scope, node). path: also what a run would do and skip, and what only a run can show. Edits are checked by themselves.",
            object(
                json!({
                    "group": text(),
                    "scope": text(),
                    "node": text(),
                    "path": {"type": "boolean"},
                    "targets": texts(),
                    "offset": {"type": "integer"},
                }),
                &[],
            ),
        ),
        tool(
            "set_selection",
            "Select nodes on the canvas to show the user which ones you mean.",
            object(json!({"nodes": texts()}), &["nodes"]),
        ),
        tool(
            "list_models",
            "The model files on this PC and those that can be downloaded, by kind (checkpoint, diffusion_model, text_encoder, vae, lora, controlnet, upscale, ...), family or words.",
            object(
                json!({"kind": text(), "arch": text(), "query": text()}),
                &[],
            ),
        ),
        tool(
            "import_model",
            "Bring a model file the user names into Graft's folders. Without start: what it is and where it would go. The user is asked.",
            object(
                json!({
                    "path": text(),
                    "kind": text(),
                    "folder": text(),
                    "name": text(),
                    "how": {"enum": ["copy", "move", "link"]},
                    "start": {"type": "boolean"},
                }),
                &["path"],
            ),
        ),
        tool(
            "download_models",
            "Download a model that list_models or a problem names. The user is asked.",
            object(
                json!({"plugin": text(), "model": text()}),
                &["plugin", "model"],
            ),
        ),
        tool(
            "prepare_workflow",
            "Install all the open workflow is missing: models that fit this PC, Python parts. Asks once, downloads in the background, fills the inputs in.",
            object(
                json!({
                    "then_run": {"type": "boolean", "description": "Run it when ready; only if the user said so."},
                    "instead": {"type": "array", "items": {"type": "string"}, "description": "Model ids to take instead, for another size."},
                }),
                &[],
            ),
        ),
        tool(
            "run",
            "Run the workflow and wait. Only when the user wants a result. test: only targets, to check an edit: nothing is sent, uploaded or saved.",
            object(
                json!({
                    "count": {"type": "integer", "minimum": 1, "maximum": 8},
                    "targets": texts(),
                    "test": {"type": "boolean"},
                }),
                &[],
            ),
        ),
        tool(
            "open_template",
            "Open one of Graft's ready workflows or the user's own templates in a new tab and go on there: the surest start for something new. Words find the closest.",
            object(
                json!({"name": {"type": "string", "description": "e.g. sdxl-text-to-image, or words: upscale photo"}}),
                &["name"],
            ),
        ),
        tool(
            "list_outputs",
            "The newest saved results, with their marks.",
            object(
                json!({"mark": {"enum": ["keep", "reject", "unmarked"]}}),
                &[],
            ),
        ),
        tool(
            "mark_outputs",
            "Mark results by path when the user says which. Deletes nothing.",
            object(
                json!({"paths": texts(), "mark": {"enum": ["keep", "reject", "none"]}}),
                &["paths", "mark"],
            ),
        ),
    ];
    let of_assets = graft_mcp::assets::definitions(false).into_iter();
    all.extend(of_assets.map(|(name, about, parameters)| tool(name, &about, parameters)));
    debug_assert!(all.iter().map(|t| &t["name"]).eq(TOOLS.iter()));
    all
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_definitions_stay_short() {
        let all = definitions();
        assert!(all.iter().map(|t| t["name"].as_str().unwrap()).eq(TOOLS));
        let bytes = serde_json::to_string(&all).unwrap().len();
        assert!(
            bytes < 10_000,
            "{bytes} bytes: the model reads them before every answer"
        );
        // The rules stand before them: what was added to one was taken from the other.
        let rules = crate::context::RULES.trim().len();
        assert!(
            bytes + rules <= 12_776,
            "{bytes} and {rules} bytes of rules"
        );
        let ops = all[3]["parameters"]["properties"]["ops"]["items"]["anyOf"].as_array();
        let ops = ops.unwrap().iter();
        assert!(
            ops.map(|o| o["properties"]["op"]["const"].as_str().unwrap())
                .eq(OPS)
        );
    }

    /// What a step refuses in a schema (docs/contracts/assistant-step.md).
    #[test]
    fn the_schemas_use_only_words_a_step_knows() {
        const KNOWN: &[&str] = &[
            "type",
            "properties",
            "required",
            "additionalProperties",
            "items",
            "minItems",
            "maxItems",
            "enum",
            "const",
            "anyOf",
            "oneOf",
            "minimum",
            "maximum",
            "description",
        ];
        fn check(schema: &Value) {
            let Some(o) = schema.as_object() else { return };
            for (word, v) in o {
                assert!(KNOWN.contains(&word.as_str()), "{word}");
                match (word.as_str(), v) {
                    ("properties", Value::Object(p)) => p.values().for_each(check),
                    ("anyOf" | "oneOf", Value::Array(a)) => a.iter().for_each(check),
                    ("items" | "additionalProperties", v) => check(v),
                    _ => {}
                }
            }
        }
        definitions().iter().for_each(|t| check(&t["parameters"]));
    }
}
