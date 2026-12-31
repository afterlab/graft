//! The tools of the assistant, as the model reads them. They run through Graft's MCP code; the definitions here are
//! shorter than the MCP ones, because the model reads them before every answer.

use serde_json::{Value, json};

/// The names, in the order the model reads them. Nothing else can be called.
pub const TOOLS: [&str; 14] = [
    "search_nodes",
    "describe_node",
    "get_graph",
    "edit_graph",
    "tidy_workflow",
    "validate_graph",
    "set_selection",
    "list_models",
    "download_models",
    "prepare_workflow",
    "run",
    "open_template",
    "list_outputs",
    "mark_outputs",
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

fn object(properties: Value, required: &[&str]) -> Value {
    json!({"type": "object", "properties": properties, "required": required, "additionalProperties": false})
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
    // A subgraph's id; left out it is the top graph.
    fields["scope"] = text();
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
            json!({"from": port("ckpt:model"), "to": port("sampler:model")}),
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
            "label": {"type": "string", "description": "What the edit does, in a few words."},
            "ops": {"type": "array", "minItems": 1, "items": {"anyOf": ops}},
        }),
        &["ops"],
    )
}

const EDIT_GRAPH: &str = r#"Change the workflow. The ops run in order, all or nothing; the user sees it at once and can undo it. You choose the ids of new nodes and can use them in later ops of the same call. An input of add_node is {"value": v} or {"from": "node:port"}; set_input only sets a value, connect makes a link. Read describe_node before you add a type you do not know. The answer names every new problem: repair it with another edit.
Example, a picture made larger before it is saved:
{"ops":[{"op":"add_node","id":"big","type":"ImageScale","inputs":{"image":{"from":"decode:image"}}},{"op":"connect","from":"big:image","to":"save:images"},{"op":"set_input","to":"sampler:steps","value":30}]}
A wide picture, a size no preset has:
{"ops":[{"op":"set_input","to":"n_latent:preset","value":"custom"},{"op":"set_input","to":"n_latent:width","value":1400},{"op":"set_input","to":"n_latent:height","value":600}]}
A model file input: {"value": {"name": "checkpoints/sdxl-base.safetensors", "kind": "checkpoint"}}, with the file name list_models gives, without its quotes, and its kind."#;

const TIDY: &str = "Arrange the workflow neatly, one undo step: each stage a band read left to right, the stages as columns side by side (default) or rows, a frame round each named stage, and the name its tab shows. Only places change, never links or settings.";

fn tidy() -> Value {
    let point = json!({"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2});
    object(
        json!({
            "stages": {"type": "array", "description": "In order, each node once.", "items": object(json!({"name": text(), "nodes": texts()}), &["name", "nodes"])},
            "stages_as": {"type": "string", "enum": ["rows", "columns"]},
            "nodes": {"type": "array", "items": {"type": "string"}, "description": "Only these, where they are."},
            "moves": {"type": "array", "items": object(json!({"ids": texts(), "to": point, "by": point}), &["ids"])},
            "name": {"type": "string", "description": "The tab's name."},
            "scope": text(),
        }),
        &[],
    )
}

/// The definitions, as a step takes them: name, description, parameters.
pub fn definitions() -> Vec<Value> {
    let tool = |name: &str, description: &str, parameters: Value| json!({"name": name, "description": description, "parameters": parameters});
    let all = vec![
        tool(
            "search_nodes",
            "Find node types by two or three words of what they do (\"load image\", \"upscale model\"), or by the type of a port they accept or produce, e.g. \"Latent<sdxl>\". At most ten come back: try other words.",
            object(
                json!({"query": text(), "accepts": text(), "produces": text()}),
                &[],
            ),
        ),
        tool(
            "describe_node",
            "The inputs and outputs of one node type, with defaults, limits and choices.",
            object(
                json!({"type": {"type": "string", "description": "e.g. Sampler"}}),
                &["type"],
            ),
        ),
        tool(
            "get_graph",
            "The workflow as it is now, one line per node. The newest message has it already; use this for a large workflow or after many edits.",
            object(
                json!({"nodes": {"type": "array", "items": {"type": "string"}, "description": "Only these ids and what they are linked to."}}),
                &[],
            ),
        ),
        tool("edit_graph", EDIT_GRAPH, edit_graph()),
        tool("tidy_workflow", TIDY, tidy()),
        tool(
            "validate_graph",
            "Every problem of the workflow. Edits are checked by themselves.",
            object(json!({}), &[]),
        ),
        tool(
            "set_selection",
            "Select nodes on the canvas to show the user which ones you mean.",
            object(json!({"nodes": texts()}), &["nodes"]),
        ),
        tool(
            "list_models",
            "The model files on this PC, and those that can be downloaded, by kind (checkpoint, diffusion_model, text_encoder, vae, lora, controlnet, upscale, ...), family or words. A file on this PC is shown in quotes: that name, without them, goes into a model input. A download has a plugin and a model id for download_models.",
            object(
                json!({"kind": text(), "arch": text(), "query": text()}),
                &[],
            ),
        ),
        tool(
            "download_models",
            "Download a model that list_models or a problem names with its plugin and model id. The user is asked first.",
            object(
                json!({"plugin": text(), "model": text()}),
                &["plugin", "model"],
            ),
        ),
        tool(
            "prepare_workflow",
            "Install everything the open workflow is missing, at once: models that fit this PC, Python parts. Asks the user once with the whole list, downloads in the background and fills the inputs in. A ready workflow the user names: open_template first.",
            object(
                json!({
                    "then_run": {"type": "boolean", "description": "Run it when it is ready; only if the user said so."},
                    "instead": {"type": "array", "items": {"type": "string"}, "description": "Model ids to take in place of the chosen ones, when the user wants another size."},
                }),
                &[],
            ),
        ),
        tool(
            "run",
            "Run the workflow and wait until it ends. Only when the user wants a result, not to test an edit.",
            object(
                json!({"count": {"type": "integer", "minimum": 1, "maximum": 8}}),
                &[],
            ),
        ),
        tool(
            "open_template",
            "Open one of Graft's ready workflows in a new tab and go on there: the surest start for something new. Words find the closest ones, an exact name opens it.",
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
            bytes < 9_000,
            "{bytes} bytes: the model reads them before every answer"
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
