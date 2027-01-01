//! The ops of `edit_graph`: all of them with every field ([`whole`]), what a client gets of that ([`short`]), and what a
//! refusal says of one op so that the next try is right ([`form`]).
//!
//! Eleven ops make most edits, and every client reads their exact schema. The others stand there as one entry with their
//! fields in words; who gets one wrong is told its fields and types and sees a correct one.

use crate::tools::schema_of;
use graft_core::graph::Transaction;
use serde_json::{Map, Value, json};
use std::collections::BTreeSet;

/// Ops only the app sends. They are read here too, but no client is told of them.
const APP_OPS: &[&str] = &[
    "paste",
    "restore",
    "set_requires",
    "set_run_count",
    "set_viewport",
    "unbind_asset",
];

/// The definitions of the schema a client gets; `tests/agent.rs` holds it to [`whole`].
pub(crate) fn short() -> Value {
    serde_json::from_str(include_str!("edit_ops.json")).expect("edit_ops.json is JSON")
}

/// Every op an agent may write, from the types that read it: without the app's own ops, the widget of an interface input (it
/// follows from the type), what Graft fills in of an asset, and null defaults.
pub(crate) fn whole() -> Map<String, Value> {
    let mut defs = Map::new();
    schema_of::<Transaction>(&mut defs);
    if let Some(ops) = defs
        .get_mut("EditOp")
        .and_then(|e| e.get_mut("oneOf"))
        .and_then(Value::as_array_mut)
    {
        ops.retain(|op| !name_of(op).is_some_and(|n| APP_OPS.contains(&n)));
        for op in ops {
            if name_of(op) == Some("bind_asset")
                && let Some(p) = op.get_mut("properties").and_then(Value::as_object_mut)
            {
                p.remove("asset");
                // The name is enough: Graft looks the asset up (`assets::fill_bind`).
                op["required"] = json!(["op", "name"]);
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
    defs.values_mut().for_each(drop_nulls);
    let mut used = BTreeSet::new();
    let mut next = vec!["EditOp".to_owned()];
    while let Some(name) = next.pop() {
        if let Some(d) = defs.get(&name).filter(|_| used.insert(name.clone())) {
            refs(d, &mut next);
        }
    }
    defs.retain(|name, _| used.contains(name));
    defs
}

fn name_of(op: &Value) -> Option<&str> {
    op.pointer("/properties/op/const").and_then(Value::as_str)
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

/// Whether the client has the exact schema of this op already.
pub(crate) fn is_common(op: &str) -> bool {
    let short = short();
    let forms = short["EditOp"]["anyOf"].as_array();
    forms.into_iter().flatten().any(|f| name_of(f) == Some(op))
}

/// The fields of an op with their types, and one that is right. None for a name no op has.
pub(crate) fn form(op: &str) -> Option<String> {
    let defs = whole();
    let forms = defs.get("EditOp")?.get("oneOf")?.as_array()?;
    let form = forms.iter().find(|f| name_of(f) == Some(op))?;
    let mut said = format!("{op} takes {} (? may be left out)", written(form, &defs, 0));
    if let Some(example) = EXAMPLES.iter().find(|e| {
        let e: Value = serde_json::from_str(e).unwrap_or_default();
        e["op"] == op
    }) {
        said.push_str(&format!("\nExample: {example}"));
    }
    Some(said)
}

/// A schema as somebody would write the value.
fn written(s: &Value, defs: &Map<String, Value>, depth: usize) -> String {
    if let Some(name) = s["$ref"].as_str() {
        let to = name.trim_start_matches("#/$defs/");
        return defs
            .get(to)
            .map_or("any".into(), |d| written(d, defs, depth));
    }
    if let Some(one) = s.get("const") {
        return one.to_string();
    }
    if let Some(all) = s["enum"].as_array() {
        return joined(all.iter().map(Value::to_string));
    }
    if let Some(forms) = s["anyOf"].as_array().or(s["oneOf"].as_array()) {
        return joined(forms.iter().map(|f| written(f, defs, depth)));
    }
    if let Some(types) = s["type"].as_array() {
        let plain = types.iter().filter_map(Value::as_str);
        return joined(plain.map(|t| of_type(t, s, defs, depth)));
    }
    s["type"]
        .as_str()
        .map_or("any".into(), |t| of_type(t, s, defs, depth))
}

fn joined(all: impl Iterator<Item = String>) -> String {
    all.collect::<Vec<_>>().join(" | ")
}

/// Objects deeper than this are only called so: what stands there is rare, and the error names the field.
const DEPTH: usize = 2;

fn of_type(ty: &str, s: &Value, defs: &Map<String, Value>, depth: usize) -> String {
    match ty {
        "array" => {
            let item = written(&s["items"], defs, depth);
            match s["minItems"].as_u64().filter(|n| *n <= 4) {
                Some(n) if s["maxItems"] == s["minItems"] => {
                    format!("[{}]", vec![item; n as usize].join(", "))
                }
                _ => format!("[{item}, ...]"),
            }
        }
        "object" => {
            let Some(fields) = s["properties"].as_object().filter(|_| depth <= DEPTH) else {
                return match &s["additionalProperties"] {
                    of @ Value::Object(_) => format!("{{name: {}}}", written(of, defs, depth + 1)),
                    _ => "object".into(),
                };
            };
            let needed = s["required"].as_array();
            let needed = |k: &String| needed.is_some_and(|r| r.iter().any(|n| n == k));
            // The op's name first, then what must be there.
            let mut names: Vec<&String> = fields.keys().collect();
            names.sort_by_key(|k| (*k != "op", !needed(k)));
            // A scope left out is the root.
            let fields = names.into_iter().map(|k| {
                let may = if needed(k) && k != "scope" { "" } else { "?" };
                format!("\"{k}\"{may}: {}", written(&fields[k], defs, depth + 1))
            });
            format!("{{{}}}", fields.collect::<Vec<_>>().join(", "))
        }
        "null" => "null".into(),
        ty => ty.into(),
    }
}

/// One correct op of each kind, in an order in which all work on the workflow of the examples of `edit_graph`
/// (`tests/edit_ops.rs` does it). Names of other nodes and sockets are to be replaced.
const EXAMPLES: &[&str] = &[
    r#"{"op":"add_node","scope":"root","id":"words","type":"graft.std@1.0/String","inputs":{"value":{"value":"a red fox"}},"pos":[0,0]}"#,
    r#"{"op":"connect","scope":"root","from":"words:value","to":"pos:text"}"#,
    r#"{"op":"disconnect","scope":"root","to":"pos:text"}"#,
    r#"{"op":"set_input","scope":"root","to":"sampler:steps","value":20}"#,
    r#"{"op":"reset_input","scope":"root","to":"sampler:steps"}"#,
    r#"{"op":"set_node_mode","scope":"root","ids":["words"],"mode":"bypass"}"#,
    r#"{"op":"set_node_title","scope":"root","id":"words","title":"Prompt"}"#,
    r#"{"op":"replace_node","scope":"root","id":"words","type":"graft.std@1.0/String"}"#,
    r#"{"op":"expose_input","input":{"name":"steps","type":"Int","bind":["sampler:steps"]}}"#,
    r#"{"op":"expose_output","output":{"name":"result","from":"decode:image"}}"#,
    r#"{"op":"insert_on_link","scope":"root","link":"save:images","id":"scale","type":"graft.core@1.0/ImageScale","pos":[900,0]}"#,
    r#"{"op":"set_node_props","scope":"root","id":"sampler","props":{"note":"checked"}}"#,
    r#"{"op":"change_node_version","scope":"root","id":"sampler","to":"graft.core@1.0/Sampler"}"#,
    r#"{"op":"add_variadic_port","scope":"root","id":"join","port":"parts"}"#,
    r#"{"op":"remove_variadic_port","scope":"root","to":"join:parts.1"}"#,
    r#"{"op":"move_nodes","scope":"root","ids":["decode","save"],"delta":[200,0]}"#,
    r#"{"op":"set_node_color","scope":"root","ids":["sampler"],"color":"label3"}"#,
    r#"{"op":"set_node_locked","scope":"root","ids":["sampler"],"locked":false}"#,
    r#"{"op":"dissolve_nodes","scope":"root","ids":["scale"]}"#,
    r#"{"op":"set_node_layout","scope":"root","id":"sampler","layout":{"pos":[600,0],"width":320,"color":"label3"}}"#,
    r#"{"op":"add_reroute","scope":"root","id":"r_turn","pos":[500,300]}"#,
    r#"{"op":"move_reroutes","scope":"root","ids":["r_turn"],"delta":[0,40]}"#,
    r#"{"op":"set_route","scope":"root","to":"sampler:latent","via":["r_turn"]}"#,
    r#"{"op":"remove_reroutes","scope":"root","ids":["r_turn"]}"#,
    r#"{"op":"add_frame","scope":"root","id":"f_stage","frame":{"rect":[0,0,800,600],"title":"Sampling","color":"label2"}}"#,
    r#"{"op":"update_frame","scope":"root","id":"f_stage","frame":{"rect":[0,0,900,600],"title":"Sampling","color":"label4","mode":"bypass"}}"#,
    r#"{"op":"remove_frames","scope":"root","ids":["f_stage"]}"#,
    r#"{"op":"add_note","scope":"root","id":"sn_why","note":{"rect":[0,-200,300,120],"text":"20 steps are enough.","color":"label1"}}"#,
    r#"{"op":"update_note","scope":"root","id":"sn_why","note":{"rect":[0,-200,300,120],"text":"30 steps are enough.","color":"label1"}}"#,
    r#"{"op":"remove_notes","scope":"root","ids":["sn_why"]}"#,
    r#"{"op":"collapse_to_subgraph","scope":"root","ids":["latent"],"subgraph":"sg_size","call":"size","title":"Size"}"#,
    r#"{"op":"set_subgraph_interface","id":"sg_size","inputs":[{"name":"width","type":"Int","default":1024}],"outputs":[{"name":"empty","type":"Latent<sdxl>","from":"latent:latent"}],"renamed_outputs":{"latent":"empty"}}"#,
    r#"{"op":"change_sockets","id":"sg_size","add_inputs":[{"name":"height","to":"latent:height"}],"rename_outputs":{"empty":"latent"}}"#,
    r#"{"op":"copy_subgraph","scope":"root","id":"size","subgraph":"sg_size_2"}"#,
    r#"{"op":"expand_subgraph_call","scope":"root","id":"size","ids":{"latent":"latent"}}"#,
    r#"{"op":"remove_subgraph","id":"sg_size"}"#,
    r#"{"op":"unexpose_input","name":"steps"}"#,
    r#"{"op":"unexpose_output","name":"result"}"#,
    r#"{"op":"set_meta","meta":{"title":"Red fox","description":"A fox in the snow","tags":["animal"]}}"#,
    r#"{"op":"set_bank","name":"animals","bank":{"entries":["a red fox","a grey wolf"]}}"#,
    r#"{"op":"bind_asset","name":"mira"}"#,
    r#"{"op":"remove_nodes","scope":"root","ids":["words"],"reconnect":true}"#,
];
