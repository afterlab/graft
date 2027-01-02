//! The tools that are seldom needed, behind one door: `more_tools` names each in a few words, says how one is used, and uses it. The
//! list a model reads before every answer stays short that way, and never changes. Called straight away by their names they
//! work too.

use super::tools::{EDIT_OPS, MORE_OPS, object, text, texts, tool};
use serde_json::{Value, json};

pub const DOOR: &str = "more_tools";

/// Their names, in the order the model reads them.
pub const MORE: [&str; 11] = [
    "workflows",
    "edit_more",
    "edit_frames",
    "set_selection",
    "memory",
    "import_model",
    "download_models",
    "list_outputs",
    "mark_outputs",
    "list_plugins",
    "list_variables",
];

/// The door itself, as the model reads it.
pub(super) fn door() -> Value {
    tool(
        DOOR,
        "More tools. With tool alone: how to use it; with arguments: uses it. workflows: tabs, files: open, new, a copy to try \
         things in, save, compare, export. edit_more: subgraphs, notes. set_selection: shows nodes. memory: card, RAM, \
         loaded models; frees them. import_model: a file the user names. list_outputs: saved results.",
        object(
            json!({"tool": {"enum": MORE}, "arguments": {"type": "object", "additionalProperties": {}}}),
            &["tool"],
        ),
    )
}

/// What a tool behind the door takes, and a call of it that is right.
fn about(name: &str) -> Option<(Value, Value)> {
    Some(match name {
        "workflows" => (
            tool(
                name,
                "The open tabs (tabs) and the files of the workflows folder (saved; name: words of it). open: a file by its \
                 path, also one of ComfyUI. new: an empty one called name. copy: this workflow in a tab beside it, to try \
                 something without touching it. go_to: another tab (doc). This chat goes along to the tab it opens. compare: \
                 what differs from another tab, a file or \"saved\", its own file (with). save: into its own file, or as name \
                 in the workflows folder; only when the user asks. export: with its files as a .zip or a new folder (path).",
                object(
                    json!({
                        "action": {"enum": ["tabs", "saved", "open", "new", "copy", "go_to", "compare", "save", "export"]},
                        "doc": {"type": "string", "description": "a tab's id"},
                        "path": {"type": "string", "description": "a whole path"},
                        "name": text(),
                        "with": {"type": "string", "description": "a tab's id, a whole path or saved"},
                    }),
                    &["action"],
                ),
            ),
            json!({"action": "copy"}),
        ),
        "edit_more" => (
            tool(
                name,
                "edit_graph with more ops; all of its ops work here too, and all is one step.\n\
                 collapse_to_subgraph {ids, title, subgraph?, call?}: nodes become a subgraph and one node that calls it; \
                 subgraph and call are the ids you choose. expand_subgraph_call {id}: the nodes of a call stand in its place. \
                 change_sockets {id: the subgraph's, add_inputs: [{name, to}], add_outputs: [{name, from}], rename_inputs: \
                 {old: new}, rename_outputs, remove_inputs: [names], remove_outputs, order_inputs, order_outputs}: to and from \
                 are ports inside. copy_subgraph {id: the call's, subgraph?}: this call gets a subgraph of its own, the other \
                 calls keep theirs. add_note {id?, note: {rect: [x, y, width, height], text, color: label1..label8}}, \
                 update_note {id, note}, remove_notes {ids}.",
                object(
                    json!({
                        "ops": {"type": "array", "minItems": 1, "items": object(json!({"op": text()}), &["op"])},
                        "scope": text(),
                        "label": text(),
                        "preview": {"type": "boolean"},
                        "undo": text(),
                    }),
                    &[],
                ),
            ),
            json!({"ops": [{"op": "collapse_to_subgraph", "ids": ["sampler", "decode"], "title": "Make the picture", "subgraph": "sg_make", "call": "make"}]}),
        ),
        "edit_frames" => (
            tool(
                name,
                "The frames round nodes, one by one. id: a frame's id or title, as get_graph with layout gives it. add takes \
                 title and nodes; fit draws it round what it holds; by: [x, y] moves it with its nodes.",
                object(json!({"frames": frames(), "scope": text()}), &["frames"]),
            ),
            json!({"frames": [{"do": "add", "title": "Sampling", "nodes": ["sampler", "latent"], "color": "label3"}]}),
        ),
        "set_selection" => (
            tool(
                name,
                "Select nodes on the canvas to show the user which ones you mean.",
                object(json!({"nodes": texts()}), &["nodes"]),
            ),
            json!({"nodes": ["sampler"]}),
        ),
        "memory" => (
            tool(
                name,
                "What the card, RAM and the disks have free, which models are loaded, and what is kept of earlier runs. free: \
                 names of loaded models, all, or results. What runs now is never touched; the user is asked when runs of \
                 theirs wait.",
                object(json!({"free": texts()}), &[]),
            ),
            json!({}),
        ),
        "import_model" => (
            tool(
                name,
                "Bring a model file the user names into Graft's folders. Without start: what it is and where it would go. The \
                 user is asked.",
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
            json!({"path": "/models/soft.safetensors"}),
        ),
        "download_models" => (
            tool(
                name,
                "Download a model that list_models or a problem names. The user is asked.",
                object(
                    json!({"plugin": text(), "model": text()}),
                    &["plugin", "model"],
                ),
            ),
            json!({"plugin": "graft.core", "model": "sdxl-base"}),
        ),
        "list_outputs" => (
            tool(
                name,
                "The saved results of all workflows, the newest first, with their marks. query: words of the file's name or \
                 the workflow. view_result takes their paths.",
                object(
                    json!({
                        "query": text(),
                        "mark": {"enum": ["keep", "reject", "unmarked"]},
                        "offset": {"type": "integer", "minimum": 0},
                    }),
                    &[],
                ),
            ),
            json!({"query": "fox"}),
        ),
        "mark_outputs" => (
            tool(
                name,
                "Mark results by path when the user says which. Deletes nothing.",
                object(
                    json!({"paths": texts(), "mark": {"enum": ["keep", "reject", "none"]}}),
                    &["paths", "mark"],
                ),
            ),
            json!({"paths": ["/outputs/fox_00001.png"], "mark": "keep"}),
        ),
        "list_plugins" => (
            tool(
                name,
                "The installed plugins, and what is wrong with them.",
                object(json!({}), &[]),
            ),
            json!({}),
        ),
        "list_variables" => (
            tool(
                name,
                "The variables a Variable node can name, never their values.",
                object(json!({}), &[]),
            ),
            json!({}),
        ),
        _ => return None,
    })
}

/// A frame and what is done with it, as `edit_frames` takes it.
fn frames() -> Value {
    let point = json!({"type": "array", "items": {"type": "number"}});
    json!({"type": "array", "minItems": 1, "items": object(
        json!({
            "do": {"enum": ["add", "rename", "color", "fit", "move", "remove"]},
            "id": text(),
            "title": text(),
            "nodes": texts(),
            "color": {"type": "string", "description": "label1..label8"},
            "by": point,
        }),
        &["do"],
    )})
}

/// The definition of a tool behind the door.
pub(crate) fn definition(name: &str) -> Option<Value> {
    Some(about(name)?.0)
}

/// How a tool behind the door is used.
fn how(name: &str) -> Option<String> {
    let (about, example) = about(name)?;
    let example = json!({"tool": name, "arguments": example});
    Some(format!(
        "{name}: {}\nIts arguments: {}\nA call of it: {DOOR} {example}\nNothing was done yet.",
        about["description"].as_str().unwrap_or_default(),
        about["parameters"]
    ))
}

/// A call as it is meant: the name and the arguments of the tool behind the door, and whether it came through it. Only to be
/// told how a tool is used stays a call of the door.
pub(crate) fn opened(name: &str, arguments: &Value) -> (String, Value, bool) {
    let inner = arguments["tool"].as_str().unwrap_or_default();
    let known = MORE.contains(&inner) || super::TOOLS.contains(&inner) && inner != DOOR;
    if name != DOOR || !known {
        return (name.to_owned(), arguments.clone(), false);
    }
    let fields = about(inner).map(|(a, _)| a["parameters"]["properties"].clone());
    let none = fields.is_some_and(|f| f.as_object().is_some_and(serde_json::Map::is_empty));
    match &arguments["arguments"] {
        given @ Value::Object(_) => (inner.to_owned(), given.clone(), true),
        // There is nothing to say of one that takes none.
        Value::Null if none => (inner.to_owned(), json!({}), true),
        _ => (name.to_owned(), arguments.clone(), false),
    }
}

/// The call as the model wrote it: what it reads again is what it said.
pub(crate) fn written(name: &str, arguments: &Value) -> Value {
    json!({"name": DOOR, "arguments": {"tool": name, "arguments": arguments}})
}

/// What the door says when it was not opened.
pub(super) fn ask(arguments: &Value) -> Result<String, String> {
    let name = arguments["tool"].as_str().unwrap_or_default();
    let Some(how) = how(name) else {
        return Err(match super::TOOLS.contains(&name) && name != DOOR {
            true => format!("{name} is a tool of its own: call it by its name"),
            false => format!(
                "there is no tool {name:?} here; there are {}",
                MORE.join(", ")
            ),
        });
    };
    let beside = arguments.as_object().into_iter().flat_map(|a| a.keys());
    let beside: Vec<&String> = beside
        .filter(|k| !["tool", "arguments"].contains(&k.as_str()))
        .collect();
    match (beside.first(), &arguments["arguments"]) {
        (Some(one), _) => Err(format!(
            "{one} belongs into arguments: {DOOR} {{\"tool\": \"{name}\", \"arguments\": {{...}}}}"
        )),
        (None, Value::Null) => Ok(how),
        (None, _) => Err(format!("arguments is an object.\n{how}")),
    }
}

/// Why `edit_graph` does not take an op, and what does.
pub(super) fn no_op(i: usize, name: &str) -> String {
    if MORE_OPS.contains(&name) {
        return format!(
            "ops[{i}]: {name} is an op of edit_more. Send the same ops with {DOOR} {{\"tool\": \"edit_more\", \"arguments\": \
             {{\"ops\": [...]}}}}"
        );
    }
    format!(
        "ops[{i}]: no op {name:?}; the ops are {}; subgraphs and notes: {DOOR} {{\"tool\": \"edit_more\"}}",
        EDIT_OPS.join(", ")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_tool_behind_the_door_says_how_it_is_used() {
        let door = door();
        for name in MORE {
            assert!(door.to_string().contains(name), "{name} is not named");
            let how = ask(&json!({"tool": name})).unwrap();
            assert!(how.len() < 2_600, "{name}: {} bytes", how.len());
            // The call it shows is one the door takes.
            let (about, example) = about(name).unwrap();
            let (inner, given, through) =
                opened(DOOR, &json!({"tool": name, "arguments": example}));
            assert_eq!((inner.as_str(), &given, through), (name, &example, true));
            let fields = about["parameters"]["properties"].as_object().unwrap();
            assert!(
                example
                    .as_object()
                    .unwrap()
                    .keys()
                    .all(|k| fields.contains_key(k))
            );
            let needed = about["parameters"]["required"].as_array();
            for needed in needed.into_iter().flatten() {
                assert!(example.get(needed.as_str().unwrap()).is_some(), "{name}");
            }
            assert_eq!(
                written(name, &example)["arguments"],
                json!({"tool": name, "arguments": example})
            );
        }
    }

    #[test]
    fn a_call_of_the_door_is_read_as_it_is_meant() {
        let of = |v: Value| opened(DOOR, &v);
        assert_eq!(
            of(json!({"tool": "list_plugins"})),
            ("list_plugins".into(), json!({}), true)
        );
        assert_eq!(
            of(json!({"tool": "run", "arguments": {"test": true}})).0,
            "run"
        );
        assert!(!of(json!({"tool": "memory"})).2);
        let why = |v: Value| ask(&v).unwrap_err();
        assert!(
            why(json!({"tool": "memory", "free": ["all"]})).contains("free belongs into arguments")
        );
        assert!(
            why(json!({"tool": "memory", "arguments": "all"})).contains("arguments is an object")
        );
        assert!(why(json!({"tool": "run"})).contains("call it by its name"));
        assert!(why(json!({"tool": "nothing"})).contains("workflows, edit_more"));
        // The door does not lead to itself.
        assert!(!of(json!({"tool": DOOR, "arguments": {}})).2);
        // Nothing else is touched.
        assert_eq!(opened("run", &json!({})), ("run".into(), json!({}), false));
    }
}
