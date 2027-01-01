//! What the assistant does, in the user's words: the line of a tool while it runs, when it is done and when it failed,
//! the rows behind it, and what a turn changed. Pure.

use graft_assistant::chats::{Part, ToolState, ToolUse};
use graft_graph::{GraphDoc, Input, Scope};
use serde_json::Value;

use crate::canvas::assist::Names;
use crate::display;
use crate::icons::Icon;

/// The names the user sees for what a tool call names by id.
pub trait Titles {
    fn node(&self, id: &str) -> Option<String>;
    fn kind(&self, ty: &str) -> String;
    fn port(&self, node: &str, port: &str) -> String;
}

impl Titles for Names {
    fn node(&self, id: &str) -> Option<String> {
        Names::node(self, id)
    }
    fn kind(&self, ty: &str) -> String {
        Names::kind(self, ty)
    }
    fn port(&self, node: &str, port: &str) -> String {
        Names::port(self, node, port)
    }
}

/// The longest value a line shows.
const VALUE: usize = 32;

pub fn icon(tool: &str) -> Icon {
    match tool {
        "search_nodes" | "describe_node" | "own_search" => Icon::Search,
        "get_graph" | "view_workflow" | "view_result" | "own_read" => Icon::Eye,
        "edit_graph" | "edit_more" | "own_change" => Icon::Edit,
        "validate_graph" => Icon::Check,
        "set_selection" => Icon::Frame,
        "list_models" | "import_model" | "download_models" | "prepare_workflow" => Icon::Models,
        "run" => Icon::Play,
        "open_template" => Icon::Star,
        "queue" => Icon::List,
        "workflows" => Icon::FolderOpen,
        "list_outputs" | "mark_outputs" => Icon::Image,
        "tidy_workflow" | "edit_frames" => Icon::Grid,
        "list_assets" => Icon::Gallery,
        "edit_asset" => Icon::Edit,
        _ => Icon::Bolt,
    }
}

/// The user said no to what the tool asked (a download, say): that is an answer, not a failure.
pub fn declined(tool: &ToolUse) -> bool {
    tool.state == ToolState::Failed && tool.result.starts_with("denied: ")
}

/// The one line of a tool. `again`: it failed and the assistant goes on.
pub fn line(tool: &ToolUse, names: &dyn Titles, again: bool) -> String {
    if declined(tool) {
        return match tool.name.as_str() {
            "prepare_workflow" => "Looked at what the workflow needs".into(),
            "download_models" => "Nothing was downloaded".into(),
            "import_model" => "The model file was not added".into(),
            "run" => "Did not run".into(),
            "list_assets" => "Did not look at your assets".into(),
            "edit_asset" => "Left the asset as it is".into(),
            "view_result" => "Did not look at the results".into(),
            "memory" => "Left the memory as it is".into(),
            "queue" => match arg(tool, "action") {
                "cancel" => "Left your runs as they are".into(),
                "first" => "Left the order as it is".into(),
                _ => "Did not run".into(),
            },
            _ => failed(tool, names),
        };
    }
    if !tool.title.is_empty() {
        return own(tool, again);
    }
    match tool.state {
        ToolState::Writing | ToolState::Running => running(tool, names),
        ToolState::Done => done(tool, names),
        ToolState::Stopped => format!("{}, stopped", running(tool, names)),
        ToolState::Failed if again => format!("{}, trying again", failed(tool, names)),
        ToolState::Failed => failed(tool, names),
    }
}

/// The line of a step a program took with a tool of its own: what it worked on, short, and how that went.
fn own(tool: &ToolUse, again: bool) -> String {
    let title = tool.title.trim();
    let first = title.lines().next().unwrap_or_default();
    let what = match tool.name.as_str() {
        // "server · tool" is what it is called: never cut.
        "own_tool" => first.to_owned(),
        "own_read" => file(first),
        "own_change" => match title.lines().count() {
            0 | 1 => file(first),
            more => format!("{} and {} more", file(first), more - 1),
        },
        "own_search" => format!("“{}”", short(first)),
        _ => short(first),
    };
    let (running, done, not) = match tool.name.as_str() {
        "own_command" => ("Running ", "Ran ", "Could not run "),
        "own_read" => ("Reading ", "Read ", "Could not read "),
        "own_change" => ("Changing ", "Changed ", "Could not change "),
        "own_web" => ("Opening ", "Opened ", "Could not open "),
        "own_search" => ("Searching for ", "Searched for ", "Could not search for "),
        _ => ("Running ", "", ""),
    };
    let failed = match tool.name.as_str() {
        "own_tool" => format!("{what} did not work"),
        _ => format!("{not}{what}"),
    };
    match tool.state {
        ToolState::Writing | ToolState::Running => format!("{running}{what}"),
        ToolState::Done => format!("{done}{what}"),
        ToolState::Stopped => format!("{running}{what}, stopped"),
        ToolState::Failed if again => format!("{failed}, trying again"),
        ToolState::Failed => failed,
    }
}

/// A file by its name and the folder it is in, when the whole path is long.
fn file(path: &str) -> String {
    if path.chars().count() <= VALUE {
        return path.to_owned();
    }
    let parts: Vec<&str> = path.split(['/', '\\']).filter(|p| !p.is_empty()).collect();
    match parts.as_slice() {
        [.., folder, name] => format!("…/{folder}/{name}"),
        _ => short(path),
    }
}

/// The rows of a step a program took itself: what it was called with, whole.
fn own_sent(tool: &ToolUse) -> Vec<(String, String)> {
    let whole = |v: &Value| match v {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    };
    match &tool.arguments {
        Value::Object(args) => args
            .iter()
            .map(|(name, v)| (display::words(name), whole(v)))
            .collect(),
        Value::Null => {
            let label = match tool.name.as_str() {
                "own_command" => "Command",
                "own_read" | "own_change" => "File",
                "own_web" => "Address",
                "own_search" => "Query",
                // Its title is its name, which the line shows.
                _ => return Vec::new(),
            };
            vec![(label.to_owned(), tool.title.clone())]
        }
        other => vec![("Arguments".to_owned(), whole(other))],
    }
}

fn arg<'a>(tool: &'a ToolUse, name: &str) -> &'a str {
    tool.arguments[name].as_str().unwrap_or_default().trim()
}

fn running(tool: &ToolUse, names: &dyn Titles) -> String {
    match tool.name.as_str() {
        "search_nodes" => "Looking for nodes".into(),
        "describe_node" => match arg(tool, "type") {
            "" => "Reading about a node".into(),
            ty if ty.starts_with(SUBGRAPH) => "Reading about a subgraph".into(),
            ty => format!("Reading about {}", names.kind(ty)),
        },
        "get_graph" => "Reading the workflow".into(),
        "edit_graph" | "edit_more" if undoes(tool) => "Taking an edit back".into(),
        "edit_graph" | "edit_more" if previews(tool) => "Trying a change".into(),
        "edit_graph" | "edit_more" => "Changing the workflow".into(),
        "validate_graph" => "Checking it".into(),
        "set_selection" => "Selecting nodes".into(),
        "list_models" => "Looking at your models".into(),
        "import_model" if starts(tool) => "Adding a model file".into(),
        "import_model" => "Looking at a model file".into(),
        "download_models" => "Downloading a model".into(),
        "prepare_workflow" => "Looking at what the workflow needs".into(),
        "run" if tests(tool) => "Testing the workflow".into(),
        "run" => "Running the workflow".into(),
        "open_template" => "Opening a template".into(),
        "tidy_workflow" => "Tidying the workflow".into(),
        "edit_frames" => "Changing the frames".into(),
        "view_workflow" => "Looking at the workflow".into(),
        "list_assets" => "Looking at your assets".into(),
        "edit_asset" => "Changing your assets".into(),
        "queue" => match arg(tool, "action") {
            "wait" => "Waiting for the runs",
            "log" => "Reading the log",
            "retry" => "Starting runs again",
            "first" => "Putting runs first",
            "cancel" => "Stopping runs",
            "pause" => "Pausing the queue",
            "resume" => "Resuming the queue",
            _ => "Looking at the runs",
        }
        .into(),
        "view_result" => format!("Looking at {}", results(tool)),
        "more_tools" => "Reading how a tool works".into(),
        "workflows" => match arg(tool, "action") {
            "tabs" => "Looking at your tabs",
            "saved" => "Looking at your workflows",
            "open" => "Opening a workflow",
            "new" => "Starting a new workflow",
            "copy" => "Copying the workflow",
            "go_to" => "Going to another tab",
            "compare" => "Comparing workflows",
            "save" => "Saving the workflow",
            "export" => "Exporting the workflow",
            _ => "Looking at your workflows",
        }
        .into(),
        "memory" if frees(tool) => "Freeing memory".into(),
        "memory" => "Looking at the memory".into(),
        "list_outputs" => "Looking at your results".into(),
        "mark_outputs" => "Marking results".into(),
        "list_plugins" => "Looking at the plugins".into(),
        "list_variables" => "Looking at the variables".into(),
        other => display::words(other),
    }
}

fn done(tool: &ToolUse, names: &dyn Titles) -> String {
    match tool.name.as_str() {
        "search_nodes" => match arg(tool, "query") {
            "" => "Looked for nodes".into(),
            words => format!("Looked for “{}”", short(words)),
        },
        "describe_node" => match arg(tool, "type") {
            ty if ty.starts_with(SUBGRAPH) => {
                format!(
                    "Read about {}",
                    quoted(&tool.result).unwrap_or("a subgraph")
                )
            }
            ty => format!("Read about {}", names.kind(ty)),
        },
        "get_graph" => "Read the workflow".into(),
        "edit_graph" | "edit_more" if undoes(tool) => match tool.result.starts_with("Took ") {
            true => "Took an edit back".into(),
            false => "There was nothing to take back".into(),
        },
        "edit_graph" | "edit_more" if previews(tool) => "Tried a change, nothing is changed".into(),
        "edit_graph" | "edit_more" => edited(&ops(tool), names),
        "validate_graph" => match problems(&tool.result) {
            0 => "Checked it: no problems".into(),
            1 => "Checked it: 1 problem".into(),
            n => format!("Checked it: {n} problems"),
        },
        "set_selection" => {
            let ids = tool.arguments["nodes"].as_array();
            match ids.map_or(&[][..], Vec::as_slice) {
                [one] => format!(
                    "Selected {}",
                    title(one.as_str().unwrap_or_default(), names)
                ),
                all => format!("Selected {}", count(all.len(), "node")),
            }
        }
        "list_models" => "Looked at your models".into(),
        "import_model" => {
            let file = file_name(arg(tool, "path"));
            match tool.result.as_str() {
                said if said.starts_with("It is in Graft now") => format!("Added {file}"),
                _ if tool.preparation.is_some() => format!("Started to copy {file}"),
                _ => format!("Looked at {file}"),
            }
        }
        "download_models" => match arg(tool, "model") {
            // The user wrote something meanwhile, and it goes on.
            model if tool.result.starts_with("The download of") => match model {
                "" => "Started to download a model".into(),
                model => format!("Started to download {model}"),
            },
            "" => "Downloaded a model".into(),
            model => format!("Downloaded {model}"),
        },
        "prepare_workflow" => "Looked at what the workflow needs".into(),
        "run" => ran(tool),
        "open_template" => match quoted(&tool.result) {
            Some(title) => format!("Opened {title}"),
            None => "Looked at the templates".into(),
        },
        "tidy_workflow" | "edit_frames" => tidied(tool),
        "queue" => match (arg(tool, "action"), tool.jobs.len()) {
            ("wait", _) => "Waited for the runs".into(),
            ("log", _) => "Read the log".into(),
            ("retry", 0) => "There was nothing to run again".into(),
            ("retry", 1) => "Started the run again".into(),
            ("retry", n) => format!("Started {n} runs again"),
            ("first", _) => "Put runs first".into(),
            ("cancel", _) => match tool.result.starts_with("Cancelled") {
                true => "Stopped runs".into(),
                false => "There was nothing to stop".into(),
            },
            ("pause", _) => "Paused the queue".into(),
            ("resume", _) => "Resumed the queue".into(),
            _ => "Looked at the runs".into(),
        },
        "view_result" => format!("Looked at {}", results(tool)),
        "more_tools" => "Read how a tool works".into(),
        "workflows" => {
            let named = |did: &str, plain: &str| match quoted(&tool.result) {
                Some(title) => format!("{did} {title}"),
                None => plain.to_owned(),
            };
            match arg(tool, "action") {
                "tabs" => "Looked at your tabs".into(),
                "open" => named("Opened", "Opened a workflow"),
                "new" => named("Started", "Started a new workflow"),
                "copy" => named("Made", "Made a copy"),
                "go_to" => named("Went to", "Stayed in this tab"),
                "compare" => "Compared workflows".into(),
                "save" => "Saved the workflow".into(),
                "export" => "Exported the workflow".into(),
                _ => "Looked at your workflows".into(),
            }
        }
        "memory" if frees(tool) => match tool.result.starts_with("Freed") {
            true => "Freed memory".into(),
            false => "There was nothing to free".into(),
        },
        "memory" => "Looked at the memory".into(),
        "list_outputs" => match arg(tool, "query") {
            "" => "Looked at your results".into(),
            words => format!("Looked for “{}” in your results", short(words)),
        },
        "mark_outputs" => {
            let marked = tool.arguments["paths"].as_array().map_or(0, Vec::len);
            format!("Marked {}", count(marked, "result"))
        }
        "list_plugins" => "Looked at the plugins".into(),
        "list_variables" => "Looked at the variables".into(),
        "view_workflow" => "Looked at the workflow".into(),
        "list_assets" => match (arg(tool, "name"), arg(tool, "query")) {
            ("", "") => "Looked at your assets".into(),
            ("", words) => format!("Looked for “{}” in your assets", short(words)),
            (name, _) => format!("Looked at @{}", short(name.trim_start_matches('@'))),
        },
        "edit_asset" => asset(tool).to_owned(),
        other => display::words(other),
    }
}

fn failed(tool: &ToolUse, names: &dyn Titles) -> String {
    match tool.name.as_str() {
        "edit_graph" | "edit_more" if undoes(tool) => "Could not take the edit back".into(),
        "edit_graph" | "edit_more" => {
            let ops = ops(tool);
            // All or nothing: the one step of an edit, or the one the answer is about, says it best.
            let named = |o: &&Value| {
                let to = o["to"].as_str().or(o["id"].as_str());
                to.is_some_and(|to| tool.result.contains(to.split(':').next().unwrap_or(to)))
            };
            let one = match ops.as_slice() {
                [one] => Some(one),
                all => all.iter().find(|o| o["op"] == "connect" && named(o)),
            };
            match one {
                Some(op) => format!("Could not {}", lower(&step(op, names, false))),
                None => "Could not change the workflow".into(),
            }
        }
        "search_nodes" => "Could not look for nodes".into(),
        "describe_node" => match arg(tool, "type") {
            "" => "Found no such node".into(),
            ty if ty.starts_with(SUBGRAPH) => "Found no such subgraph".into(),
            ty => format!("Found no node named {ty}"),
        },
        "get_graph" => "Could not read the workflow".into(),
        "validate_graph" => "Could not check it".into(),
        "set_selection" => "Could not select the nodes".into(),
        "list_models" => "Could not look at your models".into(),
        "import_model" if starts(tool) => "Could not add the model file".into(),
        "import_model" => "Could not look at the model file".into(),
        "download_models" => "The model was not downloaded".into(),
        "prepare_workflow" => "Could not look at what the workflow needs".into(),
        "run" => "The run did not finish".into(),
        "open_template" => "Found no such template".into(),
        "tidy_workflow" => "Could not tidy the workflow".into(),
        "view_workflow" => "Could not look at the workflow".into(),
        "list_assets" => "Could not look at your assets".into(),
        "edit_asset" => "Could not change the asset".into(),
        "edit_frames" => "Could not change the frames".into(),
        "queue" => match arg(tool, "action") {
            // A wait for runs of which none ended well, and a retry, are about the runs.
            "wait" => "The runs did not finish",
            "log" => "Could not read the log",
            "retry" => "Could not run it again",
            "first" => "Could not put the runs first",
            "cancel" => "Could not stop the runs",
            "pause" | "resume" => "Could not change the queue",
            _ => "Could not look at the runs",
        }
        .into(),
        "view_result" => format!("Could not look at {}", results(tool)),
        "more_tools" => "Found no such tool".into(),
        "workflows" => match arg(tool, "action") {
            "open" => "Could not open the workflow",
            "new" => "Could not start a new workflow",
            "copy" => "Could not copy the workflow",
            "go_to" => "Found no such tab",
            "compare" => "Could not compare the workflows",
            "save" => "Could not save the workflow",
            "export" => "Could not export the workflow",
            _ => "Could not look at your workflows",
        }
        .into(),
        "memory" if frees(tool) => "Could not free memory".into(),
        "memory" => "Could not look at the memory".into(),
        "list_outputs" => "Could not look at your results".into(),
        "mark_outputs" => "Could not mark the results".into(),
        "list_plugins" => "Could not look at the plugins".into(),
        "list_variables" => "Could not look at the variables".into(),
        other => format!("{} did not work", display::words(other)),
    }
}

/// The type of a call of a subgraph starts with this.
const SUBGRAPH: &str = "@sub/";

/// Takes an earlier edit back.
fn undoes(tool: &ToolUse) -> bool {
    !arg(tool, "undo").is_empty()
}

/// Says what an edit would do.
fn previews(tool: &ToolUse) -> bool {
    tool.arguments["preview"] == true
}

/// Brings the file in, not only looks at it.
fn starts(tool: &ToolUse) -> bool {
    tool.arguments["start"] == true
}

/// Takes loaded models or kept results out of memory.
fn frees(tool: &ToolUse) -> bool {
    tool.arguments["free"]
        .as_array()
        .is_some_and(|f| !f.is_empty())
}

/// "a result", "5 results".
fn results(tool: &ToolUse) -> String {
    match tool.arguments["of"].as_array().map_or(1, Vec::len) {
        0 | 1 => "a result".into(),
        n => format!("{n} results"),
    }
}

/// Runs to see whether it works: nothing is sent or saved.
fn tests(tool: &ToolUse) -> bool {
    tool.arguments["test"] == true
        || tool.arguments["targets"]
            .as_array()
            .is_some_and(|t| !t.is_empty())
}

fn ops(tool: &ToolUse) -> Vec<Value> {
    tool.arguments["ops"]
        .as_array()
        .cloned()
        .unwrap_or_default()
}

/// "Added 3 nodes", "Set Steps to 28", "Added 2 nodes, removed 1".
fn edited(ops: &[Value], names: &dyn Titles) -> String {
    let of = |name: &str| ops.iter().filter(|o| o["op"] == name).collect::<Vec<_>>();
    let (added, set) = (of("add_node"), of("set_input"));
    let removed: usize = of("remove_nodes")
        .iter()
        .map(|o| o["ids"].as_array().map_or(1, Vec::len))
        .sum();
    let mut said = Vec::new();
    match added.as_slice() {
        [] => {}
        [one] => said.push(step(one, names, true)),
        all => said.push(format!("Added {}", count(all.len(), "node"))),
    }
    match (removed, of("remove_nodes").as_slice()) {
        (0, _) => {}
        (1, [one, ..]) => said.push(step(one, names, true)),
        (n, _) => said.push(format!("Removed {}", count(n, "node"))),
    }
    for op in of("replace_node") {
        said.push(step(op, names, true));
    }
    match set.as_slice() {
        [] => {}
        [one] => said.push(step(one, names, true)),
        all => said.push(format!("Changed {}", count(all.len(), "setting"))),
    }
    // Links come with new nodes; by themselves they are the news.
    if added.is_empty() && said.len() < 2 {
        match (of("connect").as_slice(), of("disconnect").as_slice()) {
            ([], []) => {}
            ([one], []) | ([], [one]) => said.push(step(one, names, true)),
            (a, b) => said.push(format!("Changed {}", count(a.len() + b.len(), "link"))),
        }
    }
    if said.is_empty() {
        for op in ops.iter().take(1) {
            said.push(step(op, names, true));
        }
    }
    said.truncate(2);
    let mut said = said.into_iter();
    let Some(first) = said.next() else {
        return "Changed the workflow".into();
    };
    said.fold(first, |all, next| format!("{all}, {}", lower(&next)))
}

/// One step of an edit, done ("Connected Sampler to VAE Decode") or to do ("Connect Sampler to VAE Decode").
fn step(op: &Value, names: &dyn Titles, past: bool) -> String {
    let say = |did: &str, does: &str| {
        if past {
            did.to_owned()
        } else {
            does.to_owned()
        }
    };
    let text = |name: &str| op[name].as_str().unwrap_or_default();
    let node = |of: &str| title(of.split(':').next().unwrap_or(of), names);
    let ids = || {
        let ids = op["ids"].as_array().map_or(&[][..], Vec::as_slice);
        match ids {
            [one] => title(one.as_str().unwrap_or_default(), names),
            all => count(all.len(), "node"),
        }
    };
    match text("op") {
        "add_node" => {
            let name = match text("title") {
                "" => names.kind(text("type")),
                title => title.to_owned(),
            };
            format!("{} {name}", say("Added", "Add"))
        }
        "remove_nodes" => format!("{} {}", say("Removed", "Remove"), ids()),
        "replace_node" => format!(
            "{} {} with {}",
            say("Replaced", "Replace"),
            title(text("id"), names),
            names.kind(text("type"))
        ),
        "connect" => format!(
            "{} {} to {}",
            say("Connected", "Connect"),
            node(text("from")),
            node(text("to"))
        ),
        "disconnect" => format!("{} {}", say("Disconnected", "Disconnect"), node(text("to"))),
        "set_input" => format!(
            "{} {} to {}",
            say("Set", "Set"),
            input(text("to"), names),
            value(&op["value"])
        ),
        "reset_input" => format!("{} {}", say("Reset", "Reset"), input(text("to"), names)),
        "set_node_mode" => match text("mode") {
            "active" => format!("{} {} on", say("Turned", "Turn"), ids()),
            "bypass" => format!("{} {}", say("Bypassed", "Bypass"), ids()),
            _ => format!("{} {} off", say("Turned", "Turn"), ids()),
        },
        "set_node_title" => format!(
            "{} {} to {}",
            say("Renamed", "Rename"),
            title(text("id"), names),
            text("title")
        ),
        "collapse_to_subgraph" => format!(
            "{} {}",
            say("Made the subgraph", "Make the subgraph"),
            match text("title") {
                "" => "Subgraph",
                title => title,
            }
        ),
        "expand_subgraph_call" => {
            format!("{} {} apart", say("Took", "Take"), title(text("id"), names))
        }
        "copy_subgraph" => format!(
            "{} {} a subgraph of its own",
            say("Gave", "Give"),
            title(text("id"), names)
        ),
        "change_sockets" => say(
            "Changed the sockets of a subgraph",
            "Change the sockets of a subgraph",
        ),
        "add_note" => say("Added a note", "Add a note"),
        "update_note" => say("Changed a note", "Change a note"),
        "remove_notes" => say("Removed a note", "Remove a note"),
        other => display::words(other),
    }
}

/// The title of a node; one that is gone goes by its id, in words.
fn title(id: &str, names: &dyn Titles) -> String {
    names
        .node(id)
        .unwrap_or_else(|| display::words(id.strip_prefix("n_").unwrap_or(id)))
}

/// "sampler:steps" as "Steps".
fn input(to: &str, names: &dyn Titles) -> String {
    match to.split_once(':') {
        Some((node, port)) => names.port(node, port),
        None => display::port(to, None),
    }
}

/// A value as a person writes it.
pub fn value(v: &Value) -> String {
    match v {
        Value::String(s) if model_file(s) => file_name(s),
        Value::String(s) if s.contains(' ') || s.is_empty() => format!("“{}”", short(s)),
        Value::String(s) => short(s),
        Value::Number(n) => match n.as_f64() {
            // Four places are more than any setting has.
            Some(f) if n.is_f64() => {
                let f = format!("{f:.4}");
                f.trim_end_matches('0').trim_end_matches('.').to_owned()
            }
            _ => n.to_string(),
        },
        Value::Bool(true) => "on".into(),
        Value::Bool(false) => "off".into(),
        Value::Null => "nothing".into(),
        // A model file: its name.
        Value::Object(o) => match o.get("name").and_then(Value::as_str) {
            Some(name) => file_name(name),
            None => "new values".into(),
        },
        Value::Array(_) => "new values".into(),
    }
}

/// The files of models tell themselves apart at the end of their names: such a name is never cut, the line wraps.
fn file_name(path: &str) -> String {
    path.rsplit(['/', '\\']).next().unwrap_or(path).to_owned()
}

fn model_file(text: &str) -> bool {
    const ENDS: [&str; 6] = [".safetensors", ".gguf", ".ckpt", ".pth", ".pt", ".onnx"];
    let text = text.to_ascii_lowercase();
    ENDS.iter().any(|end| text.ends_with(end))
}

/// A text in one line, cut after a whole word when it is long.
pub(super) fn short(text: &str) -> String {
    let line = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if line.chars().count() <= VALUE {
        return line;
    }
    let cut: String = line.chars().take(VALUE).collect();
    let whole = cut
        .rsplit_once(' ')
        .map_or(cut.as_str(), |(words, _)| words);
    format!("{}…", whole.trim_end_matches([',', '.', ';']))
}

fn lower(text: &str) -> String {
    let mut chars = text.chars();
    match chars.next() {
        Some(first) => first.to_lowercase().chain(chars).collect(),
        None => String::new(),
    }
}

/// A setting in the middle of a sentence: "steps", but "CFG".
fn in_text(label: &str) -> String {
    match label.chars().nth(1).is_some_and(char::is_uppercase) {
        true => label.to_owned(),
        false => lower(label),
    }
}

pub fn count(n: usize, what: &str) -> String {
    match n {
        1 => format!("1 {what}"),
        n => format!("{n} {what}s"),
    }
}

/// A check answers with one line for each problem.
/// How many errors a check found: its first line counts them. A chat of v0.1.5 has a line for each.
fn problems(result: &str) -> usize {
    let first = result.lines().next().unwrap_or_default();
    if matches!(first, "No problems.") || first.starts_with("None of ") {
        return 0;
    }
    let (many, rest) = first.split_once(' ').unwrap_or_default();
    match many.parse() {
        Ok(many) if rest.starts_with("problem") && rest.ends_with(':') => many,
        _ => result.trim().lines().count(),
    }
}

/// What stands between the first two quote marks.
fn quoted(text: &str) -> Option<&str> {
    let (_, rest) = text.split_once('"')?;
    rest.split_once('"').map(|(inside, _)| inside)
}

/// The tab's new name in a tidy's answer.
const RENAMED: &str = "Renamed the tab to ";

/// The title of a frame in a line of a tidy's answer, and what became of it: `Frame f_save "Save" removed: it held nothing.`
fn frame_said(line: &str) -> Option<(&str, &str)> {
    let (_, rest) = line.strip_prefix("Frame ")?.split_once(" \"")?;
    let (title, what) = rest.split_once("\" ")?;
    Some((title, what.trim_end_matches('.')))
}

/// "Tidied the workflow: 23 nodes in 3 stages", "Renamed the tab to “Poster”", or both in one line.
fn tidied(tool: &ToolUse) -> String {
    let mut lines = tool.result.lines().map(|l| l.trim().trim_end_matches('.'));
    let first = lines.next().unwrap_or_default();
    let tab = lines
        .chain(std::iter::once(first))
        .find_map(|l| l.strip_prefix(RENAMED))
        .map(|name| format!("“{}”", name.trim_matches('"')));
    match tab {
        Some(tab) if first.starts_with(RENAMED) => format!("{RENAMED}{tab}"),
        Some(tab) => format!("{first}, {}{tab}", lower(RENAMED)),
        None if first.is_empty() => "Tidied the workflow".into(),
        // Its frames alone were asked about.
        None => match frame_said(first) {
            Some((title, what)) => {
                let what = what.split([':', '(']).next().unwrap_or_default().trim();
                format!("Frame “{title}” {what}")
            }
            None => first.to_owned(),
        },
    }
}

/// A tidy's rows: each stage with the titles of its nodes, top to bottom (as laid out once it is done, as asked
/// before), the moves and the tab's name.
fn tidy_rows(tool: &ToolUse, names: &dyn Titles) -> Vec<(String, String)> {
    let titles = |ids: &mut dyn Iterator<Item = &str>| {
        ids.filter(|id| !id.is_empty())
            .map(|id| title(id.trim(), names))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let mut rows = Vec::new();
    let laid: Vec<&str> = match tool.state {
        ToolState::Done => tool
            .result
            .lines()
            .filter_map(|l| l.strip_prefix("- "))
            .collect(),
        _ => Vec::new(),
    };
    for stage in &laid {
        let (name, ids) = stage.split_once(": ").unwrap_or((stage, ""));
        rows.push((name.to_owned(), titles(&mut ids.split(", "))));
    }
    let asked = tool.arguments["stages"]
        .as_array()
        .map_or(&[][..], Vec::as_slice);
    for (i, stage) in asked.iter().enumerate().filter(|_| laid.is_empty()) {
        let name = match stage["name"].as_str().unwrap_or_default() {
            "" => format!("Stage {}", i + 1),
            name => name.to_owned(),
        };
        let ids = stage["nodes"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str);
        rows.push((name, titles(&mut ids.into_iter())));
    }
    for m in tool.arguments["moves"].as_array().into_iter().flatten() {
        let ids = m["ids"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str);
        let point = |v: &Value| {
            let n = |i: usize| {
                v[i].as_f64()
                    .map_or(String::new(), |f| value(&serde_json::json!(f)))
            };
            format!("{}, {}", n(0), n(1))
        };
        let how = match (m.get("to"), m.get("by")) {
            (Some(to), _) => format!("to {}", point(to)),
            (_, Some(by)) => format!("by {}", point(by)),
            _ => String::new(),
        };
        rows.push((
            "Moved".into(),
            format!("{} {how}", titles(&mut ids.into_iter()))
                .trim()
                .to_owned(),
        ));
    }
    for line in tool
        .result
        .lines()
        .filter(|_| tool.state == ToolState::Done)
    {
        if let Some(ids) = line.strip_prefix("Locked, left where they were: ") {
            rows.push((
                "Locked".into(),
                titles(&mut ids.trim_end_matches('.').split(", ")),
            ));
        }
        if let Some((title, what)) = frame_said(line) {
            rows.push((format!("Frame “{title}”"), what.to_owned()));
        }
    }
    if let Some(name) = tool.arguments["name"].as_str() {
        rows.push(("Tab".into(), name.to_owned()));
    }
    rows
}

/// "Worked in 3 steps, 1 did not work": what a fold holds, and that something in it failed.
pub fn worked(parts: &[Part]) -> String {
    let tools = || {
        parts.iter().filter_map(|p| match p {
            Part::Tool(t) => Some(t),
            _ => None,
        })
    };
    let steps = count(tools().count(), "step");
    let failed = |t: &&ToolUse| t.state == ToolState::Failed && !declined(t);
    match tools().filter(failed).count() {
        0 => format!("Worked in {steps}"),
        n => format!("Worked in {steps}, {n} did not work"),
    }
}

/// "Made 2 pictures in 8 s", from the files a run names.
fn ran(tool: &ToolUse) -> String {
    if went_on(tool) {
        return match tool.jobs.len() {
            0 | 1 => "Started the workflow".into(),
            n => format!("Started {n} runs"),
        };
    }
    // A preview shows what a file next to it holds: it counts only when the run saved nothing.
    let (previews, saved): (Vec<&str>, Vec<&str>) = made(tool).partition(|l| is_preview(l));
    let files = if saved.is_empty() { previews } else { saved };
    let what = match files.len() {
        0 => {
            let did = if tests(tool) { "Tested" } else { "Ran" };
            return format!("{did} the workflow in {}", seconds(tool.seconds));
        }
        n if files.iter().all(|f| is_picture(f)) => count(n, "picture"),
        n => count(n, "file"),
    };
    format!("Made {what} in {}", seconds(tool.seconds))
}

/// The lines of a run's answer that name a file it made.
fn made(tool: &ToolUse) -> impl Iterator<Item = &str> {
    tool.result.lines().filter(|l| l.contains(" made \""))
}

/// The line of a file that goes away with the session (`(preview)` after its name and size).
fn is_preview(line: &str) -> bool {
    line.contains(graft_assistant::PREVIEW_MARK)
}

fn is_picture(line: &str) -> bool {
    let name = quoted(line).unwrap_or_default().to_lowercase();
    [".png", ".jpg", ".jpeg", ".webp"]
        .iter()
        .any(|e| name.ends_with(e))
}

/// It began runs, or is about to: its card shows them.
pub fn is_run(tool: &ToolUse) -> bool {
    tool.name == "run" || tool.name == "queue" && !tool.jobs.is_empty()
}

/// Its runs went on without it: nobody waits for them, or the user wrote something before they were done.
pub fn went_on(tool: &ToolUse) -> bool {
    is_run(tool) && tool.result.starts_with(graft_assistant::GOES_ON)
}

/// The values of a run by the input they go to, as `sets` of `run` has them.
pub type Given = std::collections::BTreeMap<String, Value>;

/// The values one run was given in place of those of the workflow: "Steps 20, CFG 3.5". `port` names an input of a node.
pub fn given<'a>(
    values: impl IntoIterator<Item = (&'a String, &'a Value)>,
    port: impl Fn(&str, &str) -> String,
) -> String {
    let named = values.into_iter().map(|(to, v)| {
        let (path, input) = to.rsplit_once(':').unwrap_or(("", to));
        let node = path.rsplit('/').next().unwrap_or(path);
        (node, port(node, input), value(v))
    });
    let named: Vec<(&str, String, String)> = named.collect();
    let said = named.iter().map(|(node, label, v)| {
        // Two nodes may have an input of the same name.
        match named.iter().filter(|(_, other, _)| other == label).count() {
            1 => format!("{label} {v}"),
            _ => format!("{} {label} {v}", display::words(node)),
        }
    });
    said.collect::<Vec<_>>().join(", ")
}

/// The values of each run, when the call says them.
pub fn sets_of(tool: &ToolUse) -> Option<Vec<Given>> {
    let sets = tool.arguments["sets"].as_array()?;
    let sets = sets.iter().filter_map(Value::as_object);
    let sets: Vec<Given> = sets
        .map(|s| s.iter().map(|(to, v)| (to.clone(), v.clone())).collect())
        .collect();
    (sets.len() == tool.jobs.len()).then_some(sets)
}

/// What tells run `ix` from the others of its card. What all of them were given alike says nothing there.
pub fn apart(sets: &[Given], ix: usize, names: &dyn Titles) -> Option<String> {
    let set = sets.get(ix)?;
    let same = |to: &String, v: &Value| sets.len() > 1 && sets.iter().all(|s| s.get(to) == Some(v));
    let own = set.iter().filter(|(to, v)| !same(to, v));
    Some(given(own, |node, port| names.port(node, port)))
}

/// The run made a picture among other things.
pub fn made_pictures(tool: &ToolUse) -> bool {
    made(tool).any(is_picture)
}

/// "4 s", "1 min 20 s".
pub fn seconds(s: f64) -> String {
    let s = s.round().max(1.0) as u64;
    match (s / 60, s % 60) {
        (0, s) => format!("{s} s"),
        (m, 0) => format!("{m} min"),
        (m, s) => format!("{m} min {s} s"),
    }
}

/// The rows behind a line: what was sent, in words, then what came back.
pub fn sent(tool: &ToolUse, names: &dyn Titles) -> Vec<(String, String)> {
    if !tool.title.is_empty() {
        return own_sent(tool);
    }
    if matches!(tool.name.as_str(), "edit_graph" | "edit_more") && !undoes(tool) {
        return ops(tool)
            .iter()
            .flat_map(|op| step_rows(op, names))
            .collect();
    }
    if matches!(tool.name.as_str(), "tidy_workflow" | "edit_frames") {
        return tidy_rows(tool, names);
    }
    let Some(args) = tool.arguments.as_object() else {
        return Vec::new();
    };
    let shown = args.iter().map(|(name, v)| {
        let v = match (tool.name.as_str(), v) {
            ("describe_node", Value::String(ty)) => names.kind(ty),
            // What each run got, in order.
            ("run", Value::Array(sets)) if name == "sets" => {
                let sets = sets.iter().filter_map(Value::as_object);
                sets.map(|s| given(s, |node, port| names.port(node, port)))
                    .collect::<Vec<_>>()
                    .join("; ")
            }
            (_, Value::Array(ids)) => {
                let ids = ids.iter().filter_map(Value::as_str);
                ids.map(|id| title(id, names))
                    .collect::<Vec<_>>()
                    .join(", ")
            }
            (_, Value::String(s)) => s.clone(),
            (_, v) => value(v),
        };
        (display::words(name), v)
    });
    shown.collect()
}

fn step_rows(op: &Value, names: &dyn Titles) -> Vec<(String, String)> {
    let whole = step(op, names, true);
    let (verb, rest) = whole.split_once(' ').unwrap_or((&whole, ""));
    let mut rows = vec![(verb.to_owned(), rest.to_owned())];
    if op["op"] == "set_input" {
        // The details have room for all of a text.
        if let (Some(to), Some(text)) = (op["to"].as_str(), op["value"].as_str()) {
            rows[0].1 = format!("{} to “{text}”", input(to, names));
        }
    }
    for (name, v) in op["inputs"].as_object().into_iter().flatten() {
        let label = display::port(name, None);
        rows.push((
            String::new(),
            match v["from"].as_str() {
                Some(from) => {
                    format!(
                        "{label} from {}",
                        title(from.split(':').next().unwrap_or(from), names)
                    )
                }
                None => format!("{label} {}", value(&v["value"])),
            },
        ));
    }
    rows
}

/// What a turn changed, from the workflow before and after it: "3 nodes added, steps 20 to 28". Empty: nothing that
/// can be seen.
pub fn changed(before: &GraphDoc, after: &GraphDoc, names: &dyn Titles) -> String {
    let empty = Default::default();
    let old = before.scope_nodes(&Scope::Root).unwrap_or(&empty);
    let new = after.scope_nodes(&Scope::Root).unwrap_or(&empty);
    let added = new.keys().filter(|id| !old.contains_key(*id)).count();
    let removed = old.keys().filter(|id| !new.contains_key(*id)).count();
    let (mut values, mut links) = (Vec::new(), 0);
    for (id, node) in new {
        let Some(was) = old.get(id) else { continue };
        let ports = node
            .inputs
            .keys()
            .chain(was.inputs.keys().filter(|p| !node.inputs.contains_key(*p)));
        for port in ports {
            let (a, b) = (was.inputs.get(port), node.inputs.get(port));
            if a == b {
                continue;
            }
            let link = |i: Option<&Input>| matches!(i, Some(Input::Link { .. }));
            if link(a) || link(b) {
                links += 1;
                continue;
            }
            let label = in_text(&names.port(id.as_str(), port.as_str()));
            values.push(match (a, b) {
                (Some(Input::Const { value: a }), Some(Input::Const { value: b }))
                    if plain(a) && plain(b) =>
                {
                    format!("{label} {} to {}", value(a), value(b))
                }
                (_, Some(Input::Const { value: b })) if plain(b) => {
                    format!("{label} set to {}", value(b))
                }
                _ => format!("{label} changed"),
            });
        }
    }
    let mut said = Vec::new();
    if added > 0 {
        said.push(format!("{} added", count(added, "node")));
    }
    if removed > 0 {
        said.push(format!("{} removed", count(removed, "node")));
    }
    let more = values.len().saturating_sub(2);
    said.extend(values.into_iter().take(2));
    if more > 0 {
        said.push(format!("{} more", count(more, "setting")));
    }
    if links > 0 && added == 0 && removed == 0 {
        said.push(format!("{} changed", count(links, "link")));
    }
    said.join(", ")
}

/// Short enough for both sides of "20 to 28".
fn plain(v: &Value) -> bool {
    match v {
        Value::Number(_) | Value::Bool(_) => true,
        Value::String(s) => !s.contains(' ') && s.chars().count() <= VALUE,
        _ => false,
    }
}

/// The same from the edits themselves, for a chat of an earlier session.
pub fn changed_by<'a>(tools: impl Iterator<Item = &'a ToolUse>, names: &dyn Titles) -> String {
    let all: Vec<Value> = tools
        .filter(|t| changes_nodes(t) && t.state == ToolState::Done)
        .flat_map(ops)
        .collect();
    match all.is_empty() {
        true => String::new(),
        false => lower(&edited(&all, names)),
    }
}

/// "Made @harbour (1 picture)": what the answer says before the number of its Undo.
fn asset(tool: &ToolUse) -> &str {
    let all = tool.result.lines().next().unwrap_or_default();
    all.split(". ").next().unwrap_or(all).trim_end_matches('.')
}

fn changes_nodes(tool: &ToolUse) -> bool {
    matches!(tool.name.as_str(), "edit_graph" | "edit_more") && !previews(tool)
}

/// What a turn did, for the line with its Undo. `workflow`: what it changed there, empty when nothing can be said of it.
pub fn did<'a>(changes: u32, workflow: &str, tools: impl Iterator<Item = &'a ToolUse>) -> String {
    let done: Vec<&ToolUse> = tools.filter(|t| !t.assets.is_empty()).collect();
    let assets: Vec<String> = done.iter().map(|t| lower(asset(t))).collect();
    let assets = match assets.as_slice() {
        [one] => one.clone(),
        [first, .., last] if assets.len() > 3 => format!("{first}, …, {last}"),
        all => all.join(", "),
    };
    match (changes as usize > done.len(), workflow, assets.as_str()) {
        (false, _, some) if !some.is_empty() => format!("Changed your assets: {some}"),
        (_, "", "") => "Changed the workflow".into(),
        (_, "", some) => format!("Changed the workflow, {some}"),
        (_, what, "") => format!("Changed the workflow: {what}"),
        (_, what, some) => format!("Changed the workflow: {what}, {some}"),
    }
}

/// The nodes a turn added or changed and left there, by id, for Show. A group leaves the node that calls it.
pub fn nodes_of<'a>(tools: impl Iterator<Item = &'a ToolUse>) -> Vec<String> {
    let mut ids: Vec<String> = Vec::new();
    for op in tools
        .filter(|t| changes_nodes(t) && t.state == ToolState::Done)
        .flat_map(ops)
    {
        let what = op["op"].as_str().unwrap_or_default();
        // Their ids are of frames, notes, turns of a link and subgraphs.
        let others = ["_frame", "_note", "_reroute", "_subgraph", "_interface"];
        let of_others = others
            .iter()
            .any(|o| what.trim_end_matches('s').ends_with(o));
        let leaves_a_call = ["collapse_to_subgraph", "copy_subgraph"].contains(&what);
        if what == "change_sockets" || (of_others && !leaves_a_call) {
            continue;
        }
        let one = op["to"].as_str().or(op["id"].as_str());
        let one = one.map(|of| of.split(':').next().unwrap_or(of));
        let many = op["ids"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str);
        if ["remove_nodes", "dissolve_nodes", "collapse_to_subgraph"].contains(&what) {
            let gone: Vec<&str> = many.collect();
            ids.retain(|id| !gone.contains(&id.as_str()));
            ids.extend(op["call"].as_str().map(ToOwned::to_owned));
            continue;
        }
        if what == "expand_subgraph_call" {
            ids.retain(|id| Some(id.as_str()) != one);
            let inside = op["ids"].as_object().into_iter().flat_map(|o| o.values());
            ids.extend(inside.filter_map(Value::as_str).map(ToOwned::to_owned));
            continue;
        }
        for id in one.into_iter().chain(many) {
            if !ids.iter().any(|i| i == id) {
                ids.push(id.to_owned());
            }
        }
    }
    ids
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The titles of the SDXL template, as far as the tests name them.
    struct Sdxl;

    impl Titles for Sdxl {
        fn node(&self, id: &str) -> Option<String> {
            let title = match id {
                "n_base" => "Sampler",
                "n_decode" => "VAE Decode",
                "n_pos" => "Prompt",
                _ => return None,
            };
            Some(title.into())
        }
        fn kind(&self, ty: &str) -> String {
            match ty {
                "ImageScale" => "Scale Image".into(),
                other => display::words(other),
            }
        }
        fn port(&self, _: &str, port: &str) -> String {
            display::port(port, None)
        }
    }

    fn tool(name: &str, arguments: Value, state: ToolState, result: &str) -> ToolUse {
        ToolUse {
            name: name.into(),
            arguments,
            state,
            result: result.into(),
            seconds: 8.2,
            ..ToolUse::default()
        }
    }

    /// What is gone and what is no node is not shown; a group is, by the node that calls it.
    #[test]
    fn show_goes_to_the_nodes_a_turn_left() {
        let nodes = |ops: Value| {
            let edit = |name| tool(name, json!({"ops": ops}), ToolState::Done, "");
            let all = ["edit_graph", "edit_more"].map(|name| nodes_of([edit(name)].iter()));
            assert_eq!(all[0], all[1]);
            all[0].clone()
        };
        let add = |id: &str| json!({"op": "add_node", "id": id, "type": "String"});
        assert_eq!(nodes(json!([add("a"), add("b")])), ["a", "b"]);
        let group = json!({"op": "collapse_to_subgraph", "ids": ["a", "b"], "call": "both"});
        let copy = json!({"op": "copy_subgraph", "id": "both"});
        let frame = json!({"op": "add_frame", "id": "f_one", "frame": {}});
        assert_eq!(
            nodes(json!([add("a"), add("c"), group, copy, frame])),
            ["c", "both"]
        );
        let back = json!({"op": "expand_subgraph_call", "id": "both", "ids": {"x": "a"}});
        assert_eq!(nodes(json!([group, back])), ["a"]);
        let gone = json!({"op": "remove_nodes", "ids": ["a"]});
        assert!(nodes(json!([add("a"), gone, frame])).is_empty());
    }

    fn edit(ops: Value, state: ToolState) -> String {
        line(
            &tool("edit_graph", json!({"ops": ops}), state, ""),
            &Sdxl,
            false,
        )
    }

    #[test]
    fn an_edit_says_what_it_did() {
        let add = |id: &str| json!({"op": "add_node", "id": id, "type": "ImageScale"});
        let set = json!({"op": "set_input", "to": "n_base:steps", "value": 28});
        let connect = json!({"op": "connect", "from": "n_base:latent", "to": "n_decode:latent"});
        let done = |ops| edit(ops, ToolState::Done);
        assert_eq!(
            edit(json!([set]), ToolState::Running),
            "Changing the workflow"
        );
        assert_eq!(done(json!([set])), "Set Steps to 28");
        assert_eq!(done(json!([add("a")])), "Added Scale Image");
        assert_eq!(
            done(json!([add("a"), add("b"), add("c"), connect])),
            "Added 3 nodes"
        );
        assert_eq!(done(json!([connect])), "Connected Sampler to VAE Decode");
        let remove = json!({"op": "remove_nodes", "ids": ["n_pos"]});
        assert_eq!(
            done(json!([add("a"), add("b"), remove])),
            "Added 2 nodes, removed Prompt"
        );
        let words = json!({"op": "set_input", "to": "n_pos:text", "value": "a red fox in the snow, soft morning light"});
        assert_eq!(
            done(json!([words])),
            "Set Text to “a red fox in the snow, soft…”"
        );
    }

    #[test]
    fn the_text_encoder_is_called_that_and_clip_vision_keeps_its_name() {
        let done = |ops| edit(ops, ToolState::Done);
        let reset = |to: &str| json!([{"op": "reset_input", "to": to}]);
        assert_eq!(done(reset("n_pos:clip")), "Reset Text encoder");
        assert_eq!(done(reset("n_pos:clip_vision")), "Reset CLIP Vision");
    }

    #[test]
    fn a_failure_names_the_step_and_says_when_it_goes_on() {
        let op = json!([{"op": "connect", "from": "n_base:latent", "to": "n_decode:samples"}]);
        let failed = tool(
            "edit_graph",
            json!({"ops": op}),
            ToolState::Failed,
            "no input samples",
        );
        assert_eq!(
            line(&failed, &Sdxl, true),
            "Could not connect Sampler to VAE Decode, trying again"
        );
        assert_eq!(
            line(&failed, &Sdxl, false),
            "Could not connect Sampler to VAE Decode"
        );
    }

    #[test]
    fn a_question_answered_with_not_now_is_no_failure() {
        let no = tool(
            "prepare_workflow",
            json!({}),
            ToolState::Failed,
            "denied: the user said not now",
        );
        assert!(declined(&no));
        assert_eq!(line(&no, &Sdxl, true), "Looked at what the workflow needs");
        let broke = tool("prepare_workflow", json!({}), ToolState::Failed, "no graph");
        assert!(!declined(&broke));
        assert_eq!(
            line(&broke, &Sdxl, true),
            "Could not look at what the workflow needs, trying again"
        );
    }

    #[test]
    fn the_other_tools() {
        let say = |name: &str, args: Value, result: &str| {
            line(&tool(name, args, ToolState::Done, result), &Sdxl, false)
        };
        assert_eq!(
            say("search_nodes", json!({"query": "upscale"}), ""),
            "Looked for “upscale”"
        );
        assert_eq!(
            say("describe_node", json!({"type": "ImageScale"}), ""),
            "Read about Scale Image"
        );
        assert_eq!(
            say("validate_graph", json!({}), "No problems."),
            "Checked it: no problems"
        );
        assert_eq!(
            say(
                "validate_graph",
                json!({}),
                "n_decode:latent is missing\nn_save:images is missing"
            ),
            "Checked it: 2 problems"
        );
        let grouped = "324 problems, 3 warnings:\n310 problems file.missing in sg_0: n_pic0:file";
        assert_eq!(
            say("validate_graph", json!({}), grouped),
            "Checked it: 324 problems"
        );
        let warns = "0 problems, 1 warning:\nwarning: n_a: old";
        assert_eq!(
            say("validate_graph", json!({}), warns),
            "Checked it: no problems"
        );
        assert_eq!(
            say(
                "describe_node",
                json!({"type": "@sub/sg_1"}),
                "@sub/sg_1 \"Face\"\ninputs:"
            ),
            "Read about Face"
        );
        let undo = json!({"undo": "e_abc"});
        assert_eq!(
            say("edit_graph", undo.clone(), "Took e_abc back."),
            "Took an edit back"
        );
        assert_eq!(
            say(
                "edit_graph",
                undo.clone(),
                "There is nothing left of e_abc to take back."
            ),
            "There was nothing to take back"
        );
        let undo = tool("edit_graph", undo, ToolState::Done, "");
        assert_eq!(
            sent(&undo, &Sdxl),
            [("Undo".to_owned(), "e_abc".to_owned())]
        );
        assert_eq!(
            say(
                "edit_graph",
                json!({"ops": [], "preview": true}),
                "Nothing is changed yet."
            ),
            "Tried a change, nothing is changed"
        );
        assert_eq!(
            say(
                "run",
                json!({"test": true}),
                "The run is done.\nHeld back: send"
            ),
            "Tested the workflow in 8 s"
        );
        let file = json!({"path": "/downloads/ink.safetensors"});
        assert_eq!(
            say("import_model", file.clone(), "lora, sdxl, 20 KB."),
            "Looked at ink.safetensors"
        );
        assert_eq!(
            say("import_model", file.clone(), "It is in Graft now: \"ink\""),
            "Added ink.safetensors"
        );
        let no = tool("import_model", file, ToolState::Failed, "denied: not now");
        assert_eq!(line(&no, &Sdxl, true), "The model file was not added");
        assert_eq!(
            say("set_selection", json!({"nodes": ["n_base"]}), ""),
            "Selected Sampler"
        );
        let made = "The run is done.\nSave Image made \"fox_00001.png\", 1024x1024";
        assert_eq!(say("run", json!({}), made), "Made 1 picture in 8 s");
        assert!(made_pictures(&tool(
            "run",
            json!({}),
            ToolState::Done,
            made
        )));
        let both = "The run is done.\nPreview Image made \"t1-1.png\", 1024x1024 (preview)\nSave Image made \"fox_00001.png\", 1024x1024";
        assert_eq!(
            say("run", json!({}), both),
            "Made 1 picture in 8 s",
            "one picture, shown and saved"
        );
        let shown = "The run is done.\nPreview Image made \"t1-1.png\", 1024x1024 (preview)\nPreview Image made \"t1-2.png\", 1024x1024 (preview)";
        assert_eq!(
            say("run", json!({}), shown),
            "Made 2 pictures in 8 s",
            "nothing saved: the previews count"
        );
        let text = "The run is done.\nPreview Text made \"text-1.txt\"";
        assert!(!made_pictures(&tool(
            "run",
            json!({}),
            ToolState::Done,
            text
        )));
        let fold = [
            Part::Tool(tool("get_graph", json!({}), ToolState::Done, "")),
            Part::Tool(tool(
                "edit_graph",
                json!({}),
                ToolState::Failed,
                "no such node",
            )),
            Part::Tool(tool("run", json!({}), ToolState::Failed, "denied: no")),
        ];
        assert_eq!(worked(&fold), "Worked in 3 steps, 1 did not work");
        assert_eq!(worked(&fold[..1]), "Worked in 1 step");
        assert_eq!(
            say(
                "open_template",
                json!({"name": "sdxl"}),
                "Opened in a new tab: \"SDXL Text to Image\""
            ),
            "Opened SDXL Text to Image"
        );
        let stopped = tool("run", json!({}), ToolState::Stopped, "");
        assert_eq!(
            line(&stopped, &Sdxl, false),
            "Running the workflow, stopped"
        );
    }

    fn step_of(name: &str, title: &str, arguments: Value, state: ToolState) -> ToolUse {
        ToolUse {
            title: title.into(),
            ..tool(name, arguments, state, "")
        }
    }

    #[test]
    fn a_step_of_another_programs_own_tool_is_named_and_opens_to_what_it_did() {
        let code = "const rows = await page.evaluate(() => document.title);";
        let args = json!({"code": code, "timeout_ms": 30000, "tags": ["a"]});
        let say = |state| {
            let t = step_of("own_tool", "node_repl · js", args.clone(), state);
            line(&t, &Sdxl, false)
        };
        assert_eq!(say(ToolState::Running), "Running node_repl · js");
        assert_eq!(say(ToolState::Done), "node_repl · js");
        assert_eq!(say(ToolState::Failed), "node_repl · js did not work");
        assert_eq!(say(ToolState::Stopped), "Running node_repl · js, stopped");
        let t = step_of("own_tool", "node_repl · js", args, ToolState::Done);
        let mut rows = sent(&t, &Sdxl);
        rows.sort();
        let row = |a: &str, b: &str| (a.to_owned(), b.to_owned());
        assert_eq!(
            rows,
            [
                row("Code", code),
                row("Tags", r#"["a"]"#),
                row("Timeout Ms", "30000")
            ]
        );
    }

    #[test]
    fn the_other_own_steps_show_what_they_worked_on() {
        let path = "/projects/a-long-project-name/src/canvas/view.rs";
        for (name, title, state, said) in [
            ("own_command", "ls -la", ToolState::Done, "Ran ls -la"),
            ("own_command", "ls", ToolState::Running, "Running ls"),
            (
                "own_command",
                "rm x",
                ToolState::Failed,
                "Could not run rm x",
            ),
            ("own_read", path, ToolState::Done, "Read …/canvas/view.rs"),
            (
                "own_change",
                "a.rs\nb.rs\nc.rs",
                ToolState::Done,
                "Changed a.rs and 2 more",
            ),
            (
                "own_web",
                "example.org",
                ToolState::Stopped,
                "Opening example.org, stopped",
            ),
            (
                "own_search",
                "gpui tabs",
                ToolState::Done,
                "Searched for “gpui tabs”",
            ),
            // A chat of v0.1.3.
            (
                "own_tool",
                "node_repl: js",
                ToolState::Done,
                "node_repl: js",
            ),
        ] {
            let t = step_of(name, title, Value::Null, state);
            assert_eq!(line(&t, &Sdxl, false), said);
        }
        let t = step_of("own_read", path, Value::Null, ToolState::Done);
        assert_eq!(sent(&t, &Sdxl), [("File".to_owned(), path.to_owned())]);
        let old = step_of("own_tool", "node_repl: js", Value::Null, ToolState::Done);
        assert_eq!(sent(&old, &Sdxl), []);
    }

    #[test]
    fn the_queue_results_and_what_is_seldom_used_have_lines_of_their_own() {
        let say = |name: &str, args: Value, state, result: &str| {
            line(&tool(name, args, state, result), &Sdxl, false)
        };
        use ToolState::{Done, Failed, Running, Stopped};
        let queue = |action: &str| json!({"action": action});
        for (name, args, state, result, said) in [
            ("queue", queue("list"), Running, "", "Looking at the runs"),
            (
                "queue",
                queue("wait"),
                Stopped,
                "",
                "Waiting for the runs, stopped",
            ),
            ("queue", queue("log"), Done, "", "Read the log"),
            (
                "queue",
                queue("retry"),
                Done,
                "No run was started",
                "There was nothing to run again",
            ),
            (
                "queue",
                queue("cancel"),
                Done,
                "Cancelled 2 runs: a, b.",
                "Stopped runs",
            ),
            (
                "queue",
                queue("cancel"),
                Failed,
                "denied: no",
                "Left your runs as they are",
            ),
            (
                "queue",
                queue("first"),
                Failed,
                "denied: no",
                "Left the order as it is",
            ),
            (
                "view_result",
                json!({"of": ["output:1"]}),
                Done,
                "",
                "Looked at a result",
            ),
            (
                "view_result",
                json!({"of": ["a", "b"]}),
                Running,
                "",
                "Looking at 2 results",
            ),
            (
                "view_result",
                json!({"of": ["a"]}),
                Failed,
                "denied: no",
                "Did not look at the results",
            ),
            (
                "more_tools",
                json!({"tool": "memory"}),
                Done,
                "",
                "Read how a tool works",
            ),
            (
                "workflows",
                queue("copy"),
                Done,
                "A copy in a tab: \"Fox copy\"",
                "Made Fox copy",
            ),
            (
                "workflows",
                queue("go_to"),
                Failed,
                "there is no tab",
                "Found no such tab",
            ),
            (
                "workflows",
                queue("save"),
                Done,
                "Saved: fox.graft.",
                "Saved the workflow",
            ),
            (
                "memory",
                json!({"free": ["all"]}),
                Done,
                "Freed 4 GB: fox.",
                "Freed memory",
            ),
            ("memory", json!({}), Done, "RAM", "Looked at the memory"),
            (
                "list_outputs",
                json!({"query": "fox"}),
                Done,
                "",
                "Looked for “fox” in your results",
            ),
            (
                "mark_outputs",
                json!({"paths": ["a", "b"]}),
                Done,
                "",
                "Marked 2 results",
            ),
            ("list_plugins", json!({}), Done, "", "Looked at the plugins"),
            (
                "list_variables",
                json!({}),
                Failed,
                "x",
                "Could not look at the variables",
            ),
            (
                "edit_more",
                json!({"ops": [{"op": "collapse_to_subgraph", "ids": ["n_base"], "title": "Draw"}]}),
                Done,
                "",
                "Made the subgraph Draw",
            ),
        ] {
            assert_eq!(
                say(name, args.clone(), state, result),
                said,
                "{name} {args}"
            );
        }
        // No tool falls back to its own name.
        for name in graft_assistant::agent::TOOLS
            .iter()
            .chain(&graft_assistant::agent::MORE)
        {
            for state in [Running, Done, Failed] {
                let said = say(name, json!({}), state, "");
                assert_ne!(said, display::words(name), "{name}");
                assert!(!said.contains("did not work"), "{name}: {said}");
            }
        }
    }

    #[test]
    fn a_card_of_several_runs_knows_the_values_of_each() {
        let sets = json!({"sets": [{"n_base:steps": 20}, {"n_base:steps": 30}]});
        let mut run = tool("run", sets, ToolState::Done, "");
        run.jobs = vec!["a".into(), "b".into()];
        let sets = sets_of(&run).expect("two");
        assert_eq!(apart(&sets, 1, &Sdxl).as_deref(), Some("Steps 30"));
        assert_eq!(apart(&sets, 2, &Sdxl), None);
        // What both got alike is not repeated under each picture; of a single run everything is said.
        let alike: Vec<Given> = (sets.iter().cloned())
            .map(|mut s| {
                s.insert("n_base:cfg".into(), json!(4));
                s
            })
            .collect();
        assert_eq!(apart(&alike, 1, &Sdxl).as_deref(), Some("Steps 30"));
        let single = apart(&alike[..1], 0, &Sdxl).expect("one");
        assert!(
            single.contains("Steps 20") && single.contains(" 4"),
            "{single}"
        );
        run.result = format!("{} by itself: 2 runs", graft_assistant::GOES_ON);
        assert_eq!(line(&run, &Sdxl, false), "Started 2 runs");
        let again = ToolUse {
            name: "queue".into(),
            arguments: json!({"action": "retry"}),
            ..run.clone()
        };
        assert!(is_run(&again) && went_on(&again));
        assert_eq!(line(&again, &Sdxl, false), "Started 2 runs again");
        // Two nodes with an input of the same name are told apart.
        let two = json!({"first:steps": 1, "sg/second:steps": 2});
        let said = given(two.as_object().unwrap(), |_, p| display::port(p, None));
        assert_eq!(said, "First Steps 1, Second Steps 2");
    }

    #[test]
    fn values_and_times_read_as_people_write_them() {
        assert_eq!(value(&json!(7.5)), "7.5");
        assert_eq!(value(&json!(1.0)), "1");
        assert_eq!(value(&json!(true)), "on");
        assert_eq!(
            value(&json!({"name": "loras/ink.safetensors", "kind": "lora"})),
            "ink.safetensors"
        );
        // The end of a long file name says which of a family it is.
        let long = "a_very_long_family_name_of_a_model_high_noise_v2_fp8.safetensors";
        assert_eq!(value(&json!({"name": format!("loras/{long}")})), long);
        assert_eq!(value(&json!(format!("checkpoints/{long}"))), long);
        assert_eq!(seconds(0.2), "1 s");
        assert_eq!(seconds(80.0), "1 min 20 s");
    }

    #[test]
    fn what_a_turn_changed() {
        let doc = |steps: i64, more: bool| {
            let mut nodes = json!({"n_base": {"type": "graft-core@1.0/Sampler", "inputs": {"steps": {"value": steps}}}});
            if more {
                nodes["big"] = json!({"type": "graft-core@1.0/ImageScale"});
            }
            let doc = json!({"format": "graft.graph", "version": 1, "id": "g", "nodes": nodes});
            serde_json::from_value::<GraphDoc>(doc).unwrap()
        };
        assert_eq!(
            changed(&doc(20, false), &doc(28, true), &Sdxl),
            "1 node added, steps 20 to 28"
        );
        assert_eq!(
            changed(&doc(20, true), &doc(20, false), &Sdxl),
            "1 node removed"
        );
        assert_eq!(changed(&doc(20, true), &doc(20, true), &Sdxl), "");
    }

    #[test]
    fn what_was_done_to_assets() {
        let mut made = tool(
            "edit_asset",
            json!({"do": "make"}),
            ToolState::Done,
            "Made @harbour (1 picture). Undo: a_1",
        );
        assert_eq!(line(&made, &Sdxl, false), "Made @harbour (1 picture)");
        let id = "0123456789abcdef0123456789abcdef";
        let touched = json!([{"id": id, "name": "harbour"}]);
        made.assets = serde_json::from_value(touched).unwrap();
        let all = || std::iter::once(&made);
        assert_eq!(
            did(1, "", all()),
            "Changed your assets: made @harbour (1 picture)"
        );
        assert_eq!(
            did(2, "steps 20 to 28", all()),
            "Changed the workflow: steps 20 to 28, made @harbour (1 picture)"
        );
        assert_eq!(did(1, "", std::iter::empty()), "Changed the workflow");
        let no = tool(
            "edit_asset",
            json!({"do": "delete"}),
            ToolState::Failed,
            "denied: the user said not now",
        );
        assert_eq!(line(&no, &Sdxl, true), "Left the asset as it is");
        let look = tool("list_assets", json!({"name": "@mira"}), ToolState::Done, "");
        assert_eq!(line(&look, &Sdxl, false), "Looked at @mira");
    }

    #[test]
    fn a_tidy_says_how_many_nodes_went_into_how_many_stages_and_the_tabs_name() {
        let args = json!({"stages": [{"name": "Models", "nodes": ["n_pos"]}, {"name": "Output", "nodes": ["n_decode"]}], "name": "Portrait"});
        let result = "Tidied the workflow: 2 nodes in 2 stages.\n- Models: n_pos\n- Output: n_decode\nRenamed the tab to \"Portrait\".";
        let t = tool("tidy_workflow", args.clone(), ToolState::Done, result);
        assert_eq!(
            line(&t, &Sdxl, false),
            "Tidied the workflow: 2 nodes in 2 stages, renamed the tab to “Portrait”"
        );
        let row = |a: &str, b: &str| (a.to_owned(), b.to_owned());
        assert_eq!(
            sent(&t, &Sdxl),
            [
                row("Models", "Prompt"),
                row("Output", "VAE Decode"),
                row("Tab", "Portrait")
            ]
        );
        let running = tool("tidy_workflow", args, ToolState::Running, "");
        assert_eq!(line(&running, &Sdxl, false), "Tidying the workflow");
        assert_eq!(sent(&running, &Sdxl)[0], row("Models", "Prompt"));
        let named = tool(
            "tidy_workflow",
            json!({"name": "Portrait"}),
            ToolState::Done,
            "Renamed the tab to \"Portrait\".",
        );
        assert_eq!(line(&named, &Sdxl, false), "Renamed the tab to “Portrait”");
        let failed = tool(
            "tidy_workflow",
            json!({}),
            ToolState::Failed,
            "there is no node x in root",
        );
        assert_eq!(line(&failed, &Sdxl, false), "Could not tidy the workflow");
        let moved = tool(
            "tidy_workflow",
            json!({"moves": [{"ids": ["n_base"], "by": [100, 0]}]}),
            ToolState::Done,
            "Moved 1 node.",
        );
        assert_eq!(line(&moved, &Sdxl, false), "Moved 1 node");
        assert_eq!(sent(&moved, &Sdxl), [row("Moved", "Sampler by 100, 0")]);
        let frames = tool(
            "tidy_workflow",
            json!({"frames": [{"do": "remove", "id": "f_save"}]}),
            ToolState::Done,
            "Frame f_save \"Save\" removed: it held nothing.\nFrame f_a \"Words\" changed (was \"Text\").\nNothing overlaps, no frame is empty.",
        );
        assert_eq!(line(&frames, &Sdxl, false), "Frame “Save” removed");
        assert_eq!(
            sent(&frames, &Sdxl),
            [
                row("Frame “Save”", "removed: it held nothing"),
                row("Frame “Words”", "changed (was \"Text\")")
            ]
        );
        let seen = tool(
            "view_workflow",
            json!({}),
            ToolState::Done,
            "Nothing overlaps.",
        );
        assert_eq!(line(&seen, &Sdxl, false), "Looked at the workflow");
    }
}
