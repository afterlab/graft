//! Twenty things a user asks for, with a start, the request and checks on the workflow that comes out: the yardstick for a
//! model (`examples/score.rs`) and, with the recorded solutions, a test of the whole loop without one.
//!
//! Five build something, six change it, four repair it, three only explain, two are in other languages than English.

use crate::{
    Assistant, Event, State,
    chats::{Draft, End, Part, ToolState},
    fake::Step,
};
use graft_core::{
    DocId, DocSource, EngineApi, GraphSource, LocalEngine,
    graph::{GraphDoc, Input, Node, Origin, Severity, Transaction, TurnEdits},
    templates,
    types::NodeTypeRef,
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::BTreeSet,
    path::Path,
    sync::Arc,
    time::{Duration, Instant},
};

macro_rules! files {
    ($($id:literal)*) => {
        &[$(($id, include_str!(concat!("../tasks/", $id, ".json")))),*]
    };
}

const FILES: &[(&str, &str)] = files!(
    "01-build-picture"
    "02-build-from-nothing"
    "03-build-upscale"
    "04-build-image-to-image"
    "05-build-resize"
    "06-change-steps"
    "07-change-size"
    "08-change-seed"
    "09-change-lora"
    "10-change-upscale"
    "11-change-prompt"
    "12-repair-link"
    "13-repair-type"
    "14-repair-error"
    "15-repair-model"
    "16-explain-workflow"
    "17-explain-setting"
    "18-explain-speed"
    "19-language-indonesian"
    "20-language-german"
);

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Task {
    #[serde(skip)]
    pub id: String,
    /// `build`, `change`, `repair`, `explain` or `language`.
    pub group: String,
    /// The workflow it starts with; none: an empty one.
    #[serde(default)]
    template: Option<String>,
    /// Edits that break it first.
    #[serde(default, rename = "break")]
    breaks: Vec<Value>,
    #[serde(default)]
    selected: Vec<String>,
    pub request: String,
    check: Check,
    /// One way to solve it, as recorded answers.
    pub solution: Vec<Step>,
}

/// What has to be true of the workflow at the end. A node type may be several, "SaveImage|CompressAndSave": any of them.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Check {
    /// It would run: no problem but a picture the user still has to choose.
    valid: bool,
    /// Nothing was changed.
    unchanged: bool,
    /// The work was done in this workflow, not in a new one.
    stays: bool,
    /// No node was added or taken away.
    same_nodes: bool,
    /// Node types that are there, and that are not.
    nodes: Vec<String>,
    none: Vec<String>,
    /// The first feeds the second, directly or through other nodes.
    links: Vec<(String, String)>,
    values: Vec<ValueCheck>,
    /// The answer has a word of each list in it.
    says: Vec<Vec<String>>,
}

/// One node of this type (or with this id) has such a value; a linked input has the values of the node it comes from.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct ValueCheck {
    r#type: Option<String>,
    id: Option<String>,
    input: String,
    is: Option<Value>,
    contains: Option<String>,
    below: Option<f64>,
    /// Width and height of an empty latent, by preset or by number.
    size: Option<(u64, u64)>,
    pixels: Option<(u64, u64)>,
    /// A fixed seed, wherever it stands.
    seed: Option<u64>,
}

/// How a task went.
#[derive(Clone, Debug)]
pub struct Score {
    /// `Err`: what is wrong with the result.
    pub solved: Result<(), String>,
    pub end: Option<End>,
    pub calls: usize,
    /// Calls a tool refused, and those of them that it could not even read.
    pub refused: usize,
    pub unreadable: usize,
    /// From the request to the first letter of the answer.
    pub first_word: Option<Duration>,
    pub took: Duration,
    /// What the model wrote, and how fast.
    pub tokens: u64,
    pub per_second: f64,
    /// The turn as the chat keeps it: what was thought, called and said.
    pub turn: crate::chats::Turn,
}

pub fn all() -> Vec<Task> {
    let read = |(id, text): &(&str, &str)| {
        let mut task: Task =
            serde_json::from_str(text).unwrap_or_else(|e| panic!("tasks/{id}.json: {e}"));
        task.id = (*id).to_owned();
        task
    };
    FILES.iter().map(read).collect()
}

/// The model files the tasks speak of, as headers without weights: every PC has the same ones. Give the engine this folder
/// as its only model folder.
pub fn put_models(dir: &Path) -> std::io::Result<()> {
    let one = |path: &str, tensors: &[(&str, &[u64])]| {
        let header: serde_json::Map<String, Value> = tensors
            .iter()
            .map(|(name, shape)| {
                let meta = json!({"dtype": "F16", "shape": shape, "data_offsets": [0, 0]});
                ((*name).to_owned(), meta)
            })
            .collect();
        let text = Value::Object(header).to_string();
        let mut bytes = (text.len() as u64).to_le_bytes().to_vec();
        bytes.extend(text.as_bytes());
        let path = dir.join(path);
        std::fs::create_dir_all(path.parent().unwrap_or(dir))?;
        std::fs::write(path, bytes)
    };
    one(
        "checkpoints/sdxl-base.safetensors",
        &[
            (
                "conditioner.embedders.0.transformer.text_model.embeddings.token_embedding.weight",
                &[49_408, 768],
            ),
            (
                "conditioner.embedders.1.model.transformer.resblocks.0.attn.in_proj_weight",
                &[3_840, 1_280],
            ),
            (
                "model.diffusion_model.label_emb.0.0.weight",
                &[1_280, 2_816],
            ),
            (
                "model.diffusion_model.input_blocks.0.0.weight",
                &[320, 4, 3, 3],
            ),
            ("first_stage_model.decoder.conv_in.weight", &[512, 4, 3, 3]),
            ("first_stage_model.encoder.conv_in.weight", &[128, 3, 3, 3]),
        ],
    )?;
    one(
        "loras/watercolor-sdxl.safetensors",
        &[
            (
                "lora_unet_input_blocks_4_1_transformer_blocks_0_attn2_to_k.lora_down.weight",
                &[8, 2_048],
            ),
            (
                "lora_unet_input_blocks_4_1_transformer_blocks_0_attn2_to_k.lora_up.weight",
                &[640, 8],
            ),
            (
                "lora_te2_text_model_encoder_layers_0_self_attn_k_proj.lora_down.weight",
                &[8, 1_280],
            ),
            (
                "lora_te2_text_model_encoder_layers_0_self_attn_k_proj.lora_up.weight",
                &[1_280, 8],
            ),
        ],
    )?;
    // Known by its folder: a file of this form is never opened to look.
    let upscaler = dir.join("upscale_models/4x-sharp.pth");
    std::fs::create_dir_all(dir.join("upscale_models"))?;
    std::fs::write(upscaler, "no weights")
}

/// Does the task with this assistant and checks the result.
pub async fn run(
    engine: &Arc<LocalEngine>,
    assistant: &Assistant,
    task: &Task,
) -> Result<Score, String> {
    let doc = start(engine, task).await?;
    let before = graph(engine, &doc).await?;
    let talk = assistant.talk(&doc).ok_or("the workflow did not open")?;
    let events = talk.events();
    let began = Instant::now();
    talk.send(Draft::from(task.request.as_str()));
    let mut first_word = None;
    loop {
        match events.recv().await.map_err(|e| e.to_string())? {
            Event::State(State::Writing) if first_word.is_none() => {
                first_word = Some(began.elapsed())
            }
            Event::State(State::Idle) => break,
            _ => {}
        }
    }
    let took = began.elapsed();
    let end = talk.snapshot();
    let turn = end.chat.turns().next_back().ok_or("no turn")?.clone();
    let tools = || {
        turn.parts.iter().filter_map(|p| match p {
            Part::Tool(t) => Some(t),
            _ => None,
        })
    };
    let refused = || tools().filter(|t| t.state == ToolState::Failed);
    // A tool may refuse what it was given (no node type of that name): that call was read. Unreadable is one that is no call of these
    // tools as their definitions say: what the step's machine never lets through (R5).
    let definitions = crate::agent::definitions();
    let unreadable = |t: &&crate::chats::ToolUse| unreadable(t, &definitions);
    let said: Vec<&str> = turn
        .parts
        .iter()
        .rev()
        .map_while(|p| match p {
            Part::Text { text } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    let after = graph(engine, &end.doc).await?;
    let mut solved = match &turn.end {
        Some(End::Answered) => task.check.of(&before, &after, &said.join(" ")),
        other => Err(format!("it ended with {other:?}")),
    };
    if solved.is_ok() && task.check.valid {
        solved = runs(engine, &end.doc).await;
    }
    if solved.is_ok() && task.check.stays && end.doc != doc {
        solved = Err("it opened another workflow".into());
    }
    if solved.is_ok() && turn.changes > 0 {
        talk.undo(&turn.id);
        let back = graph(engine, &end.doc).await?;
        let whole = end.doc != doc || back.nodes == before.nodes;
        if talk.edits(&turn.id) != TurnEdits::Undone || !whole {
            solved = Err("one Undo does not bring the start back".into());
        }
    }
    let writing = turn.writing_seconds;
    Ok(Score {
        solved,
        calls: tools().count(),
        refused: refused().count(),
        unreadable: refused().filter(unreadable).count(),
        end: turn.end.clone(),
        first_word,
        took,
        tokens: turn.tokens,
        per_second: if writing > 0.0 {
            turn.tokens as f64 / writing
        } else {
            0.0
        },
        turn,
    })
}

async fn graph(engine: &Arc<LocalEngine>, doc: &DocId) -> Result<GraphDoc, String> {
    let found = engine.get_graph(doc.clone()).await;
    found.map(|(_, g)| g).map_err(|e| e.to_string())
}

/// Workflows the tasks opened in this process.
static OPENED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

async fn start(engine: &Arc<LocalEngine>, task: &Task) -> Result<DocId, String> {
    // Each workflow has a title of its own: the loop tells the model the last failed run of a workflow found by its title,
    // and a run the model of one task started must not be one of the next task's.
    let n = OPENED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    let source = match &task.template {
        None => DocSource::New {
            title: format!("Untitled {n}"),
        },
        Some(name) => {
            let all = templates::templates();
            let found = all.iter().find(|t| t.name == *name);
            let mut graph = found.ok_or(format!("no template {name}"))?.new_document();
            graph.meta.title = format!("{} {n}", graph.meta.title);
            DocSource::Json { graph }
        }
    };
    let doc = engine
        .open_document(source)
        .await
        .map_err(|e| e.to_string())?;
    if !task.breaks.is_empty() {
        let mut ops = task.breaks.clone();
        for op in &mut ops {
            op["scope"] = json!("root");
            if let Some(ty) = op["type"].as_str() {
                let full = graft_core::resolve_node_type(&**engine, ty).await?;
                op["type"] = json!(full.to_string());
            }
        }
        let tx: Transaction =
            serde_json::from_value(json!({"ops": ops})).map_err(|e| e.to_string())?;
        let done = engine.edit_graph(doc.clone(), tx, None, Origin::Ui).await;
        done.map_err(|e| e.to_string())?;
    }
    if !task.selected.is_empty() {
        let items: Vec<Value> = (task.selected.iter())
            .map(|id| json!({"kind": "node", "id": ["root", id]}))
            .collect();
        let op = serde_json::from_value(json!({"op": "set", "items": items}))
            .map_err(|e| e.to_string())?;
        let done = engine.set_selection(doc.clone(), op, Origin::Ui).await;
        done.map_err(|e| e.to_string())?;
    }
    Ok(doc)
}

async fn runs(engine: &Arc<LocalEngine>, doc: &DocId) -> Result<(), String> {
    let source = GraphSource::Doc { doc: doc.clone() };
    let found = engine.validate(source).await.map_err(|e| e.to_string())?;
    let graph = graph(engine, doc).await?;
    let picture = |d: &graft_core::graph::Diagnostic| {
        let node = d.node.as_ref().and_then(|n| graph.nodes.get(n));
        node.is_some_and(|n| name(n) == "LoadImage")
    };
    let errors = found
        .0
        .iter()
        .filter(|d| d.severity == Severity::Error && !picture(d));
    match errors.map(crate::context::problems::problem).next() {
        None => Ok(()),
        Some(problem) => Err(problem),
    }
}

/// Whether the node is of this type, or of one of the types "A|B" names.
fn is(node: &Node, ty: &str) -> bool {
    ty.split('|').any(|t| t == name(node))
}

fn name(node: &Node) -> &str {
    match &node.ty {
        NodeTypeRef::Plugin { name, .. } => name,
        NodeTypeRef::Subgraph(id) => id.as_str(),
    }
}

impl Check {
    fn of(&self, before: &GraphDoc, after: &GraphDoc, said: &str) -> Result<(), String> {
        let there = |ty: &str| after.nodes.values().any(|n| is(n, ty));
        if self.unchanged && before.nodes != after.nodes {
            return Err("it changed the workflow".into());
        }
        let ids = |g: &GraphDoc| g.nodes.keys().cloned().collect::<BTreeSet<_>>();
        if self.same_nodes && ids(before) != ids(after) {
            return Err("it added or removed nodes".into());
        }
        if let Some(ty) = self.nodes.iter().find(|t| !there(t)) {
            return Err(format!("no {ty}"));
        }
        if let Some(ty) = self.none.iter().find(|t| there(t)) {
            return Err(format!("there is a {ty}"));
        }
        if let Some((from, to)) = self.links.iter().find(|(a, b)| !feeds(after, a, b)) {
            return Err(format!("{from} does not feed {to}"));
        }
        if let Some(wrong) = self.values.iter().find(|v| !v.holds(after)) {
            return Err(format!("not so: {wrong:?}"));
        }
        let said = said.to_lowercase();
        let missing =
            (self.says.iter()).find(|words| !words.iter().any(|w| said.contains(w.as_str())));
        match missing {
            Some(words) => Err(format!("the answer has none of {words:?}")),
            None => Ok(()),
        }
    }
}

/// A call that is no call of these tools as their definitions say: what the step's machine never lets through (R5). A call the tool
/// refuses for what it means ("no node type is called KSampler") was read.
fn unreadable(t: &crate::chats::ToolUse, definitions: &[Value]) -> bool {
    let definition = definitions.iter().find(|d| d["name"] == t.name.as_str());
    let definition = (definition.cloned()).or_else(|| crate::agent::seldom_definition(&t.name));
    definition.is_none_or(|d| !fits(&d["parameters"], &t.arguments))
}

/// Whether a value fits a schema of the words a step knows (the test of `agent::tools` lists them).
fn fits(schema: &Value, value: &Value) -> bool {
    let Some(s) = schema.as_object() else {
        return true;
    };
    let number = |word: &str| s.get(word).and_then(Value::as_f64);
    let is = |ty: &str| match ty {
        "object" => value.is_object(),
        "array" => value.is_array(),
        "string" => value.is_string(),
        "boolean" => value.is_boolean(),
        "null" => value.is_null(),
        "number" => value.is_number(),
        "integer" => value.is_i64() || value.is_u64(),
        _ => false,
    };
    let typed = match s.get("type") {
        None => true,
        Some(Value::String(ty)) => is(ty),
        Some(Value::Array(types)) => types.iter().filter_map(Value::as_str).any(is),
        Some(_) => false,
    };
    let any = |word: &str| {
        s.get(word)
            .and_then(Value::as_array)
            .is_none_or(|options| options.iter().any(|o| fits(o, value)))
    };
    let inside = match value {
        Value::Object(o) => {
            let properties = s.get("properties").and_then(Value::as_object);
            let required = s.get("required").and_then(Value::as_array);
            let others = s.get("additionalProperties");
            required.is_none_or(|r| {
                r.iter()
                    .filter_map(Value::as_str)
                    .all(|k| o.contains_key(k))
            }) && o
                .iter()
                .all(|(k, v)| match properties.and_then(|p| p.get(k)) {
                    Some(schema) => fits(schema, v),
                    // Without a word on others only the named ones, as a step reads it.
                    None => match others {
                        None => properties.is_none(),
                        Some(a) => a != &Value::Bool(false) && fits(a, v),
                    },
                })
        }
        Value::Array(items) => {
            let length = items.len() as f64;
            s.get("items")
                .is_none_or(|schema| items.iter().all(|v| fits(schema, v)))
                && number("minItems").is_none_or(|least| length >= least)
                && number("maxItems").is_none_or(|most| length <= most)
        }
        Value::Number(n) => {
            let n = n.as_f64().unwrap_or(f64::NAN);
            number("minimum").is_none_or(|least| n >= least)
                && number("maximum").is_none_or(|most| n <= most)
        }
        _ => true,
    };
    typed
        && inside
        && any("anyOf")
        && any("oneOf")
        && s.get("const").is_none_or(|c| c == value)
        && (s.get("enum").and_then(Value::as_array)).is_none_or(|e| e.contains(value))
}

/// Whether a node of the first type lies before one of the second.
fn feeds(graph: &GraphDoc, from: &str, to: &str) -> bool {
    let mut next: Vec<&Node> = graph.nodes.values().filter(|n| is(n, to)).collect();
    let mut seen = BTreeSet::new();
    while let Some(node) = next.pop() {
        for input in node.inputs.values() {
            let Input::Link { from: link } = input else {
                continue;
            };
            let Some(source) = graph.nodes.get(&link.node) else {
                continue;
            };
            if is(source, from) {
                return true;
            }
            if seen.insert(&link.node) {
                next.push(source);
            }
        }
    }
    false
}

impl ValueCheck {
    fn holds(&self, graph: &GraphDoc) -> bool {
        graph.nodes.iter().any(|(id, node)| {
            let this = self.r#type.as_deref().is_none_or(|t| is(node, t))
                && self.id.as_deref().is_none_or(|i| i == id.as_str());
            this && self.fits(graph, node)
        })
    }

    fn fits(&self, graph: &GraphDoc, node: &Node) -> bool {
        if let Some(seed) = self.seed {
            // A whole number alone is a fixed seed too (`SeedSpec`): what the tools take for a seed input.
            let fixed = graft_types::SeedSpec {
                mode: graft_types::SeedMode::Fixed,
                value: seed,
            };
            let mut values = node.inputs.iter();
            return values.any(|(port, i)| match i {
                Input::Const { value } if port.as_str() == "seed" => {
                    serde_json::from_value::<graft_types::SeedSpec>(value.clone()).ok()
                        == Some(fixed)
                }
                Input::Const { value } => *value == json!({"mode": "fixed", "value": seed}),
                Input::Link { .. } => false,
            });
        }
        let values = |input: &str| -> Vec<Value> {
            match node.inputs.iter().find(|(p, _)| p.as_str() == input) {
                Some((_, Input::Const { value })) => vec![value.clone()],
                Some((_, Input::Link { from })) => {
                    let source = graph.nodes.get(&from.node);
                    let inputs = source.into_iter().flat_map(|n| n.inputs.values());
                    let of = |i: &Input| match i {
                        Input::Const { value } => Some(value.clone()),
                        Input::Link { .. } => None,
                    };
                    inputs.filter_map(of).collect()
                }
                None => Vec::new(),
            }
        };
        if self.size.is_some() || self.pixels.is_some() {
            let number = |input: &str| {
                values(input)
                    .first()
                    .and_then(Value::as_u64)
                    .unwrap_or(1_024)
            };
            let preset = values("preset");
            let preset = preset
                .first()
                .and_then(Value::as_str)
                .unwrap_or("1024x1024");
            let named = preset
                .split_once('x')
                .and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)));
            let (w, h): (u64, u64) = named.unwrap_or_else(|| (number("width"), number("height")));
            return self.size.is_none_or(|s| s == (w, h))
                && self
                    .pixels
                    .is_none_or(|(min, max)| (min..=max).contains(&(w * h)));
        }
        values(&self.input).iter().any(|v| {
            let number = v.as_f64();
            let same = |want: &Value| match (want.as_f64(), number) {
                (Some(a), Some(b)) => (a - b).abs() < 1e-6,
                _ => want == v,
            };
            self.is.as_ref().is_none_or(same)
                && self.below.is_none_or(|max| number.is_some_and(|n| n < max))
                && (self.contains.as_ref())
                    .is_none_or(|w| v.to_string().to_lowercase().contains(w.as_str()))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chats::ToolUse;

    fn call(name: &str, arguments: Value, result: &str) -> ToolUse {
        ToolUse {
            name: name.into(),
            arguments,
            state: ToolState::Failed,
            result: result.into(),
            ..ToolUse::default()
        }
    }

    #[test]
    fn a_call_is_unreadable_only_when_it_does_not_fit_its_definition() {
        let all = crate::agent::definitions();
        let refused = "invalid arguments for describe_node: no node type is called \"KSampler\"";
        let read = [
            call("describe_node", json!({"type": "KSampler"}), refused),
            call("run", json!({"count": 9999}), "the workflow has problems"),
            call("memory", json!({"free": ["all"]}), "the user said no"),
            call("search_nodes", json!({}), ""),
            call(
                "edit_graph",
                json!({"ops": [{"op": "set_input", "to": "sampler:steps", "value": 30}]}),
                "",
            ),
            call(
                "edit_graph",
                json!({"ops": [{"op": "add_node", "id": "a", "type": "X", "inputs": {"b": {"from": "c:d"}}}]}),
                "",
            ),
        ];
        for t in &read {
            assert!(!unreadable(t, &all), "{} {}", t.name, t.arguments);
        }
        let unread = [
            call("describe_node", json!({}), ""),
            call("describe_node", json!({"type": 3}), ""),
            call("run", json!({"count": 10_000}), ""),
            call("memory", json!({"free": "all"}), ""),
            call("run", json!({"count": 1.5}), ""),
            call("get_graph", json!({"doc": "x"}), ""),
            call("edit_graph", json!({"ops": []}), ""),
            call(
                "edit_graph",
                json!({"ops": [{"op": "paint", "to": "a"}]}),
                "",
            ),
            call(
                "edit_graph",
                json!({"ops": [{"op": "set_node_mode", "ids": ["a"], "mode": "off"}]}),
                "",
            ),
            call("read_file", json!({}), "there is no tool read_file"),
        ];
        for t in &unread {
            assert!(unreadable(t, &all), "{} {}", t.name, t.arguments);
        }
    }
}
