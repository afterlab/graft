//! One turn: steps of the model and the tools they ask for, until it has answered, is stopped, or comes to a limit.

use super::{
    calls::{self, Answer, Tools, is_ours},
    definitions, lock, more, outside,
    stop::Stop,
    talk::{Event, Inner, State, Talk},
};
use crate::{
    chats::{Draft, End, Failure, Help, Part, SaidState, ToolState, ToolUse, Turn},
    context::{self, Known, Now, problems::needs_groups},
    models::Picked,
};
use graft_core::types::fs_util::card_label;
use graft_core::{
    DocId, EngineApi, EngineEvent, ErrorInfo, ErrorKind, GraphSource, JobStatus, LocalEngine,
    Preparation, PrepareState, StepEvent, StepRequest,
    graph::{CoalesceKey, Diagnostics, Item, Revision, Severity},
    types::{
        Asset,
        asset_names::{KnownNames, close_name, find_names, unknown_names},
    },
};
use graft_mcp::assets::Access;
use serde::{Serialize, de::DeserializeOwned};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashMap},
    fmt::Write,
    sync::Arc,
    time::Duration,
};
use tokio::time::Instant;

/// The function of the core pack a step calls (`docs/contracts/assistant-step.md`).
pub(super) const STEP: &str = "graft_core.assistant.step:step";
/// The same without writing: the model is loaded and has read what it is given.
const PREPARE: &str = "graft_core.assistant.step:prepare";
/// A step or a tool that does not end by itself after Stop is left behind after this; the turn is over within a second.
pub(super) const GRACE: Duration = Duration::from_millis(700);
/// The same call refused this often ends the turn.
const REPEATS: u32 = 3;
/// Changes of so many bytes are never more than the workflow itself.
const FEW: usize = 500;
/// How often a chat that does not fit is cut further.
const CUTS: u32 = 3;

/// How a step ended.
enum Stepped {
    Done(Value),
    Stopped,
    /// The user said something: what was written stays, and the next step reads it.
    Steered,
    TimeUp,
    Failed(ErrorInfo),
}

pub(super) struct Run<'a> {
    pub talk: &'a Talk,
    pub id: &'a str,
    pub stop: &'a Stop,
    /// Set while the user has said something that was not taken yet.
    pub said: Arc<Stop>,
    model: Arc<Picked>,
    tools: Vec<Value>,
    /// What is said about the workflow as it was when the newest message was read: the same for all steps until the next.
    pub now: Words,
    /// What this model or program may see of the user's assets, in this chat.
    access: Arc<Access>,
    calls: u32,
    /// Time the model may still take.
    left: Duration,
    refused: HashMap<String, u32>,
    /// Part of the room that is used; less after the chat did not fit.
    share: f64,
    /// Tokens more for an answer the length of one step was too short for.
    more: u32,
}

pub(super) async fn run(talk: &Talk, id: &str, stop: &Stop) -> End {
    if lock(&talk.shared.preparing).is_some() {
        talk.set_state(State::Loading { done: 0, of: 0 });
    }
    // Held to the end: the next chat's turn comes after it.
    let _turn = tokio::select! {
        turn = talk.shared.turn.lock() => turn,
        () = stop.wait() => return End::Stopped,
    };
    talk.set_state(State::Loading { done: 0, of: 0 });
    let model = match talk.shared.pick().await {
        Ok(model) => model,
        Err(message) => {
            return End::Failed(Failure {
                help: Help::ChooseModel,
                message,
                detail: None,
            });
        }
    };
    with_turn(talk, id, |t| t.model.clone_from(&model.title));
    let outside = model.agent;
    let access = talk.access(outside);
    access.next_message();
    let said = lock(&talk.inner).said.clone();
    let mut run = Run {
        talk,
        id,
        stop,
        said,
        model,
        tools: definitions(),
        now: Words::default(),
        access,
        calls: 0,
        left: talk.shared.limits.model_time,
        refused: HashMap::new(),
        share: 1.0,
        more: 0,
    };
    match outside {
        Some(agent) => outside::run(&mut run, agent).await,
        None => {
            run.now = run.first(None).await;
            run.work().await
        }
    }
}

/// What is said about the workflow at the end of a message, and what somebody knows then.
#[derive(Clone, Default)]
pub(super) struct Words {
    pub text: String,
    /// None: the workflow is not open.
    pub told: Option<Told>,
}

/// What a program has read of a workflow.
#[derive(Clone)]
pub(super) struct Told {
    pub doc: DocId,
    pub known: Known,
    /// The line about the results of the last run.
    results: Option<String>,
}

pub(super) fn with_turn<R>(talk: &Talk, id: &str, f: impl FnOnce(&mut Turn) -> R) -> Option<R> {
    let mut t = lock(&talk.inner);
    let done = t.chat.turn_mut(id).map(f);
    t.tell(Event::Changed);
    done
}

/// The workflow as it is now, for the end of the newest message. `new`: what the user says with it. `told`: what the reader
/// knows already; only what is different is said then, when that is less.
async fn now(talk: &Talk, id: &str, access: &Access, new: &[Draft], told: Option<&Told>) -> Words {
    let (engine, api) = (&talk.shared.engine, &talk.shared.api);
    let doc = talk.doc();
    let Ok((revision, graph)) = api.get_graph(doc.clone()).await else {
        return Words::default();
    };
    let Some(graph) = without_places(api, access, graph).await else {
        return Words::default();
    };
    let selected = engine.with_session(&doc, |s| s.selection().items.clone());
    let selected = selected.into_iter().flatten().filter_map(|i| match i {
        Item::Node(scope, id) => Some((scope, id)),
        _ => None,
    });
    let problems = api.validate(GraphSource::Doc { doc: doc.clone() }).await;
    let Diagnostics(mut problems) = problems.unwrap_or_default();
    graft_mcp::names::problems(access, &mut problems);
    problems.retain(|d| d.severity >= Severity::Warning);
    let problems = without_places(api, access, problems).await;
    let problems = problems.unwrap_or_default();
    let problem_bytes = engine.config.assistant.problem_bytes;
    // Which of them are new is only asked when they do not all stand there.
    let fresh = match needs_groups(&problems, problem_bytes) {
        true => last_made(&**api, &doc, revision).await,
        false => Vec::new(),
    };
    // All the turn is about: its message, and what was said on the way.
    let about = with_turn(talk, id, |t| {
        let said = t.said().filter(|s| s.state != SaidState::Waiting);
        let drafts = std::iter::once(&t.draft).chain(said.map(|s| &s.draft));
        let (mut nodes, mut texts): (Vec<String>, Vec<&str>) = Default::default();
        for draft in drafts {
            let new = draft.nodes.iter().filter(|n| !nodes.contains(n));
            let new: Vec<String> = new.cloned().collect();
            nodes.extend(new);
            texts.push(&draft.text);
        }
        (nodes, texts.join("\n"))
    });
    let (named, said) = about.unwrap_or_default();
    let card = talk
        .shared
        .pc()
        .await
        .card
        .map(|c| format!("{}, {}", c.name, card_label(c.total)));
    let mut all = engine.preparations().into_iter().rev();
    let preparing = all.find(|p| p.graph == graph.id);
    let shown = |p: &&Preparation| !p.state.is_over() || p.state == PrepareState::Failed;
    let block = Now {
        doc: &graph,
        revision,
        types: &calls::types(engine),
        selected: selected.collect(),
        failed: without_places(api, access, last_failure(talk, &graph.meta.title))
            .await
            .flatten(),
        problems: &problems,
        fresh,
        preparing: preparing.as_ref().filter(shown),
        card,
        problem_bytes,
    };
    let told = told.filter(|t| t.doc == doc);
    let then = told.and_then(|t| engine.with_session(&doc, |s| s.at(t.known.revision))?);
    let then = match then {
        Some(then) => without_places(api, access, then).await,
        None => None,
    };
    let changes = told.zip(then);
    let changes = changes.map(|(t, then)| block.since(&t.known, &then, &named));
    let whole = || block.block(&named);
    let mut out = match changes {
        // A few changes are shorter than any block: it is only made to compare with many.
        Some(changes) if changes.len() <= FEW => changes,
        Some(changes) => {
            let whole = whole();
            if whole.len() < changes.len() {
                whole
            } else {
                changes
            }
        }
        None => whole(),
    };
    // What the user shows it, it has seen: a result among it needs no question.
    for path in new.iter().flat_map(Draft::attached) {
        access.gave(&path);
    }
    if let Some(line) = attached(&lock(&talk.inner).chat, new) {
        let _ = write!(out, "\n{line}");
    }
    let results = last_results(&calls::results(engine, &doc));
    if let Some(line) = &results
        && told.is_none_or(|t| t.results != results)
    {
        let _ = write!(out, "\n{line}");
    }
    let assets = named_assets(engine, &said);
    let mut about = access.named(&assets);
    // Whether there is one with a name like it is a word about the list.
    if !access.leaves() {
        for hint in close_names(engine, &said) {
            let _ = write!(about, "\n{hint}");
        }
    }
    if !about.is_empty() {
        let _ = write!(out, "\n{}", about.trim_start());
    }
    Words {
        text: match access.leaves() {
            true => graft_mcp::assets::without_places(api, access, &out).await,
            false => out,
        },
        told: Some(Told {
            doc,
            known: block.known(),
            results,
        }),
    }
}

/// Something a message or an answer is made of, without the places of the files of assets: before a text is cut, where half
/// a path would no longer be known as one. None only when it cannot be written as JSON.
pub(super) async fn without_places<T: Serialize + DeserializeOwned>(
    api: &Arc<dyn EngineApi>,
    access: &Access,
    of: T,
) -> Option<T> {
    if !access.leaves() {
        return Some(of);
    }
    let text = serde_json::to_string(&of).ok()?;
    let clean = graft_mcp::assets::without_places(api, access, &text).await;
    serde_json::from_str(&clean).ok()
}

/// The problems the newest edit made, by their ids.
async fn last_made(api: &dyn EngineApi, doc: &DocId, revision: Revision) -> Vec<String> {
    let Some(before) = revision.checked_sub(1) else {
        return Vec::new();
    };
    let since = api.changes_since(doc.clone(), before).await;
    let new = since.map(|s| s.problems_new).unwrap_or_default();
    new.into_iter().filter_map(|d| d.id).collect()
}

/// How edit_asset takes what the last run made. The call is written out: a small model takes "save the last picture as
/// harbour" for the name of a file otherwise.
fn last_results(all: &[graft_mcp::assets::Thing]) -> Option<String> {
    let newest = &all.first()?.job;
    let mine = all.iter().enumerate().take_while(|(_, t)| t.job == *newest);
    let there = mine.filter(|(_, t)| !t.gone).take(3);
    let one = |(i, t): (usize, &graft_mcp::assets::Thing)| {
        format!("output:{} ({}, {})", i + 1, t.kind(), t.node)
    };
    let all: Vec<String> = there.map(one).collect();
    (!all.is_empty()).then(|| {
        format!(
            "results of the last run: {}. To save one as a name: edit_asset {{\"do\": \"make\", \"name\": …, \"files\": [{{\"from\": \"output:1\"}}]}}, never filename_prefix, which names the files of later runs",
            all.join(", ")
        )
    })
}

/// How edit_asset takes the files of these messages, the newest: "attached to this message: attachment:3 (picture)".
fn attached(chat: &crate::chats::Chat, new: &[Draft]) -> Option<String> {
    let kinds = |d: &Draft| {
        let pictures = std::iter::repeat_n("picture", d.pictures.len());
        pictures.chain(std::iter::repeat_n("text", d.files.len()))
    };
    let kinds: Vec<&str> = new.iter().flat_map(kinds).collect();
    let before = chat.attached().len().checked_sub(kinds.len())?;
    let one = |(i, kind): (usize, &&str)| format!("attachment:{} ({kind})", before + i + 1);
    let all: Vec<String> = kinds.iter().enumerate().map(one).collect();
    (!all.is_empty()).then(|| format!("attached to this message: {}", all.join(", ")))
}

fn known(engine: &LocalEngine) -> KnownNames {
    let names = engine.asset_library().names().unwrap_or_default();
    KnownNames::new(names.into_iter().map(|n| (n.name, n.labels)))
}

/// The assets a text names with @, each once, as a prompt would read it.
pub(super) fn named_assets(engine: &LocalEngine, text: &str) -> Vec<Asset> {
    if !text.contains('@') {
        return Vec::new();
    }
    let mut out: Vec<Asset> = Vec::new();
    for used in find_names(text, &known(engine)) {
        let asset = engine.asset_library().find(&used.name);
        out.extend(asset.filter(|a| !out.iter().any(|o| o.id == a.id)));
    }
    out
}

/// "@mirra is no asset; the closest is @mira".
fn close_names(engine: &LocalEngine, text: &str) -> Vec<String> {
    if !text.contains('@') {
        return Vec::new();
    }
    let known = known(engine);
    let close = |(_, word): (std::ops::Range<usize>, &str)| {
        let name = close_name(word, &known)?;
        Some(format!("@{word} is no asset; the closest is @{name}"))
    };
    unknown_names(text, &known)
        .into_iter()
        .filter_map(close)
        .collect()
}

/// The newest run of this workflow, when it failed. Job ids sort by time.
fn last_failure(talk: &Talk, title: &str) -> Option<(Option<String>, String)> {
    let jobs = talk.shared.engine.runtime().jobs().into_iter();
    let newest = jobs
        .filter(|j| j.graph_title == title)
        .max_by(|a, b| a.job.cmp(&b.job))?;
    let error = newest
        .error
        .filter(|_| newest.status == JobStatus::Failed)?;
    Some((error.node, error.message))
}

impl Run<'_> {
    async fn work(mut self) -> End {
        let (mut cuts, mut lengths) = (0, 0);
        loop {
            if self.read().await {
                (lengths, self.more) = (0, 0);
            }
            let result = match self.step().await {
                Stepped::Done(result) => result,
                Stepped::Steered => continue,
                Stepped::Stopped => return End::Stopped,
                // A new word of the user is as good as "Continue".
                Stepped::TimeUp if self.said.is_set() => continue,
                Stepped::TimeUp => return End::Limit,
                Stepped::Failed(error) => return End::Failed(failure(error)),
            };
            match result["stop"].as_str() {
                Some("context") => {
                    cuts += 1;
                    if cuts > CUTS {
                        return End::Failed(Failure {
                            help: Help::TryAgain,
                            message:
                                "The conversation is too long for this model. Start a new chat"
                                    .into(),
                            detail: None,
                        });
                    }
                    self.share *= 0.7;
                    continue;
                }
                // One answer longer than a step goes on by itself, once.
                Some("length") if lengths == 0 => {
                    lengths += 1;
                    self.more = new_tokens(self.model.context);
                    continue;
                }
                Some("length") if self.said.is_set() => continue,
                Some("length") => return End::Limit,
                _ => (lengths, self.more) = (0, 0),
            }
            let calls = result["message"]["calls"].as_array().map_or(0, Vec::len);
            if calls == 0 && self.said.is_set() {
                continue;
            }
            if calls == 0 {
                return End::Answered;
            }
            match self.answer_calls().await {
                Some(End::Limit | End::Repeated { .. }) if self.said.is_set() => continue,
                Some(end) => return end,
                None if self.said.is_set() => continue,
                None => {}
            }
            if self.calls >= self.talk.shared.limits.calls || self.left.is_zero() {
                return End::Limit;
            }
        }
    }

    /// Takes what the user said meanwhile: the next step reads it. Whether there was something.
    async fn read(&mut self) -> bool {
        let new = lock(&self.talk.inner).take_said(self.id, SaidState::Read);
        if new.is_empty() {
            return false;
        }
        let new: Vec<Draft> = new.into_iter().map(|(_, draft)| draft).collect();
        self.now = self.now_with(&new, None).await;
        let limits = self.talk.shared.limits;
        (self.calls, self.left) = (0, limits.model_time);
        self.refused.clear();
        self.talk.save();
        true
    }

    /// The workflow for the end of a new message, which may ask again for what was refused before.
    pub(super) async fn now_with(&self, new: &[Draft], told: Option<&Told>) -> Words {
        self.access.next_message();
        now(self.talk, self.id, &self.access, new, told).await
    }

    /// The same for the message the turn began with.
    pub(super) async fn first(&self, told: Option<&Told>) -> Words {
        let first = with_turn(self.talk, self.id, |t| t.draft.clone()).unwrap_or_default();
        now(self.talk, self.id, &self.access, &[first], told).await
    }

    /// One step of the model. What it has written of this step before (Continue) is not written again.
    async fn step(&mut self) -> Stepped {
        let req = self.request();
        let mut step = self.talk.shared.steps.run_step(req);
        let mut tool = String::new();
        let mut working: Option<Instant> = None;
        // A load would only begin anew.
        let mut loading = false;
        let last = loop {
            let end = working.map(|since| since + self.left);
            let time_up = async {
                match end {
                    Some(end) => tokio::time::sleep_until(end).await,
                    None => std::future::pending().await,
                }
            };
            let event = tokio::select! {
                // A step that is done counts, also when something else came at the same moment.
                biased;
                event = step.next() => event,
                () = self.stop.wait() => {
                    step.stop();
                    self.rest_of(&mut step, &mut tool).await;
                    break Stepped::Stopped;
                }
                () = self.said.wait(), if !loading => {
                    step.stop();
                    self.rest_of(&mut step, &mut tool).await;
                    break Stepped::Steered;
                }
                () = time_up => {
                    step.stop();
                    self.rest_of(&mut step, &mut tool).await;
                    break Stepped::TimeUp;
                }
            };
            match event {
                Some(StepEvent::Working) => {
                    working = Some(Instant::now());
                    self.talk.set_state(State::Reading { done: 0, of: 0 });
                }
                Some(StepEvent::Waiting) => {
                    self.spend(&mut working);
                    self.talk.set_state(State::WaitingForRun);
                }
                Some(StepEvent::Done { result, .. }) => {
                    self.said(&result);
                    break Stepped::Done(result);
                }
                Some(StepEvent::Stopped) => break Stepped::Stopped,
                Some(StepEvent::Failed { error }) => break Stepped::Failed(error),
                Some(event) => {
                    loading = matches!(&event, StepEvent::Progress { activity, .. }
                        if matches!(activity.as_str(), "load" | "place"));
                    self.show(event, &mut tool);
                }
                None => {
                    break Stepped::Failed(ErrorInfo {
                        kind: ErrorKind::WorkerCrashed,
                        message: "The assistant's step ended without an answer".into(),
                        detail: None,
                        hint: None,
                    });
                }
            }
        };
        self.spend(&mut working);
        last
    }

    fn spend(&mut self, working: &mut Option<Instant>) {
        if let Some(since) = working.take() {
            self.left = self.left.saturating_sub(since.elapsed());
        }
    }

    /// What was written before the step noticed that it has to stop.
    async fn rest_of(&self, step: &mut graft_core::StepRun, tool: &mut String) {
        let rest = async {
            while let Some(event) = step.next().await {
                if event.is_last() {
                    break;
                }
                if let StepEvent::Text { .. } = event {
                    self.show(event, tool);
                }
            }
        };
        let _ = tokio::time::timeout(GRACE, rest).await;
    }

    fn request(&self) -> StepRequest {
        let mut t = lock(&self.talk.inner);
        let context = t
            .context
            .unwrap_or(self.model.context)
            .min(self.model.context);
        // A call that was cut off is written again, with its line in the chat.
        if let Some(turn) = t.chat.turn_mut(self.id) {
            turn.parts.retain(
                |p| !matches!(p, Part::Tool(u) if u.arguments.is_null() && u.title.is_empty()),
            );
        }
        // The unfinished message of this step is no message yet: it is what the step goes on from.
        let mut chat = t.chat.clone();
        let mut so_far = BTreeMap::new();
        if let Some(turn) = chat.turn_mut(self.id) {
            let from = finished(&turn.parts);
            for part in turn.parts.split_off(from) {
                let (port, text) = match part {
                    Part::Text { text } => ("answer", text),
                    Part::Thinking { text } => ("thinking", text),
                    Part::Tool(_) | Part::Said(_) => continue,
                };
                so_far
                    .entry(port.to_owned())
                    .or_insert_with(String::new)
                    .push_str(&text);
            }
        }
        // What is written already counts among the new tokens.
        let written: usize = so_far.values().map(|text: &String| text.len()).sum();
        let written = u32::try_from(written / context::BYTES_PER_TOKEN).unwrap_or(0);
        let new_tokens = (new_tokens(context) + self.more + written).min(context / 2);
        let room = (room(context, new_tokens, &self.tools) as f64 * self.share) as usize;
        let messages = context::messages(&chat, Some(&self.now.text), t.first, room);
        if messages.first != t.first {
            t.first = messages.first;
            t.tell(Event::Changed);
        }
        let mut step = asked(&self.model, messages.list, &self.tools, context);
        step.params.insert("new_tokens".into(), json!(new_tokens));
        StepRequest {
            entry: STEP.into(),
            so_far,
            ..step
        }
    }

    fn show(&self, event: StepEvent, tool: &mut String) {
        match event {
            StepEvent::Progress {
                step,
                total,
                activity,
                ..
            } => self.talk.set_state(match activity.as_str() {
                "load" | "place" => State::Loading {
                    done: step,
                    of: total,
                },
                _ => State::Reading {
                    done: step,
                    of: total,
                },
            }),
            StepEvent::Text { port, text } => match port.as_str() {
                "tool" => {
                    tool.push_str(&text);
                    while let Some((name, rest)) = tool.split_once('\n') {
                        let (name, rest) = (name.to_owned(), rest.to_owned());
                        let part = Part::Tool(ToolUse {
                            name,
                            ..ToolUse::default()
                        });
                        self.talk.set_state(State::Writing);
                        with_turn(self.talk, self.id, |t| t.put(part));
                        *tool = rest;
                    }
                }
                port => self.write(port == "thinking", text),
            },
            _ => {}
        }
    }

    pub(super) fn write(&self, thinking: bool, text: String) {
        self.talk.set_state(match thinking {
            true => State::Thinking,
            false => State::Writing,
        });
        let mut t = lock(&self.talk.inner);
        let Some(turn) = t.chat.turn_mut(self.id) else {
            return;
        };
        let last = turn.work().len().checked_sub(1);
        let same = match last.and_then(|at| turn.parts.get_mut(at)) {
            Some(Part::Thinking { text: all }) if thinking => Some(all),
            Some(Part::Text { text: all }) if !thinking => Some(all),
            _ => None,
        };
        if let Some(all) = same {
            all.push_str(&text);
            let turn = self.id.to_owned();
            t.tell(Event::Text {
                turn,
                thinking,
                text,
            });
            return;
        }
        turn.put(match thinking {
            true => Part::Thinking { text },
            false => Part::Text { text },
        });
        t.tell(Event::Changed);
    }

    /// The step's message takes the place of what came in pieces: the next step reads exactly this.
    fn said(&self, result: &Value) {
        let mut t = lock(&self.talk.inner);
        // Less than asked: the card had no room for more.
        let context = result["context"]
            .as_u64()
            .and_then(|c| u32::try_from(c).ok());
        if let Some(c) = context.filter(|c| *c >= 4_096 && *c < self.model.context) {
            t.context = Some(c);
        }
        if let Some(turn) = t.chat.turn_mut(self.id) {
            turn.tokens += result["tokens"]["written"].as_u64().unwrap_or(0);
            turn.writing_seconds += result["seconds"]["write"].as_f64().unwrap_or(0.0);
        }
        if !matches!(result["stop"].as_str(), Some("end" | "calls")) {
            return;
        }
        let message = &result["message"];
        let text = |k: &str| {
            message[k]
                .as_str()
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
        };
        let Some(turn) = t.chat.turn_mut(self.id) else {
            return;
        };
        let unread = turn.parts.split_off(turn.work().len());
        turn.parts.truncate(finished(&turn.parts));
        let step = turn.parts.iter().rev().find_map(|p| match p {
            Part::Tool(u) => Some(u.step + 1),
            _ => None,
        });
        let step = step.unwrap_or(0);
        turn.parts
            .extend(text("thinking").map(|text| Part::Thinking { text }));
        turn.parts
            .extend(text("text").map(|text| Part::Text { text }));
        let calls = message["calls"].as_array().into_iter().flatten();
        turn.parts.extend(calls.map(|c| {
            let given = match &c["arguments"] {
                Value::Null => json!({}),
                given => given.clone(),
            };
            let name = c["name"].as_str().unwrap_or_default();
            let (name, arguments, more) = more::opened(name, &given);
            Part::Tool(ToolUse {
                name,
                more,
                step,
                arguments,
                ..ToolUse::default()
            })
        }));
        turn.parts.extend(unread);
        t.tell(Event::Changed);
    }

    /// Runs the calls of the last step one after the other. `Some`: the turn is over.
    async fn answer_calls(&mut self) -> Option<End> {
        let mut end = None;
        loop {
            let next = with_turn(self.talk, self.id, |t| {
                let open = |p: &Part| matches!(p, Part::Tool(u) if u.state == ToolState::Writing);
                let at = t.parts.iter().position(open)?;
                let Part::Tool(u) = &mut t.parts[at] else {
                    return None;
                };
                u.state = ToolState::Running;
                Some((at, u.name.clone(), u.arguments.clone()))
            });
            let Some((at, name, args)) = next.flatten() else {
                return end;
            };
            if end.is_none() && self.calls >= self.talk.shared.limits.calls {
                end = Some(End::Limit);
            }
            // Every call gets an answer, also those after the end: the conversation stays whole.
            let (state, answer, seconds) = match &end {
                None if self.said.is_set() => (
                    ToolState::Stopped,
                    not_done(
                        "the user wrote something meanwhile. Read it, then call this again if it is still right",
                    ),
                    0.0,
                ),
                Some(_) => (
                    ToolState::Stopped,
                    not_done("the turn had ended. Call it again if it is still needed"),
                    0.0,
                ),
                None => {
                    let (state, answer, took) = self.call(&name, &args).await;
                    (state, answer, took.as_secs_f64())
                }
            };
            if state == ToolState::Failed {
                let refused = self.refused.entry(format!("{name} {args}")).or_default();
                *refused += 1;
                if *refused >= REPEATS {
                    end = Some(End::Repeated {
                        message: format!(
                            "The same step failed {REPEATS} times: {}",
                            first_line(&answer.text)
                        ),
                    });
                }
            }
            if self.stop.is_set() {
                end = Some(End::Stopped);
            }
            let mut t = lock(&self.talk.inner);
            if let Some(turn) = t.chat.turn_mut(self.id)
                && let Some(Part::Tool(u)) = turn.parts.get_mut(at)
            {
                u.state = state;
                u.result = answer.text;
                u.pictures = answer.pictures;
                u.jobs = answer.jobs;
                u.preparation = answer.preparation;
                u.assets = answer.assets;
                u.seconds = seconds;
            }
            t.tell(Event::Changed);
            drop(t);
            self.talk.save();
        }
    }

    /// Calls a tool. The time is that of the work: it starts again when a question was answered, for the person may
    /// have taken minutes to.
    pub(super) async fn call(&mut self, name: &str, args: &Value) -> (ToolState, Answer, Duration) {
        self.calls += 1;
        self.talk.set_state(State::Tool);
        let shared = &self.talk.shared;
        let (doc, started, attached, ran) = {
            let t: &Inner = &lock(&self.talk.inner);
            let (attached, ran) = (t.chat.attached(), t.chat.runs());
            (t.doc.clone(), t.started.clone(), attached, ran)
        };
        let tools = Tools {
            engine: &shared.engine,
            api: &shared.api,
            stop: self.stop,
            said: &self.said,
            started: &started,
            doc: doc.clone(),
            turn: CoalesceKey::turn(self.id),
            sees: self.model.sees,
            access: &self.access,
            attached: &attached,
            ran: &ran,
        };
        let events = shared.api.subscribe();
        let work = tools.call(name, args);
        tokio::pin!(work);
        let mut shown = started.jobs().len();
        let (began, mut waited, mut asked) = (Instant::now(), Duration::ZERO, None);
        let answer = loop {
            tokio::select! {
                // An answer that is there counts, also when Stop came at the same moment.
                biased;
                answer = &mut work => break Some(answer),
                () = self.stop.wait() => break self.end_tool(&started, &mut work).await,
                Ok(event) = events.recv() => {
                    match &event {
                        EngineEvent::ApprovalRequested { req } if is_ours(&req.origin) => {
                            asked.get_or_insert_with(|| (req.id.clone(), Instant::now()));
                        }
                        EngineEvent::ApprovalResolved { id, .. } => {
                            let own = asked.take_if(|(asked, _)| asked == id);
                            waited += own.map_or(Duration::ZERO, |(_, a): (String, Instant)| a.elapsed());
                        }
                        _ => {}
                    }
                    self.question(event);
                    shown = self.show_runs(&started, shown);
                }
            }
        };
        // A "no" ends the tool before its event is read here.
        waited += asked.map_or(Duration::ZERO, |(_, a)| a.elapsed());
        let took = began.elapsed().saturating_sub(waited);
        let Some(answer) = answer else {
            return (ToolState::Stopped, not_done("the user stopped it"), took);
        };
        self.took(&answer, &doc);
        let state = match answer.failed {
            _ if self.stop.is_set() && answer.failed => ToolState::Stopped,
            true => ToolState::Failed,
            false => ToolState::Done,
        };
        (state, answer, took)
    }

    /// A run that a tool started is named on its line at once, not when the tool is done: its card shows it while it goes.
    fn show_runs(&self, started: &calls::Started, shown: usize) -> usize {
        let jobs = started.jobs();
        if jobs.len() == shown {
            return shown;
        }
        with_turn(self.talk, self.id, |t| {
            let earlier: Vec<String> = (t.parts.iter())
                .filter_map(|p| match p {
                    Part::Tool(u) if u.state != ToolState::Running => Some(u.jobs.clone()),
                    _ => None,
                })
                .flatten()
                .collect();
            let running = t.parts.iter_mut().rev().find_map(|p| match p {
                Part::Tool(u) if u.state == ToolState::Running => Some(u),
                _ => None,
            });
            if let Some(u) = running {
                let new = jobs.iter().map(|j| j.0.clone());
                u.jobs = new.filter(|j| !earlier.contains(j)).collect();
            }
        });
        jobs.len()
    }

    fn took(&self, answer: &Answer, doc: &DocId) {
        if answer.edited {
            self.talk.note_edit(self.id, doc);
        }
        if !answer.undo.is_empty() {
            self.talk.note_assets(self.id, &answer.undo);
        }
        if let Some(new) = &answer.moved {
            self.talk.move_to(new.clone());
        }
    }

    /// Stop while a tool works: its question is denied, its run and its download are cancelled, again and again until it
    /// has noticed, for it may have been just about to ask or to start.
    async fn end_tool(
        &self,
        started: &calls::Started,
        work: &mut (impl Future<Output = Answer> + Unpin),
    ) -> Option<Answer> {
        let engine = &self.talk.shared.engine;
        let until = Instant::now() + GRACE;
        let mut answer = None;
        while answer.is_none() && Instant::now() < until {
            started.end(engine).await;
            let soon = Duration::from_millis(40);
            answer = tokio::time::timeout(soon, &mut *work).await.ok();
        }
        started.end(engine).await;
        answer
    }

    /// A question of this tool is shown in the chat, until it is answered here or elsewhere.
    pub(super) fn question(&self, event: EngineEvent) {
        match event {
            EngineEvent::ApprovalRequested { req } if is_ours(&req.origin) => {
                self.talk.set_state(State::Question(Box::new(req)));
            }
            // Another program's question can be answered while this one waits.
            EngineEvent::ApprovalResolved { id, .. } => self.talk.answered(&id),
            _ => {}
        }
    }
}

/// Tokens an answer may take.
fn new_tokens(context: u32) -> u32 {
    context / 8
}

/// Tokens the conversation may take.
fn room(context: u32, new_tokens: u32, tools: &[Value]) -> usize {
    let tools: usize = tools.iter().map(context::tokens).sum();
    ((context - new_tokens) as usize).saturating_sub(tools)
}

fn asked(model: &Picked, messages: Vec<Value>, tools: &[Value], context: u32) -> StepRequest {
    let seed = uuid::Uuid::new_v4().as_u128() as u32;
    let params = json!({
        "model": model.file,
        "name": model.title,
        "picture_file": model.pictures,
        "messages": messages,
        "tools": tools,
        "context": context,
        "new_tokens": new_tokens(context),
        "thinking": model.thinking,
        "sampling": {"seed": seed},
    });
    let params = params.as_object().cloned().unwrap_or_default();
    StepRequest {
        params: params.into_iter().collect(),
        vram_bytes: model.vram_bytes,
        ..StepRequest::default()
    }
}

/// Loads the model and lets it read the chat so far, when nothing else is going on. A message sent meanwhile waits for
/// the rest of it, which it would have to do itself; a run does not.
pub(super) async fn prepare(talk: &Talk) {
    let shared = &talk.shared;
    let Ok(_turn) = shared.turn.try_lock() else {
        return;
    };
    let busy = |s: JobStatus| !graft_mcp::wait::is_terminal(s);
    if shared
        .engine
        .runtime()
        .jobs()
        .iter()
        .any(|j| busy(j.status))
    {
        return;
    }
    let Ok(model) = shared.pick().await else {
        return;
    };
    // A program of another vendor is not started before there is a message for it.
    if model.agent.is_some() {
        return;
    }
    let (chat, first) = {
        let t = lock(&talk.inner);
        (t.chat.clone(), t.first)
    };
    let tools = definitions();
    let messages = context::messages(
        &chat,
        None,
        first,
        room(model.context, new_tokens(model.context), &tools),
    );
    let mut step = shared.steps.run_step(StepRequest {
        entry: PREPARE.into(),
        ..asked(&model, messages.list, &tools, model.context)
    });
    *lock(&shared.preparing) = Some(step.stopper());
    while let Some(event) = step.next().await {
        // A run came: it goes first, and the next letter or the message starts this again.
        if event.is_last() || matches!(event, StepEvent::Waiting) {
            break;
        }
    }
    *lock(&shared.preparing) = None;
}

/// How many parts belong to finished steps: up to the last call that has its arguments, or the last message that was read.
fn finished(parts: &[Part]) -> usize {
    let whole = |p: &Part| match p {
        Part::Tool(u) => !u.arguments.is_null() && u.title.is_empty(),
        Part::Said(s) => s.is_read(),
        _ => false,
    };
    parts.iter().rposition(whole).map_or(0, |at| at + 1)
}

fn not_done(why: &str) -> Answer {
    Answer {
        text: format!("Not done: {why}."),
        failed: true,
        ..Answer::default()
    }
}

fn first_line(text: &str) -> &str {
    text.lines().next().unwrap_or_default()
}

fn failure(e: ErrorInfo) -> Failure {
    let help = match e.kind {
        ErrorKind::OutOfMemory => Help::SmallerModel,
        ErrorKind::ModelLoad | ErrorKind::Unsupported => Help::ChooseModel,
        ErrorKind::Dependency => Help::SetUp,
        _ => Help::TryAgain,
    };
    Failure {
        help,
        message: match e.kind {
            ErrorKind::WorkerCrashed => "The assistant stopped".into(),
            _ => e.message,
        },
        detail: e.detail,
    }
}
