//! The talk about one workflow: what the window shows of it, and what the user can do.

use super::{Shared, calls, lock, stop::Stop, turn};
use crate::{
    chats::{Chat, Draft, End, Entry, Head, Part, ToolState, Turn},
    models::{self, Choice},
    outside::Agent,
};
use graft_core::{
    ApprovalDecision, ApprovalRequest, DocId, LocalEngine,
    graph::{CoalesceKey, TurnEdits},
    types::{Asset, AssetId, AssetUndo},
};
use graft_mcp::assets::{Access, Reader};
use std::sync::{Arc, Mutex};

/// What the assistant does right now.
#[derive(Clone, Debug, Default)]
pub enum State {
    /// The user's turn. How the last one ended is its `end`.
    #[default]
    Idle,
    /// A turn in another workflow goes first.
    Queued,
    /// A run has the card: "Waiting for the run to finish".
    WaitingForRun,
    /// The model is loaded: parts done, of how many (0: not known yet).
    Loading {
        done: u32,
        of: u32,
    },
    /// It reads the conversation, or looks at pictures.
    Reading {
        done: u32,
        of: u32,
    },
    Thinking,
    Writing,
    /// A tool works; its line in the chat says which.
    Tool,
    /// The tool waits for the user's answer: [`Talk::answer`].
    Question(Box<ApprovalRequest>),
    /// Stop was pressed; under a second.
    Stopping,
}

impl PartialEq for State {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Question(a), Self::Question(b)) => a.id == b.id,
            (Self::Loading { done: a, of: b }, Self::Loading { done: c, of: d })
            | (Self::Reading { done: a, of: b }, Self::Reading { done: c, of: d }) => {
                (a, b) == (c, d)
            }
            (a, b) => std::mem::discriminant(a) == std::mem::discriminant(b),
        }
    }
}

/// What changed since the last event.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    State(State),
    /// Text was added to the last part of this turn (`Text`, or `Thinking` when `thinking`); it is in the snapshot already.
    Text {
        turn: String,
        thinking: bool,
        text: String,
    },
    /// Anything else in the chat: take a new snapshot.
    Changed,
    /// A template was opened and the talk goes on there: show this document.
    Moved(DocId),
}

/// The talk as it is now.
#[derive(Clone, Debug)]
pub struct Snapshot {
    pub doc: DocId,
    pub chat: Chat,
    pub state: State,
    /// Written while a turn went on; sent when it has answered.
    pub next: Option<Draft>,
    /// Turns before this one are no longer read: the line "Earlier messages are no longer read" stands there. 0: all are.
    pub first_read: usize,
    /// The chat is of a workflow that is not open (its file is gone, or it was never saved): it is shown and cannot go
    /// on until [`Talk::continue_here`] links it to `doc`.
    pub read_only: bool,
}

pub(super) struct Inner {
    pub doc: DocId,
    pub chat: Chat,
    /// See [`Snapshot::read_only`].
    read_only: bool,
    state: State,
    next: Option<Draft>,
    pub first: usize,
    /// Tokens the last step could use, when that was less than asked.
    pub context: Option<u32>,
    stop: Option<Arc<Stop>>,
    pub started: Arc<calls::Started>,
    /// What the user let the model on this PC (`None`) and each program of another vendor see of their assets, in this
    /// chat and until it is closed.
    access: Vec<(Option<Agent>, Arc<Access>)>,
    /// The chat was deleted: it is not written again.
    deleted: bool,
    listeners: Vec<async_channel::Sender<Event>>,
}

/// One chat: what the window shows of it, and what the user can do. [`crate::Assistant::talk`] gives the one a workflow
/// shows; another chat goes on by itself while it answers. Cheap to clone; all clones are the same talk.
#[derive(Clone)]
pub struct Talk {
    pub(super) shared: Arc<Shared>,
    pub(super) inner: Arc<Mutex<Inner>>,
    /// Held while the chat is written to its file, so that `inner` is not: the window reads that one for every frame.
    saving: Arc<Mutex<()>>,
}

impl std::fmt::Debug for Talk {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Talk").field(&self.chat_id()).finish()
    }
}

impl PartialEq for Talk {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
}

impl Talk {
    /// A talk of this chat in this document. One of another workflow is read-only there.
    pub(super) fn new(shared: Arc<Shared>, doc: DocId, chat: Chat) -> Self {
        let read_only = about(&shared, &doc).is_none_or(|a| a.graph != chat.head.graph);
        let inner = Inner {
            doc,
            chat,
            read_only,
            state: State::Idle,
            next: None,
            first: 0,
            context: None,
            stop: None,
            started: Arc::default(),
            access: Vec::new(),
            deleted: false,
            listeners: Vec::new(),
        };
        Self {
            shared,
            inner: Arc::new(Mutex::new(inner)),
            saving: Arc::default(),
        }
    }

    pub fn doc(&self) -> DocId {
        lock(&self.inner).doc.clone()
    }

    pub fn chat_id(&self) -> String {
        lock(&self.inner).chat.head.id.clone()
    }

    /// What it does now.
    pub fn state(&self) -> State {
        lock(&self.inner).state.clone()
    }

    /// What the list of chats shows of it, as it is now.
    pub fn head(&self) -> Head {
        lock(&self.inner).chat.head.clone()
    }

    pub fn is_running(&self) -> bool {
        lock(&self.inner).stop.is_some()
    }

    pub fn snapshot(&self) -> Snapshot {
        let t = lock(&self.inner);
        Snapshot {
            doc: t.doc.clone(),
            chat: t.chat.clone(),
            state: t.state.clone(),
            next: t.next.clone(),
            first_read: t.first,
            read_only: t.read_only,
        }
    }

    /// Everything from now on. Take the snapshot after this.
    pub fn events(&self) -> async_channel::Receiver<Event> {
        let (tx, rx) = async_channel::unbounded();
        lock(&self.inner).listeners.push(tx);
        rx
    }

    /// Sends a message. While a turn goes on it waits for the answer, and replaces one that waits already. Nothing
    /// happens in a read-only chat.
    pub fn send(&self, draft: Draft) {
        let mut t = lock(&self.inner);
        if t.read_only || t.deleted {
            return;
        }
        if t.stop.is_some() {
            t.next = Some(draft);
            t.tell(Event::Changed);
            return;
        }
        let id = uuid::Uuid::now_v7().to_string();
        t.chat.entries.push(Entry::Turn(Turn {
            id: id.clone(),
            draft,
            ..Turn::default()
        }));
        self.start(t, id);
    }

    /// The user began to write: the model is loaded and reads the chat, so that the answer comes sooner. Call it once, at the
    /// first letter. Nothing happens while a run or a turn goes on, or without a model; a failure shows with the message.
    pub fn prepare(&self) {
        let me = self.clone();
        let handle = self.shared.engine.handle();
        handle.spawn(async move { turn::prepare(&me).await });
    }

    /// Takes the waiting message back, into the box.
    pub fn take_next(&self) -> Option<Draft> {
        let mut t = lock(&self.inner);
        let next = t.next.take();
        if next.is_some() {
            t.tell(Event::Changed);
        }
        next
    }

    /// Goes on with the last turn from where it ended: "Continue" after a limit or Stop, "Try again" after a failure.
    /// What it wrote stays.
    pub fn go_on(&self) {
        let mut t = lock(&self.inner);
        if t.stop.is_some() || t.read_only || t.deleted {
            return;
        }
        let Some(turn) = t.last_turn() else { return };
        if matches!(turn.end, None | Some(End::Answered)) {
            return;
        }
        turn.end = None;
        let id = turn.id.clone();
        self.start(t, id);
    }

    /// Asks again from one of the user's messages, changed or as it was: that turn and all after it leave the chat. What
    /// they changed in the workflow stays (it has its Undo). `false` while a turn goes on.
    pub fn edit(&self, turn: &str, draft: Draft) -> bool {
        let mut t = lock(&self.inner);
        if t.stop.is_some() || t.read_only || t.deleted {
            return false;
        }
        let at = |e: &Entry| matches!(e, Entry::Turn(t) if t.id == turn);
        let Some(at) = t.chat.entries.iter().position(at) else {
            return false;
        };
        t.chat.entries.truncate(at);
        t.first = 0;
        drop(t);
        self.send(draft);
        true
    }

    /// Ends the turn, whatever it does: the model, a tool, a question, its run and its download. Under a second.
    pub fn stop(&self) {
        let (stop, started) = {
            let mut t = lock(&self.inner);
            let Some(stop) = t.stop.clone() else { return };
            t.set_state(State::Stopping);
            (stop, t.started.clone())
        };
        stop.set();
        let engine = self.shared.engine.clone();
        let handle = engine.handle().clone();
        handle.spawn(async move { started.end(&engine).await });
    }

    /// The user's answer to [`State::Question`].
    pub fn answer(&self, question: &str, allow: bool, remember: bool) {
        let decision = match allow {
            true => ApprovalDecision::Approved { remember },
            false => ApprovalDecision::Denied {
                reason: Some("the user said not now".into()),
            },
        };
        self.shared.engine.resolve_approval(question, decision);
    }

    /// Download all: the answer to the question of `prepare_workflow` ([`graft_core::PreparePlan::asked`]), with the rows
    /// the user left out and the files taken in place of others, as `(plugin, model)`. Not now is [`Self::answer`].
    pub fn answer_list(
        &self,
        question: &str,
        skip: Vec<(String, String)>,
        instead: Vec<(String, String)>,
    ) {
        self.shared
            .engine
            .answer_preparation(question, skip, instead);
    }

    /// Where the edits of a turn are: `Newest` (Undo), `Undone` (Redo), `Older` (grey: the user changed the workflow after
    /// it), `None`.
    pub fn edits(&self, turn: &str) -> TurnEdits {
        let engine = &self.shared.engine;
        let graph = match self.edited(turn).pop() {
            Some(doc) => engine.turn_edits(&doc, &CoalesceKey::turn(turn)),
            None => TurnEdits::None,
        };
        // What was done to assets goes back also when the workflow went on, unless nothing of it can.
        match graph {
            TurnEdits::Newest | TurnEdits::Undone => graph,
            _ => match lock(&self.shared.assets).get(turn) {
                None => graph,
                Some(a) if a.undone => TurnEdits::Undone,
                Some(a) if a.chains().iter().any(|c| is_newest(engine, c)) => TurnEdits::Newest,
                Some(_) => TurnEdits::Older,
            },
        }
    }

    /// Takes a turn's edits back, in every workflow and every asset it changed. An asset somebody changed since stays as
    /// it is: the sentence says which.
    pub fn undo(&self, turn: &str) -> Option<String> {
        for doc in self.edited(turn).iter().rev() {
            let _ = self.shared.engine.undo_turn(doc, &CoalesceKey::turn(turn));
        }
        self.turn_assets(turn, true)
    }

    pub fn redo(&self, turn: &str) -> Option<String> {
        for doc in &self.edited(turn) {
            let _ = self.shared.engine.redo_turn(doc, &CoalesceKey::turn(turn));
        }
        self.turn_assets(turn, false)
    }

    /// Takes the changes of assets back, or that back again: an Undo is a change with an Undo of its own.
    fn turn_assets(&self, turn: &str, undone: bool) -> Option<String> {
        let engine = &self.shared.engine;
        let mut all = lock(&self.shared.assets);
        let mine = all.get_mut(turn).filter(|a| a.undone != undone)?;
        let (mut back, mut stay) = (Vec::new(), Vec::new());
        for chain in mine.chains().into_iter().rev() {
            match engine.undo_assets(chain.clone()) {
                Ok(done) => back.extend(done.into_iter().filter_map(|c| c.undo)),
                Err(e) => {
                    let asset = engine.asset_library().get(&chain[0].id);
                    stay.push(match asset {
                        Some(a) if !is_newest(engine, &chain) => {
                            format!("@{} was changed since, so it stays as it is.", a.name)
                        }
                        _ => format!("An asset stays as it is: {e}"),
                    });
                }
            }
        }
        if !back.is_empty() {
            back.reverse();
            *mine = TurnAssets {
                changes: back,
                undone,
            };
        }
        (!stay.is_empty()).then(|| stay.join(" "))
    }

    /// Whether what this turn did to the asset can still be taken back on its own.
    pub fn asset_undo(&self, turn: &str, id: &AssetId) -> bool {
        let all = lock(&self.shared.assets);
        (all.get(turn)).is_some_and(|a| !a.undone && a.changes.iter().any(|u| u.id == *id))
    }

    /// Takes back what the turn did to one asset and leaves the rest of it: the card's Undo. The sentence when it
    /// stays, because it was changed since.
    pub fn undo_asset(&self, turn: &str, id: &AssetId) -> Option<String> {
        let engine = &self.shared.engine;
        let mut all = lock(&self.shared.assets);
        let mine = all.get_mut(turn).filter(|a| !a.undone)?;
        let chain = mine.chains().into_iter().find(|c| c[0].id == *id)?;
        match engine.undo_assets(chain.clone()) {
            Ok(_) => {
                mine.changes.retain(|u| u.id != *id);
                // Nothing of the turn's assets is left to take back or to redo.
                if mine.changes.is_empty() {
                    all.remove(turn);
                }
                None
            }
            Err(e) => Some(match engine.asset_library().get(id) {
                Some(a) if !is_newest(engine, &chain) => {
                    format!("@{} was changed since, so it stays as it is.", a.name)
                }
                _ => format!("The asset stays as it is: {e}"),
            }),
        }
    }

    /// The turn changed assets.
    pub(super) fn note_assets(&self, turn: &str, undo: &[AssetUndo]) {
        lock(&self.shared.assets)
            .entry(turn.to_owned())
            .or_default()
            .changes
            .extend_from_slice(undo);
        self.count_edit(turn);
    }

    /// What this model or program may see of the user's assets, in this chat.
    pub(super) fn access(&self, agent: Option<Agent>) -> Arc<Access> {
        let mut t = lock(&self.inner);
        if let Some((_, access)) = t.access.iter().find(|(a, _)| *a == agent) {
            return access.clone();
        }
        let access = Arc::new(Access::new(match agent {
            None => Reader::Here,
            Some(agent) => Reader::Program {
                name: agent.title().into(),
                company: agent.company().into(),
            },
        }));
        t.access.push((agent, access.clone()));
        access
    }

    /// The vendor a message to it goes to, and the assets it names with @. `None` while the model on this PC answers, or
    /// without a name.
    pub fn sent_with(&self, text: &str) -> Option<(&'static str, Vec<Asset>)> {
        let Choice::Outside(agent) = *lock(&self.shared.choice) else {
            return None;
        };
        let assets = turn::named_assets(&self.shared.engine, text);
        (!assets.is_empty()).then(|| (agent.company(), assets))
    }

    /// What goes to another vendor with this text because it names assets, for the box before it is sent: "The names,
    /// types, labels and descriptions of @mira and @harbour go to Anthropic with this message." Only names while the
    /// model on this PC answers: `None`.
    pub fn goes_with(&self, text: &str) -> Option<String> {
        let Choice::Outside(agent) = *lock(&self.shared.choice) else {
            return None;
        };
        let assets = turn::named_assets(&self.shared.engine, text);
        let names: Vec<String> = assets.iter().map(|a| format!("@{}", a.name)).collect();
        let (last, rest) = names.split_last()?;
        let company = agent.company();
        Some(match rest {
            [] => format!(
                "The name, type, labels and description of {last} go to {company} with this message."
            ),
            rest => format!(
                "The names, types, labels and descriptions of {} and {last} go to {company} with this message.",
                rest.join(", ")
            ),
        })
    }

    fn edited(&self, turn: &str) -> Vec<DocId> {
        lock(&self.shared.edited)
            .get(turn)
            .cloned()
            .unwrap_or_default()
    }

    /// "Continue in this workflow": a read-only chat becomes one of the workflow it is shown in. Its head gets that
    /// workflow's id, title and file, and is written; what was said stays as it was.
    pub fn continue_here(&self) -> std::io::Result<()> {
        let doc = self.doc();
        let Some(about) = about(&self.shared, &doc) else {
            return Err(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "the workflow is not open",
            ));
        };
        {
            let mut t = lock(&self.inner);
            if !t.read_only || t.deleted {
                return Ok(());
            }
            t.chat.head.graph = about.graph;
            t.chat.head.workflow = about.title;
            t.chat.head.path = about.path;
            t.read_only = false;
            t.tell(Event::Changed);
        }
        self.write()
    }

    pub(super) fn rename(&self, title: &str) -> std::io::Result<()> {
        let mut t = lock(&self.inner);
        t.chat.head.title = title.trim().to_owned();
        t.tell(Event::Changed);
        drop(t);
        self.write()
    }

    /// The app uses another model now.
    pub(super) fn switched(&self) {
        self.stop();
        // The line belongs here, also when the user writes on before the model's name is known.
        let at = lock(&self.inner).chat.entries.len();
        let me = self.clone();
        self.shared.engine.handle().spawn(async move {
            let title = match me.shared.pick().await {
                Ok(model) => model.title.clone(),
                // Not here yet: the line names it all the same.
                Err(_) => match &*lock(&me.shared.choice) {
                    Choice::Listed(id) => models::model(id).map_or(id.clone(), |m| m.title.clone()),
                    _ => return,
                },
            };
            let mut t = lock(&me.inner);
            let entries = &mut t.chat.entries;
            // Nothing was said before it, or the chat is another one by now.
            if at == 0 || at > entries.len() {
                return;
            }
            let line = Entry::Switched { model: title };
            // Switched twice with nothing said in between: one line.
            match &mut entries[at - 1] {
                last @ Entry::Switched { .. } => *last = line,
                Entry::Turn(_) => entries.insert(at, line),
            }
            t.first = 0;
            t.context = None;
            t.tell(Event::Changed);
            drop(t);
            me.save();
        });
    }

    fn start(&self, mut t: std::sync::MutexGuard<'_, Inner>, id: String) {
        let stop = Arc::new(Stop::default());
        t.stop = Some(stop.clone());
        t.started = Arc::default();
        t.set_state(State::Queued);
        t.tell(Event::Changed);
        drop(t);
        let me = self.clone();
        self.shared.engine.handle().spawn(async move {
            me.save();
            let end = turn::run(&me, &id, &stop).await;
            me.ended(&id, end);
        });
    }

    fn ended(&self, id: &str, end: End) {
        let mut t = lock(&self.inner);
        let answered = end == End::Answered;
        if let Some(turn) = t.chat.turn_mut(id) {
            turn.parts
                .retain(|p| !matches!(p, Part::Tool(u) if u.state == ToolState::Writing));
            turn.end = Some(end);
        }
        drop(t);
        // Who sees that the turn is over finds it in its file.
        self.save();
        let mut t = lock(&self.inner);
        t.stop = None;
        t.set_state(State::Idle);
        t.tell(Event::Changed);
        if t.deleted {
            t.next = None;
            return;
        }
        // After a Stop or a failure the waiting message stays where the user can see and take it.
        let next = answered.then(|| t.next.take()).flatten();
        drop(t);
        if let Some(next) = next {
            self.send(next);
        }
    }

    /// The chat is deleted: it is never written again, and a turn that goes on is stopped.
    pub(super) fn forget_chat(&self) {
        let running = {
            // What is being written now is written before it is deleted.
            let _saving = lock(&self.saving);
            let mut t = lock(&self.inner);
            t.deleted = true;
            t.tell(Event::Changed);
            t.stop.is_some()
        };
        if running {
            self.stop();
        }
    }

    pub(super) fn is_deleted(&self) -> bool {
        lock(&self.inner).deleted
    }

    /// A talk that still answers in a workflow that was closed goes on in this one, which has opened its chat again.
    pub(super) fn rebind(&self, doc: &DocId) {
        let read_only = about(&self.shared, doc);
        let mut t = lock(&self.inner);
        t.read_only = read_only.is_none_or(|a| a.graph != t.chat.head.graph);
        t.doc = doc.clone();
    }

    pub(super) fn save(&self) {
        if let Err(e) = self.write() {
            tracing::warn!("the chat was not saved: {e}");
        }
    }

    fn write(&self) -> std::io::Result<()> {
        let _saving = lock(&self.saving);
        let (mut chat, doc, read_only) = {
            let t = lock(&self.inner);
            if t.deleted {
                return Ok(());
            }
            (t.chat.clone(), t.doc.clone(), t.read_only)
        };
        // The link to the workflow: its title and its file as they are now, to open it from the list.
        let now = about(&self.shared, &doc).filter(|a| !read_only && a.graph == chat.head.graph);
        if let Some(now) = now {
            chat.head.workflow = now.title;
            chat.head.path = now.path;
        }
        self.shared.chats.save(&mut chat)?;
        let mut t = lock(&self.inner);
        if t.chat.head.id == chat.head.id {
            t.chat.head.updated = chat.head.updated;
            t.chat.head.workflow = chat.head.workflow;
            t.chat.head.path = chat.head.path;
            if t.chat.head.title.is_empty() {
                t.chat.head.title = chat.head.title;
            }
        }
        Ok(())
    }

    pub(super) fn set_state(&self, state: State) {
        lock(&self.inner).set_state(state);
    }

    /// The turn now also edited this document.
    pub(super) fn note_edit(&self, turn: &str, doc: &DocId) {
        {
            let mut edited = lock(&self.shared.edited);
            let docs = edited.entry(turn.to_owned()).or_default();
            if !docs.contains(doc) {
                docs.push(doc.clone());
            }
        }
        self.count_edit(turn);
    }

    fn count_edit(&self, turn: &str) {
        let mut t = lock(&self.inner);
        if let Some(turn) = t.chat.turn_mut(turn) {
            turn.changes += 1;
        }
    }

    /// The chat goes to another document with the turn it is in: that one shows it from now on.
    pub(super) fn move_to(&self, doc: DocId) {
        let about = about(&self.shared, &doc);
        let was = {
            let mut t = lock(&self.inner);
            if let Some(about) = about {
                t.chat.head.graph = about.graph;
                t.chat.head.workflow = about.title;
                t.chat.head.path = about.path;
            }
            t.read_only = false;
            std::mem::replace(&mut t.doc, doc.clone())
        };
        super::moved(&self.shared, self, &was, &doc);
        lock(&self.inner).tell(Event::Moved(doc));
    }
}

/// What a chat knows of an open document.
pub(super) struct About {
    /// The id inside the workflow's file.
    pub graph: String,
    pub title: String,
    /// None: never saved.
    pub path: Option<std::path::PathBuf>,
}

pub(super) fn about(shared: &Shared, doc: &DocId) -> Option<About> {
    shared.engine.with_session(doc, |s| {
        let graph = s.snapshot();
        let path = s.path().cloned();
        // As its tab says it: a saved workflow by its file's name.
        let named = path.as_deref().and_then(graft_core::types::docfile::stem);
        About {
            graph: graph.id.clone(),
            title: named.unwrap_or_else(|| graph.meta.title.clone()),
            path,
        }
    })
}

/// What a turn did to assets, and whether that is taken back now.
#[derive(Default)]
pub(super) struct TurnAssets {
    changes: Vec<AssetUndo>,
    undone: bool,
}

impl TurnAssets {
    /// The changes of each asset, in the order they were made.
    fn chains(&self) -> Vec<Vec<AssetUndo>> {
        let mut out: Vec<Vec<AssetUndo>> = Vec::new();
        for u in &self.changes {
            match out.iter_mut().find(|c| c[0].id == u.id) {
                Some(chain) => chain.push(u.clone()),
                None => out.push(vec![u.clone()]),
            }
        }
        out
    }
}

/// Nobody has changed the asset since.
fn is_newest(engine: &LocalEngine, chain: &[AssetUndo]) -> bool {
    let now = chain
        .last()
        .map(|u| (engine.asset_library().get(&u.id), u.rev));
    matches!(now, Some((Some(a), rev)) if a.rev == rev)
}

impl Inner {
    pub fn tell(&mut self, event: Event) {
        self.listeners.retain(|l| l.try_send(event.clone()).is_ok());
    }

    pub fn set_state(&mut self, state: State) {
        // Nothing but the end follows Stop.
        if self.state == state || self.state == State::Stopping && state != State::Idle {
            return;
        }
        self.state = state.clone();
        self.tell(Event::State(state));
    }

    fn last_turn(&mut self) -> Option<&mut Turn> {
        self.chat.entries.iter_mut().rev().find_map(|e| match e {
            Entry::Turn(t) => Some(t),
            Entry::Switched { .. } => None,
        })
    }
}
