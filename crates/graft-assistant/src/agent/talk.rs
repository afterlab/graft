//! The talk about one workflow: what the window shows of it, and what the user can do.

use super::{Shared, calls, lock, stop::Stop, turn};
use crate::{
    chats::{Chat, Draft, End, Entry, Part, ToolState, Turn},
    models::{self, Choice},
};
use graft_core::{
    ApprovalDecision, ApprovalRequest, DocId,
    graph::{CoalesceKey, TurnEdits},
};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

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
}

pub(super) struct Inner {
    pub doc: DocId,
    pub chat: Chat,
    state: State,
    next: Option<Draft>,
    pub first: usize,
    /// Tokens the last step could use, when that was less than asked.
    pub context: Option<u32>,
    stop: Option<Arc<Stop>>,
    pub started: Arc<calls::Started>,
    /// The chat was deleted while a turn went on: it is not written again, and a new one follows.
    deleted: bool,
    /// The documents each turn edited, in the order it came to them.
    edited: BTreeMap<String, Vec<DocId>>,
    listeners: Vec<async_channel::Sender<Event>>,
}

/// Cheap to clone; all clones are the same talk.
#[derive(Clone)]
pub struct Talk {
    pub(super) shared: Arc<Shared>,
    pub(super) inner: Arc<Mutex<Inner>>,
    /// Held while the chat is written to its file, so that `inner` is not: the window reads that one for every frame.
    saving: Arc<Mutex<()>>,
}

impl Talk {
    pub(super) fn open(shared: Arc<Shared>, doc: DocId) -> Option<Self> {
        let (graph, title) = about(&shared, &doc)?;
        let stored = shared.chats.latest(&graph);
        let chat = stored.unwrap_or_else(|| shared.chats.start(&graph, &title, None));
        let inner = Inner {
            doc,
            chat,
            state: State::Idle,
            next: None,
            first: 0,
            context: None,
            stop: None,
            started: Arc::default(),
            deleted: false,
            edited: BTreeMap::new(),
            listeners: Vec::new(),
        };
        Some(Self {
            shared,
            inner: Arc::new(Mutex::new(inner)),
            saving: Arc::default(),
        })
    }

    pub fn doc(&self) -> DocId {
        lock(&self.inner).doc.clone()
    }

    pub fn chat_id(&self) -> String {
        lock(&self.inner).chat.head.id.clone()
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
        }
    }

    /// Everything from now on. Take the snapshot after this.
    pub fn events(&self) -> async_channel::Receiver<Event> {
        let (tx, rx) = async_channel::unbounded();
        lock(&self.inner).listeners.push(tx);
        rx
    }

    /// Sends a message. While a turn goes on it waits for the answer, and replaces one that waits already.
    pub fn send(&self, draft: Draft) {
        let mut t = lock(&self.inner);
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
        if t.stop.is_some() {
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
        if t.stop.is_some() {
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
        let Some(doc) = self.edited(turn).pop() else {
            return TurnEdits::None;
        };
        self.shared
            .engine
            .turn_edits(&doc, &CoalesceKey::turn(turn))
    }

    /// Takes a turn's edits back, in every workflow it changed.
    pub fn undo(&self, turn: &str) {
        for doc in self.edited(turn).iter().rev() {
            let _ = self.shared.engine.undo_turn(doc, &CoalesceKey::turn(turn));
        }
    }

    pub fn redo(&self, turn: &str) {
        for doc in &self.edited(turn) {
            let _ = self.shared.engine.redo_turn(doc, &CoalesceKey::turn(turn));
        }
    }

    fn edited(&self, turn: &str) -> Vec<DocId> {
        lock(&self.inner)
            .edited
            .get(turn)
            .cloned()
            .unwrap_or_default()
    }

    /// An empty chat about this workflow; the old one stays in the list. `false` while a turn goes on.
    pub fn new_chat(&self) -> bool {
        let Some((graph, title)) = about(&self.shared, &self.doc()) else {
            return false;
        };
        self.show(self.shared.chats.start(&graph, &title, None))
    }

    /// A stored chat of this workflow. One of another workflow is shown in that one's talk: open its `path` first.
    pub fn open_chat(&self, id: &str) -> std::io::Result<bool> {
        let chat = self.shared.chats.load(id)?;
        Ok(self.show(chat))
    }

    fn show(&self, chat: Chat) -> bool {
        let mut t = lock(&self.inner);
        // A turn that is being stopped still writes into its chat.
        if t.stop.is_some() {
            return false;
        }
        t.chat = chat;
        t.first = 0;
        t.next = None;
        t.tell(Event::Changed);
        true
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
        if std::mem::take(&mut t.deleted) {
            drop(t);
            self.new_chat();
            return;
        }
        // After a Stop or a failure the waiting message stays where the user can see and take it.
        let next = answered.then(|| t.next.take()).flatten();
        drop(t);
        if let Some(next) = next {
            self.send(next);
        }
    }

    /// The chat shown here is deleted: a new one takes its place, after the turn when one goes on.
    pub(super) fn forget_chat(&self) {
        let running = {
            // What is being written now is written before it is deleted.
            let _saving = lock(&self.saving);
            let mut t = lock(&self.inner);
            t.deleted = t.stop.is_some();
            t.deleted
        };
        match running {
            true => self.stop(),
            false => drop(self.new_chat()),
        }
    }

    pub(super) fn save(&self) {
        if let Err(e) = self.write() {
            tracing::warn!("the chat was not saved: {e}");
        }
    }

    fn write(&self) -> std::io::Result<()> {
        let _saving = lock(&self.saving);
        let mut chat = {
            let t = lock(&self.inner);
            if t.deleted {
                return Ok(());
            }
            t.chat.clone()
        };
        self.shared.chats.save(&mut chat)?;
        let mut t = lock(&self.inner);
        if t.chat.head.id == chat.head.id {
            t.chat.head.updated = chat.head.updated;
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
        let mut t = lock(&self.inner);
        let docs = t.edited.entry(turn.to_owned()).or_default();
        if !docs.contains(doc) {
            docs.push(doc.clone());
        }
        if let Some(turn) = t.chat.turn_mut(turn) {
            turn.changes += 1;
        }
    }

    /// The chat goes to another document with the turn it is in.
    pub(super) fn move_to(&self, doc: DocId) {
        let about = about(&self.shared, &doc);
        let mut t = lock(&self.inner);
        if let Some((graph, title)) = about {
            t.chat.head.graph = graph;
            t.chat.head.workflow = title;
            t.chat.head.path = None;
        }
        t.doc = doc.clone();
        t.tell(Event::Moved(doc));
    }
}

/// The graph id and the title of an open document.
pub(super) fn about(shared: &Shared, doc: &DocId) -> Option<(String, String)> {
    shared.engine.with_session(doc, |s| {
        let graph = s.snapshot();
        (graph.id.clone(), graph.meta.title.clone())
    })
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
