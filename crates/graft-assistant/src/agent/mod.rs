//! The assistant at work: [`Assistant`] is there once in the app, a [`Talk`] belongs to each open workflow. The crate's own
//! documentation says how a window uses them.

mod calls;
mod describe;
mod more;
mod outside;
mod runs;
mod seldom;
mod stop;
mod talk;
mod tools;
mod turn;
mod views;

pub use describe::{Describing, NoWords, Words};
pub use more::{DOOR, MORE};
pub(crate) use more::{definition as seldom_definition, opened, written as behind_the_door};
pub use talk::{Event, Snapshot, State, Talk};
pub use tools::{EDIT_OPS, MORE_OPS, TOOLS, definitions};

use crate::{
    chats::{Chats, Head},
    fake::Fake,
    models::{self, Choice, Pc, Picked},
    outside::Agents,
};
use graft_core::{DocId, EngineApi, LocalEngine, StepRunner};
use std::{
    collections::{BTreeMap, HashMap},
    sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError, Weak},
    time::Duration,
};

/// How far one turn goes before it asks "Continue?".
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub calls: u32,
    /// Time of the model alone: waiting for a run, a download or an answer does not count.
    pub model_time: Duration,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            calls: 20,
            model_time: Duration::from_secs(300),
        }
    }
}

type Picker = Box<dyn Fn(&Choice, &Pc) -> Result<Arc<Picked>, String> + Send + Sync>;

struct Shared {
    engine: Arc<LocalEngine>,
    api: Arc<dyn EngineApi>,
    steps: Arc<dyn StepRunner>,
    picker: Picker,
    limits: Limits,
    chats: Chats,
    pc: OnceLock<Pc>,
    choice: Mutex<Choice>,
    talks: Mutex<Talks>,
    /// The documents each turn edited, in the order it came to them: Undo of a turn, in whatever chat is shown.
    edited: Mutex<BTreeMap<String, Vec<DocId>>>,
    /// What each turn did to assets, for the same Undo.
    assets: Mutex<BTreeMap<String, talk::TurnAssets>>,
    /// One turn at a time, in the order they came: there is one model.
    turn: tokio::sync::Mutex<()>,
    /// The model is being loaded ahead of a message ([`Talk::prepare`]).
    preparing: Mutex<Option<graft_core::StepStop>>,
    /// The user's own Claude Code and Codex.
    outside: Agents,
    /// Those of them that wait for the next message of their chat, the newest last; at most [`outside::LIVE`].
    live: Mutex<Vec<outside::Live>>,
}

/// The talks there are.
#[derive(Default)]
struct Talks {
    /// Every talk that is shown or still answers.
    all: Vec<Talk>,
    /// The chat each open workflow shows.
    shown: HashMap<DocId, Talk>,
}

impl Talks {
    /// This workflow shows this chat now. A talk that is neither shown nor answering goes.
    fn show(&mut self, doc: &DocId, talk: &Talk) {
        self.shown.insert(doc.clone(), talk.clone());
        if !self.all.contains(talk) {
            self.all.push(talk.clone());
        }
        self.tidy(|_| true);
    }

    /// `open`: whether a document is still open.
    fn tidy(&mut self, open: impl Fn(&DocId) -> bool) {
        self.shown.retain(|doc, t| open(doc) || t.is_running());
        let shown = &self.shown;
        self.all
            .retain(|t| t.is_running() || shown.values().any(|s| s == t));
    }

    fn of_chat(&self, id: &str) -> Option<Talk> {
        self.all.iter().find(|t| t.chat_id() == id).cloned()
    }
}

/// A talk went on to another document with its turn: it is that one's chat now, and the one it left gets its newest
/// other chat (or a new one) when it is shown next.
fn moved(shared: &Shared, talk: &Talk, from: &DocId, to: &DocId) {
    let mut talks = lock(&shared.talks);
    if talks.shown.get(from) == Some(talk) {
        talks.shown.remove(from);
    }
    talks.show(to, talk);
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Shared {
    /// What this PC has, looked up once.
    async fn pc(self: &Arc<Self>) -> Pc {
        let me = self.clone();
        let look = tokio::task::spawn_blocking(move || me.pc.get_or_init(Pc::look).clone());
        look.await.unwrap_or_default()
    }

    /// The model to ask now. Reads a file's header, so not on the window's thread.
    async fn pick(self: &Arc<Self>) -> Result<Arc<Picked>, String> {
        let (me, pc) = (self.clone(), self.pc().await);
        let choice = lock(&self.choice).clone();
        let picked = tokio::task::spawn_blocking(move || (me.picker)(&choice, &pc));
        picked.await.unwrap_or_else(|e| Err(e.to_string()))
    }
}

fn script(choice: &Choice, _: &Pc) -> Result<Arc<Picked>, String> {
    Ok(Arc::new(Picked::scripted(choice)))
}

/// The assistant of the app. Cheap to clone.
#[derive(Clone)]
pub struct Assistant(Arc<Shared>, #[allow(dead_code)] Arc<LastOne>);

/// Goes with the last [`Assistant`]: the talks hold what they are kept in, so they are let go here.
struct LastOne(Weak<Shared>);

impl Drop for LastOne {
    fn drop(&mut self) {
        let Some(shared) = self.0.upgrade() else {
            return;
        };
        // A program that waited for the next message ends; its goodbye needs the runtime.
        let _inside = shared.engine.handle().enter();
        lock(&shared.live).clear();
        let talks = std::mem::take(&mut *lock(&shared.talks));
        drop(talks);
    }
}

impl Assistant {
    /// With the models on this PC, in Graft's own worker. `choice`: from the config (`Choice::from(&config.assistant)`).
    pub fn new(engine: Arc<LocalEngine>, choice: Choice) -> Self {
        let (of, steps) = (engine.clone(), engine.clone());
        let picker = move |choice: &Choice, pc: &Pc| models::pick(choice, pc, &models::roots(&of));
        let outside = Agents::new(engine.config.data_dir.clone());
        let limits = Limits::default();
        Self::with(engine, steps, Box::new(picker), choice, limits, outside)
    }

    /// Recorded answers in place of a model, and a scripted program in place of Claude Code and Codex
    /// ([`Agents::scripted`]).
    pub fn scripted_beside(engine: Arc<LocalEngine>, fake: Fake, outside: Agents) -> Self {
        let (choice, limits) = (Choice::default(), Limits::default());
        Self::with(
            engine,
            Arc::new(fake),
            Box::new(script),
            choice,
            limits,
            outside,
        )
    }

    /// With recorded answers in place of a model: for tests of the window and a development build.
    pub fn scripted(engine: Arc<LocalEngine>, fake: Fake) -> Self {
        Self::scripted_within(engine, fake, Limits::default())
    }

    /// With this one model, whatever is chosen or recommended: to compare models (`examples/score.rs`).
    pub fn with_model(engine: Arc<LocalEngine>, model: Picked) -> Self {
        let (steps, model) = (engine.clone(), Arc::new(model));
        let picker = move |_: &Choice, _: &Pc| Ok(model.clone());
        let (choice, limits) = (Choice::default(), Limits::default());
        let outside = Agents::new(engine.config.data_dir.clone());
        Self::with(engine, steps, Box::new(picker), choice, limits, outside)
    }

    pub fn scripted_within(engine: Arc<LocalEngine>, fake: Fake, limits: Limits) -> Self {
        let outside = Agents::new(engine.config.data_dir.clone());
        let choice = Choice::default();
        Self::with(
            engine,
            Arc::new(fake),
            Box::new(script),
            choice,
            limits,
            outside,
        )
    }

    fn with(
        engine: Arc<LocalEngine>,
        steps: Arc<dyn StepRunner>,
        picker: Picker,
        choice: Choice,
        limits: Limits,
        outside: Agents,
    ) -> Self {
        let shared = Arc::new(Shared {
            api: engine.clone(),
            chats: Chats::new(&engine.config.data_dir),
            engine,
            steps,
            picker,
            limits,
            pc: OnceLock::new(),
            choice: Mutex::new(choice),
            talks: Mutex::default(),
            edited: Mutex::default(),
            assets: Mutex::default(),
            turn: tokio::sync::Mutex::default(),
            preparing: Mutex::default(),
            outside,
            live: Mutex::default(),
        });
        let last = Arc::new(LastOne(Arc::downgrade(&shared)));
        Self(shared, last)
    }

    /// The chat an open workflow shows: the one shown last, else its newest. The same one until another is opened
    /// ([`Self::open_chat`], [`Self::new_chat`]) or it is deleted. `None`: no such document.
    pub fn talk(&self, doc: &DocId) -> Option<Talk> {
        let mut talks = lock(&self.0.talks);
        talks.tidy(|d| self.is_open(d));
        if let Some(talk) = talks.shown.get(doc) {
            return Some(talk.clone());
        }
        let talk = self.newest(&talks, doc, None)?;
        talks.show(doc, &talk);
        Some(talk)
    }

    /// An empty chat of this workflow, shown from now on. The one shown before stays in the list, and goes on when
    /// it answers. `None`: no such document.
    pub fn new_chat(&self, doc: &DocId) -> Option<Talk> {
        let about = talk::about(&self.0, doc)?;
        let chat = self.0.chats.start(&about.graph, &about.title, about.path);
        let talk = Talk::new(self.0.clone(), doc.clone(), chat);
        lock(&self.0.talks).show(doc, &talk);
        Some(talk)
    }

    /// A stored chat, shown in this workflow from now on: the talk that has it when it is still answering, else read
    /// from its file. A chat of another workflow is read-only here ([`Snapshot::read_only`]): open that workflow first
    /// to go on in it.
    pub fn open_chat(&self, doc: &DocId, id: &str) -> std::io::Result<Talk> {
        let mut talks = lock(&self.0.talks);
        let talk = self.talk_with(&talks, doc, id)?;
        talks.show(doc, &talk);
        Ok(talk)
    }

    /// The talk of a stored chat in this document.
    fn talk_with(&self, talks: &Talks, doc: &DocId, id: &str) -> std::io::Result<Talk> {
        if let Some(talk) = talks.of_chat(id) {
            if talk.doc() != *doc && !self.is_open(&talk.doc()) {
                talk.rebind(doc);
            }
            return Ok(talk);
        }
        let chat = self.0.chats.load(id)?;
        Ok(Talk::new(self.0.clone(), doc.clone(), chat))
    }

    /// The newest chat of this document's workflow but `not`, or a new one.
    fn newest(&self, talks: &Talks, doc: &DocId, not: Option<&str>) -> Option<Talk> {
        let about = talk::about(&self.0, doc)?;
        let heads = self.0.chats.list(&about.graph).into_iter();
        let mine = heads.take_while(|h| h.graph == about.graph);
        let stored = mine.filter(|h| Some(h.id.as_str()) != not).find_map(|h| {
            let talk = self.talk_with(talks, doc, &h.id).ok()?;
            (!talk.is_deleted()).then_some(talk)
        });
        Some(stored.unwrap_or_else(|| {
            let chat = self.0.chats.start(&about.graph, &about.title, about.path);
            Talk::new(self.0.clone(), doc.clone(), chat)
        }))
    }

    fn is_open(&self, doc: &DocId) -> bool {
        self.0.engine.with_session(doc, |_| ()).is_some()
    }

    /// The talk whose turn goes on now, whatever the user looks at; questions of the assistant belong to it.
    pub fn at_work(&self) -> Option<Talk> {
        let talks = lock(&self.0.talks);
        let busy = |t: &&Talk| t.is_running() && t.snapshot().state != State::Queued;
        talks.all.iter().find(busy).cloned()
    }

    /// The chats whose turn goes on, shown or not, and what each does: `Queued` waits for the model.
    pub fn answering(&self) -> Vec<(String, State)> {
        let talks = lock(&self.0.talks);
        let running = talks.all.iter().filter(|t| t.is_running());
        running.map(|t| (t.chat_id(), t.state())).collect()
    }

    /// Every stored chat, those of the workflow with this graph id first; one that is open is as it is now.
    pub fn chats(&self, graph: &str) -> Vec<Head> {
        let mut heads = self.0.chats.list(graph);
        let live: Vec<Head> = {
            let talks = lock(&self.0.talks);
            talks.all.iter().map(Talk::head).collect()
        };
        for head in &mut heads {
            if let Some(now) = live.iter().find(|l| l.id == head.id) {
                head.clone_from(now);
            }
        }
        heads
    }

    /// Gives a chat another name; an open one shows it at once.
    pub fn rename_chat(&self, id: &str, title: &str) -> std::io::Result<()> {
        if let Some(talk) = self.talk_of(id) {
            return talk.rename(title);
        }
        self.0.chats.rename(id, title)
    }

    /// Deletes a chat for good; one that answers is stopped first. A workflow that showed it shows its newest other
    /// chat, or a new empty one.
    pub fn delete_chat(&self, id: &str) -> std::io::Result<()> {
        let talk = self.talk_of(id);
        if let Some(talk) = &talk {
            talk.forget_chat();
        }
        {
            // Its program of another vendor ends; its goodbye needs the runtime.
            let _inside = self.0.engine.handle().enter();
            lock(&self.0.live).retain(|l| l.chat() != id);
        }
        let done = match self.0.chats.delete(id) {
            // Nothing was said in it yet.
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            done => done,
        };
        if let Some(talk) = talk {
            let mut talks = lock(&self.0.talks);
            let docs = talks.shown.iter().filter(|(_, t)| **t == talk);
            let docs: Vec<DocId> = docs.map(|(doc, _)| doc.clone()).collect();
            for doc in docs {
                match self.newest(&talks, &doc, Some(id)) {
                    Some(next) => talks.show(&doc, &next),
                    None => drop(talks.shown.remove(&doc)),
                }
            }
            talks.tidy(|_| true);
        }
        done
    }

    fn talk_of(&self, chat: &str) -> Option<Talk> {
        lock(&self.0.talks).of_chat(chat)
    }

    pub fn choice(&self) -> Choice {
        lock(&self.0.choice).clone()
    }

    /// Another model, for the whole app and at any time: a turn that goes on is stopped, every chat is kept. The caller
    /// writes the choice into the config (`[assistant]`, [`Choice::to_section`]).
    pub fn use_model(&self, choice: Choice) {
        if std::mem::replace(&mut *lock(&self.0.choice), choice.clone()) == choice {
            return;
        }
        if let Some(other) = lock(&self.0.preparing).take() {
            other.stop();
        }
        // A program that waited for the next message ends; its goodbye needs the runtime.
        let _inside = self.0.engine.handle().enter();
        lock(&self.0.live).clear();
        let talks = lock(&self.0.talks).all.clone();
        for talk in talks {
            talk.switched();
        }
    }

    /// The user's own Claude Code and Codex: what the picker offers of them is [`Agents::rows`].
    pub fn outside(&self) -> &Agents {
        &self.0.outside
    }

    /// What this PC has, looked up once (the driver is asked: not on the window's thread).
    pub async fn pc(&self) -> Pc {
        let shared = self.0.clone();
        let asked = self
            .0
            .engine
            .handle()
            .spawn(async move { shared.pc().await });
        asked.await.unwrap_or_default()
    }

    /// As if this PC were `pc`: for tests and development builds that show a card nobody has. Before the first question.
    pub fn on(self, pc: Pc) -> Self {
        let _ = self.0.pc.set(pc);
        self
    }

    /// The model that would answer now, or a sentence that says why there is none.
    pub async fn model(&self) -> Result<Arc<Picked>, String> {
        let shared = self.0.clone();
        let picked = self
            .0
            .engine
            .handle()
            .spawn(async move { shared.pick().await });
        picked.await.unwrap_or_else(|e| Err(e.to_string()))
    }
}

#[cfg(test)]
mod asset_tests;
#[cfg(test)]
mod large;
#[cfg(test)]
mod prepare_tests;
#[cfg(test)]
mod size_tests;
#[cfg(test)]
mod steer_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tool_tests;
