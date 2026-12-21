//! The assistant at work: [`Assistant`] is there once in the app, a [`Talk`] belongs to each open workflow. The crate's own
//! documentation says how a window uses them.

mod calls;
mod outside;
mod stop;
mod talk;
mod tools;
mod turn;

pub use talk::{Event, Snapshot, State, Talk};
pub use tools::{OPS, TOOLS, definitions};

use crate::{
    chats::{Chats, Head},
    fake::Fake,
    models::{self, Choice, Pc, Picked},
    outside::Agents,
};
use graft_core::{DocId, EngineApi, LocalEngine, StepRunner};
use std::{
    sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError},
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
    talks: Mutex<Vec<Talk>>,
    /// One turn at a time, in the order they came: there is one model.
    turn: tokio::sync::Mutex<()>,
    /// The model is being loaded ahead of a message ([`Talk::prepare`]).
    preparing: Mutex<Option<graft_core::StepStop>>,
    /// The user's own Claude Code and Codex.
    outside: Agents,
    /// The one of them that waits for the next message.
    live: Mutex<Option<outside::Live>>,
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
pub struct Assistant(Arc<Shared>);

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
        Self(Arc::new(Shared {
            api: engine.clone(),
            chats: Chats::new(&engine.config.data_dir),
            engine,
            steps,
            picker,
            limits,
            pc: OnceLock::new(),
            choice: Mutex::new(choice),
            talks: Mutex::default(),
            turn: tokio::sync::Mutex::default(),
            preparing: Mutex::default(),
            outside,
            live: Mutex::default(),
        }))
    }

    /// The talk about an open workflow, with its newest chat. `None`: no such document.
    pub fn talk(&self, doc: &DocId) -> Option<Talk> {
        let mut talks = lock(&self.0.talks);
        talks.retain(|t| t.is_running() || self.is_open(&t.doc()));
        if let Some(talk) = talks.iter().find(|t| t.doc() == *doc) {
            return Some(talk.clone());
        }
        let talk = Talk::open(self.0.clone(), doc.clone())?;
        talks.push(talk.clone());
        Some(talk)
    }

    fn is_open(&self, doc: &DocId) -> bool {
        self.0.engine.with_session(doc, |_| ()).is_some()
    }

    /// The talk whose turn goes on now, whatever the user looks at; questions of the assistant belong to it.
    pub fn at_work(&self) -> Option<Talk> {
        let talks = lock(&self.0.talks);
        let busy = |t: &&Talk| t.is_running() && t.snapshot().state != State::Queued;
        talks.iter().find(busy).cloned()
    }

    /// Every stored chat, those of the workflow with this graph id first.
    pub fn chats(&self, graph: &str) -> Vec<Head> {
        self.0.chats.list(graph)
    }

    /// Gives a chat another name; an open one shows it at once.
    pub fn rename_chat(&self, id: &str, title: &str) -> std::io::Result<()> {
        if let Some(talk) = self.talk_of(id) {
            return talk.rename(title);
        }
        self.0.chats.rename(id, title)
    }

    /// Deletes a chat for good. Where it is open a new one takes its place.
    pub fn delete_chat(&self, id: &str) -> std::io::Result<()> {
        if let Some(talk) = self.talk_of(id) {
            talk.forget_chat();
        }
        match self.0.chats.delete(id) {
            // Nothing was said in it yet.
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            done => done,
        }
    }

    fn talk_of(&self, chat: &str) -> Option<Talk> {
        let talks = lock(&self.0.talks);
        talks.iter().find(|t| t.chat_id() == chat).cloned()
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
        drop(lock(&self.0.live).take());
        let talks = lock(&self.0.talks).clone();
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
mod prepare_tests;
#[cfg(test)]
mod tests;
