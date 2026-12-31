//! What the model picker and the first screen share: what this PC has, what is downloading, how far the Python parts are,
//! and what the user chose. One per window; the panel draws from it and its buttons call it.
//!
//! Downloads go through Graft's own downloader and its rows (`models::downloads`), so the Models panel lists them too and
//! the status bar counts them. Pause keeps the part file, Cancel removes it, Resume goes on from it (also after Graft was
//! closed: the part file is found on disk). The Python parts are the core pack's environment only.

use gpui_kit::component::input::{InputEvent, InputState};
use gpui_kit::*;
use graft_assistant::Assistant;
use graft_assistant::models::{self, Choice, Found, Model, Pc};
use graft_assistant::outside::{Agent, Row as Program};
use graft_core::sources::NetworkSettings;
use graft_core::sources::ResolvedModel;
use graft_core::{
    EngineEvent, EnvInfo, LocalEngine, SetupFailure, SetupPlan, SetupProgress, StepKey,
};
use graft_registry::download::{DISK_MARGIN, free_bytes};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    future::Future,
    path::PathBuf,
    pin::Pin,
    rc::Rc,
    sync::Arc,
};

use super::list::{self, Item, Known, Pick};
use super::{config, words};
use crate::bridge::{BridgeEvent, EngineBridge};
use crate::file_dialog::{self, Purpose};
use crate::models::downloads::get_view;

/// The answer to "which model now" changed: the panel asks again.
pub enum HubEvent {
    Chosen,
    /// Graft's Python parts were set up just now.
    PythonReady,
}

/// How far the Python parts are.
#[derive(Clone, Debug, PartialEq)]
pub enum Python {
    /// Not looked at yet.
    Looking,
    Ready,
    /// To download: the bytes, and what the disk says.
    Needed(Needs),
    Running {
        done: u64,
        total: u64,
    },
    Failed {
        title: String,
        hint: String,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Needs {
    pub bytes: u64,
    pub disk_needed: u64,
    pub disk_free: Option<u64>,
}

/// One model's download as the rows tell it.
#[derive(Clone, Debug, PartialEq)]
pub enum Dl {
    Idle,
    /// Another one goes first.
    Waiting,
    Starting,
    Running {
        done: u64,
        total: u64,
        rate: u64,
    },
    Paused {
        done: u64,
        total: u64,
    },
    Failed(String),
}

/// Why a download did not begin.
#[derive(Clone, Debug, PartialEq)]
pub enum Problem {
    /// Needed and free bytes of the download folder's drive.
    NoRoom { needed: u64, free: u64 },
}

/// How a choice is kept.
pub(super) type Keep = Rc<dyn Fn(&Choice) -> Result<(), String>>;

/// How the Python parts are looked at and built: Graft's own setup. Tests have a stand-in that downloads nothing.
pub(super) trait Parts {
    /// What the setup would fetch; `None`: nothing is missing.
    fn plan(
        &self,
        engine: Arc<LocalEngine>,
    ) -> Pin<Box<dyn Future<Output = Option<SetupPlan>> + Send>>;
    fn start(
        &self,
        engine: &LocalEngine,
    ) -> tokio::task::JoinHandle<Result<Vec<EnvInfo>, SetupFailure>>;
}

/// The core pack's environment, by the engine.
struct Own;

impl Parts for Own {
    fn plan(
        &self,
        engine: Arc<LocalEngine>,
    ) -> Pin<Box<dyn Future<Output = Option<SetupPlan>> + Send>> {
        Box::pin(async move {
            let ready = engine
                .core_env()
                .is_none_or(|e| e.state == graft_core::EnvState::Ready);
            match ready {
                true => None,
                false => Some(engine.core_setup_plan().await),
            }
        })
    }

    fn start(
        &self,
        engine: &LocalEngine,
    ) -> tokio::task::JoinHandle<Result<Vec<EnvInfo>, SetupFailure>> {
        engine.start_core_setup()
    }
}

#[cfg(test)]
impl Hub {
    /// For the panel's tests: nothing of Python to set up, and nobody is asked about it.
    pub(in crate::assistant) fn without_python_parts(&mut self) {
        self.parts = Rc::new(super::tests::NoSetup);
    }
}

/// Where the highlight goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Go {
    Up,
    Down,
    PageUp,
    PageDown,
    First,
    Last,
}

/// Rows a page is.
const PAGE: usize = 5;

/// The open picker.
pub struct Picker {
    pub search: Entity<InputState>,
    pub at: usize,
    /// What cannot run here is shown too.
    pub open: bool,
    pub scroll: ScrollHandle,
    _typed: Subscription,
}

pub struct Hub {
    bridge: Entity<EngineBridge>,
    pub(super) assistant: Option<Assistant>,
    pub pc: Option<Pc>,
    pub found: Vec<Found>,
    /// Listed models whose files are here, whole.
    pub here: HashSet<String>,
    /// Listed models with an interrupted download: what was kept, of how much.
    pub kept: HashMap<String, (u64, u64)>,
    pub programs: Vec<Program>,
    /// What the last answer of a program said of the sign-in in it.
    pub signed_in: HashMap<Agent, bool>,
    pub python: Python,
    pub picker: Option<Picker>,
    /// Models waiting for the download before them.
    queue: Vec<String>,
    /// "Set up and start": this model answers as soon as everything is here.
    after: Option<String>,
    pub problems: HashMap<String, Problem>,
    /// What the last refused file said.
    pub said: Option<String>,
    /// A row waiting for the user's yes to its removal.
    pub confirm: Option<String>,
    /// The first screen shows the two parts of what is being set up.
    pub details: bool,
    /// The Python parts: Graft's setup, or a stand-in in tests.
    pub(super) parts: Rc<dyn Parts>,
    /// How a model of the list is fetched: from Hugging Face. Tests fetch from a file server on this PC.
    pub(super) resolver: Rc<dyn Fn(&Model) -> ResolvedModel>,
    /// Where a choice is kept: the config file. Tests keep it in a list.
    pub(super) keep: Keep,
    /// Downloads of the list that were on their way at the last look.
    watching: HashSet<String>,
    pub(super) looked: bool,
    /// A picture holds the state of the Python parts (development builds).
    pub(super) fixed: bool,
    steps: BTreeMap<StepKey, (u64, u64)>,
    _subs: Vec<Subscription>,
}

impl EventEmitter<HubEvent> for Hub {}

/// The key the downloader files a model of the list under.
pub fn key_of(id: &str) -> String {
    format!("assistant:{id}")
}

impl Hub {
    pub fn new(
        bridge: Entity<EngineBridge>,
        assistant: Option<Assistant>,
        cx: &mut Context<Self>,
    ) -> Self {
        let subs = vec![cx.subscribe(&bridge, |this, _, event: &BridgeEvent, cx| {
            if matches!(*event.0, EngineEvent::ModelsChanged) && this.looked {
                this.look_at_files(cx);
            }
        })];
        let hub = Self {
            bridge,
            assistant,
            pc: None,
            found: Vec::new(),
            here: HashSet::new(),
            kept: HashMap::new(),
            programs: Vec::new(),
            signed_in: HashMap::new(),
            python: Python::Looking,
            picker: None,
            queue: Vec::new(),
            after: None,
            problems: HashMap::new(),
            said: None,
            confirm: None,
            details: false,
            parts: Rc::new(Own),
            resolver: Rc::new(|model| model.resolved(&NetworkSettings::load())),
            keep: Rc::new(config::keep),
            watching: HashSet::new(),
            looked: false,
            steps: BTreeMap::new(),
            fixed: false,
            _subs: subs,
        };
        #[cfg(feature = "dev")]
        let hub = {
            let mut hub = hub;
            super::demo::apply(&mut hub, cx);
            hub
        };
        hub
    }

    pub fn engine(&self, cx: &App) -> Option<Arc<LocalEngine>> {
        self.bridge.read(cx).engine().cloned()
    }

    // ---- looking ---------------------------------------------------------------------------------------------------

    /// Asks the PC, the folders and the Python parts, once; the lists follow what changes after.
    pub fn look(&mut self, cx: &mut Context<Self>) {
        if self.looked {
            return;
        }
        self.looked = true;
        if let Some(view) = get_view() {
            cx.observe(&view, |this, _, cx| this.downloads_moved(cx))
                .detach();
        }
        self.listen_to_setup(cx);
        self.look_at_files(cx);
        self.look_at_python(cx);
    }

    /// The model folders and the downloads' leftovers; also the card, the first time.
    pub fn look_at_files(&mut self, cx: &mut Context<Self>) {
        let (Some(assistant), Some(engine)) = (self.assistant.clone(), self.engine(cx)) else {
            return;
        };
        crate::rt::call(
            cx,
            async move {
                let pc = assistant.pc().await;
                let programs = assistant.outside().rows();
                let work = tokio::task::spawn_blocking(move || {
                    let found = models::found(&engine, &pc);
                    let (here, kept) = disk_state(&engine);
                    (pc, found, here, kept)
                });
                work.await
                    .ok()
                    .map(|(pc, found, here, kept)| (pc, found, here, kept, programs))
            },
            |this, looked, cx| {
                if let Some((pc, found, here, kept, programs)) = looked {
                    (this.pc, this.found) = (Some(pc), found);
                    (this.here, this.kept, this.programs) = (here, kept, programs);
                    this.proceed(cx);
                }
                cx.notify();
            },
        );
    }

    /// Is the core pack's environment built? Else what would it take.
    pub fn look_at_python(&mut self, cx: &mut Context<Self>) {
        let Some(engine) = self.engine(cx) else {
            return;
        };
        if matches!(self.python, Python::Running { .. }) || self.fixed {
            return;
        }
        let asked = self.parts.plan(engine);
        crate::rt::call(cx, asked, |this, plan, cx| {
            if matches!(this.python, Python::Running { .. }) {
                return;
            }
            this.python = match plan {
                None => Python::Ready,
                Some(plan) if plan.is_ready() => Python::Ready,
                Some(plan) => Python::Needed(Needs {
                    bytes: plan.download_bytes,
                    disk_needed: plan.disk_needed,
                    disk_free: plan.disk_free,
                }),
            };
            this.proceed(cx);
            cx.notify();
        });
    }

    /// The step bars of the setup, as they come.
    fn listen_to_setup(&mut self, cx: &mut Context<Self>) {
        let Some(engine) = self.engine(cx) else {
            return;
        };
        let mut progress = engine.env_setup_progress();
        cx.spawn(async move |this, cx| {
            while let Some(p) = progress.recv().await {
                if this.update(cx, |hub, cx| hub.step(p, cx)).is_err() {
                    break;
                }
            }
        })
        .detach();
    }

    fn step(&mut self, p: SetupProgress, cx: &mut Context<Self>) {
        self.steps.insert(p.step, (p.done, p.total));
        if let Python::Running { done, total } = &mut self.python {
            (*done, *total) = self
                .steps
                .values()
                .fold((0, 0), |(d, t), (sd, st)| (d + sd, t + st.max(sd)));
        }
        cx.notify();
    }

    // ---- the Python parts ------------------------------------------------------------------------------------------

    /// What the setup will download: for the card that asks.
    pub fn python_bytes(&self) -> u64 {
        match &self.python {
            Python::Needed(n) => n.bytes,
            Python::Running { total, .. } => *total,
            _ => 0,
        }
    }

    pub fn setup_python(&mut self, cx: &mut Context<Self>) {
        let Some(engine) = self.engine(cx) else {
            return;
        };
        if matches!(self.python, Python::Running { .. }) {
            return;
        }
        self.steps.clear();
        self.python = Python::Running {
            done: 0,
            total: self.python_bytes(),
        };
        cx.notify();
        let job = self.parts.start(&engine);
        cx.spawn(async move |this, cx| {
            let result = job.await;
            this.update(cx, |hub, cx| hub.python_done(result, cx)).ok();
        })
        .detach();
    }

    pub(in crate::assistant) fn python_done(
        &mut self,
        result: Result<Result<Vec<graft_core::EnvInfo>, SetupFailure>, tokio::task::JoinError>,
        cx: &mut Context<Self>,
    ) {
        self.python = match result {
            Ok(Ok(_)) => Python::Ready,
            Ok(Err(f)) => Python::Failed {
                title: f.title,
                hint: f.hint,
            },
            Err(e) => Python::Failed {
                title: "The setup stopped".into(),
                hint: format!("{e}. Try again."),
            },
        };
        if self.python == Python::Ready {
            cx.emit(HubEvent::PythonReady);
        }
        self.proceed(cx);
        cx.notify();
    }

    // ---- downloads -------------------------------------------------------------------------------------------------

    /// One model's download as its row tells it.
    pub fn dl(&self, id: &str, cx: &App) -> Dl {
        let item = get_view().and_then(|v| v.read(cx).item_of(&key_of(id)));
        if let Some(item) = item {
            let (done, total) = item
                .progress
                .as_ref()
                .map_or((0, 0), |p| (p.done_bytes, p.total_bytes));
            return match (&item.progress, item.failed, item.finished) {
                (_, true, _) if item.cancelled() => Dl::Paused { done, total },
                (_, true, _) => Dl::Failed(item.message.clone().unwrap_or_default()),
                (_, _, true) => Dl::Idle,
                (None, ..) => Dl::Starting,
                (Some(p), ..) => Dl::Running {
                    done,
                    total,
                    rate: p.bytes_per_sec,
                },
            };
        }
        if self.queue.iter().any(|q| q == id) {
            return Dl::Waiting;
        }
        match (self.problems.get(id), self.kept.get(id)) {
            (Some(Problem::NoRoom { needed, free }), _) => {
                Dl::Failed(words::no_room(*needed, *free))
            }
            (None, Some(&(done, total))) => Dl::Paused { done, total },
            _ => Dl::Idle,
        }
    }

    fn running(&self, cx: &App) -> bool {
        let keys = get_view()
            .map(|v| v.read(cx).running_keys())
            .unwrap_or_default();
        keys.iter().any(|k| k.starts_with("assistant:"))
    }

    /// Download, Resume and Retry: at once, or when the one before it is over.
    pub fn download(&mut self, id: &str, cx: &mut Context<Self>) {
        if models::model(id).is_none() || self.here.contains(id) {
            return;
        }
        self.problems.remove(id);
        if self.running(cx) && !self.queue.iter().any(|q| q == id) {
            if !matches!(self.dl(id, cx), Dl::Running { .. } | Dl::Starting) {
                self.queue.push(id.to_owned());
            }
        } else {
            self.begin(id, cx);
        }
        cx.notify();
    }

    fn begin(&mut self, id: &str, cx: &mut Context<Self>) {
        let (Some(model), Some(engine), Some(view)) =
            (models::model(id), self.engine(cx), get_view())
        else {
            return;
        };
        let resolved = (self.resolver)(model);
        let (needed, free) = (
            still_needed(&resolved, &engine),
            free_bytes(&engine.download_folder()),
        );
        if let Some(free) = free.filter(|free| *free < needed + DISK_MARGIN) {
            self.problems.insert(
                id.to_owned(),
                Problem::NoRoom {
                    needed: needed + DISK_MARGIN,
                    free,
                },
            );
            return;
        }
        self.watching.insert(id.to_owned());
        view.update(cx, |get, cx| get.start(resolved, cx));
    }

    pub fn pause(&mut self, id: &str, cx: &mut Context<Self>) {
        self.queue.retain(|q| q != id);
        if let Some(view) = get_view() {
            view.update(cx, |get, cx| get.stop(&key_of(id), false, cx));
        }
        cx.notify();
    }

    /// Cancel: the download stops and what came is removed.
    pub fn cancel(&mut self, id: &str, cx: &mut Context<Self>) {
        self.queue.retain(|q| q != id);
        self.problems.remove(id);
        if self.after.as_deref() == Some(id) {
            self.after = None;
        }
        let running = matches!(self.dl(id, cx), Dl::Running { .. } | Dl::Starting);
        if let Some(view) = get_view() {
            view.update(cx, |get, cx| get.stop(&key_of(id), true, cx));
        }
        if !running {
            // Nothing is writing: what an earlier run left goes now.
            if let (Some(engine), Some(model)) = (self.engine(cx), models::model(id)) {
                let dir = engine.download_folder();
                let net = NetworkSettings::default();
                for f in &model.resolved(&net).files {
                    graft_core::download::discard(f, &dir).ok();
                }
            }
            self.kept.remove(id);
        }
        cx.notify();
    }

    /// The downloader says something moved.
    fn downloads_moved(&mut self, cx: &mut Context<Self>) {
        let mut ended = false;
        for id in self.watching.clone() {
            if !matches!(self.dl(&id, cx), Dl::Running { .. } | Dl::Starting) {
                self.watching.remove(&id);
                ended = true;
            }
        }
        if ended {
            self.look_at_files(cx);
        }
        if !self.running(cx) && !self.queue.is_empty() {
            let next = self.queue.remove(0);
            self.begin(&next, cx);
        }
        cx.notify();
    }

    /// Everything the user asked for may be here now: use the model.
    fn proceed(&mut self, cx: &mut Context<Self>) {
        let Some(id) = self.after.clone() else {
            return;
        };
        if self.here.contains(&id) && self.python == Python::Ready {
            self.after = None;
            self.use_choice(Choice::Listed(id), cx);
        }
    }

    /// "Set up and start" / "Download and start": the model and, where they are missing, the Python parts, side by side.
    pub fn set_up_and_start(&mut self, id: &str, cx: &mut Context<Self>) {
        self.after = Some(id.to_owned());
        if matches!(self.python, Python::Needed(_) | Python::Failed { .. }) {
            self.setup_python(cx);
        }
        self.download(id, cx);
        self.proceed(cx);
    }

    /// Retry of the first screen: only what failed goes again.
    pub fn retry(&mut self, id: &str, cx: &mut Context<Self>) {
        self.set_up_and_start(id, cx);
    }

    /// Whether the user has asked for a model to be set up and started.
    pub fn starting(&self) -> Option<&str> {
        self.after.as_deref()
    }

    // ---- choosing --------------------------------------------------------------------------------------------------

    /// Another model for the whole app, at any time: the answer in progress stops, the chat stays. Remembered.
    pub fn use_choice(&mut self, choice: Choice, cx: &mut Context<Self>) {
        if let Some(assistant) = &self.assistant {
            assistant.use_model(choice.clone());
        }
        if let Err(e) = (self.keep)(&choice) {
            tracing::warn!("the choice of model is not kept: {e}");
        }
        self.picker = None;
        self.confirm = None;
        self.said = None;
        cx.emit(HubEvent::Chosen);
        cx.notify();
    }

    /// A row was taken, by a click or Enter: used, downloaded, opened. What cannot run here does nothing.
    pub fn pick(&mut self, item: &Item, cx: &mut Context<Self>) {
        match &item.pick {
            Pick::Fold => {
                if let Some(p) = &mut self.picker {
                    p.open = !p.open;
                }
                cx.notify();
            }
            Pick::OwnFile => self.choose_file(cx),
            Pick::Agents => {
                self.close_picker(cx);
                let page = crate::prefs::Page::Agents;
                cx.defer(move |cx| {
                    cx.dispatch_action(&crate::actions::ShowPreferences { page });
                });
            }
            _ if !item.runs() => {}
            Pick::Listed(id) if !item.here => {
                // Enter on a row that loads already changes nothing; its buttons pause and cancel.
                if matches!(
                    self.dl(id, cx),
                    Dl::Idle | Dl::Paused { .. } | Dl::Failed(_)
                ) {
                    self.download(id, cx);
                }
            }
            pick => {
                if let Some(choice) = pick.choice() {
                    self.use_choice(choice, cx);
                }
            }
        }
    }

    pub fn know_sign_in(&mut self, agent: Agent, signed_in: bool, cx: &mut Context<Self>) {
        if self.signed_in.insert(agent, signed_in) != Some(signed_in) {
            cx.notify();
        }
    }

    /// "Choose a file…": any language model, in place. A file that is none is refused with what it is.
    pub fn choose_file(&mut self, cx: &mut Context<Self>) {
        let dir = self
            .engine(cx)
            .map(|e| e.download_folder())
            .unwrap_or_default();
        let chosen = file_dialog::open_files(Purpose::OpenLanguageModel, false, &dir, cx);
        cx.spawn(async move |this, cx| {
            let Some(path) = chosen.await.and_then(|p| p.into_iter().next()) else {
                return;
            };
            let read = crate::rt::spawn(async move {
                let said = graft_core::language_model(&path).map(|_| ());
                (path, said)
            });
            let Ok((path, said)) = read.recv().await else {
                return;
            };
            this.update(cx, |hub, cx| hub.file_checked(path, said, cx))
                .ok();
        })
        .detach();
    }

    /// What the check of a chosen file said: it is used, or refused with a sentence that says what it is.
    pub(super) fn file_checked(
        &mut self,
        path: PathBuf,
        said: Result<(), String>,
        cx: &mut Context<Self>,
    ) {
        match said {
            Ok(()) => self.use_choice(Choice::File(path), cx),
            Err(sentence) => {
                self.said = Some(sentence);
                cx.notify();
            }
        }
    }

    // ---- removing --------------------------------------------------------------------------------------------------

    /// After the user's yes: the model of the list, unloaded if it is in use, then to the trash.
    pub fn remove(&mut self, id: &str, cx: &mut Context<Self>) {
        self.confirm = None;
        let (Some(engine), Some(assistant)) = (self.engine(cx), self.assistant.clone()) else {
            return;
        };
        let Some(model) = models::model(id) else {
            return;
        };
        let Some((file, _)) = model.installed(&models::roots(&engine)) else {
            return;
        };
        let resident = self
            .bridge
            .read(cx)
            .memory()
            .map(|m| m.models.clone())
            .unwrap_or_default();
        let name = model.file.path.clone();
        let id = id.to_owned();
        crate::rt::call(
            cx,
            async move {
                let current = assistant.model().await.ok().is_some_and(|m| m.id == id);
                if current && let Some(talk) = assistant.at_work() {
                    talk.stop();
                }
                for held in resident_of(&name, &resident) {
                    if let Err(e) = engine
                        .unload_model(held.env.clone(), held.key.clone())
                        .await
                    {
                        return Err(format!("{} could not be unloaded: {e}", held.label));
                    }
                }
                let dir = file.parent().map(PathBuf::from).unwrap_or(file);
                let trashed = crate::models::manage::trash::Trash::new(dir, &[])
                    .run(engine)
                    .await;
                trashed.map(|_| current)
            },
            |this, done, cx| match done {
                Ok(was_current) => {
                    this.look_at_files(cx);
                    if was_current {
                        this.use_choice(Choice::Recommended, cx);
                    }
                }
                Err(e) => {
                    this.said = Some(e);
                    cx.notify();
                }
            },
        );
    }

    // ---- the picker ------------------------------------------------------------------------------------------------

    pub fn open_picker(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.look(cx);
        self.look_at_files(cx);
        let search = cx.new(|cx| InputState::new(window, cx).placeholder("Search models"));
        let typed = cx.subscribe(&search, |this, _, event: &InputEvent, cx| {
            if matches!(event, InputEvent::Change) {
                if let Some(p) = &mut this.picker {
                    p.at = 0;
                    p.scroll.scroll_to_item(0);
                }
                cx.notify();
            }
        });
        let focus = search.read(cx).focus_handle(cx);
        self.picker = Some(Picker {
            search,
            at: 0,
            open: false,
            scroll: ScrollHandle::new(),
            _typed: typed,
        });
        self.said = None;
        self.confirm = None;
        window.focus(&focus, cx);
        cx.notify();
    }

    pub fn close_picker(&mut self, cx: &mut Context<Self>) {
        if self.picker.take().is_some() {
            self.confirm = None;
            self.said = None;
            cx.notify();
        }
    }

    /// The text of the search field.
    pub fn query(&self, cx: &App) -> String {
        self.picker
            .as_ref()
            .map(|p| p.search.read(cx).value().to_string())
            .unwrap_or_default()
    }

    /// The user's own program, by what the picker lists.
    pub fn programs(&self) -> &[Program] {
        &self.programs
    }

    /// What the lists are made from.
    pub fn known<'a>(&'a self, current: Option<&'a str>) -> Option<Known<'a>> {
        Some(Known {
            pc: self.pc.as_ref()?,
            current,
            found: &self.found,
            here: &self.here,
            programs: &self.programs,
            signed_in: &self.signed_in,
        })
    }

    /// The rows the picker shows now, for the search field's text.
    pub fn items(&self, current: Option<&str>, cx: &App) -> Vec<Item> {
        let open = self.picker.as_ref().is_some_and(|p| p.open);
        let known = self.known(current);
        known.map_or_else(Vec::new, |k| list::items(&k, &self.query(cx), open))
    }

    /// The highlight goes to another row, which comes into view.
    pub fn go(&mut self, to: Go, current: Option<&str>, cx: &mut Context<Self>) {
        let items = self.items(current, cx);
        let Some(p) = &mut self.picker else { return };
        let last = items.len().saturating_sub(1);
        p.at = match to {
            Go::Up => p.at.checked_sub(1).unwrap_or(last),
            Go::Down if p.at >= last => 0,
            Go::Down => p.at + 1,
            Go::PageUp => p.at.saturating_sub(PAGE),
            Go::PageDown => (p.at + PAGE).min(last),
            Go::First => 0,
            Go::Last => last,
        };
        // With the heading over the first row.
        let place = if p.at == 0 {
            0
        } else {
            list::place(&items, p.at)
        };
        p.scroll.scroll_to_item(place);
        self.confirm = None;
        cx.notify();
    }

    /// The pointer moved onto a row.
    pub fn point_at(&mut self, at: usize, cx: &mut Context<Self>) {
        if let Some(p) = &mut self.picker
            && p.at != at
        {
            p.at = at;
            cx.notify();
        }
    }

    /// Enter in the picker: the row the highlight is on. While it asks whether to remove the model, Enter says yes.
    pub fn take_at(&mut self, current: Option<&str>, cx: &mut Context<Self>) {
        let at = self.picker.as_ref().map_or(0, |p| p.at);
        let items = self.items(current, cx);
        let Some(item) = items.get(at) else { return };
        match (&item.pick, &self.confirm) {
            (Pick::Listed(id), Some(asked)) if id == asked => self.remove(&id.clone(), cx),
            _ => self.pick(item, cx),
        }
    }

    /// Delete in the picker: asks whether the model goes to the trash. `false`: there is nothing to remove.
    pub fn ask_remove_at(&mut self, current: Option<&str>, cx: &mut Context<Self>) -> bool {
        let at = self.picker.as_ref().map_or(0, |p| p.at);
        let items = self.items(current, cx);
        let Some(Pick::Listed(id)) = items.get(at).filter(|i| i.removable()).map(|i| &i.pick)
        else {
            return false;
        };
        self.confirm = Some(id.clone());
        cx.notify();
        true
    }

    /// How far the model that loads now is, in percent: for the button while none answers.
    pub fn loading(&self, cx: &App) -> Option<u64> {
        models::MODELS
            .iter()
            .find_map(|m| match self.dl(&m.id, cx) {
                Dl::Running { done, total, .. } => Some(done * 100 / total.max(1)),
                Dl::Starting => Some(0),
                _ => None,
            })
    }

    /// The model the first screen offers: the one the user chose from the list, else the recommended one.
    pub fn target(&self) -> Option<&'static Model> {
        let chosen = match self.assistant.as_ref().map(Assistant::choice) {
            Some(Choice::Listed(id)) => models::model(&id),
            _ => None,
        };
        // Without a card that runs one, a model chosen on another day is no offer either (plan E).
        let runs = self.pc.as_ref().is_none_or(Pc::can_run);
        chosen
            .filter(|_| runs)
            .or_else(|| self.pc.as_ref()?.recommended())
    }
}

/// The models a worker holds that are this file: they are unloaded before it is moved to the trash.
pub(super) fn resident_of<'a>(
    file: &str,
    held: &'a [graft_engine::ResidentModel],
) -> impl Iterator<Item = &'a graft_engine::ResidentModel> {
    let file = file.to_owned();
    held.iter().filter(move |m| m.label.contains(&file))
}

/// Which listed models are here whole, and what an interrupted download of the others kept.
fn disk_state(engine: &LocalEngine) -> (HashSet<String>, HashMap<String, (u64, u64)>) {
    let roots = models::roots(engine);
    let dir = engine.download_folder();
    let net = NetworkSettings::default();
    let mut here = HashSet::new();
    let mut kept = HashMap::new();
    for model in models::MODELS.iter() {
        if model.installed(&roots).is_some() {
            here.insert(model.id.clone());
            continue;
        }
        let bytes: u64 = model
            .resolved(&net)
            .files
            .iter()
            .map(|f| graft_core::download::partial_bytes(f, &dir))
            .sum();
        if bytes > 0 {
            kept.insert(model.id.clone(), (bytes, model.size()));
        }
    }
    (here, kept)
}

/// Bytes the download of `model` still has to bring.
pub fn still_needed(model: &ResolvedModel, engine: &LocalEngine) -> u64 {
    let dir = engine.download_folder();
    let files = &model.files;
    let have = |f: &graft_core::sources::ResolvedFile| match graft_core::download::in_place(f, &dir)
    {
        true => f.size,
        false => graft_core::download::partial_bytes(f, &dir),
    };
    files.iter().map(|f| f.size.saturating_sub(have(f))).sum()
}
