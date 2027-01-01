//! Preferences (Edit > Preferences…, Ctrl+,): a window of its own beside the main one. The search and the list of pages
//! stand at the left, one setting per row at the right (`rows`, drawn by `frame`).
//!
//! One pattern for saving: a switch, a choice or a shortcut is saved at once and its row says so; what is typed (a
//! folder, an address, a key, a variable) opens a dialog with Cancel and Save (`crate::dialog`). Nothing is saved by
//! leaving a field. Each page is a module that gives its sections.

mod agent_config;
mod agents;
pub(crate) mod appearance;
mod approvals;
mod canvas;
mod details;
mod frame;
mod general;
mod index;
pub(crate) mod keymap;
mod keys;
mod media;
mod memory;
mod models;
mod network;
mod performance;
mod plugins;
mod python;
mod rows;
mod storage;
pub(crate) mod store;
#[cfg(test)]
mod tests;
pub(crate) mod variables;
mod window;

pub(crate) use index::SETTINGS;
pub(crate) use window::Open;

use gpui_kit::component::input::{InputEvent, InputState};
use gpui_kit::*;
use graft_core::{LocalEngine, StorageLimits, StorageState, config::Layers, sources::NetworkSettings};
use graft_tokens as tk;
use std::{collections::HashMap, future::Future, path::PathBuf, sync::Arc};

use crate::bridge::{EngineBridge, Severity};
use crate::canvas::{CanvasView, settings::CanvasSettings};
use crate::dialog::form::Problem;
use crate::follow::Follow;
use crate::icons::Icon;
use rows::{Row, Section};

/// The Preferences pages, in the order of the list. Approvals is a section of the Agents page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Page {
    General,
    Appearance,
    Canvas,
    Models,
    Storage,
    Performance,
    Python,
    Plugins,
    Agents,
    Approvals,
    Variables,
    Network,
    Keys,
}

impl Page {
    pub(crate) const LIST: [Page; 12] = [
        Page::General,
        Page::Appearance,
        Page::Canvas,
        Page::Models,
        Page::Storage,
        Page::Performance,
        Page::Python,
        Page::Plugins,
        Page::Agents,
        Page::Variables,
        Page::Network,
        Page::Keys,
    ];

    pub fn title(self) -> &'static str {
        match self {
            Page::General => "General",
            Page::Appearance => "Appearance",
            Page::Canvas => "Canvas",
            Page::Models => "Models",
            Page::Storage => "Storage",
            Page::Performance => "Performance",
            Page::Python => "Python and Media",
            Page::Plugins => "Plugins",
            Page::Agents | Page::Approvals => "Agents and Approvals",
            Page::Variables => "Variables",
            Page::Network => "Network",
            Page::Keys => "Keyboard Shortcuts",
        }
    }

    fn icon(self) -> Icon {
        match self {
            Page::General => Icon::Settings,
            Page::Appearance => Icon::Eye,
            Page::Canvas => Icon::Grid,
            Page::Models => Icon::Models,
            Page::Storage => Icon::Stack,
            Page::Performance => Icon::Bolt,
            Page::Python => Icon::Terminal,
            Page::Plugins => Icon::Plug,
            Page::Agents | Page::Approvals => Icon::Shield,
            Page::Variables => Icon::Lock,
            Page::Network => Icon::Globe,
            Page::Keys => Icon::Keyboard,
        }
    }

    /// A page by its short name (the dev launcher's `--preferences <page>`).
    #[cfg(feature = "dev")]
    pub fn parse(s: &str) -> Option<Page> {
        let s = s.to_ascii_lowercase();
        match s.as_str() {
            "mcp" => Some(Page::Agents),
            "keys" => Some(Page::Keys),
            "approvals" => Some(Page::Approvals),
            _ => Page::LIST.into_iter().find(|p| p.title().to_ascii_lowercase().starts_with(&s)),
        }
    }
}

/// What the window asks the shell for.
pub enum PrefsEvent {
    /// Open the Python setup screen (Run Setup, after a Rebuild).
    OpenSetup,
    OpenPlugins,
    ReloadPlugins,
    Quit,
}

impl EventEmitter<PrefsEvent> for PrefsWindow {}

/// What a row says when a change could not be written; the reason goes to the Log.
const NOT_SAVED: &str = "This could not be saved. The Log has the reason.";

pub struct PrefsWindow {
    bridge: Entity<EngineBridge>,
    canvas: Entity<CanvasView>,
    /// The page on screen, unless the search has words.
    page: Page,
    search: Entity<InputState>,
    /// The section to scroll to at the next draw.
    go_to: Option<SharedString>,
    follow: Follow,
    focus: FocusHandle,
    /// The list of pages: one stop for Tab, the arrows go from page to page.
    list: FocusHandle,
    list_scroll: ScrollHandle,
    page_focus: FocusHandle,
    /// The user config file every page writes (none: this platform names no config folder).
    user_file: Option<PathBuf>,
    /// What replaces a setting (environment, development config), by the id of its row.
    overrides: HashMap<&'static str, String>,
    /// What the last change of a row said, shown in the row.
    said: HashMap<SharedString, (String, tk::ColorRole)>,
    /// The old details files that are being tidied up.
    tidying: Option<details::Tidying>,
    /// The rows that say "Saved" now, each with the number of its change.
    fresh: HashMap<SharedString, u64>,
    changes: u64,
    /// Whether each secret is stored (`Err`: the keychain did not answer), by its row.
    secrets: HashMap<&'static str, Result<bool, String>>,
    net: NetworkSettings,
    media: crate::media::MediaConfig,
    /// The ffmpeg the media layer found.
    media_found: Option<(String, tk::ColorRole)>,
    perf: performance::Performance,
    /// Why Python was not restarted.
    restart_said: Option<String>,
    /// A test's Python that runs.
    #[cfg(test)]
    python_on: bool,
    limits: StorageLimits,
    storage: Option<StorageState>,
    /// The questions about the storage so far, and the latest of them that was answered.
    storage_asked: u64,
    storage_heard: u64,
    /// What the bridge had last: it speaks of other things too, and then its state is an old one.
    storage_told: Option<StorageState>,
    /// The client the Agents page shows the configuration of, and whether it was just copied.
    agent_client: agents::Client,
    copied: bool,
    /// The remembered approvals (`None` until they are read).
    remembered: Option<Vec<graft_core::RememberedApproval>>,
    busy: bool,
    /// The Python environments nothing uses.
    old_envs: Vec<graft_core::OldEnv>,
    /// The variables (`None` until read).
    vars: Option<Result<Vec<graft_core::variables::VariableInfo>, String>>,
    /// The Keyboard Shortcuts row waiting for its new keys (an index into the default keymap).
    key_recording: Option<usize>,
    canvas_seen: CanvasSettings,
    place: Option<window::Place>,
    _subscriptions: Vec<Subscription>,
}

impl PrefsWindow {
    pub(crate) fn new(bridge: Entity<EngineBridge>, canvas: Entity<CanvasView>, layers: Layers, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let search = cx.new(|cx| InputState::new(window, cx).placeholder("Search settings"));
        let engine = bridge.read(cx).engine().cloned();
        // The files as they are now: the engine's own copy is from its start.
        let config = graft_core::Config::load_from(&layers).map(|(c, _)| c).ok().or_else(|| engine.as_ref().map(|e| e.config.clone()));
        let media = config.as_ref().map(|c| c.media.clone()).unwrap_or_default();
        let subscriptions = vec![
            cx.observe(&bridge, |this, bridge, cx| {
                let told = bridge.read(cx).storage().cloned();
                if told.is_some() && told != this.storage_told {
                    (this.storage, this.storage_told) = (told.clone(), told);
                }
                cx.notify();
            }),
            cx.observe(&canvas, |this, canvas, cx| {
                let now = canvas.read(cx).canvas_settings();
                if std::mem::replace(&mut this.canvas_seen, now) != now {
                    cx.notify();
                }
            }),
            cx.subscribe(&search, |this, _, event: &InputEvent, cx| {
                if matches!(event, InputEvent::Change) {
                    this.follow.scroll.set_offset(Point::default());
                    cx.notify();
                }
            }),
            // Approvals may have been answered, and options switched in a menu, in the main window.
            cx.observe_window_activation(window, |this, window, cx| {
                if window.is_window_active() {
                    this.load_remembered(cx);
                    this.load_variables(cx);
                    this.load_storage(cx);
                    cx.notify();
                }
            }),
        ];
        let mut this = Self {
            canvas_seen: canvas.read(cx).canvas_settings(),
            limits: engine.as_ref().map(|e| e.storage_limits()).unwrap_or_default(),
            bridge,
            canvas,
            page: Page::General,
            search,
            go_to: None,
            follow: Follow::default(),
            focus: cx.focus_handle(),
            list: cx.focus_handle().tab_stop(true),
            list_scroll: ScrollHandle::new(),
            page_focus: cx.focus_handle(),
            overrides: store::overrides(&layers),
            user_file: layers.user_file,
            said: HashMap::new(),
            tidying: None,
            fresh: HashMap::new(),
            changes: 0,
            secrets: HashMap::new(),
            net: NetworkSettings::load(),
            media: crate::media::MediaConfig { ffmpeg: media.ffmpeg, ffprobe: media.ffprobe },
            media_found: None,
            perf: performance::Performance::of(config.as_ref()),
            restart_said: None,
            #[cfg(test)]
            python_on: false,
            storage: None,
            storage_asked: 0,
            storage_heard: 0,
            storage_told: None,
            agent_client: agents::Client::default(),
            copied: false,
            remembered: None,
            busy: false,
            old_envs: Vec::new(),
            vars: None,
            key_recording: None,
            place: None,
            _subscriptions: subscriptions,
        };
        this.check_media(cx);
        this.load_remembered(cx);
        this.load_variables(cx);
        this.load_storage(cx);
        this.load_old_envs(cx);
        for secret in models::SECRETS {
            this.read_secret(secret, cx);
        }
        this
    }

    fn engine(&self, cx: &App) -> Option<Arc<LocalEngine>> {
        self.bridge.read(cx).engine().cloned()
    }

    /// The words of the search, in lower case.
    fn query(&self, cx: &App) -> String {
        self.search.read(cx).value().trim().to_lowercase()
    }

    /// Shows a page, with the search cleared.
    pub(crate) fn show_page(&mut self, page: Page, window: &mut Window, cx: &mut Context<Self>) {
        self.search.update(cx, |s, cx| s.set_value("", window, cx));
        self.page = if page == Page::Approvals { Page::Agents } else { page };
        self.go_to = (page == Page::Approvals).then(|| agents::APPROVALS.into());
        self.follow.scroll.set_offset(Point::default());
        self.list_scroll.scroll_to_item(Page::LIST.iter().position(|p| *p == self.page).unwrap_or(0));
        cx.notify();
    }

    /// Shows one setting: the page it is on, narrowed to it by the search.
    pub(crate) fn show_setting(&mut self, page: Page, title: &str, window: &mut Window, cx: &mut Context<Self>) {
        self.show_page(page, window, cx);
        self.search.update(cx, |s, cx| s.set_value(title.to_owned(), window, cx));
    }

    /// The page, and what the search says.
    #[cfg(test)]
    pub(crate) fn shows(&self, cx: &App) -> (Page, String) {
        (self.page, self.search.read(cx).value().to_string())
    }

    fn sections(&self, page: Page, cx: &Context<Self>) -> Vec<Section> {
        match page {
            Page::General => self.general_page(cx),
            Page::Appearance => self.appearance_page(cx),
            Page::Canvas => self.canvas_page(cx),
            Page::Models => self.models_page(cx),
            Page::Storage => self.storage_page(cx),
            Page::Performance => self.performance_page(cx),
            Page::Python => self.python_page(cx),
            Page::Plugins => self.plugins_page(cx),
            Page::Agents | Page::Approvals => self.agents_page(cx),
            Page::Variables => self.variables_page(cx),
            Page::Network => self.network_page(cx),
            Page::Keys => self.keys_page(cx),
        }
    }

    /// A row, with what its last change said and what replaces it.
    fn row(&self, id: impl Into<SharedString>, title: impl Into<SharedString>, about: impl Into<SharedString>, cx: &Context<Self>) -> Row {
        let id = id.into();
        let said = self.said.get(&id).cloned();
        let replaced = self.overrides.get(id.as_ref()).cloned();
        let mut row = Row::new(cx.entity(), id.clone(), title, about).saved(self.fresh.contains_key(&id));
        if let Some((text, ink)) = said {
            row = row.note(text, ink);
        }
        match replaced {
            Some(why) => row.note(why, tk::ColorRole::Warn),
            None => row,
        }
    }

    fn say(&mut self, row: impl Into<SharedString>, text: impl Into<String>, ink: tk::ColorRole, cx: &mut Context<Self>) {
        self.said.insert(row.into(), (text.into(), ink));
        cx.notify();
    }

    /// The change of a row is kept: it says "Saved" for a moment, in place of what it said before.
    fn saved(&mut self, row: impl Into<SharedString>, cx: &mut Context<Self>) {
        let row = row.into();
        self.changes += 1;
        let change = self.changes;
        self.said.remove(&row);
        self.fresh.insert(row.clone(), change);
        cx.notify();
        cx.spawn(async move |this, cx| {
            cx.background_executor().timer(tk::timing::SAVED_NOTE).await;
            this.update(cx, |this, cx| {
                if this.fresh.get(&row) == Some(&change) {
                    this.fresh.remove(&row);
                    cx.notify();
                }
            })
            .ok();
        })
        .detach();
    }

    /// Says in the row whether its change was kept; the reason of a failure goes to the Log.
    fn done(&mut self, row: impl Into<SharedString>, result: Result<(), String>, cx: &mut Context<Self>) {
        let row = row.into();
        match result {
            Ok(()) => self.saved(row, cx),
            // It holds until Graft quits, and says so.
            Err(why) if why == crate::folders::NOT_KEPT => self.say(row, why, tk::ColorRole::Warn, cx),
            Err(why) => {
                let line = format!("{row} was not saved: {why}");
                self.bridge.update(cx, |b, cx| b.note(Severity::Error, "preferences", line, cx));
                self.say(row, NOT_SAVED, tk::ColorRole::Error, cx);
            }
        }
    }

    /// Writes the user config file; the row says how it went.
    fn save_config(&mut self, row: &'static str, cx: &mut Context<Self>, change: impl FnOnce(&mut toml_edit::DocumentMut)) {
        let result = match &self.user_file {
            Some(file) => store::update(file, change),
            None => Err(crate::folders::NOT_KEPT.into()),
        };
        self.done(row, result, cx);
    }

    /// Esc: the search is cleared; with nothing in it the window closes.
    fn escape(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.key_recording.is_some() {
            return cx.propagate();
        }
        if self.query(cx).is_empty() {
            return window.remove_window();
        }
        self.search.update(cx, |s, cx| s.set_value("", window, cx));
        cx.notify();
    }

    /// Opens the config file in the system's editor (made when there is none yet).
    fn open_config(&mut self, cx: &mut Context<Self>) {
        let Some(file) = self.user_file.clone() else { return };
        if !file.is_file() && store::update(&file, |_| {}).is_err() {
            return;
        }
        cx.open_with_system(&file);
    }
}

/// The Save of a dialog: `work` runs off the window's thread; what it gives goes to `then`, and a problem stays in the
/// dialog, which stays open.
fn answer<T: Send + 'static>(
    view: &WeakEntity<PrefsWindow>,
    cx: &mut App,
    work: impl Future<Output = Result<T, Problem>> + Send + 'static,
    then: impl FnOnce(&mut PrefsWindow, T, &mut Context<PrefsWindow>) + 'static,
) -> Task<Result<(), Problem>> {
    let (got, view) = (crate::rt::spawn(work), view.clone());
    cx.spawn(async move |cx| {
        let got = got.recv().await.unwrap_or_else(|_| Err(Problem::of("This did not work. Try again.")))?;
        view.update(cx, |this, cx| then(this, got, cx)).ok();
        Ok(())
    })
}
