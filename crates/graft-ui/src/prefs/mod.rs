//! Preferences (Edit > Preferences…, Ctrl+,): a window of its own beside the main one. A search field over the
//! list of pages at the left, one setting per row at the right (`rows`). Every change takes effect and is saved at
//! once (the user config file, the canvas settings file, the OS keychain); a text field is saved with Enter or when
//! it is left. Each page is a module that gives its sections.

mod agent_config;
mod agents;
pub(crate) mod appearance;
mod approvals;
mod canvas;
mod general;
pub(crate) mod keymap;
mod keys;
mod media;
mod models;
mod network;
mod performance;
mod plugins;
mod python;
mod rows;
pub(crate) mod variables;
pub(crate) mod store;
#[cfg(test)]
mod tests;
mod window;

pub(crate) use window::Open;

use gpui_kit::component::{
    Sizable as _,
    button::Button,
    input::{InputEvent, InputState},
    setting::{SelectIndex, SettingGroup, SettingPage, Settings, SettingsState},
};
use gpui_kit::*;
use graft_core::{LocalEngine, config::Layers, sources::NetworkSettings};
use graft_tokens as tk;
use std::{collections::HashMap, path::PathBuf, sync::Arc};

use crate::actions::{self, ctx};
use crate::bridge::EngineBridge;
use crate::canvas::{CanvasView, settings::CanvasSettings};
use crate::theme::{self, StyledExt};
use rows::Row;

/// The Preferences pages, in the order of the list. Approvals is a section of the Agents page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Page {
    General,
    Appearance,
    Canvas,
    Models,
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
    const LIST: [Page; 11] = [Page::General, Page::Appearance, Page::Canvas, Page::Models, Page::Performance, Page::Python, Page::Plugins, Page::Agents, Page::Variables, Page::Network, Page::Keys];

    pub fn title(self) -> &'static str {
        match self {
            Page::General => "General",
            Page::Appearance => "Appearance",
            Page::Canvas => "Canvas",
            Page::Models => "Models",
            Page::Performance => "Performance",
            Page::Python => "Python and Media",
            Page::Plugins => "Plugins",
            Page::Agents | Page::Approvals => "Agents and Approvals",
            Page::Variables => "Variables",
            Page::Network => "Network",
            Page::Keys => "Keyboard Shortcuts",
        }
    }

    fn index(self) -> SelectIndex {
        let list = if self == Page::Approvals { Page::Agents } else { self };
        SelectIndex { page_ix: Page::LIST.iter().position(|p| *p == list).unwrap_or(0), group_ix: (self == Page::Approvals).then_some(agents::APPROVALS_SECTION) }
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

/// The text fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Field {
    Workflows,
    Outputs,
    Downloads,
    /// A model folder to add.
    NewFolder,
    HfToken,
    CivitaiKey,
    Ffmpeg,
    Ffprobe,
    HfMirror,
    PypiMirror,
    /// The Variables form: NAME, value, and a secret's "Only send to" sites.
    VarName,
    VarValue,
    VarSites,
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

pub struct PrefsWindow {
    bridge: Entity<EngineBridge>,
    canvas: Entity<CanvasView>,
    /// The page on screen and the search.
    settings: Entity<SettingsState>,
    focus: FocusHandle,
    /// The user config file every page writes (none: this platform names no config folder).
    user_file: Option<PathBuf>,
    /// What replaces a setting (environment, development config), by the id of its row.
    overrides: HashMap<&'static str, String>,
    /// What the last change of a row said, shown in the row.
    said: HashMap<SharedString, (String, tk::ColorRole)>,
    fields: HashMap<Field, Entity<InputState>>,
    /// The text each field stands for when nobody types in it, and the text last tried.
    saved: HashMap<Field, String>,
    tried: HashMap<Field, String>,
    /// Field texts to set at the next draw.
    refill: Vec<(Field, String)>,
    /// Whether each secret is stored (`Err`: the keychain did not answer), by its row.
    secrets: HashMap<&'static str, Result<bool, String>>,
    net: NetworkSettings,
    /// The ffmpeg the media layer found.
    media_found: Option<(String, tk::ColorRole)>,
    perf: performance::Performance,
    /// The client the Agents page shows the configuration of, and whether it was just copied.
    agent_client: agents::Client,
    copied: bool,
    /// The remembered approvals (`None` until they are read).
    remembered: Option<Vec<graft_core::RememberedApproval>>,
    busy: bool,
    /// The Python environments nothing uses, and whether Remove… was clicked.
    old_envs: Vec<graft_core::OldEnv>,
    old_envs_confirm: bool,
    /// Variables: the list (`None` until read), the form's Secret switch, the saved variable being edited, the one
    /// Delete was clicked on once, and what the value field shows.
    vars: Option<Result<Vec<graft_core::variables::VariableInfo>, String>>,
    var_secret: bool,
    var_editing: Option<String>,
    var_confirm: Option<String>,
    var_mask_dirty: bool,
    var_hint: &'static str,
    /// The Keyboard Shortcuts row waiting for its new keys (an index into the default keymap).
    key_recording: Option<usize>,
    canvas_seen: CanvasSettings,
    place: Option<window::Place>,
    /// The page the window opened with: its sections are unfolded in the list.
    first: Page,
    _subscriptions: Vec<Subscription>,
}

impl PrefsWindow {
    pub(crate) fn new(bridge: Entity<EngineBridge>, canvas: Entity<CanvasView>, layers: Layers, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let settings = cx.new(|cx| SettingsState::new(window, cx));
        let engine = bridge.read(cx).engine().cloned();
        // The files as they are now: the engine's own copy is from its start.
        let config = graft_core::Config::load_from(&layers).map(|(c, _)| c).ok().or_else(|| engine.as_ref().map(|e| e.config.clone()));
        let net = NetworkSettings::load();
        let shown = |p: Option<PathBuf>| p.map(|p| p.display().to_string()).unwrap_or_default();
        let media = config.as_ref().map(|c| c.media.clone()).unwrap_or_default();
        let texts = [
            (Field::Workflows, "Graft Workflows in your documents", shown(engine.as_ref().map(|e| e.workflows_folder()))),
            (Field::Outputs, "Graft's own folder", shown(engine.as_ref().map(|e| e.outputs_folder()))),
            (Field::Downloads, "Graft's own folder", shown(engine.as_ref().map(|e| e.download_folder()))),
            (Field::NewFolder, "Type a folder and press Enter", String::new()),
            (Field::HfToken, "Paste a token with read access", String::new()),
            (Field::CivitaiKey, "Paste a key", String::new()),
            (Field::Ffmpeg, "Found automatically", shown(media.ffmpeg)),
            (Field::Ffprobe, "Found automatically", shown(media.ffprobe)),
            (Field::HfMirror, graft_core::sources::network::DEFAULT_HF_ENDPOINT, net.hf_endpoint.clone().unwrap_or_default()),
            (Field::PypiMirror, "https://pypi.org/simple", net.pypi_index.clone().unwrap_or_default()),
            (Field::VarName, variables::field_hints()[0].1, String::new()),
            (Field::VarValue, variables::field_hints()[1].1, String::new()),
            (Field::VarSites, variables::field_hints()[2].1, String::new()),
        ];
        let mut subscriptions = vec![
            cx.observe(&bridge, |this, _, cx| {
                this.follow_folders(cx);
                cx.notify();
            }),
            cx.observe(&canvas, |this, canvas, cx| {
                let now = canvas.read(cx).canvas_settings();
                if std::mem::replace(&mut this.canvas_seen, now) != now {
                    cx.notify();
                }
            }),
            // Approvals may have been answered, and options switched in a menu, in the main window.
            cx.observe_window_activation(window, |this, window, cx| {
                if window.is_window_active() {
                    this.load_remembered(cx);
                    this.load_variables(cx);
                    cx.notify();
                }
            }),
        ];
        let (mut fields, mut saved) = (HashMap::new(), HashMap::new());
        for (field, hint, text) in texts {
            let secret = matches!(field, Field::HfToken | Field::CivitaiKey);
            let state = cx.new(|cx| InputState::new(window, cx).placeholder(hint).default_value(text.clone()).masked(secret));
            subscriptions.push(cx.subscribe(&state, move |this, _, event: &InputEvent, cx| match event {
                InputEvent::PressEnter { .. } => this.commit(field, true, cx),
                InputEvent::Blur => this.commit(field, false, cx),
                _ => {}
            }));
            fields.insert(field, state);
            saved.insert(field, text);
        }
        let mut this = Self {
            canvas_seen: canvas.read(cx).canvas_settings(),
            bridge,
            canvas,
            settings,
            focus: cx.focus_handle(),
            overrides: store::overrides(&layers),
            user_file: layers.user_file,
            said: HashMap::new(),
            fields,
            saved,
            tried: HashMap::new(),
            refill: Vec::new(),
            secrets: HashMap::new(),
            net,
            media_found: None,
            perf: performance::Performance::of(config.as_ref()),
            agent_client: agents::Client::default(),
            copied: false,
            remembered: None,
            busy: false,
            old_envs: Vec::new(),
            old_envs_confirm: false,
            vars: None,
            var_secret: false,
            var_editing: None,
            var_confirm: None,
            var_mask_dirty: false,
            var_hint: "",
            key_recording: None,
            place: None,
            first: Page::General,
            _subscriptions: subscriptions,
        };
        this.check_media(cx);
        this.load_remembered(cx);
        this.load_variables(cx);
        this.load_old_envs(cx);
        for secret in models::SECRETS {
            this.read_secret(secret, cx);
        }
        this
    }

    fn engine(&self, cx: &App) -> Option<Arc<LocalEngine>> {
        self.bridge.read(cx).engine().cloned()
    }

    /// Shows a page, with the search cleared.
    pub(crate) fn show_page(&mut self, page: Page, window: &mut Window, cx: &mut Context<Self>) {
        self.settings.update(cx, |s, cx| {
            s.set_query("", window, cx);
            s.set_selected_index(page.index(), cx);
        });
        cx.notify();
    }

    /// A row, with what its last change said and what replaces it.
    fn row(&self, id: impl Into<SharedString>, title: impl Into<SharedString>, about: impl Into<SharedString>, cx: &Context<Self>) -> Row {
        let id = id.into();
        let said = self.said.get(&id).cloned();
        let replaced = self.overrides.get(id.as_ref()).cloned();
        let mut row = Row::new(cx.entity(), id, title, about);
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

    /// Writes the user config file; the row says why when it could not.
    fn save_config(&mut self, row: &'static str, cx: &mut Context<Self>, change: impl FnOnce(&mut toml_edit::DocumentMut)) {
        let done = match &self.user_file {
            Some(file) => store::update(file, change),
            None => Err(crate::folders::NOT_KEPT.into()),
        };
        match done {
            Ok(()) => {
                self.said.remove(row);
                cx.notify();
            }
            Err(e) => self.say(row, e, tk::ColorRole::Error, cx),
        }
    }

    fn text(&self, field: Field, cx: &App) -> String {
        self.fields[&field].read(cx).value().trim().to_owned()
    }

    /// Puts a text into a field as the one it stands for.
    fn fill(&mut self, field: Field, text: String) {
        self.saved.insert(field, text.clone());
        self.tried.remove(&field);
        self.refill.push((field, text));
    }

    /// Saves a field: with Enter, or when it is left with another text than the one it stands for.
    fn commit(&mut self, field: Field, enter: bool, cx: &mut Context<Self>) {
        let text = self.text(field, cx);
        if !enter && (self.saved.get(&field) == Some(&text) || self.tried.get(&field) == Some(&text)) {
            return;
        }
        self.tried.insert(field, text.clone());
        match field {
            Field::Workflows | Field::Outputs | Field::Downloads => self.save_folder(field, text, cx),
            Field::Ffmpeg | Field::Ffprobe => self.save_media(field, text, cx),
            Field::HfMirror | Field::PypiMirror => self.save_mirror(field, &text, cx),
            Field::NewFolder if enter => self.add_typed_folder(text, cx),
            Field::HfToken | Field::CivitaiKey if enter => self.save_secret(field, cx),
            Field::VarName | Field::VarValue | Field::VarSites if enter => self.save_variable(cx),
            Field::NewFolder | Field::HfToken | Field::CivitaiKey | Field::VarName | Field::VarValue | Field::VarSites => {}
        }
    }

    /// The window goes: what is typed is saved like a field that is left.
    fn commit_all(&mut self, cx: &mut Context<Self>) {
        for field in self.fields.keys().copied().collect::<Vec<_>>() {
            self.commit(field, false, cx);
        }
    }

    /// Esc: a text that was typed goes back; with nothing being edited the window closes.
    fn escape(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.key_recording.is_some() {
            return cx.propagate();
        }
        let editing = self.fields.iter().find(|(f, s)| s.focus_handle(cx).is_focused(window) && self.saved[f] != self.text(**f, cx)).map(|(f, _)| *f);
        match editing {
            Some(field) => {
                let text = self.saved[&field].clone();
                self.fill(field, text);
                cx.notify();
            }
            None => window.remove_window(),
        }
    }

    fn close(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.key_recording.is_some() {
            return cx.propagate();
        }
        self.commit_all(cx);
        window.remove_window();
    }

    /// Opens the config file in the system's editor (made when there is none yet).
    fn open_config(&mut self, cx: &mut Context<Self>) {
        let Some(file) = self.user_file.clone() else { return };
        if !file.is_file() && store::update(&file, |_| {}).is_err() {
            return;
        }
        cx.open_with_system(&file);
    }

    fn page(&self, page: Page, cx: &Context<Self>) -> SettingPage {
        let sections: Vec<SettingGroup> = match page {
            Page::General => self.general_page(cx),
            Page::Appearance => self.appearance_page(cx),
            Page::Canvas => self.canvas_page(cx),
            Page::Models => self.models_page(cx),
            Page::Performance => self.performance_page(cx),
            Page::Python => self.python_page(cx),
            Page::Plugins => self.plugins_page(cx),
            Page::Agents | Page::Approvals => self.agents_page(cx),
            Page::Variables => self.variables_page(cx),
            Page::Network => self.network_page(cx),
            Page::Keys => self.keys_page(cx),
        };
        let title = tk::font(tk::TypeRole::NodeTitle);
        let header = StyleRefinement::default()
            .border_b_0()
            .pl(theme::px_space(tk::Space::Xxl))
            .pt(theme::px_space(tk::Space::Xl))
            .pr(theme::scaled(tk::prefs::HEADER_BUTTON))
            .text_size(theme::scaled(title.size))
            .font_weight(FontWeight(f32::from(title.weight)));
        SettingPage::new(page.title()).default_open(page.index().page_ix == self.first.index().page_ix).header_style(&header).groups(sections)
    }
}

impl Render for PrefsWindow {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        for (field, text) in std::mem::take(&mut self.refill) {
            self.fields[&field].update(cx, |s, cx| s.set_value(text, window, cx));
        }
        self.variables_draw(window, cx);
        let pages: Vec<SettingPage> = Page::LIST.into_iter().map(|p| self.page(p, cx)).collect();
        let open = self.user_file.is_some().then(|| {
            div()
                .absolute()
                .top(theme::px_space(tk::Space::L))
                .right(theme::px_space(tk::Space::Xxl))
                .child(Button::new("prefs-open-config").label("Open config.toml").outline().small().on_click(cx.listener(|this, _, _, cx| this.open_config(cx))))
        });
        div()
            .id("prefs-window")
            .role(Role::Group)
            .aria_label("Preferences")
            .key_context(ctx::SHELL)
            .track_focus(&self.focus)
            .capture_key_down(cx.listener(|this, e: &KeyDownEvent, _, cx| this.record_key(e, cx)))
            .on_action(cx.listener(|this, _: &actions::CloseOverlay, window, cx| this.escape(window, cx)))
            .on_action(cx.listener(|this, _: &actions::CloseWorkflow, window, cx| this.close(window, cx)))
            .on_action(cx.listener(|this, a: &actions::ShowPreferences, window, cx| match this.key_recording {
                Some(_) => cx.propagate(),
                None => this.show_page(a.page, window, cx),
            }))
            .on_action(cx.listener(|this, _: &actions::Quit, _, cx| match this.key_recording {
                Some(_) => cx.propagate(),
                None => cx.emit(PrefsEvent::Quit),
            }))
            .size_full()
            .flex()
            .flex_col()
            .bg(theme::color(tk::ColorRole::Background))
            .text_color(theme::color(tk::ColorRole::Foreground))
            .type_role(tk::TypeRole::Ui)
            // Windows: the title bar is ours (the same bar as the main window's).
            .children(cfg!(target_os = "windows").then(|| crate::titlebar::window_title_bar(div().type_role(tk::TypeRole::Title).child("Preferences"))))
            .child(
                div()
                    .relative()
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .child(Settings::new("prefs").state(&self.settings).sidebar_width(theme::scaled(tk::prefs::SIDEBAR)).sidebar_size_range(theme::scaled(tk::prefs::SIDEBAR_MIN)..theme::scaled(tk::prefs::SIDEBAR_MAX)).pages(pages))
                    .children(open),
            )
    }
}
