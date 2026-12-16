//! Preferences (Edit > Preferences…, Ctrl+,): one window with a sidebar of pages. Every change takes
//! effect and is saved at once (the user config file, the canvas settings file, the OS keychain); there
//! is no OK or Apply. Pages: General, Python, Models, Plugins, Approvals, Agents (MCP), Media programs,
//! Canvas, Appearance and Keyboard Shortcuts, each in its own module.

mod agent_config;
mod agents;
pub(crate) mod appearance;
mod approvals;
mod canvas;
mod general;
mod keys;
pub(crate) mod keymap;
mod media;
mod models;
mod pages;
mod performance;
mod plugins;
mod python;
mod shell;
pub(crate) mod store;
mod ui;

pub use pages::ExtraPage;

use gpui_kit::component::input::InputState;
use gpui_kit::*;
use graft_core::LocalEngine;
use graft_tokens as tk;
use std::{path::PathBuf, sync::Arc};

use crate::actions::ctx;
use crate::bridge::EngineBridge;
use crate::canvas::CanvasView;
use crate::chrome::icon_button;
use crate::icons::Icon;
use crate::theme::{self, StyledExt};

/// The Preferences pages, in sidebar order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Page {
    General,
    Python,
    Models,
    Performance,
    Plugins,
    Approvals,
    Agents,
    Media,
    Canvas,
    Appearance,
    Keys,
    /// A page a lane module registered in [`pages::EXTRA`] (the index).
    Extra(u8),
}

impl Page {
    pub const ALL: [Page; 11] = [Page::General, Page::Python, Page::Models, Page::Performance, Page::Plugins, Page::Approvals, Page::Agents, Page::Media, Page::Canvas, Page::Appearance, Page::Keys];

    /// The built-in pages, then the registered pages that are enabled.
    pub fn all() -> Vec<Page> {
        Page::ALL.into_iter().chain(pages::shown().map(|(i, _)| Page::Extra(i))).collect()
    }

    pub fn title(self) -> &'static str {
        match self {
            Page::General => "General",
            Page::Python => "Python",
            Page::Models => "Models",
            Page::Performance => "Performance",
            Page::Plugins => "Plugins",
            Page::Approvals => "Approvals",
            Page::Agents => "Agents (MCP)",
            Page::Media => "Media programs",
            Page::Canvas => "Canvas",
            Page::Appearance => "Appearance",
            Page::Keys => "Keyboard Shortcuts",
            Page::Extra(i) => pages::EXTRA.get(i as usize).map_or("", |p| p.title),
        }
    }

    /// A page by its short name (the dev launcher's `--preferences <page>`).
    #[cfg(feature = "dev")]
    pub fn parse(s: &str) -> Option<Page> {
        let s = s.to_ascii_lowercase();
        Page::all().into_iter().find(|p| p.title().to_ascii_lowercase().starts_with(&s) || (s == "mcp" && *p == Page::Agents) || (s == "keys" && *p == Page::Keys))
    }
}

/// A text field whose text is replaced at the next draw (a folder dialog's answer, a cleared token).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Field {
    Outputs,
    NewFolder,
    Token,
    DownloadDir,
}

/// What the window asks the shell for.
pub enum PrefsEvent {
    Closed,
    /// Open the Python setup screen (Run Setup, after a Rebuild).
    OpenSetup,
    OpenPlugins,
    ReloadPlugins,
}

impl EventEmitter<PrefsEvent> for PrefsWindow {}

pub struct PrefsWindow {
    pub(super) bridge: Entity<EngineBridge>,
    pub(super) canvas: Entity<CanvasView>,
    pub(super) page: Page,
    focus: FocusHandle,
    /// The user config file every page writes (none: this platform names no config folder).
    pub(super) user_file: Option<PathBuf>,
    /// What replaces the settings written here at the next start (environment, development config).
    pub(super) overrides: store::Overrides,
    /// What the last change on the page said.
    pub(super) status: Option<(String, tk::ColorRole)>,
    /// What the last change of the outputs folder and of the download folder said, shown under its field.
    pub(super) outputs_said: Option<(String, tk::ColorRole)>,
    pub(super) download_said: Option<(String, tk::ColorRole)>,
    pub(super) outputs: Entity<InputState>,
    pub(super) new_folder: Entity<InputState>,
    pub(super) token: Entity<InputState>,
    /// Whether a Hugging Face token is stored (`Err`: the keychain did not answer).
    pub(super) token_state: Option<Result<bool, String>>,
    pub(super) download_dir: Entity<InputState>,
    pub(super) ffmpeg: Entity<InputState>,
    pub(super) ffprobe: Entity<InputState>,
    pub(super) media_status: Option<(String, tk::ColorRole)>,
    /// The worker and preview settings the Performance page shows.
    pub(super) perf: performance::Performance,
    /// Which Copy button was pressed last (its row shows "Copied").
    pub(super) copied: Option<&'static str>,
    /// The client the Agents page shows the configuration of.
    pub(super) agent_client: agents::Client,
    /// The remembered approvals, read when the Approvals page opens (`None` until then).
    pub(super) remembered: Option<Vec<graft_core::RememberedApproval>>,
    pub(super) busy: bool,
    /// The Keyboard Shortcuts row waiting for its new keys (an index into the default keymap).
    pub(super) key_recording: Option<usize>,
    /// Field texts to set at the next draw.
    pub(super) refill: Vec<(Field, String)>,
}

impl PrefsWindow {
    pub fn new(bridge: Entity<EngineBridge>, canvas: Entity<CanvasView>, page: Page, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let engine = bridge.read(cx).engine().cloned();
        let field = |window: &mut Window, cx: &mut Context<Self>, value: String, hint: &'static str| cx.new(|cx| InputState::new(window, cx).placeholder(hint).default_value(value));
        let outputs = field(window, cx, engine.as_ref().map(|e| e.outputs_folder().display().to_string()).unwrap_or_default(), "Outputs folder");
        let new_folder = field(window, cx, String::new(), "A models folder");
        let token = cx.new(|cx| InputState::new(window, cx).placeholder("Hugging Face token (read access)").masked(true));
        let download_dir = field(window, cx, engine.as_ref().map(|e| e.download_folder().display().to_string()).unwrap_or_default(), "Download folder");
        let (ffmpeg_now, ffprobe_now) = engine.as_ref().map(|e| (e.config.media.ffmpeg.clone(), e.config.media.ffprobe.clone())).unwrap_or_default();
        let shown = |p: Option<PathBuf>| p.map(|p| p.display().to_string()).unwrap_or_default();
        let ffmpeg = field(window, cx, shown(ffmpeg_now), "Automatic");
        let ffprobe = field(window, cx, shown(ffprobe_now), "Automatic");
        let mut this = Self {
            bridge,
            canvas,
            page,
            focus: cx.focus_handle(),
            user_file: store::user_file(),
            overrides: store::Overrides::read(),
            status: None,
            outputs_said: None,
            download_said: None,
            outputs,
            new_folder,
            token,
            token_state: None,
            download_dir,
            ffmpeg,
            ffprobe,
            media_status: None,
            perf: performance::Performance::read(engine.as_ref().map(|e| &e.config)),
            copied: None,
            agent_client: agents::Client::default(),
            remembered: None,
            busy: false,
            key_recording: None,
            refill: Vec::new(),
        };
        this.check_media(cx);
        this.refresh_token(cx);
        if page == Page::Approvals {
            this.load_remembered(cx);
        }
        this
    }

    pub fn focus_handle(&self) -> FocusHandle {
        self.focus.clone()
    }

    pub(crate) fn engine(&self, cx: &App) -> Option<Arc<LocalEngine>> {
        self.bridge.read(cx).engine().cloned()
    }

    pub fn show_page(&mut self, page: Page, cx: &mut Context<Self>) {
        if self.page != page {
            self.page = page;
            self.status = None;
            self.copied = None;
            if page == Page::Approvals {
                self.load_remembered(cx);
            }
        }
        cx.notify();
    }

    pub(crate) fn say(&mut self, text: impl Into<String>, ink: tk::ColorRole, cx: &mut Context<Self>) {
        self.status = Some((text.into(), ink));
        cx.notify();
    }

    /// Writes the user config file, or says why it could not.
    pub(crate) fn save_config(&mut self, cx: &mut Context<Self>, what: &str, change: impl FnOnce(&mut toml_edit::DocumentMut)) -> bool {
        let Some(file) = self.user_file.clone() else {
            self.say("This system names no config folder, so the change lasts until Graft quits.", tk::ColorRole::Warn, cx);
            return false;
        };
        match store::update(&file, change) {
            Ok(()) => {
                self.say(format!("Saved: {what}."), tk::ColorRole::Ok, cx);
                true
            }
            Err(e) => {
                self.say(e, tk::ColorRole::Error, cx);
                false
            }
        }
    }

    fn sidebar(&self, cx: &mut Context<Self>) -> Stateful<Div> {
        let rows = Page::all().into_iter().enumerate().map(|(i, page)| {
            let on = page == self.page;
            div()
                .id(("prefs-page", i))
                .role(Role::Tab)
                .aria_label(page.title())
                .aria_selected(on)
                .h(theme::px_size(tk::Size::ListRow))
                .px(theme::px_space(tk::Space::S))
                .flex()
                .items_center()
                .rounded(theme::px_radius(tk::Radius::Small))
                .cursor_pointer()
                .type_role(tk::TypeRole::Ui)
                .text_color(theme::color(if on { tk::ColorRole::Foreground } else { tk::ColorRole::Muted }))
                .bg(if on { theme::hsla(tk::selection_wash()) } else { gpui_kit::transparent_black() })
                .hover(|s| s.bg(theme::hsla(tk::surface(3, tk::State::Hover))))
                .child(page.title())
                .on_click(cx.listener(move |this, _, _, cx| this.show_page(page, cx)))
        });
        div()
            .id("prefs-pages")
            .role(Role::TabList)
            .aria_label("Preferences pages")
            .aria_orientation(Orientation::Vertical)
            .w(theme::px_size(tk::Size::MenuMinWidth))
            .flex_none()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xxs))
            .pr(theme::px_space(tk::Space::M))
            .border_r_1()
            .border_color(theme::color(tk::ColorRole::Border))
            .children(rows)
    }

    fn page_body(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        match self.page {
            Page::General => self.general_page(cx).into_any_element(),
            Page::Python => self.python_page(cx).into_any_element(),
            Page::Models => self.models_page(cx).into_any_element(),
            Page::Performance => self.performance_page(cx).into_any_element(),
            Page::Plugins => self.plugins_page(cx).into_any_element(),
            Page::Approvals => self.approvals_page(cx).into_any_element(),
            Page::Agents => self.agents_page(window, cx).into_any_element(),
            Page::Media => self.media_page(cx).into_any_element(),
            Page::Canvas => self.canvas_page(cx).into_any_element(),
            Page::Appearance => self.appearance_page(cx).into_any_element(),
            Page::Keys => self.keys_page(cx).into_any_element(),
            Page::Extra(i) => match pages::EXTRA.get(i as usize) {
                Some(p) => (p.render)(self, window, cx),
                None => div().into_any_element(),
            },
        }
    }
}

impl Render for PrefsWindow {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        for (field, text) in std::mem::take(&mut self.refill) {
            let state = match field {
                Field::Outputs => &self.outputs,
                Field::NewFolder => &self.new_folder,
                Field::Token => &self.token,
                Field::DownloadDir => &self.download_dir,
            };
            state.update(cx, |s, cx| s.set_value(text, window, cx));
        }
        let header = div()
            .flex()
            .items_center()
            .child(div().flex_1().type_role(tk::TypeRole::Title).child("Preferences"))
            .child(icon_button("prefs-close", Icon::Close, false, true).on_click(cx.listener(|_, _, _, cx| cx.emit(PrefsEvent::Closed))));
        let status = self.status.clone().map(|(text, ink)| ui::note(text, ink));
        let body = self.page_body(window, cx);
        let content = div()
            .id("prefs-content")
            .flex_1()
            .min_w_0()
            .min_h_0()
            .overflow_y_scroll()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::M))
            .pl(theme::px_space(tk::Space::L))
            .child(body)
            .children(status);
        let panel = div()
            .id("prefs-window")
            .role(Role::Dialog)
            .aria_label("Preferences")
            .key_context(ctx::SHELL)
            .track_focus(&self.focus)
            .capture_key_down(cx.listener(|this, e: &KeyDownEvent, _, cx| this.record_key(e, cx)))
            .w(theme::scaled(tk::dock::DIALOG_WIDTH * ui::WIDTH_SCALE))
            .max_w_full()
            .h(relative(0.86))
            .occlude()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::M))
            .p(theme::px_space(tk::Space::L))
            .rounded(theme::px_radius(tk::Radius::Large))
            .bg(theme::color(tk::ColorRole::SurfaceRaised))
            .border_1()
            .border_color(theme::color(tk::ColorRole::Border))
            .elevation(tk::Elevation::Dialog)
            .text_color(theme::color(tk::ColorRole::Foreground))
            .child(header)
            .child(div().flex_1().min_h_0().flex().child(self.sidebar(cx)).child(content));
        div().absolute().inset_0().flex().items_center().justify_center().bg(theme::hsla(tk::color(tk::ColorRole::CanvasBlack).with_alpha(tk::SCRIM_OPACITY))).occlude().child(panel)
    }
}
