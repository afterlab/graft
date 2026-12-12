//! Settings (File > Settings): the paths of the ffmpeg and ffprobe programs the media viewers use
//! (config `[media]`). The paths are written to the user config file and handed to the media layer
//! at once; an empty field means "look at GRAFT_FFMPEG / GRAFT_FFPROBE, then PATH".

use gpui_kit::component::input::{Input, InputState};
use gpui_kit::*;
use graft_tokens as tk;
use std::path::{Path, PathBuf};

use crate::actions::ctx;
use crate::chrome::icon_button;
use crate::icons::Icon;
use crate::media::{self, MediaConfig};
use crate::shell::Shell;
use crate::theme::{self, StyledExt};
use crate::widgets::text_button;

pub struct SettingsDialog {
    focus: FocusHandle,
    ffmpeg: Entity<InputState>,
    ffprobe: Entity<InputState>,
    /// The user config file the paths are saved to (none: this build cannot name one).
    file: Option<PathBuf>,
    /// What the last save or check said.
    status: Option<(String, tk::ColorRole)>,
}

pub enum SettingsEvent {
    Closed,
}

impl EventEmitter<SettingsEvent> for SettingsDialog {}

fn path_text(path: &Option<PathBuf>) -> String {
    path.as_ref().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default()
}

fn field(window: &mut Window, cx: &mut Context<SettingsDialog>, value: String, hint: &'static str) -> Entity<InputState> {
    cx.new(|cx| InputState::new(window, cx).placeholder(hint).default_value(value))
}

impl SettingsDialog {
    pub fn new(current: &MediaConfig, file: Option<PathBuf>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let ffmpeg = field(window, cx, path_text(&current.ffmpeg), "automatic (GRAFT_FFMPEG, then PATH)");
        let ffprobe = field(window, cx, path_text(&current.ffprobe), "automatic (GRAFT_FFPROBE, then next to ffmpeg, then PATH)");
        let mut dialog = Self { focus: cx.focus_handle(), ffmpeg, ffprobe, file, status: None };
        dialog.check();
        dialog
    }

    pub fn focus_handle(&self) -> FocusHandle {
        self.focus.clone()
    }

    /// What the media layer resolves with the paths it holds now.
    fn check(&mut self) {
        self.status = Some(match media::ffmpeg() {
            Ok(paths) => (format!("Found {} ({})", paths.ffmpeg.display(), paths.version), tk::ColorRole::Ok),
            Err(e) => (e.to_string(), tk::ColorRole::Warn),
        });
    }

    fn typed(&self, which: &Entity<InputState>, cx: &App) -> Option<PathBuf> {
        let text = which.read(cx).value().trim().to_owned();
        (!text.is_empty()).then(|| PathBuf::from(text))
    }

    fn save(&mut self, cx: &mut Context<Self>) {
        let config = MediaConfig { ffmpeg: self.typed(&self.ffmpeg, cx), ffprobe: self.typed(&self.ffprobe, cx) };
        for (name, path) in [("ffmpeg", &config.ffmpeg), ("ffprobe", &config.ffprobe)] {
            if let Some(path) = path.as_ref().filter(|p| !p.is_file()) {
                self.status = Some((format!("{name}: {} is not a file", path.display()), tk::ColorRole::Error));
                cx.notify();
                return;
            }
        }
        if let Some(file) = &self.file
            && let Err(e) = write_media_section(file, &config)
        {
            self.status = Some((e, tk::ColorRole::Error));
            cx.notify();
            return;
        }
        media::ffmpeg::configure(config);
        self.check();
        cx.notify();
    }
}

/// Writes `[media]` into the user config file, keeping every other table and key.
fn write_media_section(file: &Path, config: &MediaConfig) -> Result<(), String> {
    let mut doc: toml::Table = match std::fs::read_to_string(file) {
        Ok(text) => text.parse().map_err(|e| format!("{}: {e}", file.display()))?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => toml::Table::new(),
        Err(e) => return Err(format!("{}: {e}", file.display())),
    };
    let mut section = match doc.remove("media") {
        Some(toml::Value::Table(t)) => t,
        _ => toml::Table::new(),
    };
    for (key, path) in [("ffmpeg", &config.ffmpeg), ("ffprobe", &config.ffprobe)] {
        match path {
            Some(p) => section.insert(key.to_owned(), toml::Value::String(p.to_string_lossy().into_owned())),
            None => section.remove(key),
        };
    }
    if !section.is_empty() {
        doc.insert("media".to_owned(), toml::Value::Table(section));
    }
    if let Some(dir) = file.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    std::fs::write(file, doc.to_string()).map_err(|e| format!("{}: {e}", file.display()))
}

impl Render for SettingsDialog {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let label = |text: &'static str| div().w(theme::px_size(tk::Size::PanelMinWidth) * 0.5).flex_none().type_role(tk::TypeRole::Ui).text_color(theme::color(tk::ColorRole::Muted)).child(text);
        let row = |name: &'static str, state: &Entity<InputState>| div().flex().items_center().gap(theme::px_space(tk::Space::S)).child(label(name)).child(div().flex_1().min_w_0().child(Input::new(state)));
        let status = self.status.clone().map(|(text, ink)| div().type_role(tk::TypeRole::UiSmall).text_color(theme::color(ink)).child(text));
        let panel = div()
            .id("settings-dialog")
            .key_context(ctx::SHELL)
            .track_focus(&self.focus)
            .w(px(tk::dock::DIALOG_WIDTH))
            .max_h_full()
            .occlude()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::S))
            .p(theme::px_space(tk::Space::L))
            .rounded(theme::px_radius(tk::Radius::Large))
            .bg(theme::color(tk::ColorRole::SurfaceRaised))
            .border_1()
            .border_color(theme::color(tk::ColorRole::Border))
            .elevation(tk::Elevation::Dialog)
            .text_color(theme::color(tk::ColorRole::Foreground))
            .child(
                div()
                    .flex()
                    .items_center()
                    .child(div().flex_1().type_role(tk::TypeRole::Title).child("Settings"))
                    .child(icon_button("settings-close", Icon::Close, false, true).on_click(cx.listener(|_, _, _, cx| cx.emit(SettingsEvent::Closed)))),
            )
            .child(div().type_role(tk::TypeRole::UiSmallStrong).text_color(theme::color(tk::ColorRole::Muted)).child("Media programs"))
            .child(div().type_role(tk::TypeRole::UiSmall).text_color(theme::color(tk::ColorRole::Faint)).child("Video and audio previews and the media nodes use ffmpeg and ffprobe. Leave a field empty to find the program automatically."))
            .child(row("ffmpeg", &self.ffmpeg))
            .child(row("ffprobe", &self.ffprobe))
            .children(status)
            .child(
                div()
                    .flex()
                    .justify_end()
                    .gap(theme::px_space(tk::Space::Xs))
                    .child(text_button("settings-cancel", "Close", false, true).on_click(cx.listener(|_, _, _, cx| cx.emit(SettingsEvent::Closed))))
                    .child(text_button("settings-save", "Save", true, true).on_click(cx.listener(|this, _, _, cx| this.save(cx)))),
            );
        div().absolute().inset_0().flex().items_center().justify_center().bg(theme::hsla(tk::color(tk::ColorRole::CanvasBlack).with_alpha(tk::SCRIM_OPACITY))).occlude().child(panel)
    }
}

impl Shell {
    pub(crate) fn show_settings(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.settings.is_some() {
            return;
        }
        let current = self.bridge.read(cx).engine().map(|e| MediaConfig { ffmpeg: e.config.media.ffmpeg.clone(), ffprobe: e.config.media.ffprobe.clone() }).unwrap_or_default();
        let file = graft_core::config::Layers::discover(&std::env::current_dir().unwrap_or_default()).user_file;
        let dialog = cx.new(|cx| SettingsDialog::new(&current, file, window, cx));
        cx.subscribe_in(&dialog, window, |this, _, _: &SettingsEvent, window, cx| this.close_settings(window, cx)).detach();
        let focus = dialog.read(cx).focus_handle();
        window.focus(&focus, cx);
        self.settings = Some(dialog);
        cx.notify();
    }

    pub(crate) fn close_settings(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.settings = None;
        self.focus_canvas(window, cx);
        cx.notify();
    }
}
