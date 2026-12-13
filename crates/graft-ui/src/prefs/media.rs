//! Preferences > Media programs: the ffmpeg and ffprobe the media viewers and nodes use (config
//! `[media]`). Saved to the user config file and handed to the media layer at once; an empty field
//! means "look at GRAFT_FFMPEG / GRAFT_FFPROBE, then PATH".

use gpui_kit::component::input::Input;
use gpui_kit::*;
use graft_tokens as tk;
use std::path::PathBuf;

use super::ui::{group, heading, note, row, text_button};
use super::{store, PrefsWindow};
use crate::media::{self, MediaConfig};
use crate::theme;

impl PrefsWindow {
    /// What the media layer resolves with the paths it holds now.
    pub(super) fn check_media(&mut self) {
        self.media_status = Some(match media::ffmpeg() {
            Ok(paths) => (format!("Found {} ({})", paths.ffmpeg.display(), paths.version), tk::ColorRole::Ok),
            Err(e) => (e.to_string(), tk::ColorRole::Warn),
        });
    }

    fn typed(&self, which: &Entity<gpui_kit::component::input::InputState>, cx: &App) -> Option<PathBuf> {
        let text = which.read(cx).value().trim().to_owned();
        (!text.is_empty()).then(|| PathBuf::from(text))
    }

    fn save_media(&mut self, cx: &mut Context<Self>) {
        let config = MediaConfig { ffmpeg: self.typed(&self.ffmpeg, cx), ffprobe: self.typed(&self.ffprobe, cx) };
        for (name, path) in [("ffmpeg", &config.ffmpeg), ("ffprobe", &config.ffprobe)] {
            if let Some(path) = path.as_ref().filter(|p| !p.is_file()) {
                return self.say(format!("{name}: {} is not a file", path.display()), tk::ColorRole::Error, cx);
            }
        }
        let (ffmpeg, ffprobe) = (config.ffmpeg.clone(), config.ffprobe.clone());
        self.save_config(cx, "media programs", |doc| {
            store::set_path(doc, "media", "ffmpeg", ffmpeg.as_deref());
            store::set_path(doc, "media", "ffprobe", ffprobe.as_deref());
        });
        // The next worker the engine starts gets them too (GRAFT_FFMPEG / GRAFT_FFPROBE).
        if let Some(engine) = self.engine(cx) {
            engine.set_media(&graft_core::MediaSection { ffmpeg: config.ffmpeg.clone(), ffprobe: config.ffprobe.clone() });
        }
        media::ffmpeg::configure(config);
        self.check_media();
        cx.notify();
    }

    pub(super) fn media_page(&mut self, cx: &mut Context<Self>) -> Div {
        let found = self.media_status.clone().map(|(text, ink)| note(text, ink));
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::L))
            .child(heading("Media programs", "Video and audio previews and the media nodes use ffmpeg and ffprobe. Leave a field empty to find the program automatically."))
            .child(
                group("Programs")
                    .child(row("ffmpeg", div().flex_1().min_w_0().child(Input::new(&self.ffmpeg))))
                    .child(row("ffprobe", div().flex_1().min_w_0().child(Input::new(&self.ffprobe))))
                    .children(found)
                    .child(div().flex().child(text_button("prefs-media-save", "Save", true, true).on_click(cx.listener(|this, _, _, cx| this.save_media(cx))))),
            )
    }
}
