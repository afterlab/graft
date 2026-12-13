//! Preferences > Media programs: the ffmpeg and ffprobe the media viewers and nodes use (config
//! `[media]`). Saved to the user config file and handed to the media layer at once; an empty field
//! finds the program automatically (GRAFT_FFMPEG / GRAFT_FFPROBE, then beside ffmpeg, then PATH).

use gpui_kit::component::input::Input;
use gpui_kit::*;
use graft_tokens as tk;
use std::path::PathBuf;

use super::ui::{group, heading, note, row, text_button};
use super::{store, PrefsWindow};
use crate::media::{self, MediaConfig};
use crate::theme;

/// "ffmpeg version n9.1" of the program's whole banner line (it goes on with the copyright).
fn short_version(banner: &str) -> String {
    banner.split(" Copyright").next().unwrap_or(banner).trim().to_owned()
}

impl PrefsWindow {
    /// What the media layer resolves with the paths it holds now. Resolving runs `ffmpeg -version`, so it
    /// happens off the UI thread; the page says "Looking…" until it answers.
    pub(super) fn check_media(&mut self, cx: &mut Context<Self>) {
        self.media_status = Some(("Looking for ffmpeg…".into(), tk::ColorRole::Muted));
        let found = cx.background_executor().spawn(async { media::ffmpeg().map(|p| (p.ffmpeg, short_version(&p.version))).map_err(|e| e.to_string()) });
        cx.spawn(async move |this, cx| {
            let found = found.await;
            this.update(cx, |this, cx| {
                this.media_status = Some(match found {
                    Ok((path, version)) => (format!("Found {} ({version})", path.display()), tk::ColorRole::Ok),
                    Err(e) => (e, tk::ColorRole::Warn),
                });
                cx.notify();
            })
            .ok();
        })
        .detach();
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
        self.check_media(cx);
        cx.notify();
    }

    pub(super) fn media_page(&mut self, cx: &mut Context<Self>) -> Div {
        let found = self.media_status.clone().map(|(text, ink)| note(text, ink));
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::L))
            .child(heading("Media programs", "Empty finds the program automatically."))
            .child(
                group("Programs")
                    .child(row("ffmpeg", div().flex_1().min_w_0().child(Input::new(&self.ffmpeg))))
                    .child(row("ffprobe", div().flex_1().min_w_0().child(Input::new(&self.ffprobe))))
                    .children(found)
                    .child(div().flex().child(text_button("prefs-media-save", "Save", true, true).on_click(cx.listener(|this, _, _, cx| this.save_media(cx))))),
            )
    }
}
