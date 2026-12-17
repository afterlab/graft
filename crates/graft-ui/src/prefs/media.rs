//! The ffmpeg and ffprobe the media viewers and nodes use (config `[media]`). Saved to the user config file and
//! handed to the media layer at once; an empty field finds the program automatically (GRAFT_FFMPEG /
//! GRAFT_FFPROBE, then beside ffmpeg, then PATH).

use gpui_kit::*;
use graft_tokens as tk;
use std::path::PathBuf;

use super::rows::Row;
use super::{Field, PrefsWindow, store};
use crate::media::{self, MediaConfig};

/// "ffmpeg version n9.1" of the program's whole banner line (it goes on with the copyright).
fn short_version(banner: &str) -> String {
    banner.split(" Copyright").next().unwrap_or(banner).trim().to_owned()
}

impl PrefsWindow {
    pub(super) fn media_rows(&self, cx: &Context<Self>) -> Vec<Row> {
        let mut ffmpeg = self.row("ffmpeg", "ffmpeg", "The program that reads and writes video and audio. Empty: found automatically.", cx).words("video audio codec path program").field(&self.fields[&Field::Ffmpeg]);
        if let Some((text, ink)) = &self.media_found {
            ffmpeg = ffmpeg.note(text.clone(), *ink);
        }
        let ffprobe = self.row("ffprobe", "ffprobe", "The program beside ffmpeg that reads a file's details. Empty: found automatically.", cx).words("video audio path program").field(&self.fields[&Field::Ffprobe]);
        vec![ffmpeg, ffprobe]
    }

    /// What the media layer resolves with the paths it holds now. Resolving runs `ffmpeg -version`, so it
    /// happens off the UI thread; the row says "Looking…" until it answers.
    pub(super) fn check_media(&mut self, cx: &mut Context<Self>) {
        self.media_found = Some(("Looking for ffmpeg…".into(), tk::ColorRole::Muted));
        let found = cx.background_executor().spawn(async { media::ffmpeg().map(|p| (p.ffmpeg, short_version(&p.version))).map_err(|e| e.to_string()) });
        cx.spawn(async move |this, cx| {
            let found = found.await;
            this.update(cx, |this, cx| {
                this.media_found = Some(match found {
                    Ok((path, version)) => (format!("Found {} ({version})", path.display()), tk::ColorRole::Muted),
                    Err(e) => (e, tk::ColorRole::Warn),
                });
                cx.notify();
            })
            .ok();
        })
        .detach();
    }

    pub(super) fn save_media(&mut self, field: Field, text: String, cx: &mut Context<Self>) {
        let row = if field == Field::Ffmpeg { "ffmpeg" } else { "ffprobe" };
        let path = (!text.is_empty()).then(|| PathBuf::from(&text));
        if let Some(path) = path.as_ref().filter(|p| !p.is_file()) {
            return self.say(row, format!("{} is not a file", path.display()), tk::ColorRole::Error, cx);
        }
        self.save_config(row, cx, |doc| store::set_path(doc, "media", row, path.as_deref()));
        self.fill(field, text);
        let saved = |field: Field| self.saved.get(&field).filter(|t| !t.is_empty()).map(PathBuf::from);
        let config = MediaConfig { ffmpeg: saved(Field::Ffmpeg), ffprobe: saved(Field::Ffprobe) };
        // The next worker the engine starts gets them too (GRAFT_FFMPEG / GRAFT_FFPROBE).
        if let Some(engine) = self.engine(cx) {
            engine.set_media(&graft_core::MediaSection { ffmpeg: config.ffmpeg.clone(), ffprobe: config.ffprobe.clone() });
        }
        media::ffmpeg::configure(config);
        self.check_media(cx);
        cx.notify();
    }
}
