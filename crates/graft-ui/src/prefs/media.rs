//! The ffmpeg and ffprobe the media viewers and nodes use (config `[media]`). Saved to the user config file and
//! handed to the media layer at once; with none chosen the program is found automatically (GRAFT_FFMPEG /
//! GRAFT_FFPROBE, then beside ffmpeg, then PATH).

use gpui_kit::*;
use graft_tokens as tk;
use std::path::PathBuf;

use super::rows::Row;
use super::{PrefsWindow, store};
use crate::dialog::form::{Field, Form, Problem};
use crate::media;

/// "ffmpeg version n9.1" of the program's whole banner line (it goes on with the copyright).
fn short_version(banner: &str) -> String {
    banner.split(" Copyright").next().unwrap_or(banner).trim().to_owned()
}

impl PrefsWindow {
    pub(super) fn media_rows(&self, cx: &Context<Self>) -> Vec<Row> {
        let mut ffmpeg = self.program_row("ffmpeg", "Reads and writes video and audio.", self.media.ffmpeg.clone(), cx).words("video audio codec path program");
        if let Some((text, ink)) = &self.media_found {
            ffmpeg = ffmpeg.note(text.clone(), *ink);
        }
        let ffprobe = self.program_row("ffprobe", "Comes with ffmpeg and reads the details of a file.", self.media.ffprobe.clone(), cx).words("video audio path program");
        vec![ffmpeg, ffprobe]
    }

    fn program_row(&self, name: &'static str, about: &'static str, chosen: Option<PathBuf>, cx: &Context<Self>) -> Row {
        let row = self.row(name, name, about, cx).reset(chosen.is_some(), move |this, _, cx| this.set_program(name, None, cx));
        let row = match chosen {
            Some(path) => row.path(path.display().to_string()),
            None => row.value("Found automatically"),
        };
        row.button("Change…", true, move |this, window, cx| this.change_program(name, window, cx))
    }

    pub(super) fn change_program(&mut self, name: &'static str, window: &mut Window, cx: &mut Context<Self>) {
        let now = if name == "ffmpeg" { &self.media.ffmpeg } else { &self.media.ffprobe };
        let (view, now) = (cx.entity(), now.as_ref().map(|p| p.display().to_string()).unwrap_or_default());
        Form::new(name)
            .about("Leave it empty and Graft finds the program by itself.")
            .field(Field::new("program", "Program").value(now).hint("Found automatically").file())
            .open(window, cx, move |values, _, cx| {
                let path = graft_types::folder::typed(values.text("program"));
                if let Some(path) = path.as_ref().filter(|p| !p.is_file()) {
                    return Task::ready(Err(Problem::at("program", format!("{} is not a file.", path.display()))));
                }
                view.update(cx, |this, cx| this.set_program(name, path, cx));
                Task::ready(Ok(()))
            });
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
                    Ok((path, version)) => (format!("{} ({version})", path.display()), tk::ColorRole::Muted),
                    Err(e) => (e, tk::ColorRole::Warn),
                });
                cx.notify();
            })
            .ok();
        })
        .detach();
    }

    fn set_program(&mut self, name: &'static str, path: Option<PathBuf>, cx: &mut Context<Self>) {
        self.save_config(name, cx, |doc| store::set_path(doc, "media", name, path.as_deref()));
        *(if name == "ffmpeg" { &mut self.media.ffmpeg } else { &mut self.media.ffprobe }) = path;
        let config = self.media.clone();
        // The next worker the engine starts gets them too (GRAFT_FFMPEG / GRAFT_FFPROBE).
        if let Some(engine) = self.engine(cx) {
            engine.set_media(&graft_core::MediaSection { ffmpeg: config.ffmpeg.clone(), ffprobe: config.ffprobe.clone() });
        }
        media::ffmpeg::configure(config);
        self.check_media(cx);
    }
}
