//! Preferences > General, under the outputs folder: whether runs save a details file beside each output, and the way to tidy
//! up those older versions of Graft left there.

use gpui_kit::*;
use graft_core::{OldDetails, TidiedDetails};
use graft_tokens as tk;
use graft_types::fs_util::size_label;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use super::rows::Row;
use super::{PrefsWindow, store};
use crate::dialog::{self, Ask};

pub(super) const SWITCH: &str = "details-file";
pub(super) const TIDY: &str = "details-tidy";
/// How often the row counts on.
const COUNT_EVERY: Duration = Duration::from_millis(150);

/// Tidying up, or looking for what there is to tidy.
pub(super) enum Tidying {
    Looking,
    Moving(Moving),
}

/// It ends with the window: nothing would show it any more, or stop it.
pub(super) struct Moving {
    all: usize,
    done: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
}

impl Drop for Moving {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

fn files(n: usize) -> String {
    format!("{n} details file{}", if n == 1 { "" } else { "s" })
}

/// What the question says.
fn about(found: &OldDetails) -> String {
    let folders = if found.folders == 1 { "1 folder".to_owned() } else { format!("{} folders", found.folders) };
    format!(
        "{} in {folders}, {} together. Graft takes what each one says into its own records, checks that it reads back the same, and then moves the file to the trash.",
        files(found.outputs.len()),
        size_label(found.bytes)
    )
}

/// What the row says afterwards.
fn outcome(done: &TidiedDetails) -> (String, tk::ColorRole) {
    let mut said = match done.files {
        0 => "No details file was moved.".to_owned(),
        n => format!("Moved {} ({}) to the trash.", files(n), size_label(done.bytes)),
    };
    if done.stopped {
        said += " Stopped: the others are where they were.";
    }
    if let Some((first, why)) = done.stayed.first() {
        let name = first.file_name().unwrap_or_default().to_string_lossy();
        said += &format!(" {} stayed. {name}: {why}.", files(done.stayed.len()));
    }
    (said, if done.stayed.is_empty() { tk::ColorRole::Muted } else { tk::ColorRole::Warn })
}

impl PrefsWindow {
    pub(super) fn details_rows(&self, cx: &Context<Self>) -> [Row; 2] {
        let on = self.engine(cx).is_some_and(|e| e.details_file());
        let switch = self
            .row(SWITCH, "Save a details file beside each output", "For sharing a file with its workflow and settings, and for other programs. Graft knows them without it.", cx)
            .words("manifest json sidecar metadata settings graft-manifest.json")
            .switch(on, |this, on, cx| this.set_details_file(on, cx))
            .reset(on, |this, _, cx| this.set_details_file(false, cx));
        let tidy = self
            .row(TIDY, "Tidy up old details files", "Earlier versions of Graft left one beside every output. Your outputs stay as they are.", cx)
            .words("manifest json sidecar clean remove delete trash clutter");
        let tidy = match &self.tidying {
            None => tidy.button("Tidy Up…", self.engine(cx).is_some(), |this, window, cx| this.look_for_details(window, cx)),
            Some(Tidying::Looking) => tidy.value("Looking…").button("Tidy Up…", false, |_, _, _| {}),
            Some(Tidying::Moving(m)) => {
                let done = m.done.load(Ordering::Relaxed);
                let stopping = m.stop.load(Ordering::Relaxed);
                tidy.value(format!("{done} of {}", m.all))
                    .full(done as f32 / m.all.max(1) as f32)
                    .note("It stops when you close this window.", tk::ColorRole::Muted)
                    .button("Stop", !stopping, |this, _, cx| {
                        if let Some(Tidying::Moving(m)) = &this.tidying {
                            m.stop.store(true, Ordering::Relaxed);
                        }
                        cx.notify();
                    })
            }
        };
        [switch, tidy]
    }

    pub(super) fn set_details_file(&mut self, on: bool, cx: &mut Context<Self>) {
        if let Some(engine) = self.engine(cx) {
            engine.set_details_file(on);
        }
        self.save_config(SWITCH, cx, |doc| store::set(doc, "outputs", "details_file", toml_edit::value(on)));
    }

    /// Counts them first; what is there is asked about.
    pub(super) fn look_for_details(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(engine) = self.engine(cx).filter(|_| self.tidying.is_none()) else { return };
        self.tidying = Some(Tidying::Looking);
        self.said.remove(TIDY);
        cx.notify();
        cx.spawn_in(window, async move |this, cx| {
            let found = cx.background_executor().spawn(async move { engine.old_details() }).await;
            this.update_in(cx, |this, window, cx| {
                this.tidying = None;
                cx.notify();
                if found.outputs.is_empty() {
                    return this.say(TIDY, "There are none in the folders Graft knows.", tk::ColorRole::Muted, cx);
                }
                let view = cx.entity();
                let ask = Ask::new("Tidy up old details files?", "Move to Trash").text(about(&found)).text("Your outputs stay where they are. Only other programs that read these files miss them.");
                dialog::confirm(ask, window, cx, move |_, cx| view.update(cx, |this, cx| this.tidy_details(found, cx)));
            })
            .ok();
        })
        .detach();
    }

    fn tidy_details(&mut self, found: OldDetails, cx: &mut Context<Self>) {
        let Some(engine) = self.engine(cx).filter(|_| self.tidying.is_none()) else { return };
        let (done, stop) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicBool::new(false)));
        self.tidying = Some(Tidying::Moving(Moving { all: found.outputs.len(), done: done.clone(), stop: stop.clone() }));
        cx.notify();
        let work = cx.background_executor().spawn(async move {
            engine.tidy_details(&found.outputs, &crate::viewer::trash::to_trash, &|n| {
                done.store(n, Ordering::Relaxed);
                !stop.load(Ordering::Relaxed)
            })
        });
        cx.spawn(async move |this, cx| {
            let moved = work.await;
            this.update(cx, |this, cx| {
                this.tidying = None;
                let (said, ink) = outcome(&moved);
                this.say(TIDY, said, ink, cx);
            })
            .ok();
        })
        .detach();
        cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor().timer(COUNT_EVERY).await;
                let on = this.update(cx, |this, cx| {
                    cx.notify();
                    matches!(this.tidying, Some(Tidying::Moving(_)))
                });
                if !on.unwrap_or(false) {
                    break;
                }
            }
        })
        .detach();
    }
}

#[cfg(test)]
mod tests {
    use super::{OldDetails, TidiedDetails, about, outcome, tk};

    #[test]
    fn the_words_count_and_give_the_reason() {
        let found = OldDetails { outputs: vec!["a".into()], bytes: 2_000_000, folders: 1 };
        assert!(about(&found).starts_with("1 details file in 1 folder, 2.0 MB together."), "{}", about(&found));
        let stayed = vec![("/out/c.mp4".into(), "the output was changed after it was saved".into())];
        let (said, ink) = outcome(&TidiedDetails { files: 2, bytes: 3_000_000, stayed, stopped: true });
        assert_eq!(said, "Moved 2 details files (3.0 MB) to the trash. Stopped: the others are where they were. 1 details file stayed. c.mp4: the output was changed after it was saved.");
        assert_eq!(ink, tk::ColorRole::Warn);
    }
}
