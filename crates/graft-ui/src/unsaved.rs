//! The one question before work is lost: Quit (Ctrl+Q, File > Quit), closing the window and closing
//! workflow tabs with unsaved changes ask Save / Discard / Cancel, once for all of them. Quit and closing the window
//! also ask while runs wait or go, and say what becomes of them; with unsaved changes too it is the same question. Save writes every workflow concerned (one
//! without a file asks where first); a cancelled Save dialog or a failed write keeps everything open.

use gpui_kit::*;
use graft_tokens as tk;

use crate::dialog::Dialog;
use crate::shell::Shell;
use crate::theme::{self, StyledExt};

/// What waits on the answer.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Intent {
    Quit,
    /// Close the workflows with these numbers.
    Close(Vec<u64>),
}

pub(crate) struct Unsaved {
    intent: Intent,
    /// The workflows with unsaved changes the question is about.
    titles: Vec<String>,
    /// The runs that wait or go when Graft quits (0 when workflows are closed: their runs go on), and how many of
    /// them are kept for the next start.
    runs: usize,
    kept: usize,
    /// Save was chosen and is writing (or waiting on a Save dialog).
    saving: bool,
}

#[cfg(test)]
impl Unsaved {
    pub(crate) fn titles(&self) -> &[String] {
        &self.titles
    }

    pub(crate) fn runs(&self) -> usize {
        self.runs
    }

    pub(crate) fn kept(&self) -> usize {
        self.kept
    }
}

impl Shell {
    /// The runs that wait or go, whoever queued them.
    fn runs_to_lose(&self, cx: &App) -> usize {
        self.bridge.read(cx).board().live().max(self.live_jobs(cx))
    }

    /// Those of them that are held for the next start: the runs that were started in the window.
    fn runs_kept(&self, cx: &App) -> usize {
        let bridge = self.bridge.read(cx);
        let Some(engine) = bridge.engine() else {
            return 0;
        };
        let live = bridge.board().live_jobs();
        live.filter(|j| engine.kept_open(&j.id).is_some()).count()
    }

    /// Quit: at once when nothing is unsaved and nothing runs, else after the question.
    pub(crate) fn request_quit(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        // Something typed in a dialog: that is asked about first.
        if crate::dialog::holds_window(window, cx) {
            return;
        }
        crate::dialog::withdraw(window, cx);
        self.graph_do(cx, |c, cx| c.keep_typed(cx));
        let dirty = self.panels.graph().read(cx).dirty_workflows();
        if dirty.is_empty() && self.runs_to_lose(cx) == 0 {
            self.quit(cx);
        } else {
            self.ask(
                Intent::Quit,
                dirty.into_iter().map(|(_, title)| title).collect(),
                cx,
            );
        }
    }

    /// The window manager asks to close the window: it closes now when nothing is unsaved and nothing runs, else the
    /// question is asked and the window stays.
    pub(crate) fn window_should_close(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> bool {
        if crate::dialog::holds_window(window, cx) {
            return false;
        }
        self.graph_do(cx, |c, cx| c.keep_typed(cx));
        if self.panels.graph().read(cx).dirty_workflows().is_empty() && self.runs_to_lose(cx) == 0 {
            crate::quitting(cx);
            self.write_layout(cx);
            self.write_tabs(cx);
            self.write_history(cx);
            return true;
        }
        self.request_quit(window, cx);
        false
    }

    /// Closing workflows was asked for and some have unsaved changes (Ctrl+W, the tab's close button and menu).
    pub(crate) fn ask_close(&mut self, uids: Vec<u64>, cx: &mut Context<Self>) {
        let titles = self
            .panels
            .graph()
            .read(cx)
            .dirty_workflows()
            .into_iter()
            .filter(|(u, _)| uids.contains(u))
            .map(|(_, t)| t)
            .collect();
        self.ask(Intent::Close(uids), titles, cx);
    }

    fn ask(&mut self, intent: Intent, titles: Vec<String>, cx: &mut Context<Self>) {
        if self.unsaved.as_ref().is_some_and(|u| u.saving) {
            return;
        }
        let (runs, kept) = match intent {
            Intent::Quit => (self.runs_to_lose(cx), self.runs_kept(cx)),
            Intent::Close(_) => (0, 0),
        };
        self.unsaved = Some(Unsaved {
            intent,
            titles,
            runs,
            kept,
            saving: false,
        });
        cx.notify();
    }

    /// Escape: Cancel. False when the question is not open.
    pub(crate) fn unsaved_cancel(&mut self, window: &mut Window, cx: &mut Context<Self>) -> bool {
        if !self.unsaved.as_ref().is_some_and(|u| !u.saving) {
            return self.unsaved.is_some();
        }
        self.unsaved = None;
        self.cancel_update_restart(cx);
        self.focus_canvas(window, cx);
        cx.notify();
        true
    }

    pub(crate) fn unsaved_discard(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(intent) = self.unsaved.take().filter(|u| !u.saving).map(|u| u.intent) else {
            return;
        };
        self.carry_out(intent, window, cx);
    }

    fn unsaved_save(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(u) = self.unsaved.as_mut().filter(|u| !u.saving) else {
            return;
        };
        u.saving = true;
        let intent = u.intent.clone();
        let graph = self.panels.graph().clone();
        let mut uids: Vec<u64> = graph
            .read(cx)
            .dirty_workflows()
            .into_iter()
            .map(|(uid, _)| uid)
            .collect();
        if let Intent::Close(closing) = &intent {
            uids.retain(|uid| closing.contains(uid));
        }
        cx.spawn_in(window, async move |this, cx| {
            for uid in uids {
                let saved = graph.update(cx, |c, cx| c.save_uid(uid, cx)).await;
                if !saved {
                    // A cancelled Save dialog or a failed write: everything stays open, the question too.
                    this.update(cx, |this, cx| {
                        if let Some(u) = this.unsaved.as_mut() {
                            u.saving = false;
                        }
                        cx.notify();
                    })
                    .ok();
                    return;
                }
            }
            this.update_in(cx, |this, window, cx| {
                this.unsaved = None;
                this.carry_out(intent, window, cx);
            })
            .ok();
        })
        .detach();
        cx.notify();
    }

    fn carry_out(&mut self, intent: Intent, window: &mut Window, cx: &mut Context<Self>) {
        match intent {
            Intent::Quit => self.quit(cx),
            Intent::Close(uids) => {
                self.graph_do(cx, |c, cx| c.close_forced(&uids, cx));
                self.focus_canvas(window, cx);
            }
        }
    }

    /// The question, while it is open.
    pub(crate) fn unsaved_dialog(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Option<Dialog> {
        let held = self
            .dialogs
            .unsaved
            .open(self.unsaved.is_some(), window, cx)?;
        // The runs go on while the question is open.
        if self.unsaved.as_ref().is_some_and(|u| u.runs > 0) {
            let (runs, kept) = (self.runs_to_lose(cx), self.runs_kept(cx));
            if let Some(u) = &mut self.unsaved {
                (u.runs, u.kept) = (runs, kept);
            }
        }
        let u = self.unsaved.as_ref()?;
        let n = u.titles.len();
        let cancel = cx.listener(|this, _: &(), window, cx| {
            this.unsaved_cancel(window, cx);
        });
        let discard = cx.listener(|this, _: &(), window, cx| this.unsaved_discard(window, cx));
        if n == 0 {
            // Nothing is unsaved, but runs wait or go. The keyboard starts on Keep Running.
            let (heading, after) = runs_words(u.runs, u.kept);
            let heading = match u.runs {
                0 => heading,
                1 => "Quit before the run is finished?".to_owned(),
                n => format!("Quit before {n} runs are finished?"),
            };
            let dialog = Dialog::new("runs-not-finished", heading, &held)
                .question()
                .text(after)
                .cancel(
                    if u.runs == 0 {
                        "Cancel"
                    } else {
                        "Keep Running"
                    },
                    cancel,
                )
                .main("Quit", true, discard)
                .cautious(true);
            return Some(match u.kept < u.runs {
                true => dialog.danger(),
                false => dialog,
            });
        }
        let first = u.titles.first().cloned().unwrap_or_default();
        let (heading, consequence, save) = match &u.intent {
            Intent::Close(_) if n == 1 => (
                format!("Save the changes to {first}?"),
                "Discard closes it without saving.",
                "Save",
            ),
            Intent::Close(_) => (
                format!("Save the changes to {n} workflows?"),
                "Discard closes them without saving.",
                "Save All",
            ),
            Intent::Quit if n == 1 => (
                format!("Save the changes to {first} before quitting?"),
                "Discard quits without saving.",
                "Save",
            ),
            Intent::Quit => (
                format!("Save the changes to {n} workflows before quitting?"),
                "Discard quits without saving them.",
                "Save All",
            ),
        };
        let titles = u.titles.iter().filter(|_| n > 1).map(|t| {
            div()
                .type_role(tk::TypeRole::Ui)
                .text_color(theme::color(tk::ColorRole::Foreground))
                .child(t.clone())
        });
        let dialog = Dialog::new("unsaved", heading, &held)
            .question()
            .children(titles);
        let dialog = match u.runs {
            0 => dialog,
            runs => {
                let (heading, after) = runs_words(runs, u.kept);
                dialog.text(format!("{heading}. {after}"))
            }
        };
        Some(
            dialog
                .text(if u.saving { "Saving…" } else { consequence })
                .busy(u.saving)
                .cancel("Cancel", cancel)
                .other("discard", "Discard", discard)
                .main(
                    save,
                    true,
                    cx.listener(|this, _: &(), window, cx| this.unsaved_save(window, cx)),
                ),
        )
    }
}

/// What the question says of `runs` that wait or go, `kept` of them for the next start: how many, and what becomes of
/// them.
fn runs_words(runs: usize, kept: usize) -> (String, String) {
    let heading = match runs {
        0 => {
            return (
                "The runs have ended".into(),
                "Nothing is lost when you quit.".into(),
            );
        }
        1 => "1 run is not finished".to_owned(),
        n => format!("{n} runs are not finished"),
    };
    let after = match (kept, runs - kept.min(runs)) {
        (0, 1) => "Quitting stops it. What it saved so far stays.".to_owned(),
        (0, _) => "Quitting stops them. What they saved so far stays.".to_owned(),
        (1, 0) => "It is kept: the next time, Resume starts it once more.".to_owned(),
        (_, 0) => "They are kept: the next time, Resume goes on with them.".to_owned(),
        (kept, 1) => format!(
            "{kept} of them wait for Resume the next time. The other, from an agent or the command line, stops."
        ),
        (kept, lost) => format!(
            "{kept} of them wait for Resume the next time. The other {lost}, from agents or the command line, stop."
        ),
    };
    (heading, after)
}

#[cfg(test)]
mod tests {
    use super::runs_words;

    #[test]
    fn quitting_says_which_runs_are_kept() {
        assert_eq!(
            runs_words(1, 1).1,
            "It is kept: the next time, Resume starts it once more."
        );
        assert_eq!(runs_words(256, 256).0, "256 runs are not finished");
        assert!(runs_words(3, 0).1.starts_with("Quitting stops them."));
        assert!(runs_words(5, 4).1.contains("The other, from an agent"));
        assert!(runs_words(5, 2).1.contains("The other 3, from agents"));
    }
}
