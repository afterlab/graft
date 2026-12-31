//! The one question before work is lost: Quit (Ctrl+Q, File > Quit), closing the window and closing
//! workflow tabs with unsaved changes ask Save / Discard / Cancel, once for all of them. Quit and closing the window
//! also ask while runs wait or go, and say how many end; with unsaved changes too it is the same question. Save writes every workflow concerned (one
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
    /// The runs that would end with Graft (0 when workflows are closed: their runs go on).
    runs: usize,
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
}

impl Shell {
    /// The runs that end when Graft does: those that wait or go, whoever queued them.
    fn runs_to_lose(&self, cx: &App) -> usize {
        self.bridge.read(cx).board().live().max(self.live_jobs(cx))
    }

    /// Quit: at once when nothing is unsaved and nothing runs, else after the question.
    pub(crate) fn request_quit(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        // Something typed in a dialog: that is asked about first.
        if crate::dialog::holds_window(window, cx) {
            return;
        }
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
        let runs = match intent {
            Intent::Quit => self.runs_to_lose(cx),
            Intent::Close(_) => 0,
        };
        self.unsaved = Some(Unsaved {
            intent,
            titles,
            runs,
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
        let u = self.unsaved.as_ref()?;
        let n = u.titles.len();
        let cancel = cx.listener(|this, _: &(), window, cx| {
            this.unsaved_cancel(window, cx);
        });
        let discard = cx.listener(|this, _: &(), window, cx| this.unsaved_discard(window, cx));
        if n == 0 {
            // Nothing is unsaved, but runs wait or go. The keyboard starts on Keep Running.
            let (heading, quit) = match u.runs {
                1 => (
                    "1 run is not finished".to_owned(),
                    "Quit and Cancel It".to_owned(),
                ),
                n => (
                    format!("{n} runs are not finished"),
                    format!("Quit and Cancel {n} Runs"),
                ),
            };
            return Some(
                Dialog::new("runs-not-finished", heading, &held)
                    .text("Quitting cancels them. What they saved so far stays.")
                    .cancel("Keep Running", cancel)
                    .main(quit, true, discard)
                    .danger(),
            );
        }
        let first = u.titles.first().cloned().unwrap_or_default();
        let (heading, consequence, save) = match &u.intent {
            Intent::Close(_) if n == 1 => (
                format!("Save the changes to {first}?"),
                "Discard closes it without saving.",
                "Save",
            ),
            Intent::Close(_) => (
                format!("{n} workflows have unsaved changes"),
                "Discard closes them without saving.",
                "Save All",
            ),
            Intent::Quit if n == 1 => (
                format!("Save the changes to {first} before quitting?"),
                "Discard quits without saving.",
                "Save",
            ),
            Intent::Quit => (
                format!("{n} workflows have unsaved changes"),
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
        let dialog = Dialog::new("unsaved", heading, &held).children(titles);
        let dialog = match u.runs {
            0 => dialog,
            1 => dialog.text("1 run that waits or goes ends with Graft."),
            runs => dialog.text(format!("{runs} runs that wait or go end with Graft.")),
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
