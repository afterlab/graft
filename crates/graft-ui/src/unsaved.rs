//! The one question before work is lost: Quit (Ctrl+Q, File > Quit), closing the window and closing
//! workflow tabs with unsaved changes ask Save / Discard / Cancel, once for all of them. Save writes every workflow concerned (one
//! without a file asks where first); a cancelled Save dialog or a failed write keeps everything open.

use gpui_kit::*;
use graft_tokens as tk;

use crate::shell::Shell;
use crate::theme::{self, StyledExt};
use crate::widgets::{modal, text_button};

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
    /// Save was chosen and is writing (or waiting on a Save dialog).
    saving: bool,
}

#[cfg(test)]
impl Unsaved {
    pub(crate) fn titles(&self) -> &[String] {
        &self.titles
    }
}

impl Shell {
    /// Quit: at once when nothing is unsaved, else after the question.
    pub(crate) fn request_quit(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.graph_do(cx, |c, cx| c.keep_typed(cx));
        let dirty = self.panels.graph().read(cx).dirty_workflows();
        if dirty.is_empty() {
            self.quit(cx);
        } else {
            self.ask(
                Intent::Quit,
                dirty.into_iter().map(|(_, title)| title).collect(),
                window,
                cx,
            );
        }
    }

    /// The window manager asks to close the window: it closes now when nothing is unsaved, else the
    /// question is asked and the window stays.
    pub(crate) fn window_should_close(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> bool {
        self.graph_do(cx, |c, cx| c.keep_typed(cx));
        if self.panels.graph().read(cx).dirty_workflows().is_empty() {
            crate::quitting(cx);
            self.write_layout(cx);
            self.write_tabs(cx);
            return true;
        }
        self.request_quit(window, cx);
        false
    }

    /// Closing workflows was asked for and some have unsaved changes (Ctrl+W, the tab's close button and menu).
    pub(crate) fn ask_close(
        &mut self,
        uids: Vec<u64>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let titles = self
            .panels
            .graph()
            .read(cx)
            .dirty_workflows()
            .into_iter()
            .filter(|(u, _)| uids.contains(u))
            .map(|(_, t)| t)
            .collect();
        self.ask(Intent::Close(uids), titles, window, cx);
    }

    fn ask(
        &mut self,
        intent: Intent,
        titles: Vec<String>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.unsaved.as_ref().is_some_and(|u| u.saving) {
            return;
        }
        self.unsaved = Some(Unsaved {
            intent,
            titles,
            saving: false,
        });
        // The question takes the keyboard (Escape cancels it).
        window.focus(&self.focus, cx);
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
    pub(crate) fn unsaved_dialog(&self, cx: &mut Context<Self>) -> Option<Stateful<Div>> {
        let u = self.unsaved.as_ref()?;
        let n = u.titles.len();
        let first = u.titles.first().cloned().unwrap_or_default();
        let (heading, consequence, save) = match &u.intent {
            Intent::Close(_) if n <= 1 => (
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
        let line = |text: String, ink: tk::ColorRole| {
            div()
                .type_role(tk::TypeRole::Ui)
                .text_color(theme::color(ink))
                .child(text)
        };
        let mut body = div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::S))
            .child(div().type_role(tk::TypeRole::Title).child(heading));
        if n > 1 {
            body = body.children(
                u.titles
                    .iter()
                    .map(|t| line(t.clone(), tk::ColorRole::Foreground)),
            );
        }
        let live = !u.saving;
        let status = if u.saving {
            "Saving…".to_owned()
        } else {
            consequence.to_owned()
        };
        let body = body.child(line(status, tk::ColorRole::Muted)).child(
            div()
                .flex()
                .justify_end()
                .gap(theme::px_space(tk::Space::S))
                .pt(theme::px_space(tk::Space::S))
                .child(
                    text_button("unsaved-cancel", "Cancel", false, live).on_click(cx.listener(
                        |this, _, window, cx| {
                            this.unsaved_cancel(window, cx);
                        },
                    )),
                )
                .child(
                    text_button("unsaved-discard", "Discard", false, live)
                        .border_1()
                        .border_color(theme::color(tk::ColorRole::Border))
                        .on_click(
                            cx.listener(|this, _, window, cx| this.unsaved_discard(window, cx)),
                        ),
                )
                .child(
                    text_button("unsaved-save", save, true, live)
                        .border_1()
                        .border_color(theme::color(tk::ColorRole::Accent))
                        .on_click(cx.listener(|this, _, window, cx| this.unsaved_save(window, cx))),
                ),
        );
        Some(modal("unsaved", 1.6, body))
    }
}
