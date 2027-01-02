//! The shell's side of updates: Help > Check for Updates, Restart to Update and the status-bar notice.

use gpui_kit::*;
use graft_tokens as tk;

use super::{Phase, Restart};
use crate::chrome;
use crate::shell::Shell;
use crate::theme;

impl Shell {
    /// Help > Check for Updates…: a check whose outcome is said. With an update ready and none newer, it asks
    /// whether to restart into it ([`Self::offer_restart`]).
    pub(crate) fn check_for_updates(&mut self, _: &mut Window, cx: &mut Context<Self>) {
        self.updates.update(cx, |u, cx| u.check(true, cx));
    }

    /// The downloaded update, asked for by name.
    pub(crate) fn offer_restart(
        &mut self,
        version: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let ask = crate::dialog::Ask::new(format!("Graft {version} is ready"), "Restart to Update")
            .text("Graft waits for running jobs and asks about unsaved work first.")
            .no("Later");
        let me = cx.weak_entity();
        crate::dialog::confirm(ask, window, cx, move |window, cx| {
            me.update(cx, |shell, cx| shell.restart_to_update(window, cx))
                .ok();
        });
    }

    /// The start after an update that did not go through says so.
    pub(crate) fn say_update_failed(
        &mut self,
        version: String,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let text = format!(
            "Graft {version} was not installed: this is still Graft {}. The log says why.",
            env!("CARGO_PKG_VERSION")
        );
        let trouble = crate::plain::Trouble {
            text,
            help: Some(crate::plain::Help::Log),
        };
        cx.defer_in(window, move |shell, window, cx| {
            shell.ask_help("The update did not go through", trouble, window, cx)
        });
    }

    /// Something the user asked for did not work: why, with the one thing that helps as the button.
    pub(crate) fn ask_help(
        &mut self,
        title: &'static str,
        trouble: crate::plain::Trouble,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let help = trouble.help.unwrap_or(crate::plain::Help::Log);
        let ask = crate::dialog::Ask::new(title, help.label())
            .text(trouble.text)
            .no("Close");
        crate::dialog::confirm(ask, window, cx, move |window, cx| {
            window.dispatch_action(help.action(), cx)
        });
    }

    /// Work an update must not interrupt: jobs queued or running (whoever started them), a Run being sent,
    /// Run Until Cancelled, a Python setup.
    fn update_waits(&self, cx: &App) -> bool {
        self.bridge.read(cx).board().live() > 0
            || self.pending_runs > 0
            || self.until.is_some()
            || self.setup.read(cx).is_running()
    }

    /// Quit (asking about unsaved work) so the updater can apply the ready update and start Graft again;
    /// while work goes, when the queue is empty.
    pub(crate) fn restart_to_update(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !matches!(self.updates.read(cx).phase(), Phase::Ready { .. }) {
            return;
        }
        if self.update_waits(cx) {
            self.updates.update(cx, |u, cx| {
                u.restart = Restart::WhenIdle;
                cx.notify();
            });
            self.tell("Graft restarts to update when the queue is empty.", cx);
            return;
        }
        self.updates.update(cx, |u, _| u.restart = Restart::OnQuit);
        self.request_quit(window, cx);
    }

    /// The engine changed: a restart that waits for the queue goes ahead once nothing runs.
    pub(crate) fn restart_if_idle(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.updates.read(cx).restart == Restart::WhenIdle && !self.update_waits(cx) {
            self.updates.update(cx, |u, _| u.restart = Restart::OnQuit);
            self.request_quit(window, cx);
        }
    }

    /// The unsaved-changes question was cancelled: no restart.
    pub(crate) fn cancel_update_restart(&mut self, cx: &mut Context<Self>) {
        self.updates.update(cx, |u, _| {
            if u.restart == Restart::OnQuit {
                u.restart = Restart::No;
            }
        });
    }

    /// The status bar's quiet notice while an update is ready; a click restarts into it.
    pub(crate) fn update_badge(&self, cx: &mut Context<Self>) -> Option<impl IntoElement> {
        let updates = self.updates.read(cx);
        let Phase::Ready { version } = updates.phase() else {
            return None;
        };
        let (label, ink) = match updates.restart {
            Restart::WhenIdle => ("Updates after the queue".to_owned(), tk::ColorRole::Muted),
            _ => (
                format!("Update {version} · Restart"),
                tk::ColorRole::Foreground,
            ),
        };
        Some(
            chrome::status_item("update-badge")
                .on_click(cx.listener(|this, _, window, cx| this.restart_to_update(window, cx)))
                .child(chrome::status_text(label).text_color(theme::color(ink))),
        )
    }
}
