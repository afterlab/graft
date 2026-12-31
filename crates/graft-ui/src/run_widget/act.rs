//! What the widget's buttons do. The widget knows only [`RunActions`]: it draws the buttons the app can serve
//! ([`RunActions::can`]) and hands over what was pressed.
//!
//! Pause, Resume, held runs, taking back added runs, running failed runs again, varying the seed and restarting the
//! engine are drawn and tested, and stay hidden until [`ShellActions`] serves them: move the act out of the `false` arm
//! of `can` and give it its arm in `act`.

use gpui_kit::*;
use graft_core::EngineApi;
use graft_engine::JobId;

use super::feed::RunFeed;
use super::state::Act;
use crate::canvas::BlockAction;
use crate::panels::PanelKind;
use crate::rt;
use crate::shell::Shell;

pub(crate) trait RunActions {
    /// Whether the app can do this: a button it cannot serve is not drawn.
    fn can(&self, act: Act) -> bool;

    fn act(&self, act: Act, window: &mut Window, cx: &mut App);
}

/// The real app: the shell and its engine.
pub(super) struct ShellActions {
    pub shell: WeakEntity<Shell>,
    pub feed: Entity<RunFeed>,
}

impl RunActions for ShellActions {
    fn can(&self, act: Act) -> bool {
        match act {
            Act::Run
            | Act::RunUntilStopped
            | Act::StopThis
            | Act::StopAll
            | Act::StopAfterThis
            | Act::ShowBlocker
            | Act::SetUp
            | Act::ShowFailed
            | Act::ShowResults
            | Act::Close => true,
            Act::Pause
            | Act::Resume
            | Act::LetGo
            | Act::UndoAdd
            | Act::VarySeed
            | Act::RunFailedAgain
            | Act::OpenOutputFolder
            | Act::RestartEngine => false,
        }
    }

    fn act(&self, act: Act, window: &mut Window, cx: &mut App) {
        let Some(shell) = self.shell.upgrade() else {
            return;
        };
        match act {
            Act::Run => shell.update(cx, |s, cx| s.run_graph(cx)),
            Act::RunUntilStopped => shell.update(cx, |s, cx| s.run_until_cancelled(cx)),
            Act::StopThis | Act::StopAll => {
                let all = act == Act::StopAll;
                let (uid, jobs) = self.feed.update(cx, |f, cx| f.stop(all, cx));
                shell.update(cx, |s, cx| s.stop_runs_of(uid, all, jobs, cx));
            }
            Act::StopAfterThis => {
                self.feed.update(cx, |f, cx| f.after_this(cx));
                shell.update(cx, |s, cx| {
                    s.until = None;
                    cx.notify();
                });
            }
            Act::ShowBlocker => shell.update(cx, |s, cx| s.show_blocker(window, cx)),
            Act::SetUp => shell.update(cx, |s, cx| {
                let setup = s.setup.clone();
                setup.update(cx, |setup, cx| setup.show(cx));
            }),
            Act::ShowFailed => {
                shell.update(cx, |s, cx| s.show_panel(PanelKind::Queue, window, cx));
                self.feed.update(cx, |f, cx| f.close(cx));
            }
            Act::ShowResults => {
                shell.update(cx, |s, cx| s.show_panel(PanelKind::Outputs, window, cx));
            }
            Act::Close => self.feed.update(cx, |f, cx| f.close(cx)),
            Act::Pause
            | Act::Resume
            | Act::LetGo
            | Act::UndoAdd
            | Act::VarySeed
            | Act::RunFailedAgain
            | Act::OpenOutputFolder
            | Act::RestartEngine => {}
        }
        // What was pressed shows at once, not with the next word from the engine.
        self.feed.update(cx, |f, cx| f.tell_now(cx));
    }
}

impl Shell {
    /// Run by its shortcut or a menu: the same press as the widget's button.
    pub(crate) fn press_run(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(widget) = self.run_widget.clone() else {
            return;
        };
        // The widget reads the shell, which is busy with this action now.
        window.defer(cx, move |window, cx| {
            widget.update(cx, |w, cx| w.press_run(window, cx))
        });
    }

    /// Stop by its shortcut or a menu: the widget stops the runs of the workflow on screen, and asks which when there
    /// are several. With nothing of this workflow to stop, or with the widget hidden, everything stops.
    pub(crate) fn press_stop(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let widget = (self.run_widget.clone())
            .filter(|_| self.panels.graph().read(cx).run_widget_shown() && !self.start_open);
        let Some(widget) = widget else {
            self.cancel_run(cx);
            return;
        };
        let shell = cx.weak_entity();
        window.defer(cx, move |window, cx| {
            if !widget.update(cx, |w, cx| w.press_stop(window, cx)) {
                shell.update(cx, |s, cx| s.cancel_run(cx)).ok();
            }
        });
    }

    /// Cancels these runs of the workflow `uid` and no others. With `all`, its Run Until Cancelled ends too, and its
    /// Runs still on their way to the engine (they wait for the Python setup) are given up.
    fn stop_runs_of(&mut self, uid: u64, all: bool, jobs: Vec<JobId>, cx: &mut Context<Self>) {
        if all {
            if self.until.as_ref().is_some_and(|u| u.uid() == uid) {
                self.until = None;
            }
            if self.pending_runs > 0 && self.panels.graph().read(cx).runs_on_their_way(uid) > 0 {
                self.run_epoch += 1;
                self.stop_requests.send_replace(());
                if let Some(engine) = self.bridge.read(cx).engine() {
                    engine.stop_waiting_runs();
                }
            }
        }
        let Some(engine) = self.bridge.read(cx).engine().cloned() else {
            return;
        };
        if !jobs.is_empty() {
            let cancel = async move {
                for job in jobs {
                    // One that ended by itself meanwhile has nothing to cancel.
                    engine.cancel(job).await.ok();
                }
            };
            rt::call(cx, cancel, |_, (), _| {});
        }
        cx.notify();
    }

    /// Show of a workflow that cannot run: the node, and the place that fixes it.
    fn show_blocker(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(block) = self.blocked.clone() else {
            return;
        };
        let graph = self.panels.graph().clone();
        graph.update(cx, |c, cx| c.show_blocked(&block.path, cx));
        match block.action {
            Some(BlockAction::Install) => graph.update(cx, |c, cx| c.ask_for_plugins(cx)),
            Some(BlockAction::Model { .. }) => self.show_panel(PanelKind::Models, window, cx),
            None => {}
        }
    }
}
