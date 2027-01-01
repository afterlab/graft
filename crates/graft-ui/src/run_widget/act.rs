//! What the widget's buttons do. The widget knows only [`RunActions`], to which it hands over what was pressed.

use gpui_kit::*;
use graft_engine::JobId;

use super::feed::RunFeed;
use super::state::{Act, Phase};
use crate::canvas::{BlockAction, RunBlock};
use crate::panels::PanelKind;
use crate::shell::Shell;

pub(crate) trait RunActions {
    fn act(&self, act: Act, window: &mut Window, cx: &mut App);
}

/// The real app: the shell and its engine.
pub(super) struct ShellActions {
    pub shell: WeakEntity<Shell>,
    pub feed: Entity<RunFeed>,
}

impl RunActions for ShellActions {
    fn act(&self, act: Act, window: &mut Window, cx: &mut App) {
        let Some(shell) = self.shell.upgrade() else {
            return;
        };
        match act {
            Act::Run => shell.update(cx, |s, cx| s.run_graph(cx)),
            Act::RunUntilStopped => shell.update(cx, |s, cx| s.run_until_cancelled(cx)),
            Act::StopThis | Act::StopAll => {
                let all = act == Act::StopAll;
                let (uid, jobs, hold) = self.feed.update(cx, |f, cx| f.stop(all, cx));
                shell.update(cx, |s, cx| s.stop_runs_of(uid, all, hold, jobs, cx));
            }
            Act::StopEverything => shell.update(cx, |s, cx| s.cancel_run(cx)),
            Act::Pause => shell.update(cx, |s, cx| s.pause_queue(cx)),
            Act::Resume => {
                let (uid, held) = self.feed.update(cx, |f, cx| {
                    let stopped = matches!(f.state(cx).phase, Phase::Stopped { .. });
                    (f.uid(cx), stopped)
                });
                shell.update(cx, |s, cx| s.resume_runs(uid, held, cx));
            }
            Act::LetGo => {
                let uid = self.feed.read(cx).uid(cx);
                shell.update(cx, |s, cx| {
                    let of = s.of_tab(uid, cx);
                    s.bridge.update(cx, |b, cx| {
                        let runs = b.take_held(of, cx);
                        b.let_go(uid, runs, cx);
                    });
                    s.count_batches(cx);
                });
                // What had been stopped is read with it.
                self.feed.update(cx, |f, cx| f.close(cx));
            }
            Act::KeepHeld => shell.update(cx, |s, cx| {
                s.bridge.update(cx, |b, cx| b.keep_held(cx));
                s.count_batches(cx);
            }),
            Act::UndoAdd => {
                let jobs = self.feed.update(cx, |f, cx| f.take_added(cx));
                shell.update(cx, |s, cx| s.take_back(jobs, cx));
            }
            Act::VarySeed => {
                let graph = shell.read(cx).panels.graph().clone();
                graph.update(cx, |c, cx| c.vary_seeds(cx));
            }
            Act::RunFailedAgain => {
                let jobs = self.feed.read(cx).failed(cx);
                shell.update(cx, |s, cx| s.run_again(&jobs, cx));
            }
            Act::OpenOutputFolder => shell.update(cx, |s, cx| s.open_outputs(cx)),
            Act::StopAfterThis => {
                self.feed.update(cx, |f, cx| f.after_this(cx));
                shell.update(cx, |s, cx| {
                    s.until = None;
                    cx.notify();
                });
            }
            Act::ShowBlocker => shell.update(cx, |s, cx| {
                let checked = self.feed.update(cx, |f, cx| f.blocker(cx));
                s.show_blocker(checked, window, cx)
            }),
            Act::SetUp => shell.update(cx, |s, cx| {
                let setup = s.setup.clone();
                setup.update(cx, |setup, cx| setup.show(cx));
            }),
            Act::ShowFailed => {
                shell.update(cx, |s, cx| s.show_panel(PanelKind::Queue, window, cx));
                self.feed.update(cx, |f, cx| f.close(cx));
            }
            Act::ShowFault => {
                let pause = self.feed.read(cx).fault(cx);
                shell.update(cx, |s, cx| {
                    s.show_panel(PanelKind::Queue, window, cx);
                    if let Some(job) = pause {
                        let queue = s.panels.queue().clone();
                        queue.update(cx, |q, cx| q.show(job, cx));
                    }
                });
            }
            Act::ShowResults => {
                shell.update(cx, |s, cx| s.show_panel(PanelKind::Outputs, window, cx));
            }
            Act::Close => self.feed.update(cx, |f, cx| f.close(cx)),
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
            .filter(|_| self.panels.graph().read(cx).run_widget_shown() && !self.canvas_covered());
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
    /// With `hold` they are kept for Resume.
    fn stop_runs_of(
        &mut self,
        uid: u64,
        all: bool,
        hold: bool,
        jobs: Vec<JobId>,
        cx: &mut Context<Self>,
    ) {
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
        self.stop_jobs(&jobs, hold, cx);
        cx.notify();
    }

    /// The history counts held runs as open, and those that were let go as stopped.
    fn count_batches(&mut self, cx: &mut Context<Self>) {
        let queue = self.panels.queue().clone();
        queue.update(cx, |q, cx| q.batches_changed(cx));
    }

    /// Opens the folder the runs save to.
    fn open_outputs(&mut self, cx: &mut Context<Self>) {
        let Some(engine) = self.bridge.read(cx).engine() else {
            return;
        };
        let folder = engine.runtime().outputs_dir();
        // It is made with the first file.
        let there = std::fs::create_dir_all(&folder);
        match there.and_then(|()| graft_types::fs_util::canonicalize(&folder)) {
            Ok(folder) => cx.open_with_system(&folder),
            Err(e) => self.failed("Could not open the outputs folder", &e, cx),
        }
    }

    /// Show of a workflow that cannot run: the node, and the place that fixes it.
    fn show_blocker(
        &mut self,
        checked: Option<RunBlock>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let refused = self
            .blocked
            .clone()
            .filter(|b| !b.path.is_empty() || checked.is_none());
        let Some(block) = refused.or(checked) else {
            return;
        };
        let graph = self.panels.graph().clone();
        graph.update(cx, |c, cx| c.show_blocked(&block.path, cx));
        match block.action {
            Some(BlockAction::Repair) => self.repair_python(window, cx),
            Some(BlockAction::Install) => graph.update(cx, |c, cx| c.ask_for_plugins(cx)),
            Some(BlockAction::Model { .. }) => self.show_panel(PanelKind::Models, window, cx),
            None => {}
        }
    }
}
