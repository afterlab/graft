//! When the runs cannot go on for a fault that is not theirs, or Graft's own parts are missing: one message in plain words
//! with what to do about it, and Repair. The queue keeps its runs meanwhile (`graft_engine::PauseReason::Fault`).

use gpui_kit::*;
use graft_engine::{PauseReason, QueueFault, QueuePause};

use crate::actions;
use crate::bridge::Severity;
use crate::dialog::{self, Ask};
use crate::panels::PanelKind;
use crate::rt;
use crate::shell::Shell;
use crate::snack::{self, Action as Press};

/// The one name for it, wherever it is said.
pub(crate) const PARTS_MISSING: &str = "Graft's own parts are missing";

/// How the message about a fault begins.
const NO_PYTHON: &str = "Python could not start";
const SAME_ERROR: &str = "Two runs in a row stopped with the same error";

/// What was said already: a fault is told once.
#[derive(Default)]
pub(crate) struct Told {
    fault: Option<QueueFault>,
    parts: bool,
}

/// "Python could not start", or that two runs had the same error.
pub(crate) fn title(fault: &QueueFault) -> &'static str {
    match fault.worker {
        Some(_) => NO_PYTHON,
        None => "The same error twice",
    }
}

/// Why the queue waits, for the person at the window.
pub(crate) fn words(fault: &QueueFault) -> String {
    let why = fault.why.trim_end_matches('.');
    match fault.worker {
        Some(_) => format!(
            "Paused: Python could not start, because {why}. The runs that wait are kept. Repair puts Python right and goes on; Resume only tries again."
        ),
        None => format!(
            "Paused: two runs in a row stopped with the same error, and the others would too. They are kept. The error: {why}."
        ),
    }
}

/// The fault the queue is paused for.
pub(crate) fn of(pause: &QueuePause) -> Option<&QueueFault> {
    (pause.fault.as_ref()).filter(|_| pause.reason == PauseReason::Fault)
}

fn press(label: &'static str, action: impl Action) -> Press {
    Press::new(label, move |window, cx| {
        window.dispatch_action(action.boxed_clone(), cx)
    })
}

impl Shell {
    /// Says a new fault, once.
    pub(crate) fn tell_faults(&mut self, cx: &mut Context<Self>) {
        let bridge = self.bridge.read(cx);
        let fault = bridge.queue_pause().and_then(|p| of(p).cloned());
        let parts = bridge.missing_packs().is_some();
        let waiting = bridge.board().live();
        let was = std::mem::replace(
            &mut self.told_faults,
            Told {
                fault: fault.clone(),
                parts,
            },
        );
        if parts && !was.parts {
            let actions = vec![
                press("Repair", actions::RepairPython),
                press("Show Details", actions::ShowLog),
            ];
            snack::show(Severity::Error, format!("{PARTS_MISSING}."), actions, cx);
            return;
        }
        // The same fault again after Resume is a new one: the pause was gone in between.
        let Some(fault) = fault.filter(|f| was.fault.as_ref() != Some(f)) else {
            return;
        };
        // The open Queue says it already, with the same buttons.
        if self.panel_shown(PanelKind::Queue, cx) {
            return;
        }
        let wait = match waiting {
            1 => "1 run waits".to_owned(),
            n => format!("{n} runs wait"),
        };
        let text = match fault.worker {
            Some(_) => format!("{NO_PYTHON}: {}. {wait}.", fault.why),
            None => format!("{SAME_ERROR}. {wait}."),
        };
        let mut actions = vec![press("Resume", actions::ResumeQueue)];
        if fault.worker.is_some() {
            actions.insert(0, press("Repair", actions::RepairPython));
        }
        actions.push(press("Show Details", actions::ShowRun { job: fault.job }));
        snack::show(Severity::Error, text, actions, cx);
    }

    /// The Queue came on screen: what it says about the pause needs no second message over it.
    pub(crate) fn queue_says_it(&self, cx: &mut App) {
        if self.panel_shown(PanelKind::Queue, cx)
            && [NO_PYTHON, SAME_ERROR].iter().any(|t| snack::says(t, cx))
        {
            snack::hide(cx);
        }
    }

    /// Repair: puts Graft's own files back, reads the nodes again and tries Python. When it starts, the runs that wait go
    /// on; when it does not, its packages can be set up anew, which is asked first.
    pub(crate) fn repair_python(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if std::mem::replace(&mut self.repairing, true) {
            return;
        }
        let Some(engine) = self.bridge.read(cx).engine().cloned() else {
            self.repairing = false;
            return;
        };
        let pause = self.bridge.read(cx).queue_pause();
        let fault = pause.and_then(|p| of(p).cloned());
        let env = fault.as_ref().and_then(|f| f.worker.clone());
        self.tell("Repairing…", cx);
        let (on, tried) = (engine.clone(), env.clone());
        let work = async move {
            on.repair_python(tried.as_deref()).await?;
            on.resume_fault().await;
            Ok::<(), graft_core::CoreError>(())
        };
        let handle = window.window_handle();
        rt::call(cx, work, move |this, done, cx| {
            this.repairing = false;
            cx.notify();
            let Err(e) = done else {
                this.tell("Repaired: Python starts again.", cx);
                return;
            };
            let parts = this.bridge.read(cx).missing_packs().is_some();
            // The question says that it did not help.
            let Some(env) = env.filter(|_| !parts) else {
                return this.failed("Repair did not help", &e, cx);
            };
            tracing::error!("Python still does not start after a repair: {e}");
            let shell = cx.weak_entity();
            cx.defer(move |cx| {
                handle
                    .update(cx, |_, window, cx| ask_rebuild(env, shell, window, cx))
                    .ok();
            });
        });
    }

    fn rebuild_python(&mut self, env: String, cx: &mut Context<Self>) {
        let Some(engine) = self.bridge.read(cx).engine().cloned() else {
            return;
        };
        let reset = async move { engine.reset_environment(&env).await };
        rt::call(cx, reset, |this, done, cx| match done {
            Ok(()) => this.setup.update(cx, |s, cx| s.show(cx)),
            Err(e) => this.failed("Could not remove the old Python packages", &e, cx),
        });
    }
}

fn ask_rebuild(env: String, shell: WeakEntity<Shell>, window: &mut Window, cx: &mut App) {
    let ask = Ask::new("Set Python up again?", "Set Up Again").cautious().text("Python still does not start. Its packages are removed and set up again, which takes some minutes and may download them again. Your models, workflows and results are not touched, and the runs that wait are kept.");
    dialog::confirm(ask, window, cx, move |_, cx| {
        shell
            .update(cx, |this, cx| this.rebuild_python(env, cx))
            .ok();
    });
}
