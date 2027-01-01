//! The first-run Python setup screen. It replaces the bare "Set up a Python environment" approval:
//! one row per step (uv when none is found, the managed Python, PyTorch for this GPU, the plugins'
//! packages, the install) with its size and live progress, the disk check in one line, a failure
//! as one sentence with Retry, and everything technical (plan notes, paths, uv's output, the error
//! detail) behind Details. It can be hidden while the setup runs: graphs of built-in nodes keep
//! working meanwhile. A run that needs an environment asks through this screen; its approval is
//! answered by Set up; Later closes the screen and the run waits for the setup (the status bar offers
//! "Set up Python"). Opened for a run, it closes on its own after a success.

mod view;

use gpui_kit::*;
use graft_core::{
    ApprovalDecision, ApprovalKind, ApprovalRequest, EngineEvent, EnvId, PrepareFileState,
    PrepareState, SetupFailure, SetupPlan, SetupProgress, StepKey, StepState,
};
use graft_tokens as tk;
use std::{collections::BTreeMap, time::Instant};

use crate::bridge::{BridgeEvent, EngineBridge, Severity};

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Stage {
    /// Measuring what will be downloaded.
    Planning,
    /// The plan is shown; nothing started.
    Ready,
    Running,
    Done,
    Failed(SetupFailure),
}

/// What one step shows: its state, bytes and the line uv is on.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct StepView {
    pub state: StepState,
    pub done: u64,
    pub total: u64,
    pub exact: bool,
    pub current: Option<String>,
}

/// The ffmpeg offer's state: the button, the download, how it ended.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum FfmpegState {
    Offered,
    Downloading,
    Installed,
    Failed(String),
}

/// What an update may download by itself, when Python was set up before.
const QUIET_BYTES: u64 = 50_000_000;

/// A few changed packages after an update are fetched without a question; all else asks.
fn goes_quietly(plan: &SetupPlan, update: bool) -> bool {
    let known = plan.steps.iter().filter(|s| s.needed).all(|s| s.exact);
    update
        && !plan.is_ready()
        && plan.warnings.is_empty()
        && plan.disk_ok()
        && known
        && plan.download_bytes <= QUIET_BYTES
}

/// What the status bar says while something is left to set up: a person who has Python is not asked to set it up.
fn left_to_do(update: bool, offline: bool) -> &'static str {
    match (update, offline) {
        (false, _) => "Set up Python",
        (true, false) => "Update Python parts",
        (true, true) => "Python parts need an update, Graft is offline",
    }
}

/// What the status bar says after a failure: what went by itself was not a setup.
fn failed_words(quiet: bool, title: &str) -> String {
    if quiet {
        format!("Python parts not updated: {title}")
    } else {
        format!("Python setup failed: {title}")
    }
}

pub struct SetupScreen {
    pub(crate) ffmpeg: FfmpegState,
    pub(crate) bridge: Entity<EngineBridge>,
    pub(crate) plan: Option<SetupPlan>,
    pub(crate) stage: Stage,
    /// Live progress per (step, environment).
    pub(crate) progress: BTreeMap<(StepKey, Option<String>), StepView>,
    pub(crate) open: bool,
    /// Runs waiting for the environment (their approval requests).
    pub(crate) requests: Vec<ApprovalRequest>,
    /// Runs that the setup going on now was started for, or that came meanwhile: they go when it is done. After a failure
    /// they wait on, so that Retry is all there is to do.
    going: Vec<ApprovalRequest>,
    pub(crate) started: Option<Instant>,
    pub(crate) finished: Option<std::time::Duration>,
    pub(crate) last_line: Option<String>,
    pub(crate) held: crate::dialog::While,
    /// Opened by a run that needs Python, not by the user: closes itself after a success.
    pub(crate) auto_opened: bool,
    /// The Details section is expanded.
    pub(crate) details: bool,
    /// One line per environment for Details (Python version, PyTorch build, plugins).
    pub(crate) env_lines: Vec<String>,
    /// The status bar says "Python ready" until then (after the screen closed itself).
    ready_note_until: Option<Instant>,
    /// A model's download sets it up now, with its own progress: nothing asks for a setup beside it.
    comes_with_download: bool,
    /// The first look after the start: a small update of what is there goes by itself.
    starting: bool,
    /// It goes by itself: the status bar says it, and nothing opens, also when it fails.
    quiet: bool,
    /// What the status bar says while the plan has work.
    left: &'static str,
    /// Refreshes elapsed time and progress text once a second while the setup runs.
    ticker: Option<Task<()>>,
    _tasks: Vec<Task<()>>,
    _subscription: Subscription,
}

impl SetupScreen {
    pub fn new(bridge: Entity<EngineBridge>, cx: &mut Context<Self>) -> Self {
        let subscription = cx.subscribe(&bridge, |this, _, event: &BridgeEvent, cx| {
            this.on_event(&event.0, cx)
        });
        let mut tasks = Vec::new();
        let engine = bridge.read(cx).engine().cloned();
        if let Some(engine) = &engine {
            let mut progress = engine.env_setup_progress();
            tasks.push(cx.spawn(async move |this, cx| {
                while let Some(p) = progress.recv().await {
                    if this.update(cx, |s, cx| s.on_progress(p, cx)).is_err() {
                        break;
                    }
                }
            }));
            let mut lines = engine.env_setup_lines();
            tasks.push(cx.spawn(async move |this, cx| {
                while let Some(e) = lines.recv().await {
                    let Some(line) = e.line else { continue };
                    if this.update(cx, |s, cx| s.on_line(line, cx)).is_err() {
                        break;
                    }
                }
            }));
        }
        // Not over the window at every start: Start offers it, the status bar says it, and a run that needs it asks.
        let needed = engine.as_ref().is_some_and(|e| e.needs_env_setup());
        let mut screen = Self {
            ffmpeg: FfmpegState::Offered,
            bridge,
            plan: None,
            stage: Stage::Planning,
            progress: BTreeMap::new(),
            open: false,
            requests: Vec::new(),
            going: Vec::new(),
            started: None,
            finished: None,
            last_line: None,
            held: Default::default(),
            auto_opened: false,
            details: false,
            env_lines: Vec::new(),
            ready_note_until: None,
            comes_with_download: false,
            starting: true,
            quiet: false,
            left: left_to_do(false, false),
            ticker: None,
            _tasks: tasks,
            _subscription: subscription,
        };
        if needed {
            screen.refresh_plan(cx);
        }
        screen
    }

    pub fn is_open(&self) -> bool {
        self.open
    }

    /// A setup is downloading or installing now.
    pub fn is_running(&self) -> bool {
        matches!(self.stage, Stage::Running)
    }

    /// The status bar text while the screen is hidden: setup progress, or that setup is needed.
    pub fn status(&self) -> Option<(String, bool)> {
        match &self.stage {
            Stage::Running => {
                let what = if self.quiet {
                    "Updating Python parts"
                } else {
                    "Python setup"
                };
                Some((format!("{what} {:.0}%", self.fraction() * 100.0), false))
            }
            Stage::Failed(f) => Some((failed_words(self.quiet, &f.title), true)),
            Stage::Done if self.ready_note_until.is_some_and(|t| Instant::now() < t) => {
                Some(("Python ready".into(), false))
            }
            Stage::Ready | Stage::Planning if !self.open && self.needs_setup_hint() => {
                Some((self.left.into(), true))
            }
            _ => None,
        }
    }

    fn needs_setup_hint(&self) -> bool {
        if self.comes_with_download {
            return false;
        }
        self.plan.as_ref().is_some_and(|p| !p.is_ready()) || !self.requests.is_empty()
    }

    /// Open the screen at the user's request (status bar, the Run menu).
    pub fn show(&mut self, cx: &mut Context<Self>) {
        self.auto_opened = false;
        self.open_screen(cx);
    }

    /// Open the screen because a run needs Python: it closes itself after a success.
    fn show_auto(&mut self, cx: &mut Context<Self>) {
        if !self.open {
            self.auto_opened = true;
        }
        self.open_screen(cx);
    }

    fn open_screen(&mut self, cx: &mut Context<Self>) {
        self.open = true;
        self.ready_note_until = None;
        // Measure again (plugins may have changed since); a setup in progress keeps its screen.
        if self.stage != Stage::Running {
            self.refresh_plan(cx);
        }
        cx.notify();
    }

    /// The stage follows the new plan every time (Done when nothing is left to set up, else Ready), unless
    /// a setup is running: a plugin installed after an earlier setup needs its own.
    pub(crate) fn refresh_plan(&mut self, cx: &mut Context<Self>) {
        let Some(engine) = self.bridge.read(cx).engine().cloned() else {
            return;
        };
        if self.stage == Stage::Running {
            return;
        }
        self.stage = Stage::Planning;
        cx.notify();
        let extra = self.on_demand_asked(&engine);
        let update = engine.setup_is_update();
        self.left = left_to_do(engine.python_is_outdated(), engine.works_offline());
        cx.spawn(async move |this, cx| {
            let plan = engine.env_setup_plan_with(extra).await;
            this.update(cx, |s, cx| {
                if s.stage == Stage::Planning {
                    // A run still waiting for an environment is offered Set up even when the plan looks ready.
                    s.stage = if plan.is_ready() && s.requests.is_empty() {
                        Stage::Done
                    } else {
                        Stage::Ready
                    };
                }
                if s.stage == Stage::Ready {
                    // What an earlier setup did is not this plan's progress.
                    s.progress.clear();
                    (s.started, s.finished, s.last_line) = (None, None, None);
                }
                s.refresh_env_lines(cx);
                let first = std::mem::take(&mut s.starting);
                let quiet = first && !s.open && s.stage == Stage::Ready && s.requests.is_empty();
                let quiet = quiet && goes_quietly(&plan, update);
                s.plan = Some(plan);
                if quiet {
                    s.start(cx);
                    s.quiet = true;
                }
                cx.notify();
            })
            .ok();
        })
        .detach();
    }

    /// The ffmpeg offer's button: download it into Graft's folder, then hand it to the media viewers and
    /// to workers started from now on.
    pub(crate) fn install_ffmpeg(&mut self, cx: &mut Context<Self>) {
        if self.ffmpeg == FfmpegState::Downloading {
            return;
        }
        let Some(engine) = self.bridge.read(cx).engine().cloned() else {
            return;
        };
        self.ffmpeg = FfmpegState::Downloading;
        cx.notify();
        let job = engine.install_ffmpeg();
        cx.spawn(async move |this, cx| {
            let result = job.await;
            this.update(cx, |s, cx| {
                s.ffmpeg = match result {
                    Ok(Ok((ffmpeg, ffprobe))) => {
                        crate::media::ffmpeg::configure(crate::media::MediaConfig {
                            ffmpeg: Some(ffmpeg),
                            ffprobe: Some(ffprobe),
                        });
                        FfmpegState::Installed
                    }
                    Ok(Err(f)) => FfmpegState::Failed(f.title),
                    Err(e) => FfmpegState::Failed(e.to_string()),
                };
                cx.notify();
            })
            .ok();
        })
        .detach();
    }

    /// Start (or retry) the setup: the button is the consent for the downloads the plan listed, and
    /// the runs that were waiting for it go when it is done.
    pub(crate) fn start(&mut self, cx: &mut Context<Self>) {
        if self.stage == Stage::Running {
            return;
        }
        let Some(engine) = self.bridge.read(cx).engine().cloned() else {
            return;
        };
        // The environments built on demand that the waiting runs asked for: the plan showed their questions.
        let extra = self.on_demand_asked(&engine);
        self.going.append(&mut self.requests);
        self.progress.clear();
        self.quiet = false;
        self.stage = Stage::Running;
        self.started = Some(Instant::now());
        self.finished = None;
        self.last_line = None;
        self.bridge.update(cx, |b, cx| {
            b.note(Severity::Info, "setup", "Python setup started", cx)
        });
        cx.notify();
        self.ticker = Some(cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor().timer(tk::timing::SETUP_TICK).await;
                if this.update(cx, |_, cx| cx.notify()).is_err() {
                    break;
                }
            }
        }));
        let job = engine.start_env_setup_with(extra);
        cx.spawn(async move |this, cx| {
            let result = job.await;
            let result = result.unwrap_or_else(|e| {
                Err(SetupFailure {
                    kind: graft_core::FailureKind::Other,
                    title: "Setup stopped".into(),
                    hint: "Press Retry.".into(),
                    detail: e.to_string(),
                })
            });
            this.update(cx, |s, cx| s.ended(result, &engine, cx)).ok();
        })
        .detach();
    }

    /// The setup is over: the runs that wait for it go, or wait on when it failed.
    fn ended(
        &mut self,
        result: Result<Vec<graft_core::EnvInfo>, SetupFailure>,
        engine: &graft_core::LocalEngine,
        cx: &mut Context<Self>,
    ) {
        let s = self;
        s.ticker = None;
        s.finished = s.started.map(|t| t.elapsed());
        match result {
            Ok(_) => {
                // The plan stays: every step it listed now shows done, with what it took.
                s.stage = Stage::Done;
                for req in std::mem::take(&mut s.going) {
                    engine
                        .resolve_approval(&req.id, ApprovalDecision::Approved { remember: false });
                }
                s.refresh_env_lines(cx);
                s.bridge.update(cx, |b, cx| {
                    b.note(Severity::Info, "setup", "Python setup finished", cx)
                });
                if !s.requests.is_empty() {
                    // A run asked meanwhile for an environment built on demand: its question comes now.
                    s.refresh_plan(cx);
                    s.open = true;
                } else if s.open && s.auto_opened {
                    s.close_after_success(cx);
                } else if s.quiet && !s.open {
                    s.say_ready(cx);
                }
            }
            Err(f) => {
                let going = std::mem::take(&mut s.going);
                s.requests.splice(0..0, going);
                s.bridge.update(cx, |b, cx| {
                    b.note(
                        Severity::Error,
                        "setup",
                        failed_words(s.quiet, &f.headline()),
                        cx,
                    )
                });
                s.stage = Stage::Failed(f);
                s.open |= !s.quiet;
            }
        }
        cx.notify();
    }

    /// Close the screen. Before a start this is "Later": the runs that asked keep waiting and go once
    /// the setup is started ("Set up Python" in the status bar); while the setup runs it keeps running
    /// in the background.
    pub(crate) fn close(&mut self, cx: &mut Context<Self>) {
        self.open = false;
        cx.emit(SetupClosed);
        cx.notify();
    }

    /// The environments built on demand that the waiting runs ask for.
    fn on_demand_asked(&self, engine: &graft_core::LocalEngine) -> Vec<EnvId> {
        let mut out: Vec<EnvId> = Vec::new();
        for id in self.requests.iter().flat_map(|r| on_demand_of(engine, r)) {
            if !out.contains(&id) {
                out.push(id);
            }
        }
        out
    }

    /// One line per environment for Details: Python version, the PyTorch build once built, plugins.
    fn refresh_env_lines(&mut self, cx: &mut Context<Self>) {
        let envs = self
            .bridge
            .read(cx)
            .engine()
            .map(|e| e.environments())
            .unwrap_or_default();
        self.env_lines = envs
            .iter()
            .map(|env| {
                let torch = env
                    .torch_index
                    .as_deref()
                    .map(|t| format!(", PyTorch {}", graft_core::torch_set_label(t)))
                    .unwrap_or_default();
                let plugins: Vec<&str> = env.plugins.iter().map(|p| p.name.as_str()).collect();
                format!(
                    "Python {}{torch}: {}",
                    env.python_version,
                    plugins.join(", ")
                )
            })
            .collect();
    }

    /// "Python ready" in the status bar for a moment.
    fn say_ready(&mut self, cx: &mut Context<Self>) {
        self.ready_note_until = Some(Instant::now() + tk::timing::TOAST);
        cx.spawn(async move |this, cx| {
            cx.background_executor().timer(tk::timing::TOAST).await;
            this.update(cx, |_, cx| cx.notify()).ok();
        })
        .detach();
    }

    /// Opened by the app: show the finished screen a moment, close it, and leave a note in the status bar.
    fn close_after_success(&mut self, cx: &mut Context<Self>) {
        cx.spawn(async move |this, cx| {
            cx.background_executor()
                .timer(tk::timing::SETUP_AUTO_CLOSE)
                .await;
            this.update(cx, |s, cx| {
                if !(s.open && s.auto_opened && s.stage == Stage::Done) {
                    return;
                }
                s.close(cx);
                s.say_ready(cx);
                cx.notify();
            })
            .ok();
        })
        .detach();
    }

    /// Enter: start, retry, or close when finished.
    pub(crate) fn primary(&mut self, cx: &mut Context<Self>) {
        match self.stage {
            Stage::Ready | Stage::Failed(_) => self.start(cx),
            Stage::Done | Stage::Running => self.close(cx),
            Stage::Planning => {}
        }
    }

    fn on_event(&mut self, event: &EngineEvent, cx: &mut Context<Self>) {
        match event {
            EngineEvent::ApprovalRequested { req }
                if matches!(req.kind, ApprovalKind::SyncEnvironment { .. }) =>
            {
                let Some(engine) = self.bridge.read(cx).engine().cloned() else {
                    return;
                };
                // A remembered approval may answer it at once: look again a moment later.
                let id = req.id.clone();
                cx.spawn(async move |this, cx| {
                    cx.background_executor()
                        .timer(tk::timing::DEV_FEED_INTERVAL)
                        .await;
                    this.update(cx, |s, cx| {
                        if let Some(req) =
                            engine.pending_approvals().into_iter().find(|r| r.id == id)
                        {
                            if !s.requests.iter().any(|r| r.id == req.id) {
                                s.requests.push(req);
                            }
                            if s.stage == Stage::Running {
                                // Already setting up: the run goes when that is done, unless it needs an
                                // environment built on demand, whose question comes then.
                                let (asks, goes): (Vec<_>, Vec<_>) = s
                                    .requests
                                    .drain(..)
                                    .partition(|r| !on_demand_of(&engine, r).is_empty());
                                s.going.extend(goes);
                                s.requests = asks;
                            } else {
                                s.show_auto(cx);
                            }
                            cx.notify();
                        }
                    })
                    .ok();
                })
                .detach();
            }
            EngineEvent::ApprovalResolved { id, .. } => {
                let waiting = self.requests.len();
                self.requests.retain(|r| r.id != *id);
                self.going.retain(|r| r.id != *id);
                // The screen opened for a run that was stopped meanwhile: it has nothing left to ask.
                if waiting > self.requests.len()
                    && self.requests.is_empty()
                    && self.open
                    && self.auto_opened
                    && self.stage != Stage::Running
                {
                    self.close(cx);
                }
                cx.notify();
            }
            EngineEvent::Preparation { preparation } if self.stage != Stage::Running => {
                let Some(python) = &preparation.python else {
                    return;
                };
                let goes = matches!(
                    (preparation.state, python.state),
                    (
                        PrepareState::Downloading,
                        PrepareFileState::Waiting | PrepareFileState::Downloading
                    )
                );
                if goes != self.comes_with_download {
                    self.comes_with_download = goes;
                    if !goes {
                        // Nothing is asked for until it is known what is missing now.
                        self.plan = None;
                        self.refresh_plan(cx);
                    }
                    cx.notify();
                }
            }
            EngineEvent::PluginsChanged if !matches!(self.stage, Stage::Running) => {
                self.refresh_plan(cx)
            }
            _ => {}
        }
    }

    fn on_progress(&mut self, p: SetupProgress, cx: &mut Context<Self>) {
        let key = (p.step, p.env.as_ref().map(|e: &EnvId| e.0.clone()));
        self.progress.insert(
            key,
            StepView {
                state: p.state,
                done: p.done,
                total: p.total,
                exact: p.exact,
                current: p.current,
            },
        );
        // A setup that was started elsewhere (the Assistant's card) has installed: the status bar stops asking for one.
        if self.stage != Stage::Running && p.step == StepKey::Install && p.state == StepState::Done
        {
            self.refresh_plan(cx);
        }
        cx.notify();
    }

    fn on_line(&mut self, line: String, cx: &mut Context<Self>) {
        if self.stage == Stage::Running {
            self.last_line = Some(line);
            cx.notify();
        }
    }

    /// One step as shown: the planned size until progress arrives, then the sum over environments.
    pub(crate) fn step_view(&self, key: StepKey) -> StepView {
        let planned = self.plan.as_ref().and_then(|p| p.step(key));
        let entries: Vec<&StepView> = self
            .progress
            .iter()
            .filter(|((k, _), _)| *k == key)
            .map(|(_, v)| v)
            .collect();
        let idle = if planned.is_some_and(|s| s.needed) {
            StepState::Waiting
        } else {
            StepState::Skipped
        };
        if entries.is_empty() {
            let total = planned.map_or(0, |s| s.bytes);
            let state = if self.stage == Stage::Done {
                StepState::Done
            } else {
                idle
            };
            return StepView {
                state,
                done: if state == StepState::Done { total } else { 0 },
                total,
                exact: planned.is_none_or(|s| s.exact),
                current: None,
            };
        }
        let per_env = matches!(key, StepKey::Torch | StepKey::Packages | StepKey::Install);
        let planned_envs = self.plan.as_ref().map_or(1, |p| p.envs.len().max(1));
        let envs_reported = entries.len();
        let any = |s: StepState| entries.iter().any(|v| v.state == s);
        let all_finished = entries
            .iter()
            .all(|v| matches!(v.state, StepState::Done | StepState::Skipped));
        // Nothing goes on after a failure, whatever a step said last.
        let stopped = matches!(self.stage, Stage::Failed(_));
        let state = if any(StepState::Failed) {
            StepState::Failed
        } else if any(StepState::Running) && stopped {
            StepState::Waiting
        } else if any(StepState::Running) {
            StepState::Running
        } else if all_finished
            && (!per_env || envs_reported >= planned_envs || self.stage == Stage::Done)
        {
            if entries.iter().all(|v| v.state == StepState::Skipped) {
                StepState::Skipped
            } else {
                StepState::Done
            }
        } else if self.stage == Stage::Running && all_finished {
            StepState::Running
        } else {
            idle
        };
        let reported: u64 = entries.iter().map(|v| v.total).sum();
        // uv and Python report their real size; until then the planned estimate stands.
        let total = if per_env || reported > 0 {
            reported
        } else {
            planned.map_or(0, |s| s.bytes)
        };
        let done: u64 = entries.iter().map(|v| v.done).sum();
        let current = entries
            .iter()
            .rev()
            .find(|v| v.state == StepState::Running)
            .or(entries.last())
            .and_then(|v| v.current.clone());
        StepView {
            state,
            done,
            total,
            exact: entries.iter().all(|v| v.exact),
            current,
        }
    }

    /// Share of the setup done.
    pub(crate) fn fraction(&self) -> f32 {
        let planned = |key| {
            let step = self.plan.as_ref().and_then(|p| p.step(key));
            step.map_or(0, |s| s.bytes)
        };
        let steps = StepKey::ALL.map(|key| (self.step_view(key), planned(key)));
        let share = share(&steps);
        // Installing what was downloaded takes a while and reports no bytes.
        if self.stage == Stage::Running {
            share.min(0.99)
        } else {
            share
        }
    }
}

/// The share of all bytes that the steps have done, each with its planned size until it reports a larger one;
/// without any bytes, the share of the steps.
fn share(steps: &[(StepView, u64)]) -> f32 {
    let steps = steps.iter().filter(|(v, _)| v.state != StepState::Skipped);
    let (mut done, mut total) = (0f64, 0f64);
    let (mut finished, mut count) = (0f64, 0f64);
    for (v, planned) in steps {
        let size = v.total.max(*planned) as f64;
        total += size;
        count += 1.0;
        if v.state == StepState::Done {
            done += size;
            finished += 1.0;
        } else {
            done += v.done.min(v.total) as f64;
        }
    }
    if total > 0.0 {
        (done / total) as f32
    } else if count > 0.0 {
        (finished / count) as f32
    } else {
        0.0
    }
}

/// The screen was closed (focus goes back to the canvas).
pub struct SetupClosed;

/// The environments built on demand that an approval request asks to build.
fn on_demand_of(engine: &graft_core::LocalEngine, req: &ApprovalRequest) -> Vec<EnvId> {
    match &req.kind {
        ApprovalKind::SyncEnvironment { env } => engine.on_demand_envs(env),
        _ => Vec::new(),
    }
}

impl EventEmitter<SetupClosed> for SetupScreen {}

// Mount points from C0-ui (SM21); lane SET fills them.
pub(crate) fn install(_cx: &mut App) {}

pub(crate) fn menu_items(_section: crate::mounts::Section) -> Vec<MenuItem> {
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::{
        QUIET_BYTES, SetupPlan, StepState, StepView, failed_words, goes_quietly, left_to_do, share,
    };
    use graft_core::{PlanStep, StepKey};

    /// After an update 58 kB of new parts put a question over the window at the start.
    #[test]
    fn only_a_small_update_goes_without_a_question() {
        let plan = |bytes: u64, exact: bool| {
            let step = PlanStep {
                key: StepKey::Packages,
                title: "Packages".into(),
                detail: String::new(),
                bytes,
                exact,
                packages: 1,
                needed: true,
            };
            SetupPlan {
                steps: vec![step],
                download_bytes: bytes,
                ..Default::default()
            }
        };
        assert!(goes_quietly(&plan(58_000, true), true));
        assert!(!goes_quietly(&plan(58_000, true), false), "the first time");
        assert!(!goes_quietly(&plan(QUIET_BYTES + 1, true), true), "a lot");
        assert!(
            !goes_quietly(&plan(0, false), true),
            "nobody knows how much"
        );
        let full = SetupPlan {
            disk_needed: 2,
            disk_free: Some(1),
            ..plan(58_000, true)
        };
        assert!(!goes_quietly(&full, true), "no room");
        assert!(!goes_quietly(&SetupPlan::default(), true), "nothing to do");
    }

    /// "Python setup failed: Setup failed" stood there after 58 kB of new parts could not be fetched.
    #[test]
    fn a_failed_or_offline_update_is_not_called_a_setup() {
        assert_eq!(
            failed_words(true, "No internet connection"),
            "Python parts not updated: No internet connection"
        );
        assert!(failed_words(false, "Not enough disk space").starts_with("Python setup failed"));
        assert_eq!(left_to_do(false, true), "Set up Python");
        assert_eq!(left_to_do(true, false), "Update Python parts");
        assert!(left_to_do(true, true).contains("offline"));
    }

    /// The small packages are there first: that is not the whole setup while PyTorch has not reported its size.
    #[test]
    fn the_share_counts_what_is_planned() {
        let step = |state, done, total| StepView {
            state,
            done,
            total,
            exact: true,
            current: None,
        };
        let packages = (step(StepState::Running, 32_000, 32_000), 56_000_000);
        let torch = (step(StepState::Running, 0, 0), 1_900_000_000);
        let install = (step(StepState::Running, 0, 0), 0);
        assert!(share(&[packages.clone(), torch, install.clone()]) < 0.01);
        let torch = (step(StepState::Done, 0, 0), 1_900_000_000);
        assert!(share(&[packages, torch, install.clone()]) > 0.9);
        assert_eq!(share(&[install]), 0.0);
    }
}

#[cfg(test)]
mod start_tests {
    use super::{SetupScreen, Stage, StepView};
    use crate::bridge::EngineBridge;
    use gpui_kit::{AppContext as _, TestAppContext};
    use graft_core::{
        ApprovalDecision, ApprovalKind, ApprovalRequest, Config, EngineEvent, FailureKind,
        LocalEngine, PrepareFileState, PrepareState, SetupFailure, StepKey, StepState,
    };

    /// A failed setup took the run that asked for it along, and PyTorch went on "running" at 0 B behind the failure.
    #[gpui_kit::test]
    fn a_run_waits_on_when_the_setup_fails_and_goes_when_it_is_done(cx: &mut TestAppContext) {
        let dir = std::env::temp_dir().join(format!("graft-setup-run-{}", std::process::id()));
        let config = Config {
            data_dir: dir.join("data"),
            outputs_dir: dir.join("out"),
            ..Config::defaults()
        };
        cx.executor().allow_parking();
        let engine = LocalEngine::start(config, false).unwrap();
        let req = ApprovalRequest {
            id: "a1".into(),
            kind: ApprovalKind::SyncEnvironment { env: "e".into() },
            summary: "Python".into(),
            details: serde_json::Value::Null,
            origin: graft_graph::Origin::Ui,
        };
        let asked = (engine.clone(), req.clone());
        let answer =
            crate::rt::spawn(async move { asked.0.request_approval_with(asked.1, None).await });
        let waits = |engine: &LocalEngine| engine.pending_approvals().len();
        while waits(&engine) == 0 {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let bridge = cx.new(|cx| EngineBridge::new(Some(engine.clone()), None, cx));
        let screen = cx.new(|cx| SetupScreen::new(bridge, cx));
        let step = |state| StepView {
            state,
            done: 0,
            total: 2_000_000_000,
            exact: false,
            current: None,
        };
        // As `start` leaves it, without a setup that would download.
        screen.update(cx, |s, cx| {
            s.going.push(req);
            s.stage = Stage::Running;
            let steps = [
                (StepKey::Torch, StepState::Running),
                (StepKey::Packages, StepState::Failed),
            ];
            for (key, state) in steps {
                s.progress.insert((key, Some("e".into())), step(state));
            }
            assert_eq!(s.step_view(StepKey::Torch).state, StepState::Running);
            let failure = SetupFailure {
                kind: FailureKind::Other,
                title: "Setup failed".into(),
                hint: String::new(),
                detail: String::new(),
            };
            s.ended(Err(failure), &engine, cx);
            assert_eq!(s.step_view(StepKey::Torch).state, StepState::Waiting);
            assert_eq!(s.requests.len(), 1);
        });
        assert_eq!(
            waits(&engine),
            1,
            "the run is not sent into a setup that failed"
        );
        // Retry, and it works.
        screen.update(cx, |s, cx| {
            let mut requests = std::mem::take(&mut s.requests);
            s.going.append(&mut requests);
            s.stage = Stage::Running;
            s.ended(Ok(Vec::new()), &engine, cx);
        });
        let answer = answer.recv_blocking().unwrap().unwrap();
        assert!(matches!(answer, ApprovalDecision::Approved { .. }));
        assert_eq!(waits(&engine), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// "Later" was asked again at every start: the setup is offered on Start, in the status bar and by a run.
    #[gpui_kit::test]
    fn a_start_does_not_lie_over_the_window(cx: &mut TestAppContext) {
        let dir = std::env::temp_dir().join(format!("graft-setup-start-{}", std::process::id()));
        let config = Config {
            data_dir: dir.join("data"),
            outputs_dir: dir.join("out"),
            ..Config::defaults()
        };
        // The engine works on its own threads.
        cx.executor().allow_parking();
        let engine = LocalEngine::start(config, true).unwrap();
        assert!(engine.needs_env_setup());
        let bridge = cx.new(|cx| EngineBridge::new(Some(engine), None, cx));
        let screen = cx.new(|cx| SetupScreen::new(bridge, cx));
        assert!(!screen.read_with(cx, |s, _| s.is_open()));
        screen.update(cx, |s, cx| s.show(cx));
        assert!(screen.read_with(cx, |s, _| s.is_open()));
        // Its answer comes before the window goes.
        let plan = |cx: &mut TestAppContext| {
            while screen.read_with(cx, |s, _| s.plan.is_none()) {
                cx.run_until_parked();
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        };
        plan(cx);

        // "Make your first picture" and Try it bring Python along: the status bar does not ask for it meanwhile, and
        // looks again when that is over.
        screen.update(cx, |s, cx| s.close(cx));
        let asks = |cx: &mut TestAppContext| screen.read_with(cx, |s, _| s.status().is_some());
        let mut download = crate::models::demo::downloads(0).remove(0).0;
        let mut told = |state, python, cx: &mut TestAppContext| {
            download.state = state;
            let mut file = download.files[0].clone();
            file.state = python;
            download.python = Some(file);
            let preparation = Box::new(download.clone());
            let event = EngineEvent::Preparation { preparation };
            screen.update(cx, |s, cx| s.on_event(&event, cx));
        };
        assert!(asks(cx));
        told(PrepareState::Downloading, PrepareFileState::Downloading, cx);
        assert!(!asks(cx), "it is on its way");
        told(PrepareState::Downloading, PrepareFileState::Done, cx);
        assert!(!asks(cx), "not before it is known what is missing");
        plan(cx);
        assert!(asks(cx), "nothing was set up in this test");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
