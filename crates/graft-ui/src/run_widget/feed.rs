//! The one place the Run widget's state is read from the app. It listens to the engine's run events and to the shell,
//! counts ([`Tally`]), and tells the widget at most every `run_pill::EVERY`, and only what is different.

use gpui_kit::*;
use graft_core::EngineEvent;
use graft_engine::{JobId, RunEvent};
use graft_graph::{GraphDoc, Revision};
use graft_tokens::canvas::run_pill as pill;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::RunWidget;
use super::count;
use super::state::{Live, Phase, RunState, Share, clock, left, took};
use super::tally::{Session, Tally};
use crate::bridge::{BridgeEvent, EngineBridge};
use crate::canvas::{BlockAction, CanvasView};
use crate::runs::{Progress, RunBoard};
use crate::shell::Shell;
use crate::theme;

pub(crate) struct RunFeed {
    shell: WeakEntity<Shell>,
    canvas: Entity<CanvasView>,
    bridge: Entity<EngineBridge>,
    widget: WeakEntity<RunWidget>,
    tally: Tally,
    /// The widget was told a moment ago: what comes now waits for the timer.
    resting: bool,
    dirty: bool,
    /// Moves the times shown, while there are any.
    ticking: Option<Task<()>>,
    /// The node named last, for the moment between two nodes, and how far the run that goes has come.
    node: Option<(JobId, SharedString)>,
    far: Option<(JobId, f32)>,
    /// Each workflow as it was when its runs ended: the message goes with the next edit.
    ended: HashMap<u64, Arc<GraphDoc>>,
    /// The refused Run last seen, and the workflow it was about.
    block: Option<((u64, Revision), Arc<GraphDoc>)>,
    last: Option<u32>,
    #[cfg(test)]
    pub told: usize,
    _watch: Vec<Subscription>,
}

/// The same work: the counter, the view and other layout do not count as an edit. `was` becomes `now` then, so
/// comparing them again costs nothing.
fn same_work(was: &mut Arc<GraphDoc>, now: &Arc<GraphDoc>) -> bool {
    if Arc::ptr_eq(was, now) {
        return true;
    }
    let same = was.nodes == now.nodes && was.subgraphs == now.subgraphs && was.banks == now.banks;
    if same {
        *was = now.clone();
    }
    same
}

/// What a node does, in the widget's words: "step 12 of 30", "decode 3 of 8", "loading"; none when its name says it.
fn doing(step: u32, total: u32, activity: &str) -> Option<SharedString> {
    let activity = activity.replace('_', " ");
    let plain = matches!(
        activity.as_str(),
        "" | "sample" | "sampling" | "generate" | "generating" | "step"
    );
    if total > 1 {
        let what = if plain { "step" } else { activity.as_str() };
        return Some(format!("{what} {step} of {total}").into());
    }
    match activity.as_str() {
        _ if plain => None,
        "load" => Some("loading".into()),
        _ => Some(activity.into()),
    }
}

impl RunFeed {
    pub fn new(
        shell: &Entity<Shell>,
        canvas: Entity<CanvasView>,
        bridge: Entity<EngineBridge>,
        widget: WeakEntity<RunWidget>,
        cx: &mut Context<Self>,
    ) -> Self {
        let watch = vec![
            cx.subscribe(&bridge, |this, _, e: &BridgeEvent, cx| {
                this.engine_said(&e.0, cx)
            }),
            // The count, the tab on screen, a refused Run and Run Until Cancelled are the shell's.
            cx.observe(shell, |this, _, cx| this.touch(cx)),
        ];
        let mut feed = Self {
            shell: shell.downgrade(),
            canvas,
            bridge,
            widget,
            tally: Tally::default(),
            resting: false,
            dirty: false,
            ticking: None,
            node: None,
            far: None,
            ended: HashMap::new(),
            block: None,
            last: None,
            #[cfg(test)]
            told: 0,
            _watch: watch,
        };
        feed.touch(cx);
        feed
    }

    fn engine_said(&mut self, event: &EngineEvent, cx: &mut Context<Self>) {
        match event {
            EngineEvent::Run { run } => {
                if matches!(run, RunEvent::Log { .. } | RunEvent::WorkerState { .. }) {
                    return;
                }
                let until = self.shell.upgrade().and_then(|s| {
                    let until = s.read(cx).until.as_ref()?;
                    Some((until.uid(), until.batch()))
                });
                let canvas = self.canvas.read(cx);
                let board = self.bridge.read(cx).board();
                let tag = match run {
                    RunEvent::JobQueued { job, .. } => board.job(job).and_then(|j| j.batch),
                    _ => None,
                };
                // The canvas heard this event first: it knows whose job it is.
                self.tally.apply(
                    run,
                    |job| canvas.tab_of_run(job),
                    until,
                    tag.map(|t| t.id),
                    Instant::now(),
                );
            }
            // What was missing may be there now: Run asks the engine again.
            EngineEvent::ModelsChanged | EngineEvent::PluginsChanged => {
                if let Some(shell) = self.shell.upgrade() {
                    shell.update(cx, |s, cx| {
                        if s.blocked.take().is_some() {
                            cx.notify();
                        }
                    });
                }
            }
            _ => {}
        }
        self.touch(cx);
    }

    /// Something may be different: the widget hears of it now, or when it has rested.
    fn touch(&mut self, cx: &mut Context<Self>) {
        self.dirty = true;
        if self.resting {
            return;
        }
        self.resting = true;
        // Not in the middle of somebody else's update: it reads the shell.
        Self::tell_soon(cx);
        cx.spawn(async move |this, cx| {
            cx.background_executor().timer(pill::EVERY).await;
            this.update(cx, |this, cx| {
                this.resting = false;
                if this.dirty {
                    this.touch(cx);
                }
            })
            .ok();
        })
        .detach();
    }

    fn tell_soon(cx: &mut Context<Self>) {
        let me = cx.weak_entity();
        cx.defer(move |cx| {
            me.update(cx, |this, cx| this.tell(cx)).ok();
        });
    }

    /// The person pressed something: the widget shows it at once.
    pub fn tell_now(&mut self, cx: &mut Context<Self>) {
        self.dirty = true;
        Self::tell_soon(cx);
    }

    fn tell(&mut self, cx: &mut Context<Self>) {
        if !std::mem::take(&mut self.dirty) {
            return;
        }
        let state = self.state(cx);
        let widget = self.widget.clone();
        let told = widget
            .update(cx, |w, cx| w.set_state(state, cx))
            .unwrap_or(false);
        #[cfg(test)]
        {
            self.told += usize::from(told);
        }
        let _ = told;
    }

    /// Stop was pressed: the workflow on screen and its jobs to cancel.
    pub fn stop(&mut self, all: bool, cx: &mut Context<Self>) -> (u64, Vec<JobId>) {
        let uid = self.canvas.read(cx).active_uid();
        let jobs = self.tally.left(uid, all);
        self.stopping(uid, &jobs, cx);
        (uid, jobs)
    }

    fn stopping(&mut self, uid: u64, jobs: &[JobId], cx: &App) {
        let Some(session) = self.tally.session(uid) else {
            return;
        };
        let board = self.bridge.read(cx).board();
        let at = number(board, session, &board.together(&session.parts));
        self.tally.stop(uid, jobs, at, Instant::now());
    }

    /// Cancelled runs were queued again, each under a new id.
    pub fn came_back(&mut self, jobs: impl IntoIterator<Item = (JobId, JobId)>) {
        self.tally.came_back(jobs);
    }

    /// Run Until Stopped ends after the run that goes, or that is on its way.
    pub fn after_this(&mut self, cx: &mut Context<Self>) {
        let canvas = self.canvas.read(cx);
        let uid = canvas.active_uid();
        let comes = canvas.has_runs(uid);
        if let Some(session) = self.tally.session_mut(uid) {
            session.last_comes = comes && !session.live();
        }
    }

    /// The message about the last runs was read.
    pub fn close(&mut self, cx: &mut Context<Self>) {
        let uid = self.canvas.read(cx).active_uid();
        if let Some(session) = self.tally.session_mut(uid) {
            session.closed = true;
        }
    }

    /// This number of runs was used: the list of counts offers it again.
    pub fn used(&mut self, runs: u32) {
        if count::places(None)[..5].iter().all(|n| *n != runs) {
            self.last = Some(runs);
        }
    }

    /// How the runs of the workflow on screen stand now.
    pub fn state(&mut self, cx: &mut Context<Self>) -> RunState {
        let Some(shell) = self.shell.upgrade() else {
            return RunState::default();
        };
        let phase = self.phase(&shell, cx);
        let moves = match &phase {
            Phase::Live(live) => live.so_far.is_some(),
            Phase::Stopping { .. } => true,
            _ => false,
        };
        if !moves {
            self.ticking = None;
        } else if self.ticking.is_none() {
            self.ticking = Some(cx.spawn(async move |this, cx| {
                loop {
                    cx.background_executor().timer(pill::TICK).await;
                    if this.update(cx, |this, cx| this.touch(cx)).is_err() {
                        break;
                    }
                }
            }));
        }
        RunState {
            count: self.canvas.read(cx).run_count(),
            last: self.last,
            phase,
        }
    }

    fn phase(&mut self, shell: &Entity<Shell>, cx: &mut Context<Self>) -> Phase {
        let now = Instant::now();
        let (uid, work) = {
            let canvas = self.canvas.read(cx);
            (canvas.active_uid(), canvas.work())
        };
        let bridge = self.bridge.read(cx);
        let gone = bridge.events_seen() > 0;
        if !bridge.is_connected() && (gone || bridge.engine().is_none()) {
            return Phase::NoEngine { stopped: gone };
        }
        let comes = self.canvas.read(cx).has_runs(uid);
        if !comes && let Some(session) = self.tally.session_mut(uid) {
            session.last_comes = false;
        }
        let session = self.tally.session(uid);
        // Until it is stopped it goes on, also in the moment between two runs.
        let goes_on = (shell.read(cx).until.as_ref()).is_some_and(|u| u.uid() == uid);
        if let Some(session) =
            session.filter(|s| s.live() || (s.until && (goes_on || s.last_comes && comes)))
        {
            self.ended.remove(&uid);
            // Cancelled in the Queue or by the menu: the same as Stop here.
            let board = self.bridge.read(cx).board();
            if session.stop.is_none() && board.together(&session.parts).stopping {
                let jobs = self.tally.left(uid, true);
                self.stopping(uid, &jobs, cx);
            }
            let Some(session) = self.tally.session(uid).cloned() else {
                return Phase::Ready;
            };
            return self.going(uid, &session, now, shell, cx);
        }
        let on_their_way = self.canvas.read(cx).runs_on_their_way(uid);
        let engine = self.bridge.read(cx).engine().cloned();
        if on_their_way > 0 && engine.is_some_and(|e| e.has_waiting_runs()) {
            return Phase::Waiting {
                runs: on_their_way,
                setup: shell.read(cx).setup.read(cx).status().is_some(),
            };
        }
        if let Some(blocked) = self.blocked(shell, uid, &work, cx) {
            return blocked;
        }
        let Some(session) = self.tally.session(uid).filter(|s| !s.closed) else {
            return Phase::Ready;
        };
        let runs = self.bridge.read(cx).board().together(&session.parts);
        let ended = ended_phase(session, &runs);
        // Failures stay until they were looked at; the rest goes with the next edit.
        let was = self.ended.entry(uid).or_insert_with(|| work.clone());
        if !same_work(was, &work) && !matches!(ended, Phase::Failed { .. }) {
            self.close(cx);
            return Phase::Ready;
        }
        ended
    }

    /// The last Run was refused and nothing was edited since. How many runs were asked for is no edit.
    fn blocked(
        &mut self,
        shell: &Entity<Shell>,
        uid: u64,
        work: &Arc<GraphDoc>,
        cx: &App,
    ) -> Option<Phase> {
        let shell = shell.read(cx);
        let block = shell.blocked.as_ref().filter(|b| b.stamp.0 == uid)?;
        match &mut self.block {
            Some((stamp, was)) if *stamp == block.stamp => {
                if !same_work(was, work) {
                    return None;
                }
            }
            new => *new = Some((block.stamp, work.clone())),
        }
        let more = match block.details.len() {
            0 | 1 => String::new(),
            n => format!(" and {} more", n - 1),
        };
        let line = block
            .details
            .first()
            .map_or(block.text.as_ref(), String::as_str);
        // The line of the node the message is about; the status bar's text has its count at the end.
        let said = block.text.split(" (+").next().unwrap_or(line);
        let (node, what) = said.split_once(": ").unwrap_or(("", said));
        let title = match &block.action {
            Some(BlockAction::Model { .. }) => {
                let missing = crate::models::status(self.bridge.read(cx), cx).missing;
                match missing {
                    0 | 1 => "A model is missing".to_owned(),
                    n => format!("{n} models are missing"),
                }
            }
            Some(BlockAction::Install) => "A plugin is missing".to_owned(),
            None => what.to_owned(),
        };
        let place = match (node.is_empty(), &block.action) {
            (true, Some(_)) => format!("{what}{more}"),
            _ => format!("{node}{more}"),
        };
        Some(Phase::Blocked {
            title: title.into(),
            place: place.trim_start().to_owned().into(),
        })
    }

    fn going(
        &mut self,
        uid: u64,
        session: &Session,
        now: Instant,
        shell: &Entity<Shell>,
        cx: &App,
    ) -> Phase {
        let pixels = pill::LENGTH * theme::ui_scale();
        let until = shell
            .read(cx)
            .until
            .as_ref()
            .is_some_and(|u| u.uid() == uid);
        let bridge = self.bridge.read(cx);
        let board = bridge.board();
        let runs = board.together(&session.parts);
        let done = runs.tally.done();
        let total = runs.total.filter(|_| !session.until);
        let at = number(board, session, &runs);
        let job = session.now().cloned();
        let running = job.as_ref().and_then(|j| board.job(j)?.running());
        let mut words = None;
        let mut step = None;
        if let (Some(job), Some(running)) = (&job, &running) {
            let title = self.canvas.read(cx).job_node_title(job, &running.node);
            self.node = Some((
                job.clone(),
                title.unwrap_or_else(|| running.node.clone().into()),
            ));
            words = doing(running.step, running.total, &running.activity);
            step = (running.total > 1).then(|| running.step as f32 / running.total as f32);
        }
        // Within one run of a batch the bar never goes back, although its nodes count their steps one after another.
        if let (Some(job), Some(step)) = (&job, step) {
            let before = self
                .far
                .take()
                .filter(|(j, _)| j == job)
                .map_or(0.0, |f| f.1);
            self.far = Some((job.clone(), step.max(before)));
        }
        let far = (self.far.as_ref()).filter(|(j, _)| job.as_ref() == Some(j));
        let far = far.map(|f| f.1);
        let share = match total {
            Some(total) if total > 1 && (done > 0 || far.is_some()) => {
                Share::of((done as f32 + far.unwrap_or(0.0)) / total as f32, pixels)
            }
            Some(total) if total > 1 => Share::Unknown,
            _ => step.map_or(Share::Unknown, |s| Share::of(s, pixels)),
        };
        if let Some(stop) = &session.stop {
            // Of several runs that stop, the one that goes now, as in the Queue.
            let going = session.now().is_some_and(|j| stop.jobs.contains(j));
            return Phase::Stopping {
                run: (total != Some(1)).then_some(if going { at } else { stop.at }),
                since: clock(now.saturating_duration_since(stop.since)).into(),
                share,
            };
        }
        // The queue starts nothing while the disk is short of room.
        if let Some(pause) = bridge.queue_pause().filter(|_| session.going() == 0) {
            return Phase::Paused {
                at,
                left: total.map_or(1, |t| t.saturating_sub(done).max(1)),
                disk: Some(graft_types::fs_util::size_label(pause.free).into()),
                share,
            };
        }
        let long = total != Some(1);
        Phase::Live(Live {
            done,
            now: job.is_some().then_some(at),
            total,
            failed: runs.tally.failed,
            node: (self.node.as_ref())
                .filter(|(j, _)| job.as_ref() == Some(j))
                .map(|(_, n)| n.clone()),
            doing: words,
            so_far: runs.elapsed_ms.map(|ms| {
                let time = clock(Duration::from_millis(ms));
                // "0:14" reads as a clock; "39 min" needs its words.
                match long && !time.contains(':') {
                    true => format!("{time} so far").into(),
                    false => time.into(),
                }
            }),
            left: runs.left_ms.map(|ms| left(ms).into()),
            share,
            added: (session.added)
                .filter(|(_, at)| now.saturating_duration_since(*at) < pill::CHOICE)
                .map(|(n, _)| n),
            behind: session.going() == 0 && done == 0 && board.running().is_some(),
            last: session.until && !until,
        })
    }
}

/// The number of the run that goes, else of the next one.
fn number(board: &RunBoard, session: &Session, runs: &Progress) -> u32 {
    let now = session.now();
    now.and_then(|job| board.number(&session.parts, job))
        .unwrap_or(runs.tally.done() + 1)
}

fn ended_phase(session: &Session, runs: &Progress) -> Phase {
    let tally = runs.tally;
    if tally.failed > 0 {
        let why = session.error.as_deref().and_then(|e| e.lines().next());
        return Phase::Failed {
            failed: tally.failed,
            done: tally.ok,
            cancelled: tally.cancelled,
            why: why.map(|w| w.to_owned().into()),
        };
    }
    if session.cut > 0 {
        let left = session.cut;
        let total = (tally.ok + left).max(1);
        return Phase::Stopped {
            at: tally.done().saturating_sub(left) + 1,
            left,
            held: false,
            share: Share::of(tally.ok as f32 / total as f32, pill::LENGTH),
        };
    }
    Phase::Finished {
        runs: tally.ok,
        took: took(Duration::from_millis(runs.elapsed_ms.unwrap_or(0))).into(),
    }
}
