//! The one place the Run widget's state is read from the app. It listens to the engine's run events and to the shell,
//! counts ([`Tally`]), and tells the widget at most every `run_pill::EVERY`, and only what is different.

use gpui_kit::*;
use graft_core::EngineEvent;
use graft_engine::{JobId, PauseReason, QueuePause, RunEvent};
use graft_graph::{GraphDoc, Revision};
use graft_tokens::canvas::run_pill as pill;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::RunWidget;
use super::count;
use super::state::{Live, Nothing, Phase, RunState, Share, clock, took};
use super::tally::{Session, Tally};
use crate::bridge::{BridgeEvent, EngineBridge};
use crate::canvas::{BlockAction, CanvasView, Here, RunBlock};
use crate::runs::{Part, Progress, RunBoard, time_left_words};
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
    /// Each workflow as it was when its runs ended, and its number of runs: the message goes when either is changed.
    ended: HashMap<u64, (Arc<GraphDoc>, u32)>,
    /// The refused Run last seen, and the workflow it was about.
    block: Option<((u64, Revision), Arc<GraphDoc>)>,
    last: Option<u32>,
    /// What the engine says of each workflow before it is run, and the look that is on its way.
    checks: HashMap<u64, Check>,
    checking: Option<(u64, Arc<GraphDoc>, Task<()>)>,
    #[cfg(test)]
    pub told: usize,
    _watch: Vec<Subscription>,
}

/// How long nothing is edited before the workflow is checked.
const QUIET: Duration = Duration::from_millis(300);

/// Whether a workflow can run, and whether its runs would differ (`LocalEngine::check_run`).
struct Check {
    work: Arc<GraphDoc>,
    block: Option<RunBlock>,
    varies: Option<bool>,
    room: Option<u64>,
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
        "load" | "place" => Some("loading".into()),
        "start" => Some("Starting Python".into()),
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
            // An edit is looked at, and held runs come and go.
            cx.observe(&canvas, |this, _, cx| this.touch(cx)),
            cx.observe(&bridge, |this, _, cx| this.touch(cx)),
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
            checks: HashMap::new(),
            checking: None,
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
                self.checks.clear();
                self.checking = None;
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

    pub fn uid(&self, cx: &App) -> u64 {
        self.canvas.read(cx).active_uid()
    }

    /// Stop was pressed: the workflow on screen, its jobs to cancel, and whether they are kept for Resume. One run that
    /// goes, and Run until stopped, just end.
    pub fn stop(&mut self, all: bool, cx: &mut Context<Self>) -> (u64, Vec<JobId>, bool) {
        let uid = self.uid(cx);
        let jobs = self.tally.left(uid, all);
        self.stopping(uid, &jobs, cx);
        let until = self.tally.session(uid).is_some_and(|s| s.until);
        (uid, jobs, all && !until)
    }

    /// The runs added a moment ago, to take back.
    pub fn take_added(&mut self, cx: &App) -> Vec<JobId> {
        self.tally.take_added(self.uid(cx))
    }

    /// The failed runs the message on screen is about.
    pub fn failed(&self, cx: &App) -> Vec<JobId> {
        let (Some(shell), Some(session)) = (self.shell.upgrade(), self.tally.session(self.uid(cx)))
        else {
            return Vec::new();
        };
        let queue = shell.read(cx).panels.queue().read(cx);
        queue.failed_among(&session.parts)
    }

    /// The run whose fault the queue is paused for.
    pub fn fault(&self, cx: &App) -> Option<JobId> {
        let pause = self.bridge.read(cx).queue_pause()?;
        Some(crate::repair::of(pause)?.job.clone())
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
            Phase::Stopping { .. } | Phase::Paused { added: Some(_), .. } => true,
            _ => false,
        };
        self.look(&phase, cx);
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
        if let Some((home, runs)) = shell.read(cx).returning
            && home.is_none_or(|home| home == uid)
        {
            return Phase::Waiting {
                runs,
                setup: shell.read(cx).setup.read(cx).status().is_some(),
            };
        }
        let on_their_way = self.canvas.read(cx).runs_on_their_way(uid);
        let engine = self.bridge.read(cx).engine().cloned();
        if on_their_way > 0 && engine.is_some_and(|e| e.has_waiting_runs()) {
            return Phase::Waiting {
                runs: on_their_way,
                setup: shell.read(cx).setup.read(cx).status().is_some(),
            };
        }
        if let Some(blocked) = self.refused(shell, uid, &work, cx) {
            return blocked;
        }
        if let Some(runs) = self.bridge.read(cx).letting_go(uid) {
            return Phase::LetGo { runs };
        }
        if let Some(held) = self.held(shell, uid, cx) {
            return held;
        }
        let paused = self.bridge.read(cx).queue_pause().cloned();
        let ended = self.ended(uid, &work, cx);
        if let Some(failed @ Phase::Failed { .. }) = ended {
            return failed;
        }
        if let Some(pause) = paused {
            return paused_phase(&pause, (1, 0, 0), None, Share::Unknown);
        }
        if let Some(blocked) = self.unable(uid, &work, cx) {
            return blocked;
        }
        ended
            .or_else(|| self.before(uid, &work, shell, cx))
            .unwrap_or(Phase::Ready)
    }

    /// The runs of this workflow that wait for Resume.
    fn held(&self, shell: &Entity<Shell>, uid: u64, cx: &App) -> Option<Phase> {
        let held = self.bridge.read(cx).held(shell.read(cx).of_tab(uid, cx));
        let first = held.first()?;
        let left = held.len() as u32;
        // Of all runs of their batches; one of no batch is one.
        let mut batches: Vec<(u64, u32)> = Vec::new();
        let mut total = 0;
        for run in &held {
            match run.batch.and_then(|b| Some((b.id, b.total?))) {
                Some(batch) if batches.contains(&batch) => {}
                Some(batch) => {
                    total += batch.1;
                    batches.push(batch);
                }
                None => total += 1,
            }
        }
        let at = first.batch.map_or(1, |b| b.index);
        let parts: Vec<Part> = batches.iter().map(|b| Part::Batch(b.0)).collect();
        let runs = self.bridge.read(cx).board().together(&parts);
        let total = total.max(at);
        Some(Phase::Stopped {
            at,
            left,
            held: true,
            failed: runs.tally.failed,
            share: Share::of((at - 1) as f32 / total as f32, pill::LENGTH),
        })
    }

    /// How the last runs ended, until that was read, or the workflow or its number of runs is changed: then what is
    /// known of the next runs has its place.
    fn ended(&mut self, uid: u64, work: &Arc<GraphDoc>, cx: &mut Context<Self>) -> Option<Phase> {
        let varies = self.varies(uid, cx);
        let session = self.tally.session(uid).filter(|s| !s.closed)?;
        let runs = self.bridge.read(cx).board().together(&session.parts);
        let canvas = self.canvas.read(cx);
        let (seed, count) = (canvas.can_vary(), canvas.run_count());
        let ended = ended_phase(session, &runs, seed, varies);
        // Failures stay until they were looked at.
        let was = self.ended.entry(uid);
        let (was, asked) = was.or_insert_with(|| (work.clone(), count));
        if !(same_work(was, work) && *asked == count) && !matches!(ended, Phase::Failed { .. }) {
            self.close(cx);
            return None;
        }
        Some(ended)
    }

    /// Asks the engine about the workflow on screen a moment after it was edited, while none of its runs goes.
    fn look(&mut self, phase: &Phase, cx: &mut Context<Self>) {
        let Some(engine) = self.bridge.read(cx).engine().cloned() else {
            return;
        };
        let canvas = self.canvas.read(cx);
        let (uid, work) = (canvas.active_uid(), canvas.work());
        // Run until stopped has to know whether it goes on for nothing.
        let until = self.tally.session(uid).is_some_and(|s| s.until);
        let goes = matches!(phase, Phase::Live(_) | Phase::Stopping { .. });
        if goes && !(until && !self.checks.contains_key(&uid)) {
            return;
        }
        if let Some(check) = self.checks.get_mut(&uid)
            && same_work(&mut check.work, &work)
        {
            return;
        }
        if let Some((of, was, _)) = &mut self.checking
            && *of == uid
            && same_work(was, &work)
        {
            return;
        }
        // An empty workflow is no error; Run says what it needs.
        if !canvas.runs_anything() {
            self.checking = None;
            self.checks.remove(&uid);
            return;
        }
        let asked = work.clone();
        let engine = Arc::downgrade(&engine);
        let task = cx.spawn(async move |this, cx| {
            cx.background_executor().timer(QUIET).await;
            let Some(engine) = engine.upgrade() else {
                return;
            };
            let Ok(source) = this.read_with(cx, |this, cx| {
                let canvas = this.canvas.read(cx);
                (canvas.active_uid() == uid)
                    .then(|| (canvas.validate_source(), canvas.validation()))
            }) else {
                return;
            };
            let answer = match source {
                Some((source, own)) => {
                    let ask = async move {
                        let check = engine.check_run(&source).await.ok()?;
                        Some((check, Here::of(own())))
                    };
                    crate::rt::spawn(ask).recv().await.ok().flatten()
                }
                None => None,
            };
            this.update(cx, |this, cx| {
                this.checking = None;
                let canvas = this.canvas.read(cx);
                // The tab changed, or the engine could not tell: the next look asks anew.
                if let Some((check, own)) = answer
                    && canvas.active_uid() == uid
                {
                    let block = canvas.block_of(&check.diagnostics, &own).map(|b| b.0);
                    let known = Check {
                        work: asked,
                        block,
                        varies: check.varies,
                        room: check.room,
                    };
                    this.checks.retain(|uid, _| canvas.tab_of(*uid).is_some());
                    this.checks.insert(uid, known);
                }
                this.touch(cx);
            })
            .ok();
        });
        self.checking = Some((uid, work, task));
    }

    fn check(&mut self, uid: u64, work: &Arc<GraphDoc>) -> Option<&Check> {
        let check = self.checks.get_mut(&uid)?;
        same_work(&mut check.work, work).then_some(&*check)
    }

    /// The workflow cannot run, as the engine said without being asked to run it.
    fn unable(&mut self, uid: u64, work: &Arc<GraphDoc>, cx: &App) -> Option<Phase> {
        let block = self.check(uid, work)?.block.clone()?;
        Some(self.block_phase(&block, cx))
    }

    /// What keeps the workflow on screen from running.
    pub fn blocker(&mut self, cx: &App) -> Option<RunBlock> {
        let canvas = self.canvas.read(cx);
        let (uid, work) = (canvas.active_uid(), canvas.work());
        self.check(uid, &work)?.block.clone()
    }

    /// Whether another run of this workflow makes something new, as far as the engine can tell.
    pub fn varies(&mut self, uid: u64, cx: &App) -> Option<bool> {
        let canvas = self.canvas.read(cx);
        let work = canvas.work();
        let here = canvas.active_uid() == uid;
        here.then(|| self.check(uid, &work)?.varies)?
    }

    /// Run until stopped ended after a run because the next would make nothing new.
    pub fn repeated(&mut self, uid: u64) {
        if let Some(session) = self.tally.session_mut(uid) {
            session.repeats = true;
        }
    }

    /// What is known about several runs before they are asked for.
    fn before(
        &mut self,
        uid: u64,
        work: &Arc<GraphDoc>,
        shell: &Entity<Shell>,
        cx: &App,
    ) -> Option<Phase> {
        let canvas = self.canvas.clone();
        let runs = canvas.read(cx).run_count();
        if runs < 2 {
            return None;
        }
        let (varies, room) = {
            let check = self.check(uid, work)?;
            (check.varies, check.room)
        };
        if varies == Some(false) {
            let seed = canvas.read(cx).can_vary();
            return Some(Phase::Same { runs, seed });
        }
        let usual = canvas.read(cx).work_id(uid);
        let usual = usual.and_then(|w| shell.read(cx).panels.queue().read(cx).usual(w));
        let about = usual.map(|(ms, _)| {
            let all = Duration::from_millis(ms.saturating_mul(runs.into()));
            SharedString::from(super::state::about(all))
        });
        let fit = usual.zip(room).and_then(|((_, bytes), room)| {
            let fit = room.checked_div(bytes)?;
            (fit < runs.into()).then_some(rough(fit as u32))
        });
        if varies.is_none() && about.is_none() && fit.is_none() {
            return None;
        }
        Some(Phase::Before {
            runs,
            seeds: varies == Some(true),
            about,
            room: fit,
        })
    }

    /// The last Run was refused and nothing was edited since. How many runs were asked for is no edit.
    fn refused(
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
        let block = block.clone();
        Some(self.block_phase(&block, cx))
    }

    fn block_phase(&self, block: &RunBlock, cx: &App) -> Phase {
        let line = block
            .details
            .first()
            .map_or(block.text.as_ref(), String::as_str);
        // The line of the node the message is about; the status bar's text has its count at the end.
        let said = block.text.split(" (+").next().unwrap_or(line);
        let (node, what) = said.split_once(": ").unwrap_or(("", said));
        let others = block.details.len().saturating_sub(1);
        let (title, others) = match &block.action {
            Some(BlockAction::Model { .. }) => {
                let bridge = self.bridge.read(cx);
                let missing = crate::models::status(bridge, cx).missing;
                if let Some(p) = crate::models::coming(bridge, cx) {
                    return coming_phase(missing, &p);
                }
                missing_models(missing)
            }
            Some(BlockAction::Install) => ("A plugin is missing".to_owned(), others),
            Some(BlockAction::Repair) => (crate::repair::PARTS_MISSING.to_owned(), 0),
            None => (what.to_owned(), others),
        };
        let more = match others {
            0 => String::new(),
            n => format!(" and {n} more"),
        };
        let repair = matches!(block.action, Some(BlockAction::Repair));
        // One message at a time: the one with Repair and Show Details is on screen.
        if repair && crate::snack::says(crate::repair::PARTS_MISSING, cx) {
            return Phase::Ready;
        }
        let place = match (node.is_empty(), &block.action) {
            _ if repair => String::new(),
            (true, Some(_)) => format!("{what}{more}"),
            _ => format!("{node}{more}"),
        };
        // Of the workflow as a whole there is no node to go to: "Nothing to run", and under it what to do.
        let whole = block.path.is_empty() && block.action.is_none();
        let (title, place) = match whole && !node.is_empty() {
            true => (node.to_owned(), format!("{what}{more}")),
            false => (title, place),
        };
        Phase::Blocked {
            title: title.into(),
            place: place.trim_start().to_owned().into(),
            show: !whole,
            repair,
            coming: false,
        }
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
        let added = (session.added.as_ref())
            .filter(|a| now.saturating_duration_since(a.since) < pill::CHOICE)
            .map(|a| a.size);
        // The queue starts nothing now.
        if let Some(pause) = bridge.queue_pause().filter(|_| session.going() == 0) {
            let left = total.map_or(1, |t| t.saturating_sub(done).max(1));
            return paused_phase(pause, (at, left, runs.tally.failed), added, share);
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
            left: time_left_words(total == Some(1), runs.left_ms, running.as_ref()).map(Into::into),
            share,
            added,
            pausing: bridge.queue_pause().is_some(),
            others: board.live().saturating_sub(session.size()) as u32,
            behind: session.going() == 0 && done == 0 && board.running().is_some(),
            last: session.until && !until,
        })
    }
}

#[cfg(test)]
#[core::prelude::v1::test]
fn only_models_count_as_missing_models() {
    // Whatever else the run was refused for, "4 models are missing" has three more.
    assert_eq!(missing_models(4), ("4 models are missing".to_owned(), 3));
    assert_eq!(missing_models(1), ("A model is missing".to_owned(), 0));
}

/// "4 models are missing", and how many there are beside the one that is named: models alone, whatever else is wrong.
fn missing_models(missing: usize) -> (String, usize) {
    match missing {
        0 | 1 => ("A model is missing".to_owned(), 0),
        n => (format!("{n} models are missing"), n - 1),
    }
}

/// The models it misses are on their way: that is no fault.
fn coming_phase(missing: usize, p: &graft_core::Preparation) -> Phase {
    let far = crate::models::words::percent(p.done_bytes, p.total_bytes).min(99);
    let left = p.seconds_left.map(crate::models::words::time_left);
    let title = match missing {
        0 | 1 => "Getting a model".to_owned(),
        n => format!("Getting {n} models"),
    };
    Phase::Blocked {
        title: title.into(),
        place: match left {
            Some(left) => format!("{far}%, {left}"),
            None => format!("{far}%"),
        }
        .into(),
        show: true,
        repair: false,
        coming: true,
    }
}

/// The number of the run that goes, else of the next one.
fn number(board: &RunBoard, session: &Session, runs: &Progress) -> u32 {
    let now = session.now();
    now.and_then(|job| board.number(&session.parts, job))
        .unwrap_or(runs.tally.done() + 1)
}

/// So many runs, said no finer than an estimate is good for.
fn rough(runs: u32) -> u32 {
    match runs {
        0..20 => runs,
        20..200 => runs / 10 * 10,
        _ => runs / 50 * 50,
    }
}

fn paused_phase(
    pause: &QueuePause,
    (at, left, failed): (u32, u32, u32),
    added: Option<u32>,
    share: Share,
) -> Phase {
    let disk = pause.reason == PauseReason::DiskSpace;
    Phase::Paused {
        at,
        left,
        added,
        failed,
        agent: pause.reason == PauseReason::Agent,
        fault: crate::repair::of(pause).map(|f| f.worker.is_some()),
        disk: disk.then(|| graft_types::fs_util::size_label(pause.free).into()),
        share,
    }
}

/// `seed`: the workflow has a seed that could vary; `varies`: whether another run of it would make something new.
fn ended_phase(session: &Session, runs: &Progress, seed: bool, varies: Option<bool>) -> Phase {
    let known = runs.worked == 0 || (runs.computed == 0 && varies == Some(false));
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
            failed: 0,
            share: Share::of(tally.ok as f32 / total as f32, pill::LENGTH),
        };
    }
    Phase::Finished {
        runs: tally.ok,
        took: took(Duration::from_millis(runs.elapsed_ms.unwrap_or(0))).into(),
        nothing: match (session.repeats, known) {
            (true, _) => Some(Nothing::Repeats { seed }),
            (false, true) => Some(Nothing::Known { seed }),
            _ => None,
        },
    }
}
