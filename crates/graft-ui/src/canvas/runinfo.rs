//! What the canvas remembers of runs, per node: the last state and step progress, the node the
//! engine is executing right now, the latest preview image, a failure with its one-click fix, how
//! often the node ran or came from the cache, and its timings. The node cards (activity look), the
//! hover card and the edge indicator read it; the engine events feed it.

use gpui_kit::{RenderImage, SharedString};
use image::{Frame, RgbaImage};
use graft_engine::{JobId, NodeRunState, OutputRecord, RunEvent};
use graft_tokens::activity::ActivityPhase;
use std::sync::atomic::{AtomicU64, Ordering};
use std::{collections::HashMap, path::PathBuf, rc::Rc, sync::Arc};

/// Preview images kept in a run log, and images the canvas dropped from the GPU atlas (`Window::drop_image`), over
/// the life of the process: their difference is what the atlas holds for previews (`--probe` prints it).
static CREATED: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);

/// Counts one preview image dropped from the atlas.
pub fn count_dropped() {
    DROPPED.fetch_add(1, Ordering::Relaxed);
}

/// `(created, dropped)` preview images so far.
#[cfg(feature = "dev")]
pub fn atlas_counts() -> (u64, u64) {
    (CREATED.load(Ordering::Relaxed), DROPPED.load(Ordering::Relaxed))
}

#[derive(Clone, Debug, Default)]
pub struct NodeRun {
    pub state: Option<NodeRunState>,
    /// What the run held it for ("It saves files"): it was skipped on purpose.
    pub held: Option<SharedString>,
    /// Times the node executed (a finished run) and times it was served from the cache.
    pub runs: u32,
    pub cache_hits: u32,
    pub last_ms: Option<u64>,
    pub total_ms: u64,
    /// Run info beyond the state that the engine reported for the node (Free VRAM: what it freed and what is left).
    pub info: Option<serde_json::Value>,
    /// The seed the node's last run used (its run manifest's `seeds`): a random seed field shows it.
    pub seed: Option<u64>,
}

/// A preview the engine sent for a node (an RGB frame, at most 512 px on a side).
#[derive(Clone)]
pub struct Preview {
    pub image: Arc<RenderImage>,
    pub width: u32,
    pub height: u32,
    pub step: u32,
}

impl std::fmt::Debug for Preview {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Preview({}x{} step {})", self.width, self.height, self.step)
    }
}

/// The files an output node produced in the latest job that reported any for it. They stay after the
/// run (the node keeps showing them) and are replaced by the next job's.
#[derive(Clone, Debug)]
pub struct NodeFiles {
    pub job: JobId,
    pub records: Vec<OutputRecord>,
}

/// What a node streamed while it ran (`ctx.stream`), kept until the next run.
#[derive(Debug)]
pub struct Live {
    pub job: JobId,
    /// Counts what came: a view has the latest when its number is the same.
    pub pieces: usize,
    /// The newest picture, and how many there were.
    pub picture: Option<Preview>,
    pub pictures: u32,
    /// The text of each output port, in the order they started.
    pub texts: Vec<(String, String)>,
    pub sound: Option<AudioStream>,
}

/// A streamed sound: interleaved samples, `channels` wide at `rate`.
#[derive(Clone, Debug)]
pub struct AudioStream {
    pub rate: u32,
    pub channels: u16,
    pub samples: Vec<f32>,
}

/// A node that failed in the latest run: the engine's message and the fix it offers.
#[derive(Clone, Debug)]
pub struct Failure {
    pub message: SharedString,
    pub fix: Option<(SharedString, Rc<graft_graph::Transaction>)>,
}

/// What a node's card shows of its run: the phase, how far along it is and the tag text.
#[derive(Clone, Debug)]
pub struct Visual {
    pub phase: ActivityPhase,
    /// Step progress 0..=1 (the running phase).
    pub frac: Option<f32>,
    pub tag: SharedString,
    pub preview: Option<Preview>,
    /// A Pick node that stopped the run to show its candidates: it is drawn clear, not greyed out.
    pub waiting: bool,
}

#[derive(Debug, Default)]
pub struct RunLog {
    nodes: HashMap<String, NodeRun>,
    previews: HashMap<String, Preview>,
    /// What each node streamed in the latest run.
    live: HashMap<String, Live>,
    /// The output files per node path (the media slots read them).
    files: HashMap<String, NodeFiles>,
    failures: HashMap<String, Failure>,
    /// What each node warned about when it made its present result; kept until the node reports again.
    warnings: HashMap<String, Vec<SharedString>>,
    /// The node the engine reported as executing most recently (cleared when it settles).
    active: Option<String>,
    /// Preview images that were replaced: the canvas drops them from the GPU atlas at its next paint.
    retired: Vec<Arc<RenderImage>>,
    /// Bumped by every change, so views rebuild what they derived only when something happened.
    generation: u64,
}

impl RunLog {
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// The files the nodes show now.
    pub fn shown_files(&self) -> impl Iterator<Item = &PathBuf> {
        self.files.values().flat_map(|f| &f.records).map(|r| &r.path)
    }

    /// The node being executed now (a path as the engine names it).
    pub fn active(&self) -> Option<&str> {
        self.active.as_deref()
    }

    /// Preview images currently held (one per node at most).
    #[cfg(feature = "dev")]
    pub fn previews_alive(&self) -> usize {
        self.previews.len()
    }

    /// The size of the preview node `path` shows.
    pub fn preview_size(&self, path: &str) -> Option<(u32, u32)> {
        self.previews.get(path).map(|p| (p.width, p.height))
    }

    /// What the first of `paths` that streamed something has streamed.
    pub fn live_any(&self, paths: &[String]) -> Option<&Live> {
        paths.iter().find_map(|p| self.live.get(p))
    }

    /// The stream of a node in `job`, for one more piece.
    fn stream_of(&mut self, job: &JobId, node: &str) -> &mut Live {
        if self.live.get(node).is_some_and(|l| l.job != *job) {
            self.end_stream(node);
        }
        let live = self.live.entry(node.to_owned()).or_insert_with(|| Live { job: job.clone(), pieces: 0, picture: None, pictures: 0, texts: Vec::new(), sound: None });
        live.pieces += 1;
        live
    }

    fn end_stream(&mut self, node: &str) {
        self.retired.extend(self.live.remove(node).and_then(|l| l.picture).map(|p| p.image));
    }

    /// A chunk of a node's streamed sound: little-endian f32 samples appended in order (a new job
    /// or another form starts the sound over).
    fn add_audio(&mut self, job: &JobId, node: &str, rate: u32, channels: u32, pcm: &[u8]) {
        let channels = channels.clamp(1, u32::from(u16::MAX)) as u16;
        let sound = &mut self.stream_of(job, node).sound;
        if sound.as_ref().is_none_or(|s| s.rate != rate || s.channels != channels) {
            *sound = Some(AudioStream { rate, channels, samples: Vec::new() });
        }
        let samples = pcm.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b));
        sound.iter_mut().for_each(|s| s.samples.extend(samples.clone()));
    }

    /// More text of output `port`.
    fn add_text(&mut self, job: &JobId, node: &str, port: &str, text: &str) {
        let texts = &mut self.stream_of(job, node).texts;
        match texts.iter_mut().find(|(p, _)| p == port) {
            Some((_, so_far)) => so_far.push_str(text),
            None => texts.push((port.to_owned(), text.to_owned())),
        }
    }

    /// Picture `index` of an output: it takes the place of the one before.
    fn add_picture(&mut self, job: &JobId, node: &str, index: u32, image: Arc<RenderImage>, (width, height): (u32, u32)) {
        let live = self.stream_of(job, node);
        live.pictures = index + 1;
        let old = live.picture.replace(Preview { image, width, height, step: index });
        self.retired.extend(old.map(|p| p.image));
    }

    /// The latest output files of the first of `paths` that has some.
    pub fn files_any(&self, paths: &[String]) -> Option<&NodeFiles> {
        paths.iter().find_map(|p| self.files.get(p))
    }

    /// New files for `node` from `job`: a newer job replaces what an older one left.
    fn add_files(&mut self, job: &JobId, node: &str, records: &[OutputRecord]) {
        let entry = self.files.entry(node.to_owned()).or_insert_with(|| NodeFiles { job: job.clone(), records: Vec::new() });
        if entry.job != *job {
            *entry = NodeFiles { job: job.clone(), records: Vec::new() };
        }
        for r in records {
            if !entry.records.iter().any(|e| e.port == r.port && e.index == r.index && e.path == r.path) {
                entry.records.push(r.clone());
            }
        }
    }

    /// The engine's run info for node `path` (from the finished job's snapshot).
    pub fn set_seed(&mut self, path: &str, seed: u64) {
        self.nodes.entry(path.to_owned()).or_default().seed = Some(seed);
        self.generation += 1;
    }

    pub fn set_info(&mut self, path: &str, info: serde_json::Value) {
        self.nodes.entry(path.to_owned()).or_default().info = Some(info);
        self.generation += 1;
    }

    pub fn failures(&self) -> &HashMap<String, Failure> {
        &self.failures
    }

    pub fn warnings(&self) -> &HashMap<String, Vec<SharedString>> {
        &self.warnings
    }

    /// Images no longer shown, to be released from the GPU atlas.
    pub fn take_retired(&mut self) -> Vec<Arc<RenderImage>> {
        std::mem::take(&mut self.retired)
    }

    /// Releases every preview image (the workflow's tab closed).
    pub fn release_all(&mut self) {
        self.release_images();
    }

    fn release_images(&mut self) {
        self.retired.extend(self.previews.drain().map(|(_, p)| p.image));
        self.retired.extend(self.live.drain().filter_map(|(_, l)| l.picture).map(|p| p.image));
    }

    /// The most telling look among `paths`: one node id can run under several paths when its
    /// group is called from several places (running over failed over queued over the rest).
    pub fn visual_any(&self, paths: &[String], calls: bool) -> Option<Visual> {
        let rank = |p: ActivityPhase| match p {
            ActivityPhase::Running => 6,
            ActivityPhase::Failed => 5,
            ActivityPhase::Cancelled => 4,
            ActivityPhase::Queued => 3,
            ActivityPhase::Done => 2,
            ActivityPhase::Cached => 1,
            ActivityPhase::Skipped => 0,
        };
        paths.iter().filter_map(|p| self.visual(p, calls)).max_by_key(|v| rank(v.phase))
    }

    /// The run record of the first of `paths` that has one.
    pub fn get_any(&self, paths: &[String]) -> Option<&NodeRun> {
        paths.iter().find_map(|p| self.nodes.get(p))
    }

    /// The card look of node `path`; a group (`calls`) summarises the nodes inside it (`path/…`).
    pub fn visual(&self, path: &str, calls: bool) -> Option<Visual> {
        let own = self.nodes.get(path).and_then(|n| n.state.as_ref());
        let state = match (own, calls) {
            (Some(s), _) => Some(s.clone()),
            (None, true) => self.inside(path),
            (None, false) => None,
        };
        let preview = self.previews.get(path).cloned();
        let state = state?;
        let waiting = state == NodeRunState::Skipped && self.files.get(path).is_some_and(|f| crate::pick::candidates(&f.records) > 0);
        let held = match (own, calls) {
            (None, true) => self.holds_inside(path),
            _ => self.nodes.get(path).is_some_and(|n| n.held.is_some()),
        };
        let (phase, frac, tag) = match state {
            NodeRunState::Queued => (ActivityPhase::Queued, None, "queued".into()),
            NodeRunState::Cached => (ActivityPhase::Cached, None, "cached".into()),
            NodeRunState::Running { step, total, activity } => {
                let frac = (total > 0).then(|| (step as f32 / total as f32).clamp(0.0, 1.0));
                let tag = if total > 1 { format!("{step}/{total}") } else { crate::runs::running_words(step, total, &activity) };
                (ActivityPhase::Running, frac, tag.into())
            }
            NodeRunState::Done { ms } => (ActivityPhase::Done, None, duration_text(ms).into()),
            NodeRunState::Failed { .. } => (ActivityPhase::Failed, None, "failed".into()),
            NodeRunState::Skipped if waiting => (ActivityPhase::Skipped, None, "pick one".into()),
            NodeRunState::Skipped if held => (ActivityPhase::Skipped, None, "held".into()),
            NodeRunState::Skipped => (ActivityPhase::Skipped, None, "not run".into()),
            NodeRunState::Cancelled => (ActivityPhase::Cancelled, None, "cancelled".into()),
        };
        Some(Visual { phase, frac, tag, preview, waiting })
    }

    /// A group's state from the nodes inside it: running over failed over queued over the rest. A finished group
    /// took as long as the nodes that ran in it, together.
    fn inside(&self, group: &str) -> Option<NodeRunState> {
        let prefix = format!("{group}/");
        let mut best: Option<(u8, NodeRunState)> = None;
        let mut spent = 0;
        for run in self.nodes.iter().filter(|(p, _)| p.starts_with(&prefix)).map(|(_, r)| r) {
            let Some(state) = &run.state else { continue };
            if let NodeRunState::Done { ms } = state {
                spent += ms;
            }
            let rank = match state {
                NodeRunState::Running { .. } => 6,
                NodeRunState::Failed { .. } => 5,
                NodeRunState::Cancelled => 4,
                NodeRunState::Queued => 3,
                NodeRunState::Done { .. } => 2,
                NodeRunState::Cached => 1,
                NodeRunState::Skipped => 0,
            };
            if best.as_ref().is_none_or(|(r, _)| rank > *r) {
                best = Some((rank, state.clone()));
            }
        }
        best.map(|(_, s)| if matches!(s, NodeRunState::Done { .. }) { NodeRunState::Done { ms: spent } } else { s })
    }

    fn holds_inside(&self, group: &str) -> bool {
        let prefix = format!("{group}/");
        self.nodes.iter().any(|(path, run)| run.held.is_some() && path.starts_with(&prefix))
    }

    #[cfg(test)]
    pub fn apply(&mut self, event: &RunEvent) {
        self.take(event, None);
    }

    /// Remembers what `event` says. `image` is its picture when it is made already (`feed` does, off the UI thread).
    pub fn take(&mut self, event: &RunEvent, image: Option<Arc<RenderImage>>) {
        self.generation += 1;
        match event {
            RunEvent::JobStarted { .. } => self.new_run(),
            RunEvent::NodeWarning { node, message, .. } => {
                let told = self.warnings.entry(node.clone()).or_default();
                if !told.iter().any(|m| m.as_ref() == message) {
                    told.push(message.clone().into());
                }
            }
            RunEvent::NodeHeld { held, .. } => {
                let run = self.nodes.entry(held.node.clone()).or_default();
                run.held = Some(held.why.clone().into());
            }
            RunEvent::NodeState { node, state, .. } => {
                if matches!(state, NodeRunState::Running { .. } | NodeRunState::Cached) {
                    self.warnings.remove(node);
                }
                // It starts, or starts over: after it ran out of memory, or in the next round of a loop.
                if matches!(state, NodeRunState::Running { activity, .. } if activity.is_empty()) {
                    self.end_stream(node);
                }
                let run = self.nodes.entry(node.clone()).or_default();
                match state {
                    NodeRunState::Cached => run.cache_hits += 1,
                    NodeRunState::Done { ms } => {
                        run.runs += 1;
                        run.last_ms = Some(*ms);
                        run.total_ms += ms;
                    }
                    _ => {}
                }
                run.state = Some(state.clone());
                if *state != NodeRunState::Skipped {
                    run.held = None;
                }
                match state {
                    NodeRunState::Running { .. } => self.active = Some(node.clone()),
                    NodeRunState::Failed { message } => {
                        self.failures.insert(node.clone(), Failure { message: message.clone().into(), fix: None });
                        self.settle(node);
                    }
                    _ => self.settle(node),
                }
            }
            RunEvent::NodeProgress { node, step, total, activity, .. } => {
                self.nodes.entry(node.clone()).or_default().state = Some(NodeRunState::Running { step: *step, total: *total, activity: activity.clone() });
                self.active = Some(node.clone());
            }
            RunEvent::NodePreview { node, step, width, height, rgb, .. } => {
                if let Some(image) = image.or_else(|| render_rgb(*width, *height, rgb)) {
                    CREATED.fetch_add(1, Ordering::Relaxed);
                    let old = self.previews.insert(node.clone(), Preview { image, width: *width, height: *height, step: *step });
                    self.retired.extend(old.map(|p| p.image));
                }
            }
            RunEvent::NodeOutputs { job, node, outputs } => self.add_files(job, node, outputs),
            RunEvent::NodeAudio { job, node, sample_rate, channels, pcm, .. } => self.add_audio(job, node, *sample_rate, *channels, pcm),
            RunEvent::NodeText { job, node, port, text } => self.add_text(job, node, port, text),
            RunEvent::NodeImage { job, node, index, width, height, rgb, .. } => {
                if let Some(image) = image.or_else(|| render_rgb(*width, *height, rgb)) {
                    CREATED.fetch_add(1, Ordering::Relaxed);
                    self.add_picture(job, node, *index, image, (*width, *height));
                }
            }
            RunEvent::JobFinished { job, error, status, outputs } => {
                // Nodes the job reported no `node_outputs` for (an older engine): their files from the final list.
                let mut by_node: HashMap<&str, Vec<OutputRecord>> = HashMap::new();
                for r in outputs.iter().filter(|r| self.files.get(&r.node).is_none_or(|f| f.job != *job)) {
                    by_node.entry(r.node.as_str()).or_default().push(r.clone());
                }
                for (node, records) in by_node {
                    self.add_files(job, node, &records);
                }
                self.active = None;
                // A cancel is not a failure: the node it stopped reports Cancelled, the rest Skipped.
                if let Some(error) = error.as_ref().filter(|_| *status != graft_engine::JobStatus::Cancelled)
                    && let Some(node) = &error.node {
                        let fix = error.fix.as_ref().map(|tx| (SharedString::from(tx.label.clone().unwrap_or_else(|| "Apply fix".into())), Rc::new(tx.clone())));
                        let message: SharedString = error.message.clone().into();
                        self.failures.insert(node.clone(), Failure { message, fix });
                    }
                // A cancelled or failed run leaves nodes that never finished: they stop looking busy.
                // A node still waiting when the run succeeded was not needed: its result came from the cache.
                // A run that holds something says itself what it skipped; the rest it was not asked for.
                let held = self.nodes.values().any(|n| n.held.is_some());
                let succeeded = *status == graft_engine::JobStatus::Succeeded && !held;
                for run in self.nodes.values_mut() {
                    match run.state {
                        Some(NodeRunState::Queued) if succeeded => {
                            run.state = Some(NodeRunState::Cached);
                            run.cache_hits += 1;
                        }
                        Some(NodeRunState::Running { .. } | NodeRunState::Queued) => run.state = None,
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }

    /// Mark these nodes as waiting for the run (those that have not reported anything yet).
    pub fn queue(&mut self, nodes: impl IntoIterator<Item = String>) {
        for node in nodes {
            let run = self.nodes.entry(node).or_default();
            run.state.get_or_insert(NodeRunState::Queued);
        }
        self.generation += 1;
    }

    /// A new run starts: last run's looks go (counters stay), its previews are released.
    fn new_run(&mut self) {
        for run in self.nodes.values_mut() {
            run.state = None;
            run.held = None;
        }
        self.release_images();
        self.failures.clear();
        self.active = None;
    }

    fn settle(&mut self, node: &str) {
        if self.active.as_deref() == Some(node) {
            self.active = None;
        }
    }
}

/// RGB8 to a GPUI image (BGRA in memory); `None` when the buffer does not match its size.
pub fn render_rgb(width: u32, height: u32, rgb: &[u8]) -> Option<Arc<RenderImage>> {
    if width == 0 || height == 0 || rgb.len() != width as usize * height as usize * 3 {
        return None;
    }
    let mut bgra = Vec::with_capacity(width as usize * height as usize * 4);
    for p in rgb.as_chunks::<3>().0 {
        bgra.extend_from_slice(&[p[2], p[1], p[0], u8::MAX]);
    }
    let image = RgbaImage::from_raw(width, height, bgra)?;
    Some(Arc::new(RenderImage::new(vec![Frame::new(image)])))
}

/// A duration as short text ("84 ms", "1.4 s", "2 min 5 s").
pub fn duration_text(ms: u64) -> String {
    match ms {
        0..=999 => format!("{ms} ms"),
        1000..=59_999 => format!("{:.1} s", ms as f64 / 1000.0),
        _ => format!("{} min {} s", ms / 60_000, ms % 60_000 / 1000),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_finished_group_shows_the_time_of_all_nodes_in_it() {
        let mut log = RunLog::default();
        let mut tell = |node: &str, state| log.apply(&RunEvent::NodeState { job: JobId("j".into()), node: node.into(), state });
        tell("g/a", NodeRunState::Done { ms: 4 });
        tell("g/b", NodeRunState::Done { ms: 9000 });
        tell("g/h/c", NodeRunState::Done { ms: 4000 });
        tell("g/d", NodeRunState::Cached);
        tell("other", NodeRunState::Done { ms: 70_000 });
        assert_eq!(log.visual("g", true).unwrap().tag.as_ref(), "13.0 s");
    }

    #[test]
    fn a_held_node_says_so_until_the_next_run() {
        let mut log = RunLog::default();
        let job = JobId("j".into());
        let held = |node: &str| {
            let held = graft_graph::HeldNode { node: node.into(), held: graft_graph::HeldFor::Files, why: "It saves files".into() };
            [RunEvent::NodeHeld { job: job.clone(), held }, RunEvent::NodeState { job: job.clone(), node: node.into(), state: NodeRunState::Skipped }]
        };
        let skipped = RunEvent::NodeState { job: job.clone(), node: "after".into(), state: NodeRunState::Skipped };
        for event in held("save").iter().chain(&held("group/save")).chain([&skipped]) {
            log.apply(event);
        }
        let tag = |log: &RunLog, path: &str, calls| log.visual(path, calls).map(|v| v.tag.to_string());
        assert_eq!(tag(&log, "save", false).as_deref(), Some("held"));
        assert_eq!(tag(&log, "group", true).as_deref(), Some("held"));
        assert_eq!(tag(&log, "after", false).as_deref(), Some("not run"), "it only needed the held one");
        assert_eq!(log.get_any(&["save".into()]).unwrap().held.as_deref(), Some("It saves files"));
        log.queue(["other".to_owned()]);
        log.apply(&RunEvent::JobFinished { job: job.clone(), status: graft_engine::JobStatus::Succeeded, outputs: Vec::new(), error: None });
        assert_eq!(tag(&log, "other", false), None, "no result of it was there");
        log.apply(&RunEvent::JobStarted { job: job.clone() });
        log.apply(&RunEvent::NodeState { job: job.clone(), node: "save".into(), state: NodeRunState::Skipped });
        assert_eq!(tag(&log, "save", false).as_deref(), Some("not run"));
    }

    #[test]
    fn a_node_keeps_its_warnings_until_it_reports_again() {
        let mut log = RunLog::default();
        let job = JobId("j".into());
        let state = |state| RunEvent::NodeState { job: job.clone(), node: "n".into(), state };
        let warn = RunEvent::NodeWarning { job: job.clone(), node: "n".into(), message: "Step cache did nothing".into() };
        let told = |log: &RunLog| log.warnings().get("n").map_or(0, Vec::len);
        log.apply(&state(NodeRunState::Running { step: 0, total: 0, activity: String::new() }));
        log.apply(&warn);
        log.apply(&warn);
        log.apply(&state(NodeRunState::Done { ms: 5 }));
        assert_eq!(told(&log), 1, "said once");
        log.apply(&RunEvent::JobStarted { job: job.clone() });
        assert_eq!(told(&log), 1, "a new run that does not need the node leaves its result and warning");
        log.apply(&state(NodeRunState::Cached));
        assert_eq!(told(&log), 0, "another cached result had none");
        log.apply(&warn);
        assert_eq!(told(&log), 1, "a cached result says its own again");
    }
}
