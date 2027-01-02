//! Media slots: one `NodeMedia` entity per node of the scope on screen that shows media in its body
//! (contract control-media.md §6, §10). An output node shows the files its latest job produced, a
//! compare node (`view: compare`) its two sides with the mode from its mode input, a loader node
//! (`video` / `audio` / `text_file` widget) the file its input points at. The slots are fed from
//! the run log (`node_outputs` records, kept after the run and replaced by the next job's) and the
//! node's constants; the node grows by the slot's `preferred_height`, and the canvas culling and
//! level of detail reach each slot through `set_visible` / `set_lod`; a grown node pushes the nodes
//! under it clear (`clearance`). Picking a compare mode or a file in the slot writes the node's input;
//! a region dragged on an audio waveform writes the node's two range inputs in one edit (an audio
//! loader with a `time_range` hint, or a node with an `audio_range` view). While a node runs, what it
//! streams (`node_text`, `node_image`, `node_audio`) shows in its slot until its files arrive, and its
//! sound in the output node it feeds too. A node without a slot gets one for that, until the next run.

use gpui_kit::*;
use graft_engine::{JobId, OutputRecord};
use graft_graph::{EditOp, Input, Transaction};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use super::geometry;
use super::model::{CanvasGraph, CanvasNode, FileKind, MediaSpec, Value, WidgetKind};
use super::runinfo::{Live, RunLog};
use super::rows;
use super::runpaths;
use super::view::CanvasView;
use super::viewport::Lod;
use crate::media::{
    CompareMedia, CompareMode, FrameRange, LiveParts, MediaEvent, MediaKind, MediaSource, NodeMedia,
    stems::{self, PlacedClip, StemLane, StemMix},
};

struct Slot {
    id: SharedString,
    host: Entity<NodeMedia>,
    /// The job and files last handed to the host (outputs and compares).
    shown: Option<(JobId, Vec<PathBuf>)>,
    /// The compare mode last handed to the host.
    mode: Option<CompareMode>,
    /// The candidate of a Pick node last shown large.
    picked: Option<usize>,
    /// The loader file and frame range last handed to the host.
    file: Option<Option<PathBuf>>,
    range: Option<FrameRange>,
    /// The job and number of the streamed pieces last handed to the host.
    stream: Option<(JobId, usize)>,
    _events: [Subscription; 2],
}

/// The slots of the scope on screen, by node id; `by_ix` maps the current projection's indices.
#[derive(Default)]
pub(super) struct MediaSlots {
    slots: HashMap<SharedString, Slot>,
    by_ix: HashMap<u32, Entity<NodeMedia>>,
    /// The workflow and scope the slots belong to (another one drops them).
    owner: Option<(u64, graft_graph::Scope)>,
    /// The run paths of the scope's nodes, for one document revision.
    prefixes: Option<(u64, Vec<String>)>,
    /// A slot height changed while a move or resize was under way: the push waits for its end.
    unsettled: bool,
}

impl MediaSlots {
    /// The slot of node `ix` when it has something to show.
    pub fn host(&self, ix: u32) -> Option<&Entity<NodeMedia>> {
        self.by_ix.get(&ix)
    }

    pub fn hosts(&self) -> impl Iterator<Item = (u32, &Entity<NodeMedia>)> {
        self.by_ix.iter().map(|(ix, h)| (*ix, h))
    }

    /// The file each card shows, by index: of several the first, of a Pick node the picked one.
    pub fn pictures(&self) -> Vec<(u32, PathBuf)> {
        let mut out: Vec<(u32, PathBuf)> = self
            .by_ix
            .iter()
            .filter_map(|(ix, host)| {
                let slot = self.slots.values().find(|s| s.host == *host)?;
                let path = match (&slot.shown, &slot.file) {
                    (Some((_, paths)), _) => paths.get(slot.picked.unwrap_or(0)).or(paths.first()),
                    (None, Some(file)) => file.as_ref(),
                    (None, None) => None,
                };
                Some((*ix, path?.clone()))
            })
            .collect();
        out.sort();
        out
    }

    pub fn by_ix(&self) -> &HashMap<u32, Entity<NodeMedia>> {
        &self.by_ix
    }
}

fn join(prefix: &str, id: &str) -> String {
    if prefix.is_empty() { id.to_owned() } else { format!("{prefix}/{id}") }
}

fn source(r: &OutputRecord) -> MediaSource {
    MediaSource::new(r.path.clone(), r.mime.clone(), r.meta.clone())
}

/// The records of one port, by batch index.
fn side(records: &[OutputRecord], port: &str) -> Vec<MediaSource> {
    let mut list: Vec<&OutputRecord> = records.iter().filter(|r| r.port == port).collect();
    list.sort_by_key(|r| r.index);
    list.into_iter().map(source).collect()
}

/// Every record of an output node: ports in the node's order, then batch index.
fn all(node: &CanvasNode, records: &[OutputRecord]) -> Vec<MediaSource> {
    let order = |port: &str| node.outputs.iter().position(|p| p.name.as_ref() == port).unwrap_or(usize::MAX);
    let mut list: Vec<&OutputRecord> = records.iter().collect();
    list.sort_by_key(|r| (order(&r.port), r.index));
    list.into_iter().map(source).collect()
}

fn media_kind(kind: FileKind) -> MediaKind {
    match kind {
        FileKind::Video => MediaKind::Video,
        FileKind::Audio => MediaKind::Audio,
        FileKind::Text => MediaKind::Text,
        FileKind::Image => MediaKind::Image,
        FileKind::Svg => MediaKind::Svg,
        FileKind::Material => MediaKind::Material,
        FileKind::Any => MediaKind::Unknown,
    }
}

/// The value of the node's input called `name` as a whole number (unlinked inputs only).
fn int_input(node: &CanvasNode, name: &str) -> Option<u64> {
    let row = node.inputs.iter().find(|r| r.port.name.as_ref() == name && !r.linked)?;
    Some(row.value.as_f64().max(0.0) as u64)
}

/// The value of input row `i` in seconds (a number row).
fn seconds(node: &CanvasNode, i: usize) -> Option<f64> {
    node.inputs.get(i).map(|r| r.value.as_f64())
}

/// The region two range inputs hold (none until the end is past the start).
fn region_of(node: &CanvasNode, (start, end): (usize, usize)) -> Option<(f64, f64)> {
    let (a, b) = (seconds(node, start)?, seconds(node, end)?);
    (b > a).then_some((a, b))
}

/// The tempo for beat snapping: an unlinked `bpm` input of the node.
fn bpm_of(node: &CanvasNode) -> Option<f64> {
    let row = node.inputs.iter().find(|r| r.port.name.as_ref() == "bpm" && !r.linked)?;
    Some(row.value.as_f64()).filter(|b| *b > 0.0)
}

/// A video loader's sibling `start_frame` / `frame_count` / `every_nth` inputs.
fn frame_range(node: &CanvasNode) -> Option<FrameRange> {
    let (start, count, every) = (int_input(node, "start_frame"), int_input(node, "frame_count"), int_input(node, "every_nth"));
    if start.is_none() && count.is_none() && every.is_none() {
        return None;
    }
    Some(FrameRange { start_frame: start.unwrap_or(0), frame_count: count.unwrap_or(0), every_nth: every.unwrap_or(1) })
}

/// A node-size host whose events reach the canvas as the node `id`'s. The canvas also redraws when
/// the host's height changes on its own (a text or picture finished loading), so the node grows.
fn make_host(id: SharedString, cx: &mut Context<CanvasView>) -> (Entity<NodeMedia>, [Subscription; 2]) {
    let host = cx.new(|_| NodeMedia::node());
    let watched = id.clone();
    let events = cx.subscribe(&host, move |this: &mut CanvasView, _, event: &MediaEvent, cx| this.on_media_event(&id, event, cx));
    let resized = cx.observe(&host, move |this: &mut CanvasView, host, cx| {
        let host = host.read(cx);
        let height = host.preferred_height(host.width(), cx).ceil();
        let graph = this.shared.graph.borrow();
        let stale = graph.find(&watched).is_some_and(|ix| {
            let node = &graph.nodes[ix as usize];
            node.media_height > 0.0 && !node.collapsed && (node.media_height - height).abs() > 0.5
        });
        drop(graph);
        if stale {
            cx.notify();
        }
    });
    (host, [events, resized])
}

/// What a slot's event asks the canvas to do.
enum Reply {
    Commit(super::controls::Key, Value),
    /// Both range inputs of node `ix` (row indices) to these seconds.
    Range(u32, (usize, usize), (f64, f64)),
    /// "Apply" in the stems view of node `ix`.
    Stems(u32, Vec<StemMix>),
    Notice(String),
}

impl CanvasView {
    fn new_slot(&self, id: SharedString, cx: &mut Context<Self>) -> Slot {
        let (host, events) = make_host(id.clone(), cx);
        Slot { id, host, shown: None, mode: None, picked: None, file: None, range: None, stream: None, _events: events }
    }

    /// Brings the slots in line with the view-model and the run log: creates and drops slots, feeds
    /// them, and grows each node by its slot's height (the indices are rebuilt when a height changed).
    pub(super) fn sync_media(&mut self, cx: &mut Context<Self>) {
        let owner = (self.editor.uid(), self.editor.scope().clone());
        if self.media_slots.owner.as_ref() != Some(&owner) {
            self.media_slots = MediaSlots { owner: Some(owner), ..MediaSlots::default() };
        }
        let revision = self.editor.revision();
        if self.media_slots.prefixes.as_ref().is_none_or(|(r, _)| *r != revision) {
            let prefixes = runpaths::scope_prefixes(&self.editor.doc(), self.editor.scope());
            self.media_slots.prefixes = Some((revision, prefixes));
        }
        let graph = self.shared.graph.clone();
        let prefixes = self.media_slots.prefixes.as_ref().map(|(_, p)| p.clone()).unwrap_or_default();
        let mut changed = open_live(&self.runs, &mut graph.borrow_mut(), &prefixes);
        let wanted: Vec<SharedString> = graph.borrow().nodes.iter().filter(|n| n.media.is_some()).map(|n| n.id.clone()).collect();
        let keep: HashSet<&SharedString> = wanted.iter().collect();
        self.media_slots.slots.retain(|id, _| keep.contains(id));
        for id in &wanted {
            if !self.media_slots.slots.contains_key(id) {
                let slot = self.new_slot(id.clone(), cx);
                self.media_slots.slots.insert(id.clone(), slot);
            }
        }
        let base = self.editor.path().and_then(|p| p.parent().map(std::path::Path::to_path_buf));
        let placed: HashMap<SharedString, Vec<PlacedClip>> = {
            let doc = self.editor.doc();
            let scope = self.editor.scope();
            graph
                .borrow()
                .nodes
                .iter()
                .filter_map(|n| match &n.media {
                    Some(MediaSpec::Stems { sources }) => {
                        let ports: Vec<String> = sources.iter().map(ToString::to_string).collect();
                        Some((n.id.clone(), stems::placed_clips(&doc, scope, &graft_types::NodeId::new(n.id.as_ref()), &ports)))
                    }
                    _ => None,
                })
                .collect()
        };
        let editor = &self.editor;
        changed |= feed_all(&mut self.media_slots, &self.runs, &mut graph.borrow_mut(), &prefixes, base.as_deref(), &|p| editor.with(|s| s.reads(p)), &placed, cx);
        // Grown nodes push the nodes under them clear; not mid-drag, where positions follow the pointer.
        if changed || self.media_slots.unsettled {
            let dragging = matches!(self.gesture, super::gesture::Gesture::Move(_) | super::gesture::Gesture::Resize(_));
            self.media_slots.unsettled = dragging;
            if !dragging && super::clearance::keep_clear(&mut graph.borrow_mut()) {
                changed = true;
            }
        }
        if changed {
            self.reindex();
        }
        self.tell_pictures();
    }

    /// Culling and level of detail for every slot: hidden slots pause their players and give their
    /// textures back; only `Full` shows live players.
    pub(super) fn cull_media(&mut self, vis: Bounds<f32>, lod: Lod, cx: &mut Context<Self>) {
        let graph = self.shared.graph.borrow();
        // A slot counts as visible while any part of it, plus a margin, is in the viewport.
        let margin = (vis.size.width.max(vis.size.height) * 0.25).max(128.0);
        let vis = Bounds {
            origin: point(vis.origin.x - margin, vis.origin.y - margin),
            size: size(
                vis.size.width + 2.0 * margin,
                vis.size.height + 2.0 * margin,
            ),
        };
        for (ix, host) in self.media_slots.hosts() {
            let shown = graph.nodes.get(ix as usize).is_some_and(|n| super::geometry::media_rect(n).is_some_and(|r| r.intersects(&vis)));
            let visible = shown && lod != Lod::Silhouette;
            host.update(cx, |h, cx| {
                h.set_lod(lod, cx);
                h.set_visible(visible, cx);
            });
        }
    }

    /// A mode picked in a compare view writes the node's mode input; a file picked or dropped on a
    /// loader writes its file input.
    fn on_media_event(&mut self, id: &SharedString, event: &MediaEvent, cx: &mut Context<Self>) {
        let reply = {
            let graph = self.shared.graph.borrow();
            let Some(ix) = graph.find(id) else { return };
            let node = &graph.nodes[ix as usize];
            match (event, &node.media) {
                (MediaEvent::ModeChanged(mode), Some(MediaSpec::Compare { mode_input: Some(input), .. })) => {
                    let Some(i) = node.inputs.iter().position(|r| r.port.name == *input) else { return };
                    let row = &node.inputs[i];
                    let value = match &row.widget {
                        Some(WidgetKind::Select { options }) => options.iter().position(|o| o.as_ref() == mode.input_value()).map(Value::Choice),
                        Some(_) => Some(Value::Text(mode.input_value().into())),
                        None => None,
                    };
                    if let Some(slot) = self.media_slots.slots.get_mut(id) {
                        slot.mode = Some(*mode);
                    }
                    match value {
                        _ if row.linked => Some(Reply::Notice("The mode input is linked: its value comes from the wire".into())),
                        Some(v) => Some(Reply::Commit((ix, i as u16), v)),
                        None => None,
                    }
                }
                (MediaEvent::FileChosen(path), Some(MediaSpec::Loader { input, .. })) => {
                    if let Some(slot) = self.media_slots.slots.get_mut(id) {
                        slot.file = Some(Some(path.clone()));
                    }
                    Some(Reply::Commit((ix, *input as u16), Value::Text(path.to_string_lossy().into_owned().into())))
                }
                (MediaEvent::RangeChanged { start: a, end: b }, Some(spec)) => {
                    let rows = match spec {
                        MediaSpec::Loader { range: Some(rows), .. } => Some(*rows),
                        MediaSpec::AudioRange { start, end, .. } => Some((*start, *end)),
                        _ => None,
                    };
                    rows.map(|rows| Reply::Range(ix, rows, (*a, *b)))
                }
                (MediaEvent::ApplyStems(mix), Some(MediaSpec::Stems { .. })) => Some(Reply::Stems(ix, mix.clone())),
                (MediaEvent::Error(why), _) => Some(Reply::Notice(why.clone())),
                _ => None,
            }
        };
        match reply {
            Some(Reply::Commit(key, value)) => self.commit_value(key, value, false, cx),
            Some(Reply::Range(ix, rows, region)) => self.commit_range(ix, rows, region, cx),
            Some(Reply::Stems(ix, mix)) => self.commit_stems(ix, &mix, cx),
            Some(Reply::Notice(text)) => self.notice(text),
            None => {}
        }
        cx.notify();
    }
}

impl CanvasView {
    /// "Apply" in a stems view: a Gain per stem whose gain is not 0 dB, a MakeList of the heard stems
    /// and a MixList, added to the right of the node in one transaction (one undo entry).
    fn commit_stems(&mut self, ix: u32, mix: &[StemMix], cx: &mut Context<Self>) {
        let Some(types) = stems::mix_types() else { return };
        let catalog = self.editor.catalog().clone();
        if [&types.gain, &types.list, &types.mix].iter().any(|t| catalog.resolve(t).is_none()) {
            return self.notice("The mix needs the Gain and Mix audio list nodes (graft.media) and Make list (graft.std)");
        }
        let (id, at, step, width, existing) = {
            let graph = self.shared.graph.borrow();
            let Some(node) = graph.nodes.get(ix as usize) else { return };
            let gap = graft_tokens::space(graft_tokens::Space::L) * 2.0;
            let existing: Vec<[f32; 4]> = graph.nodes.iter().map(geometry::node_bounds).map(|b| [b.origin.x, b.origin.y, b.size.width, b.size.height]).collect();
            (graft_types::NodeId::new(node.id.as_ref()), [node.pos.x + node.width + gap, node.pos.y], node.width + gap, node.width, existing)
        };
        // The new nodes go clear of the ones already there, not on top of them.
        let at = self.placed(stems::clear_origin(&existing, at, mix, step, width));
        let doc = self.editor.doc();
        let scope = self.editor.scope().clone();
        match stems::apply_ops(&doc, &scope, &id, mix, at, step, &types) {
            Ok(ops) => {
                self.log(format_args!("apply stems {id}: {} stems", mix.len()));
                self.transact(Transaction { ops, label: Some("Apply stem mix".into()), coalesce: None }, cx);
            }
            Err(why) => self.notice(why),
        }
    }

    /// A region dragged on a waveform: both range inputs in one `SetInput` edit each, one
    /// transaction (one undo entry), rounded to the millisecond and kept in the inputs' bounds.
    fn commit_range(&mut self, ix: u32, (start, end): (usize, usize), (a, b): (f64, f64), cx: &mut Context<Self>) {
        let graph = self.shared.graph.borrow();
        let Some(node) = graph.nodes.get(ix as usize) else { return };
        if [start, end].iter().any(|&i| node.inputs.get(i).is_none_or(|r| r.linked)) {
            drop(graph);
            return self.notice("The region inputs are linked: their values come from the wires");
        }
        let doc = self.editor.doc();
        let scope = self.editor.scope().clone();
        let mut ops = Vec::new();
        for (i, seconds) in [(start, a), (end, b)] {
            let row = &node.inputs[i];
            let Some(kind) = row.widget.clone() else { continue };
            let seconds = (seconds * 1000.0).round() / 1000.0;
            let value = match kind {
                WidgetKind::Number { integer: true, min, max, .. } => Value::Int(seconds.clamp(min, max).round() as i64),
                WidgetKind::Number { min, max, .. } | WidgetKind::Slider { min, max, .. } => Value::Float(seconds.clamp(min, max)),
                _ => Value::Float(seconds),
            };
            let to = super::commit::in_ref(&graph, ix, i as u16);
            let previous = match doc.node(&scope, &to.node).and_then(|n| n.inputs.get(&to.port)) {
                Some(Input::Const { value }) => Some(value.clone()),
                _ => None,
            };
            let json = super::values::to_json(&kind, &value, previous.as_ref());
            ops.push(EditOp::SetInput { scope: scope.clone(), to, value: json });
        }
        drop(graph);
        if !ops.is_empty() {
            // The two number rows show the new seconds at the next frame, even a focused one.
            self.widgets.resync([(ix, start as u16), (ix, end as u16)]);
            self.log(format_args!("region {ix} = {a:.3}..{b:.3}"));
            self.transact(Transaction { ops, label: Some("Set region".into()), coalesce: None }, cx);
        }
    }
}

/// Whether a wire of this type carries a sound (`Audio`, an audio file, or a list of them).
fn carries_sound(ty: Option<&graft_types::Type>) -> bool {
    match ty {
        Some(graft_types::Type::Audio) => true,
        Some(graft_types::Type::List(e)) => carries_sound(Some(e)),
        Some(t) => port_mime(Some(t)).is_some_and(audio_family),
        None => false,
    }
}

/// For each node, the nodes upstream of it along wires that carry a sound, nearest first (ids).
fn sound_sources(graph: &CanvasGraph) -> HashMap<usize, Vec<SharedString>> {
    let mut into: HashMap<usize, Vec<usize>> = HashMap::new();
    for w in &graph.wires {
        let port = graph.nodes.get(w.from.0 as usize).and_then(|n| n.outputs.get(usize::from(w.from.1)));
        if port.is_some_and(|p| carries_sound(p.ty.as_ref())) {
            into.entry(w.to.0 as usize).or_default().push(w.from.0 as usize);
        }
    }
    let mut out = HashMap::new();
    for &start in into.keys() {
        let (mut seen, mut queue, mut order) = (HashSet::from([start]), std::collections::VecDeque::from([start]), Vec::new());
        while let Some(at) = queue.pop_front() {
            for &up in into.get(&at).into_iter().flatten() {
                if seen.insert(up) {
                    order.push(graph.nodes[up].id.clone());
                    queue.push_back(up);
                }
            }
        }
        out.insert(start, order);
    }
    out
}

/// Gives the nodes that streamed in the latest run and have no slot of their own one for it, and takes it back when the
/// next run starts; true when a node changed.
fn open_live(runs: &RunLog, graph: &mut CanvasGraph, prefixes: &[String]) -> bool {
    let mut changed = false;
    for node in graph.nodes.iter_mut().filter(|n| matches!(n.media, None | Some(MediaSpec::Live))) {
        let paths: Vec<String> = prefixes.iter().map(|p| join(p, &node.id)).collect();
        let media = runs.live_any(&paths).map(|_| MediaSpec::Live);
        if node.media != media {
            (node.media, node.media_height) = (media, 0.0);
            rows::relayout(node);
            changed = true;
        }
    }
    changed
}

/// Feeds every slot and sets the node heights; true when a node's height changed.
fn feed_all(
    slots: &mut MediaSlots,
    runs: &RunLog,
    graph: &mut CanvasGraph,
    prefixes: &[String],
    base: Option<&std::path::Path>,
    reads: &dyn Fn(&std::path::Path) -> bool,
    placed: &HashMap<SharedString, Vec<PlacedClip>>,
    cx: &mut Context<CanvasView>,
) -> bool {
    let mut changed = false;
    slots.by_ix.clear();
    // The nodes a sound reaches each node from: an output node plays what its producer streams, also
    // behind an encoder (generate, then encode, then save).
    let sources = sound_sources(graph);
    for (ix, node) in graph.nodes.iter_mut().enumerate() {
        let Some(spec) = node.media.clone() else { continue };
        let Some(slot) = slots.slots.get_mut(&node.id) else { continue };
        let paths: Vec<String> = prefixes.iter().map(|p| join(p, &node.id)).collect();
        let shows = match &spec {
            MediaSpec::Output | MediaSpec::AudioRange { .. } => {
                let files = runs.files_any(&paths);
                let own = runs.live_any(&paths).map(|l| (l, true));
                let fed = || sources.get(&ix).into_iter().flatten().filter(|_| takes_sound(&node.outputs)).find_map(|id| {
                    let up: Vec<String> = prefixes.iter().map(|p| join(p, id)).collect();
                    runs.live_any(&up).filter(|l| l.sound.is_some()).map(|l| (l, false))
                });
                let streamed = feed_stream(slot, own.or_else(fed), files.map(|f| &f.job), cx);
                if !streamed {
                    match &spec {
                        MediaSpec::AudioRange { source, .. } => feed_port(slot, files, source, cx),
                        _ => feed_output(slot, node, files, cx),
                    }
                }
                if let MediaSpec::AudioRange { start, end, .. } = spec {
                    let region = region_of(node, (start, end));
                    slot.host.update(cx, |h, cx| h.set_audio_region(region, bpm_of(node), cx));
                }
                streamed || slot.shown.is_some() && !slot.host.read(cx).is_empty()
            }
            MediaSpec::Live => feed_stream(slot, runs.live_any(&paths).map(|l| (l, true)), None, cx),
            MediaSpec::Stems { sources } => {
                feed_stems(slot, node, runs.files_any(&paths), sources, placed.get(&node.id).cloned().unwrap_or_default(), cx);
                slot.shown.is_some()
            }
            MediaSpec::Compare { a, b, video, audio, mode, .. } => {
                let mode = mode.as_deref().and_then(CompareMode::from_input).unwrap_or(CompareMode::Wipe);
                let media = if *audio { CompareMedia::Audio } else if *video { CompareMedia::Video } else { CompareMedia::Image };
                feed_compare(slot, runs.files_any(&paths), a, b, media, mode, cx);
                slot.shown.is_some()
            }
            MediaSpec::Loader { input, kind, extensions, range } => {
                feed_loader(slot, node, *input, *kind, extensions, base, reads, cx);
                if let Some(rows) = range {
                    let region = region_of(node, *rows);
                    slot.host.update(cx, |h, cx| h.set_audio_region(region, bpm_of(node), cx));
                }
                true
            }
        };
        // The slot fills the card's width, and a hand-set height less the rows above it.
        let width = super::geometry::media_width(node);
        node.media_overhead = slot.host.read(cx).overhead(cx);
        let fill = rows::media_fill(node);
        slot.host.update(cx, |h, cx| h.set_frame(width, fill, cx));
        let height = if shows && !node.collapsed { slot.host.read(cx).preferred_height(width, cx).ceil() } else { 0.0 };
        if (node.media_height - height).abs() > 0.5 {
            node.media_height = height;
            rows::relayout(node);
            changed = true;
        }
        if height > 0.0 {
            slots.by_ix.insert(ix as u32, slot.host.clone());
        }
    }
    changed
}

/// Same files as last time from a newer job: the files were rewritten in place, so the host starts
/// over (its viewers would keep the old pictures).
fn renew(slot: &mut Slot, job: &JobId, paths: &[PathBuf], cx: &mut Context<CanvasView>) {
    if slot.shown.as_ref().is_some_and(|(j, p)| j != job && p == paths) {
        let (host, events) = make_host(slot.id.clone(), cx);
        slot.host = host;
        slot._events = events;
        slot.mode = None;
    }
}

/// The file mime an output port declares (`File<video/*>`, also inside a list).
fn port_mime(ty: Option<&graft_types::Type>) -> Option<&graft_types::Mime> {
    match ty? {
        graft_types::Type::File(m) => Some(m),
        graft_types::Type::List(e) => port_mime(Some(e)),
        _ => None,
    }
}

/// Whether a record is a file of the kind its port declares. A job started somewhere else (an agent, the
/// command line) shows on the workflow on screen, and its graph may use this node's id for another node:
/// a Save video card then showed the sound another graph's save node wrote under the same id and port.
fn fits(outputs: &[super::model::PortSpec], r: &OutputRecord) -> bool {
    let declared = outputs.iter().find(|p| p.name.as_ref() == r.port).and_then(|p| port_mime(p.ty.as_ref()));
    let mime = r.mime.split(';').next().unwrap_or("").trim();
    mime == "application/octet-stream" || declared.is_none_or(|pattern| graft_types::Mime::new(mime).matches(pattern))
}

/// Whether a node can play a sound streamed into it: it declares no file output, or an audio one (a
/// Save video card shows its clip, not the sound on its way to it).
fn takes_sound(outputs: &[super::model::PortSpec]) -> bool {
    let mut files = outputs.iter().filter_map(|p| port_mime(p.ty.as_ref())).peekable();
    files.peek().is_none() || files.any(audio_family)
}

/// `audio/*`, `audio/flac`, ...: a sound file type.
fn audio_family(m: &graft_types::Mime) -> bool {
    m.as_str().split('/').next() == Some("audio")
}

fn feed_output(slot: &mut Slot, node: &CanvasNode, files: Option<&super::runinfo::NodeFiles>, cx: &mut Context<CanvasView>) {
    let Some(files) = files else { return };
    // Files that are not this node's kind are another graph's: the card keeps what it shows.
    if !files.records.iter().all(|r| fits(&node.outputs, r)) {
        return;
    }
    let paths: Vec<PathBuf> = files.records.iter().map(|r| r.path.clone()).collect();
    let fresh = !slot.shown.as_ref().is_some_and(|(j, p)| *j == files.job && *p == paths);
    if fresh {
        renew(slot, &files.job, &paths, cx);
        let sources = all(node, &files.records);
        slot.host.update(cx, |h, cx| h.set_sources(sources, cx));
        slot.shown = Some((files.job.clone(), paths));
    }
    // A Pick card shows what is picked: after a run, and when the pick changes (the menu, typing, undo).
    let picked = picked(node, &files.records);
    if picked.is_some() && (fresh || picked != slot.picked) {
        slot.host.update(cx, |h, cx| h.select(picked.unwrap_or_default(), cx));
    }
    slot.picked = picked;
}

/// The candidate a Pick node's card shows large (none: another node, nothing picked, or the pick comes from a wire).
fn picked(node: &CanvasNode, records: &[OutputRecord]) -> Option<usize> {
    let count = crate::pick::candidates(records) as usize;
    let row = node.inputs.iter().find(|r| count > 0 && r.port.name.as_ref() == crate::pick::INPUT && !r.linked)?;
    match &row.value {
        Value::Text(t) => crate::pick::shown(t, count),
        _ => None,
    }
}

/// What was streamed in the latest run, while the files of that run have not arrived: hand the host what
/// came since the last feed, everything the node itself streamed (`true`) or only the sound of one before
/// it. True while the stream is what the slot shows.
fn feed_stream(slot: &mut Slot, stream: Option<(&Live, bool)>, files_job: Option<&JobId>, cx: &mut Context<CanvasView>) -> bool {
    let Some((live, own)) = stream.filter(|(l, _)| files_job != Some(&l.job)) else {
        if slot.stream.take().is_some() {
            // The run's files replace the stream: feed them even when the paths look the same.
            slot.shown = None;
        }
        return false;
    };
    if slot.stream.as_ref() != Some(&(live.job.clone(), live.pieces)) {
        let sound = live.sound.as_ref().map(|s| (s.rate, s.channels, s.samples.as_slice()));
        let more = own && (live.picture.is_some() || !live.texts.is_empty());
        slot.host.update(cx, |h, cx| match sound {
            Some((rate, channels, samples)) if !more => h.set_stream(rate, channels, samples, cx),
            _ => {
                let text = live.texts.iter().map(|(_, t)| t.as_str()).collect::<Vec<_>>().join("\n\n");
                let picture = live.picture.as_ref().map(|p| (p.image.clone(), p.width, p.height));
                h.set_live(&LiveParts { picture, pictures: live.pictures, text: &text, sound }, cx);
            }
        });
        slot.stream = Some((live.job.clone(), live.pieces));
    }
    true
}

/// The files of one output port (an `audio_range` view's source).
fn feed_port(slot: &mut Slot, files: Option<&super::runinfo::NodeFiles>, port: &str, cx: &mut Context<CanvasView>) {
    let Some(files) = files else { return };
    let paths: Vec<PathBuf> = files.records.iter().filter(|r| r.port == port).map(|r| r.path.clone()).collect();
    if slot.shown.as_ref().is_some_and(|(j, p)| *j == files.job && *p == paths) {
        return;
    }
    renew(slot, &files.job, &paths, cx);
    let sources = side(&files.records, port);
    slot.host.update(cx, |h, cx| h.set_sources(sources, cx));
    slot.shown = Some((files.job.clone(), paths));
}

/// The sounds of a stems view: the first file of each source port that has one, one lane each.
fn feed_stems(slot: &mut Slot, node: &CanvasNode, files: Option<&super::runinfo::NodeFiles>, sources: &[SharedString], placed: Vec<PlacedClip>, cx: &mut Context<CanvasView>) {
    if let Some(files) = files {
        let lanes: Vec<(StemLane, PathBuf)> = sources
            .iter()
            .filter_map(|port| {
                let record = files.records.iter().filter(|r| r.port == port.as_ref()).min_by_key(|r| r.index)?;
                let label = node.outputs.iter().find(|p| p.name == *port).map_or_else(|| port.to_string(), |p| p.label.to_string());
                Some((StemLane::new(port.to_string(), label), record.path.clone()))
            })
            .collect();
        let paths: Vec<PathBuf> = lanes.iter().map(|(_, p)| p.clone()).collect();
        let fresh = !slot.shown.as_ref().is_some_and(|(j, p)| *j == files.job && *p == paths);
        if fresh && !lanes.is_empty() {
            renew(slot, &files.job, &paths, cx);
            slot.host.update(cx, |h, cx| h.set_stems(lanes, cx));
            slot.shown = Some((files.job.clone(), paths));
        }
    }
    if slot.shown.is_some() {
        slot.host.update(cx, |h, cx| h.set_placed(placed, cx));
    }
}

fn feed_compare(slot: &mut Slot, files: Option<&super::runinfo::NodeFiles>, a: &str, b: &str, media: CompareMedia, mode: CompareMode, cx: &mut Context<CanvasView>) {
    if let Some(files) = files {
        let paths: Vec<PathBuf> = files.records.iter().map(|r| r.path.clone()).collect();
        let (sa, sb) = (side(&files.records, a), side(&files.records, b));
        let fresh = !slot.shown.as_ref().is_some_and(|(j, p)| *j == files.job && *p == paths);
        if fresh && !sa.is_empty() && !sb.is_empty() {
            renew(slot, &files.job, &paths, cx);
            slot.host.update(cx, |h, cx| h.set_compare(sa, sb, media, mode, cx));
            slot.shown = Some((files.job.clone(), paths));
            slot.mode = Some(mode);
            return;
        }
    }
    // The mode input changed (the row's select, undo, an agent): the view follows it.
    if slot.shown.is_some() && slot.mode != Some(mode) {
        slot.host.update(cx, |h, cx| h.set_mode(mode, cx));
        slot.mode = Some(mode);
    }
}

#[allow(clippy::too_many_arguments)]
fn feed_loader(slot: &mut Slot, node: &CanvasNode, input: usize, kind: FileKind, extensions: &[String], base: Option<&std::path::Path>, reads: &dyn Fn(&std::path::Path) -> bool, cx: &mut Context<CanvasView>) {
    let path = match node.inputs.get(input).map(|r| &r.value) {
        Some(Value::Text(t)) if !t.is_empty() => Some(PathBuf::from(t.as_ref())),
        _ => None,
    };
    // A path kept relative (a located or bundled input) is relative to the document's folder.
    let path = path.map(|p| match base {
        Some(dir) if p.is_relative() => dir.join(p),
        _ => p,
    });
    let path = path.filter(|p| reads(p));
    if slot.file.as_ref() != Some(&path) {
        let extensions = extensions.to_vec();
        let p = path.clone();
        slot.host.update(cx, |h, cx| h.set_input_file(p, media_kind(kind), extensions, cx));
        slot.file = Some(path);
    }
    let range = if kind == FileKind::Video { frame_range(node) } else { None };
    if slot.range != range {
        slot.host.update(cx, |h, cx| h.set_frame_range(range, cx));
        slot.range = range;
    }
}

#[cfg(test)]
mod tests {
    // By name: gpui's own `test` attribute comes with a glob import.
    use super::{CanvasView, JobId, OutputRecord, fits, takes_sound};
    use crate::canvas::model::{PortSpec, RowEdit};
    use graft_tokens::{SocketRole, SocketShape};

    fn port(name: &str, ty: &str) -> PortSpec {
        let ty = ty.parse::<graft_types::TypeExpr>().ok().and_then(|t| match t {
            graft_types::TypeExpr::Concrete(t) => Some(t),
            _ => None,
        });
        PortSpec { name: name.to_owned().into(), label: name.to_owned().into(), role: SocketRole::Opaque, shape: SocketShape::Circle, optional: false, ty, edit: RowEdit::None }
    }

    fn file(port: &str, mime: &str) -> OutputRecord {
        OutputRecord {
            job: JobId("j".into()),
            node: "n_save".into(),
            port: port.into(),
            index: 0,
            path: "out.bin".into(),
            mime: mime.into(),
            bytes: 1,
            width: None,
            height: None,
            duration_ms: None,
            kind: OutputKind::Saved,
            manifest: Default::default(),
            meta: Default::default(),
            text: None,
            removed: false,
        }
    }

    /// A Save video card shows clips only: a sound another graph saved under the same node id and port
    /// is not its file, and a sound streamed on its way to the clip does not play in it.
    #[test]
    fn a_save_video_card_keeps_its_clip() {
        let video = [port("file", "File<video/*>")];
        assert!(fits(&video, &file("file", "video/mp4")));
        assert!(!fits(&video, &file("file", "audio/wav")), "another graph's sound");
        assert!(fits(&video, &file("file", "application/octet-stream")), "an unknown type is not refused");
        assert!(fits(&[port("files", "List<File<image/*>>")], &file("files", "image/png")));
        assert!(!takes_sound(&video));
        assert!(takes_sound(&[port("file", "File<audio/*>")]));
        assert!(takes_sound(&[]), "a preview node without outputs plays what is streamed into it");
    }

    /// A stream reaches a save node through an encoder (sound and audio files), not through other wires.
    #[test]
    fn a_sound_travels_along_sound_wires() {
        let ty = |t: &str| port("x", t).ty;
        assert!(super::carries_sound(ty("Audio").as_ref()));
        assert!(super::carries_sound(ty("File<audio/*>").as_ref()));
        assert!(super::carries_sound(ty("List<File<audio/flac>>").as_ref()));
        assert!(!super::carries_sound(ty("File<video/*>").as_ref()));
        assert!(!super::carries_sound(ty("Image").as_ref()));
        assert!(!super::carries_sound(None));
    }
    use crate::canvas::CanvasOptions;
    use gpui_kit::{AppContext as _, Context, TestAppContext};
    use graft_engine::{OutputKind, RunEvent};

    const GRAPH: &str = r#"{"format": "graft.graph", "version": 1, "id": "0194c7a2-5b31-7c40-8e11-2a4f6b0c1d77", "meta": {"title": "Pick"},
        "nodes": {"n_pick": {"type": "graft.std@1.0/Pick", "inputs": {"pick": {"value": "3"}}}}}"#;

    fn candidates(job: &str) -> RunEvent {
        let record = |index: u32| OutputRecord {
            job: JobId(job.into()),
            node: "n_pick".into(),
            port: "candidates".into(),
            index,
            path: format!("{job}-{index}.png").into(),
            mime: "image/png".into(),
            bytes: 1,
            width: Some(8),
            height: Some(8),
            duration_ms: None,
            kind: OutputKind::Preview,
            manifest: Default::default(),
            meta: Default::default(),
            text: None,
            removed: false,
        };
        RunEvent::NodeOutputs { job: JobId(job.into()), node: "n_pick".into(), outputs: (0..4).map(record).collect() }
    }

    /// The card shows the picked candidate large, not the first: after a run, when the pick changes, and after
    /// the next run. Looking at another candidate by hand stays until then.
    #[gpui_kit::test]
    fn a_pick_card_shows_what_is_picked(cx: &mut TestAppContext) {
        cx.update(|cx| {
            gpui_kit::init(cx);
            crate::theme::apply(cx);
        });
        let view = cx.new(|cx| CanvasView::with_engine(CanvasOptions::default(), None, cx));
        let mut step = |f: &dyn Fn(&mut CanvasView, &mut Context<CanvasView>)| {
            view.update(cx, |v, cx| {
                f(v, cx);
                v.sync_media(cx);
                let slot = v.media_slots.slots.get("n_pick").expect("the card of the Pick node");
                slot.host.read(cx).shown_still(cx)
            })
        };
        let pick = |n: u32| move |v: &mut CanvasView, cx: &mut Context<CanvasView>| {
            v.transact(crate::pick::set(v.editor.scope().clone(), "n_pick", n), cx);
        };
        step(&|v, cx| v.open_workflow(serde_json::from_str(GRAPH).expect("a graph"), None, cx));
        assert_eq!(step(&|v, _| v.runs.apply(&candidates("a"))), Some(2), "the pick of the saved graph");
        assert_eq!(step(&pick(2)), Some(1), "another candidate picked");
        let look = |v: &mut CanvasView, cx: &mut Context<CanvasView>| {
            let host = v.media_slots.slots["n_pick"].host.clone();
            host.update(cx, |h, cx| h.select(3, cx));
        };
        assert_eq!(step(&look), Some(3), "looked at by hand");
        assert_eq!(step(&|v, _| v.runs.apply(&candidates("b"))), Some(1), "the pick again after the next run");
        assert_eq!(step(&pick(0)), Some(1), "nothing picked: the card stays as it is");
    }
}
