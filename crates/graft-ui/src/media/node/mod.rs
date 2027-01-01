//! The node-body media slot and the dock viewer (contract control-media.md §6, §10): one entity per
//! node that shows what its outputs hold (a still viewer, a video player, an audio player or a
//! compare view), or the file a loader widget points at, with pick and drop. The host never reads
//! layout back: heights come from tokens and file metadata through [`MediaHost::preferred_height`].
//!
//! `NodeMedia` and `MediaViewer` are the same host at the two sizes (a card's width and the dock's).

mod body;
mod chrome;
mod live;
mod loader;

use std::path::PathBuf;

use gpui_kit::*;

use self::{body::Body, live::Live, loader::Loader};
pub use self::{live::LiveParts, loader::FrameRange};
use super::{
    CompareMedia, CompareMode, MediaEvent, MediaKind, MediaSource, RowExtra,
    audio::{AudioLayout, AudioPlayer},
    stems::{PlacedClip, StemLane},
    video::{self, PlayerLayout},
};
use crate::canvas::viewport::Lod;
use graft_tokens as tk;
use crate::media::still::StillLayout;
use crate::media::mesh::MeshLayout;
use crate::media::material::MaterialLayout;
use crate::media::svg::SvgLayout;

/// Which size the host lays out at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostSize {
    Node,
    Dock,
}

impl HostSize {
    pub(crate) fn still(self) -> StillLayout {
        match self {
            HostSize::Node => StillLayout::node_body(),
            HostSize::Dock => StillLayout::dock(),
        }
    }

    pub(crate) fn player(self) -> PlayerLayout {
        match self {
            HostSize::Node => PlayerLayout::node_body(),
            HostSize::Dock => PlayerLayout::dock(),
        }
    }

    pub(crate) fn audio(self) -> AudioLayout {
        match self {
            HostSize::Node => AudioLayout::node_body(),
            HostSize::Dock => AudioLayout::dock(),
        }
    }

    pub(crate) fn mesh(self) -> MeshLayout {
        match self {
            HostSize::Node => MeshLayout::node_body(),
            HostSize::Dock => MeshLayout::dock(),
        }
    }

    pub(crate) fn material(self) -> MaterialLayout {
        match self {
            HostSize::Node => MaterialLayout::node_body(),
            HostSize::Dock => MaterialLayout::dock(),
        }
    }

    pub(crate) fn svg(self) -> SvgLayout {
        match self {
            HostSize::Node => SvgLayout::node_body(),
            HostSize::Dock => SvgLayout::dock(),
        }
    }

    /// The content width in design px.
    pub fn width(self) -> f32 {
        self.still().width
    }
}

/// The media slot of one node (node size) or the Outputs viewer (dock size).
pub struct MediaHost {
    size: HostSize,
    /// The width and, for a node sized by hand, the whole height the host lays out at (design px).
    frame: (f32, Option<f32>),
    body: Body,
    lod: Lod,
    visible: bool,
    /// What was last given to `set_sources` (the body is rebuilt only when it changes).
    sources: Vec<MediaSource>,
    selected: usize,
    loader: Option<Loader>,
    /// The stage size (design px) the dock bodies were last laid out for.
    dock_fit: Option<(f32, f32)>,
    /// Redraws the host when its video player has a new poster or frame (its still shows at compact detail).
    _observe: Option<Subscription>,
    /// Forwards the compare view's events.
    _forward: Option<Subscription>,
    /// Drawn over a single video's picture (the Outputs viewer's guides and scopes).
    video_overlay: Option<video::PictureOverlay>,
    /// Put at the end of a single player's control row (the Outputs viewer's "More actions").
    row_extra: Option<RowExtra>,
}

/// Node-body slot: one entity per node, created by the canvas.
pub type NodeMedia = MediaHost;
/// Dock-size viewer for the Outputs tab, same sources and compare API.
pub type MediaViewer = MediaHost;

impl EventEmitter<MediaEvent> for MediaHost {}

impl MediaHost {
    pub fn new(size: HostSize) -> Self {
        Self {
            size,
            frame: (size.width(), None),
            body: Body::Empty,
            lod: Lod::Full,
            visible: true,
            sources: Vec::new(),
            selected: 0,
            loader: None,
            dock_fit: None,
            _observe: None,
            _forward: None,
            video_overlay: None,
            row_extra: None,
        }
    }

    /// Put `extra` at the end of the control row whenever this host shows a single clip, sound, mesh or drawing.
    pub fn set_row_extra(&mut self, extra: Option<RowExtra>, cx: &mut Context<Self>) {
        self.row_extra = extra;
        let extra = self.row_extra.clone();
        match &self.body {
            Body::Video(p) => p.update(cx, |p, cx| p.set_row_extra(extra, cx)),
            Body::Audio(p) => p.update(cx, |p, cx| p.set_row_extra(extra, cx)),
            Body::Compare(v) => v.update(cx, |v, cx| v.set_row_extra(extra, cx)),
            Body::Mesh(v) => v.update(cx, |v, cx| v.set_row_extra(extra, cx)),
            Body::Svg(v) => v.update(cx, |v, cx| v.set_row_extra(extra, cx)),
            Body::Material(v) => v.update(cx, |v, cx| v.set_row_extra(extra, cx)),
            Body::Splat(v) => v.update(cx, |v, cx| v.set_row_extra(extra, cx)),
            _ => {}
        }
    }

    /// The height a dock body fills (the stage less the numbers under a list), `None` for node slots,
    /// before the stage was measured, and for bodies that keep their own height.
    fn dock_stage(&self) -> Option<f32> {
        let (_, height) = self.dock_fit?;
        matches!(self.body, Body::Video(_) | Body::Audio(_) | Body::Mesh(_) | Body::Svg(_) | Body::Material(_) | Body::Splat(_)).then(|| (height - self.strip_height()).max(1.0))
    }

    /// Draw `overlay` over the picture whenever this host shows a single video (None removes it).
    pub fn set_video_overlay(&mut self, overlay: Option<video::PictureOverlay>, cx: &mut Context<Self>) {
        self.video_overlay = overlay;
        if let Body::Video(p) = &self.body {
            let overlay = self.video_overlay.clone();
            p.update(cx, |p, cx| p.set_overlay(overlay, cx));
        }
    }

    /// Dock size: lay the body out for a stage of `width` x `height` design px (the dock has no
    /// fixed width). Does nothing for node slots or before the stage has been measured.
    pub fn fit_dock(&mut self, width: f32, height: f32, cx: &mut Context<Self>) {
        if self.size != HostSize::Dock || width < 1.0 || height < 1.0 || self.dock_fit == Some((width, height)) {
            return;
        }
        // Players and pictures reach the panel's edges as stills do; text keeps a margin.
        let edge = matches!(self.body, Body::Video(_) | Body::Audio(_) | Body::Compare(_) | Body::Mesh(_) | Body::Svg(_) | Body::Material(_) | Body::Splat(_));
        let inset = if edge { 0.0 } else { tk::space(tk::Space::M) * 2.0 };
        let w = (width - inset).max(1.0);
        self.frame.0 = w;
        // A clip or sound fills the stage: its controls sit on the stage's bottom edge, the same place for both.
        let stage = (height - self.strip_height()).max(1.0);
        let picture = (stage - video::transport_height()).max(48.0);
        let player = PlayerLayout { width: w, max_height: picture, zoom: 1.0, fill: None, stage: None };
        match &self.body {
            Body::Video(p) => p.update(cx, |p, cx| p.set_layout(PlayerLayout { stage: Some(stage), ..player }, cx)),
            Body::Compare(v) => {
                let rows = v.read(cx).rows_height();
                let stage = (height - rows).max(48.0);
                let player = PlayerLayout { max_height: stage, stage: Some(stage), ..player };
                v.update(cx, |v, cx| v.set_layout(player, cx));
            }
            Body::Audio(p) => p.update(cx, |p, cx| p.set_layout({
                let dock = AudioLayout::dock();
                // The waveform takes what the control rows leave, up to the dock's waveform height.
                let wave = (stage - p.overhead()).clamp(24.0, dock.wave_height);
                AudioLayout { width: w, wave_height: wave, stage: Some(stage), ..dock }
            }, cx)),
            Body::Still(v) => v.update(cx, |v, cx| v.set_layout(StillLayout { width: w, max_height: (height - tk::space(tk::Space::Xs) * 2.0).max(48.0), dock: true, fill: None }, cx)),
            Body::Mesh(v) => v.update(cx, |v, cx| v.set_layout(MeshLayout { width: w, max_height: stage, dock: true, fill: None }, cx)),
            Body::Svg(v) => v.update(cx, |v, cx| v.set_layout(SvgLayout { width: w, max_height: stage, dock: true, fill: None }, cx)),
            Body::Material(v) => v.update(cx, |v, cx| v.set_layout(MaterialLayout { width: w, max_height: stage, dock: true, fill: None }, cx)),
            Body::Splat(v) => v.update(cx, |v, cx| v.set_layout(MeshLayout { width: w, max_height: stage, dock: true, fill: None }, cx)),
            Body::Live(_) | Body::Empty => return,
        }
        self.dock_fit = Some((width, height));
    }

    /// A node-body slot.
    pub fn node() -> Self {
        Self::new(HostSize::Node)
    }

    /// A dock-size viewer.
    pub fn dock() -> Self {
        Self::new(HostSize::Dock)
    }

    /// Lay out at `width` (design px), and at the whole `height` when the node was sized by hand:
    /// the picture (or text, waveform, compare pictures) takes what the loader row, captions and
    /// transport leave, letterboxed. `None`: the height follows the files.
    pub fn set_frame(&mut self, width: f32, height: Option<f32>, cx: &mut Context<Self>) {
        if self.frame != (width, height) {
            self.frame = (width, height);
            self.push_frame(cx);
            cx.notify();
        }
    }

    /// The width the host lays out at.
    pub fn width(&self) -> f32 {
        self.frame.0
    }

    /// Height of everything but the picture (loader row, strip, captions, transport, compare rows):
    /// a hand-set height must leave room for these and a picture.
    pub fn overhead(&self, cx: &App) -> f32 {
        let body = match &self.body {
            Body::Still(v) => v.read(cx).overhead(),
            Body::Video(_) => super::video::transport_height(),
            Body::Audio(p) => p.read(cx).overhead(),
            Body::Compare(v) => v.read(cx).overhead(),
            Body::Mesh(v) => v.read(cx).overhead(),
            Body::Svg(v) => v.read(cx).overhead(),
            Body::Material(v) => v.read(cx).overhead(),
            Body::Splat(v) => v.read(cx).overhead(),
            Body::Live(_) | Body::Empty => 0.0,
        };
        self.chrome_height() + self.strip_height() + body
    }

    fn chrome_height(&self) -> f32 {
        self.loader.as_ref().map_or(0.0, |l| chrome::height(l, !self.sources.is_empty()))
    }

    /// The body's share of a hand-set height.
    fn body_fill(&self) -> Option<f32> {
        self.frame.1.map(|h| h - self.chrome_height() - self.strip_height())
    }

    /// Hand the frame to the entity in the body (a new body starts at the host size's defaults).
    fn push_frame(&mut self, cx: &mut Context<Self>) {
        let (width, fill) = (self.frame.0, self.body_fill());
        match &self.body {
            Body::Still(v) => v.update(cx, |v, cx| v.set_frame(width, fill, cx)),
            Body::Video(p) => p.update(cx, |p, cx| p.set_frame(width, fill, cx)),
            Body::Audio(p) => p.update(cx, |p, cx| p.set_frame(width, fill, cx)),
            Body::Compare(v) => v.update(cx, |v, cx| v.set_frame(width, fill, cx)),
            Body::Mesh(v) => v.update(cx, |v, cx| v.set_frame(width, fill, cx)),
            Body::Svg(v) => v.update(cx, |v, cx| v.set_frame(width, fill, cx)),
            Body::Material(v) => v.update(cx, |v, cx| v.set_frame(width, fill, cx)),
            Body::Splat(v) => v.update(cx, |v, cx| v.set_frame(width, fill, cx)),
            Body::Live(l) => {
                if let Some(p) = &l.player {
                    p.update(cx, |p, cx| p.set_frame(width, None, cx));
                }
            }
            Body::Empty => {}
        }
    }

    /// Show these output files (one viewer per kind: the first file's kind decides, files of
    /// another family are left out). An empty list clears the slot.
    pub fn set_sources(&mut self, sources: Vec<MediaSource>, cx: &mut Context<Self>) {
        let sources = body::same_family(sources);
        if sources == self.sources && !matches!(self.body, Body::Empty | Body::Compare(_)) {
            return;
        }
        self.sources = sources;
        self.selected = self.selected.min(self.sources.len().saturating_sub(1));
        self._forward = None;
        self.rebuild(cx);
    }

    /// A compare node: `a` and `b` are the node's two output lists, `mode` the value of its `mode`
    /// input. A video compare plays the first file of each side on one transport.
    pub fn set_compare(
        &mut self,
        a: Vec<MediaSource>,
        b: Vec<MediaSource>,
        media: CompareMedia,
        mode: CompareMode,
        cx: &mut Context<Self>,
    ) {
        self.sources.clear();
        self.dock_fit = None;
        let view = body::compare_view(&mut self.body, self.size, cx);
        let extra = self.row_extra.clone();
        view.update(cx, |v, cx| v.set_row_extra(extra, cx));
        match media {
            CompareMedia::Image => view.update(cx, |v, cx| v.set_images(a, b, mode, cx)),
            CompareMedia::Video => match (body::video_source(a.first()), body::video_source(b.first())) {
                (Some(a), Some(b)) => view.update(cx, |v, cx| v.set_videos(a, b, mode, cx)),
                _ => {
                    self.body = Body::Empty;
                    cx.notify();
                    return;
                }
            },
            CompareMedia::Audio => match (a.first(), b.first()) {
                (Some(a), Some(b)) => view.update(cx, |v, cx| v.set_audios(&a.path, &b.path, cx)),
                _ => {
                    self.body = Body::Empty;
                    cx.notify();
                    return;
                }
            },
        }
        self._forward = Some(cx.subscribe(&view, |_, _, event: &MediaEvent, cx| cx.emit(event.clone())));
        self.apply(cx);
        cx.notify();
    }

    /// Set the compare mode from the node's `mode` input (no event).
    pub fn set_mode(&mut self, mode: CompareMode, cx: &mut Context<Self>) {
        if let Body::Compare(view) = &self.body {
            view.update(cx, |v, cx| v.set_mode(mode, cx));
        }
    }

    /// A loader widget (`video`, `audio`, `text_file`): preview `path` (none: a drop zone) and offer
    /// pick and drop. `kind` is the family the widget accepts, `extensions` narrows text files.
    pub fn set_input_file(
        &mut self,
        path: Option<PathBuf>,
        kind: MediaKind,
        extensions: Vec<String>,
        cx: &mut Context<Self>,
    ) {
        let loader = self
            .loader
            .get_or_insert_with(|| Loader::new(kind, extensions.clone()));
        loader.kind = kind;
        loader.extensions = extensions;
        loader.path = path.clone();
        let sources = path.map(MediaSource::from_path).into_iter().collect();
        self.set_sources(sources, cx);
        self.push_frame(cx);
        cx.notify();
    }

    /// The sibling `start_frame` / `frame_count` / `every_nth` inputs of a video loader.
    pub fn set_frame_range(&mut self, range: Option<FrameRange>, cx: &mut Context<Self>) {
        if let Some(loader) = &mut self.loader {
            loader.range = range;
            self.push_frame(cx);
            cx.notify();
        }
    }

    /// The region an audio body shows from the node's inputs (`TimeRange` hint or `AudioRange` view),
    /// in seconds, and the tempo it snaps to; dragging a region emits `MediaEvent::RangeChanged`.
    pub fn set_audio_region(&mut self, region: Option<(f64, f64)>, bpm: Option<f64>, cx: &mut Context<Self>) {
        if let Body::Audio(p) = &self.body {
            p.update(cx, |p, cx| {
                p.set_region(region, cx);
                p.set_bpm(bpm, cx);
            });
        }
    }

    /// A streamed preview of the node's sound while it runs: `samples` are the interleaved float
    /// samples received so far (`channels` wide at `rate`); only the part past what the player has is
    /// appended. A file that arrives later replaces the stream at the same position.
    pub fn set_stream(&mut self, rate: u32, channels: u16, samples: &[f32], cx: &mut Context<Self>) {
        let player = self.stream_player(rate, channels, samples, cx);
        if !matches!(self.body, Body::Audio(_)) {
            self.body = Body::Audio(player);
            self.apply(cx);
        }
        cx.notify();
    }

    /// What the node has streamed by now, when that is more than a sound. Files that arrive later replace it.
    pub fn set_live(&mut self, parts: &LiveParts, cx: &mut Context<Self>) {
        let player = parts.sound.map(|(rate, channels, samples)| self.stream_player(rate, channels, samples, cx));
        if !matches!(self.body, Body::Live(_)) {
            self.sources.clear();
            self.loader = None;
            self.body = Body::Live(Live::default());
        }
        if let Body::Live(live) = &mut self.body {
            live.set(parts);
            live.player = player;
        }
        self.apply(cx);
        cx.notify();
    }

    /// The player that shows a streamed sound, a new one unless the body has it, filled up to `samples`.
    fn stream_player(&mut self, rate: u32, channels: u16, samples: &[f32], cx: &mut Context<Self>) -> Entity<AudioPlayer> {
        let shown = match &self.body {
            Body::Audio(p) if p.read(cx).is_streaming() => Some(p.clone()),
            Body::Live(l) => l.player.clone(),
            _ => None,
        };
        let channels = channels.max(1);
        let held = |p: &Entity<AudioPlayer>, cx: &App| p.read(cx).pcm().map_or(0, |p| p.frames()) * usize::from(channels);
        // Fewer samples than it has: the node started over.
        let player = shown.filter(|p| held(p, cx) <= samples.len()).unwrap_or_else(|| {
            self.sources.clear();
            self.loader = None;
            self.body = Body::Empty;
            let player = cx.new(|cx| AudioPlayer::new(self.size.audio(), cx));
            player.update(cx, |p, cx| p.begin_stream(rate, channels, cx));
            self._forward = Some(cx.subscribe(&player, |_, _, event: &MediaEvent, cx| cx.emit(event.clone())));
            player
        });
        let have = held(&player, cx);
        if samples.len() > have {
            player.update(cx, |p, cx| p.push_stream(&samples[have..], usize::from(channels), cx));
        }
        player
    }

    /// A stems view: one lane per sound (the node's audio outputs that have a file), on one clock,
    /// with solo, mute and gain; "Apply" emits `MediaEvent::ApplyStems`. The same lanes again change
    /// nothing (the mix state stays).
    pub fn set_stems(&mut self, lanes: Vec<(StemLane, PathBuf)>, cx: &mut Context<Self>) {
        self.sources.clear();
        self.loader = None;
        self.dock_fit = None;
        let player = match &self.body {
            Body::Audio(p) if p.read(cx).is_stems() => p.clone(),
            _ => {
                let player = cx.new(|cx| super::audio::AudioPlayer::new(self.size.audio(), cx));
                self.body = Body::Audio(player.clone());
                self._forward = Some(cx.subscribe(&player, |_, _, event: &MediaEvent, cx| cx.emit(event.clone())));
                player
            }
        };
        player.update(cx, |p, cx| p.set_stems(lanes, cx));
        self.apply(cx);
        cx.notify();
    }

    /// The clips a `PlaceAt` node puts on the stems, for the read-only lane.
    pub fn set_placed(&mut self, placed: Vec<PlacedClip>, cx: &mut Context<Self>) {
        if let Body::Audio(p) = &self.body {
            p.update(cx, |p, cx| p.set_placed(placed, cx));
            cx.notify();
        }
    }

    /// Pick another item of a list (a strip for stills, a row of numbers for clips and sounds).
    pub fn select(&mut self, index: usize, cx: &mut Context<Self>) {
        if index >= self.sources.len() {
            return;
        }
        let same = index == self.selected;
        self.selected = index;
        match &self.body {
            // The strip of a still list has a selection of its own, which a press on it moves.
            Body::Still(v) => v.update(cx, |v, cx| v.select(index, cx)),
            _ if same => return,
            Body::Video(_) | Body::Audio(_) | Body::Mesh(_) | Body::Svg(_) | Body::Material(_) | Body::Splat(_) => self.rebuild(cx),
            _ => {}
        }
        cx.notify();
    }

    #[cfg(feature = "dev")]
    pub fn selected(&self) -> usize {
        self.selected
    }

    /// The file shown large, of a list the selected one.
    pub fn shown_path(&self, cx: &App) -> Option<std::path::PathBuf> {
        let at = match &self.body {
            Body::Still(v) => v.read(cx).selected(),
            _ => self.selected,
        };
        self.sources.get(at).map(|s| s.path.clone())
    }

    /// The picture a list of stills shows large.
    #[cfg(test)]
    pub fn shown_still(&self, cx: &App) -> Option<usize> {
        match &self.body {
            Body::Still(v) => Some(v.read(cx).selected()),
            _ => None,
        }
    }

    #[cfg(feature = "dev")]
    pub fn len(&self) -> usize {
        self.sources.len()
    }

    pub fn is_empty(&self) -> bool {
        self.sources.is_empty()
    }

    /// Space: plays or pauses the clip, sound or pair shown. False when nothing here plays.
    pub fn toggle_play(&mut self, cx: &mut Context<Self>) -> bool {
        match &self.body {
            Body::Video(p) => p.update(cx, |p, cx| p.toggle(cx)),
            Body::Audio(p) => p.update(cx, |p, cx| p.toggle(cx)),
            Body::Compare(v) => return v.update(cx, |v, cx| v.toggle_play(cx)),
            _ => return false,
        }
        true
    }

    /// F: a model, splat, material or drawing as it was at first, the whole of a sound.
    pub fn reset_view(&mut self, cx: &mut Context<Self>) {
        match &self.body {
            Body::Mesh(v) => v.update(cx, |v, cx| v.reset(cx)),
            Body::Svg(v) => v.update(cx, |v, cx| v.fit(cx)),
            Body::Material(v) => v.update(cx, |v, cx| v.reset(cx)),
            Body::Splat(v) => v.update(cx, |v, cx| v.reset(cx)),
            Body::Audio(p) => p.update(cx, |p, cx| p.fit(cx)),
            _ => {}
        }
    }

    /// 1: a drawing at its own size.
    pub fn actual_size(&mut self, cx: &mut Context<Self>) {
        if let Body::Svg(v) = &self.body {
            v.update(cx, |v, cx| v.actual_size(cx));
        }
    }

    /// Whether somebody is watching, listening or looking closely: something plays, or a view was turned, moved or
    /// zoomed.
    pub fn busy(&self, cx: &App) -> bool {
        match &self.body {
            Body::Video(p) => p.read(cx).plays(),
            Body::Audio(p) => p.read(cx).plays(),
            Body::Mesh(v) => v.read(cx).moved(),
            Body::Svg(v) => v.read(cx).moved(),
            Body::Material(v) => v.read(cx).moved(),
            Body::Splat(v) => v.read(cx).moved(),
            _ => false,
        }
    }

    /// Level of detail from the canvas: a full player only at `Full`, the still frame at `Compact`,
    /// a plain box at `Silhouette`.
    pub fn set_lod(&mut self, lod: Lod, cx: &mut Context<Self>) {
        if self.lod != lod {
            self.lod = lod;
            self.apply(cx);
            cx.notify();
        }
    }

    /// Culled or hidden slots pause their players and give textures back.
    pub fn set_visible(&mut self, visible: bool, cx: &mut Context<Self>) {
        if self.visible != visible {
            self.visible = visible;
            self.apply(cx);
            cx.notify();
        }
    }

    #[cfg(feature = "dev")]
    pub fn visible(&self) -> bool {
        self.visible
    }

    /// Height in design px at `width`, from tokens and file metadata only. Independent of the
    /// level of detail, so the node does not change size while zooming.
    pub fn preferred_height(&self, width: f32, cx: &App) -> f32 {
        self.chrome_height() + self.body_height(width, cx) + self.strip_height()
    }

    /// Textures held now (for readings): stills and compare pictures.
    #[cfg(feature = "dev")]
    pub fn held_textures(&self, cx: &App) -> usize {
        match &self.body {
            Body::Still(v) => {
                let (full, poster) = v.read(cx).held_textures();
                full + poster
            }
            Body::Compare(v) => v.read(cx).held_textures(),
            Body::Mesh(v) => v.read(cx).held_textures(),
            Body::Svg(v) => v.read(cx).held_textures(),
            Body::Material(v) => v.read(cx).held_textures(),
            Body::Splat(v) => v.read(cx).held_textures(),
            _ => 0,
        }
    }

    fn rebuild(&mut self, cx: &mut Context<Self>) {
        self.dock_fit = None;
        body::rebuild(self, cx);
        self._observe = match &self.body {
            Body::Video(p) => Some(cx.observe(p, |_, _, cx| cx.notify())),
            _ => None,
        };
        if let Body::Audio(p) = &self.body {
            self._forward = Some(cx.subscribe(p, |_, _, event: &MediaEvent, cx| cx.emit(event.clone())));
        }
        self.apply(cx);
        cx.notify();
    }

    /// Push the level of detail and visibility to the entity in the body.
    fn apply(&mut self, cx: &mut Context<Self>) {
        self.push_frame(cx);
        let (lod, visible) = (self.lod, self.visible);
        let live = visible && lod == Lod::Full;
        match &self.body {
            Body::Still(v) => v.update(cx, |v, cx| {
                v.set_lod(lod, cx);
                v.set_visible(visible, cx);
            }),
            Body::Compare(v) => v.update(cx, |v, cx| {
                v.set_lod(lod, cx);
                v.set_visible(visible, cx);
            }),
            Body::Video(v) => v.update(cx, |v, cx| v.set_visible(live, cx)),
            Body::Audio(v) => v.update(cx, |v, cx| v.set_visible(live, cx)),
            Body::Mesh(v) => v.update(cx, |v, cx| {
                v.set_lod(lod, cx);
                v.set_visible(visible, cx);
            }),
            Body::Svg(v) => v.update(cx, |v, cx| {
                v.set_lod(lod, cx);
                v.set_visible(visible, cx);
            }),
            Body::Material(v) => v.update(cx, |v, cx| {
                v.set_lod(lod, cx);
                v.set_visible(visible, cx);
            }),
            Body::Splat(v) => v.update(cx, |v, cx| {
                v.set_lod(lod, cx);
                v.set_visible(visible, cx);
            }),
            Body::Live(l) => {
                if let Some(p) = &l.player {
                    p.update(cx, |p, cx| p.set_visible(live, cx));
                }
            }
            Body::Empty => {}
        }
    }

}

#[cfg(test)]
mod tests {
    // By name: gpui's own `test` attribute comes with a glob import.
    use super::MediaHost;
    use crate::media::MediaSource;
    use gpui_kit::{AppContext as _, Bounds, IntoElement as _, Pixels, TestAppContext, point, px, size};

    fn near(a: Pixels, b: Pixels) -> bool {
        (f32::from(a) - f32::from(b)).abs() < 1.5
    }

    /// In the Outputs viewer a sound's waveform is centred and a clip's, a mesh's and a drawing's picture too, with the
    /// control rows on the viewer's bottom edge, the same place for all, at every height and width.
    #[gpui_kit::test]
    fn the_controls_sit_on_the_bottom_edge(cx: &mut TestAppContext) {
        cx.update(|cx| {
            gpui_kit::init(cx);
            crate::theme::apply(cx);
        });
        let cx = cx.add_empty_window();
        let mut bottoms = Vec::new();
        for (file, controls, content, inner) in [("sound.wav", "audio-controls", "audio-sound", "audio-wave"), ("clip.mp4", "video-controls", "video-picture", "video-frame"), ("model.glb", "mesh-controls", "mesh-picture", "mesh-picture"), ("scan.ply", "splat-controls", "splat-picture", "splat-picture"), ("mark.svg", "svg-controls", "svg-picture", "svg-picture")] {
            for (w, h) in [(300.0, 240.0), (300.0, 480.0), (300.0, 900.0), (900.0, 480.0), (900.0, 1000.0)] {
                let host = cx.update(|_, cx| cx.new(|_| MediaHost::dock()));
                cx.update(|_, cx| {
                    host.update(cx, |m, cx| {
                        let path = std::env::temp_dir().join("graft-u1-missing").join(file);
                        // A missing .ply has no header to tell: the record's mime says it is a splat.
                        let source = if file.ends_with(".ply") { MediaSource::new(path, crate::media::splat::MIME, serde_json::Value::Null) } else { MediaSource::from_path(path) };
                        m.set_sources(vec![source], cx);
                        m.fit_dock(w, h, cx);
                    })
                });
                let stage = Bounds::new(point(px(0.0), px(0.0)), size(px(w), px(h)));
                let drawn = host.clone();
                cx.draw(stage.origin, stage.size, move |_, _| drawn.into_any_element());
                let mut found = |name: &'static str| cx.debug_bounds(name).unwrap_or_else(|| panic!("{file} {w} x {h}: no {name}"));
                let (frame, rows, area, inside) = (found("media-host"), found(controls), found(content), found(inner));
                let tall = cx.update(|window, _| crate::theme::rem_of(h).to_pixels(window.rem_size()));
                assert!(near(frame.size.height, tall), "{file} {w} x {h}: the viewer is {:?} tall, not the stage's {tall:?}", frame.size.height);
                assert!(near(rows.bottom(), frame.bottom()), "{file} {w} x {h}: the controls end at {:?}, the viewer at {:?}", rows.bottom(), frame.bottom());
                assert!(near(area.top(), frame.top()) && near(area.bottom(), rows.top()), "{file} {w} x {h}: the content area {area:?} is not above the controls {rows:?}");
                let (above, below) = (inside.top() - area.top(), area.bottom() - inside.bottom());
                assert!(near(above, below) || (above <= px(1.0) && below <= px(1.0)), "{file} {w} x {h}: not centred, {above:?} above and {below:?} below");
                bottoms.push((w, h, f32::from(rows.bottom() - frame.bottom())));
            }
        }
        let kinds: Vec<_> = bottoms.chunks(bottoms.len() / 5).collect();
        assert!(kinds.iter().all(|k| *k == kinds[0]), "the controls sit in the same place for a sound, a clip, a mesh, a splat and a drawing: {kinds:?}");
    }
}
