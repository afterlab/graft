//! The node-body media slot and the dock viewer (contract control-media.md §6, §10): one entity per
//! node that shows what its outputs hold (a still viewer, a video player, an audio player or a
//! compare view), or the file a loader widget points at, with pick and drop. The host never reads
//! layout back: heights come from tokens and file metadata through [`MediaHost::preferred_height`].
//!
//! `NodeMedia` and `MediaViewer` are the same host at the two sizes (a card's width and the dock's).

mod body;
mod chrome;
mod loader;

use std::path::PathBuf;

use gpui_kit::*;

use self::{body::Body, loader::Loader};
pub use self::loader::FrameRange;
use super::{
    CompareMedia, CompareMode, MediaEvent, MediaKind, MediaSource,
    audio::AudioLayout,
    stems::{PlacedClip, StemLane},
    video::{self, PlayerLayout},
};
use crate::canvas::viewport::Lod;
use graft_tokens as tk;
use crate::media::still::StillLayout;
use crate::media::mesh::MeshLayout;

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
        }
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
        let inset = tk::space(tk::Space::M) * 2.0;
        let w = (width - inset).max(1.0);
        let strip = if self.sources.len() > 1 { tk::size(tk::Size::NodeControl) + tk::space(tk::Space::Xs) * 2.0 } else { 0.0 };
        let picture = (height - video::transport_height() - tk::space(tk::Space::Xs) * 2.0 - strip).max(48.0);
        let player = PlayerLayout { width: w, max_height: picture, zoom: 1.0, fill: None };
        match &self.body {
            Body::Video(p) => p.update(cx, |p, cx| p.set_layout(player, cx)),
            Body::Compare(v) => {
                let rows = v.read(cx).rows_height();
                let player = PlayerLayout { max_height: (height - rows).max(48.0), ..player };
                v.update(cx, |v, cx| v.set_layout(player, cx));
            }
            Body::Audio(p) => p.update(cx, |p, cx| p.set_layout({
                let dock = AudioLayout::dock();
                // The waveform leaves room for the transport row under it.
                let wave = (height - video::transport_height() - p.stems_height() - tk::space(tk::Space::Xs) * 2.0).clamp(24.0, dock.wave_height);
                AudioLayout { width: w, wave_height: wave, ..dock }
            }, cx)),
            Body::Still(v) => v.update(cx, |v, cx| v.set_layout(StillLayout { width: w, max_height: (height - tk::space(tk::Space::Xs) * 2.0).max(48.0), dock: true, fill: None }, cx)),
            Body::Mesh(v) => v.update(cx, |v, cx| v.set_layout(MeshLayout { width: w, max_height: (height - strip - tk::space(tk::Space::Xs) * 2.0).max(48.0), dock: true, fill: None }, cx)),
            Body::Empty => return,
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
            Body::Empty => 0.0,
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
        let player = match &self.body {
            Body::Audio(p) if p.read(cx).is_streaming() => p.clone(),
            _ => {
                self.sources.clear();
                self.loader = None;
                let player = cx.new(|cx| super::audio::AudioPlayer::new(self.size.audio(), cx));
                player.update(cx, |p, cx| p.begin_stream(rate, channels, cx));
                self.body = Body::Audio(player.clone());
                self._forward = Some(cx.subscribe(&player, |_, _, event: &MediaEvent, cx| cx.emit(event.clone())));
                self.apply(cx);
                player
            }
        };
        let have = player.read(cx).pcm().map_or(0, |p| p.frames()) * usize::from(channels.max(1));
        if samples.len() > have {
            let channels = usize::from(channels.max(1));
            player.update(cx, |p, cx| p.push_stream(&samples[have - have % channels..], channels, cx));
        }
        cx.notify();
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
        if index >= self.sources.len() || index == self.selected {
            return;
        }
        self.selected = index;
        match &self.body {
            Body::Still(v) => v.update(cx, |v, cx| v.select(index, cx)),
            Body::Video(_) | Body::Audio(_) | Body::Mesh(_) => self.rebuild(cx),
            _ => {}
        }
        cx.notify();
    }

    #[cfg(feature = "dev")]
    pub fn selected(&self) -> usize {
        self.selected
    }

    #[cfg(feature = "dev")]
    pub fn len(&self) -> usize {
        self.sources.len()
    }

    pub fn is_empty(&self) -> bool {
        self.sources.is_empty()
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
            Body::Empty => {}
        }
    }

}
