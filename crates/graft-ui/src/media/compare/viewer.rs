//! The compare view entity (contract §4.5, §10): two images (wipe, side by side, difference, onion skin)
//! or two videos on one transport (wipe, side by side). Decoding and the difference run on media
//! workers; textures are released with `drop_image` when replaced, hidden or at a coarse detail level.

use std::{path::Path, sync::Arc};

use gpui_kit::*;

use super::{
    diff::Gain,
    images::{self, DiffTex, ImagePair, Loaded},
    layout::{self, Row},
    mode::{CompareMedia, CompareMode},
    video::VideoPair,
};
use crate::canvas::viewport::Lod;
use crate::media::{
    MediaEvent, MediaSource,
    audio::{AudioLayout, AudioPlayer, audio_transport_height},
    still::image::Tex,
    video::{PlayerLayout, VideoSource},
    widgets::ScrubBounds,
};

/// What a pointer drag is moving.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Drag {
    Wipe,
    Onion,
    Scrub,
}

pub(super) enum Body {
    Empty,
    Images(ImagePair),
    Video(VideoPair),
    /// Both sounds in one player: one clock, A or B playing, both waveforms drawn.
    Audio(Entity<AudioPlayer>),
}

pub struct CompareView {
    pub(super) layout: PlayerLayout,
    pub(super) mode: CompareMode,
    /// The row of mode buttons under the picture (the dock viewer). A node's compare has none: its
    /// mode input picks the mode.
    pub(super) mode_bar: bool,
    /// Divider position, 0 (all B) to 1 (all A). View state, not document state.
    pub(super) wipe: f32,
    /// Opacity of B over A in the onion skin.
    pub(super) opacity: f32,
    pub(super) typing: super::opacity::OpacityField,
    pub(super) gain: Gain,
    pub(super) drag: Option<Drag>,
    visible: bool,
    lod: Lod,
    pub(super) body: Body,
    pub(super) video_aspect: f32,
    pub(super) retired: Vec<Arc<RenderImage>>,
    generation: u64,
    /// The picture box (wipe pointer maths) and the bar under it (opacity, video position).
    pub(super) picture_bounds: ScrubBounds,
    pub(super) bar_bounds: ScrubBounds,
    /// Controls a host adds at the end of the transport row (the Outputs viewer's menu button).
    pub(super) row_extra: Option<crate::media::RowExtra>,
    events: async_channel::Sender<Loaded>,
    _aspect_watch: Option<Subscription>,
    _listen: Task<()>,
    _release: Subscription,
}

impl EventEmitter<MediaEvent> for CompareView {}

impl CompareView {
    pub fn new(layout: PlayerLayout, cx: &mut Context<Self>) -> Self {
        let (events, rx) = async_channel::unbounded::<Loaded>();
        let listen = cx.spawn(async move |this, cx| {
            while let Ok(event) = rx.recv().await {
                if this.update(cx, |v, cx| v.on_event(event, cx)).is_err() {
                    break;
                }
            }
        });
        Self {
            layout,
            mode: CompareMode::Wipe,
            mode_bar: true,
            wipe: 0.5,
            opacity: 0.5,
            typing: super::opacity::OpacityField::new(cx),
            gain: Gain::X4,
            drag: None,
            visible: true,
            lod: Lod::Full,
            body: Body::Empty,
            video_aspect: 16.0 / 9.0,
            retired: Vec::new(),
            generation: 0,
            picture_bounds: ScrubBounds::default(),
            bar_bounds: ScrubBounds::default(),
            row_extra: None,
            events,
            _aspect_watch: None,
            _listen: listen,
            _release: cx.on_release(|v, cx| {
                v.release_images();
                for image in v.retired.drain(..) {
                    cx.drop_image(image, None);
                }
            }),
        }
    }

    pub fn media(&self) -> Option<CompareMedia> {
        match self.body {
            Body::Empty => None,
            Body::Images(_) => Some(CompareMedia::Image),
            Body::Video(_) => Some(CompareMedia::Video),
            Body::Audio(_) => Some(CompareMedia::Audio),
        }
    }

    /// Compare these images, pairing by batch index (the shorter list repeats its last item).
    pub fn set_images(
        &mut self,
        a: Vec<MediaSource>,
        b: Vec<MediaSource>,
        mode: CompareMode,
        cx: &mut Context<Self>,
    ) {
        self.reset();
        self.body = Body::Images(ImagePair::new(a, b));
        self.mode = mode;
        self.ensure_loaded();
        cx.notify();
    }

    /// Compare two clips on one transport; A gives the time and the sound.
    pub fn set_videos(
        &mut self,
        a: VideoSource,
        b: VideoSource,
        mode: CompareMode,
        cx: &mut Context<Self>,
    ) {
        self.reset();
        let pair = VideoPair::new(self.layout, (a, b), cx);
        self._aspect_watch = Some(cx.observe(&pair.a, |v, a, cx| {
            v.video_aspect = a.read(cx).aspect();
            cx.notify();
        }));
        self.body = Body::Video(pair);
        self.mode = clamp_mode(mode, CompareMedia::Video);
        let active = self.active();
        if let Body::Video(pair) = &self.body {
            pair.set_visible(active, cx);
        }
        cx.notify();
    }

    /// Compare two sounds on one clock (A plays first; the A/B buttons switch at the same position).
    pub fn set_audios(&mut self, a: &Path, b: &Path, cx: &mut Context<Self>) {
        self.reset();
        let layout = self.audio_layout();
        let player = cx.new(|cx| {
            let mut p = AudioPlayer::new(layout, cx);
            p.set_pair(a, b, cx);
            p
        });
        let extra = self.row_extra.clone();
        player.update(cx, |p, cx| p.set_row_extra(extra, cx));
        player.update(cx, |p, cx| p.set_visible(self.active(), cx));
        self.body = Body::Audio(player);
        cx.notify();
    }

    /// The audio player's layout: the view's width, half the picture height for the two lanes.
    fn audio_layout(&self) -> AudioLayout {
        AudioLayout {
            width: self.layout.width,
            wave_height: (self.layout.max_height / 2.0)
                .min(self.layout.max_height - super::super::audio::audio_transport_height())
                .max(graft_tokens::size(graft_tokens::Size::NodeControl)),
            zoom: self.layout.zoom,
            fill: self.layout.fill,
            // In the Outputs viewer the pair fills the stage as a single sound does.
            stage: self.layout.stage,
        }
    }

    /// Controls added at the end of the transport row (the audio player's, or the clip pair's).
    pub fn set_row_extra(&mut self, extra: Option<crate::media::RowExtra>, cx: &mut Context<Self>) {
        self.row_extra = extra.clone();
        if let Body::Audio(player) = &self.body {
            player.update(cx, |p, cx| p.set_row_extra(extra, cx));
        }
        cx.notify();
    }

    /// Set the mode from outside (a `SetInput` on the node's `mode` input): no event.
    pub fn set_mode(&mut self, mode: CompareMode, cx: &mut Context<Self>) {
        let mode = self.media().map_or(mode, |m| clamp_mode(mode, m));
        if self.mode != mode {
            self.mode = mode;
            self.ensure_loaded();
            cx.notify();
        }
    }

    /// Plays or pauses the pair on its one clock; false for pictures.
    pub fn toggle_play(&mut self, cx: &mut Context<Self>) -> bool {
        match &self.body {
            Body::Video(pair) => pair.toggle(cx),
            Body::Audio(player) => player.update(cx, |p, cx| p.toggle(cx)),
            Body::Images(_) | Body::Empty => return false,
        }
        true
    }

    /// The user's pick in the mode switcher: set it and tell the host.
    pub(super) fn pick_mode(&mut self, mode: CompareMode, cx: &mut Context<Self>) {
        if self.mode != mode {
            self.set_mode(mode, cx);
            cx.emit(MediaEvent::ModeChanged(self.mode));
        }
    }

    pub(super) fn sync_video(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Body::Video(pair) = &mut self.body {
            pair.sync(window, cx);
        }
    }

    /// For logs: the shared time, the frames on screen (A, B) and whether the clock runs; videos only.
    #[cfg(feature = "dev")]
    pub fn video_readout(&self, cx: &App) -> Option<(f64, Option<u64>, Option<u64>, bool)> {
        let Body::Video(pair) = &self.body else {
            return None;
        };
        let (a, b) = pair.frames(cx);
        Some((pair.time(cx).0, a, b, pair.playing(cx)))
    }

    #[cfg(feature = "dev")]
    pub fn mode(&self) -> CompareMode {
        self.mode
    }

    /// Start both clips (video compare only).
    #[cfg(feature = "dev")]
    pub fn play(&mut self, cx: &mut Context<Self>) {
        if let Body::Video(pair) = &self.body {
            pair.play(cx);
        }
    }

    #[cfg(feature = "dev")]
    pub fn set_wipe(&mut self, position: f32, cx: &mut Context<Self>) {
        self.wipe = position.clamp(0.0, 1.0);
        cx.notify();
    }

    #[cfg(feature = "dev")]
    pub fn wipe_position(&self) -> f32 {
        self.wipe
    }

    #[cfg(feature = "dev")]
    pub fn opacity(&self) -> f32 {
        self.opacity
    }

    #[cfg(feature = "dev")]
    pub fn gain(&self) -> Gain {
        self.gain
    }

    pub(super) fn set_gain(&mut self, gain: Gain, cx: &mut Context<Self>) {
        if self.gain != gain {
            self.gain = gain;
            self.ensure_loaded();
            cx.notify();
        }
    }

    pub fn set_layout(&mut self, layout: PlayerLayout, cx: &mut Context<Self>) {
        self.layout = layout;
        if let Body::Video(pair) = &self.body {
            pair.set_layout(
                PlayerLayout {
                    fill: None,
                    stage: None,
                    ..layout
                },
                cx,
            );
        }
        if let Body::Audio(player) = &self.body {
            let audio = self.audio_layout();
            player.update(cx, |p, cx| p.set_layout(audio, cx));
        }
        cx.notify();
    }

    /// The width and the hand-set whole height (`PlayerLayout::fill`) the view lays out at.
    pub fn set_frame(&mut self, width: f32, fill: Option<f32>, cx: &mut Context<Self>) {
        if self.layout.width != width || self.layout.fill != fill {
            let layout = PlayerLayout {
                width,
                fill,
                ..self.layout
            };
            self.set_layout(layout, cx);
        }
    }

    /// Show or hide the row of mode buttons.
    pub fn set_mode_bar(&mut self, shown: bool, cx: &mut Context<Self>) {
        if self.mode_bar != shown {
            self.mode_bar = shown;
            cx.notify();
        }
    }

    /// Height of the rows under the picture.
    pub fn overhead(&self) -> f32 {
        if let Body::Audio(_) = self.body {
            return audio_transport_height();
        }
        layout::rows_height(&self.rows())
    }

    pub fn set_lod(&mut self, lod: Lod, cx: &mut Context<Self>) {
        if self.lod != lod {
            self.lod = lod;
            self.activity_changed(cx);
        }
    }

    /// Hidden or culled views give their textures back and pause their players.
    pub fn set_visible(&mut self, visible: bool, cx: &mut Context<Self>) {
        if self.visible != visible {
            self.visible = visible;
            self.activity_changed(cx);
        }
    }

    #[cfg(feature = "dev")]
    pub fn visible(&self) -> bool {
        self.visible
    }

    /// Only a visible view at full detail holds textures and runs players.
    pub(super) fn active(&self) -> bool {
        self.visible && self.lod == Lod::Full
    }

    /// A visible compare at compact detail draws its pictures without controls: an image pair
    /// keeps its two textures, a video pair shows the frames its paused players hold.
    pub(super) fn shows_picture(&self) -> bool {
        self.active()
            || (self.visible && self.lod == Lod::Compact && !matches!(self.body, Body::Empty))
    }

    fn activity_changed(&mut self, cx: &mut Context<Self>) {
        let active = self.active();
        if let Body::Video(pair) = &self.body {
            pair.set_visible(active, cx);
        }
        if let Body::Audio(player) = &self.body {
            player.update(cx, |p, cx| p.set_visible(active, cx));
        }
        self.ensure_loaded();
        cx.notify();
    }

    /// Pair `index` of a batch.
    pub fn select(&mut self, index: usize, cx: &mut Context<Self>) {
        let Body::Images(pair) = &mut self.body else {
            return;
        };
        if pair.select(index) {
            self.generation += 1;
            self.release_images();
            if let Body::Images(pair) = &mut self.body {
                self.retired.extend(pair.take_posters());
            }
            self.ensure_loaded();
            cx.notify();
        }
    }

    #[cfg(feature = "dev")]
    pub fn selected(&self) -> usize {
        match &self.body {
            Body::Images(pair) => pair.index,
            _ => 0,
        }
    }

    /// Textures held now (the two pictures and the difference); players hold their own frames.
    #[cfg(feature = "dev")]
    pub fn held_textures(&self) -> usize {
        match &self.body {
            Body::Images(pair) => pair.held(),
            _ => 0,
        }
    }

    /// Height in design px at `width`, from tokens and file metadata.
    pub fn preferred_height(&self, width: f32) -> f32 {
        if let Body::Audio(_) = self.body {
            let audio = self.audio_layout();
            return audio
                .fill
                .unwrap_or(audio.wave_height + audio_transport_height());
        }
        let (_, picture) = self.picture_size(width);
        picture + layout::rows_height(&self.rows())
    }

    /// The box one picture occupies and the height of the picture area, at `width`.
    pub(super) fn picture_size(&self, width: f32) -> ((f32, f32), f32) {
        let aspect = match &self.body {
            Body::Images(pair) => {
                let (w, h) = pair.union();
                w as f32 / h as f32
            }
            Body::Video(_) => self.video_aspect,
            Body::Audio(_) | Body::Empty => 16.0 / 9.0,
        };
        let avail = if self.mode == CompareMode::SideBySide {
            (width - layout::gap()) / 2.0
        } else {
            width
        };
        // A hand-set height: the picture area is what the rows leave, each picture letterboxed in it.
        if let Some(total) = self.layout.fill {
            let area =
                (total - self.overhead()).max(graft_tokens::size(graft_tokens::Size::NodeControl));
            return (layout::fit(aspect, avail, area), area);
        }
        let (w, h) = layout::fit(aspect, avail, self.layout.max_height);
        ((w, h), h)
    }

    /// Height in design px of the rows under the picture (modes, scrub, transport, opacity...).
    pub fn rows_height(&self) -> f32 {
        layout::rows_height(&self.rows())
    }

    /// The rows under the picture for the current media and mode.
    pub(super) fn rows(&self) -> Vec<Row> {
        match &self.body {
            Body::Empty | Body::Audio(_) => Vec::new(),
            Body::Images(pair) => {
                let mut rows: Vec<Row> = self.mode_bar.then_some(Row::Modes).into_iter().collect();
                if pair.len() > 1 {
                    rows.push(Row::Batch);
                }
                match self.mode {
                    CompareMode::Difference => rows.extend([Row::Gain, Row::Stats]),
                    CompareMode::Onion => rows.push(Row::Opacity),
                    _ => {}
                }
                if pair.mismatch().is_some() {
                    rows.push(Row::Mismatch);
                }
                rows
            }
            Body::Video(_) => self
                .mode_bar
                .then_some(Row::Modes)
                .into_iter()
                .chain([Row::Scrub, Row::Transport])
                .collect(),
        }
    }

    pub(super) fn drag_to(&mut self, kind: Drag, fraction: f32, cx: &mut Context<Self>) {
        match kind {
            Drag::Wipe => self.wipe = fraction,
            Drag::Onion => self.opacity = fraction,
            Drag::Scrub => {
                if let Body::Video(pair) = &self.body {
                    pair.scrub(fraction, cx);
                }
            }
        }
        cx.notify();
    }

    pub(super) fn drag_end(&mut self, cx: &mut Context<Self>) {
        if self.drag.take() == Some(Drag::Scrub)
            && let Body::Video(pair) = &self.body
        {
            pair.scrub_end(cx);
        }
        cx.notify();
    }

    fn reset(&mut self) {
        self.generation += 1;
        self.release_images();
        self.drag = None;
        self.body = Body::Empty;
    }

    /// Move every texture the body holds to the retire list (dropped at the next render).
    fn release_images(&mut self) {
        if let Body::Images(pair) = &mut self.body {
            self.retired.extend(pair.take_images());
        }
    }

    /// Request what the mode and activity need; release what they do not.
    fn ensure_loaded(&mut self) {
        let (active, mode, gain, generation) =
            (self.shows_picture(), self.mode, self.gain, self.generation);
        let Body::Images(pair) = &mut self.body else {
            return;
        };
        if !active {
            self.retired.extend(pair.take_images());
            return;
        }
        if pair.is_empty() {
            return;
        }
        if !pair.ready()
            && !pair.loading
            && pair.error.is_none()
            && let Some(paths) = pair.paths()
        {
            pair.loading = true;
            images::request_pair(self.events.clone(), generation, pair.index, paths);
        }
        let stale = pair.diff.as_ref().map(|d| d.gain) != Some(gain);
        if mode == CompareMode::Difference
            && pair.ready()
            && stale
            && !pair.diff_busy
            && let [Some(a), Some(b)] = &pair.tex
        {
            pair.diff_busy = true;
            images::request_diff(
                self.events.clone(),
                generation,
                pair.index,
                gain,
                (a.image.clone(), b.image.clone()),
            );
        }
    }

    fn on_event(&mut self, event: Loaded, cx: &mut Context<Self>) {
        let generation = self.generation;
        let Body::Images(pair) = &mut self.body else {
            return;
        };
        match event {
            Loaded::Pair {
                generation: g,
                index,
                result,
            } if g == generation && index == pair.index => {
                pair.loading = false;
                match result {
                    Ok(p) => {
                        pair.tex = [Some(Tex::new(p.full.0)), Some(Tex::new(p.full.1))];
                        pair.poster = [Some(Tex::new(p.posters.0)), Some(Tex::new(p.posters.1))];
                    }
                    Err(e) => {
                        pair.error = Some(e.clone());
                        cx.emit(MediaEvent::Error(e));
                    }
                }
            }
            Loaded::Diff {
                generation: g,
                index,
                gain,
                result,
            } if g == generation && index == pair.index => {
                pair.diff_busy = false;
                match result {
                    Ok((decoded, stats)) => {
                        let image = Tex::new(decoded).image;
                        if let Some(old) = pair.diff.replace(DiffTex { gain, image, stats }) {
                            self.retired.push(old.image);
                        }
                    }
                    Err(e) => pair.error = Some(e),
                }
            }
            Loaded::Diff { .. } => pair.diff_busy = false,
            _ => return,
        }
        self.ensure_loaded();
        cx.notify();
    }
}

fn clamp_mode(mode: CompareMode, media: CompareMedia) -> CompareMode {
    if media.modes().contains(&mode) {
        mode
    } else {
        CompareMode::Wipe
    }
}
