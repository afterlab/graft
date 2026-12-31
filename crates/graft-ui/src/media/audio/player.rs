//! The audio player entity: decode, summary and loudness on a media worker, the position clock (the
//! audio output when it can start, the wall clock otherwise), play / pause / seek / scrub, zoom and pan
//! of the visible range, a selected region (drag on the ruler, handles, beat snap when the tempo is
//! known) that loops when looping is on, an A/B pair of sounds played on one clock (an instant toggle
//! at the same position, optionally loudness matched), and a streamed preview that grows as chunks
//! arrive. The element is in `view.rs`.

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use gpui_kit::*;
use graft_tokens as tk;

#[cfg(feature = "dev")]
use super::output::DeliveryStats;
use super::{
    decode::decode_file,
    loudness::Loudness,
    pcm::{MAX_DECODE_S, Pcm, PcmStream},
    spectrum::{self, SpectrumRequest},
    summary::Summary,
};
use crate::media::{
    MediaError, MediaEvent, PlaybackClock, RowExtra,
    stems::{PlacedClip, StemLane},
    widgets::{ScrubBounds, same_extra},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioState {
    Loading,
    Ready,
    Playing,
    Paused,
    /// Reached the end without looping.
    Ended,
    Failed,
}

/// Where the player sits: its width, the waveform's height (design px) and the canvas zoom around it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudioLayout {
    pub width: f32,
    pub wave_height: f32,
    pub zoom: f32,
    /// The player's whole height when its node was sized by hand: the waveform takes what the
    /// transport leaves. `None`: `wave_height`.
    pub fill: Option<f32>,
    /// In a panel (the Outputs viewer): the whole height the player fills. The waveform is centred in
    /// what the control rows leave and the rows sit on the bottom edge. `None`: as tall as its parts.
    pub stage: Option<f32>,
}

impl AudioLayout {
    /// The node-body size: a card's width less its padding, a quarter of the preview height.
    pub fn node_body() -> Self {
        let inset = tk::space(tk::Space::S) * 2.0;
        Self {
            width: tk::size(tk::Size::NodeCardWidth) - inset,
            wave_height: tk::size(tk::Size::NodePreviewMax) / 4.0,
            zoom: 1.0,
            fill: None,
            stage: None,
        }
    }

    /// The dock size: the right dock's default width less its padding, half the preview height.
    pub fn dock() -> Self {
        let inset = tk::space(tk::Space::M) * 2.0;
        Self {
            width: crate::media::dock_width() - inset,
            wave_height: tk::size(tk::Size::NodePreviewMax) / 2.0,
            zoom: 1.0,
            fill: None,
            stage: None,
        }
    }
}

/// Shortest region a drag makes (seconds); a shorter drag is a click that seeks.
const MIN_REGION_S: f64 = 0.01;
/// Narrowest visible range (seconds) zooming in reaches.
const MIN_VIEW_S: f64 = 0.005;
/// Zoom step of the buttons and of one wheel notch.
pub(super) const ZOOM_STEP: f64 = 2.0;

type Decoded = Result<(Arc<Pcm>, Arc<Summary>, Arc<Loudness>), MediaError>;

enum Job {
    Decoded {
        generation: u64,
        side: usize,
        result: Decoded,
    },
    Spectrum {
        key: SpectrumKey,
        image: Option<Arc<RenderImage>>,
    },
}

/// What a spectrogram picture was made for.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct SpectrumKey {
    generation: u64,
    side: usize,
    frames: usize,
    req: SpectrumRequest,
}

/// One sound: what was decoded from its file (or streamed), with its summary and loudness.
#[derive(Clone, Default)]
pub(super) struct Track {
    pub(super) source: Option<PathBuf>,
    pub(super) pcm: Option<Arc<Pcm>>,
    pub(super) summary: Option<Arc<Summary>>,
    pub(super) loudness: Option<Arc<Loudness>>,
    pub(super) error: Option<String>,
}

impl Track {
    pub(super) fn duration(&self) -> f64 {
        self.pcm.as_ref().map_or(0.0, |p| p.duration_s())
    }

    fn lufs(&self) -> Option<f64> {
        let d = self.duration();
        self.loudness.as_ref().and_then(|l| l.integrated(0.0..d))
    }
}

/// What a pointer drag is moving.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Drag {
    /// Scrubbing the waveform; whether to resume playing at the end.
    Scrub { resume: bool },
    /// A new region from `anchor` (seconds); `before` comes back for a click.
    Select {
        anchor: f64,
        before: Option<(f64, f64)>,
        moved: bool,
    },
    /// One edge of the region (`start`: the left one).
    Edge { start: bool },
}

pub struct AudioPlayer {
    generation: u64,
    pub(super) state: AudioState,
    /// One sound, or the A and B sides of a compare.
    pub(super) tracks: Vec<Track>,
    /// The side that plays (and is drawn strong).
    pub(super) active: usize,
    /// A/B: match the louder side's integrated loudness to the quieter one.
    pub(super) loudness_match: bool,
    /// A streamed preview is filling track 0 (`true`: it will get more chunks).
    pub(super) streaming: bool,
    /// The sound of the streamed preview while it grows; track 0 shows its newest snapshot.
    stream: Option<PcmStream>,
    /// A stems view: one lane per track (solo, mute, gain), the tracks played as one mix. Empty otherwise.
    pub(super) stems: Vec<StemLane>,
    /// Clips a `PlaceAt` node puts on the stems (a read-only lane).
    pub(super) placed: Vec<PlacedClip>,
    pub(super) clock: PlaybackClock,
    pub(super) looping: bool,
    /// Visible seconds; `None`: the whole sound.
    pub(super) view: Option<(f64, f64)>,
    /// The selected region (seconds).
    pub(super) region: Option<(f64, f64)>,
    /// Tempo for beat snapping and the beat grid.
    pub(super) bpm: Option<f64>,
    pub(super) spectrogram: bool,
    pub(super) spectrum: Option<(SpectrumKey, Arc<RenderImage>)>,
    spectrum_pending: Option<SpectrumKey>,
    pub(super) retired: Vec<Arc<RenderImage>>,
    visible: bool,
    resume_when_visible: bool,
    want_play: bool,
    pub(super) drag: Option<Drag>,
    pub(super) scrub_bounds: ScrubBounds,
    pub(super) ruler_bounds: ScrubBounds,
    pub(super) layout: AudioLayout,
    /// Put at the end of the transport row (a panel's own button).
    pub(super) extra: Option<RowExtra>,
    events: async_channel::Sender<Job>,
    _listen: Task<()>,
    _release: Subscription,
}

impl EventEmitter<MediaEvent> for AudioPlayer {}

impl AudioPlayer {
    pub fn new(layout: AudioLayout, cx: &mut Context<Self>) -> Self {
        let (events, rx) = async_channel::unbounded::<Job>();
        let listen = cx.spawn(async move |this, cx| {
            while let Ok(job) = rx.recv().await {
                if this.update(cx, |p, cx| p.on_job(job, cx)).is_err() {
                    break;
                }
            }
        });
        Self {
            generation: 0,
            state: AudioState::Loading,
            tracks: vec![Track::default()],
            active: 0,
            loudness_match: false,
            streaming: false,
            stream: None,
            stems: Vec::new(),
            placed: Vec::new(),
            clock: PlaybackClock::new(),
            looping: false,
            view: None,
            region: None,
            bpm: None,
            spectrogram: false,
            spectrum: None,
            spectrum_pending: None,
            retired: Vec::new(),
            visible: true,
            resume_when_visible: false,
            want_play: false,
            drag: None,
            scrub_bounds: ScrubBounds::default(),
            ruler_bounds: ScrubBounds::default(),
            layout,
            extra: None,
            events,
            _listen: listen,
            _release: cx.on_release(|p, cx| {
                for image in p.retired.drain(..).chain(p.spectrum.take().map(|(_, i)| i)) {
                    cx.drop_image(image, None);
                }
            }),
        }
    }

    pub(super) fn decode(&self, side: usize, path: &Path) -> Result<(), MediaError> {
        let (generation, tx, path) = (self.generation, self.events.clone(), path.to_path_buf());
        crate::media::pool::run(move || {
            let result = decode_file(&path).map(|pcm| {
                let summary = Arc::new(Summary::build(&pcm));
                let loudness = Arc::new(Loudness::measure(&pcm));
                (Arc::new(pcm), summary, loudness)
            });
            let _ = tx.send_blocking(Job::Decoded {
                generation,
                side,
                result,
            });
        })
    }

    fn reset(&mut self, sides: usize) {
        self.clock.seek(0.0);
        self.clock.set_audio(None);
        self.generation += 1;
        self.tracks = vec![Track::default(); sides];
        self.active = 0;
        self.streaming = false;
        self.stream = None;
        self.stems.clear();
        self.view = None;
        self.state = AudioState::Loading;
        self.drop_spectrum();
    }

    /// Show `path`: decode it (bounded to [`MAX_DECODE_S`]) and summarise it off the UI thread. A
    /// streamed preview of the same sound keeps its position and keeps playing: the decode replaces
    /// it in place when it lands.
    pub fn set_source(&mut self, path: &Path, cx: &mut Context<Self>) {
        if self.streaming && self.tracks.len() == 1 {
            self.generation += 1;
            self.tracks[0].source = Some(path.to_path_buf());
        } else {
            self.reset(1);
            self.tracks[0].source = Some(path.to_path_buf());
        }
        if let Err(e) = self.decode(0, path) {
            self.fail(e.to_string());
        }
        cx.notify();
    }

    /// An A/B compare of two sounds on one clock: A plays first, [`Self::set_active`] switches.
    pub fn set_pair(&mut self, a: &Path, b: &Path, cx: &mut Context<Self>) {
        self.reset(2);
        for (side, path) in [a, b].into_iter().enumerate() {
            self.tracks[side].source = Some(path.to_path_buf());
            if let Err(e) = self.decode(side, path) {
                self.fail(e.to_string());
            }
        }
        cx.notify();
    }

    /// A stems view: one lane per `(lane, file)`, all on one clock and played as one mix. Solo, mute and
    /// gain are the lanes' (kept for a lane that is still there when the files change).
    pub fn set_stems(&mut self, lanes: Vec<(StemLane, PathBuf)>, cx: &mut Context<Self>) {
        let kept = std::mem::take(&mut self.stems);
        self.reset(lanes.len().max(1));
        for (side, (lane, path)) in lanes.iter().enumerate() {
            self.tracks[side].source = Some(path.clone());
            if let Err(e) = self.decode(side, path) {
                self.tracks[side].error = Some(e.to_string());
            }
            let old = kept.iter().find(|k| k.port == lane.port);
            self.stems
                .push(old.cloned().unwrap_or_else(|| lane.clone()));
        }
        if lanes.is_empty() {
            self.state = AudioState::Failed;
        }
        self.remix();
        cx.notify();
    }

    /// Start a streamed preview: chunks of `channels`-wide samples at `rate` follow
    /// ([`Self::push_stream`]); the final file ([`Self::set_source`]) replaces it.
    pub fn begin_stream(&mut self, rate: u32, channels: u16, cx: &mut Context<Self>) {
        self.reset(1);
        self.streaming = true;
        let stream = PcmStream::new(rate, channels);
        self.tracks[0].summary = Some(Arc::new(Summary::new()));
        self.tracks[0].pcm = Some(stream.snapshot());
        self.stream = Some(stream);
        self.state = AudioState::Ready;
        cx.notify();
    }

    /// Append a chunk of interleaved float samples to the streamed preview: what is there is shared, not
    /// copied, and the summary grows by the new cells only, and a playing output keeps playing (it was waiting at the end: it resumes).
    pub fn push_stream(&mut self, samples: &[f32], channels: usize, cx: &mut Context<Self>) {
        if !self.streaming {
            return;
        }
        let track = &mut self.tracks[0];
        let (Some(stream), Some(summary)) = (self.stream.as_mut(), track.summary.as_mut()) else {
            return;
        };
        stream.push_f32(samples, channels);
        let pcm = stream.snapshot();
        Arc::make_mut(summary).extend(&pcm);
        track.pcm = Some(pcm.clone());
        self.clock.swap_audio(pcm, 1.0);
        if std::mem::take(&mut self.want_play) {
            self.play(cx);
        }
        cx.notify();
    }

    /// Whether a streamed preview is showing.
    pub fn is_streaming(&self) -> bool {
        self.streaming
    }

    fn on_job(&mut self, job: Job, cx: &mut Context<Self>) {
        match job {
            Job::Decoded {
                generation,
                side,
                result,
            } if generation == self.generation => self.on_decoded(side, result, cx),
            Job::Spectrum { key, image } => {
                if self.spectrum_pending.as_ref() == Some(&key) {
                    self.spectrum_pending = None;
                }
                if let Some(image) = image {
                    if let Some((_, old)) = self.spectrum.replace((key, image)) {
                        self.retired.push(old);
                    }
                    cx.notify();
                }
            }
            Job::Decoded { .. } => {}
        }
    }

    fn on_decoded(&mut self, side: usize, result: Decoded, cx: &mut Context<Self>) {
        let Some(track) = self.tracks.get_mut(side) else {
            return;
        };
        if !self.stems.is_empty() {
            match result {
                Ok((pcm, summary, loudness)) => {
                    track.pcm = Some(pcm);
                    track.summary = Some(summary);
                    track.loudness = Some(loudness);
                    track.error = None;
                    self.remix();
                    if self.state == AudioState::Loading {
                        self.state = AudioState::Ready;
                    }
                    if std::mem::take(&mut self.want_play) {
                        self.play(cx);
                    }
                }
                Err(e) => {
                    track.error = Some(e.to_string());
                    let all_failed = self.tracks.iter().all(|t| t.error.is_some());
                    if all_failed {
                        self.fail(e.to_string());
                    }
                }
            }
            cx.notify();
            return;
        }
        match result {
            Ok((pcm, summary, loudness)) => {
                track.pcm = Some(pcm.clone());
                track.summary = Some(summary);
                track.loudness = Some(loudness);
                track.error = None;
                if side == self.active {
                    if std::mem::take(&mut self.streaming) {
                        self.stream = None;
                        // The finished file replaces the stream at the same time.
                        let gain = self.gain(side);
                        self.clock.swap_audio(pcm, gain);
                    } else {
                        self.clock.set_audio(Some(pcm));
                        let gain = self.gain(side);
                        if let Some(pcm) = self.tracks[side].pcm.clone() {
                            self.clock.swap_audio(pcm, gain);
                        }
                    }
                    if self.state == AudioState::Loading {
                        self.state = AudioState::Ready;
                    }
                    if std::mem::take(&mut self.want_play) {
                        self.play(cx);
                    }
                } else if self.loudness_match {
                    self.apply_gain();
                }
                self.drop_spectrum();
            }
            Err(e) => {
                track.error = Some(e.to_string());
                if side == self.active {
                    self.fail(e.to_string());
                }
            }
        }
        cx.notify();
    }

    fn fail(&mut self, message: String) {
        tracing::warn!("audio player: {message}");
        if let Some(track) = self.tracks.get_mut(self.active) {
            track.error = Some(message);
        }
        self.state = AudioState::Failed;
    }

    pub(super) fn track(&self) -> &Track {
        &self.tracks[self.active.min(self.tracks.len() - 1)]
    }

    pub(super) fn error(&self) -> Option<&str> {
        self.track().error.as_deref()
    }

    /// The active side's sound.
    pub fn pcm(&self) -> Option<&Arc<Pcm>> {
        self.track().pcm.as_ref()
    }

    pub fn set_layout(&mut self, layout: AudioLayout, cx: &mut Context<Self>) {
        if self.layout != layout {
            self.layout = layout;
            cx.notify();
        }
    }

    /// An element for the end of the transport row (`None` removes it).
    pub fn set_row_extra(&mut self, extra: Option<RowExtra>, cx: &mut Context<Self>) {
        if !same_extra(&self.extra, &extra) {
            self.extra = extra;
            cx.notify();
        }
    }

    /// The width and the hand-set whole height (`AudioLayout::fill`) the player lays out at.
    pub fn set_frame(&mut self, width: f32, fill: Option<f32>, cx: &mut Context<Self>) {
        let layout = AudioLayout {
            width,
            fill,
            ..self.layout
        };
        self.set_layout(layout, cx);
    }

    /// The waveform's height: the layout's, or what a hand-set height leaves under the transport; a
    /// stems view gives every lane room for its waveform.
    pub fn wave_height(&self) -> f32 {
        let lanes = self.stems_min_wave();
        match self.layout.fill {
            Some(total) => (total - self.overhead()).max(tk::size(tk::Size::NodeControl)),
            None => self.layout.wave_height,
        }
        .max(lanes)
    }

    /// Height of everything but the waveform: the ruler, the transport rows and, in a stems view, the
    /// lane rows and the placed-clips lane.
    pub fn overhead(&self) -> f32 {
        super::view::audio_transport_height() + self.stems_height()
    }

    /// Hidden or culled players pause (and close their output); shown again, they resume.
    pub fn set_visible(&mut self, visible: bool, cx: &mut Context<Self>) {
        if self.visible == visible {
            return;
        }
        self.visible = visible;
        if !visible {
            self.resume_when_visible = self.state == AudioState::Playing;
            if self.resume_when_visible {
                self.pause(cx);
            }
            self.drop_spectrum();
        } else if std::mem::take(&mut self.resume_when_visible) {
            self.play(cx);
        }
        cx.notify();
    }

    #[cfg(feature = "dev")]
    pub fn visible(&self) -> bool {
        self.visible
    }

    #[cfg(feature = "dev")]
    pub fn state(&self) -> AudioState {
        self.state
    }

    pub fn plays(&self) -> bool {
        self.state == AudioState::Playing
    }

    /// The longest side's length (seconds).
    pub fn duration(&self) -> f64 {
        self.tracks.iter().map(Track::duration).fold(0.0, f64::max)
    }

    /// Media time (seconds).
    pub fn position(&self) -> f64 {
        self.clock.position().min(self.duration())
    }

    /// Delivered output frames and the sink kind (for the playback log).
    #[cfg(feature = "dev")]
    pub fn delivery(&self) -> DeliveryStats {
        self.clock.delivery()
    }

    /// Design height for the player: the ruler, the waveform and the transport.
    pub fn preferred_height(&self) -> f32 {
        self.wave_height() + self.overhead()
    }

    pub fn set_looping(&mut self, looping: bool, cx: &mut Context<Self>) {
        self.looping = looping;
        cx.notify();
    }

    pub fn toggle(&mut self, cx: &mut Context<Self>) {
        if self.state == AudioState::Playing {
            self.pause(cx);
        } else {
            self.play(cx);
        }
    }

    /// The span a loop wraps over: the region while looping with one, else the whole sound.
    fn loop_bounds(&self) -> (f64, f64) {
        match self.region {
            Some((a, b)) if self.looping && b > a => (a, b.min(self.duration())),
            _ => (0.0, self.duration()),
        }
    }

    pub fn play(&mut self, cx: &mut Context<Self>) {
        match self.state {
            AudioState::Failed => return,
            AudioState::Loading => {
                self.want_play = true;
                return;
            }
            _ => {}
        }
        if !self.visible {
            self.resume_when_visible = true;
            return;
        }
        let (lo, hi) = self.loop_bounds();
        let at = self.clock.position();
        if self.streaming && at >= self.duration() {
            // Waiting for the next chunk.
            self.want_play = true;
            return;
        }
        if self.state == AudioState::Ended
            || at >= hi
            || at < lo && self.looping && self.region.is_some()
        {
            self.clock.seek(lo);
        }
        self.clock.start();
        self.state = AudioState::Playing;
        cx.notify();
    }

    pub fn pause(&mut self, cx: &mut Context<Self>) {
        self.want_play = false;
        if self.state == AudioState::Playing {
            self.clock.stop();
            self.state = AudioState::Paused;
        }
        cx.notify();
    }

    /// Jump to `t` seconds, keeping the play state.
    pub fn seek(&mut self, t: f64, cx: &mut Context<Self>) {
        let playing = self.state == AudioState::Playing;
        self.clock.seek(t.clamp(0.0, self.duration()));
        if playing {
            self.clock.start();
        } else if self.state == AudioState::Ended {
            self.state = AudioState::Paused;
        }
        cx.notify();
    }

    /// Scrubbing: the first call stops the sound, every call moves the cursor to `t` seconds,
    /// [`Self::scrub_end`] resumes if it was playing.
    pub(super) fn scrub_time(&mut self, t: f64, cx: &mut Context<Self>) {
        if self.pcm().is_none() {
            return;
        }
        if !matches!(self.drag, Some(Drag::Scrub { .. })) {
            let playing = self.state == AudioState::Playing;
            self.drag = Some(Drag::Scrub { resume: playing });
            if playing {
                self.clock.stop();
                self.state = AudioState::Paused;
            }
        }
        self.clock.seek(t.clamp(0.0, self.duration()));
        if self.state == AudioState::Ended {
            self.state = AudioState::Paused;
        }
        cx.notify();
    }

    pub fn scrub_end(&mut self, cx: &mut Context<Self>) {
        if let Some(Drag::Scrub { resume }) = self.drag {
            self.drag = None;
            if resume {
                self.play(cx);
            }
        }
        cx.notify();
    }

    // ----- view range -----

    /// The visible seconds.
    pub fn visible_range(&self) -> (f64, f64) {
        let d = self.duration().max(MIN_VIEW_S);
        self.view.unwrap_or((0.0, d))
    }

    /// The time under `fraction` (0..1) of the waveform's width.
    pub(super) fn time_at(&self, fraction: f32) -> f64 {
        let (a, b) = self.visible_range();
        a + f64::from(fraction.clamp(0.0, 1.0)) * (b - a)
    }

    fn set_view(&mut self, a: f64, b: f64) {
        let d = self.duration().max(MIN_VIEW_S);
        let span = (b - a).clamp(MIN_VIEW_S, d);
        if span >= d {
            self.view = None;
            return;
        }
        let a = a.clamp(0.0, d - span);
        self.view = Some((a, a + span));
    }

    /// Zoom by `factor` (above 1: in) around `at` seconds (the view's centre when `None`).
    pub fn zoom_by(&mut self, factor: f64, at: Option<f64>, cx: &mut Context<Self>) {
        let (a, b) = self.visible_range();
        let at = at.unwrap_or((a + b) / 2.0);
        let span = (b - a) / factor.max(f64::EPSILON);
        let left = (at - a) / (b - a).max(f64::EPSILON);
        self.set_view(at - left * span, at - left * span + span);
        self.drop_spectrum();
        cx.notify();
    }

    /// Move the view by `seconds`.
    pub fn pan_by(&mut self, seconds: f64, cx: &mut Context<Self>) {
        if let Some((a, b)) = self.view {
            self.set_view(a + seconds, b + seconds);
            cx.notify();
        }
    }

    /// Show the whole sound, or the region when the whole sound is already shown.
    pub fn fit(&mut self, cx: &mut Context<Self>) {
        match (self.view, self.region) {
            (None, Some((a, b))) if b > a => {
                let pad = (b - a) / 10.0;
                self.set_view(a - pad, b + pad);
            }
            _ => self.view = None,
        }
        cx.notify();
    }

    pub fn zoomed(&self) -> bool {
        self.view.is_some()
    }

    // ----- region -----

    /// The region from the document (`TimeRange` inputs or an `AudioRange` view); ignored while the
    /// user drags one.
    pub fn set_region(&mut self, region: Option<(f64, f64)>, cx: &mut Context<Self>) {
        if matches!(self.drag, Some(Drag::Select { .. } | Drag::Edge { .. })) {
            return;
        }
        let region = region.filter(|(a, b)| b > a);
        if self.region != region {
            self.region = region;
            cx.notify();
        }
    }

    #[cfg(feature = "dev")]
    pub fn region(&self) -> Option<(f64, f64)> {
        self.region
    }

    /// Tempo for beat snapping and the beat grid.
    pub fn set_bpm(&mut self, bpm: Option<f64>, cx: &mut Context<Self>) {
        let bpm = bpm.filter(|b| b.is_finite() && *b > 0.0);
        if self.bpm != bpm {
            self.bpm = bpm;
            cx.notify();
        }
    }

    pub(super) fn beat(&self) -> Option<f64> {
        self.bpm.map(|b| 60.0 / b)
    }

    /// `t` on the beat grid unless `free` (Shift held) or the tempo is unknown.
    pub(super) fn snap(&self, t: f64, free: bool) -> f64 {
        let t = t.clamp(0.0, self.duration());
        match self.beat() {
            Some(beat) if !free => ((t / beat).round() * beat).min(self.duration()),
            _ => t,
        }
    }

    /// Start a region at `t` (a press on the ruler).
    pub(super) fn select_from(&mut self, t: f64, cx: &mut Context<Self>) {
        self.drag = Some(Drag::Select {
            anchor: t,
            before: self.region,
            moved: false,
        });
        self.region = Some((t, t));
        cx.notify();
    }

    /// Grab the region's edge nearest `fraction` when it is within `tolerance` (fractions of the width).
    pub(super) fn grab_edge(&mut self, fraction: f32, tolerance: f32) -> bool {
        let Some((a, b)) = self.region else {
            return false;
        };
        let (va, vb) = self.visible_range();
        let x = |t: f64| ((t - va) / (vb - va).max(f64::EPSILON)) as f32;
        let (da, db) = ((x(a) - fraction).abs(), (x(b) - fraction).abs());
        if da.min(db) > tolerance {
            return false;
        }
        self.drag = Some(Drag::Edge { start: da <= db });
        true
    }

    /// The pointer moved to `t` during a region drag.
    pub(super) fn drag_region(&mut self, t: f64, cx: &mut Context<Self>) {
        match self.drag {
            Some(Drag::Select {
                anchor,
                before,
                moved,
            }) => {
                let moved = moved || (t - anchor).abs() >= MIN_REGION_S;
                self.drag = Some(Drag::Select {
                    anchor,
                    before,
                    moved,
                });
                self.region = Some((anchor.min(t), anchor.max(t)));
            }
            Some(Drag::Edge { start }) => {
                let Some((a, b)) = self.region else { return };
                let (a, b, start) = match start {
                    true if t > b => (b, t, false),
                    true => (t, b, true),
                    false if t < a => (t, a, true),
                    false => (a, t, false),
                };
                self.region = Some((a, b));
                self.drag = Some(Drag::Edge { start });
            }
            _ => return,
        }
        cx.notify();
    }

    /// A region drag ended: a click seeks (and keeps the old region); a drag tells the host the new
    /// region (one `SetInput` per input in one edit).
    pub(super) fn end_region(&mut self, cx: &mut Context<Self>) {
        match self.drag.take() {
            Some(Drag::Select {
                anchor,
                before,
                moved,
            }) => {
                let short = self.region.is_none_or(|(a, b)| b - a < MIN_REGION_S);
                if !moved || short {
                    self.region = before;
                    self.seek(anchor, cx);
                    return;
                }
            }
            Some(Drag::Edge { .. }) => {}
            other => {
                self.drag = other;
                return;
            }
        }
        if let Some((start, end)) = self.region.filter(|(a, b)| b - a >= MIN_REGION_S) {
            cx.emit(MediaEvent::RangeChanged { start, end });
        }
        cx.notify();
    }

    // ----- A/B -----

    pub fn is_pair(&self) -> bool {
        self.tracks.len() == 2 && self.stems.is_empty()
    }

    #[cfg(feature = "dev")]
    pub fn active(&self) -> usize {
        self.active
    }

    /// Play side `side` (0 = A) from the same position, without stopping.
    pub fn set_active(&mut self, side: usize, cx: &mut Context<Self>) {
        if side >= self.tracks.len() || side == self.active {
            return;
        }
        self.active = side;
        if let Some(pcm) = self.tracks[side].pcm.clone() {
            let gain = self.gain(side);
            self.clock.swap_audio(pcm, gain);
            if self.state == AudioState::Failed {
                self.state = AudioState::Ready;
            }
        }
        self.drop_spectrum();
        cx.notify();
    }

    pub fn set_loudness_match(&mut self, on: bool, cx: &mut Context<Self>) {
        self.loudness_match = on;
        self.apply_gain();
        cx.notify();
    }

    /// The linear gain of side `side`: with loudness matching, the louder side comes down to the
    /// quieter one's integrated loudness.
    pub(super) fn gain(&self, side: usize) -> f32 {
        if !self.loudness_match || self.tracks.len() < 2 {
            return 1.0;
        }
        let levels: Vec<Option<f64>> = self.tracks.iter().map(Track::lufs).collect();
        match (
            levels[side],
            levels.iter().flatten().copied().reduce(f64::min),
        ) {
            (Some(own), Some(quiet)) => 10f64.powf((quiet - own) / 20.0) as f32,
            _ => 1.0,
        }
    }

    fn apply_gain(&mut self) {
        if let Some(pcm) = self.track().pcm.clone() {
            let gain = self.gain(self.active);
            self.clock.swap_audio(pcm, gain);
        }
    }

    // ----- spectrogram -----

    pub fn set_spectrogram(&mut self, on: bool, cx: &mut Context<Self>) {
        self.spectrogram = on;
        if !on {
            self.drop_spectrum();
        }
        cx.notify();
    }

    fn drop_spectrum(&mut self) {
        self.retired.extend(self.spectrum.take().map(|(_, i)| i));
    }

    /// From `render`: ask for the spectrogram of what is on screen when it is stale.
    pub(super) fn ensure_spectrum(&mut self) {
        if !self.spectrogram || !self.visible {
            return;
        }
        let Some(pcm) = self.pcm().cloned() else {
            return;
        };
        let (a, b) = self.visible_range();
        let rate = f64::from(pcm.rate);
        let columns =
            ((self.layout.width * self.layout.zoom) as usize).clamp(1, spectrum::MAX_COLUMNS);
        let key = SpectrumKey {
            generation: self.generation,
            side: self.active,
            frames: pcm.frames(),
            req: SpectrumRequest {
                range: (a * rate)..(b * rate),
                columns,
            },
        };
        if self.spectrum.as_ref().is_some_and(|(k, _)| *k == key) || self.spectrum_pending.is_some()
        {
            return;
        }
        self.spectrum_pending = Some(key.clone());
        let tx = self.events.clone();
        let _ = crate::media::pool::run(move || {
            let image = spectrum::render(&pcm, &key.req);
            let _ = tx.send_blocking(Job::Spectrum { key, image });
        });
    }

    /// The note under the waveform: a truncated decode, or why there is no sound.
    pub(super) fn note(&self) -> Option<String> {
        if let Some(e) = self.clock.audio_error() {
            return Some(e.to_owned());
        }
        self.pcm().filter(|p| p.truncated).map(|_| {
            format!(
                "Only the first {} min are shown and played",
                (MAX_DECODE_S / 60.0) as u32
            )
        })
    }

    /// Per frame, from `render`: while playing, end, loop (the region when there is one) or wait for
    /// the next chunk of a stream; a zoomed view pages along with the cursor.
    pub(crate) fn tick(&mut self, window: &mut Window) {
        if self.state != AudioState::Playing {
            return;
        }
        let duration = self.duration();
        let (lo, hi) = self.loop_bounds();
        let at = self.clock.position();
        if self.streaming && at >= duration {
            self.clock.stop();
            self.clock.seek(duration);
            self.state = AudioState::Paused;
            self.want_play = true;
            return;
        }
        if at >= hi {
            if self.looping {
                self.clock.seek(lo);
                self.clock.start();
            } else if at >= duration {
                self.clock.stop();
                self.clock.seek(duration);
                self.state = AudioState::Ended;
                return;
            }
        }
        if let Some((a, b)) = self.view
            && self.drag.is_none()
            && (at > b || at < a)
        {
            let span = b - a;
            self.set_view(at, at + span);
            self.drop_spectrum();
        }
        window.request_animation_frame();
    }
}
