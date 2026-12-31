//! The video player entity: source, probe, poster, playback state, the decode ring and the clock.
//! Rendering and the transport are in `view.rs`. Every decode runs off the UI thread; the UI only
//! turns ready frames into `RenderImage`s and releases the previous one with `drop_image`.

use std::{
    cell::Cell,
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};

use gpui_kit::*;

use super::{
    budget::{self, Permit},
    decoder::{DecodeRequest, DecodedFrame, Decoder, DecoderMsg, decode_one, frame_buffer},
    frames::{self, Shown},
    model::{PlayerLayout, PlayerState, PresentStats, VideoSource},
};
#[cfg(feature = "dev")]
use crate::media::audio::DeliveryStats;
use crate::media::audio::{self, Pcm};
use crate::media::{MediaError, PlaybackClock, VideoInfo, clock::SharedTime, probe};

static NEXT_TICKET: AtomicU64 = AtomicU64::new(1);

/// Drawing over the picture (the Outputs viewer's guides and scopes): given the frame on screen, the
/// picture's bounds from the last paint and the pointer, the elements to lay over the picture.
pub type PictureOverlay = Rc<
    dyn Fn(&Arc<RenderImage>, Bounds<Pixels>, Option<Point<Pixels>>, &mut App) -> Vec<AnyElement>,
>;

pub(super) enum Event {
    Probed(u64, Result<VideoInfo, MediaError>),
    Poster(u64, Result<DecodedFrame, MediaError>),
    Still(u64, Result<DecodedFrame, MediaError>),
    Audio(u64, Result<Arc<Pcm>, MediaError>),
    PermitFreed,
}

pub struct VideoPlayer {
    pub(super) ticket: u64,
    pub(super) generation: u64,
    pub(super) source: Option<VideoSource>,
    pub(super) info: Option<VideoInfo>,
    pub(super) error: Option<String>,
    pub(super) state: PlayerState,
    pub(super) clock: PlaybackClock,
    pub(super) looping: bool,
    visible: bool,
    resume_when_visible: bool,
    want_play: bool,
    permit: Option<Permit>,
    decoder: Option<Decoder>,
    /// The clock waits for the first frame of a (re)started decode.
    waiting_first: bool,
    eof: bool,
    pending: Option<DecodedFrame>,
    audio_note: Option<String>,
    pub(super) shown: Option<Shown>,
    pub(super) poster: Option<Shown>,
    retired: Vec<Arc<RenderImage>>,
    still_in_flight: bool,
    still_next: Option<u64>,
    pub(super) scrub_resume: Option<bool>,
    pub(super) layout: PlayerLayout,
    pub(super) scrub_bounds: crate::media::widgets::ScrubBounds,
    pub(super) overlay: Option<PictureOverlay>,
    /// Put at the end of the button row (a panel's own button).
    pub(super) extra: Option<crate::media::RowExtra>,
    /// The picture's bounds from the last paint and the pointer over it, for the overlay.
    pub(super) picture_bounds: Rc<Cell<Bounds<Pixels>>>,
    pub(super) hover: Option<Point<Pixels>>,
    device_width: u32,
    events: async_channel::Sender<Event>,
    _listen: Task<()>,
    _release: Subscription,
    pub stats: PresentStats,
}

impl VideoPlayer {
    pub fn new(layout: PlayerLayout, cx: &mut Context<Self>) -> Self {
        let (events, rx) = async_channel::unbounded::<Event>();
        let listen = cx.spawn(async move |this, cx| {
            while let Ok(event) = rx.recv().await {
                if this.update(cx, |p, cx| p.on_event(event, cx)).is_err() {
                    break;
                }
            }
        });
        Self {
            ticket: NEXT_TICKET.fetch_add(1, Ordering::Relaxed),
            generation: 0,
            source: None,
            info: None,
            error: None,
            state: PlayerState::Loading,
            clock: PlaybackClock::new(),
            looping: true,
            visible: true,
            resume_when_visible: false,
            want_play: false,
            permit: None,
            decoder: None,
            waiting_first: false,
            eof: false,
            pending: None,
            audio_note: None,
            shown: None,
            poster: None,
            retired: Vec::new(),
            still_in_flight: false,
            still_next: None,
            scrub_resume: None,
            layout,
            scrub_bounds: Default::default(),
            overlay: None,
            extra: None,
            picture_bounds: Rc::new(Cell::new(Bounds::default())),
            hover: None,
            device_width: (layout.width * layout.zoom).round().max(1.0) as u32,
            events,
            _listen: listen,
            _release: cx.on_release(release),
            stats: PresentStats::default(),
        }
    }

    /// Show `source`: probe it and decode its poster off the UI thread.
    pub fn set_source(&mut self, source: VideoSource, cx: &mut Context<Self>) {
        self.stop_decoding(true);
        self.retire_all();
        self.generation += 1;
        self.info = None;
        self.error = None;
        self.audio_note = None;
        self.state = PlayerState::Loading;
        self.clock.seek(0.0);
        self.clock.set_audio(None);
        self.source = Some(source.clone());
        let (generation, tx) = (self.generation, self.events.clone());
        run_job(move || {
            let _ = tx.send_blocking(Event::Probed(generation, probe(&source.path)));
        });
        cx.notify();
    }

    /// Draw `overlay` over the picture (None removes it); the same overlay again changes nothing.
    pub fn set_overlay(&mut self, overlay: Option<PictureOverlay>, cx: &mut Context<Self>) {
        let same = match (&self.overlay, &overlay) {
            (Some(a), Some(b)) => Rc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        };
        if !same {
            self.overlay = overlay;
            self.hover = None;
            cx.notify();
        }
    }

    /// An element for the end of the button row (`None` removes it).
    pub fn set_row_extra(&mut self, extra: Option<crate::media::RowExtra>, cx: &mut Context<Self>) {
        if !crate::media::widgets::same_extra(&self.extra, &extra) {
            self.extra = extra;
            cx.notify();
        }
    }

    pub fn set_layout(&mut self, layout: PlayerLayout, cx: &mut Context<Self>) {
        if self.layout != layout {
            self.layout = layout;
            cx.notify();
        }
    }

    /// The width and the hand-set whole height (`PlayerLayout::fill`) the player lays out at.
    pub fn set_frame(&mut self, width: f32, fill: Option<f32>, cx: &mut Context<Self>) {
        let layout = PlayerLayout {
            width,
            fill,
            ..self.layout
        };
        self.set_layout(layout, cx);
    }

    /// Hidden or culled players pause (and give their decoder back); shown again, they resume.
    pub fn set_visible(&mut self, visible: bool, cx: &mut Context<Self>) {
        if self.visible == visible {
            return;
        }
        self.visible = visible;
        if !visible {
            self.resume_when_visible =
                matches!(self.state, PlayerState::Playing | PlayerState::Queued);
            if self.resume_when_visible {
                self.pause(cx);
            }
        } else if std::mem::take(&mut self.resume_when_visible) {
            self.play(cx);
        }
        cx.notify();
    }

    #[cfg(feature = "dev")]
    pub fn visible(&self) -> bool {
        self.visible
    }

    pub fn state(&self) -> PlayerState {
        self.state
    }

    /// Whether it plays, or waits to.
    pub fn plays(&self) -> bool {
        matches!(self.state, PlayerState::Playing | PlayerState::Queued)
    }

    /// The clip's file.
    pub fn file(&self) -> Option<std::path::PathBuf> {
        self.source.as_ref().map(|s| s.path.clone())
    }

    pub fn info(&self) -> Option<&VideoInfo> {
        self.info.as_ref()
    }

    /// Media time (seconds).
    pub fn position(&self) -> f64 {
        self.clock.position()
    }

    /// Media time to show in the transport: the frame on screen while a restarted decode has not
    /// delivered its first frame yet (a seek or loop wrap), else the clock.
    pub fn display_position(&self) -> f64 {
        match (&self.shown, &self.info) {
            (Some(shown), Some(info)) if self.waiting_first => info.frame_time(shown.index),
            _ => self.clock.position(),
        }
    }

    /// Index of the frame on screen.
    pub fn shown_index(&self) -> Option<u64> {
        self.shown.as_ref().map(|s| s.index)
    }

    /// Device-pixel size of the frame on screen (the display-size decode).
    #[cfg(feature = "dev")]
    pub fn shown_size(&self) -> Option<(u32, u32)> {
        self.shown.as_ref().map(|s| {
            let size = s.image.size(0);
            (size.width.0 as u32, size.height.0 as u32)
        })
    }

    #[cfg(feature = "dev")]
    pub fn decoding(&self) -> bool {
        self.decoder.is_some()
    }

    /// Design height for `width`: the picture at the clip's aspect (16:9 until probed), capped by the
    /// layout, plus the transport.
    pub fn preferred_height(&self, width: f32) -> f32 {
        self.picture_height(width) + super::view::transport_height()
    }

    pub(super) fn picture_height(&self, width: f32) -> f32 {
        if let Some(total) = self.layout.fill {
            return (total - super::view::transport_height())
                .max(graft_tokens::size(graft_tokens::Size::NodeControl));
        }
        let aspect = self.info.as_ref().map_or(16.0 / 9.0, |i| i.aspect as f32);
        (width / aspect).min(self.layout.max_height)
    }

    /// Make this player the time source of a compare view: its clock publishes to `shared`.
    pub fn publish_clock(&mut self, shared: Arc<SharedTime>) {
        self.clock.publish_to(shared);
    }

    /// Make this player follow another's clock (no audio, never loops by itself: the leader's wrap
    /// restarts it).
    pub fn follow_clock(&mut self, shared: Arc<SharedTime>) {
        self.clock.follow(shared);
        self.looping = false;
    }

    pub fn is_looping(&self) -> bool {
        self.looping
    }

    pub fn set_looping(&mut self, looping: bool, cx: &mut Context<Self>) {
        self.looping = looping;
        cx.notify();
    }

    pub fn toggle(&mut self, cx: &mut Context<Self>) {
        match self.state {
            PlayerState::Playing | PlayerState::Queued => self.pause(cx),
            _ => self.play(cx),
        }
    }

    pub fn play(&mut self, cx: &mut Context<Self>) {
        let Some(info) = self.info.clone() else {
            self.want_play = true;
            return;
        };
        if self.state == PlayerState::Failed || !self.visible {
            self.resume_when_visible = !self.visible;
            return;
        }
        if self.state == PlayerState::Ended || self.clock.position() >= info.duration_s {
            self.clock.seek(0.0);
        }
        if self.permit.is_none() {
            match budget::try_acquire() {
                Some(permit) => self.permit = Some(permit),
                None => return self.queue(cx),
            }
        }
        budget::leave(self.ticket);
        self.state = PlayerState::Playing;
        self.restart(self.clock.position());
        cx.notify();
    }

    fn queue(&mut self, cx: &mut Context<Self>) {
        self.state = PlayerState::Queued;
        let rx = budget::wait(self.ticket);
        let tx = self.events.clone();
        cx.background_executor()
            .spawn(async move {
                if rx.recv().await.is_ok() {
                    let _ = tx.send(Event::PermitFreed).await;
                }
            })
            .detach();
        cx.notify();
    }

    pub fn pause(&mut self, cx: &mut Context<Self>) {
        self.halt();
        self.permit = None;
        budget::leave(self.ticket);
        if matches!(self.state, PlayerState::Playing | PlayerState::Queued) {
            self.state = if self.shown.is_some() {
                PlayerState::Paused
            } else {
                PlayerState::Ready
            };
        }
        cx.notify();
    }

    /// Jump to `t` seconds; a playing player keeps playing from there.
    pub fn seek(&mut self, t: f64, cx: &mut Context<Self>) {
        let Some(info) = &self.info else { return };
        let t = t.clamp(0.0, info.duration_s);
        let index = info.frame_at(t);
        if self.state == PlayerState::Playing {
            self.restart(info.frame_time(index));
        } else {
            self.clock.seek(info.frame_time(index));
            self.request_still(index);
            if self.state == PlayerState::Ended {
                self.state = PlayerState::Paused;
            }
        }
        cx.notify();
    }

    /// Step `delta` frames from the one on screen (pauses first).
    pub fn step(&mut self, delta: i64, cx: &mut Context<Self>) {
        let Some(info) = self.info.clone() else {
            return;
        };
        if matches!(self.state, PlayerState::Playing | PlayerState::Queued) {
            self.pause(cx);
        }
        let from = self
            .shown_index()
            .unwrap_or_else(|| info.frame_at(self.clock.position()));
        let index = from
            .saturating_add_signed(delta)
            .min(info.frames.saturating_sub(1));
        self.clock.seek(info.frame_time(index));
        self.request_still(index);
        if self.state == PlayerState::Ended {
            self.state = PlayerState::Paused;
        }
        cx.notify();
    }

    /// Scrubbing: the first call stops playback (keeping the decoder permit), every call shows the
    /// frame under the pointer, [`Self::scrub_end`] resumes if it was playing.
    pub fn scrub_to(&mut self, fraction: f32, cx: &mut Context<Self>) {
        let Some(info) = self.info.clone() else {
            return;
        };
        if self.scrub_resume.is_none() {
            let playing = self.state == PlayerState::Playing;
            self.scrub_resume = Some(playing);
            if playing {
                self.halt();
                self.state = PlayerState::Paused;
            }
        }
        let index = info.frame_at(fraction.clamp(0.0, 1.0) as f64 * info.duration_s);
        self.clock.seek(info.frame_time(index));
        self.request_still(index);
        cx.notify();
    }

    pub fn scrub_end(&mut self, cx: &mut Context<Self>) {
        let Some(resume) = self.scrub_resume.take() else {
            return;
        };
        if resume {
            self.play(cx);
        } else {
            self.permit = None;
        }
        cx.notify();
    }

    /// Stop the decoder and the clock; the permit stays.
    fn halt(&mut self) {
        self.stop_decoding(false);
        if let Some(shown) = &self.shown
            && let Some(info) = &self.info
        {
            self.clock.seek(info.frame_time(shown.index));
        } else {
            self.clock.stop();
        }
    }

    fn stop_decoding(&mut self, release_permit: bool) {
        self.decoder = None;
        self.pending = None;
        self.waiting_first = false;
        self.eof = false;
        if release_permit {
            self.permit = None;
            budget::leave(self.ticket);
        }
    }

    /// Restart the playback decode at `t` (seek = a new ffmpeg at `-ss`).
    fn restart(&mut self, t: f64) {
        let (Some(info), Some(source)) = (self.info.clone(), self.source.clone()) else {
            return;
        };
        let index = info.frame_at(t);
        self.stop_decoding(false);
        self.clock.seek(info.frame_time(index));
        let request = DecodeRequest {
            path: source.path.clone(),
            start: index,
            fps: info.fps,
            size: info.decode_size(self.device_width),
            limit: None,
        };
        match Decoder::spawn(request) {
            Ok(decoder) => {
                self.decoder = Some(decoder);
                self.waiting_first = true;
            }
            Err(e) => self.fail(e),
        }
    }

    fn fail(&mut self, e: MediaError) {
        tracing::warn!("video player: {e}");
        self.error = Some(e.to_string());
        self.state = PlayerState::Failed;
        self.stop_decoding(true);
    }

    fn request_still(&mut self, index: u64) {
        if self.still_in_flight {
            self.still_next = Some(index);
            return;
        }
        let (Some(info), Some(source)) = (&self.info, &self.source) else {
            return;
        };
        self.still_in_flight = true;
        let (path, fps, size) = (
            source.path.clone(),
            info.fps,
            info.decode_size(self.device_width),
        );
        let (generation, tx) = (self.generation, self.events.clone());
        let buffer = frame_buffer(size); // allocated here, not in the worker's arena
        run_job(move || {
            let _ = tx.send_blocking(Event::Still(
                generation,
                decode_one(&path, index, fps, size, buffer),
            ));
        });
    }

    fn on_event(&mut self, event: Event, cx: &mut Context<Self>) {
        match event {
            Event::Probed(g, result) if g == self.generation => match result {
                Ok(info) => {
                    let has_audio = info.has_audio;
                    self.info = Some(info);
                    self.state = PlayerState::Ready;
                    self.request_poster();
                    if has_audio {
                        self.request_audio();
                    }
                    if std::mem::take(&mut self.want_play) {
                        self.play(cx);
                    }
                }
                Err(e) => self.fail(e),
            },
            Event::Poster(g, Ok(frame)) if g == self.generation => {
                let shown = Shown::new(frame);
                if let Some(old) = self.poster.replace(shown) {
                    self.retire(old.image);
                }
            }
            Event::Still(g, result) if g == self.generation => {
                self.still_in_flight = false;
                match result {
                    Ok(frame) if self.state != PlayerState::Playing => self.present(frame),
                    Ok(_) => {}
                    Err(e) => tracing::warn!("video player: still frame: {e}"),
                }
                if let Some(next) = self.still_next.take()
                    && Some(next) != self.shown_index()
                {
                    self.request_still(next);
                }
            }
            Event::Audio(g, result) if g == self.generation => match result {
                Ok(pcm) => self.clock.set_audio(Some(pcm)),
                Err(e) => {
                    tracing::warn!("video player: audio track: {e}");
                    self.audio_note = Some(e.to_string());
                }
            },
            Event::PermitFreed if self.state == PlayerState::Queued => self.play(cx),
            Event::Poster(_, Err(e)) => tracing::warn!("video player: poster: {e}"),
            _ => {}
        }
        cx.notify();
    }

    /// Decode the clip's audio track off the UI thread; the clock follows it once it arrives.
    fn request_audio(&mut self) {
        let Some(source) = &self.source else { return };
        let (path, generation, tx) = (source.path.clone(), self.generation, self.events.clone());
        run_job(move || {
            let pcm = audio::decode_track(&path).map(Arc::new);
            let _ = tx.send_blocking(Event::Audio(generation, pcm));
        });
    }

    /// The producer's poster PNG when it exists, else frame 0 at display size.
    fn request_poster(&mut self) {
        let (Some(info), Some(source)) = (&self.info, &self.source) else {
            return;
        };
        let (generation, tx) = (self.generation, self.events.clone());
        let (path, poster, fps, size) = (
            source.path.clone(),
            source.poster.clone(),
            info.fps,
            info.decode_size(self.device_width),
        );
        let buffer = frame_buffer(size);
        run_job(move || {
            let frame = poster
                .and_then(|p| super::poster::load_png(&p).ok())
                .map_or_else(|| decode_one(&path, 0, fps, size, buffer), Ok);
            let _ = tx.send_blocking(Event::Poster(generation, frame));
        });
    }

    fn present(&mut self, frame: DecodedFrame) {
        let now = Instant::now();
        if let Some(last) = self.stats.last_present.replace(now) {
            self.stats
                .intervals
                .push(now.duration_since(last).as_secs_f64());
        }
        self.stats.presented += 1;
        let shown = Shown::new(frame);
        if let Some(old) = self.shown.replace(shown) {
            self.retire(old.image);
        }
    }

    fn retire(&mut self, image: Arc<RenderImage>) {
        frames::forget(&image);
        self.retired.push(image);
    }

    fn retire_all(&mut self) {
        for shown in [self.shown.take(), self.poster.take()]
            .into_iter()
            .flatten()
        {
            self.retire(shown.image);
        }
    }

    /// Audio position minus frame time at each present since the last call (seconds); empty unless
    /// the audio output is the clock.
    #[cfg(feature = "dev")]
    pub fn take_drift(&mut self) -> Vec<f64> {
        std::mem::take(&mut self.stats.drift)
    }

    /// Audio position minus the time of the frame on screen, while the audio output is the clock.
    #[cfg(feature = "dev")]
    pub fn av_offset(&self) -> Option<f64> {
        let (shown, info) = (self.shown.as_ref()?, self.info.as_ref()?);
        self.clock
            .audio_driven()
            .then(|| self.clock.position() - info.frame_time(shown.index))
    }

    /// What the audio sink received so far (frames, peak), and whether the clip's audio is loaded.
    #[cfg(feature = "dev")]
    pub fn audio_delivery(&self) -> (bool, DeliveryStats) {
        (self.clock.has_audio(), self.clock.delivery())
    }

    /// Why the clip plays without sound, if it does: no audio track decoded, or no output device.
    #[cfg(feature = "dev")]
    pub fn audio_problem(&self) -> Option<&str> {
        self.audio_note.as_deref().or(self.clock.audio_error())
    }

    /// Intervals between presents since the last call (seconds).
    #[cfg(feature = "dev")]
    pub fn take_intervals(&mut self) -> Vec<f64> {
        std::mem::take(&mut self.stats.intervals)
    }

    /// Per frame, from `render`: release retired images, follow the display size, and while playing
    /// move the clock and present every frame whose time has come (late frames are skipped).
    pub(crate) fn tick(&mut self, window: &mut Window) {
        for image in self.retired.drain(..) {
            let _ = window.drop_image(image);
        }
        let device = (self.layout.width * self.layout.zoom * window.scale_factor())
            .round()
            .max(1.0) as u32;
        if device != self.device_width {
            self.device_width = device;
            if self.state == PlayerState::Playing {
                self.restart(self.clock.position());
            } else if self.info.is_some() {
                self.request_poster();
                if let Some(index) = self.shown_index() {
                    self.request_still(index);
                }
            }
        }
        if self.state != PlayerState::Playing {
            return;
        }
        self.advance();
        window.request_animation_frame();
    }

    fn advance(&mut self) {
        let mut latest = None;
        loop {
            if self.pending.is_none() && !self.eof {
                match self.decoder.as_ref().and_then(Decoder::try_next) {
                    Some(DecoderMsg::Frame(frame)) => self.pending = Some(frame),
                    Some(DecoderMsg::End(Ok(()))) => self.eof = true,
                    Some(DecoderMsg::End(Err(e))) => return self.fail(e),
                    None => break,
                }
            }
            let Some(frame) = &self.pending else { break };
            if std::mem::take(&mut self.waiting_first) {
                self.clock.seek(frame.pts);
                self.clock.start();
            }
            let half_frame = self.info.as_ref().map_or(0.0, |i| 0.5 / i.fps);
            if frame.pts > self.clock.position() + half_frame {
                break;
            }
            if let Some(frame) = self.pending.take()
                && latest.replace(frame).is_some()
            {
                self.stats.dropped += 1;
            }
        }
        if let Some(frame) = latest {
            if self.clock.audio_driven() {
                self.stats.drift.push(self.clock.position() - frame.pts);
            }
            self.present(frame);
        }
        self.wrap_at_end();
    }

    /// After the last frame has had its time: loop to the start or end playback.
    fn wrap_at_end(&mut self) {
        let Some(info) = self.info.clone() else {
            return;
        };
        if !self.eof || self.pending.is_some() || self.clock.position() < info.duration_s {
            return;
        }
        if self.looping {
            self.stats.loops += 1;
            self.restart(0.0);
        } else {
            self.stop_decoding(true);
            self.clock.seek(info.duration_s);
            self.state = PlayerState::Ended;
        }
    }
}

/// Run one-shot work (probe, poster, still) on a media worker; a pool that cannot start is logged.
fn run_job(job: impl FnOnce() + Send + 'static) {
    if let Err(e) = crate::media::pool::run(job) {
        tracing::error!("video player: {e}");
    }
}

/// On release: leave the budget line and take the player's images out of every window's atlas.
fn release(player: &mut VideoPlayer, cx: &mut App) {
    budget::leave(player.ticket);
    player.stop_decoding(true);
    player.retire_all();
    for image in player.retired.drain(..) {
        cx.drop_image(image, None);
    }
}
