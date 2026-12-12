//! The audio player entity: decode and summary on a media worker, the position clock (the audio
//! output when it can start, the wall clock otherwise), and play / pause / seek / scrub. The element
//! is in `view.rs`.

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use gpui_kit::*;
use leaxer_tokens as tk;

use super::{
    decode::decode_file,
    output::DeliveryStats,
    pcm::{MAX_DECODE_S, Pcm},
    summary::Summary,
};
use crate::media::{MediaError, PlaybackClock, widgets::ScrubBounds};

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
        }
    }
}

type Decoded = Result<(Arc<Pcm>, Arc<Summary>), MediaError>;

pub struct AudioPlayer {
    generation: u64,
    pub(super) source: Option<PathBuf>,
    pub(super) state: AudioState,
    pub(super) pcm: Option<Arc<Pcm>>,
    pub(super) summary: Option<Arc<Summary>>,
    pub(super) error: Option<String>,
    pub(super) clock: PlaybackClock,
    pub(super) looping: bool,
    visible: bool,
    resume_when_visible: bool,
    want_play: bool,
    pub(super) scrub_resume: Option<bool>,
    pub(super) scrub_bounds: ScrubBounds,
    pub(super) layout: AudioLayout,
    events: async_channel::Sender<(u64, Decoded)>,
    _listen: Task<()>,
}

impl AudioPlayer {
    pub fn new(layout: AudioLayout, cx: &mut Context<Self>) -> Self {
        let (events, rx) = async_channel::unbounded::<(u64, Decoded)>();
        let listen = cx.spawn(async move |this, cx| {
            while let Ok((generation, result)) = rx.recv().await {
                if this
                    .update(cx, |p, cx| p.on_decoded(generation, result, cx))
                    .is_err()
                {
                    break;
                }
            }
        });
        Self {
            generation: 0,
            source: None,
            state: AudioState::Loading,
            pcm: None,
            summary: None,
            error: None,
            clock: PlaybackClock::new(),
            looping: false,
            visible: true,
            resume_when_visible: false,
            want_play: false,
            scrub_resume: None,
            scrub_bounds: ScrubBounds::default(),
            layout,
            events,
            _listen: listen,
        }
    }

    /// Show `path`: decode it (bounded to [`MAX_DECODE_S`]) and summarise it off the UI thread.
    pub fn set_source(&mut self, path: &Path, cx: &mut Context<Self>) {
        self.clock.seek(0.0);
        self.clock.set_audio(None);
        self.generation += 1;
        self.pcm = None;
        self.summary = None;
        self.error = None;
        self.state = AudioState::Loading;
        self.source = Some(path.to_path_buf());
        let (generation, tx, path) = (self.generation, self.events.clone(), path.to_path_buf());
        let job = move || {
            let decoded = decode_file(&path).map(|pcm| {
                let summary = Arc::new(Summary::build(&pcm));
                (Arc::new(pcm), summary)
            });
            let _ = tx.send_blocking((generation, decoded));
        };
        if let Err(e) = crate::media::pool::run(job) {
            self.fail(e.to_string());
        }
        cx.notify();
    }

    fn on_decoded(&mut self, generation: u64, result: Decoded, cx: &mut Context<Self>) {
        if generation != self.generation {
            return;
        }
        match result {
            Ok((pcm, summary)) => {
                self.clock.set_audio(Some(pcm.clone()));
                self.pcm = Some(pcm);
                self.summary = Some(summary);
                self.state = AudioState::Ready;
                if std::mem::take(&mut self.want_play) {
                    self.play(cx);
                }
            }
            Err(e) => self.fail(e.to_string()),
        }
        cx.notify();
    }

    fn fail(&mut self, message: String) {
        tracing::warn!("audio player: {message}");
        self.error = Some(message);
        self.state = AudioState::Failed;
    }

    pub fn set_layout(&mut self, layout: AudioLayout, cx: &mut Context<Self>) {
        if self.layout != layout {
            self.layout = layout;
            cx.notify();
        }
    }

    /// The width and the hand-set whole height (`AudioLayout::fill`) the player lays out at.
    pub fn set_frame(&mut self, width: f32, fill: Option<f32>, cx: &mut Context<Self>) {
        let layout = AudioLayout { width, fill, ..self.layout };
        self.set_layout(layout, cx);
    }

    /// The waveform's height: the layout's, or what a hand-set height leaves under the transport.
    pub fn wave_height(&self) -> f32 {
        match self.layout.fill {
            Some(total) => (total - super::view::audio_transport_height()).max(tk::size(tk::Size::NodeControl)),
            None => self.layout.wave_height,
        }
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
        } else if std::mem::take(&mut self.resume_when_visible) {
            self.play(cx);
        }
        cx.notify();
    }

    pub fn visible(&self) -> bool {
        self.visible
    }

    pub fn state(&self) -> AudioState {
        self.state
    }

    pub fn duration(&self) -> f64 {
        self.pcm.as_ref().map_or(0.0, |p| p.duration_s())
    }

    /// Media time (seconds).
    pub fn position(&self) -> f64 {
        self.clock.position().min(self.duration())
    }

    /// Delivered output frames and the sink kind (for the playback log).
    pub fn delivery(&self) -> DeliveryStats {
        self.clock.delivery()
    }

    /// Design height for the player: the waveform plus the transport.
    pub fn preferred_height(&self) -> f32 {
        self.wave_height() + super::view::audio_transport_height()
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
        if self.state == AudioState::Ended || self.clock.position() >= self.duration() {
            self.clock.seek(0.0);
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

    /// Jump to `t` seconds; a playing player keeps playing from there.
    pub fn seek(&mut self, t: f64, cx: &mut Context<Self>) {
        if self.pcm.is_none() {
            return;
        }
        self.clock.seek(t.clamp(0.0, self.duration()));
        match self.state {
            AudioState::Playing => self.clock.start(),
            AudioState::Ended => self.state = AudioState::Paused,
            _ => {}
        }
        cx.notify();
    }

    /// Scrubbing: the first call stops the sound, every call moves the cursor,
    /// [`Self::scrub_end`] resumes if it was playing.
    pub fn scrub_to(&mut self, fraction: f32, cx: &mut Context<Self>) {
        if self.pcm.is_none() {
            return;
        }
        if self.scrub_resume.is_none() {
            let playing = self.state == AudioState::Playing;
            self.scrub_resume = Some(playing);
            if playing {
                self.clock.stop();
                self.state = AudioState::Paused;
            }
        }
        self.clock
            .seek(f64::from(fraction.clamp(0.0, 1.0)) * self.duration());
        if self.state == AudioState::Ended {
            self.state = AudioState::Paused;
        }
        cx.notify();
    }

    pub fn scrub_end(&mut self, cx: &mut Context<Self>) {
        if self.scrub_resume.take() == Some(true) {
            self.play(cx);
        }
        cx.notify();
    }

    /// The note under the waveform: a truncated decode, or why there is no sound.
    pub(super) fn note(&self) -> Option<String> {
        if let Some(e) = self.clock.audio_error() {
            return Some(e.to_owned());
        }
        self.pcm.as_ref().filter(|p| p.truncated).map(|_| {
            format!(
                "Only the first {} min are shown and played",
                (MAX_DECODE_S / 60.0) as u32
            )
        })
    }

    /// Per frame, from `render`: while playing, end or loop at the end of the clip.
    pub(super) fn tick(&mut self, window: &mut Window) {
        if self.state != AudioState::Playing {
            return;
        }
        let duration = self.duration();
        if self.clock.position() >= duration {
            if self.looping {
                self.clock.seek(0.0);
                self.clock.start();
            } else {
                self.clock.stop();
                self.clock.seek(duration);
                self.state = AudioState::Ended;
                return;
            }
        }
        window.request_animation_frame();
    }
}
