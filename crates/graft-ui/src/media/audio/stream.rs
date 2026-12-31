//! A sound that plays while a node still makes it. The pieces go into one [`PcmStream`] that the waveform and the output
//! share, so a piece costs its own length however long the sound is. When the pieces come too slowly the output waits by
//! itself (`output.rs`). A live take (a node that hears the listener) also starts by itself, plays on while its node is out
//! of view, and tells how far it has been heard. What was streamed can be saved when no file of it comes.

use std::{sync::Arc, time::Duration};

use gpui_kit::*;

use super::{
    output::Growing,
    pcm::PcmStream,
    player::{AudioPlayer, AudioState},
    summary::Summary,
};
use crate::{
    file_dialog::{self, Purpose},
    media::MediaEvent,
};

/// What has to be there before a stream goes on after it ran dry (seconds).
const CUSHION_S: f64 = 1.0;
/// How often a live take tells where it is.
const REPORT_EVERY: Duration = Duration::from_millis(100);

pub(super) struct Stream {
    pcm: PcmStream,
    /// The node may send more.
    growing: bool,
    /// Its run is over and left no file of it: Save take is offered.
    kept: bool,
    /// A live take that nobody has stopped since it ended.
    live: Option<Live>,
}

struct Live {
    /// Position and whether it moves, as last told.
    told: Option<(f64, bool)>,
    /// Tells it and follows the clock while nothing is drawn.
    _poll: Task<()>,
}

impl AudioPlayer {
    /// Start a streamed preview: chunks of `channels`-wide samples at `rate` follow
    /// ([`Self::push_stream`]); the final file ([`Self::set_source`]) replaces it.
    pub fn begin_stream(&mut self, rate: u32, channels: u16, cx: &mut Context<Self>) {
        self.reset(1);
        self.streaming = true;
        let pcm = PcmStream::new(rate, channels);
        self.tracks[0].summary = Some(Arc::new(Summary::new()));
        self.tracks[0].pcm = Some(pcm.snapshot());
        self.stream = Some(Stream {
            pcm,
            growing: true,
            kept: false,
            live: None,
        });
        self.clock.set_growing(Some(Growing {
            cushion_s: CUSHION_S,
            eager: true,
        }));
        self.state = AudioState::Ready;
        cx.notify();
    }

    /// The stream just begun is a live take: it starts by itself once the cushion is there.
    pub fn set_live(&mut self, cx: &mut Context<Self>) {
        let Some(stream) = &mut self.stream else {
            return;
        };
        let poll = cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor().timer(REPORT_EVERY).await;
                if !matches!(this.update(cx, Self::poll), Ok(true)) {
                    break;
                }
            }
        });
        stream.live = Some(Live {
            told: None,
            _poll: poll,
        });
        self.clock.set_growing(Some(Growing {
            cushion_s: CUSHION_S,
            eager: false,
        }));
        self.want_play = true;
    }

    /// Append a chunk of interleaved float samples to the streamed preview: what is there is shared, not
    /// copied, and the summary grows by the new cells only. A playing output goes on with it.
    pub fn push_stream(&mut self, samples: &[f32], channels: usize, cx: &mut Context<Self>) {
        let track = &mut self.tracks[0];
        let (Some(stream), Some(summary)) = (self.stream.as_mut(), track.summary.as_mut()) else {
            return;
        };
        stream.pcm.push_f32(samples, channels);
        let pcm = stream.pcm.snapshot();
        Arc::make_mut(summary).extend(&pcm);
        track.pcm = Some(pcm.clone());
        self.clock.swap_audio(pcm, 1.0);
        if std::mem::take(&mut self.want_play) {
            self.play(cx);
        }
        cx.notify();
    }

    /// The node sends no more: what is there plays to its end. `kept`: no file of the sound will come.
    pub fn end_stream(&mut self, kept: bool, cx: &mut Context<Self>) {
        let Some(stream) = &mut self.stream else {
            return;
        };
        if stream.growing || stream.kept != kept {
            stream.growing = false;
            stream.kept |= kept;
            self.clock.set_growing(None);
            cx.notify();
        }
    }

    /// Whether a streamed preview is showing.
    pub fn is_streaming(&self) -> bool {
        self.streaming
    }

    /// Whether the stream may still get longer.
    pub(super) fn growing(&self) -> bool {
        self.stream.as_ref().is_some_and(|s| s.growing)
    }

    pub(super) fn is_live(&self) -> bool {
        self.stream.as_ref().is_some_and(|s| s.live.is_some())
    }

    /// A take that has ended and was stopped, or heard to its end, is a sound like any other.
    pub(super) fn take_over(&mut self) {
        if let Some(stream) = self.stream.as_mut().filter(|s| !s.growing) {
            stream.live = None;
        }
    }

    /// Between two paints, or without any. False once it is no live take any more.
    fn poll(&mut self, cx: &mut Context<Self>) -> bool {
        let before = self.state;
        self.follow();
        if self.state != before {
            cx.notify();
        }
        self.report(cx);
        self.is_live()
    }

    /// Tells how far a live take has been heard, when that has changed.
    pub(super) fn report(&mut self, cx: &mut Context<Self>) {
        let playing = self.state == AudioState::Playing && !self.clock.waiting();
        let now = (self.position(), playing);
        let stream = self.stream.as_mut().filter(|s| s.growing);
        if let Some(live) = stream.and_then(|s| s.live.as_mut())
            && live.told != Some(now)
        {
            live.told = Some(now);
            cx.emit(MediaEvent::Heard {
                position: now.0,
                playing,
            });
        }
    }

    /// Whether Save take is offered: what was streamed is all there is of this sound.
    pub(crate) fn can_save_take(&self) -> bool {
        self.stream.as_ref().is_some_and(|s| s.kept) && self.duration() > 0.0
    }

    /// Asks where to save what was streamed, and writes it there as a WAV file.
    pub(super) fn save_take(&mut self, cx: &mut Context<Self>) {
        let Some(pcm) = self.pcm().cloned() else {
            return;
        };
        let dir = std::env::home_dir().unwrap_or_default();
        let chosen = file_dialog::save_file(Purpose::SaveSound, &dir, "take.wav", cx);
        cx.spawn(async move |this, cx| {
            let Some(path) = chosen.await else { return };
            let (shown, target) = (path.display().to_string(), path.clone());
            let written = cx
                .background_executor()
                .spawn(async move { std::fs::write(&target, pcm.to_wav()) })
                .await;
            let said = match written {
                Ok(()) => format!("Saved the take: {shown}"),
                Err(e) => format!("The take was not saved to {shown}: {e}"),
            };
            let _ = this.update(cx, |_, cx| cx.emit(MediaEvent::Notice(said)));
        })
        .detach();
    }
}
