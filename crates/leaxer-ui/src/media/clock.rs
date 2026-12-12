//! The playback clock: media time advanced by the wall clock while playing, or by the audio output
//! when the clip has sound. With audio attached, the output's delivered-sample cursor is the clock,
//! so video frames follow what the speaker is playing (contract §10).

use std::{sync::Arc, time::Instant};

use super::audio::{AudioOutput, DeliveryStats, Pcm};

pub struct PlaybackClock {
    /// Media time at `anchor` (seconds).
    base: f64,
    /// Wall-clock start of the running stretch; `None` while stopped or audio-driven.
    anchor: Option<Instant>,
    audio: Option<Arc<Pcm>>,
    output: Option<AudioOutput>,
    /// Why the output could not start (the clock then runs on the wall clock).
    audio_error: Option<String>,
    /// Totals of outputs already closed.
    closed: DeliveryStats,
}

impl Default for PlaybackClock {
    fn default() -> Self {
        Self::new()
    }
}

impl PlaybackClock {
    pub fn new() -> Self {
        Self {
            base: 0.0,
            anchor: None,
            audio: None,
            output: None,
            audio_error: None,
            closed: DeliveryStats::default(),
        }
    }

    /// Current media time (seconds).
    pub fn position(&self) -> f64 {
        match &self.output {
            Some(output) => output.position(),
            None => self.base + self.anchor.map_or(0.0, |a| a.elapsed().as_secs_f64()),
        }
    }

    pub fn running(&self) -> bool {
        self.anchor.is_some() || self.output.is_some()
    }

    /// Whether the audio output is the time source right now.
    pub fn audio_driven(&self) -> bool {
        self.output.is_some()
    }

    /// Attach (or remove) the sound that plays with this clock. A running wall clock hands over to
    /// the output at its current position.
    pub fn set_audio(&mut self, pcm: Option<Arc<Pcm>>) {
        let was_running = self.running();
        let at = self.position();
        self.stop();
        self.audio = pcm;
        self.audio_error = None;
        self.base = at;
        if was_running {
            self.start();
        }
    }

    pub fn has_audio(&self) -> bool {
        self.audio.is_some()
    }

    pub fn audio_error(&self) -> Option<&str> {
        self.audio_error.as_deref()
    }

    /// Delivered frames and peak over every output this clock has opened.
    pub fn delivery(&self) -> DeliveryStats {
        let mut total = self.closed;
        if let Some(stats) = self.output.as_ref().map(AudioOutput::stats) {
            total.null_sink = stats.null_sink;
            total.out_rate = stats.out_rate;
            total.delivered_frames += stats.delivered_frames;
            total.peak = total.peak.max(stats.peak);
        }
        total
    }

    /// Start advancing from the current position.
    pub fn start(&mut self) {
        if self.running() {
            return;
        }
        if let Some(pcm) = self.audio.clone() {
            match AudioOutput::start(pcm, self.base) {
                Ok(output) => {
                    self.audio_error = None;
                    self.output = Some(output);
                    return;
                }
                Err(e) => {
                    tracing::warn!("audio: {e}");
                    self.audio_error = Some(e.to_string());
                }
            }
        }
        self.anchor = Some(Instant::now());
    }

    /// Stop advancing; the position stays.
    pub fn stop(&mut self) {
        self.base = self.position();
        self.anchor = None;
        self.close_output();
    }

    /// Jump to `t` and stop; playback restarts the clock when the first frame at `t` arrives.
    pub fn seek(&mut self, t: f64) {
        self.base = t.max(0.0);
        self.anchor = None;
        self.close_output();
    }

    fn close_output(&mut self) {
        if let Some(output) = self.output.take() {
            let stats = output.stats();
            self.closed.null_sink = stats.null_sink;
            self.closed.out_rate = stats.out_rate;
            self.closed.delivered_frames += stats.delivered_frames;
            self.closed.peak = self.closed.peak.max(stats.peak);
        }
    }
}
