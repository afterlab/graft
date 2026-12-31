//! The playback clock: media time advanced by the wall clock while playing, or by the audio output
//! when the clip has sound. With audio attached, the output's delivered-sample cursor is the clock,
//! so video frames follow what the speaker is playing (contract §10).

use std::{
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};

use super::audio::{AudioOutput, DeliveryStats, Growing, Pcm, Source};

/// A media time one clock publishes and others follow (compare views: two players, one clock).
#[derive(Default)]
pub struct SharedTime(AtomicU64);

impl SharedTime {
    pub fn get(&self) -> f64 {
        f64::from_bits(self.0.load(Ordering::Relaxed))
    }

    fn set(&self, t: f64) {
        self.0.store(t.to_bits(), Ordering::Relaxed);
    }
}

pub struct PlaybackClock {
    /// Where this clock writes its time for followers.
    publish: Option<Arc<SharedTime>>,
    /// Another clock's time this one reads instead of running (no audio, no start).
    follow: Option<Arc<SharedTime>>,
    /// Media time at `anchor` (seconds).
    base: f64,
    /// Wall-clock start of the running stretch; `None` while stopped or audio-driven.
    anchor: Option<Instant>,
    audio: Option<Arc<Pcm>>,
    /// Several sounds summed (a stems view): when set, this is what plays instead of `audio`.
    mix: Option<Vec<Source>>,
    output: Option<AudioOutput>,
    /// Why the output could not start (the clock then runs on the wall clock).
    audio_error: Option<String>,
    /// Totals of outputs already closed.
    closed: DeliveryStats,
    /// Linear gain of the sound (loudness matching).
    gain: f32,
    /// The listener's volume.
    volume: f32,
    /// The sound gets more samples: at the end of what is there the clock stands still, whoever drives it.
    growing: Option<Growing>,
}

impl Default for PlaybackClock {
    fn default() -> Self {
        Self::new()
    }
}

impl PlaybackClock {
    pub fn new() -> Self {
        Self {
            publish: None,
            follow: None,
            base: 0.0,
            anchor: None,
            audio: None,
            mix: None,
            output: None,
            audio_error: None,
            closed: DeliveryStats::default(),
            gain: 1.0,
            volume: 1.0,
            growing: None,
        }
    }

    /// Current media time (seconds).
    pub fn position(&self) -> f64 {
        if let Some(shared) = &self.follow {
            return shared.get();
        }
        let t = match &self.output {
            Some(output) => output.position(),
            None => {
                let t = self.base + self.anchor.map_or(0.0, |a| a.elapsed().as_secs_f64());
                match self.growing {
                    Some(_) => t.min(self.sound_s().max(self.base)),
                    None => t,
                }
            }
        };
        if let Some(shared) = &self.publish {
            shared.set(t);
        }
        t
    }

    fn sound_s(&self) -> f64 {
        self.audio.as_ref().map_or(0.0, |a| a.duration_s())
    }

    /// The sound gets more samples from now on, or (`None`) what is there now is all of it.
    pub fn set_growing(&mut self, growing: Option<Growing>) {
        self.growing = growing;
        if let Some(output) = &self.output {
            output.set_growing(growing);
        }
    }

    /// Whether it runs but stands still, because a growing sound has no more samples yet.
    pub fn waiting(&self) -> bool {
        match &self.output {
            Some(output) => output.waiting(),
            None => {
                self.growing.is_some()
                    && self.anchor.is_some()
                    && self.position() >= self.sound_s()
            }
        }
    }

    pub fn set_volume(&mut self, volume: f32) {
        self.volume = volume;
        if let Some(output) = &self.output {
            output.set_volume(volume);
        }
    }

    /// Publish this clock's time to `shared` (the leader of a compare view).
    pub fn publish_to(&mut self, shared: Arc<SharedTime>) {
        shared.set(self.position());
        self.publish = Some(shared);
    }

    /// Read `shared` instead of running: this clock never starts and plays no audio.
    pub fn follow(&mut self, shared: Arc<SharedTime>) {
        self.stop();
        self.audio = None;
        self.follow = Some(shared);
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
        if self.follow.is_some() {
            return;
        }
        let was_running = self.running();
        let at = self.position();
        self.stop();
        self.audio = pcm;
        self.mix = None;
        self.audio_error = None;
        self.base = at;
        if was_running {
            self.start();
        }
    }

    /// Replace the sound without stopping: a running output plays `pcm` from the same time on (an A/B
    /// toggle, a streamed preview that grew). `gain` is linear.
    pub fn swap_audio(&mut self, pcm: Arc<Pcm>, gain: f32) {
        if self.follow.is_some() {
            return;
        }
        self.gain = gain;
        self.mix = None;
        if self.anchor.is_some() && self.waiting() {
            // Without an output: it goes on from where it stood, not from where the time is by now.
            self.base = self.position();
            self.anchor = Some(Instant::now());
        }
        if let Some(output) = &self.output {
            output.swap(pcm.clone());
            output.set_gain(gain);
        }
        self.audio = Some(pcm);
    }

    /// Play the sum of `sources` (each at its linear gain) instead of one sound. A running output
    /// plays the new mix from the same time on, so solo, mute and gain changes are instant.
    pub fn set_mix(&mut self, sources: Vec<Source>) {
        if self.follow.is_some() {
            return;
        }
        if let Some(output) = &self.output {
            output.swap_mix(sources.clone());
        }
        self.audio = sources.first().map(|s| s.pcm.clone());
        self.mix = Some(sources);
    }

    #[cfg(feature = "dev")]
    pub fn has_audio(&self) -> bool {
        self.audio.is_some()
    }

    pub fn audio_error(&self) -> Option<&str> {
        self.audio_error.as_deref()
    }

    /// Delivered frames and peak over every output this clock has opened.
    #[cfg(feature = "dev")]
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
        if self.running() || self.follow.is_some() {
            return;
        }
        let started = match (&self.mix, self.audio.clone()) {
            (Some(mix), Some(_)) => Some(mix.clone()),
            (None, Some(pcm)) => Some(vec![Source { pcm, gain: 1.0 }]),
            _ => None,
        };
        let started =
            started.map(|s| AudioOutput::start_mix(s, self.base, self.volume, self.growing));
        if let Some(started) = started {
            match started {
                Ok(output) => {
                    output.set_gain(self.gain);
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
        if let Some(shared) = &self.publish {
            shared.set(self.base);
        }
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
