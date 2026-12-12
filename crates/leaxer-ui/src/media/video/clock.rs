//! The playback clock: media time advanced by the wall clock while playing. AM2's audio output drives
//! the same clock so picture and sound share one position.

use std::time::Instant;

#[derive(Clone, Debug)]
pub struct PlaybackClock {
    /// Media time at `anchor` (seconds).
    base: f64,
    /// Wall-clock start of the running stretch; `None` while stopped.
    anchor: Option<Instant>,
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
        }
    }

    /// Current media time (seconds).
    pub fn position(&self) -> f64 {
        self.base + self.anchor.map_or(0.0, |a| a.elapsed().as_secs_f64())
    }

    pub fn running(&self) -> bool {
        self.anchor.is_some()
    }

    /// Start advancing from the current position.
    pub fn start(&mut self) {
        if self.anchor.is_none() {
            self.anchor = Some(Instant::now());
        }
    }

    /// Stop advancing; the position stays.
    pub fn stop(&mut self) {
        self.base = self.position();
        self.anchor = None;
    }

    /// Jump to `t` and stop; playback restarts the clock when the first frame at `t` arrives.
    pub fn seek(&mut self, t: f64) {
        self.base = t.max(0.0);
        self.anchor = None;
    }
}
