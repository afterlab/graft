//! The audio output: a cpal stream on the default device, or a null sink when `GRAFT_AUDIO_OUT=null`
//! (evidence and test runs never play sound). Both pull samples through one fill routine that
//! advances a cursor in output frames; that cursor is the audio clock the video player follows.
//! An output exists only while playing: pausing drops it and the clock keeps the position. The
//! sound can be replaced while it plays ([`AudioOutput::swap`]: an A/B toggle, a stream that grew):
//! the cursor keeps its time, so the switch is instant and at the same position. The sound can also be
//! a mix of several sources, each with its own gain (a stems view: solo, mute and gain change the gains
//! of the running output).
//!
//! A streamed sound ([`Growing`]) may run dry, because its pieces come from a node that is still at work. The fill routine sees
//! that itself, so nothing depends on a window being drawn: the last samples fade out, the cursor stays where the sound ends,
//! and once a cushion is there it fades in from the very next sample. Nothing is skipped and nothing is heard twice.

use std::{
    sync::{
        Arc, RwLock,
        atomic::{
            AtomicBool, AtomicU32, AtomicU64,
            Ordering::{Acquire, Relaxed, Release},
        },
    },
    thread,
    time::{Duration, Instant},
};

use cpal::{
    SampleFormat,
    traits::{DeviceTrait, HostTrait, StreamTrait},
};

use super::pcm::Pcm;
use crate::media::MediaError;

pub const ENV_OUT: &str = "GRAFT_AUDIO_OUT";
/// Rate and tick of the null sink: it consumes samples in real time, as a device would.
const NULL_RATE: u32 = 48_000;
const NULL_CHUNK: usize = 4096;
/// The clock interpolates between callbacks for at most this long.
const MAX_EXTRAPOLATION_S: f64 = 0.05;
/// Fade before the sound runs dry and after it starts again, and of a change of the volume.
const FADE_S: f64 = 0.02;

/// How a sound plays that still gets more samples.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Growing {
    /// Seconds that have to be there before it goes on after it ran dry.
    pub cushion_s: f64,
    /// Start with whatever is there; else the start waits for the cushion too.
    pub eager: bool,
}

/// What reached the sink, for the playback logs.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DeliveryStats {
    pub null_sink: bool,
    pub out_rate: u32,
    /// Output frames handed to the sink while playing, over every output of this clock.
    pub delivered_frames: u64,
    /// Largest absolute sample handed to the sink (0..1).
    pub peak: f32,
}

/// One sound of a mix and its linear gain.
#[derive(Clone)]
pub struct Source {
    pub pcm: Arc<Pcm>,
    pub gain: f32,
}

/// State shared between the owner, the sink's callback and the null sink's thread.
struct Shared {
    /// The sounds being played (summed); replaced in place by `swap` and `swap_mix`.
    sources: RwLock<Arc<Vec<Source>>>,
    /// Linear gain (f32 bits): loudness matching of an A/B compare.
    gain_bits: AtomicU32,
    /// The listener's volume (f32 bits), and what the last block ended with on its way there.
    volume_bits: AtomicU32,
    volume_now: AtomicU32,
    /// The sound gets more samples: what is there now is not its end.
    growing: AtomicBool,
    /// Output frames that have to be ahead of the cursor before a dry output goes on.
    cushion: AtomicU64,
    /// It ran dry and waits for the cushion.
    dry: AtomicBool,
    /// The fade around a dry stretch (f32 bits): 0 silent, 1 full.
    fade_bits: AtomicU32,
    out_rate: u32,
    /// Next output frame to deliver: the clock.
    cursor: AtomicU64,
    closed: AtomicBool,
    delivered: AtomicU64,
    peak_bits: AtomicU32,
    origin: Instant,
    stamp_ns: AtomicU64,
}

fn load(bits: &AtomicU32) -> f32 {
    f32::from_bits(bits.load(Relaxed))
}

fn store(bits: &AtomicU32, value: f32) {
    bits.store(value.to_bits(), Relaxed);
}

impl Shared {
    fn sources(&self) -> Arc<Vec<Source>> {
        match self.sources.read() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    /// The output frames that can be made of what a growing sound has: up to its last sample, which needs no next one.
    fn available(&self, sources: &[Source]) -> u64 {
        sources.first().map_or(0, |s| match s.pcm.frames() {
            0 => 0,
            n => ((n - 1) as f64 * f64::from(self.out_rate) / f64::from(s.pcm.rate)) as u64 + 1,
        })
    }

    fn set_growing(&self, growing: Option<Growing>) {
        if let Some(g) = growing {
            let cushion = (g.cushion_s.max(0.0) * f64::from(self.out_rate)) as u64;
            self.cushion.store(cushion.max(1), Relaxed);
        }
        // After the sounds: a fill that reads `false` here also reads the sounds this belongs to.
        self.growing.store(growing.is_some(), Release);
    }

    /// Whether a growing sound stands still for want of samples.
    fn waiting(&self) -> bool {
        self.growing.load(Acquire) && self.dry.load(Relaxed) && {
            let ahead = self.available(&self.sources());
            ahead.saturating_sub(self.cursor.load(Relaxed)) < self.cushion.load(Relaxed)
        }
    }

    /// Fill `out` (interleaved, `channels` wide) from the cursor, resampling linearly when the
    /// device rate differs from the source, and advance the cursor. Past the end it plays silence
    /// (and keeps counting, so a video outlasting its audio keeps its clock), but a growing sound holds
    /// the cursor there.
    fn fill(&self, out: &mut [f32], channels: usize) {
        let start = self.cursor.load(Relaxed);
        let growing = self.growing.load(Acquire);
        let sources = self.sources();
        let gain = load(&self.gain_bits);
        let (volume, mut volume_now) = (load(&self.volume_bits), load(&self.volume_now));
        let step = 1.0 / (FADE_S * f64::from(self.out_rate)).max(1.0) as f32;
        let end = match growing {
            true => self.available(&sources),
            false => u64::MAX,
        };
        let mut dry = growing && self.dry.load(Relaxed);
        if dry && end.saturating_sub(start) >= self.cushion.load(Relaxed) {
            dry = false;
        }
        let mut fade = load(&self.fade_bits);
        let mixed = sources.len() > 1;
        let mut peak = 0.0f32;
        let mut played = 0u64;
        for frame in out.chunks_exact_mut(channels) {
            let at = start + played;
            dry |= at >= end;
            if dry {
                fade = 0.0;
                frame.fill(0.0);
                continue;
            }
            played += 1;
            volume_now += (volume - volume_now).clamp(-step, step);
            // The last sample there is so far is silent already.
            fade = (fade + step).min(1.0).min((end - at - 1) as f32 * step);
            let gain = gain * volume_now * fade;
            let mut lr = [0.0f32; 2];
            for source in sources.iter().filter(|s| s.gain != 0.0) {
                let pcm = &source.pcm;
                let (n_src, ratio) = (pcm.frames(), f64::from(pcm.rate) / f64::from(self.out_rate));
                let pos = at as f64 * ratio;
                let (idx, frac) = (pos as usize, (pos - pos.floor()) as f32);
                if idx < n_src {
                    for (ch, v) in lr.iter_mut().enumerate() {
                        let a = pcm.at(idx, ch);
                        let b = if idx + 1 < n_src {
                            pcm.at(idx + 1, ch)
                        } else {
                            a
                        };
                        *v += (a + (b - a) * frac) * gain * source.gain;
                    }
                }
            }
            if mixed {
                // A sum of sources can pass full scale; a single sound is left as it is.
                lr = lr.map(|v| v.clamp(-1.0, 1.0));
            }
            match channels {
                1 => frame[0] = (lr[0] + lr[1]) * 0.5,
                _ => {
                    frame.fill(0.0);
                    frame[0] = lr[0];
                    frame[1] = lr[1];
                }
            }
            peak = frame.iter().fold(peak, |p, s| p.max(s.abs()));
        }
        // A seek that landed meanwhile wins: this block was cut from the old position.
        if self
            .cursor
            .compare_exchange(start, start + played, Relaxed, Relaxed)
            .is_ok()
        {
            self.dry.store(dry, Relaxed);
            store(&self.fade_bits, fade);
            store(&self.volume_now, volume_now);
            self.delivered.fetch_add(played, Relaxed);
            self.peak_bits.fetch_max(peak.to_bits(), Relaxed);
            self.stamp_ns
                .store(self.origin.elapsed().as_nanos() as u64, Relaxed);
        }
    }
}

enum Sink {
    Null,
    Device(#[allow(dead_code)] cpal::Stream),
}

/// A running output. Dropping it stops the sink.
pub struct AudioOutput {
    shared: Arc<Shared>,
    sink: Sink,
}

impl Drop for AudioOutput {
    fn drop(&mut self) {
        self.shared.closed.store(true, Relaxed);
    }
}

fn device_error(e: impl std::fmt::Display) -> MediaError {
    MediaError::Unsupported(format!("no audio output: {e}"))
}

impl AudioOutput {
    /// Whether `GRAFT_AUDIO_OUT` selects the null sink (a test always takes it).
    pub fn null_requested() -> bool {
        cfg!(test) || std::env::var(ENV_OUT).is_ok_and(|v| v.eq_ignore_ascii_case("null"))
    }

    /// Start playing `pcm` from `from_s` seconds on the default device (or the null sink).
    pub fn start(pcm: Arc<Pcm>, from_s: f64) -> Result<Self, MediaError> {
        Self::start_mix(vec![Source { pcm, gain: 1.0 }], from_s, 1.0, None)
    }

    /// Start playing the sum of `sources` (each at its gain) from `from_s` seconds on, at `volume`. `growing`: it is one
    /// sound that gets more samples.
    pub fn start_mix(
        sources: Vec<Source>,
        from_s: f64,
        volume: f32,
        growing: Option<Growing>,
    ) -> Result<Self, MediaError> {
        if Self::null_requested() {
            let shared = Self::shared(sources, NULL_RATE, from_s, volume, growing);
            spawn_null(shared.clone())?;
            return Ok(Self {
                shared,
                sink: Sink::Null,
            });
        }
        let device = cpal::default_host()
            .default_output_device()
            .ok_or_else(|| device_error("the system has no default output device"))?;
        let config = device.default_output_config().map_err(device_error)?;
        let (channels, format) = (usize::from(config.channels()), config.sample_format());
        let shared = Self::shared(sources, config.sample_rate().0, from_s, volume, growing);
        let (callback, err) = (shared.clone(), |e| tracing::warn!("audio output: {e}"));
        let stream_config = config.into();
        let stream = match format {
            SampleFormat::F32 => device.build_output_stream(
                &stream_config,
                move |data: &mut [f32], _| callback.fill(data, channels),
                err,
                None,
            ),
            SampleFormat::I16 => {
                let mut scratch = Vec::new();
                device.build_output_stream(
                    &stream_config,
                    move |data: &mut [i16], _| {
                        scratch.resize(data.len(), 0.0);
                        callback.fill(&mut scratch, channels);
                        for (o, s) in data.iter_mut().zip(&scratch) {
                            *o = (s.clamp(-1.0, 1.0) * f32::from(i16::MAX)) as i16;
                        }
                    },
                    err,
                    None,
                )
            }
            SampleFormat::U16 => {
                let mut scratch = Vec::new();
                device.build_output_stream(
                    &stream_config,
                    move |data: &mut [u16], _| {
                        scratch.resize(data.len(), 0.0);
                        callback.fill(&mut scratch, channels);
                        for (o, s) in data.iter_mut().zip(&scratch) {
                            *o = ((s.clamp(-1.0, 1.0) * 0.5 + 0.5) * f32::from(u16::MAX)) as u16;
                        }
                    },
                    err,
                    None,
                )
            }
            other => {
                return Err(device_error(format!(
                    "sample format {other:?} is not supported"
                )));
            }
        }
        .map_err(device_error)?;
        stream.play().map_err(device_error)?;
        Ok(Self {
            shared,
            sink: Sink::Device(stream),
        })
    }

    fn shared(
        sources: Vec<Source>,
        out_rate: u32,
        from_s: f64,
        volume: f32,
        growing: Option<Growing>,
    ) -> Arc<Shared> {
        let shared = Shared {
            sources: RwLock::new(Arc::new(sources)),
            gain_bits: AtomicU32::new(1.0f32.to_bits()),
            volume_bits: AtomicU32::new(volume.to_bits()),
            volume_now: AtomicU32::new(volume.to_bits()),
            growing: AtomicBool::new(false),
            cushion: AtomicU64::new(1),
            dry: AtomicBool::new(false),
            fade_bits: AtomicU32::new(1.0f32.to_bits()),
            out_rate,
            // Rounded, so that a position taken from the cursor comes back to it.
            cursor: AtomicU64::new((from_s.max(0.0) * f64::from(out_rate)).round() as u64),
            closed: AtomicBool::new(false),
            delivered: AtomicU64::new(0),
            peak_bits: AtomicU32::new(0),
            origin: Instant::now(),
            stamp_ns: AtomicU64::new(0),
        };
        shared.set_growing(growing);
        if growing.is_some_and(|g| !g.eager) {
            let ahead = shared.available(&shared.sources());
            let ahead = ahead.saturating_sub(shared.cursor.load(Relaxed));
            shared
                .dry
                .store(ahead < shared.cushion.load(Relaxed), Relaxed);
        }
        Arc::new(shared)
    }

    /// Media time of the sample being delivered now (seconds): the cursor, plus the time since the
    /// sink last pulled, up to a short bound.
    pub fn position(&self) -> f64 {
        let s = &self.shared;
        let base = s.cursor.load(Relaxed) as f64 / f64::from(s.out_rate);
        if s.growing.load(Acquire) {
            if s.dry.load(Relaxed) {
                return base;
            }
            let end = s.available(&s.sources()) as f64 / f64::from(s.out_rate);
            return (base + self.since_pull()).min(end.max(base));
        }
        base + self.since_pull()
    }

    fn since_pull(&self) -> f64 {
        let s = &self.shared;
        let since = s.origin.elapsed().as_secs_f64() - s.stamp_ns.load(Relaxed) as f64 * 1e-9;
        since.clamp(0.0, MAX_EXTRAPOLATION_S)
    }

    /// The sound gets more samples, or (`None`) what is there now is all of it.
    pub fn set_growing(&self, growing: Option<Growing>) {
        self.shared.set_growing(growing);
    }

    /// Whether it stands still until more samples have come.
    pub fn waiting(&self) -> bool {
        self.shared.waiting()
    }

    /// The listener's volume (linear), reached within a short fade.
    pub fn set_volume(&self, volume: f32) {
        store(&self.shared.volume_bits, volume);
    }

    /// Play `pcm` from the current position on (the time is kept, so the switch is instant).
    pub fn swap(&self, pcm: Arc<Pcm>) {
        self.swap_mix(vec![Source { pcm, gain: 1.0 }]);
    }

    /// Play the sum of `sources` from the current position on (solo, mute or gain changed, or a
    /// stem arrived): the time is kept.
    pub fn swap_mix(&self, sources: Vec<Source>) {
        let sources = Arc::new(sources);
        match self.shared.sources.write() {
            Ok(mut guard) => *guard = sources,
            Err(poisoned) => *poisoned.into_inner() = sources,
        }
    }

    /// Linear gain applied to every sample (1 = as decoded).
    pub fn set_gain(&self, gain: f32) {
        self.shared.gain_bits.store(gain.to_bits(), Relaxed);
    }

    pub fn stats(&self) -> DeliveryStats {
        let s = &self.shared;
        DeliveryStats {
            null_sink: matches!(self.sink, Sink::Null),
            out_rate: s.out_rate,
            delivered_frames: s.delivered.load(Relaxed),
            peak: f32::from_bits(s.peak_bits.load(Relaxed)),
        }
    }
}

/// A sixteenth of a chunk: the null sink pulls about that often, like a device with small buffers.
fn null_tick() -> Duration {
    // Derived from the chunk size and rate (not a design value), so it is computed, not a literal.
    Duration::try_from_secs_f64(NULL_CHUNK as f64 / f64::from(NULL_RATE) / 16.0).unwrap_or_default()
}

/// The null sink: a thread that pulls stereo samples at the real-time rate and discards them.
fn spawn_null(shared: Arc<Shared>) -> Result<(), MediaError> {
    thread::Builder::new()
        .name("graft-audio-null".into())
        .spawn(move || {
            let mut buffer = vec![0.0f32; NULL_CHUNK * 2];
            let (mut last, mut owed) = (Instant::now(), 0.0f64);
            // The first pull is stamped now, so the position is exact from the start.
            shared
                .stamp_ns
                .store(shared.origin.elapsed().as_nanos() as u64, Relaxed);
            while !shared.closed.load(Relaxed) {
                thread::sleep(null_tick());
                let now = Instant::now();
                owed += (now - last).as_secs_f64() * f64::from(NULL_RATE);
                last = now;
                let mut frames = owed as usize;
                owed -= frames as f64;
                while frames > 0 {
                    let n = frames.min(NULL_CHUNK);
                    shared.fill(&mut buffer[..n * 2], 2);
                    frames -= n;
                }
            }
        })
        .map(drop)
        .map_err(|e| MediaError::Spawn {
            tool: "audio sink",
            reason: e.to_string(),
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media::audio::pcm::PcmStream;

    fn constant(level: i16) -> Arc<Pcm> {
        Arc::new(Pcm {
            rate: 48_000,
            channels: 1,
            samples: vec![level; 64].into(),
            truncated: false,
        })
    }

    #[test]
    fn a_mix_sums_its_sources_at_their_gains() {
        let (a, b) = (constant(8192), constant(8192));
        let shared = AudioOutput::shared(
            vec![Source { pcm: a, gain: 1.0 }, Source { pcm: b, gain: 0.5 }],
            48_000,
            0.0,
            1.0,
            None,
        );
        let mut out = [0.0f32; 8];
        shared.fill(&mut out, 2);
        assert!(out.iter().all(|v| (v - 0.375).abs() < 1e-4), "{out:?}");
        // A gain of 0 (muted, or not soloed) leaves the source out.
        *shared.sources.write().unwrap() = Arc::new(vec![
            Source {
                pcm: constant(8192),
                gain: 0.0,
            },
            Source {
                pcm: constant(16384),
                gain: 1.0,
            },
        ]);
        shared.fill(&mut out, 2);
        assert!(out.iter().all(|v| (v - 0.5).abs() < 1e-4), "{out:?}");
    }

    const CUSHION: Growing = Growing {
        cushion_s: 0.1,
        eager: false,
    };

    /// A stream whose frame `n` holds a value that tells `n`, in the samples and pieces the test gives.
    struct Counted {
        stream: PcmStream,
        next: usize,
    }

    impl Counted {
        fn new(rate: u32) -> Self {
            Self {
                stream: PcmStream::new(rate, 2),
                next: 0,
            }
        }

        /// Left: 1 to 30,000 in turn (so 0 is silence). Right: always full.
        fn left(n: usize) -> i16 {
            (n % 30_000) as i16 + 1
        }

        fn more(&mut self, frames: usize) -> Arc<Vec<Source>> {
            let piece: Vec<f32> = (self.next..self.next + frames)
                .flat_map(|n| [(f32::from(Self::left(n)) + 0.5) / f32::from(i16::MAX), 1.0])
                .collect();
            self.next += frames;
            self.stream.push_f32(&piece, 2);
            Arc::new(vec![Source {
                pcm: self.stream.snapshot(),
                gain: 1.0,
            }])
        }
    }

    /// The samples as they were before the fade, which the full right side tells. The fully faded ones give `None`.
    fn unfaded(out: &[f32]) -> Vec<Option<i16>> {
        let full = f32::from(i16::MAX) / 32768.0;
        out.as_chunks::<2>()
            .0
            .iter()
            .map(|[l, r]| (*r > 0.01).then(|| (l / (r / full) * 32768.0).round() as i16))
            .collect()
    }

    /// Late pieces, with nobody drawing anything: what is heard is the sound, each sample once and in order, with silence
    /// in between, and it goes on only when the cushion is there.
    #[test]
    fn a_stream_that_runs_dry_holds_its_place_and_goes_on_with_the_next_sample() {
        let mut sound = Counted::new(NULL_RATE);
        let first = sound.more(12_000);
        let shared = AudioOutput::shared(first.to_vec(), NULL_RATE, 0.0, 1.0, Some(CUSHION));
        let mut heard = Vec::new();
        let mut positions = Vec::new();
        let mut out = vec![0.0f32; 480 * 2];
        // 10 ms a block; 20 ms of sound come every fifth block, so it runs dry again and again.
        for block in 0..400 {
            if block >= 50 && block % 5 == 0 {
                *shared.sources.write().unwrap() = sound.more(960);
            }
            shared.fill(&mut out, 2);
            heard.extend_from_slice(&out);
            positions.push(shared.cursor.load(Relaxed));
            assert!(positions[block] <= sound.next as u64, "past what there is");
        }
        let played = shared.cursor.load(Relaxed) as usize;
        assert_eq!(shared.delivered.load(Relaxed) as usize, played);
        assert_eq!(positions[24..50], [12_000; 26], "held at the end of the first piece");
        // Silence taken out, the cursor's frames are the sound's frames in order.
        let left: Vec<f32> = heard.as_chunks::<2>().0.iter().map(|f| f[0]).collect();
        let silent = left.iter().filter(|v| **v == 0.0).count();
        assert!(silent >= left.len() - played, "it never plays more than it counts");
        let mut last = None;
        let mut seen = 0;
        for sample in unfaded(&heard).into_iter().flatten() {
            seen += 1;
            if let Some(before) = last {
                // The quietest hundredth of a fade is left out on both sides of a silence.
                let step = i32::from(sample) - i32::from(before);
                let step = if step < -20_000 { step + 30_000 } else { step };
                assert!((1..=60).contains(&step), "{before} then {sample}");
            }
            last = Some(sample);
        }
        assert!(seen > played * 9 / 10, "{seen} of {played} heard");
        // No clicks: no jump between two frames bigger than a fade step or the sound itself makes.
        let right: Vec<f32> = heard.as_chunks::<2>().0.iter().map(|f| f[1]).collect();
        let jump = right.windows(2).map(|w| (w[1] - w[0]).abs());
        assert!(jump.fold(0.0, f32::max) < 0.003);
    }

    #[test]
    fn a_dry_stream_waits_for_its_cushion_and_plays_its_end_without_one() {
        let mut sound = Counted::new(NULL_RATE);
        let first = sound.more(4_000);
        let shared = AudioOutput::shared(first.to_vec(), NULL_RATE, 0.0, 1.0, Some(CUSHION));
        let mut out = vec![0.0f32; 1_000 * 2];
        shared.fill(&mut out, 2);
        assert_eq!(shared.cursor.load(Relaxed), 0, "4,000 of the 4,800 frames are there");
        assert!(shared.waiting());
        *shared.sources.write().unwrap() = sound.more(1_000);
        assert!(!shared.waiting());
        for _ in 0..8 {
            shared.fill(&mut out, 2);
        }
        assert_eq!(shared.cursor.load(Relaxed), 5_000);
        assert!(shared.waiting());
        // The last piece is shorter than the cushion: it plays because there is no more.
        *shared.sources.write().unwrap() = sound.more(500);
        shared.fill(&mut out, 2);
        assert_eq!(shared.cursor.load(Relaxed), 5_000);
        shared.set_growing(None);
        shared.fill(&mut out, 2);
        assert!(!shared.waiting());
        assert_eq!(shared.cursor.load(Relaxed), 6_000, "past the end it counts on, as for every sound");
        assert!(out[400 * 2] > 0.0 && out[600 * 2] == 0.0);
    }

    #[test]
    fn a_stream_at_another_rate_holds_and_goes_on_too() {
        let mut sound = Counted::new(44_100);
        let first = sound.more(4_410);
        let eager = Growing {
            eager: true,
            ..CUSHION
        };
        let shared = AudioOutput::shared(first.to_vec(), NULL_RATE, 0.0, 1.0, Some(eager));
        let mut out = vec![0.0f32; 480 * 2];
        for _ in 0..20 {
            shared.fill(&mut out, 2);
        }
        let end = shared.cursor.load(Relaxed);
        assert_eq!(end, 4_799, "the output frames that need no later sample");
        *shared.sources.write().unwrap() = sound.more(8_820);
        shared.fill(&mut out, 2);
        assert_eq!(shared.cursor.load(Relaxed), end + 480);
    }

    #[test]
    fn a_change_of_the_volume_makes_no_step() {
        let shared = AudioOutput::shared(
            vec![Source {
                pcm: Arc::new(Pcm {
                    rate: NULL_RATE,
                    channels: 1,
                    samples: vec![16_384; 9_600].into(),
                    truncated: false,
                }),
                gain: 1.0,
            }],
            NULL_RATE,
            0.0,
            1.0,
            None,
        );
        let mut out = vec![0.0f32; 1_920 * 2];
        store(&shared.volume_bits, 0.0);
        shared.fill(&mut out, 2);
        let left: Vec<f32> = out.as_chunks::<2>().0.iter().map(|f| f[0]).collect();
        assert!(left.windows(2).all(|w| (w[1] - w[0]).abs() < 0.001));
        assert_eq!(left.last(), Some(&0.0));
        store(&shared.volume_bits, 1.0);
        shared.fill(&mut out, 2);
        assert!((out[1_919 * 2] - 0.5).abs() < 1e-5);
    }
}
