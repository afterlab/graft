//! The audio output: a cpal stream on the default device, or a null sink when `GRAFT_AUDIO_OUT=null`
//! (evidence and test runs never play sound). Both pull samples through one fill routine that
//! advances a cursor in output frames; that cursor is the audio clock the video player follows.
//! An output exists only while playing: pausing drops it and the clock keeps the position. The
//! sound can be replaced while it plays ([`AudioOutput::swap`]: an A/B toggle, a stream that grew):
//! the cursor keeps its time, so the switch is instant and at the same position. The sound can also be
//! a mix of several sources, each with its own gain (a stems view: solo, mute and gain change the gains
//! of the running output).

use std::{
    sync::{
        Arc, RwLock,
        atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed},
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
    out_rate: u32,
    /// Next output frame to deliver: the clock.
    cursor: AtomicU64,
    closed: AtomicBool,
    delivered: AtomicU64,
    peak_bits: AtomicU32,
    origin: Instant,
    stamp_ns: AtomicU64,
}

impl Shared {
    /// Fill `out` (interleaved, `channels` wide) from the cursor, resampling linearly when the
    /// device rate differs from the source, and advance the cursor. Past the end it plays silence
    /// (and keeps counting, so a video outlasting its audio keeps its clock).
    fn fill(&self, out: &mut [f32], channels: usize) {
        let frames = out.len() / channels;
        let start = self.cursor.load(Relaxed);
        let sources = match self.sources.read() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        };
        let gain = f32::from_bits(self.gain_bits.load(Relaxed));
        let mixed = sources.len() > 1;
        let mut peak = 0.0f32;
        for (i, frame) in out.chunks_exact_mut(channels).enumerate() {
            let mut lr = [0.0f32; 2];
            for source in sources.iter().filter(|s| s.gain != 0.0) {
                let pcm = &source.pcm;
                let (n_src, ratio) = (pcm.frames(), f64::from(pcm.rate) / f64::from(self.out_rate));
                let pos = (start + i as u64) as f64 * ratio;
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
            .compare_exchange(start, start + frames as u64, Relaxed, Relaxed)
            .is_ok()
        {
            self.delivered.fetch_add(frames as u64, Relaxed);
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
        Self::start_mix(vec![Source { pcm, gain: 1.0 }], from_s)
    }

    /// Start playing the sum of `sources` (each at its gain) from `from_s` seconds on.
    pub fn start_mix(sources: Vec<Source>, from_s: f64) -> Result<Self, MediaError> {
        if Self::null_requested() {
            let shared = Self::shared(sources, NULL_RATE, from_s);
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
        let shared = Self::shared(sources, config.sample_rate().0, from_s);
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

    fn shared(sources: Vec<Source>, out_rate: u32, from_s: f64) -> Arc<Shared> {
        Arc::new(Shared {
            sources: RwLock::new(Arc::new(sources)),
            gain_bits: AtomicU32::new(1.0f32.to_bits()),
            out_rate,
            cursor: AtomicU64::new((from_s.max(0.0) * f64::from(out_rate)) as u64),
            closed: AtomicBool::new(false),
            delivered: AtomicU64::new(0),
            peak_bits: AtomicU32::new(0),
            origin: Instant::now(),
            stamp_ns: AtomicU64::new(0),
        })
    }

    /// Media time of the sample being delivered now (seconds): the cursor, plus the time since the
    /// sink last pulled, up to a short bound.
    pub fn position(&self) -> f64 {
        let s = &self.shared;
        let base = s.cursor.load(Relaxed) as f64 / f64::from(s.out_rate);
        let since = s.origin.elapsed().as_secs_f64() - s.stamp_ns.load(Relaxed) as f64 * 1e-9;
        base + since.clamp(0.0, MAX_EXTRAPOLATION_S)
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
}
