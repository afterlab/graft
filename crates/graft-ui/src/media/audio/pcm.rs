//! Decoded audio: interleaved 16-bit samples, at most two channels, bounded in length. A streamed
//! preview starts empty and grows as chunks arrive ([`Pcm::push_f32`]).

/// Longest decode (seconds): a ten-minute stereo clip at 48 kHz is about 115 MB of samples.
pub const MAX_DECODE_S: f64 = 600.0;

#[derive(Clone, Debug)]
pub struct Pcm {
    pub rate: u32,
    /// 1 or 2.
    pub channels: u16,
    /// Interleaved frames.
    pub samples: Vec<i16>,
    /// The file is longer than [`MAX_DECODE_S`]; only its start was decoded.
    pub truncated: bool,
}

impl Pcm {
    /// No samples yet: the start of a streamed preview at `rate` with `channels` (kept to two).
    pub fn empty(rate: u32, channels: u16) -> Self {
        Self {
            rate: rate.max(1),
            channels: channels.clamp(1, 2),
            samples: Vec::new(),
            truncated: false,
        }
    }

    pub fn frames(&self) -> usize {
        self.samples.len() / usize::from(self.channels.max(1))
    }

    pub fn duration_s(&self) -> f64 {
        self.frames() as f64 / f64::from(self.rate.max(1))
    }

    /// Sample `channel` of frame `index` in -1..1 (the last channel repeats for a mono source).
    pub fn at(&self, index: usize, channel: usize) -> f32 {
        let channel = channel.min(usize::from(self.channels) - 1);
        self.samples
            .get(index * usize::from(self.channels) + channel)
            .map_or(0.0, |&s| f32::from(s) / 32768.0)
    }

    /// Frame `index` mixed to mono, in -1..1.
    pub fn mono(&self, index: usize) -> f32 {
        let channels = usize::from(self.channels.max(1));
        let start = index * channels;
        self.samples.get(start..start + channels).map_or(0.0, |f| {
            f.iter().map(|&s| f32::from(s)).sum::<f32>() / channels as f32 / 32768.0
        })
    }

    /// Append interleaved float samples with `channels` per frame (the first two are kept; a mono
    /// chunk fills both sides of a stereo stream), up to [`MAX_DECODE_S`].
    pub fn push_f32(&mut self, data: &[f32], channels: usize) {
        let channels = channels.max(1);
        let keep = usize::from(self.channels);
        let limit = (MAX_DECODE_S * f64::from(self.rate)) as usize;
        let room = limit.saturating_sub(self.frames());
        let frames = data.len() / channels;
        if frames > room {
            self.truncated = true;
        }
        self.samples.reserve(frames.min(room) * keep);
        for frame in data.chunks_exact(channels).take(room) {
            for ch in 0..keep {
                let v = frame[ch.min(channels - 1)];
                self.samples
                    .push((v.clamp(-1.0, 1.0) * f32::from(i16::MAX)) as i16);
            }
        }
    }
}
