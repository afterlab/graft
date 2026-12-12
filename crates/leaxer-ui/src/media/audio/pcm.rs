//! Decoded audio: interleaved 16-bit samples, at most two channels, bounded in length.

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
}
