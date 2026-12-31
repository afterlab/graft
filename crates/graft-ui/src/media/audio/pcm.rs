//! Decoded audio: interleaved 16-bit samples, at most two channels, bounded in length. A streamed
//! preview is a [`PcmStream`]: it starts empty and grows as chunks arrive ([`PcmStream::push_f32`]), and
//! every [`PcmStream::snapshot`] shares the samples it already has.

use std::sync::{
    Arc,
    atomic::{AtomicI16, Ordering::Relaxed},
};

/// Longest decode (seconds): a ten-minute stereo clip at 48 kHz is about 115 MB of samples.
pub const MAX_DECODE_S: f64 = 600.0;

/// Samples in one block of a stream, as a power of two.
const BLOCK_BITS: u32 = 16;
const BLOCK: usize = 1 << BLOCK_BITS;

/// Interleaved samples: a whole sound in one piece, or a stream in blocks shared between its snapshots.
#[derive(Clone, Debug)]
pub struct Samples(Store);

#[derive(Clone, Debug)]
enum Store {
    Whole(Arc<[i16]>),
    /// Blocks of [`BLOCK`] samples and how many samples are there. The stream writes only past the length of
    /// every snapshot it has given out, so what a snapshot shows never changes.
    Blocks(Vec<Arc<[AtomicI16]>>, usize),
}

impl From<Vec<i16>> for Samples {
    fn from(samples: Vec<i16>) -> Self {
        Self(Store::Whole(samples.into()))
    }
}

impl Samples {
    pub fn len(&self) -> usize {
        match &self.0 {
            Store::Whole(s) => s.len(),
            Store::Blocks(_, len) => *len,
        }
    }

    pub fn get(&self, index: usize) -> Option<i16> {
        match &self.0 {
            Store::Whole(s) => s.get(index).copied(),
            Store::Blocks(blocks, len) if index < *len => {
                Some(blocks[index >> BLOCK_BITS][index & (BLOCK - 1)].load(Relaxed))
            }
            Store::Blocks(..) => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Pcm {
    pub rate: u32,
    /// 1 or 2.
    pub channels: u16,
    /// Interleaved frames.
    pub samples: Samples,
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
            .map_or(0.0, |s| f32::from(s) / 32768.0)
    }

    /// The whole sound as a 16-bit WAV file.
    pub fn to_wav(&self) -> Vec<u8> {
        let samples = self.frames() * usize::from(self.channels);
        let (bytes, block) = (samples as u32 * 2, self.channels * 2);
        let mut out = Vec::with_capacity(44 + samples * 2);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + bytes).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&self.channels.to_le_bytes());
        out.extend_from_slice(&self.rate.to_le_bytes());
        out.extend_from_slice(&(self.rate * u32::from(block)).to_le_bytes());
        out.extend_from_slice(&block.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&bytes.to_le_bytes());
        for i in 0..samples {
            out.extend_from_slice(&self.samples.get(i).unwrap_or(0).to_le_bytes());
        }
        out
    }

    /// Frame `index` mixed to mono, in -1..1.
    pub fn mono(&self, index: usize) -> f32 {
        let channels = usize::from(self.channels.max(1));
        let start = index * channels;
        if start + channels > self.samples.len() {
            return 0.0;
        }
        let sum: f32 = (start..start + channels)
            .filter_map(|i| self.samples.get(i))
            .map(f32::from)
            .sum();
        sum / channels as f32 / 32768.0
    }
}

/// A streamed sound while it grows: the only writer of its blocks.
#[derive(Debug)]
pub struct PcmStream(Pcm);

impl PcmStream {
    /// No samples yet, at `rate` with `channels` (kept to two).
    pub fn new(rate: u32, channels: u16) -> Self {
        Self(Pcm {
            rate: rate.max(1),
            channels: channels.clamp(1, 2),
            samples: Samples(Store::Blocks(Vec::new(), 0)),
            truncated: false,
        })
    }

    /// The sound so far. It shares the samples with the stream and with every other snapshot.
    pub fn snapshot(&self) -> Arc<Pcm> {
        Arc::new(self.0.clone())
    }

    /// Append interleaved float samples with `channels` per frame (the first two are kept; a mono
    /// chunk fills both sides of a stereo stream), up to [`MAX_DECODE_S`].
    pub fn push_f32(&mut self, data: &[f32], channels: usize) {
        let channels = channels.max(1);
        let keep = usize::from(self.0.channels);
        let limit = (MAX_DECODE_S * f64::from(self.0.rate)) as usize;
        let room = limit.saturating_sub(self.0.frames());
        if data.len() / channels > room {
            self.0.truncated = true;
        }
        let Store::Blocks(blocks, len) = &mut self.0.samples.0 else {
            return;
        };
        for frame in data.chunks_exact(channels).take(room) {
            for ch in 0..keep {
                let v = frame[ch.min(channels - 1)];
                if *len == blocks.len() * BLOCK {
                    blocks.push((0..BLOCK).map(|_| AtomicI16::new(0)).collect());
                }
                blocks[*len >> BLOCK_BITS][*len & (BLOCK - 1)]
                    .store((v.clamp(-1.0, 1.0) * f32::from(i16::MAX)) as i16, Relaxed);
                *len += 1;
            }
        }
    }
}

#[cfg(test)]
impl Pcm {
    /// How many of the samples are not the very ones `before` holds: written, or copied, since then.
    pub fn samples_not_shared_with(&self, before: &Pcm) -> usize {
        let (Store::Blocks(new, len), Store::Blocks(old, had)) =
            (&self.samples.0, &before.samples.0)
        else {
            return self.samples.len();
        };
        (0..new.len())
            .map(|i| {
                let filled = |n: usize| n.saturating_sub(i * BLOCK).min(BLOCK);
                let same = old.get(i).is_some_and(|o| Arc::ptr_eq(o, &new[i]));
                filled(*len) - if same { filled(*had) } else { 0 }
            })
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stream_grows_without_copying_what_it_has() {
        let mut stream = PcmStream::new(48_000, 2);
        let mut before = stream.snapshot();
        let piece: Vec<f32> = (0..9_600).map(|n| n as f32 / 9_600.0).collect();
        for n in 1..=50 {
            stream.push_f32(&piece, 2);
            let now = stream.snapshot();
            assert_eq!(
                now.samples_not_shared_with(&before),
                piece.len(),
                "piece {n}"
            );
            assert_eq!(now.samples.len(), n * piece.len());
            before = now;
        }
        // An older snapshot still shows what it showed, and pieces join sample for sample.
        assert_eq!(before.frames(), 50 * 4_800);
        for i in 0..before.samples.len() {
            let want = (piece[i % piece.len()] * f32::from(i16::MAX)) as i16;
            assert_eq!(before.samples.get(i), Some(want), "sample {i}");
        }
        let first = stream.snapshot();
        stream.push_f32(&piece, 2);
        assert_eq!(first.samples.get(first.samples.len()), None);
    }

    #[test]
    fn a_stream_keeps_two_channels_and_ten_minutes() {
        let mut stream = PcmStream::new(100, 2);
        stream.push_f32(&[0.5, -0.5, 0.25, 1.0, -1.0, 0.0], 3);
        stream.push_f32(&[0.5], 1);
        let pcm = stream.snapshot();
        let got: Vec<i16> = (0..6).filter_map(|i| pcm.samples.get(i)).collect();
        assert_eq!(got, [16_383, -16_383, 32_767, -32_767, 16_383, 16_383]);
        stream.push_f32(&vec![0.0; 60_001], 1);
        let pcm = stream.snapshot();
        assert_eq!((pcm.frames(), pcm.truncated), (60_000, true));
    }
}
