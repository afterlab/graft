//! Loudness after ITU-R BS.1770 (EBU R 128): the K-weighted mean square of every 100 ms hop, summed
//! over the channels, computed with the summary on a media worker. Any range's integrated loudness
//! comes from the 400 ms blocks (75 % overlap) inside it with the absolute (-70 LUFS) and relative
//! (-10 LU) gates, so the readout follows a region without filtering the samples again.

use std::{f64::consts::PI, ops::Range};

use super::pcm::Pcm;

/// Hop between block starts (seconds).
pub const HOP_S: f64 = 0.1;
/// Hops per gating block (400 ms).
const BLOCK_HOPS: usize = 4;
const ABSOLUTE_GATE: f64 = -70.0;
const RELATIVE_GATE: f64 = -10.0;
/// The constant of the loudness formula (BS.1770, equation 2).
const OFFSET: f64 = -0.691;

#[derive(Clone, Copy, Debug)]
struct Biquad {
    b: [f64; 3],
    a: [f64; 2],
    z: [f64; 2],
}

impl Biquad {
    fn run(&mut self, x: f64) -> f64 {
        let y = self.b[0] * x + self.z[0];
        self.z[0] = self.b[1] * x - self.a[0] * y + self.z[1];
        self.z[1] = self.b[2] * x - self.a[1] * y;
        y
    }
}

/// The two K-weighting stages for `rate`: the head-related high shelf and the RLB high pass, from
/// their analogue parameters (the published 48 kHz coefficients are this at 48 kHz).
fn k_weighting(rate: f64) -> [Biquad; 2] {
    let (f0, gain_db, q) = (
        1_681.974_450_955_533,
        3.999_843_853_973_347,
        0.707_175_236_955_419_6,
    );
    let k = (PI * f0 / rate).tan();
    let vh = 10f64.powf(gain_db / 20.0);
    let vb = vh.powf(0.499_666_774_154_541_6);
    let a0 = 1.0 + k / q + k * k;
    let shelf = Biquad {
        b: [
            (vh + vb * k / q + k * k) / a0,
            2.0 * (k * k - vh) / a0,
            (vh - vb * k / q + k * k) / a0,
        ],
        a: [2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0],
        z: [0.0; 2],
    };
    let (f0, q) = (38.135_470_876_024_44, 0.500_327_037_323_877_3);
    let k = (PI * f0 / rate).tan();
    let a0 = 1.0 + k / q + k * k;
    let high_pass = Biquad {
        b: [1.0, -2.0, 1.0],
        a: [2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0],
        z: [0.0; 2],
    };
    [shelf, high_pass]
}

fn lufs(mean_square: f64) -> f64 {
    OFFSET + 10.0 * mean_square.max(f64::MIN_POSITIVE).log10()
}

/// The K-weighted energy of every whole hop of a decode.
#[derive(Clone, Debug, Default)]
pub struct Loudness {
    hops: Vec<f64>,
}

impl Loudness {
    pub fn measure(pcm: &Pcm) -> Self {
        let hop = ((HOP_S * f64::from(pcm.rate)).round() as usize).max(1);
        let count = pcm.frames() / hop;
        let mut hops = vec![0.0f64; count];
        for channel in 0..usize::from(pcm.channels) {
            let mut filters = k_weighting(f64::from(pcm.rate));
            for (h, energy) in hops.iter_mut().enumerate() {
                let mut squares = 0.0;
                for n in h * hop..(h + 1) * hop {
                    let x = f64::from(pcm.at(n, channel));
                    let shelved = filters[0].run(x);
                    let y = filters[1].run(shelved);
                    squares += y * y;
                }
                *energy += squares / hop as f64;
            }
        }
        Self { hops }
    }

    /// Integrated loudness (LUFS) of the seconds `range`; `None` when no 400 ms block fits in it or
    /// every block is below the absolute gate (silence).
    pub fn integrated(&self, range: Range<f64>) -> Option<f64> {
        let first = (range.start.max(0.0) / HOP_S).ceil() as usize;
        let end = ((range.end / HOP_S).floor().max(0.0) as usize).min(self.hops.len());
        if end < first + BLOCK_HOPS {
            return None;
        }
        let blocks: Vec<f64> = (first..=end - BLOCK_HOPS)
            .map(|h| self.hops[h..h + BLOCK_HOPS].iter().sum::<f64>() / BLOCK_HOPS as f64)
            .filter(|&z| lufs(z) > ABSOLUTE_GATE)
            .collect();
        if blocks.is_empty() {
            return None;
        }
        let gate = lufs(blocks.iter().sum::<f64>() / blocks.len() as f64) + RELATIVE_GATE;
        let kept: Vec<f64> = blocks.into_iter().filter(|&z| lufs(z) > gate).collect();
        (!kept.is_empty()).then(|| lufs(kept.iter().sum::<f64>() / kept.len() as f64))
    }
}

/// Decibels of a linear amplitude (-inf for silence).
pub fn db(amplitude: f32) -> f64 {
    20.0 * f64::from(amplitude).log10()
}
