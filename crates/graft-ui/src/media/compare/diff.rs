//! Per-channel difference of two pictures with a gain, and the numbers that say how big the drift is.
//! The pictures are not resized: when their sizes differ the overlap of their top-left corners is
//! compared and the caller reports the size difference (contract §4.5).

use image::RgbaImage;

/// A channel differing by more than this counts as a changed pixel (rounding noise stays out).
const CHANGED_THRESHOLD: u8 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gain {
    X1,
    X4,
    X16,
}

impl Gain {
    pub const ALL: [Gain; 3] = [Gain::X1, Gain::X4, Gain::X16];

    /// The next gain in the cycle 1, 4, 16, 1.
    pub fn next(self) -> Gain {
        match self {
            Gain::X1 => Gain::X4,
            Gain::X4 => Gain::X16,
            Gain::X16 => Gain::X1,
        }
    }

    pub fn factor(self) -> u32 {
        match self {
            Gain::X1 => 1,
            Gain::X4 => 4,
            Gain::X16 => 16,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Gain::X1 => "1\u{d7}",
            Gain::X4 => "4\u{d7}",
            Gain::X16 => "16\u{d7}",
        }
    }
}

/// A 4-byte-per-pixel picture (any channel order, alpha last) borrowed from its texture.
#[derive(Clone, Copy)]
pub struct Pixels<'a> {
    pub data: &'a [u8],
    pub size: (u32, u32),
}

#[derive(Clone, Debug, PartialEq)]
pub struct DiffStats {
    /// The region both pictures cover.
    pub overlap: (u32, u32),
    /// Mean absolute difference per channel (red, green, blue), 0..255.
    pub mean: [f32; 3],
    pub mean_all: f32,
    pub max: u8,
    /// Share of overlap pixels with a channel above the threshold, in percent.
    pub changed_percent: f32,
}

pub struct Diff {
    /// The overlap, one absolute difference per channel times the gain; same channel order as the inputs.
    pub image: RgbaImage,
    pub stats: DiffStats,
}

/// The first `width` pixels of row `y`.
fn row_of<'a>(p: &Pixels<'a>, y: usize, width: usize) -> &'a [u8] {
    let start = y * p.size.0 as usize * 4;
    &p.data[start..start + width * 4]
}

/// `a` and `b` hold B, G, R, A bytes (the order textures use); the output keeps that order.
pub fn compute(a: Pixels, b: Pixels, gain: Gain) -> Diff {
    let (w, h) = (a.size.0.min(b.size.0), a.size.1.min(b.size.1));
    let (w_us, factor) = (w as usize, gain.factor());
    let mut out = vec![0u8; w_us * h as usize * 4];
    let (mut sums, mut max, mut changed) = ([0u64; 3], 0u8, 0u64);
    for y in 0..h as usize {
        let (ra, rb) = (row_of(&a, y, w_us), row_of(&b, y, w_us));
        let ro = &mut out[y * w_us * 4..(y + 1) * w_us * 4];
        for ((pa, pb), po) in ra
            .as_chunks::<4>()
            .0
            .iter()
            .zip(rb.chunks_exact(4))
            .zip(ro.chunks_exact_mut(4))
        {
            let mut over = false;
            for c in 0..3 {
                let d = pa[c].abs_diff(pb[c]);
                sums[c] += u64::from(d);
                max = max.max(d);
                over |= d > CHANGED_THRESHOLD;
                po[c] = (u32::from(d) * factor).min(255) as u8;
            }
            po[3] = 255;
            changed += u64::from(over);
        }
    }
    let pixels = (u64::from(w) * u64::from(h)).max(1) as f32;
    let mean = [sums[2], sums[1], sums[0]].map(|s| s as f32 / pixels);
    Diff {
        image: RgbaImage::from_raw(
            w.max(1),
            h.max(1),
            if out.is_empty() { vec![0; 4] } else { out },
        )
        .unwrap_or_else(|| RgbaImage::new(1, 1)),
        stats: DiffStats {
            overlap: (w, h),
            mean,
            mean_all: mean.iter().sum::<f32>() / 3.0,
            max,
            changed_percent: changed as f32 * 100.0 / pixels,
        },
    }
}
