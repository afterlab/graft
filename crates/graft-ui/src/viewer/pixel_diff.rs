//! Pixel difference of two outputs: the per-channel absolute difference as an image (amplified by a
//! gain so small drifts show) plus the numbers that say how big the drift is.

use gpui_kit::RenderImage;
use image::{RgbaImage, imageops};
use std::sync::Arc;

use super::item::render_image;

/// A channel differing by more than this counts as a changed pixel (rounding noise stays out).
const CHANGED_THRESHOLD: u8 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gain {
    X1,
    X4,
    X16,
}

impl Gain {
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

    pub fn next(self) -> Gain {
        match self {
            Gain::X1 => Gain::X4,
            Gain::X4 => Gain::X16,
            Gain::X16 => Gain::X1,
        }
    }
}

pub struct PixelDiff {
    pub image: Arc<RenderImage>,
    pub size: (u32, u32),
    /// Mean absolute channel difference, 0..255.
    pub mean: f32,
    pub max: u8,
    /// Share of pixels with a channel above the threshold, in percent.
    pub changed_percent: f32,
    /// The second image had another size and was resampled to the first.
    pub resampled: bool,
}

/// `a` is the reference; `b` is resampled to its size when the sizes differ.
pub fn compute(a: &RgbaImage, b: &RgbaImage, gain: Gain) -> PixelDiff {
    let (w, h) = a.dimensions();
    let resampled = b.dimensions() != (w, h);
    let b = if resampled { imageops::resize(b, w, h, imageops::FilterType::Triangle) } else { b.clone() };
    let mut out = RgbaImage::new(w, h);
    let (mut sum, mut max, mut changed) = (0u64, 0u8, 0u64);
    for ((pa, pb), po) in a.pixels().zip(b.pixels()).zip(out.pixels_mut()) {
        let mut over = false;
        for c in 0..3 {
            let d = pa[c].abs_diff(pb[c]);
            sum += u64::from(d);
            max = max.max(d);
            over |= d > CHANGED_THRESHOLD;
            po[c] = (u32::from(d) * gain.factor()).min(255) as u8;
        }
        po[3] = 255;
        changed += u64::from(over);
    }
    let pixels = (u64::from(w) * u64::from(h)).max(1);
    PixelDiff {
        image: render_image(&out),
        size: (w, h),
        mean: sum as f32 / (pixels * 3) as f32,
        max,
        changed_percent: changed as f32 * 100.0 / pixels as f32,
        resampled,
    }
}
