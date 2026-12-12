//! Pixel difference of two outputs: the per-channel absolute difference as an image (amplified by a
//! gain so small drifts show) plus the numbers that say how big the drift is. The arithmetic is the
//! media layer's (`media::compare::diff`): pictures are never resized, the overlap of their top-left
//! corners is compared.

use gpui_kit::RenderImage;
use image::RgbaImage;
use std::sync::Arc;

use super::item::render_image;
use crate::media::compare::diff::{self, Pixels};

pub use crate::media::compare::Gain;

pub struct PixelDiff {
    pub image: Arc<RenderImage>,
    /// The compared region (the overlap of the two pictures).
    pub size: (u32, u32),
    /// Mean absolute channel difference, 0..255.
    pub mean: f32,
    pub max: u8,
    /// Share of pixels with a channel above the threshold, in percent.
    pub changed_percent: f32,
    /// The pictures differ in size: only the region both cover was compared.
    pub cropped: bool,
}

/// `a` and `b` are compared over the region they share (top-left aligned).
pub fn compute(a: &RgbaImage, b: &RgbaImage, gain: Gain) -> PixelDiff {
    let result = diff::compute(Pixels { data: a.as_raw(), size: a.dimensions() }, Pixels { data: b.as_raw(), size: b.dimensions() }, gain);
    PixelDiff {
        size: result.image.dimensions(),
        image: render_image(&result.image),
        mean: result.stats.mean_all,
        max: result.stats.max,
        changed_percent: result.stats.changed_percent,
        cropped: a.dimensions() != b.dimensions(),
    }
}
