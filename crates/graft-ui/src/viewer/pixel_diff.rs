//! Pixel difference of two outputs: the per-channel absolute difference as an image (amplified by a
//! gain so small drifts show) plus the numbers that say how big the drift is. The arithmetic is the
//! media layer's (`media::compare::diff`). A second picture of the same shape is scaled to the first; of another
//! shape it keeps its size and the overlap from the top left corner is compared.

use gpui_kit::RenderImage;
use image::{RgbaImage, imageops};
use std::sync::Arc;

use super::item::render_image;
use crate::media::compare::diff::{self, Pixels};
use crate::media::compare::same_shape;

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
}

/// `a` and `b`, brought to the size of `a` when it has the same shape, are compared over the region they share.
pub fn compute(a: &RgbaImage, b: &RgbaImage, gain: Gain) -> PixelDiff {
    let scaled = (a.dimensions() != b.dimensions() && same_shape(a.dimensions(), b.dimensions()))
        .then(|| imageops::resize(b, a.width(), a.height(), imageops::FilterType::Triangle));
    let b = scaled.as_ref().unwrap_or(b);
    let result = diff::compute(Pixels { data: a.as_raw(), size: a.dimensions() }, Pixels { data: b.as_raw(), size: b.dimensions() }, gain);
    PixelDiff {
        size: result.image.dimensions(),
        image: render_image(&result.image),
        mean: result.stats.mean_all,
        max: result.stats.max,
        changed_percent: result.stats.changed_percent,
    }
}

#[cfg(test)]
mod tests {
    use super::{Gain, compute};
    use image::{Rgba, RgbaImage};

    fn halves(w: u32, h: u32) -> RgbaImage {
        RgbaImage::from_fn(w, h, |x, _| if x < w / 2 { Rgba([200, 20, 20, 255]) } else { Rgba([20, 20, 200, 255]) })
    }

    /// The same picture at twice the size is no difference (but for the edge), and the whole of it is compared.
    #[test]
    fn a_larger_copy_is_scaled_before_it_is_compared() {
        let same = compute(&halves(64, 48), &halves(128, 96), Gain::X1);
        assert_eq!(same.size, (64, 48));
        assert!(same.mean < 1.0, "{}", same.mean);
        let other = compute(&halves(64, 48), &halves(48, 64), Gain::X1);
        assert_eq!(other.size, (48, 48), "of another shape: what both cover");
    }
}
