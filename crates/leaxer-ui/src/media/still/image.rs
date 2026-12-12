//! Pictures: bounded PNG decode (on a media worker), the mask tint, and the texture a viewer holds.

use std::{path::Path, sync::Arc};

use gpui_kit::RenderImage;
use image::{RgbaImage, imageops::FilterType};
use leaxer_tokens as tk;

use crate::media::{kind::MediaKind, probe::MAX_SIDE};

/// Files larger than this are refused.
const MAX_FILE_BYTES: u64 = 256 << 20;
/// Decoded images are scaled down to this side for the full view (a texture, not the file).
pub const FULL_SIDE: u32 = 2048;
/// Posters (compact level of detail, list strip tiles) are decoded at this side.
pub const POSTER_SIDE: u32 = 256;

/// A decoded picture in BGRA order, ready to become a texture.
pub struct Decoded {
    pub bgra: RgbaImage,
    /// The file's own size.
    pub original: (u32, u32),
}

/// A texture a viewer shows, with the size of the file it came from.
#[derive(Clone)]
pub struct Tex {
    pub image: Arc<RenderImage>,
    pub original: (u32, u32),
}

impl Tex {
    pub fn new(d: Decoded) -> Self {
        let original = d.original;
        Tex {
            image: Arc::new(RenderImage::new(vec![image::Frame::new(d.bgra)])),
            original,
        }
    }
}

fn channel(c: f32) -> u8 {
    (c.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// The mask's picture: the sunken surface where the mask is 0, the mask hue where it is 1.
fn tint_mask(luma: &image::GrayImage) -> RgbaImage {
    let (lo, hi) = (
        tk::color(tk::ColorRole::SurfaceSunken),
        tk::socket(tk::SocketRole::Mask),
    );
    let mix = |a: f32, b: f32, t: f32| channel(a + (b - a) * t);
    let mut out = RgbaImage::new(luma.width(), luma.height());
    for (dst, src) in out.pixels_mut().zip(luma.pixels()) {
        let t = f32::from(src.0[0]) / 255.0;
        // BGRA order.
        dst.0 = [
            mix(lo.b, hi.b, t),
            mix(lo.g, hi.g, t),
            mix(lo.r, hi.r, t),
            u8::MAX,
        ];
    }
    out
}

/// Decode `path` for `kind`, scaled to fit `side`. Dimensions and memory are bounded.
pub fn decode(path: &Path, kind: MediaKind, side: u32) -> Result<Decoded, String> {
    let length = std::fs::metadata(path).map_err(|e| e.to_string())?.len();
    if length > MAX_FILE_BYTES {
        return Err("the file is larger than the viewer accepts".into());
    }
    let mut reader = image::ImageReader::open(path).map_err(|e| e.to_string())?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_SIDE);
    limits.max_image_height = Some(MAX_SIDE);
    limits.max_alloc = Some(1 << 30);
    reader.limits(limits);
    let decoded = reader
        .with_guessed_format()
        .map_err(|e| e.to_string())?
        .decode()
        .map_err(|e| e.to_string())?;
    let original = (decoded.width(), decoded.height());
    let decoded = if original.0.max(original.1) > side {
        decoded.resize(side, side, FilterType::Triangle)
    } else {
        decoded
    };
    let mut bgra = if kind == MediaKind::Mask {
        tint_mask(&decoded.into_luma8())
    } else {
        decoded.into_rgba8()
    };
    if kind != MediaKind::Mask {
        for pixel in bgra.chunks_exact_mut(4) {
            pixel.swap(0, 2);
        }
    }
    Ok(Decoded { bgra, original })
}
