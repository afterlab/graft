//! Pictures: bounded PNG decode (on a media worker), the mask tint, and the texture a viewer holds.

use std::{path::Path, sync::Arc};

use gpui_kit::RenderImage;
use image::{RgbaImage, imageops::FilterType};
use graft_tokens as tk;

use crate::media::{kind::MediaKind, probe::MAX_SIDE};

/// Files larger than this are refused.
const MAX_FILE_BYTES: u64 = 256 << 20;
/// Decoded images are scaled down to this side for the full view (a texture, not the file).
pub const FULL_SIDE: u32 = 2048;
/// Posters (compact level of detail, list strip tiles) are decoded at this side.
pub const POSTER_SIDE: u32 = 256;
/// A wide node's poster is decoded up to this side.
pub const POSTER_MAX_SIDE: u32 = 1024;

/// The side a poster needs for a viewer `width` design px wide at the top of the compact zoom band, on a window
/// of `scale` device pixels per logical pixel: the picture's real size on screen, not a fixed thumbnail.
pub fn poster_side(width: f32, scale: f32) -> u32 {
    ((width * tk::zoom::LOD_FULL * scale).ceil() as u32).clamp(POSTER_SIDE, POSTER_MAX_SIDE)
}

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
    decode_to(path, kind, |(w, h)| {
        (w.max(h) > side).then(|| {
            let f = side as f32 / w.max(h) as f32;
            scaled((w, h), f)
        })
    })
}

/// The size of `original` scaled by `fraction`, at least one pixel each way.
pub fn scaled((w, h): (u32, u32), fraction: f32) -> (u32, u32) {
    (
        ((w as f32 * fraction).round() as u32).max(1),
        ((h as f32 * fraction).round() as u32).max(1),
    )
}

/// The size a picture of `dims` has when its file is decoded for a comparison with another picture: both
/// scaled by the same fraction, so the larger side of the pair fits `FULL_SIDE` and they stay aligned.
pub fn shared_fraction(a: (u32, u32), b: (u32, u32)) -> f32 {
    let largest = a.0.max(a.1).max(b.0).max(b.1).max(1);
    (FULL_SIDE as f32 / largest as f32).min(1.0)
}

/// Decode `path`; `target` maps the file's own size to the size to scale to (`None` keeps it).
pub fn decode_to(
    path: &Path,
    kind: MediaKind,
    target: impl FnOnce((u32, u32)) -> Option<(u32, u32)>,
) -> Result<Decoded, String> {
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
    let decoded = match target(original) {
        Some((w, h)) => decoded.resize_exact(w, h, FilterType::Triangle),
        None => decoded,
    };
    let mut bgra = if kind == MediaKind::Mask {
        tint_mask(&decoded.into_luma8())
    } else {
        decoded.into_rgba8()
    };
    // A picture with transparency is shown over a checkerboard.
    if kind != MediaKind::Mask && bgra.pixels().any(|p| p.0[3] < u8::MAX) {
        bgra = over_checkerboard(&bgra);
    }
    if kind != MediaKind::Mask {
        for pixel in bgra.as_chunks_mut::<4>().0 {
            pixel.swap(0, 2);
        }
    }
    Ok(Decoded { bgra, original })
}

/// Checkerboard squares, in texture pixels.
const CHECK: u32 = 8;

/// The pixels composited over a grey checkerboard, so transparent parts read as transparent.
pub(crate) fn over_checkerboard(rgba: &RgbaImage) -> RgbaImage {
    let grey = |role| {
        let c = graft_tokens::color(role);
        [c.r, c.g, c.b].map(|v| (v * 255.0).round() as u32)
    };
    let (light, dark) = (
        grey(graft_tokens::ColorRole::ViewerCheckerLight),
        grey(graft_tokens::ColorRole::ViewerCheckerDark),
    );
    let mut out = rgba.clone();
    for (x, y, p) in out.enumerate_pixels_mut() {
        let back = if (x / CHECK + y / CHECK).is_multiple_of(2) {
            light
        } else {
            dark
        };
        let a = p.0[3] as u32;
        for c in 0..3 {
            p.0[c] = ((p.0[c] as u32 * a + back[c] * (255 - a) + 127) / 255) as u8;
        }
        p.0[3] = 255;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{POSTER_MAX_SIDE, POSTER_SIDE, poster_side};

    #[test]
    fn a_poster_is_as_wide_as_the_picture_shows_on_screen() {
        // A normal card keeps the thumbnail, a wide node gets more, a very wide one on a 2x screen is capped.
        assert_eq!(poster_side(300.0, 1.0), POSTER_SIDE);
        assert_eq!(poster_side(900.0, 1.0), 540);
        assert_eq!(poster_side(900.0, 1.5), 810);
        assert_eq!(poster_side(2000.0, 2.0), POSTER_MAX_SIDE);
    }
}
