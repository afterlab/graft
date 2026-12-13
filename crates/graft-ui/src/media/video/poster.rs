//! Poster PNGs written by producers next to their videos (`meta.poster`, contract §5.2): decoded with
//! bounded dimensions and memory, returned in the player's frame format.

use std::path::Path;

use super::decoder::DecodedFrame;
use crate::media::{MediaError, probe::MAX_SIDE};

/// Posters are small (≤ 512 px by contract); anything this large is refused.
const MAX_POSTER_BYTES: u64 = 64 << 20;

pub fn load_png(path: &Path) -> Result<DecodedFrame, MediaError> {
    let bad = |e: &dyn std::fmt::Display| MediaError::Unsupported(format!("poster: {e}"));
    let length = std::fs::metadata(path).map_err(|e| bad(&e))?.len();
    if length > MAX_POSTER_BYTES {
        return Err(bad(&"file is larger than a poster may be"));
    }
    let mut reader = image::ImageReader::open(path).map_err(|e| bad(&e))?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_SIDE);
    limits.max_image_height = Some(MAX_SIDE);
    limits.max_alloc = Some(MAX_POSTER_BYTES * 4);
    reader.limits(limits);
    let decoded = reader
        .with_guessed_format()
        .map_err(|e| bad(&e))?
        .decode()
        .map_err(|e| bad(&e))?;
    let rgba = decoded.into_rgba8();
    let (width, height) = rgba.dimensions();
    let mut bgra = rgba.into_raw();
    for pixel in bgra.as_chunks_mut::<4>().0 {
        pixel.swap(0, 2);
    }
    Ok(DecodedFrame {
        index: 0,
        pts: 0.0,
        width,
        height,
        bgra,
    })
}
