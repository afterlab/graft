//! Frames on screen: decoded BGRA turned into `RenderImage`s, and a count of the images the media
//! module holds (created minus retired) for memory readings.

use std::sync::{
    Arc,
    atomic::{AtomicU64, AtomicUsize, Ordering},
};

use gpui_kit::*;

use super::decoder::DecodedFrame;

static LIVE_IMAGES: AtomicUsize = AtomicUsize::new(0);
static LIVE_BYTES: AtomicU64 = AtomicU64::new(0);

/// `(images, bytes)` the media module has handed to GPUI and not yet released.
pub fn live_images() -> (usize, u64) {
    (
        LIVE_IMAGES.load(Ordering::Relaxed),
        LIVE_BYTES.load(Ordering::Relaxed),
    )
}

pub(super) struct Shown {
    pub image: Arc<RenderImage>,
    pub index: u64,
    pub size: (u32, u32),
}

impl Shown {
    /// The frame as a `RenderImage` (the buffer moves in; no copy).
    pub fn new(frame: DecodedFrame) -> Self {
        let (index, size) = (frame.index, (frame.width, frame.height));
        let bytes = frame.bgra.len() as u64;
        let image = image::RgbaImage::from_raw(frame.width, frame.height, frame.bgra)
            .map(|buffer| Arc::new(RenderImage::new(vec![image::Frame::new(buffer)])))
            .unwrap_or_else(|| Arc::new(RenderImage::new(Vec::new())));
        LIVE_IMAGES.fetch_add(1, Ordering::Relaxed);
        LIVE_BYTES.fetch_add(bytes, Ordering::Relaxed);
        Shown { image, index, size }
    }
}

/// Take `image` out of the count; the caller releases it with `drop_image`.
pub(super) fn forget(image: &RenderImage) {
    let bytes = image.as_bytes(0).map_or(0, |b| b.len() as u64);
    LIVE_IMAGES.fetch_sub(1, Ordering::Relaxed);
    LIVE_BYTES.fetch_sub(bytes, Ordering::Relaxed);
}
