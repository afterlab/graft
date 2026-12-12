//! The mask painter's data: a single-channel mask the size of the image, brush strokes that paint or
//! erase it, and the tinted overlay the surface draws over the picture. White (255) means masked,
//! the convention of the `Mask` type ([types.md]).

use gpui_kit::RenderImage;
use image::RgbaImage;
use std::sync::Arc;

use super::item::render_image;

pub const RADIUS_MIN: f32 = 2.0;
pub const RADIUS_MAX: f32 = 256.0;
/// One brush-size step.
const RADIUS_STEP: f32 = 1.25;

pub struct MaskEditor {
    pub size: (u32, u32),
    data: Vec<u8>,
    /// Brush radius in image pixels.
    pub radius: f32,
    pub erase: bool,
    pub strokes: u32,
    last: Option<(f32, f32)>,
    overlay: Option<Arc<RenderImage>>,
    dirty: bool,
}

impl MaskEditor {
    pub fn new(size: (u32, u32)) -> Self {
        let side = size.0.max(size.1) as f32;
        Self {
            size,
            data: vec![0; size.0 as usize * size.1 as usize],
            radius: (side / 24.0).clamp(RADIUS_MIN, RADIUS_MAX),
            erase: false,
            strokes: 0,
            last: None,
            overlay: None,
            dirty: true,
        }
    }

    pub fn pixels(&self) -> &[u8] {
        &self.data
    }

    pub fn is_empty(&self) -> bool {
        self.data.iter().all(|v| *v == 0)
    }

    /// Share of the image that is masked, in percent.
    pub fn coverage_percent(&self) -> f32 {
        let masked = self.data.iter().filter(|v| **v != 0).count();
        masked as f32 * 100.0 / self.data.len().max(1) as f32
    }

    pub fn resize_brush(&mut self, larger: bool) {
        let factor = if larger { RADIUS_STEP } else { 1.0 / RADIUS_STEP };
        self.radius = (self.radius * factor).clamp(RADIUS_MIN, RADIUS_MAX);
    }

    pub fn begin_stroke(&mut self, x: f32, y: f32) {
        self.strokes += 1;
        self.last = Some((x, y));
        self.dab(x, y);
    }

    /// Continue the stroke to `(x, y)`: dabs are placed along the segment so fast drags leave no gaps.
    pub fn stroke_to(&mut self, x: f32, y: f32) {
        let Some((lx, ly)) = self.last else { return self.begin_stroke(x, y) };
        let (dx, dy) = (x - lx, y - ly);
        let distance = dx.hypot(dy);
        let spacing = (self.radius / 4.0).max(1.0);
        let steps = (distance / spacing).ceil().max(1.0) as u32;
        for i in 1..=steps {
            let t = i as f32 / steps as f32;
            self.dab(lx + dx * t, ly + dy * t);
        }
        self.last = Some((x, y));
    }

    pub fn end_stroke(&mut self) {
        self.last = None;
    }

    fn dab(&mut self, cx: f32, cy: f32) {
        let (w, h) = (self.size.0 as i64, self.size.1 as i64);
        let r = self.radius;
        let value = if self.erase { 0 } else { 255 };
        let (x0, x1) = (((cx - r).floor() as i64).max(0), ((cx + r).ceil() as i64).min(w - 1));
        let (y0, y1) = (((cy - r).floor() as i64).max(0), ((cy + r).ceil() as i64).min(h - 1));
        for y in y0..=y1 {
            for x in x0..=x1 {
                let (ox, oy) = (x as f32 + 0.5 - cx, y as f32 + 0.5 - cy);
                if ox * ox + oy * oy <= r * r {
                    self.data[(y * w + x) as usize] = value;
                }
            }
        }
        self.dirty = true;
    }

    pub fn invert(&mut self) {
        self.data.iter_mut().for_each(|v| *v = 255 - *v);
        self.dirty = true;
    }

    pub fn clear(&mut self) {
        self.data.fill(0);
        self.dirty = true;
    }

    /// The overlay image, rebuilt when the mask changed since the last call. `tint` is straight RGBA.
    pub fn overlay(&mut self, tint: [u8; 4]) -> Arc<RenderImage> {
        if self.dirty || self.overlay.is_none() {
            let mut rgba = RgbaImage::new(self.size.0, self.size.1);
            for (pixel, value) in rgba.pixels_mut().zip(&self.data) {
                if *value != 0 {
                    pixel.0 = tint;
                }
            }
            self.overlay = Some(render_image(&rgba));
            self.dirty = false;
        }
        self.overlay.clone().expect("built above")
    }
}
