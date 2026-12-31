//! The mask painter's data: a single-channel mask the size of the image, brush strokes that paint or
//! erase it, and the tinted overlay the surface draws over the picture. White (255) means masked,
//! the convention of the `Mask` type ([types.md]).

use gpui_kit::RenderImage;
use image::RgbaImage;
use std::{collections::HashMap, sync::Arc};

use super::item::render_image;

pub const RADIUS_MIN: f32 = 2.0;
pub const RADIUS_MAX: f32 = 256.0;
/// One brush-size step.
const RADIUS_STEP: f32 = 1.25;
/// Undo keeps the squares of this side a stroke changed, as they were.
const TILE: usize = 64;
/// Steps kept, and the memory they may take together: the oldest go first.
const UNDO_STEPS: usize = 200;
const UNDO_BYTES: usize = 256 << 20;

/// One edit, as what brings back the mask before it.
enum Edit {
    /// The changed squares as they were, by their number.
    Tiles(HashMap<usize, Box<[u8]>>),
    /// Inverting again is its way back.
    Invert,
}

impl Edit {
    fn bytes(&self) -> usize {
        match self {
            Edit::Tiles(tiles) => tiles.values().map(|t| t.len()).sum(),
            Edit::Invert => 0,
        }
    }
}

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
    /// The squares the edit under way changed, as they were before it.
    touched: HashMap<usize, Box<[u8]>>,
    undo: Vec<Edit>,
    redo: Vec<Edit>,
    /// The mask is on disk as it is now.
    saved: bool,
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
            touched: HashMap::new(),
            undo: Vec::new(),
            redo: Vec::new(),
            saved: false,
        }
    }

    pub fn pixels(&self) -> &[u8] {
        &self.data
    }

    pub fn is_empty(&self) -> bool {
        self.data.iter().all(|v| *v == 0)
    }

    /// Whether leaving the picture would lose something: a mask that is painted and not saved.
    pub fn unsaved(&self) -> bool {
        !self.saved && !self.is_empty()
    }

    /// The mask was written to disk.
    pub fn mark_saved(&mut self) {
        self.saved = true;
    }

    /// Lets go of the tinted picture while another output shows; it is drawn again from the mask.
    pub fn rest(&mut self) {
        self.end_stroke();
        self.overlay = None;
    }

    // ---- undo --------------------------------------------------------------------------------

    /// The bytes of square `tile`, row by row, as ranges of `data`.
    fn rows_of(&self, tile: usize) -> impl Iterator<Item = std::ops::Range<usize>> + use<> {
        let (w, h) = (self.size.0 as usize, self.size.1 as usize);
        let across = w.div_ceil(TILE).max(1);
        let (x, y) = (tile % across * TILE, tile / across * TILE);
        let right = (x + TILE).min(w);
        (y..(y + TILE).min(h)).map(move |y| y * w + x..y * w + right)
    }

    fn read_tile(&self, tile: usize) -> Box<[u8]> {
        self.rows_of(tile).flat_map(|r| self.data[r].iter().copied()).collect()
    }

    /// Remembers the squares from `(x0, y0)` to `(x1, y1)` as they are, once per edit.
    fn touch(&mut self, (x0, y0): (usize, usize), (x1, y1): (usize, usize)) {
        let across = (self.size.0 as usize).div_ceil(TILE).max(1);
        for ty in y0 / TILE..=y1 / TILE {
            for tx in x0 / TILE..=x1 / TILE {
                let tile = ty * across + tx;
                if !self.touched.contains_key(&tile) {
                    let was = self.read_tile(tile);
                    self.touched.insert(tile, was);
                }
            }
        }
    }

    /// Ends the edit under way: what really changed becomes one step to undo.
    fn commit(&mut self) {
        let mut touched = std::mem::take(&mut self.touched);
        touched.retain(|tile, was| *self.read_tile(*tile) != **was);
        if !touched.is_empty() {
            self.record(Edit::Tiles(touched));
        }
    }

    fn record(&mut self, edit: Edit) {
        self.saved = false;
        self.redo.clear();
        self.undo.push(edit);
        let mut bytes: usize = self.undo.iter().map(Edit::bytes).sum();
        // The newest step stays, however large it is.
        while self.undo.len() > UNDO_STEPS || (bytes > UNDO_BYTES && self.undo.len() > 1) {
            bytes -= self.undo.remove(0).bytes();
        }
    }

    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }

    /// Takes the last stroke, Invert or Clear back.
    pub fn undo(&mut self) {
        self.end_stroke();
        if let Some(edit) = self.undo.pop() {
            let back = self.apply(edit);
            self.redo.push(back);
        }
    }

    pub fn redo(&mut self) {
        self.end_stroke();
        if let Some(edit) = self.redo.pop() {
            let back = self.apply(edit);
            self.undo.push(back);
        }
    }

    /// Does `edit` and gives the one that takes it back.
    fn apply(&mut self, edit: Edit) -> Edit {
        self.dirty = true;
        self.saved = false;
        match edit {
            Edit::Invert => {
                self.flip();
                Edit::Invert
            }
            Edit::Tiles(tiles) => {
                let swapped = tiles.into_iter().map(|(tile, bytes)| {
                    let now = self.read_tile(tile);
                    let mut from = 0;
                    for row in self.rows_of(tile) {
                        let len = row.len();
                        self.data[row].copy_from_slice(&bytes[from..from + len]);
                        from += len;
                    }
                    (tile, now)
                });
                Edit::Tiles(swapped.collect())
            }
        }
    }

    fn flip(&mut self) {
        self.data.iter_mut().for_each(|v| *v = 255 - *v);
    }

    // ---- painting ----------------------------------------------------------------------------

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
        self.commit();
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
        self.commit();
    }

    fn dab(&mut self, cx: f32, cy: f32) {
        let (w, h) = (self.size.0 as i64, self.size.1 as i64);
        let r = self.radius;
        let value = if self.erase { 0 } else { 255 };
        let (x0, x1) = (((cx - r).floor() as i64).max(0), ((cx + r).ceil() as i64).min(w - 1));
        let (y0, y1) = (((cy - r).floor() as i64).max(0), ((cy + r).ceil() as i64).min(h - 1));
        if x0 > x1 || y0 > y1 {
            return;
        }
        self.touch((x0 as usize, y0 as usize), (x1 as usize, y1 as usize));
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
        self.end_stroke();
        self.flip();
        self.dirty = true;
        self.record(Edit::Invert);
    }

    pub fn clear(&mut self) {
        self.end_stroke();
        if self.size.0 > 0 && self.size.1 > 0 {
            self.touch((0, 0), (self.size.0 as usize - 1, self.size.1 as usize - 1));
        }
        self.data.fill(0);
        self.dirty = true;
        self.commit();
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

#[cfg(test)]
mod tests {
    use super::*;

    fn masked(m: &MaskEditor) -> usize {
        m.pixels().iter().filter(|v| **v != 0).count()
    }

    /// Every stroke, Invert and Clear is one step, back and forth, also on a picture whose sides are no whole squares.
    #[test]
    fn every_edit_can_be_undone_and_done_again() {
        let mut m = MaskEditor::new((150, 90));
        m.radius = 6.0;
        let mut states = vec![m.pixels().to_vec()];
        m.begin_stroke(10.0, 10.0);
        m.stroke_to(140.0, 80.0);
        m.end_stroke();
        states.push(m.pixels().to_vec());
        m.invert();
        states.push(m.pixels().to_vec());
        m.erase = true;
        m.begin_stroke(75.0, 20.0);
        m.end_stroke();
        states.push(m.pixels().to_vec());
        m.clear();
        states.push(m.pixels().to_vec());
        assert_eq!(masked(&m), 0);
        for want in states.iter().rev().skip(1) {
            m.undo();
            assert_eq!(m.pixels(), want);
        }
        assert!(!m.can_undo());
        m.undo();
        for want in &states[1..] {
            m.redo();
            assert_eq!(m.pixels(), want);
        }
        assert!(!m.can_redo());
        m.undo();
        m.begin_stroke(5.0, 5.0);
        m.end_stroke();
        assert!(!m.can_redo(), "a new stroke starts from here");
    }

    /// Steps that change nothing are none, and the oldest go when there are too many.
    #[test]
    fn a_stroke_that_changes_nothing_is_no_step() {
        let mut m = MaskEditor::new((40, 40));
        m.radius = 3.0;
        m.begin_stroke(20.0, 20.0);
        m.end_stroke();
        m.begin_stroke(20.0, 20.0);
        m.end_stroke();
        m.begin_stroke(-50.0, -50.0);
        m.end_stroke();
        m.undo();
        assert!(!m.can_undo() && m.is_empty());
        for i in 0..UNDO_STEPS + 20 {
            m.erase = i % 2 == 1;
            m.begin_stroke(20.0, 20.0);
            m.end_stroke();
        }
        assert_eq!(m.undo.len(), UNDO_STEPS);
    }

    #[test]
    fn a_mask_counts_as_unsaved_until_it_is_saved_as_it_is() {
        let mut m = MaskEditor::new((40, 40));
        assert!(!m.unsaved(), "nothing painted");
        m.begin_stroke(20.0, 20.0);
        m.end_stroke();
        assert!(m.unsaved());
        m.mark_saved();
        assert!(!m.unsaved());
        m.invert();
        assert!(m.unsaved());
        m.clear();
        assert!(!m.unsaved());
    }
}
