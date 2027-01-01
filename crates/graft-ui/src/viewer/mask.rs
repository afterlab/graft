//! The mask painter's data: a single-channel mask the size of the image, brush strokes that paint or
//! erase it, and the tinted overlay the surface draws over the picture. White (255) means masked,
//! the convention of the `Mask` type ([types.md]).

use gpui_kit::RenderImage;
use std::{collections::HashMap, sync::Arc};

use super::pixels::{tile_image, with_edge};

pub const RADIUS_MIN: f32 = 2.0;
pub const RADIUS_MAX: f32 = 256.0;
/// One brush-size step.
const RADIUS_STEP: f32 = 1.25;
/// Undo keeps the squares of this side a stroke changed, as they were.
const TILE: usize = 64;
/// Steps kept, and the memory they may take together: the oldest go first.
const UNDO_STEPS: usize = 200;
const UNDO_BYTES: usize = 256 << 20;

/// Side of a square of the tinted overlay, in the pixels it is drawn with.
pub const SQUARE: u32 = 256;
/// Squares of the overlay made in one draw.
const FRESH: usize = 48;

/// The tinted overlay on screen: squares of the mask at the level it is shown at. An edit only draws the squares it
/// touched again, so painting costs the same on a picture of 1 and of 60 megapixels.
#[derive(Default)]
struct Overlay {
    level: u32,
    /// None for a square with nothing masked.
    squares: HashMap<(u32, u32), Option<Arc<RenderImage>>>,
    /// Pictures the window can forget.
    gone: Vec<Arc<RenderImage>>,
}

impl Overlay {
    fn drop_all(&mut self) {
        let old = std::mem::take(&mut self.squares);
        self.gone.extend(old.into_values().flatten());
    }
}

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
    overlay: Overlay,
    /// How many pixels are masked: kept as they change, never counted again.
    masked: usize,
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
            overlay: Overlay::default(),
            masked: 0,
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
        self.masked == 0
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
        self.overlay.drop_all();
    }

    /// The pictures of the overlay that are drawn no more.
    pub fn take_gone(&mut self) -> Vec<Arc<RenderImage>> {
        std::mem::take(&mut self.overlay.gone)
    }

    /// The overlay has to be drawn again from `(x0, y0)` to `(x1, y1)`.
    fn redraw(&mut self, (x0, y0): (usize, usize), (x1, y1): (usize, usize)) {
        let (level, across) = (self.overlay.level, SQUARE << self.overlay.level);
        let from = |at: usize| (at as u32).saturating_sub(1 << level) / across;
        let to = |at: usize| (at as u32 + (1 << level)) / across;
        for y in from(y0)..=to(y1) {
            for x in from(x0)..=to(x1) {
                self.overlay.gone.extend(self.overlay.squares.remove(&(x, y)).flatten());
            }
        }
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
        self.saved = false;
        match edit {
            Edit::Invert => {
                self.flip();
                Edit::Invert
            }
            Edit::Tiles(tiles) => {
                let across = (self.size.0 as usize).div_ceil(TILE).max(1);
                let count = |bytes: &[u8]| bytes.iter().filter(|v| **v != 0).count();
                let swapped = tiles.into_iter().map(|(tile, bytes)| {
                    let now = self.read_tile(tile);
                    self.masked = self.masked - count(&now) + count(&bytes);
                    let mut from = 0;
                    for row in self.rows_of(tile) {
                        let len = row.len();
                        self.data[row].copy_from_slice(&bytes[from..from + len]);
                        from += len;
                    }
                    let (x, y) = (tile % across * TILE, tile / across * TILE);
                    self.redraw((x, y), (x + TILE, y + TILE));
                    (tile, now)
                });
                Edit::Tiles(swapped.collect())
            }
        }
    }

    fn flip(&mut self) {
        self.data.iter_mut().for_each(|v| *v = 255 - *v);
        self.masked = self.data.len() - self.masked;
        self.overlay.drop_all();
    }

    // ---- painting ----------------------------------------------------------------------------

    /// Share of the image that is masked, in percent.
    pub fn coverage_percent(&self) -> f32 {
        self.masked as f32 * 100.0 / self.data.len().max(1) as f32
    }

    /// The brush from its smallest (0) to its largest (1), in even steps to the eye.
    pub fn brush_share(&self) -> f32 {
        (self.radius / RADIUS_MIN).ln() / (RADIUS_MAX / RADIUS_MIN).ln()
    }

    pub fn set_brush_share(&mut self, share: f32) {
        self.radius = RADIUS_MIN * (RADIUS_MAX / RADIUS_MIN).powf(share.clamp(0.0, 1.0));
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
            // The pixels of this row whose middle lies in the circle.
            let dy = y as f32 + 0.5 - cy;
            let half = (r * r - dy * dy).max(-1.0);
            if half < 0.0 {
                continue;
            }
            let half = half.sqrt();
            let from = ((cx - half - 0.5).ceil() as i64).max(x0);
            let to = ((cx + half - 0.5).floor() as i64).min(x1);
            if from > to {
                continue;
            }
            let row = &mut self.data[(y * w + from) as usize..=(y * w + to) as usize];
            let was = row.iter().filter(|v| **v != 0).count();
            self.masked = self.masked - was + if value == 0 { 0 } else { row.len() };
            row.fill(value);
        }
        self.redraw((x0 as usize, y0 as usize), (x1 as usize, y1 as usize));
    }

    pub fn invert(&mut self) {
        self.end_stroke();
        self.flip();
        self.record(Edit::Invert);
    }

    pub fn clear(&mut self) {
        self.end_stroke();
        if self.size.0 > 0 && self.size.1 > 0 {
            self.touch((0, 0), (self.size.0 as usize - 1, self.size.1 as usize - 1));
        }
        self.data.fill(0);
        self.masked = 0;
        self.overlay.drop_all();
        self.commit();
    }

    /// The overlay at `level` where it shows, `shown` in picture pixels (left, top, right, bottom): its size at that
    /// level, the squares there are, and whether more are to come. `tint`: RGBA as the window blends it.
    pub fn overlay(&mut self, level: u32, shown: (u32, u32, u32, u32), tint: [u8; 4]) -> ((u32, u32), Vec<Square>, bool) {
        if self.overlay.level != level {
            self.overlay.drop_all();
            self.overlay.level = level;
        }
        let size = (self.size.0.div_ceil(1 << level).max(1), self.size.1.div_ceil(1 << level).max(1));
        let across = SQUARE << level;
        let last = |at: u32, side: u32| at.min(side.saturating_sub(1)) / across;
        let (mut squares, mut fresh, mut more) = (Vec::new(), 0, false);
        for y in shown.1 / across..=last(shown.3, self.size.1) {
            for x in shown.0 / across..=last(shown.2, self.size.0) {
                if !self.overlay.squares.contains_key(&(x, y)) {
                    if fresh == FRESH {
                        more = true;
                        continue;
                    }
                    fresh += 1;
                    let made = self.square(level, (x, y), size, tint);
                    self.overlay.squares.insert((x, y), made);
                }
                squares.extend(self.overlay.squares[&(x, y)].clone().map(|image| Square { at: (x, y), image }));
            }
        }
        (size, squares, more)
    }

    fn square(&self, level: u32, (x, y): (u32, u32), size: (u32, u32), tint: [u8; 4]) -> Option<Arc<RenderImage>> {
        if self.masked == 0 {
            return None;
        }
        let (x0, y0, x1, y1) = with_edge(x, y, SQUARE, size);
        let (w, h, step) = (self.size.0 as usize, self.size.1 as usize, 1usize << level);
        let bgra = [tint[2], tint[1], tint[0], tint[3]];
        let mut pixels = vec![0u8; ((x1 - x0) * (y1 - y0) * 4) as usize];
        let mut any = false;
        let mut out = pixels.as_chunks_mut::<4>().0.iter_mut();
        for y in y0 as usize..y1 as usize {
            let row = (y * step + step / 2).min(h - 1) * w;
            for x in x0 as usize..x1 as usize {
                let pixel = out.next().expect("one per pixel");
                if self.data[row + (x * step + step / 2).min(w - 1)] != 0 {
                    *pixel = bgra;
                    any = true;
                }
            }
        }
        any.then(|| tile_image(x1 - x0, y1 - y0, pixels))
    }
}

/// One square of the overlay, by its place at the level it is drawn at.
#[derive(Clone)]
pub struct Square {
    pub at: (u32, u32),
    pub image: Arc<RenderImage>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn masked(m: &MaskEditor) -> usize {
        m.pixels().iter().filter(|v| **v != 0).count()
    }

    /// The share that is masked is kept while painting, and is what a count gives.
    #[test]
    fn the_masked_share_is_what_a_count_gives() {
        let mut m = MaskEditor::new((301, 203));
        let check = |m: &MaskEditor| {
            assert_eq!(m.masked, masked(m));
            assert_eq!(m.is_empty(), masked(m) == 0);
        };
        m.radius = 17.0;
        m.begin_stroke(-3.0, 5.0);
        m.stroke_to(290.0, 200.0);
        m.end_stroke();
        check(&m);
        m.erase = true;
        m.begin_stroke(150.0, 100.0);
        m.end_stroke();
        check(&m);
        m.invert();
        check(&m);
        for _ in 0..3 {
            m.undo();
            check(&m);
        }
        assert!(m.is_empty());
        m.redo();
        check(&m);
        m.clear();
        check(&m);
    }

    /// On a picture of 67 megapixels a dab draws the squares under it again and nothing else, and only what shows is
    /// ever drawn.
    #[test]
    fn a_dab_draws_only_its_own_squares_again() {
        let mut m = MaskEditor::new((8192, 8192));
        m.invert();
        let whole = (0, 0, 8191, 8191);
        let (size, squares, more) = m.overlay(3, whole, [9, 9, 9, 99]);
        assert_eq!((size, squares.len(), more), ((1024, 1024), 16, false));
        assert_eq!(squares[0].image.size(0).width.0, 257, "with the edge it shares");
        m.erase = true;
        m.radius = 40.0;
        m.begin_stroke(1000.0, 1000.0);
        m.end_stroke();
        assert_eq!((m.overlay.squares.len(), m.take_gone().len()), (15, 1));
        let (_, again, _) = m.overlay(3, whole, [9, 9, 9, 99]);
        assert_eq!(again.iter().zip(&squares).filter(|(a, b)| Arc::ptr_eq(&a.image, &b.image)).count(), 15);
        // Zoomed in to a corner.
        let (size, squares, _) = m.overlay(0, (0, 0, 700, 300), [9, 9, 9, 99]);
        assert_eq!((size, squares.len()), ((8192, 8192), 6));
        assert_eq!(m.take_gone().len(), 16, "the other level is given back");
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
