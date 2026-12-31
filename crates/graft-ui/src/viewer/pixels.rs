//! The pixels of a picture on screen. A picture is decoded off the UI thread to about the size it is shown at (a level:
//! each has half the sides of the one before) and handed to the window in tiles, a few per frame, over its thumbnail:
//! so it is there at once, sharpens a moment later, and a picture of 60 MB never makes a frame wait. The full size is
//! read only when the view is zoomed in that far, or when something counts pixels (the difference, the scopes).

use gpui_kit::*;
use image::{Frame, RgbaImage, imageops};
use std::{cell::RefCell, collections::HashMap, path::Path, rc::Rc, sync::Arc};

/// Side of a tile, without the edge it shares with its neighbours.
const TILE: u32 = 512;
/// Tiles handed to the window in one frame (1 MB each).
const FRESH: usize = 6;
/// Tiles kept; past it the ones not on screen go.
const KEPT: usize = 160;
/// Levels end with one of at most this side.
const SMALLEST: u32 = 256;

/// The coarsest level that has a pixel for every pixel of the screen; `scale`: screen pixels per picture pixel.
pub fn level_for(scale: f32) -> u32 {
    (1.0 / scale.max(1e-4)).log2().floor().max(0.0) as u32
}

fn size_at(dims: (u32, u32), level: u32) -> (u32, u32) {
    let side = |s: u32| s.div_ceil(1 << level.min(31)).max(1);
    (side(dims.0), side(dims.1))
}

type Key = (u32, u32, u32);

/// A decoded picture: from the level it was asked for down to a small one.
pub struct Loaded {
    /// The size of the file's picture, whatever level is here.
    pub dims: (u32, u32),
    pub has_alpha: bool,
    /// The finest first; `first` is its level.
    levels: Vec<Arc<RgbaImage>>,
    first: u32,
    tiles: RefCell<HashMap<Key, Arc<RenderImage>>>,
}

impl Loaded {
    /// Keeps `full` from `level` down. Off the UI thread.
    pub fn new(full: RgbaImage, level: u32) -> Self {
        let dims = full.dimensions();
        let has_alpha = full.pixels().any(|p| p.0[3] < 255);
        // The smallest level is always there, also when less was asked for.
        let last = (0..).find(|l| dims.0.max(dims.1) >> l <= SMALLEST).unwrap_or(0);
        let first = level.min(last);
        let shrink = |from: &RgbaImage, level| {
            let (w, h) = size_at(dims, level);
            imageops::thumbnail(from, w, h)
        };
        let mut levels = vec![Arc::new(if first == 0 { full } else { shrink(&full, first) })];
        for level in first + 1..=last {
            let next = shrink(&levels[levels.len() - 1], level);
            levels.push(Arc::new(next));
        }
        Self { dims, has_alpha, levels, first, tiles: RefCell::default() }
    }

    /// The finest level here: 0 is the full size.
    pub fn level(&self) -> u32 {
        self.first
    }

    /// Whether what is here is as sharp as `level` asks.
    pub fn serves(&self, level: u32) -> bool {
        self.first <= level || self.first == 0
    }

    /// The finest pixels here.
    pub fn rgba(&self) -> &Arc<RgbaImage> {
        &self.levels[0]
    }

    /// Bytes of decoded pixels held.
    pub fn bytes(&self) -> usize {
        self.levels.iter().map(|l| l.as_raw().len()).sum()
    }

    /// Draws the picture filling `rect`, as far as it lies in `region`: what is missing of it is made now, at most a few
    /// tiles. False while tiles are missing still.
    fn paint(&self, rect: Bounds<Pixels>, region: Bounds<Pixels>, window: &mut Window, cx: &mut App) -> bool {
        let scale = f32::from(rect.size.width) * window.scale_factor() / self.dims.0.max(1) as f32;
        let at = level_for(scale).saturating_sub(self.first).min(self.levels.len() as u32 - 1);
        let level = &self.levels[at as usize];
        let mut tiles = self.tiles.borrow_mut();
        let (mut fresh, mut whole, mut used) = (0, true, Vec::new());
        for (x, y) in tiles_in(level.dimensions(), rect, region) {
            let key = (at, x, y);
            if !tiles.contains_key(&key) {
                if fresh == FRESH {
                    whole = false;
                    continue;
                }
                fresh += 1;
                tiles.insert(key, cut(level, x, y));
            }
            used.push(key);
            paint_tile(&tiles[&key], (x, y), TILE, level.dimensions(), rect, region, window);
        }
        if tiles.len() > KEPT.max(used.len()) {
            let gone: Vec<Key> = tiles.keys().filter(|k| !used.contains(k)).copied().collect();
            for image in gone.iter().filter_map(|k| tiles.remove(k)) {
                cx.drop_image(image, Some(window));
            }
        }
        whole
    }

    /// Gives the window's memory back.
    pub fn release(&self, cx: &mut App) {
        for (_, image) in self.tiles.borrow_mut().drain() {
            cx.drop_image(image, None);
        }
    }
}

/// The tiles of a level of `size` drawn into `rect` that show in `region`, the ones in the middle first.
fn tiles_in(size: (u32, u32), rect: Bounds<Pixels>, region: Bounds<Pixels>) -> Vec<(u32, u32)> {
    let seen = rect.intersect(&region);
    if seen.size.width <= Pixels::ZERO || seen.size.height <= Pixels::ZERO {
        return Vec::new();
    }
    let span = |from: Pixels, to: Pixels, start: Pixels, whole: Pixels, side: u32| {
        let at = |p: Pixels| (f32::from(p - start) / f32::from(whole) * side as f32).clamp(0.0, side as f32 - 1.0) as u32 / TILE;
        at(from)..=at(to)
    };
    let xs = span(seen.left(), seen.right(), rect.left(), rect.size.width, size.0);
    let ys = span(seen.top(), seen.bottom(), rect.top(), rect.size.height, size.1);
    let middle = (xs.start() + xs.end(), ys.start() + ys.end());
    let mut tiles: Vec<_> = ys.flat_map(|y| xs.clone().map(move |x| (x, y))).collect();
    tiles.sort_by_key(|(x, y)| (2 * x).abs_diff(middle.0) + (2 * y).abs_diff(middle.1));
    tiles
}

/// Tile `(x, y)` of `level` with a pixel of its neighbours on each side, so no seam shows when it is enlarged.
fn cut(level: &RgbaImage, x: u32, y: u32) -> Arc<RenderImage> {
    let (x0, y0, x1, y1) = with_edge(x, y, TILE, level.dimensions());
    let mut bgra = Vec::with_capacity(((x1 - x0) * (y1 - y0) * 4) as usize);
    let (raw, row) = (level.as_raw(), level.width() as usize * 4);
    for y in y0 as usize..y1 as usize {
        let line = &raw[y * row + x0 as usize * 4..y * row + x1 as usize * 4];
        bgra.extend(line.as_chunks::<4>().0.iter().flat_map(|p| [p[2], p[1], p[0], p[3]]));
    }
    tile_image(x1 - x0, y1 - y0, bgra)
}

/// The pixels from (left, top) to (right, bottom) of tile `(x, y)` of side `tile` with its edge.
pub(super) fn with_edge(x: u32, y: u32, tile: u32, size: (u32, u32)) -> (u32, u32, u32, u32) {
    let end = |at: u32, side: u32| ((at + 1) * tile + 1).min(side);
    ((x * tile).saturating_sub(1), (y * tile).saturating_sub(1), end(x, size.0), end(y, size.1))
}

pub(super) fn tile_image(w: u32, h: u32, bgra: Vec<u8>) -> Arc<RenderImage> {
    let pixels = RgbaImage::from_raw(w, h, bgra).expect("as many bytes as pixels");
    Arc::new(RenderImage::new(vec![Frame::new(pixels)]))
}

/// Draws one tile of a level of `size` that fills `rect`; its edge lies under its neighbours.
pub(super) fn paint_tile(image: &Arc<RenderImage>, (x, y): (u32, u32), tile: u32, size: (u32, u32), rect: Bounds<Pixels>, region: Bounds<Pixels>, window: &mut Window) {
    let place = |x: u32, y: u32| {
        point(rect.origin.x + rect.size.width * (x as f32 / size.0 as f32), rect.origin.y + rect.size.height * (y as f32 / size.1 as f32))
    };
    let (x0, y0, x1, y1) = with_edge(x, y, tile, size);
    let whole = Bounds::from_corners(place(x0, y0), place(x1, y1));
    // Neighbours meet on a whole screen pixel: on a part of one both would draw it, a line in what is seen through.
    let scale = window.scale_factor();
    let snap = |p: Point<Pixels>| p.map(|v| px((f32::from(v) * scale).round() / scale));
    let own = Bounds::from_corners(snap(place(x * tile, y * tile)), snap(place(((x + 1) * tile).min(size.0), ((y + 1) * tile).min(size.1))));
    window.with_content_mask(Some(ContentMask { bounds: own.intersect(&region) }), |window| {
        if let Err(e) = window.paint_image(whole, whole, Corners::default(), image.clone(), 0, false) {
            tracing::warn!("could not paint an output image: {e}");
        }
    });
}

/// What there is of a picture right now: its thumbnail at once, its pixels when they are read.
#[derive(Clone)]
pub struct Picture {
    pub dims: (u32, u32),
    pub loaded: Option<Rc<Loaded>>,
    pub thumb: Option<Arc<RenderImage>>,
}

impl Picture {
    pub fn of(loaded: &Rc<Loaded>) -> Self {
        Self { dims: loaded.dims, loaded: Some(loaded.clone()), thumb: None }
    }

    pub fn has_alpha(&self) -> bool {
        self.loaded.as_ref().is_some_and(|l| l.has_alpha)
    }

    /// Draws it filling `rect` within `region`, and asks for another frame while it is not whole.
    pub fn paint(&self, rect: Bounds<Pixels>, region: Bounds<Pixels>, window: &mut Window, cx: &mut App) {
        // The thumbnail lies under the tiles until the last one is there.
        let under = |window: &mut Window| {
            if let Some(thumb) = &self.thumb {
                window.with_content_mask(Some(ContentMask { bounds: region }), |window| {
                    let _ = window.paint_image(rect, rect, Corners::default(), thumb.clone(), 0, false);
                });
            }
        };
        let Some(loaded) = &self.loaded else { return under(window) };
        if !loaded.ready(rect, region, window) {
            under(window);
        }
        if !loaded.paint(rect, region, window, cx) {
            window.request_animation_frame();
        }
    }
}

impl Loaded {
    /// Whether every tile that shows was made before.
    fn ready(&self, rect: Bounds<Pixels>, region: Bounds<Pixels>, window: &Window) -> bool {
        let scale = f32::from(rect.size.width) * window.scale_factor() / self.dims.0.max(1) as f32;
        let at = level_for(scale).saturating_sub(self.first).min(self.levels.len() as u32 - 1);
        let tiles = self.tiles.borrow();
        tiles_in(self.levels[at as usize].dimensions(), rect, region).iter().all(|(x, y)| tiles.contains_key(&(at, *x, *y)))
    }
}

/// Reads the picture at `path` as fine as `need` asks. Off the UI thread.
pub fn read(path: &Path, need: Need) -> Result<Loaded, String> {
    super::item::decode_rgba(path).map(|full| {
        let level = need.level(full.dimensions());
        Loaded::new(full, level)
    })
}

/// How fine a picture has to be.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Need {
    /// Every pixel of the file.
    Whole,
    /// Fitted into so many screen pixels, then enlarged by the zoom.
    Fitted { width: f32, height: f32, zoom: f32 },
}

impl Need {
    pub fn level(self, dims: (u32, u32)) -> u32 {
        match self {
            Need::Whole => 0,
            Need::Fitted { width, height, zoom } => level_for((width / dims.0.max(1) as f32).min(height / dims.1.max(1) as f32) * zoom),
        }
    }
}

#[derive(Default)]
pub struct PixelState {
    pub loaded: Option<Rc<Loaded>>,
    pub failed: Option<String>,
    pub loading: bool,
}

#[cfg(test)]
mod tests {
    // By name: gpui's own `test` attribute comes with a glob import.
    use super::{Bounds, DevicePixels, Loaded, RgbaImage, cut, level_for, point, px, size, tiles_in};

    fn picture(w: u32, h: u32) -> RgbaImage {
        RgbaImage::from_fn(w, h, |x, y| image::Rgba([(x % 256) as u8, (y % 256) as u8, 90, 255]))
    }

    #[test]
    fn the_level_has_a_pixel_for_every_pixel_of_the_screen() {
        for (scale, level) in [(2.0, 0), (1.0, 0), (0.6, 0), (0.5, 1), (0.3, 1), (0.25, 2), (0.05, 4)] {
            assert_eq!(level_for(scale), level, "{scale}");
            assert!(scale >= 1.0 || 1.0 / (1 << level) as f32 >= scale);
        }
    }

    /// A large result shown in the panel holds a fraction of its pixels.
    #[test]
    fn only_what_is_shown_is_kept() {
        let small = Loaded::new(picture(5120, 2880), 3);
        assert_eq!((small.dims, small.level(), small.rgba().dimensions()), ((5120, 2880), 3, (640, 360)));
        assert!(small.bytes() < 5120 * 2880 * 4 / 40, "{}", small.bytes());
        assert!(small.serves(3) && small.serves(5) && !small.serves(1));
        let full = Loaded::new(picture(5120, 2880), 0);
        assert!(full.serves(0) && *full.rgba().as_ref() == picture(5120, 2880));
        // A small picture has no coarser copy than itself.
        let tiny = Loaded::new(picture(100, 40), 4);
        assert_eq!((tiny.level(), tiny.rgba().dimensions()), (0, (100, 40)));
    }

    #[test]
    fn the_tiles_cover_the_level_and_only_those_on_screen_are_made() {
        let rect = Bounds::new(point(px(0.0), px(0.0)), size(px(1300.0), px(700.0)));
        assert_eq!(tiles_in((1300, 700), rect, rect).len(), 6);
        let view = Bounds::new(point(px(600.0), px(20.0)), size(px(100.0), px(100.0)));
        assert_eq!(tiles_in((1300, 700), rect, view), [(1, 0)]);
        assert!(tiles_in((1300, 700), rect, Bounds::new(point(px(2000.0), px(0.0)), size(px(9.0), px(9.0)))).is_empty());
        let level = picture(1300, 700);
        let last = cut(&level, 2, 1);
        assert_eq!(last.size(0), size(DevicePixels(1300 - 1023), DevicePixels(700 - 511)));
        assert_eq!(&last.as_bytes(0).unwrap()[..4], &[90, 255, 255, 255], "blue first, and the edge pixel of its neighbour");
    }
}
