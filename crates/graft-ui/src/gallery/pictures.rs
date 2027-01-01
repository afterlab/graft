//! Pictures of files at the size they are shown. A file is read, made small and cut to its place in the background; the
//! views that asked are drawn again when it is there. The store stays under [`BUDGET`]: what was not drawn lately goes.

use gpui_kit::*;
use image::{Frame, imageops};
use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

/// Bytes of pictures kept. A screen full of cards at twice the scale takes about 15 MB.
const BUDGET: usize = 64 << 20;
/// What was drawn this lately is on screen, or was a moment ago.
const FRESH: Duration = Duration::from_millis(1000);
/// Files read at once, and how many wait. A fast scroll asks for more than anybody looks at: the oldest wishes go, and
/// are asked for again when their card is in view.
const READERS: usize = 4;
const WAITING: usize = 32;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Key {
    path: Arc<Path>,
    width: u32,
    height: u32,
    part: Part,
}

struct Kept {
    image: Arc<RenderImage>,
    bytes: usize,
    used: Instant,
}

#[derive(Default)]
struct Pictures {
    kept: HashMap<Key, Kept>,
    /// The next one to read is the last.
    waiting: Vec<Key>,
    reading: HashSet<Key>,
    /// Files that cannot be read: asked for once.
    broken: HashSet<Arc<Path>>,
    /// The views that drew without a picture they asked for.
    asked: HashSet<EntityId>,
    bytes: usize,
}

impl Global for Pictures {}

/// Which part of a tall picture a wide place shows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Part {
    #[default]
    Middle,
    /// Nearer to its top: people's own pictures of people, whose heads would be cut off.
    Upper,
}

/// The middle of the picture of `path`, see [`part_of`].
pub fn picture(
    path: &Path,
    place: Size<Pixels>,
    window: &Window,
    cx: &mut App,
) -> Option<Arc<RenderImage>> {
    part_of(path, Part::Middle, place, window, cx)
}

/// The picture of `path`, cut to fill `place`; none while it is read, and for a file that is none. Called while drawing.
pub fn part_of(
    path: &Path,
    part: Part,
    place: Size<Pixels>,
    window: &Window,
    cx: &mut App,
) -> Option<Arc<RenderImage>> {
    let device = |side: Pixels| (f32::from(side) * window.scale_factor()).round().max(1.0) as u32;
    let key = Key {
        path: path.into(),
        width: device(place.width),
        height: device(place.height),
        part,
    };
    let view = window.current_view();
    let all = cx.default_global::<Pictures>();
    if let Some(kept) = all.kept.get_mut(&key) {
        kept.used = Instant::now();
        return Some(kept.image.clone());
    }
    if all.broken.contains(&key.path) {
        return None;
    }
    all.asked.insert(view);
    if !all.reading.contains(&key) {
        all.waiting.retain(|k| *k != key);
        all.waiting.push(key.clone());
        let excess = all.waiting.len().saturating_sub(WAITING);
        all.waiting.drain(..excess);
    }
    // The same file at another size until then (the window was made wider).
    let other = all.kept.iter().find(|(k, _)| k.path == key.path);
    let other = other.map(|(_, kept)| kept.image.clone());
    read_on(cx);
    other
}

fn read_on(cx: &mut App) {
    loop {
        let all = cx.default_global::<Pictures>();
        if all.reading.len() >= READERS {
            return;
        }
        let Some(key) = all.waiting.pop() else { return };
        all.reading.insert(key.clone());
        let (path, size, part) = (key.path.clone(), (key.width, key.height), key.part);
        let read = cx
            .background_executor()
            .spawn(async move { load(&path, part, size) });
        cx.spawn(async move |cx| {
            let read = read.await;
            cx.update(|cx| {
                let all = cx.default_global::<Pictures>();
                all.reading.remove(&key);
                match read {
                    Some((image, bytes)) => {
                        let used = Instant::now();
                        all.bytes += bytes;
                        all.kept.insert(key, Kept { image, bytes, used });
                    }
                    None => {
                        tracing::warn!("no picture in {}", key.path.display());
                        all.broken.insert(key.path);
                    }
                }
                let gone = all.let_go(Instant::now());
                let asked: Vec<EntityId> = all.asked.drain().collect();
                for image in gone {
                    cx.drop_image(image, None);
                }
                for view in asked {
                    cx.notify(view);
                }
                read_on(cx);
            });
        })
        .detach();
    }
}

impl Pictures {
    /// Over the budget, takes out what was not drawn for the longest.
    fn let_go(&mut self, now: Instant) -> Vec<Arc<RenderImage>> {
        if self.bytes <= BUDGET {
            return Vec::new();
        }
        let mut old: Vec<(Instant, Key)> = (self.kept.iter())
            .filter(|(_, kept)| now.duration_since(kept.used) > FRESH)
            .map(|(key, kept)| (kept.used, key.clone()))
            .collect();
        old.sort_by_key(|(used, _)| *used);
        let mut gone = Vec::new();
        for (_, key) in old {
            if self.bytes <= BUDGET {
                break;
            }
            if let Some(kept) = self.kept.remove(&key) {
                self.bytes -= kept.bytes;
                gone.push(kept.image);
            }
        }
        gone
    }
}

/// How many pictures are kept and their bytes, for the tests.
#[cfg(test)]
pub fn held(cx: &mut App) -> (usize, usize) {
    let all = cx.default_global::<Pictures>();
    (all.kept.len(), all.bytes)
}

fn load(path: &Path, part: Part, (width, height): (u32, u32)) -> Option<(Arc<RenderImage>, usize)> {
    let reader = image::ImageReader::open(PathBuf::from(path)).ok()?;
    let whole = reader.with_guessed_format().ok()?.decode().ok()?;
    let (x, y, w, h) = cut(part, (whole.width(), whole.height()), (width, height));
    let part = imageops::crop_imm(&whole, x, y, w, h).to_image();
    // Never larger than the file: the window draws it larger itself.
    let (width, height) = match w < width {
        true => (w, h),
        false => (width, height),
    };
    let mut small = match (w, h) == (width, height) {
        true => part,
        false => imageops::resize(&part, width, height, imageops::FilterType::Triangle),
    };
    for pixel in small.pixels_mut() {
        pixel.0.swap(0, 2);
    }
    let bytes = small.len();
    Some((Arc::new(RenderImage::new(vec![Frame::new(small)])), bytes))
}

/// The part of a picture that has the shape of its place: x, y, width and height.
fn cut(part: Part, (w, h): (u32, u32), (pw, ph): (u32, u32)) -> (u32, u32, u32, u32) {
    let shape = f64::from(pw) / f64::from(ph.max(1));
    let (cw, ch) = match f64::from(w) / f64::from(h.max(1)) > shape {
        true => ((f64::from(h) * shape).round() as u32, h),
        false => (w, (f64::from(w) / shape).round() as u32),
    };
    let (cw, ch) = (cw.clamp(1, w), ch.clamp(1, h));
    let top = match part {
        Part::Middle => 2,
        Part::Upper => 6,
    };
    ((w - cw) / 2, (h - ch) / top, cw, ch)
}

#[cfg(test)]
mod tests {
    use super::{BUDGET, Kept, Key, Part, Pictures, cut, load};
    use std::path::Path;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    #[test]
    fn a_picture_is_cut_to_its_place_and_never_made_larger() {
        assert_eq!(
            cut(Part::Middle, (1280, 528), (640, 264)),
            (0, 0, 1280, 528)
        );
        assert_eq!(
            cut(Part::Middle, (1280, 528), (100, 100)),
            (376, 0, 528, 528)
        );
        assert_eq!(
            cut(Part::Middle, (100, 400), (100, 100)),
            (0, 150, 100, 100)
        );
        assert_eq!(cut(Part::Upper, (100, 400), (100, 100)), (0, 50, 100, 100));
        assert_eq!(
            cut(Part::Upper, (1280, 528), (100, 100)),
            (376, 0, 528, 528)
        );
        let cover = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../examples/library/covers/z-image-turbo.webp");
        let (image, bytes) = load(&cover, Part::Middle, (320, 132)).expect("a WebP");
        let size = image.size(0);
        assert_eq!((size.width.0, size.height.0), (320, 132));
        assert_eq!(bytes, 320 * 132 * 4);
        let (image, _) = load(&cover, Part::Middle, (5120, 2112)).expect("a WebP");
        assert_eq!(image.size(0).width.0, 1280);
        assert!(load(Path::new("/nowhere/a.webp"), Part::Middle, (1, 1)).is_none());
    }

    #[test]
    fn over_the_budget_the_ones_not_looked_at_go_first() {
        let now = Instant::now();
        let mut all = Pictures::default();
        let one = BUDGET / 4;
        for i in 0..6u32 {
            let key = Key {
                path: Path::new("a").into(),
                width: i,
                height: 1,
                part: Part::Middle,
            };
            let image = Arc::new(gpui_kit::RenderImage::new(Vec::new()));
            let used = now - Duration::from_secs(u64::from(10 - i));
            all.bytes += one;
            all.kept.insert(
                key,
                Kept {
                    image,
                    bytes: one,
                    used,
                },
            );
        }
        assert_eq!(all.let_go(now).len(), 2);
        let mut left: Vec<u32> = all.kept.keys().map(|k| k.width).collect();
        left.sort_unstable();
        assert_eq!(left, [2, 3, 4, 5]);
        // What is on screen stays, whatever it takes.
        all.kept.values_mut().for_each(|k| k.used = now);
        all.bytes = BUDGET * 2;
        assert!(all.let_go(now).is_empty());
    }
}
