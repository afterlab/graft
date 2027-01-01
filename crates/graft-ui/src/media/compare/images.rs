//! The image pair a compare view shows: both files of the selected pair as textures at one shared scale,
//! the difference picture for the current gain, and the work that loads them off the UI thread.

use std::{path::PathBuf, sync::Arc};

use gpui_kit::RenderImage;

use super::diff::{self, DiffStats, Gain, Pixels};
use super::mode::same_shape;
use crate::media::{
    kind::{MediaKind, MediaSource},
    still::image::{self, Decoded, Tex, scaled, shared_fraction},
};

/// The difference picture at one gain.
pub struct DiffTex {
    pub gain: Gain,
    pub image: Arc<RenderImage>,
    pub stats: DiffStats,
}

/// Both pictures of a pair and their downscaled posters.
pub struct Pictures {
    pub full: (Decoded, Decoded),
    pub posters: (Decoded, Decoded),
}

/// Results of the worker jobs, tagged with what they were asked for so stale ones are dropped.
pub enum Loaded {
    Pair {
        generation: u64,
        index: usize,
        result: Result<Pictures, String>,
    },
    Diff {
        generation: u64,
        index: usize,
        gain: Gain,
        result: Result<(image::Decoded, DiffStats), String>,
    },
}

#[derive(Default)]
pub struct ImagePair {
    pub a: Vec<MediaSource>,
    pub b: Vec<MediaSource>,
    /// Selected pair; the shorter list repeats its last item.
    pub index: usize,
    pub tex: [Option<Tex>; 2],
    /// Downscaled copies kept while the full textures are released, shown at once on return.
    pub poster: [Option<Tex>; 2],
    pub diff: Option<DiffTex>,
    pub error: Option<String>,
    pub loading: bool,
    pub diff_busy: bool,
}

impl ImagePair {
    pub fn new(a: Vec<MediaSource>, b: Vec<MediaSource>) -> Self {
        Self {
            a,
            b,
            ..Self::default()
        }
    }

    pub fn len(&self) -> usize {
        self.a.len().max(self.b.len())
    }

    pub fn is_empty(&self) -> bool {
        self.a.is_empty() || self.b.is_empty()
    }

    /// The files of pair `index`.
    pub fn pair(&self, index: usize) -> Option<(&MediaSource, &MediaSource)> {
        Some((nth_or_last(&self.a, index)?, nth_or_last(&self.b, index)?))
    }

    /// Sizes the pictures of the selected pair are drawn and compared at: the files' own, but B takes A's when the two
    /// have the same shape.
    pub fn dims(&self) -> [Option<(u32, u32)>; 2] {
        match self.sizes() {
            [Some(a), Some(b)] if same_shape(a, b) => [Some(a), Some(a)],
            sizes => sizes,
        }
    }

    /// The files' own sizes, from metadata until the decode reports them.
    pub fn sizes(&self) -> [Option<(u32, u32)>; 2] {
        let pair = self.pair(self.index);
        [0, 1].map(|side| {
            self.tex[side].as_ref().map(|t| t.original).or_else(|| {
                let source = pair.map(|p| if side == 0 { p.0 } else { p.1 })?;
                Some((source.meta_u32("width")?, source.meta_u32("height")?))
            })
        })
    }

    /// Both files' sizes, when known and different.
    pub fn mismatch(&self) -> Option<((u32, u32), (u32, u32))> {
        match self.sizes() {
            [Some(a), Some(b)] if a != b => Some((a, b)),
            _ => None,
        }
    }

    /// The region both pictures could occupy: the union of their sizes (square until known).
    pub fn union(&self) -> (u32, u32) {
        let [a, b] = self.dims();
        match (a, b) {
            (Some(a), Some(b)) => (a.0.max(b.0), a.1.max(b.1)),
            (Some(d), None) | (None, Some(d)) => d,
            (None, None) => (1, 1),
        }
    }

    /// Both sides can be drawn: from the full texture, else from the kept poster.
    pub fn showable(&self) -> bool {
        (0..2).all(|i| self.tex[i].is_some() || self.poster[i].is_some())
    }

    /// The texture to draw for `side`: full resolution when held, else the poster.
    pub fn shown(&self, side: usize) -> Option<&Tex> {
        self.tex[side].as_ref().or(self.poster[side].as_ref())
    }

    pub fn ready(&self) -> bool {
        self.tex.iter().all(Option::is_some)
    }

    /// Textures held now: the two pictures and the difference.
    #[cfg(feature = "dev")]
    pub fn held(&self) -> usize {
        self.tex.iter().flatten().count() + usize::from(self.diff.is_some())
    }

    /// Everything the pair holds, for `drop_image`.
    pub fn take_images(&mut self) -> Vec<Arc<RenderImage>> {
        let mut out: Vec<_> = self
            .tex
            .iter_mut()
            .filter_map(Option::take)
            .map(|t| t.image)
            .collect();
        out.extend(self.diff.take().map(|d| d.image));
        self.loading = false;
        out
    }

    /// The posters, for `drop_image` (a new pair must not show the old pair's posters).
    pub fn take_posters(&mut self) -> Vec<Arc<RenderImage>> {
        self.poster
            .iter_mut()
            .filter_map(Option::take)
            .map(|t| t.image)
            .collect()
    }

    pub fn select(&mut self, index: usize) -> bool {
        let index = index.min(self.len().saturating_sub(1));
        std::mem::replace(&mut self.index, index) != index
    }

    pub fn paths(&self) -> Option<(PathBuf, PathBuf)> {
        self.pair(self.index)
            .map(|(a, b)| (a.path.clone(), b.path.clone()))
    }
}

fn nth_or_last(list: &[MediaSource], index: usize) -> Option<&MediaSource> {
    list.get(index.min(list.len().checked_sub(1)?))
}

/// Decode both files of a pair at one scale (bounded) on a media worker.
pub fn request_pair(
    tx: async_channel::Sender<Loaded>,
    generation: u64,
    index: usize,
    (a, b): (PathBuf, PathBuf),
) {
    run(move || {
        let _ = tx.send_blocking(Loaded::Pair {
            generation,
            index,
            result: load_pair(&a, &b),
        });
    });
}

fn poster(d: &Decoded) -> Decoded {
    let (w, h) = d.bgra.dimensions();
    let side = image::POSTER_SIDE;
    let bgra = if w.max(h) > side {
        let f = side as f32 / w.max(h) as f32;
        ::image::imageops::thumbnail(
            &d.bgra,
            ((w as f32 * f) as u32).max(1),
            ((h as f32 * f) as u32).max(1),
        )
    } else {
        d.bgra.clone()
    };
    Decoded {
        bgra,
        original: d.original,
    }
}

fn load_pair(a: &std::path::Path, b: &std::path::Path) -> Result<Pictures, String> {
    let dims = |p: &std::path::Path| {
        ::image::image_dimensions(p).map_err(|e| format!("{}: {e}", p.display()))
    };
    let (da, mut db) = (dims(a)?, dims(b)?);
    // B of the same shape is brought to A's size, so the two lie on each other pixel by pixel.
    if same_shape(da, db) {
        db = da;
    }
    let fraction = shared_fraction(da, db);
    let load = |p: &std::path::Path, d: (u32, u32)| {
        image::decode_to(p, MediaKind::Image, |own| {
            (fraction < 1.0 || own != d).then(|| scaled(d, fraction))
        })
    };
    let full = (load(a, da)?, load(b, db)?);
    let posters = (poster(&full.0), poster(&full.1));
    Ok(Pictures { full, posters })
}

/// Compute the difference of two loaded pictures at `gain` on a media worker.
pub fn request_diff(
    tx: async_channel::Sender<Loaded>,
    generation: u64,
    index: usize,
    gain: Gain,
    (a, b): (Arc<RenderImage>, Arc<RenderImage>),
) {
    run(move || {
        let view = |t: &RenderImage| {
            let s = t.size(0);
            Some((
                t.as_bytes(0)?.to_vec(),
                (
                    u32::try_from(s.width.0).ok()?,
                    u32::try_from(s.height.0).ok()?,
                ),
            ))
        };
        let result = match (view(&a), view(&b)) {
            (Some(a), Some(b)) => {
                let d = diff::compute(
                    Pixels {
                        data: &a.0,
                        size: a.1,
                    },
                    Pixels {
                        data: &b.0,
                        size: b.1,
                    },
                    gain,
                );
                let original = d.image.dimensions();
                Ok((
                    Decoded {
                        bgra: d.image,
                        original,
                    },
                    d.stats,
                ))
            }
            _ => Err("a picture has no pixel data".to_owned()),
        };
        let _ = tx.send_blocking(Loaded::Diff {
            generation,
            index,
            gain,
            result,
        });
    });
}

fn run(job: impl FnOnce() + Send + 'static) {
    if let Err(e) = crate::media::pool::run(job) {
        tracing::error!("compare view: {e}");
    }
}

#[cfg(test)]
mod tests {
    use super::{ImagePair, load_pair};
    use crate::media::MediaSource;

    /// An upscaled copy is compared at A's size, whole; a picture of another shape keeps its own.
    #[test]
    fn a_pair_of_one_shape_is_loaded_at_one_size() {
        let dir = std::env::temp_dir().join(format!("graft-compare-shape-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let save = |name: &str, w: u32, h: u32| {
            let path = dir.join(name);
            image::RgbImage::new(w, h).save(&path).unwrap();
            path
        };
        let (small, large, tall) = (save("a.png", 100, 60), save("b.png", 200, 120), save("c.png", 60, 100));
        let sizes = |b: &std::path::Path| {
            let full = load_pair(&small, b).unwrap().full;
            (full.0.bgra.dimensions(), full.1.bgra.dimensions(), full.1.original)
        };
        assert_eq!(sizes(&large), ((100, 60), (100, 60), (200, 120)));
        assert_eq!(sizes(&tall), ((100, 60), (60, 100), (60, 100)));
        let source = |p: &std::path::Path, w: u32, h: u32| MediaSource::new(p.to_path_buf(), "image/png", serde_json::json!({"width": w, "height": h}));
        let pair = ImagePair::new(vec![source(&small, 100, 60)], vec![source(&large, 200, 120)]);
        assert_eq!((pair.dims(), pair.union()), ([Some((100, 60)); 2], (100, 60)));
        assert_eq!(pair.mismatch(), Some(((100, 60), (200, 120))), "the note still says so");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
