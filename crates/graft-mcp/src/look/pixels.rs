//! Pictures as they are read, cut and made smaller or larger.

use graft_core::types::fs_util::size_label;
use graft_tokens::{self as tk, ColorRole};
use image::{ImageReader, RgbImage, RgbaImage, imageops};
use std::{
    io::{BufRead, BufReader, Cursor, Seek},
    path::Path,
};

/// Larger files are not read, and none that unpacks to more.
const MOST_BYTES: u64 = 64 << 20;
const MOST_UNPACKED: u64 = 1 << 30;
/// The side of a square of the checkerboard behind what can be seen through.
const SQUARE: u32 = 12;
/// A larger answer is sent as JPEG.
const MOST_PNG: usize = 3 << 20;
const QUALITY: u8 = 93;

/// A picture, or the part of one that was asked for.
pub(super) struct Pixels {
    /// The colours are multiplied with what covers them, so that no edge gets a rim when its size changes.
    rgba: RgbaImage,
    /// Its size before it was made smaller.
    pub full: [u32; 2],
    /// Something can be seen through it.
    pub clear: bool,
}

/// Reads the picture at `path`.
pub(super) fn open(path: &Path) -> Result<Pixels, String> {
    fits(path)?;
    let file = std::fs::File::open(path).map_err(|e| format!("it cannot be read: {e}"))?;
    decode(BufReader::new(file))
}

/// Whether the file is there and not too large to be read.
pub(super) fn fits(path: &Path) -> Result<(), String> {
    let about = std::fs::metadata(path).map_err(|e| format!("it cannot be read: {e}"))?;
    let bytes = about.len();
    if bytes > MOST_BYTES {
        return Err(format!(
            "the file has {}; pictures up to {} are shown",
            size_label(bytes),
            size_label(MOST_BYTES)
        ));
    }
    Ok(())
}

pub(super) fn decode(from: impl BufRead + Seek) -> Result<Pixels, String> {
    let wrong = |e: &dyn std::fmt::Display| format!("it cannot be read as a picture: {e}");
    let mut reader = ImageReader::new(from)
        .with_guessed_format()
        .map_err(|e| wrong(&e))?;
    let mut limits = image::Limits::default();
    limits.max_alloc = Some(MOST_UNPACKED);
    reader.limits(limits);
    let mut rgba = reader.decode().map_err(|e| wrong(&e))?.into_rgba8();
    let mut clear = false;
    for p in rgba.pixels_mut().filter(|p| p[3] < 255) {
        clear = true;
        for i in 0..3 {
            p[i] = (u16::from(p[i]) * u16::from(p[3]) / 255) as u8;
        }
    }
    let full = [rgba.width(), rgba.height()];
    Ok(Pixels { rgba, full, clear })
}

impl Pixels {
    /// The part `[x, y, width, height]`, each from 0 to 1; at least one pixel.
    pub fn crop(self, part: Option<[f64; 4]>) -> Self {
        let Some([x, y, w, h]) = part else {
            return self;
        };
        let side = |from: f64, size: f64, all: u32| {
            let start = ((from * f64::from(all)).round() as u32).min(all - 1);
            let end = (((from + size) * f64::from(all)).round() as u32).clamp(start + 1, all);
            (start, end - start)
        };
        let ((x, w), (y, h)) = (side(x, w, self.full[0]), side(y, h, self.full[1]));
        let rgba = imageops::crop_imm(&self.rgba, x, y, w, h).to_image();
        Self {
            rgba,
            full: [w, h],
            clear: self.clear,
        }
    }

    /// No larger than it can be shown: several pictures wait for each other in the memory.
    pub fn at_most(mut self, side: u32) -> Self {
        let [w, h] = self.full;
        let long = w.max(h);
        if long > side {
            let of = |s: u32| ((u64::from(s) * u64::from(side) / u64::from(long)) as u32).max(1);
            self.rgba = resized(&self.rgba, [of(w), of(h)]);
        }
        self
    }

    /// As it is shown, in this size; a checkerboard where it can be seen through.
    pub fn drawn(&self, size: [u32; 2]) -> RgbImage {
        let sized;
        let rgba = match self.rgba.dimensions() == (size[0], size[1]) {
            true => &self.rgba,
            false => {
                sized = resized(&self.rgba, size);
                &sized
            }
        };
        let byte = |v: f32| (v * 255.0).round() as u16;
        let checker = [ColorRole::ViewerCheckerLight, ColorRole::ViewerCheckerDark];
        let checker = checker.map(|role| {
            let c = tk::color(role);
            [byte(c.r), byte(c.g), byte(c.b)]
        });
        RgbImage::from_fn(size[0], size[1], |x, y| {
            let p = rgba.get_pixel(x, y);
            let behind = checker[((x / SQUARE + y / SQUARE) % 2) as usize];
            let rest = 255 - u16::from(p[3]);
            image::Rgb([0, 1, 2].map(|i| (u16::from(p[i]) + behind[i] * rest / 255).min(255) as u8))
        })
    }
}

fn resized(from: &RgbaImage, [w, h]: [u32; 2]) -> RgbaImage {
    // Whole steps up keep each pixel as it is: a fault is not smoothed away, and none is made.
    let whole = w >= from.width() && w % from.width() == 0 && h % from.height() == 0;
    let filter = match whole {
        true => imageops::FilterType::Nearest,
        false => imageops::FilterType::CatmullRom,
    };
    imageops::resize(from, w, h, filter)
}

/// The picture as it is sent, and its type.
pub(super) fn packed(picture: &RgbImage) -> Result<(Vec<u8>, &'static str), String> {
    let mut png = Cursor::new(Vec::new());
    picture
        .write_to(&mut png, image::ImageFormat::Png)
        .map_err(|e| e.to_string())?;
    let png = png.into_inner();
    if png.len() <= MOST_PNG {
        return Ok((png, "image/png"));
    }
    let mut jpeg = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, QUALITY)
        .encode_image(picture)
        .map_err(|e| e.to_string())?;
    Ok((jpeg, "image/jpeg"))
}
