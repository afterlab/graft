//! The spectrogram: a short-time Fourier transform of the mono mix over the visible range, made on a
//! media worker into a BGRA picture with one column per device pixel (bounded) and log-spaced
//! frequency rows (low at the bottom), coloured from the sunken surface through the accent to the
//! foreground by level, so it is drawn with token colours only.

use std::{f32::consts::PI, ops::Range, sync::Arc};

use gpui_kit::RenderImage;
use graft_tokens as tk;
use image::{Frame, RgbaImage};

use super::pcm::Pcm;

/// Most columns computed (a dock-wide view at a high scale factor stays cheap).
pub const MAX_COLUMNS: usize = 768;
/// Frequency rows of the picture.
pub const ROWS: usize = 160;
/// Levels shown: this many dB below full scale map to the background colour.
const RANGE_DB: f32 = 96.0;
/// Lowest frequency drawn (Hz).
const LOW_HZ: f32 = 30.0;
/// Level fraction at which the colour reaches the accent (the rest goes on to the foreground).
const ACCENT_AT: f32 = 0.65;

/// What to draw: the frames `range` at `columns` columns.
#[derive(Clone, Debug, PartialEq)]
pub struct SpectrumRequest {
    pub range: Range<f64>,
    pub columns: usize,
}

fn bgra(c: tk::Rgba) -> [f32; 3] {
    [c.b, c.g, c.r]
}

/// In-place radix-2 FFT of `re` / `im` (length a power of two).
fn fft(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let angle = -2.0 * PI / len as f32;
        let (wr, wi) = (angle.cos(), angle.sin());
        for start in (0..n).step_by(len) {
            let (mut cr, mut ci) = (1.0f32, 0.0f32);
            for k in 0..len / 2 {
                let (a, b) = (start + k, start + k + len / 2);
                let (tr, ti) = (re[b] * cr - im[b] * ci, re[b] * ci + im[b] * cr);
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
                let next = cr * wr - ci * wi;
                ci = cr * wi + ci * wr;
                cr = next;
            }
        }
        len <<= 1;
    }
}

/// The spectrogram picture for `req`, or `None` for an empty range.
pub fn render(pcm: &Pcm, req: &SpectrumRequest) -> Option<Arc<RenderImage>> {
    let columns = req.columns.clamp(1, MAX_COLUMNS);
    let frames = pcm.frames();
    if frames == 0 || req.range.end <= req.range.start {
        return None;
    }
    let size = if pcm.rate >= 32_000 { 2048 } else { 1024 };
    let window: Vec<f32> = (0..size)
        .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f32 / size as f32).cos())
        .collect();
    // A Hann window halves a sine's amplitude: full scale reads 0 dB.
    let norm = 4.0 / size as f32;
    let nyquist = pcm.rate as f32 / 2.0;
    let (low, high) = (LOW_HZ.min(nyquist / 2.0).ln(), nyquist.ln());
    // Each row's bin span, top row first.
    let spans: Vec<(usize, usize)> = (0..ROWS)
        .map(|r| {
            let edge = |r: f32| {
                (low + (1.0 - r / ROWS as f32) * (high - low)).exp() * size as f32 / pcm.rate as f32
            };
            let (top, bottom) = (edge(r as f32), edge(r as f32 + 1.0));
            let lo = (bottom.floor() as usize).max(1);
            (lo, (top.ceil() as usize).clamp(lo + 1, size / 2))
        })
        .collect();
    let (back, accent, fore) = (
        bgra(tk::color(tk::ColorRole::SurfaceSunken)),
        bgra(tk::color(tk::ColorRole::Accent)),
        bgra(tk::color(tk::ColorRole::Foreground)),
    );
    let mut pixels = vec![0u8; columns * ROWS * 4];
    let (mut re, mut im) = (vec![0.0f32; size], vec![0.0f32; size]);
    let per = (req.range.end - req.range.start) / columns as f64;
    for x in 0..columns {
        let centre = req.range.start + (x as f64 + 0.5) * per;
        let first = centre as i64 - size as i64 / 2;
        for i in 0..size {
            let n = first + i as i64;
            re[i] = if n >= 0 && (n as usize) < frames {
                pcm.mono(n as usize) * window[i]
            } else {
                0.0
            };
            im[i] = 0.0;
        }
        fft(&mut re, &mut im);
        for (y, &(lo, hi)) in spans.iter().enumerate() {
            let power = (lo..hi)
                .map(|k| re[k] * re[k] + im[k] * im[k])
                .fold(0.0f32, f32::max);
            let level_db = 10.0 * (power.max(f32::MIN_POSITIVE)).log10() + 20.0 * norm.log10();
            let t = ((level_db + RANGE_DB) / RANGE_DB).clamp(0.0, 1.0);
            let (from, to, f) = if t < ACCENT_AT {
                (back, accent, t / ACCENT_AT)
            } else {
                (accent, fore, (t - ACCENT_AT) / (1.0 - ACCENT_AT))
            };
            let at = (y * columns + x) * 4;
            for c in 0..3 {
                pixels[at + c] = ((from[c] + (to[c] - from[c]) * f) * 255.0).round() as u8;
            }
            pixels[at + 3] = u8::MAX;
        }
    }
    let image = RgbaImage::from_raw(columns as u32, ROWS as u32, pixels)?;
    Some(Arc::new(RenderImage::new(vec![Frame::new(image)])))
}
