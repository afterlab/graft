//! A sound as a curve, and what can be told of it: how loud, where it is silent, where it is cut off at the top.

use crate::picture::hex;
use graft_tokens::{self as tk, ColorRole};
use serde_json::{Value, json};
use std::{collections::BTreeMap, fmt::Write, fs::File, path::Path};
use symphonia::core::{
    audio::SampleBuffer,
    codecs::{CODEC_TYPE_NULL, DecoderOptions},
    errors::Error,
    formats::FormatOptions,
    io::MediaSourceStream,
    meta::MetadataOptions,
    probe::Hint,
};

/// Channels that are drawn.
const LANES: usize = 2;
/// Parts of the curve kept: past it two become one.
const PARTS: usize = 1 << 19;
/// Quieter than this (-60 dB) for this long is a silent part.
const SILENT: f32 = 0.001;
const SILENT_SECONDS: f64 = 0.3;
/// So many samples in a row at the very top are cut off.
const CUT: f32 = 0.999;
const CUT_SAMPLES: u32 = 3;
/// How loud it is at a place is the mean of so many seconds; in a part shorter than WAVES only the waves are drawn.
const LOUDNESS: f64 = 0.02;
const WAVES: f64 = 1.0;
/// Silent parts and cuts that are told one by one.
const TOLD: usize = 8;

/// The lowest and the highest sample of a few, and the sum of their squares.
#[derive(Clone, Copy, Default)]
struct Part {
    low: f32,
    high: f32,
    squares: f64,
}

impl Part {
    fn with(self, other: Self) -> Self {
        Self {
            low: self.low.min(other.low),
            high: self.high.max(other.high),
            squares: self.squares + other.squares,
        }
    }

    fn top(self) -> f32 {
        self.high.max(-self.low)
    }
}

pub(super) struct Sound {
    rate: u32,
    channels: usize,
    frames: u64,
    /// Frames of each part.
    step: u64,
    lanes: Vec<Vec<Part>>,
    /// Where it is cut off, in seconds.
    cuts: Vec<f64>,
    /// How often.
    cut: usize,
}

/// Reads the sound at `path` (wav, flac, mp3, ogg vorbis).
pub(super) fn open(path: &Path) -> Result<Sound, String> {
    const KINDS: &str = "it cannot be read as a sound: wav, flac, mp3 and ogg vorbis can";
    let file = File::open(path).map_err(|e| format!("it cannot be read: {e}"))?;
    let mut hint = Hint::new();
    if let Some(ending) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ending);
    }
    let stream = MediaSourceStream::new(Box::new(file), Default::default());
    let (form, meta) = (FormatOptions::default(), MetadataOptions::default());
    let probed = symphonia::default::get_probe().format(&hint, stream, &form, &meta);
    let mut format = probed.map_err(|_| KINDS)?.format;
    let mut tracks = format.tracks().iter();
    let track = tracks.find(|t| t.codec_params.codec != CODEC_TYPE_NULL);
    let (id, params) = track.map(|t| (t.id, t.codec_params.clone())).ok_or(KINDS)?;
    let decoder = symphonia::default::get_codecs().make(&params, &DecoderOptions::default());
    let mut decoder = decoder.map_err(|_| KINDS)?;
    let mut meter: Option<Meter> = None;
    let mut buffer: Option<SampleBuffer<f32>> = None;
    // A file that breaks off is shown as far as it goes.
    while let Ok(packet) = format.next_packet() {
        if packet.track_id() != id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(Error::DecodeError(_)) => continue,
            Err(_) => break,
        };
        let spec = *decoded.spec();
        let channels = spec.channels.count();
        if channels == 0 {
            continue;
        }
        let need = decoded.capacity() * channels;
        if buffer.as_ref().is_none_or(|b| b.capacity() < need) {
            buffer = Some(SampleBuffer::new(decoded.capacity() as u64, spec));
        }
        let Some(samples) = &mut buffer else { continue };
        samples.copy_interleaved_ref(decoded);
        let meter = meter.get_or_insert_with(|| Meter::new(spec.rate, channels));
        meter.take(samples.samples());
    }
    meter
        .map(Meter::end)
        .filter(|s| s.frames > 0)
        .ok_or_else(|| "it holds no sound".into())
}

struct Meter {
    sound: Sound,
    now: Vec<Part>,
    held: u64,
    /// Samples in a row at the top, by lane.
    tops: Vec<u32>,
}

impl Meter {
    fn new(rate: u32, channels: usize) -> Self {
        let lanes = channels.min(LANES);
        Self {
            sound: Sound {
                rate: rate.max(1),
                channels,
                frames: 0,
                // A quarter of a millisecond.
                step: u64::from(rate / 4_000).max(1),
                lanes: vec![Vec::new(); lanes],
                cuts: Vec::new(),
                cut: 0,
            },
            now: vec![Part::default(); lanes],
            held: 0,
            tops: vec![0; lanes],
        }
    }

    fn take(&mut self, samples: &[f32]) {
        for frame in samples.chunks_exact(self.sound.channels) {
            for (lane, sample) in frame.iter().take(LANES).enumerate() {
                let part = &mut self.now[lane];
                part.low = part.low.min(*sample);
                part.high = part.high.max(*sample);
                part.squares += f64::from(*sample) * f64::from(*sample);
                let top = &mut self.tops[lane];
                *top = if sample.abs() >= CUT { *top + 1 } else { 0 };
                if *top == CUT_SAMPLES {
                    self.sound.cut += 1;
                    if self.sound.cuts.len() < 2_000 {
                        let at = self.sound.frames as f64 / f64::from(self.sound.rate);
                        self.sound.cuts.push(at);
                    }
                }
            }
            self.sound.frames += 1;
            self.held += 1;
            if self.held == self.sound.step {
                self.put();
            }
        }
    }

    fn put(&mut self) {
        let sound = &mut self.sound;
        for (lane, part) in sound.lanes.iter_mut().zip(&mut self.now) {
            lane.push(std::mem::take(part));
        }
        self.held = 0;
        if sound.lanes[0].len() >= PARTS {
            sound.step *= 2;
            for lane in &mut sound.lanes {
                *lane = lane.chunks(2).map(joined).collect();
            }
        }
    }

    fn end(mut self) -> Sound {
        if self.held > 0 {
            self.put();
        }
        self.sound
    }
}

fn joined(parts: &[Part]) -> Part {
    let mut all = parts.iter().copied();
    let first = all.next().unwrap_or_default();
    all.fold(first, Part::with)
}

/// Decibels below the loudest a file can hold; none for no sound at all.
fn decibels(level: f64) -> Option<f64> {
    (level > 1e-6).then(|| (level.log10() * 200.0).round() / 10.0)
}

fn hundredths(seconds: f64) -> f64 {
    (seconds * 100.0).round() / 100.0
}

impl Sound {
    pub fn seconds(&self) -> f64 {
        self.frames as f64 / f64::from(self.rate)
    }

    fn at(&self, part: usize) -> f64 {
        (part as u64 * self.step) as f64 / f64::from(self.rate)
    }

    fn loudest(&self) -> (f32, f64) {
        let parts = self.lanes.iter().flat_map(|l| l.iter().enumerate());
        let (at, top) = parts.fold((0, 0f32), |(at, top), (i, p)| match p.top() > top {
            true => (i, p.top()),
            false => (at, top),
        });
        (top, self.at(at))
    }

    fn silent(&self) -> Vec<[f64; 2]> {
        let quiet = |i: usize| self.lanes.iter().all(|l| l[i].top() < SILENT);
        let mut out = Vec::new();
        let mut since = None;
        let all = self.lanes[0].len();
        for i in 0..=all {
            match (since, i < all && quiet(i)) {
                (None, true) => since = Some(i),
                (Some(from), false) => {
                    let to = if i == all { self.seconds() } else { self.at(i) };
                    if to - self.at(from) >= SILENT_SECONDS {
                        out.push([hundredths(self.at(from)), hundredths(to)]);
                    }
                    since = None;
                }
                _ => {}
            }
        }
        out
    }

    pub fn facts(&self) -> BTreeMap<String, Value> {
        let (top, at) = self.loudest();
        let squares: f64 = self.lanes.iter().flatten().map(|p| p.squares).sum();
        let average = (squares / (self.frames * self.lanes.len() as u64) as f64).sqrt();
        let silent = self.silent();
        let mut out = BTreeMap::from([
            ("channels".to_owned(), json!(self.channels)),
            ("sample_rate".to_owned(), json!(self.rate)),
        ]);
        let mut put = |name: &str, value: Value| out.insert(name.to_owned(), value);
        if let Some(loudest) = decibels(f64::from(top)) {
            put("loudest_db", json!(loudest));
            put("loudest_at", json!(hundredths(at)));
        }
        if let Some(average) = decibels(average) {
            put("average_db", json!(average));
        }
        if !silent.is_empty() {
            put("silent", json!(silent[..silent.len().min(TOLD)]));
        }
        if silent.len() > TOLD {
            put("more_silent", json!(silent.len() - TOLD));
        }
        if self.cut > 0 {
            put("cut_off", json!(self.cut));
            put("cut_off_at", json!(hundredths(self.cuts[0])));
        }
        out
    }

    /// Draws the part of it from `range` (0 to 1) into the box, a lane for each channel, over a line of its seconds.
    pub fn draw(&self, out: &mut String, [x, y, w, h]: [f32; 4], range: [f64; 2]) {
        let color = |role| hex(tk::color(role));
        const AXIS: f32 = 22.0;
        let seconds = self.seconds();
        let (from, to) = (range[0] * seconds, range[1] * seconds);
        let span = (to - from).max(1e-6);
        let place = |at: f64| x + ((at - from) / span) as f32 * w;
        // A quiet one is drawn larger, and the line at the top says how loud that is.
        let top = self.loudest().0;
        let full = if top > 0.25 || top <= 0.0 { 1.0 } else { top };
        let lane_h = (h - AXIS) / self.lanes.len() as f32;
        let _ = write!(
            out,
            r#"<rect x="{x}" y="{y}" width="{w}" height="{}" fill="{}"/>"#,
            h - AXIS,
            color(ColorRole::SurfaceSunken)
        );
        for [a, b] in self.silent() {
            let (a, b) = (place(a).max(x), place(b).min(x + w));
            if b > a {
                let _ = write!(
                    out,
                    r#"<rect x="{a:.1}" y="{y}" width="{:.1}" height="{}" fill="{}" opacity="0.28"/>"#,
                    b - a,
                    h - AXIS,
                    color(ColorRole::Warn)
                );
                if b - a > 60.0 {
                    label(out, [(a + b) / 2.0, y + 16.0], "middle", "silent");
                }
            }
        }
        for (i, lane) in self.lanes.iter().enumerate() {
            let mid = y + lane_h * (i as f32 + 0.5);
            let half = lane_h / 2.0 - 4.0;
            let level = |v: f32| mid - (v / full).clamp(-1.0, 1.0) * half;
            let (mut curve, mut body) = (String::new(), String::new());
            let columns = w.floor().max(1.0) as usize;
            let one = span / columns as f64;
            let parts = |from: f64, to: f64| {
                let part =
                    |at: f64| ((at.max(0.0) * f64::from(self.rate)) as u64 / self.step) as usize;
                let first = part(from).min(lane.len() - 1);
                &lane[first..part(to).clamp(first + 1, lane.len())]
            };
            // How loud it is round a place says nothing where single waves can be seen.
            let round = if one < LOUDNESS { LOUDNESS / 2.0 } else { 0.0 };
            for column in 0..columns {
                let at = from + one * column as f64;
                let p = joined(parts(at, at + one));
                let cx = x + column as f32 + 0.5;
                let (high, low) = (level(p.high), level(p.low).max(level(p.high) + 1.0));
                let _ = write!(curve, "M{cx:.1} {high:.1}V{low:.1}");
                if span > WAVES {
                    let some = parts(at - round, at + one + round);
                    let frames = some.len() as f64 * self.step as f64;
                    let mean = (joined(some).squares / frames).sqrt() as f32;
                    let _ = write!(
                        body,
                        "M{cx:.1} {:.1}V{:.1}",
                        level(mean),
                        level(-mean) + 0.5
                    );
                }
            }
            let line = |out: &mut String, d: &str, color: &str, opacity: f32| {
                let _ = write!(
                    out,
                    r#"<path d="{d}" stroke="{color}" stroke-width="1" fill="none" opacity="{opacity}"/>"#
                );
            };
            for v in [full, 0.0, -full] {
                let d = format!("M{x} {0:.1}H{1}", level(v), x + w);
                line(out, &d, &color(ColorRole::BorderHover), 1.0);
            }
            line(out, &curve, &color(ColorRole::Accent), 0.65);
            line(out, &body, &color(ColorRole::Foreground), 0.9);
            if let Some(db) = decibels(f64::from(full)) {
                let side = match (self.lanes.len(), i) {
                    (1, _) => "",
                    (_, 0) => "left, ",
                    _ => "right, ",
                };
                label(
                    out,
                    [x + 6.0, mid - half + 14.0],
                    "start",
                    &format!("{side}{db} dB"),
                );
            }
        }
        // Where it is cut off at the top, in red over everything.
        let mut last = f32::MIN;
        for at in self.cuts.iter().map(|at| place(*at)) {
            if at - last >= 1.0 && at >= x && at <= x + w {
                let _ = write!(
                    out,
                    r#"<path d="M{at:.1} {y}v{}" stroke="{}" stroke-width="1.5" fill="none"/>"#,
                    (h - AXIS) * 0.08,
                    color(ColorRole::Error)
                );
                last = at;
            }
        }
        let tick = step_of(span, f64::from(w) / 90.0);
        let mut at = (from / tick).ceil() * tick;
        while at <= to + tick * 1e-6 {
            let cx = place(at);
            let _ = write!(
                out,
                r#"<path d="M{cx:.1} {:.1}v5" stroke="{}" fill="none"/>"#,
                y + h - AXIS,
                color(ColorRole::Muted)
            );
            let (cx, anchor) = match (cx - x < 20.0, x + w - cx < 20.0) {
                (true, _) => (cx.max(x + 3.0), "start"),
                (_, true) => (cx.min(x + w - 3.0), "end"),
                _ => (cx, "middle"),
            };
            let digits = (-tick.log10().floor()).max(0.0) as usize;
            label(out, [cx, y + h - 4.0], anchor, &format!("{at:.digits$} s"));
            at += tick;
        }
    }
}

fn label(out: &mut String, [x, y]: [f32; 2], anchor: &str, text: &str) {
    let _ = write!(
        out,
        r#"<text x="{x:.1}" y="{y:.1}" font-size="12" text-anchor="{anchor}" fill="{}">{text}</text>"#,
        hex(tk::color(ColorRole::Muted))
    );
}

/// The round distance between marks of a line of `span` seconds with at most `most` of them.
fn step_of(span: f64, most: f64) -> f64 {
    let least = span / most.max(1.0);
    let ten = 10f64.powf(least.log10().floor());
    let of = [1.0, 2.0, 5.0, 10.0].into_iter().map(|n| n * ten);
    of.into_iter().find(|s| *s >= least).unwrap_or(ten * 10.0)
}
