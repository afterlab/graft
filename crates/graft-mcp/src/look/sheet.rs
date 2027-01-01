//! Several results in one picture: side by side in cells of one size, each under its number.

use super::{pixels::Pixels, sound::Sound};
use crate::picture::{escaped, hex, rasterize};
use graft_tokens::{self as tk, ColorRole};
use image::{RgbImage, imageops};
use std::{collections::HashMap, fmt::Write};

const GAP: u32 = 10;
/// The line of a number.
const LINE: u32 = 24;
/// Smaller pictures are drawn up to this size, in whole steps.
const SMALL: u32 = 768;
const MOST_LARGER: f64 = 8.0;
/// A curve is this much wider than high.
const CURVE: f64 = 3.2;
/// No cell is narrower: its words have to fit.
const NARROW: u32 = 120;

pub(super) enum Face {
    Picture(Pixels),
    /// A sound, and which part of it (0 to 1).
    Curve(Box<Sound>, [f64; 2]),
    /// Something that is not shown.
    Blank,
}

pub(super) struct Tile {
    /// None: it stands alone.
    pub label: Option<String>,
    pub face: Face,
}

pub(super) struct Sheet {
    pub picture: RgbImage,
    /// How large each tile is drawn, by row.
    pub scales: Vec<Vec<Option<f64>>>,
}

/// Width by height in which a tile would be drawn at full size.
fn full(face: &Face, side: u32) -> [f64; 2] {
    match face {
        Face::Picture(p) => p.full.map(f64::from),
        Face::Curve(..) => [f64::from(side), f64::from(side) / CURVE],
        Face::Blank => [f64::from(side) / 2.0; 2],
    }
}

/// Draws `rows`, one for each result: in a row each when one has several tiles (moments of films), else in a grid that
/// gives them the most room.
pub(super) fn draw(rows: Vec<Vec<Tile>>, side: u32) -> Result<Sheet, String> {
    let lines = rows.len() > 1 && rows.iter().any(|r| r.len() > 1);
    let shape: Vec<usize> = rows.iter().map(Vec::len).collect();
    let longest = shape.iter().copied().max().unwrap_or(0);
    let tiles: Vec<(usize, Tile)> = rows
        .into_iter()
        .enumerate()
        .flat_map(|(row, tiles)| tiles.into_iter().map(move |t| (row, t)))
        .collect();
    let n = tiles.len();
    if n == 0 {
        return Err("there is nothing to see".into());
    }
    let line = match tiles.iter().any(|(_, t)| t.label.is_some()) {
        true => LINE,
        false => 0,
    };
    // All are drawn as large as the largest, so that the same part of two sizes can be compared.
    let long = |p: &Pixels| p.full[0].max(p.full[1]);
    let pictures = || {
        tiles.iter().filter_map(|(_, t)| match &t.face {
            Face::Picture(p) => Some(p),
            _ => None,
        })
    };
    let largest = pictures().map(long).max().unwrap_or(0);
    let same = pictures().all(|p| long(p) == largest);
    let scale = |face: &Face, [w, h]: [f64; 2]| {
        let [fw, fh] = full(face, side);
        let fits = (w / fw).min(h / fh);
        match face {
            Face::Picture(p) => {
                let wanted = f64::from(largest.max(SMALL)) / f64::from(long(p));
                let most = fits.min(wanted).min(MOST_LARGER);
                if same && most > 1.0 {
                    most.floor()
                } else {
                    most
                }
            }
            _ => fits.min(1.0),
        }
    };
    let cell = |columns: usize, rows: usize| {
        let of = |n: usize, line: u32| {
            let free = side.saturating_sub(GAP * (n as u32 - 1)) / n as u32;
            f64::from(free.saturating_sub(line).max(1))
        };
        [of(columns, 0), of(rows, line)]
    };
    let columns = match lines {
        true => longest,
        false => {
            let room = |columns: usize| {
                let cell = cell(columns, n.div_ceil(columns));
                let area = |t: &Tile| {
                    let [w, h] = full(&t.face, side);
                    let s = scale(&t.face, cell);
                    w * h * s * s
                };
                tiles.iter().map(|(_, t)| area(t)).sum::<f64>()
            };
            let most = (1..=n).map(room).fold(0.0, f64::max);
            // Of those that give about the same room the one with the fewest empty cells, then the widest.
            let good = (1..=n).filter(|c| room(*c) >= most * 0.98);
            let empty = |c: usize| c * n.div_ceil(c) - n;
            good.min_by_key(|c| (empty(*c), std::cmp::Reverse(*c)))
                .unwrap_or(1)
        }
    };
    let height = if lines {
        shape.len()
    } else {
        n.div_ceil(columns)
    };
    let cell = cell(columns, height);
    let mut column = 0;
    let mut before = 0;
    let placed: Vec<(usize, usize, [u32; 2], f64)> = tiles
        .iter()
        .enumerate()
        .map(|(i, (row, t))| {
            let (c, r) = match lines {
                true => {
                    column = if *row == before && i > 0 {
                        column + 1
                    } else {
                        0
                    };
                    before = *row;
                    (column, *row)
                }
                false => (i % columns, i / columns),
            };
            let s = scale(&t.face, cell);
            let size = full(&t.face, side).map(|v| ((v * s).round() as u32).max(1));
            (c, r, size, s)
        })
        .collect();
    let narrow = if line > 0 { NARROW } else { 1 };
    let wide = placed.iter().map(|p| p.2[0]).max().unwrap_or(1).max(narrow);
    let high = |row: usize| {
        let of_row = placed.iter().filter(|p| p.1 == row);
        of_row.map(|p| p.2[1]).max().unwrap_or(0) + line
    };
    let tops: Vec<u32> = (0..height)
        .scan(0, |y, row| {
            let top = *y;
            *y += high(row) + GAP;
            Some(top)
        })
        .collect();
    let size = [
        columns as u32 * wide + (columns as u32 - 1) * GAP,
        tops.last().map_or(0, |t| t + high(height - 1)),
    ];
    let mut picture = match line == 0 && matches!(tiles[0].1.face, Face::Picture(_)) {
        true => RgbImage::new(size[0], size[1]),
        false => ground(&tiles, &placed, &tops, size, (wide, line))?,
    };
    for ((_, tile), (c, r, size, _)) in tiles.iter().zip(&placed) {
        if let Face::Picture(p) = &tile.face {
            let (x, y) = (*c as u32 * (wide + GAP), tops[*r] + line);
            imageops::replace(&mut picture, &p.drawn(*size), x.into(), y.into());
        }
    }
    let mut scales: Vec<Vec<Option<f64>>> = shape.iter().map(|n| Vec::with_capacity(*n)).collect();
    for ((row, tile), (.., s)) in tiles.iter().zip(&placed) {
        scales[*row].push(matches!(tile.face, Face::Picture(_)).then_some(*s));
    }
    Ok(Sheet { picture, scales })
}

/// Everything but the pictures: the numbers, the curves and the empty fields.
fn ground(
    tiles: &[(usize, Tile)],
    placed: &[(usize, usize, [u32; 2], f64)],
    tops: &[u32],
    size: [u32; 2],
    (wide, line): (u32, u32),
) -> Result<RgbImage, String> {
    let color = |role| hex(tk::color(role));
    let [w, h] = size;
    let mut svg = format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}"><rect width="{w}" height="{h}" fill="{}"/>"#,
        color(ColorRole::Background)
    );
    for ((_, tile), (c, r, [w, h], _)) in tiles.iter().zip(placed) {
        let (x, y) = (*c as u32 * (wide + GAP), tops[*r]);
        if let Some(label) = &tile.label {
            let _ = write!(
                svg,
                r#"<text x="{}" y="{}" font-size="16" font-weight="600" fill="{}">{}</text>"#,
                x + 2,
                y + 17,
                color(ColorRole::Foreground),
                escaped(label)
            );
        }
        let y = y + line;
        match &tile.face {
            Face::Picture(_) => {}
            Face::Curve(sound, range) => {
                sound.draw(&mut svg, [x, y, *w, *h].map(|v| v as f32), *range);
            }
            Face::Blank => {
                let _ = write!(
                    svg,
                    r#"<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{}"/><text x="{}" y="{}" font-size="14" text-anchor="middle" fill="{}">not shown</text>"#,
                    color(ColorRole::SurfaceRaised),
                    x + w / 2,
                    y + h / 2 + 5,
                    color(ColorRole::Muted)
                );
            }
        }
    }
    svg.push_str("</svg>");
    let png = rasterize(&svg, size, HashMap::new())?;
    let ground = image::load_from_memory_with_format(&png, image::ImageFormat::Png);
    Ok(ground.map_err(|e| e.to_string())?.into_rgb8())
}
