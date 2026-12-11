//! Leaxer design tokens: the only place in the codebase with colour values, metrics, radii,
//! type roles, elevation, state recipes, motion durations and the socket palette. Dark theme.
//!
//! Toolkit-free on purpose: values are plain data (sRGB colours, design pixels, durations). The UI
//! crate converts them to GPUI types in one adapter module, so a toolkit switch never touches tokens.
//! 1 design px = 1 logical pixel at zoom 1. `cargo xtask check-tokens` rejects raw literals elsewhere.

mod palette;
mod metrics;

pub use metrics::*;
pub use palette::*;

/// sRGB colour, 0..1 per channel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rgba {
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub a: f32,
}

impl Rgba {
    pub const fn hex(rgb: u32) -> Self {
        Self {
            r: ((rgb >> 16) & 0xff) as f32 / 255.0,
            g: ((rgb >> 8) & 0xff) as f32 / 255.0,
            b: (rgb & 0xff) as f32 / 255.0,
            a: 1.0,
        }
    }
    pub const fn with_alpha(self, a: f32) -> Self {
        Self { a, ..self }
    }
}
