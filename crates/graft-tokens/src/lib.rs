//! Graft design tokens: the only place in the codebase with colour values, metrics, radii,
//! type roles, elevation, state recipes, motion durations and the socket palette. Dark theme.
//!
//! Toolkit-free on purpose: values are plain data (sRGB colours, design pixels, durations). The UI
//! crate converts them to GPUI types in one adapter module, so a toolkit switch never touches tokens.
//! 1 design px = 1 logical pixel at zoom 1. `cargo xtask check-tokens` rejects raw literals elsewhere.

pub mod activity;
pub mod canvas;
pub mod chat;
pub mod fonts;
mod metrics;
mod palette;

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
    /// Linear blend in sRGB towards `other` by `t` (0 = self, 1 = other); alpha is kept.
    pub fn mix(self, other: Self, t: f32) -> Self {
        let lerp = |a: f32, b: f32| a + (b - a) * t;
        Self {
            r: lerp(self.r, other.r),
            g: lerp(self.g, other.g),
            b: lerp(self.b, other.b),
            a: self.a,
        }
    }
}
