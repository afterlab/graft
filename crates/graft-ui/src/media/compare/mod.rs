//! Compare elements (contract §4.5, §10): image compare (wipe with a draggable divider, side by side,
//! per-channel difference with gain and statistics, onion skin with an opacity control) and video
//! compare (two players on one transport and clock; wipe and side by side) and audio compare (two
//! sounds on one clock: stacked waveforms, an instant A/B toggle at the same position, optional
//! loudness matching). Wipes have no motion (design tokens): the divider is where the pointer is.

mod bar;
pub(crate) mod diff;
mod images;
mod layout;
mod mode;
mod opacity;
mod video;
mod view;
mod viewer;
#[cfg(test)]
mod opacity_tests;

pub use diff::Gain;
pub use mode::{CompareMedia, CompareMode, same_shape};
pub use viewer::CompareView;
