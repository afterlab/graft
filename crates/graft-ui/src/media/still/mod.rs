//! Viewers for still media (contract §5.3, §10): pictures (images, masks, latent previews), text,
//! JSON trees, value summaries and lists of them, each at three levels of detail.

pub(crate) mod image;
mod item;
mod json;
mod size;
mod text;
mod value;
mod view;
mod viewer;

pub use item::StillLayout;
pub use json::JsonTree;
pub use text::TextData;
pub use value::ValueData;
pub use viewer::{MAX_LIST, StillViewer};
