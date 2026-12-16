//! The video player (contract §10): ffmpeg decodes at display size into a bounded frame ring, a
//! playback clock picks the frame to show, at most four decoders run at once (others show posters),
//! and players pause when hidden.

pub mod budget;
pub mod decoder;
mod frames;
mod model;
mod player;
mod poster;
mod view;

#[cfg(feature = "dev")]
pub use frames::live_images;
pub use model::{PlayerLayout, PlayerState, VideoSource};
pub use player::{PictureOverlay, VideoPlayer};
pub use view::transport_height;
