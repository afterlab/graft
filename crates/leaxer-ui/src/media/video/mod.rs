//! The video player (contract §10): ffmpeg decodes at display size into a bounded frame ring, a
//! playback clock picks the frame to show, at most four decoders run at once (others show posters),
//! and players pause when hidden.

pub mod budget;
pub mod clock;
pub mod decoder;
mod frames;
mod model;
mod player;
mod poster;
mod view;

pub use clock::PlaybackClock;
pub use frames::live_images;
pub use model::{PlayerLayout, PlayerState, PresentStats, VideoSource};
pub use player::VideoPlayer;
pub use view::transport_height;
