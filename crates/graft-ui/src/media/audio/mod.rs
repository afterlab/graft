//! Audio for the UI (contract §10): bounded decode off the UI thread, a peak / RMS summary that
//! re-buckets to any width, the waveform element, play / pause / scrub with a position clock, and the
//! output (default device, or a null sink when `GRAFT_AUDIO_OUT=null`). The output is also the
//! clock the video player follows when a clip has audio.

mod decode;
mod output;
mod pcm;
mod player;
mod summary;
mod view;
mod waveform;

pub use decode::decode_track;
pub use output::{AudioOutput, DeliveryStats};
pub use pcm::Pcm;
pub use player::{AudioLayout, AudioPlayer};
pub use view::audio_transport_height;
