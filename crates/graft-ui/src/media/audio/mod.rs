//! Audio for the UI (contract §10): bounded decode off the UI thread, a peak / RMS summary pyramid
//! that answers any visible range at any width and grows with a streamed preview, loudness
//! (BS.1770) and a spectrogram, the waveform and ruler elements, play / pause / scrub / zoom / region
//! select and loop with a position clock, A/B compare of two sounds on one clock, and the output
//! (default device, or a null sink when `GRAFT_AUDIO_OUT=null`). The output is also the clock the video
//! player follows when a clip has audio.

mod decode;
mod loudness;
mod output;
mod pcm;
mod player;
mod ruler;
mod spectrum;
mod stems;
#[cfg(test)]
mod stream_tests;
mod summary;
mod view;
mod waveform;

pub use decode::{decode_file, decode_track};
pub use output::{AudioOutput, DeliveryStats, Source};
pub use pcm::Pcm;
pub use summary::Summary;
pub use player::{AudioLayout, AudioPlayer};
pub use view::audio_transport_height;
