//! Audio for the UI (contract §10): bounded decode off the UI thread, a peak / RMS summary that
//! re-buckets to any width, the waveform element, play / pause / scrub with a position clock, and the
//! output (default device, or a null sink when `LEAXER_AUDIO_OUT=null`). The output is also the
//! clock the video player follows when a clip has audio.

mod decode;
mod output;
mod pcm;
mod player;
mod summary;
mod view;
mod waveform;

pub use decode::{decode_file, decode_track};
pub use output::{AudioOutput, DeliveryStats, ENV_OUT};
pub use pcm::{MAX_DECODE_S, Pcm};
pub use player::{AudioLayout, AudioPlayer, AudioState};
pub use summary::{BASE_COLUMNS, Peak, Summary};
pub use view::audio_transport_height;
pub use waveform::waveform;
