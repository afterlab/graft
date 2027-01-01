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

/// The outline of a sound file in `columns` parts: the loudest sample of each, the loudest of all being 1.
pub fn outline(path: &std::path::Path, columns: usize) -> Result<Vec<f32>, super::MediaError> {
    let pcm = decode::decode_file(path)?;
    let frames = pcm.frames() as f64;
    let peaks = summary::Summary::build(&pcm).peaks(0.0..frames, columns, None);
    let peaks: Vec<f32> = peaks.iter().map(|p| p.max.max(-p.min).max(0.0)).collect();
    let loudest = peaks.iter().copied().fold(f32::EPSILON, f32::max);
    Ok(peaks.into_iter().map(|p| p / loudest).collect())
}
pub use output::{AudioOutput, DeliveryStats, Source};
pub use pcm::Pcm;
pub use summary::Summary;
pub use player::{AudioLayout, AudioPlayer};
pub use view::audio_transport_height;
