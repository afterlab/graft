//! The length of a sound and its waveform (wav, flac, mp3, ogg vorbis).

use std::{fs::File, path::Path};
use symphonia::core::{
    audio::SampleBuffer,
    codecs::{CODEC_TYPE_NULL, DecoderOptions},
    errors::Error,
    formats::{FormatOptions, FormatReader},
    io::MediaSourceStream,
    meta::MetadataOptions,
    probe::Hint,
};

/// Values of a waveform.
pub(crate) const PEAKS: usize = 256;
/// Longer sounds show their first four hours.
const MAX_SECONDS: f64 = 4.0 * 3600.0;

fn open(path: &Path) -> Option<Box<dyn FormatReader>> {
    let file = File::open(path).ok()?;
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let stream = MediaSourceStream::new(Box::new(file), Default::default());
    let probed = symphonia::default::get_probe().format(
        &hint,
        stream,
        &FormatOptions::default(),
        &MetadataOptions::default(),
    );
    probed.ok().map(|p| p.format)
}

/// What the header says.
pub(crate) fn seconds(path: &Path) -> Option<f64> {
    let format = open(path)?;
    let params = &format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)?
        .codec_params;
    let seconds = params.n_frames? as f64 / f64::from(params.sample_rate?);
    seconds.is_finite().then_some(seconds)
}

/// The loudest sample of each of [`PEAKS`] parts, 0 to 255.
pub(crate) fn peaks(path: &Path) -> Option<Vec<u8>> {
    let mut format = open(path)?;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)?;
    let (id, params) = (track.id, track.codec_params.clone());
    let mut decoder = symphonia::default::get_codecs()
        .make(&params, &DecoderOptions::default())
        .ok()?;
    // One value for every 512 frames first: the length is only known at the end.
    const STEP: usize = 512;
    let limit = (MAX_SECONDS * f64::from(params.sample_rate.unwrap_or(48_000))) as usize / STEP;
    let (mut fine, mut top, mut frames) = (Vec::<f32>::new(), 0f32, 0usize);
    let mut buffer: Option<SampleBuffer<f32>> = None;
    while fine.len() < limit {
        let Ok(packet) = format.next_packet() else {
            break;
        };
        if packet.track_id() != id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(Error::DecodeError(_)) => continue,
            Err(_) => break,
        };
        let spec = *decoded.spec();
        let channels = spec.channels.count();
        if channels == 0 {
            continue;
        }
        let need = decoded.capacity() * channels;
        if buffer.as_ref().is_none_or(|b| b.capacity() < need) {
            buffer = Some(SampleBuffer::new(decoded.capacity() as u64, spec));
        }
        let samples = buffer.as_mut()?;
        samples.copy_interleaved_ref(decoded);
        for frame in samples.samples().chunks_exact(channels) {
            top = frame.iter().fold(top, |t, s| t.max(s.abs()));
            frames += 1;
            if frames.is_multiple_of(STEP) {
                fine.push(std::mem::take(&mut top));
            }
        }
    }
    if !frames.is_multiple_of(STEP) {
        fine.push(top);
    }
    if fine.is_empty() {
        return None;
    }
    let part = |i: usize| i * fine.len() / PEAKS;
    let value = |i: usize| {
        let to = part(i + 1).max(part(i) + 1).min(fine.len());
        let loud = fine[part(i)..to].iter().fold(0f32, |t, s| t.max(*s));
        (loud.clamp(0.0, 1.0) * 255.0).round() as u8
    };
    Some((0..PEAKS).map(value).collect())
}
