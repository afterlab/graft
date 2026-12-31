//! Audio decode off the UI thread (contract §10, §11): symphonia (pure Rust: wav, flac, mp3, ogg
//! vorbis) for audio files, and a bounded ffmpeg child for the audio track of a video. Both stop at
//! [`MAX_DECODE_S`]; a file beyond the built-in decoders is refused with a message that names the
//! fix (preview nodes transcode to FLAC).

use std::{
    fs::File,
    io::{ErrorKind, Read},
    path::Path,
    process::Stdio,
};

use symphonia::core::{
    audio::SampleBuffer,
    codecs::{CODEC_TYPE_NULL, DecoderOptions},
    errors::Error as SymphoniaError,
    formats::FormatOptions,
    io::MediaSourceStream,
    meta::MetadataOptions,
    probe::Hint,
};

use super::pcm::{MAX_DECODE_S, Pcm};
use crate::media::{MediaError, ffmpeg};

/// The sample rate the video's audio track is resampled to.
const TRACK_RATE: u32 = 48_000;

fn unsupported(what: &str) -> MediaError {
    MediaError::Unsupported(format!(
        "{what} cannot be decoded by the built-in player (wav, flac, mp3 and ogg vorbis can); a preview node transcodes it to FLAC"
    ))
}

fn failed(e: impl std::fmt::Display) -> MediaError {
    MediaError::Unsupported(format!("the audio file could not be decoded: {e}"))
}

/// Decode the first audio track of `path` (a wav, flac, mp3 or ogg vorbis file).
pub fn decode_file(path: &Path) -> Result<Pcm, MediaError> {
    let file = File::open(path).map_err(failed)?;
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
    let label = if ext.is_empty() {
        "this audio format".to_owned()
    } else {
        format!(".{} audio", ext.to_ascii_lowercase())
    };
    let mut hint = Hint::new();
    hint.with_extension(ext);
    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            MediaSourceStream::new(Box::new(file), Default::default()),
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|_| unsupported(&label))?;
    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .ok_or_else(|| unsupported(&label))?;
    let (id, params) = (track.id, track.codec_params.clone());
    let mut decoder = symphonia::default::get_codecs()
        .make(&params, &DecoderOptions::default())
        .map_err(|_| unsupported(&label))?;
    let rate = params.sample_rate.filter(|r| (1..=384_000).contains(r));
    let mut form: Option<(u32, u16)> = None;
    let (mut samples, mut truncated) = (Vec::<i16>::new(), false);
    let mut buffer: Option<SampleBuffer<i16>> = None;
    loop {
        let packet = match format.next_packet() {
            Ok(packet) => packet,
            Err(SymphoniaError::IoError(e)) if e.kind() == ErrorKind::UnexpectedEof => break,
            Err(SymphoniaError::ResetRequired) => break,
            Err(e) => return Err(failed(e)),
        };
        if packet.track_id() != id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(decoded) => decoded,
            Err(SymphoniaError::DecodeError(_)) => continue, // one bad packet: skip it
            Err(e) => return Err(failed(e)),
        };
        let spec = *decoded.spec();
        let source_channels = spec.channels.count();
        if source_channels == 0 {
            continue;
        }
        let (rate, channels) =
            *form.get_or_insert((rate.unwrap_or(spec.rate), source_channels.min(2) as u16));
        let sb = buffer.get_or_insert_with(|| SampleBuffer::new(decoded.capacity() as u64, spec));
        sb.copy_interleaved_ref(decoded);
        let keep = usize::from(channels);
        if source_channels == keep {
            samples.extend_from_slice(sb.samples());
        } else {
            // More than two channels: keep the first two (front left and right).
            for frame in sb.samples().chunks_exact(source_channels) {
                samples.extend_from_slice(&frame[..keep]);
            }
        }
        let limit = (MAX_DECODE_S * f64::from(rate)) as usize * keep;
        if samples.len() >= limit {
            samples.truncate(limit);
            truncated = true;
            break;
        }
    }
    form.map(|(rate, channels)| Pcm {
        rate,
        channels,
        samples: samples.into(),
        truncated,
    })
    .filter(|p| p.frames() > 0)
        .ok_or_else(|| failed("it holds no audio samples"))
}

/// The first audio stream of a video as 48 kHz stereo: ffmpeg writes raw samples to a pipe that is
/// read up to the decode bound.
pub fn decode_track(path: &Path) -> Result<Pcm, MediaError> {
    let paths = ffmpeg::ffmpeg()?;
    let mut cmd = ffmpeg::ffmpeg_command(&paths);
    cmd.arg("-i").arg(ffmpeg::file_arg(path));
    cmd.args(["-map", "0:a:0", "-vn", "-sn", "-dn", "-t"])
        .arg(MAX_DECODE_S.to_string());
    cmd.args(["-ac", "2", "-ar"]).arg(TRACK_RATE.to_string());
    cmd.args(["-f", "s16le", "pipe:1"]);
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| MediaError::Spawn {
            tool: "ffmpeg",
            reason: e.to_string(),
        })?;
    let limit = (MAX_DECODE_S * f64::from(TRACK_RATE)) as u64 * 4;
    let mut bytes = Vec::new();
    let read = child
        .stdout
        .take()
        .map(|out| out.take(limit).read_to_end(&mut bytes));
    let _ = child.kill();
    let _ = child.wait();
    if let Some(Err(e)) = read {
        return Err(failed(e));
    }
    let samples: Vec<i16> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|f| {
            [
                i16::from_le_bytes([f[0], f[1]]),
                i16::from_le_bytes([f[2], f[3]]),
            ]
        })
        .collect();
    Ok(Pcm {
        rate: TRACK_RATE,
        channels: 2,
        truncated: bytes.len() as u64 >= limit,
        samples: samples.into(),
    })
    .and_then(|p| {
        if p.frames() > 0 {
            Ok(p)
        } else {
            Err(failed("the video has no decodable audio stream"))
        }
    })
}
