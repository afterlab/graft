//! Bounded ffprobe metadata (contract §11: dropped and picked media files are untrusted). ffprobe reads
//! at most a fixed probe size and analysis window, its JSON is read up to a byte limit, and every
//! value is range-checked before the player uses it.

use std::{
    io::Read,
    path::{Path, PathBuf},
    process::Stdio,
};

use serde_json::Value;

use super::{MediaError, ffmpeg};

/// Largest accepted frame side (contract §11).
pub const MAX_SIDE: u32 = 16384;
/// Longest accepted duration (seconds): a day.
pub const MAX_DURATION_S: f64 = 86_400.0;
/// Highest accepted frame rate.
pub const MAX_FPS: f64 = 1000.0;
/// ffprobe reads at most this many bytes of the file and analyses at most this much media time (µs).
const PROBE_BYTES: &str = "8000000";
const ANALYZE_US: &str = "8000000";
/// The JSON is read up to this many bytes; a longer answer is refused.
const MAX_JSON_BYTES: u64 = 1 << 20;
/// At most this many streams are kept.
const MAX_STREAMS: usize = 64;

#[derive(Clone, Debug, PartialEq)]
pub struct StreamInfo {
    pub index: u32,
    /// `video`, `audio`, `subtitle`, `data`, …
    pub kind: String,
    pub codec: String,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub sample_rate: u32,
    pub channels: u32,
    pub duration_s: f64,
}

/// What the player needs from a file: the first video stream and the container duration.
#[derive(Clone, Debug, PartialEq)]
pub struct VideoInfo {
    pub path: PathBuf,
    pub container: String,
    pub duration_s: f64,
    pub fps: f64,
    pub width: u32,
    pub height: u32,
    /// Display aspect (width / height) after the sample aspect ratio.
    pub aspect: f64,
    /// Frame count: from the stream when it says, else duration × fps.
    pub frames: u64,
    pub codec: String,
    pub has_audio: bool,
    pub streams: Vec<StreamInfo>,
}

impl VideoInfo {
    /// Time of frame `index` (seconds).
    pub fn frame_time(&self, index: u64) -> f64 {
        index as f64 / self.fps
    }

    /// The frame shown at `t` seconds, clamped to the clip.
    pub fn frame_at(&self, t: f64) -> u64 {
        ((t.max(0.0) * self.fps + 1e-6).floor() as u64).min(self.frames.saturating_sub(1))
    }

    /// Size of a decode that fits `max_width` device pixels, never larger than the source.
    pub fn decode_size(&self, max_width: u32) -> (u32, u32) {
        let width = max_width.clamp(1, self.display_width());
        let height = ((width as f64 / self.aspect).round() as u32).max(1);
        (width, height)
    }

    fn display_width(&self) -> u32 {
        ((self.height as f64 * self.aspect).round() as u32).clamp(1, MAX_SIDE)
    }
}

/// Probe `path` with ffprobe. Runs a child process: call it off the UI thread.
pub fn probe(path: &Path) -> Result<VideoInfo, MediaError> {
    let paths = ffmpeg::ffmpeg()?;
    let mut child = ffmpeg::ffprobe_command(&paths)
        .args(["-probesize", PROBE_BYTES, "-analyzeduration", ANALYZE_US])
        .args([
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            "-i",
        ])
        .arg(ffmpeg::file_arg(path))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| MediaError::Spawn {
            tool: "ffprobe",
            reason: e.to_string(),
        })?;
    let mut json = Vec::new();
    let read = child
        .stdout
        .take()
        .map(|out| out.take(MAX_JSON_BYTES + 1).read_to_end(&mut json));
    if json.len() as u64 > MAX_JSON_BYTES {
        let _ = child.kill();
        let _ = child.wait();
        return Err(MediaError::Unsupported(
            "ffprobe answer is larger than the probe accepts".into(),
        ));
    }
    let mut stderr = String::new();
    if let Some(err) = child.stderr.take() {
        let _ = err.take(MAX_JSON_BYTES).read_to_string(&mut stderr);
    }
    let status = child.wait().map_err(|e| MediaError::Spawn {
        tool: "ffprobe",
        reason: e.to_string(),
    })?;
    if !status.success() || !matches!(read, Some(Ok(_))) {
        return Err(MediaError::Failed {
            tool: "ffprobe",
            stderr,
        });
    }
    let value: Value = serde_json::from_slice(&json).map_err(|e| MediaError::Failed {
        tool: "ffprobe",
        stderr: e.to_string(),
    })?;
    parse(path, &value)
}

fn parse(path: &Path, value: &Value) -> Result<VideoInfo, MediaError> {
    let streams: Vec<StreamInfo> = value["streams"]
        .as_array()
        .into_iter()
        .flatten()
        .take(MAX_STREAMS)
        .map(stream)
        .collect();
    let video_json = value["streams"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|s| s["codec_type"] == "video");
    let (Some(video), Some(video_json)) = (streams.iter().find(|s| s.kind == "video"), video_json)
    else {
        return Err(MediaError::Unsupported(
            "the file has no video stream".into(),
        ));
    };
    if !(1..=MAX_SIDE).contains(&video.width) || !(1..=MAX_SIDE).contains(&video.height) {
        return Err(MediaError::Unsupported(format!(
            "frame size {}×{} is outside 1..{MAX_SIDE}",
            video.width, video.height
        )));
    }
    if !(video.fps > 0.0 && video.fps <= MAX_FPS) {
        return Err(MediaError::Unsupported(
            "the video stream has no usable frame rate".into(),
        ));
    }
    let format = &value["format"];
    let duration_s = [number(&format["duration"]), Some(video.duration_s)]
        .into_iter()
        .flatten()
        .find(|d| *d > 0.0)
        .ok_or_else(|| MediaError::Unsupported("the file has no duration".into()))?;
    if duration_s > MAX_DURATION_S {
        return Err(MediaError::Unsupported(
            "the clip is longer than the player accepts".into(),
        ));
    }
    let sar = ratio(&video_json["sample_aspect_ratio"])
        .filter(|r| *r > 0.0 && r.is_finite())
        .unwrap_or(1.0);
    let aspect = (video.width as f64 * sar / video.height as f64)
        .clamp(1.0 / MAX_SIDE as f64, MAX_SIDE as f64);
    let counted = number(&video_json["nb_frames"])
        .filter(|n| *n >= 1.0)
        .map(|n| n as u64);
    let frames = counted.unwrap_or_else(|| (duration_s * video.fps).round().max(1.0) as u64);
    Ok(VideoInfo {
        path: path.to_path_buf(),
        container: format["format_name"]
            .as_str()
            .unwrap_or_default()
            .to_owned(),
        duration_s,
        fps: video.fps,
        width: video.width,
        height: video.height,
        aspect,
        frames,
        codec: video.codec.clone(),
        has_audio: streams.iter().any(|s| s.kind == "audio"),
        streams,
    })
}

fn stream(s: &Value) -> StreamInfo {
    let uint = |v: &Value| {
        number(v)
            .filter(|n| *n >= 0.0 && *n <= u32::MAX as f64)
            .map_or(0, |n| n as u32)
    };
    let fps = [ratio(&s["avg_frame_rate"]), ratio(&s["r_frame_rate"])]
        .into_iter()
        .flatten()
        .find(|f| f.is_finite() && *f > 0.0 && *f <= MAX_FPS)
        .unwrap_or(0.0);
    StreamInfo {
        index: uint(&s["index"]),
        kind: s["codec_type"].as_str().unwrap_or_default().to_owned(),
        codec: s["codec_name"].as_str().unwrap_or_default().to_owned(),
        width: uint(&s["width"]),
        height: uint(&s["height"]),
        fps,
        sample_rate: uint(&s["sample_rate"]),
        channels: uint(&s["channels"]),
        duration_s: number(&s["duration"])
            .filter(|d| d.is_finite() && *d >= 0.0)
            .unwrap_or(0.0),
    }
}

/// A JSON number or a number in a string (ffprobe writes most values as strings).
fn number(v: &Value) -> Option<f64> {
    v.as_f64()
        .or_else(|| v.as_str()?.trim().parse().ok())
        .filter(|n: &f64| n.is_finite())
}

/// `"30000/1001"` or `"16:9"` as a number; `None` for `0/0` and malformed text.
fn ratio(v: &Value) -> Option<f64> {
    let text = v.as_str()?;
    let (n, d) = text.split_once('/').or_else(|| text.split_once(':'))?;
    let (n, d): (f64, f64) = (n.trim().parse().ok()?, d.trim().parse().ok()?);
    (d != 0.0).then(|| n / d).filter(|r| r.is_finite())
}
