//! Small pictures: of a picture, a still of a video, the waveform of a sound, the first lines of a text. They lie in the
//! cache and can be made again at any time.

use crate::{
    Library, Result, disk,
    ops::is_sha,
    sound,
    store::{files_of, lock},
};
use graft_types::{
    AssetError, AssetFile, AssetId, AssetThumb, FileKind, FileState, Sha256, fs_util::write_atomic,
    process::hide_console,
};
use image::{DynamicImage, ImageDecoder, ImageReader, Limits, codecs::jpeg::JpegEncoder};
use std::{
    ffi::OsString,
    io::{self, Cursor, Read},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::{Duration, Instant},
};

/// The longer side of a small picture: what an agent gets to see, and enough for a card at 200 %.
const SIDE: u32 = 512;
const TEXT_LINES: usize = 12;
const TEXT_CHARS: usize = 600;
const PATIENCE: Duration = Duration::from_secs(20);

impl Library {
    pub(crate) fn thumb(&self, id: &AssetId, sha: &Sha256) -> Result<AssetThumb> {
        let entry = self.entry(id)?;
        let Some(file) = files_of(&entry.asset).find(|f| f.sha256 == *sha) else {
            return Err(AssetError::Refused {
                message: "The asset has no such file.".into(),
            });
        };
        let dir = lock(&self.options).thumbs.clone();
        let of = |ext: &str| dir.join(format!("{sha}.{ext}"));
        if let Some(made) = made_before(&of) {
            return Ok(made);
        }
        // One at a time: a tab that opens on hundreds of pictures must not fill the memory.
        let mut failed = lock(&self.no_thumb);
        if failed.contains(sha) {
            return Ok(AssetThumb::None);
        }
        let FileState::Ready { path } = self.file_state(file) else {
            return Ok(AssetThumb::None);
        };
        let made = self.make_thumb(&path, file, &of);
        if made.is_none() {
            failed.insert(sha.clone());
        }
        Ok(made.unwrap_or(AssetThumb::None))
    }

    /// The small picture of the file at `path` in the cache as `stem`: the one that is there, else a new one.
    pub(crate) fn small_picture(
        &self,
        path: &Path,
        file: &AssetFile,
        stem: &str,
    ) -> Option<AssetThumb> {
        let dir = lock(&self.options).thumbs.clone();
        let of = |ext: &str| dir.join(format!("{stem}.{ext}"));
        made_before(&of).or_else(|| self.make_thumb(path, file, &of))
    }

    fn make_thumb(
        &self,
        path: &Path,
        file: &AssetFile,
        of: &dyn Fn(&str) -> PathBuf,
    ) -> Option<AssetThumb> {
        match file.kind {
            FileKind::Text => text(path),
            FileKind::Sound => sound::peaks(path).map(|peaks| {
                if let Err(e) = write_atomic(&of("peaks"), &peaks) {
                    tracing::warn!("small pictures of assets: {e}");
                }
                AssetThumb::Waveform { peaks }
            }),
            FileKind::Picture => small(path)
                .or_else(|| self.still(path, file).and_then(|b| small_of(&b)))
                .map(|(ext, bytes)| save(of(ext), &bytes, path)),
            FileKind::Video => self
                .still(path, file)
                .and_then(|b| small_of(&b))
                .map(|(ext, bytes)| save(of(ext), &bytes, path)),
            FileKind::Other => None,
        }
    }

    /// One frame of a video as a PNG, by ffmpeg.
    fn still(&self, path: &Path, file: &AssetFile) -> Option<Vec<u8>> {
        let ffmpeg = lock(&self.options).ffmpeg.clone()?;
        // The first frame is often black.
        let at = file.seconds.map_or(0.0, |s| (s / 10.0).min(1.0));
        let mut cmd = Command::new(ffmpeg);
        cmd.args(["-v", "error", "-nostdin", "-protocol_whitelist", "file"])
            .args(["-ss", &format!("{at:.3}")])
            .arg("-i")
            .arg(plain_file(path))
            .args(["-frames:v", "1", "-an", "-sn", "-dn"])
            .args(["-vf", "scale=w='min(1024,iw)':h=-2"])
            .args(["-f", "image2pipe", "-c:v", "png", "-"]);
        run(cmd, 64 << 20)
    }

    /// Fills in what the file itself did not say, when ffprobe is there.
    pub(crate) fn ask_ffprobe(&self, file: &mut AssetFile) {
        let media = matches!(file.kind, FileKind::Video | FileKind::Sound);
        let known = file.seconds.is_some()
            && (file.kind == FileKind::Sound || (file.width.is_some() && file.has_sound.is_some()));
        let Some(ffprobe) = lock(&self.options)
            .ffprobe
            .clone()
            .filter(|_| media && !known)
        else {
            return;
        };
        let path = self.layout.path_of(file);
        let mut cmd = Command::new(ffprobe);
        cmd.args(["-v", "error", "-protocol_whitelist", "file"])
            .args([
                "-show_entries",
                "format=duration:stream=codec_type,width,height",
            ])
            .args(["-of", "json"])
            .arg(plain_file(&path));
        let Some(json) =
            run(cmd, 1 << 20).and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        else {
            return;
        };
        let seconds = json["format"]["duration"]
            .as_str()
            .and_then(|s| s.parse::<f64>().ok());
        file.seconds = file
            .seconds
            .or(seconds.filter(|s| s.is_finite() && *s > 0.0));
        let streams = json["streams"].as_array().cloned().unwrap_or_default();
        let of = |kind: &str| streams.iter().find(|s| s["codec_type"] == kind);
        if file.kind == FileKind::Video {
            if let Some(v) = of("video") {
                let number = |k: &str| v[k].as_u64().and_then(|n| u32::try_from(n).ok());
                file.width = file.width.or(number("width"));
                file.height = file.height.or(number("height"));
            }
            file.has_sound = file.has_sound.or(Some(of("audio").is_some()));
        }
    }

    /// Removes small pictures of files the library does not have any more.
    pub(crate) fn tidy_thumbs(&self) {
        let dir = lock(&self.options).thumbs.clone();
        let Ok(d) = self.derived() else { return };
        // An asset that cannot be read may still have its own.
        if !d.damaged.is_empty() {
            return;
        }
        let named: std::collections::HashSet<&str> = d
            .entries
            .iter()
            .flat_map(|e| files_of(&e.asset))
            .map(|f| f.sha256.as_str())
            .collect();
        for name in disk::names(&dir).unwrap_or_default() {
            let ours = name
                .split_once('.')
                .filter(|(sha, ext)| is_sha(sha) && matches!(*ext, "jpg" | "png" | "peaks"));
            if ours.is_some_and(|(sha, _)| !named.contains(sha)) {
                let _ = std::fs::remove_file(dir.join(&name));
            }
        }
    }

    /// The facts of a file that stays where it is (a card's picture before its import).
    pub(crate) fn describe(&self, path: &Path) -> Result<AssetFile> {
        self.link(path).map(|f| AssetFile { link: None, ..f })
    }
}

/// The small picture that lies in the cache already.
fn made_before(of: &dyn Fn(&str) -> PathBuf) -> Option<AssetThumb> {
    let picture = [of("jpg"), of("png")].into_iter().find(|p| p.is_file());
    let peaks = || {
        let peaks = std::fs::read(of("peaks")).ok()?;
        (peaks.len() == sound::PEAKS).then_some(AssetThumb::Waveform { peaks })
    };
    match picture {
        Some(path) => Some(AssetThumb::Picture { path }),
        None => peaks(),
    }
}

/// ffmpeg reads `file:` as a path whatever the name looks like (`-x`, `concat:`).
fn plain_file(path: &Path) -> OsString {
    let mut arg = OsString::from("file:");
    arg.push(path);
    arg
}

/// What a helper program writes, when it ends well, in time and with at most `most` bytes.
fn run(mut cmd: Command, most: u64) -> Option<Vec<u8>> {
    hide_console(&mut cmd);
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let out = child.stdout.take()?;
    let reader = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        out.take(most + 1).read_to_end(&mut bytes).map(|_| bytes)
    });
    let start = Instant::now();
    let ended = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status.success(),
            Ok(None) if start.elapsed() < PATIENCE => std::thread::sleep(Duration::from_millis(5)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                break false;
            }
        }
    };
    let bytes = reader.join().ok()?.ok()?;
    (ended && !bytes.is_empty() && bytes.len() as u64 <= most).then_some(bytes)
}

fn save(to: PathBuf, bytes: &[u8], original: &Path) -> AssetThumb {
    match write_atomic(&to, bytes) {
        Ok(()) => AssetThumb::Picture { path: to },
        // A full disk: the picture itself is better than none.
        Err(e) => {
            tracing::warn!("small pictures of assets: {e}");
            AssetThumb::Picture {
                path: original.to_owned(),
            }
        }
    }
}

fn small(path: &Path) -> Option<(&'static str, Vec<u8>)> {
    let reader = ImageReader::open(path).ok()?;
    shrink(reader.with_guessed_format().ok()?)
}

fn small_of(bytes: &[u8]) -> Option<(&'static str, Vec<u8>)> {
    shrink(
        ImageReader::new(Cursor::new(bytes))
            .with_guessed_format()
            .ok()?,
    )
}

fn shrink<R: io::BufRead + io::Seek>(
    mut reader: ImageReader<R>,
) -> Option<(&'static str, Vec<u8>)> {
    // A small file can say it is a picture of a million by a million.
    let mut limits = Limits::default();
    limits.max_image_width = Some(40_000);
    limits.max_image_height = Some(40_000);
    limits.max_alloc = Some(1 << 30);
    reader.limits(limits);
    let mut decoder = reader.into_decoder().ok()?;
    let turned = decoder.orientation().ok();
    let picture = DynamicImage::from_decoder(decoder).ok()?;
    let mut picture = if picture.width().max(picture.height()) > SIDE {
        picture.thumbnail(SIDE, SIDE)
    } else {
        picture
    };
    if let Some(o) = turned {
        picture.apply_orientation(o);
    }
    let mut out = Vec::new();
    if picture.color().has_alpha() && picture.to_rgba8().pixels().any(|p| p.0[3] < 255) {
        let mut to = Cursor::new(&mut out);
        picture
            .to_rgba8()
            .write_to(&mut to, image::ImageFormat::Png)
            .ok()?;
        return Some(("png", out));
    }
    picture
        .to_rgb8()
        .write_with_encoder(JpegEncoder::new_with_quality(&mut out, 88))
        .ok()?;
    Some(("jpg", out))
}

fn text(path: &Path) -> Option<AssetThumb> {
    let mut start = Vec::new();
    std::fs::File::open(path)
        .ok()?
        .take(16_384)
        .read_to_end(&mut start)
        .ok()?;
    let start = String::from_utf8_lossy(&start);
    let lines: Vec<&str> = start
        .trim_start_matches('\u{feff}')
        .lines()
        .take(TEXT_LINES)
        .collect();
    let text = lines.join("\n").chars().take(TEXT_CHARS).collect();
    Some(AssetThumb::Text { text })
}
