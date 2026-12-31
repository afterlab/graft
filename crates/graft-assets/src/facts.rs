//! What a file is, by its content and never by its ending.

use crate::{mp4, sound};
use graft_types::{FileKind, MAX_TEXT_BYTES};
use imagesize::ImageType;
use std::{
    fs::File,
    io::{self, Read, Seek, SeekFrom},
    path::Path,
};

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Facts {
    pub kind: FileKind,
    pub mime: &'static str,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub seconds: Option<f64>,
    pub has_sound: Option<bool>,
}

impl Facts {
    fn of(kind: FileKind, mime: &'static str) -> Self {
        Self {
            kind,
            mime,
            width: None,
            height: None,
            seconds: None,
            has_sound: None,
        }
    }
}

pub(crate) fn read(path: &Path) -> io::Result<Facts> {
    let mut f = File::open(path)?;
    let mut head = Vec::new();
    (&mut f).take(4096).read_to_end(&mut head)?;
    let film = head.get(4..8) == Some(b"ftyp") && !is_still(&head);
    if let Some(mime) = picture(&head).filter(|_| !film) {
        let mut facts = Facts::of(FileKind::Picture, mime);
        if let Ok(size) = imagesize::size(path) {
            facts.width = u32::try_from(size.width).ok();
            facts.height = u32::try_from(size.height).ok();
        }
        return Ok(facts);
    }
    if film {
        return Ok(movie(&mut f, &head));
    }
    if let Some((kind, mime)) = other_media(&mut f, &head)? {
        let mut facts = Facts::of(kind, mime);
        if kind == FileKind::Sound {
            facts.seconds = sound::seconds(path);
        }
        return Ok(facts);
    }
    Ok(match text(&mut f)? {
        Some(t) if is_svg(&t) => Facts::of(FileKind::Other, "image/svg+xml"),
        Some(_) => Facts::of(FileKind::Text, "text/plain"),
        None => Facts::of(FileKind::Other, "application/octet-stream"),
    })
}

/// Whether a video has a sound track; `None` when the file does not say it by itself.
pub fn has_sound(video: &Path) -> Option<bool> {
    read(video).ok()?.has_sound
}

/// AVIF and HEIC share their container with MP4: the brand says which it is.
fn is_still(head: &[u8]) -> bool {
    matches!(
        head.get(8..12),
        Some(
            b"avif"
                | b"avis"
                | b"heic"
                | b"heix"
                | b"hevc"
                | b"hevx"
                | b"heim"
                | b"heis"
                | b"mif1"
                | b"msf1"
        )
    )
}

fn picture(head: &[u8]) -> Option<&'static str> {
    Some(match imagesize::image_type(head).ok()? {
        ImageType::Png => "image/png",
        ImageType::Jpeg => "image/jpeg",
        ImageType::Webp => "image/webp",
        ImageType::Gif => "image/gif",
        ImageType::Bmp => "image/bmp",
        ImageType::Tiff => "image/tiff",
        ImageType::Jxl => "image/jxl",
        ImageType::Heif(imagesize::Compression::Av1) => "image/avif",
        ImageType::Heif(_) => "image/heic",
        ImageType::Exr => "image/x-exr",
        _ => return None,
    })
}

fn movie(f: &mut File, head: &[u8]) -> Facts {
    let info = mp4::read(f).ok().flatten();
    let brand = head.get(8..12).unwrap_or_default();
    let sound = match &info {
        Some(m) => m.sound && !m.video,
        None => matches!(brand, b"M4A " | b"M4B "),
    };
    let (kind, mime) = match (sound, brand) {
        (true, _) => (FileKind::Sound, "audio/mp4"),
        (_, b"qt  ") => (FileKind::Video, "video/quicktime"),
        _ => (FileKind::Video, "video/mp4"),
    };
    let mut facts = Facts::of(kind, mime);
    if let Some(m) = info {
        (facts.width, facts.height, facts.seconds) = (m.width, m.height, m.seconds);
        facts.has_sound = (kind == FileKind::Video).then_some(m.sound);
    }
    facts
}

fn other_media(f: &mut File, head: &[u8]) -> io::Result<Option<(FileKind, &'static str)>> {
    let has = |what: &[u8]| head.windows(what.len()).any(|w| w == what);
    let riff = head.starts_with(b"RIFF").then(|| head.get(8..12)).flatten();
    Ok(Some(match head {
        _ if riff == Some(b"WAVE") => (FileKind::Sound, "audio/wav"),
        _ if riff == Some(b"AVI ") => (FileKind::Video, "video/x-msvideo"),
        [b'f', b'L', b'a', b'C', ..] => (FileKind::Sound, "audio/flac"),
        [b'O', b'g', b'g', b'S', ..] if has(b"\x80theora") => (FileKind::Video, "video/ogg"),
        [b'O', b'g', b'g', b'S', ..] => (FileKind::Sound, "audio/ogg"),
        [b'I', b'D', b'3', ..] => (FileKind::Sound, "audio/mpeg"),
        // The frame header of MPEG layer III, and the one of AAC.
        [0xFF, b, ..] if b & 0xE6 == 0xE2 => (FileKind::Sound, "audio/mpeg"),
        [0xFF, b, ..] if b & 0xF6 == 0xF0 => (FileKind::Sound, "audio/aac"),
        [0x1A, 0x45, 0xDF, 0xA3, ..] => {
            // The names of the codecs stand before the media itself.
            let mut start = Vec::new();
            f.seek(SeekFrom::Start(0))?;
            f.take(1 << 20).read_to_end(&mut start)?;
            let names = |c: &[u8]| start.windows(c.len()).any(|w| w == c);
            if !names(b"V_") && names(b"A_") {
                (FileKind::Sound, "audio/webm")
            } else if names(b"webm") {
                (FileKind::Video, "video/webm")
            } else {
                (FileKind::Video, "video/x-matroska")
            }
        }
        _ => return Ok(None),
    }))
}

/// The whole file, when it is a text of at most 1 MB.
fn text(f: &mut File) -> io::Result<Option<String>> {
    if f.metadata()?.len() > MAX_TEXT_BYTES {
        return Ok(None);
    }
    let mut bytes = Vec::new();
    f.seek(SeekFrom::Start(0))?;
    f.take(MAX_TEXT_BYTES + 1).read_to_end(&mut bytes)?;
    Ok(String::from_utf8(bytes)
        .ok()
        .filter(|t| !t.contains('\0') && t.len() as u64 <= MAX_TEXT_BYTES))
}

fn is_svg(text: &str) -> bool {
    let start = text.trim_start_matches('\u{feff}').trim_start();
    let head: String = start.chars().take(2000).collect();
    start.starts_with("<svg") || (start.starts_with("<?xml") && head.contains("<svg"))
}
