//! What a file is, and its small picture.

use super::*;
use crate::{facts, sound};
use graft_types::{AssetThumb, FileKind};
use image::{ExtendedColorType, ImageEncoder, codecs::png::PngEncoder};
use std::process::Command;

pub(crate) fn png(w: u32, h: u32, color: impl Fn(u32) -> [u8; 4]) -> Vec<u8> {
    let pixels: Vec<u8> = (0..w * h).flat_map(color).collect();
    let mut out = Vec::new();
    PngEncoder::new(&mut out)
        .write_image(&pixels, w, h, ExtendedColorType::Rgba8)
        .unwrap();
    out
}

fn wav(seconds: u32, sample: impl Fn(u32) -> i16) -> Vec<u8> {
    let rate = 8000u32;
    let data: Vec<u8> = (0..seconds * rate)
        .flat_map(|i| sample(i).to_le_bytes())
        .collect();
    let mut out = b"RIFF".to_vec();
    out.extend((36 + data.len() as u32).to_le_bytes());
    out.extend(b"WAVEfmt \x10\0\0\0\x01\0\x01\0");
    out.extend(rate.to_le_bytes());
    out.extend((rate * 2).to_le_bytes());
    out.extend(b"\x02\0\x10\0data");
    out.extend((data.len() as u32).to_le_bytes());
    out.extend(data);
    out
}

fn boxed(name: &[u8], body: &[u8]) -> Vec<u8> {
    let mut out = (body.len() as u32 + 8).to_be_bytes().to_vec();
    out.extend(name);
    out.extend(body);
    out
}

fn mp4(handlers: &[&[u8]]) -> Vec<u8> {
    let mut mvhd = vec![0u8; 100];
    mvhd[12..16].copy_from_slice(&1000u32.to_be_bytes());
    mvhd[16..20].copy_from_slice(&2500u32.to_be_bytes());
    let mut moov = boxed(b"mvhd", &mvhd);
    for h in handlers {
        let mut tkhd = vec![0u8; 84];
        tkhd[76..80].copy_from_slice(&(640u32 << 16).to_be_bytes());
        tkhd[80..84].copy_from_slice(&(384u32 << 16).to_be_bytes());
        let mut hdlr = vec![0u8; 24];
        hdlr[8..12].copy_from_slice(h);
        let mut trak = boxed(b"tkhd", &tkhd);
        trak.extend(boxed(b"mdia", &boxed(b"hdlr", &hdlr)));
        moov.extend(boxed(b"trak", &trak));
    }
    let mut out = boxed(b"ftyp", b"isom\0\0\0\0mp42");
    out.extend(boxed(b"mdat", &[0; 500]));
    out.extend(boxed(b"moov", &moov));
    out
}

#[test]
fn a_file_is_what_its_content_is() {
    let h = Home::new("facts");
    let cases: Vec<(&str, Vec<u8>, FileKind, &str)> = vec![
        (
            "a.txt",
            png(3, 2, |_| [1, 2, 3, 255]),
            FileKind::Picture,
            "image/png",
        ),
        (
            "b.png",
            b"just words".to_vec(),
            FileKind::Text,
            "text/plain",
        ),
        ("c.png", "Zoë と 美咲".into(), FileKind::Text, "text/plain"),
        ("d.txt", wav(2, |_| 0), FileKind::Sound, "audio/wav"),
        (
            "e.txt",
            mp4(&[b"vide", b"soun"]),
            FileKind::Video,
            "video/mp4",
        ),
        ("f.mp4", mp4(&[b"soun"]), FileKind::Sound, "audio/mp4"),
        (
            "g.bin",
            vec![0, 1, 2, 3],
            FileKind::Other,
            "application/octet-stream",
        ),
        (
            "h.txt",
            vec![b'a'; 1_000_001],
            FileKind::Other,
            "application/octet-stream",
        ),
        ("i.txt", vec![b'a'; 1_000_000], FileKind::Text, "text/plain"),
        (
            "j.txt",
            b"P3 is a word here".to_vec(),
            FileKind::Text,
            "text/plain",
        ),
        (
            "k.svg",
            b"<svg xmlns='x'/>".to_vec(),
            FileKind::Other,
            "image/svg+xml",
        ),
        (
            "l.txt",
            b"\xff\xfeu\0t\0f\0".to_vec(),
            FileKind::Other,
            "application/octet-stream",
        ),
        (
            "m.mp3",
            b"\xff\xfb\x90\0rest".to_vec(),
            FileKind::Sound,
            "audio/mpeg",
        ),
        ("n.txt", vec![], FileKind::Text, "text/plain"),
    ];
    for (name, bytes, kind, mime) in cases {
        let f = facts::read(&h.file(name, bytes)).unwrap();
        assert_eq!((f.kind, f.mime), (kind, mime), "{name}");
    }
    let still = [&b"\0\0\0\x18ftypavif\0\0\0\0mif1miaf"[..], &[0; 40]].concat();
    let f = facts::read(&h.file("o.mp4", still)).unwrap();
    assert_eq!((f.kind, f.mime), (FileKind::Picture, "image/avif"));
    let f = facts::read(&h.0.join("a.txt")).unwrap();
    assert_eq!((f.width, f.height), (Some(3), Some(2)));
    let f = facts::read(&h.0.join("e.txt")).unwrap();
    assert_eq!((f.width, f.height), (Some(640), Some(384)));
    assert_eq!((f.seconds, f.has_sound), (Some(2.5), Some(true)));
    assert_eq!(facts::read(&h.0.join("d.txt")).unwrap().seconds, Some(2.0));
    // Cut anywhere, a film is still only read.
    let whole = mp4(&[b"vide", b"soun"]);
    for cut in 0..whole.len() {
        facts::read(&h.file("cut.mp4", &whole[..cut])).unwrap();
    }
}

fn thumb(lib: &Library, a: &Asset) -> AssetThumb {
    lib.thumb(&a.id, &a.versions[0].files[0].sha256).unwrap()
}

#[test]
fn every_kind_has_its_small_picture() {
    let h = Home::new("thumbs");
    let lib = h.open();
    let add = |name: &str, bytes: Vec<u8>| {
        let file = FileInput::path(h.file(&format!("{name}.bin"), bytes));
        lib.add(new(name, vec![file])).unwrap().asset
    };
    let photo = add("photo", png(1200, 300, |i| [(i % 251) as u8, 9, 9, 255]));
    let AssetThumb::Picture { path } = thumb(&lib, &photo) else {
        panic!()
    };
    assert_eq!(imagesize::size(&path).unwrap().width, 512);
    assert_eq!(path.extension().unwrap(), "jpg");
    let cut_out = add("cut_out", png(20, 20, |i| [1, 2, 3, (i % 256) as u8]));
    let AssetThumb::Picture { path: clear } = thumb(&lib, &cut_out) else {
        panic!()
    };
    assert_eq!(clear.extension().unwrap(), "png");
    // Silence, then loud.
    let sound_ = add("sound", wav(2, |i| if i < 8000 { 0 } else { 32767 }));
    let AssetThumb::Waveform { peaks } = thumb(&lib, &sound_) else {
        panic!()
    };
    assert_eq!((peaks.len(), peaks[10], peaks[250]), (sound::PEAKS, 0, 255));
    let words = add("words", "line\n".repeat(50).into_bytes());
    let AssetThumb::Text { text } = thumb(&lib, &words) else {
        panic!()
    };
    assert_eq!(text.lines().count(), 12);
    // A few bytes that say they are a picture of 60,000 by 60,000 cost nothing.
    let mut bomb = png(1, 1, |_| [0; 4]);
    bomb[16..24].copy_from_slice(&[0, 0, 0xEA, 0x60, 0, 0, 0xEA, 0x60]);
    assert_eq!(thumb(&lib, &add("bomb", bomb)), AssetThumb::None);
    // Kept, and gone with the asset.
    assert_eq!(tree(&h.0.join("thumbs")).len(), 3);
    fs::write(&path, "kept").unwrap();
    thumb(&lib, &photo);
    assert_eq!(fs::read(&path).unwrap(), b"kept");
    fs::write(h.0.join("thumbs").join("mine.png"), "x").unwrap();
    fs::remove_file(lib.layout.items().join(format!("{}.json", photo.id))).unwrap();
    lib.refresh().unwrap();
    lib.tidy_thumbs();
    assert!(!path.exists() && clear.exists());
    assert!(h.0.join("thumbs").join("mine.png").exists());
}

/// What the dialog shows of files nobody has saved yet: nothing comes into the library, and the pictures go again.
#[test]
fn a_file_is_looked_at_before_it_is_saved() {
    let h = Home::new("look");
    let lib = h.open();
    let photo = h.file("photo.dat", png(600, 300, |_| [9, 9, 9, 255]));
    let seen = lib.look(&photo).unwrap();
    assert_eq!(
        (seen.file.kind, seen.file.width, seen.file.height),
        (FileKind::Picture, Some(600), Some(300))
    );
    assert_eq!(
        (&*seen.file.name, seen.file.link.as_ref()),
        ("photo.dat", None)
    );
    let AssetThumb::Picture { path } = seen.thumb.clone() else {
        panic!()
    };
    assert_eq!(imagesize::size(&path).unwrap().width, 512);
    assert_eq!(lib.look(&photo).unwrap(), seen, "the second look finds it");
    let voice = lib.look(&h.file("voice", wav(3, |_| 900))).unwrap();
    assert_eq!(
        (voice.file.kind, voice.file.seconds),
        (FileKind::Sound, Some(3.0))
    );
    assert!(matches!(voice.thumb, AssetThumb::Waveform { .. }));
    assert!(matches!(
        lib.look(&h.file("a.txt", "words")).unwrap().thumb,
        AssetThumb::Text { .. }
    ));
    assert!(lib.look(&h.0.join("nothing")).is_err() && lib.look(&h.0).is_err());
    assert!(!lib.layout.files().exists(), "nothing was taken in");
    lib.tidy_looks();
    assert!(path.exists(), "a dialog may be open");
    let old = SystemTime::now() - Duration::from_secs(2 * 24 * 60 * 60);
    let file = fs::File::options().write(true).open(&path).unwrap();
    file.set_modified(old).unwrap();
    drop(file);
    lib.tidy_looks();
    assert!(!path.exists() && photo.exists());
}

/// With the ffmpeg of the computer, where there is one.
#[test]
fn a_video_shows_a_still() {
    let h = Home::new("video");
    let film = h.0.join("film.webm");
    let made = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=640x360:rate=10:duration=2",
        ])
        .args(["-c:v", "libvpx"])
        .arg(&film)
        .output();
    if !made.is_ok_and(|o| o.status.success()) {
        println!("skipped: no ffmpeg on this computer");
        return;
    }
    let lib = h.open();
    let without = lib
        .add(new("without", vec![FileInput::path(&film)]))
        .unwrap()
        .asset;
    assert_eq!(without.versions[0].files[0].seconds, None);
    assert_eq!(thumb(&lib, &without), AssetThumb::None);
    lib.set_tools(Some("ffmpeg".into()), Some("ffprobe".into()));
    let AssetThumb::Picture { path } = thumb(&lib, &without) else {
        panic!()
    };
    assert_eq!(imagesize::size(&path).unwrap().width, 512);
    let with = lib
        .add(new("with", vec![FileInput::path(&film)]))
        .unwrap()
        .asset;
    let f = &with.versions[0].files[0];
    assert_eq!(
        (f.width, f.height, f.has_sound),
        (Some(640), Some(360), Some(false))
    );
    assert!(f.seconds.is_some_and(|s| (s - 2.0).abs() < 0.2));
}
