//! Stripped PNG, JPEG and WebP: the same pixels, none of the workflow, prompt, EXIF, XMP or comments.

#[path = "support/pictures.rs"]
mod pictures;

use graft_publish::strip;
use pictures::*;

fn check(original: &[u8], kind: strip::Picture) {
    assert!(
        contains(original, "PROMPT-MARK"),
        "the fixture carries the prompt"
    );
    assert_eq!(strip::sniff(original), Some(kind));
    let stripped = strip::strip(original).unwrap().unwrap();
    for m in MARKS {
        assert!(
            !contains(&stripped, m),
            "{kind:?}: {m} is still in the stripped file"
        );
    }
    assert_eq!(
        rgba(original),
        rgba(&stripped),
        "{kind:?}: the pixels changed"
    );
    assert!(stripped.len() < original.len());
    // Stripping twice changes nothing more.
    assert_eq!(strip::strip(&stripped).unwrap().unwrap(), stripped);
}

#[test]
fn png_keeps_its_pixels_and_loses_its_text() {
    let p = png();
    check(&p, strip::Picture::Png);
    let s = strip::strip(&p).unwrap().unwrap();
    for chunk in ["tEXt", "zTXt", "iTXt", "eXIf", "tIME"] {
        assert!(!contains(&s, chunk), "{chunk} left");
    }
    assert!(contains(&s, "IHDR") && contains(&s, "IDAT") && contains(&s, "IEND"));
}

#[test]
fn jpeg_keeps_its_pixels_and_loses_exif_xmp_and_comments() {
    let j = jpeg();
    check(&j, strip::Picture::Jpeg);
    let s = strip::strip(&j).unwrap().unwrap();
    assert!(contains(&s, "JFIF"), "the JFIF header stays");
    assert!(!contains(&s, "Exif") && !contains(&s, "http://ns.adobe.com/xap"));
}

#[test]
fn webp_keeps_its_pixels_and_loses_exif_and_xmp() {
    let w = webp();
    check(&w, strip::Picture::Webp);
    let s = strip::strip(&w).unwrap().unwrap();
    assert!(!contains(&s, "EXIF") && !contains(&s, "XMP "));
    // The VP8X flags no longer announce EXIF or XMP, and the RIFF size is the file's.
    let flags = s[20];
    assert_eq!(flags & 0x0C, 0);
    assert_eq!(
        u32::from_le_bytes([s[4], s[5], s[6], s[7]]) as usize + 8,
        s.len()
    );
}

#[test]
fn other_files_are_not_pictures() {
    assert!(strip::strip(b"just text").is_none());
    assert!(strip::strip(b"\x00\x00\x00\x18ftypmp42").is_none());
    // A damaged picture is refused rather than sent with its metadata.
    let mut p = png();
    p.truncate(60);
    assert!(strip::strip(&p).unwrap().is_err());
}

/// A progressive JPEG has several scans, with tables and segments between them; a phone puts a film or a second
/// picture with its own EXIF behind the end mark.
#[test]
fn jpeg_ends_at_its_end_mark() {
    let seg = |marker: u8, body: &[u8]| {
        let len = (body.len() as u16 + 2).to_be_bytes();
        [&[0xFF, marker, len[0], len[1]][..], body].concat()
    };
    // Stuffed 0xFF bytes and restart marks belong to the image data.
    let data: &[u8] = &[0x12, 0xFF, 0x00, 0x34, 0xFF, 0xD0, 0x56, 0xFF, 0x00];
    let head = [
        vec![0xFF, 0xD8],
        seg(0xE0, b"JFIF\0"),
        seg(0xC2, &[8, 0, 1, 0, 1, 1, 1, 0x11, 0]),
    ]
    .concat();
    let scan = [seg(0xDA, &[1, 1, 0, 0, 0, 0]), data.to_vec()].concat();
    let tables = seg(0xC4, &[0; 5]);
    let picture = [&head[..], &scan, &tables, &scan, &[0xFF, 0xD9]].concat();
    let with_notes = [
        &head[..],
        &scan,
        &seg(0xFE, b"PROMPT-MARK"),
        &tables,
        &scan,
        &[0xFF, 0xD9],
    ]
    .concat();
    let behind = [jpeg(), b"FILM-MARK".to_vec()].concat();
    let sent = strip::strip(&[with_notes, behind.clone()].concat())
        .unwrap()
        .unwrap();
    assert_eq!(sent, picture);

    // A baseline picture too: the same pixels, nothing of what stood behind it.
    let one = jpeg();
    let two = strip::strip(&[one.clone(), behind].concat())
        .unwrap()
        .unwrap();
    assert_eq!(two, strip::strip(&one).unwrap().unwrap());
    assert_eq!(rgba(&two), rgba(&one));
    // Cut off before its end mark: nothing stands behind it.
    let cut = &picture[..picture.len() - 2];
    assert_eq!(strip::strip(cut).unwrap().unwrap(), cut);
}
