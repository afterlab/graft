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
