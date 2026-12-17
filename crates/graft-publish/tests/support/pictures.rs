//! Test pictures that carry a workflow and a prompt the way Graft's files (and EXIF / XMP writers) do.
#![allow(dead_code)]

use image::{ExtendedColorType, ImageEncoder};

pub const PROMPT: &str = "PROMPT-MARK a lighthouse at dusk, 35mm";
pub const WORKFLOW: &str = "{\"format\": \"graft.graph\", \"nodes\": {\"WORKFLOW-MARK\": {}}}";
/// Every byte string that must be gone from a stripped file.
pub const MARKS: &[&str] = &[
    "PROMPT-MARK",
    "WORKFLOW-MARK",
    "graft.graph",
    "EXIF-MARK",
    "XMP-MARK",
    "COMMENT-MARK",
];

pub fn pixels(w: u32, h: u32) -> Vec<u8> {
    (0..w * h)
        .flat_map(|i| {
            [
                (i * 7 % 256) as u8,
                (i * 13 % 256) as u8,
                (i * 29 % 256) as u8,
                200 + (i % 50) as u8,
            ]
        })
        .collect()
}

fn exif() -> Vec<u8> {
    let mut e = b"Exif\0\0II*\0".to_vec();
    e.extend_from_slice(b"EXIF-MARK UserComment: ");
    e.extend_from_slice(PROMPT.as_bytes());
    e
}

fn xmp() -> Vec<u8> {
    format!("<x:xmpmeta xmlns:x=\"adobe:ns:meta/\">XMP-MARK {WORKFLOW}</x:xmpmeta>").into_bytes()
}

/// A PNG with tEXt, zTXt and iTXt chunks (prompt, workflow), eXIf and tIME, as Graft and other tools write.
pub fn png() -> Vec<u8> {
    let (w, h) = (24, 16);
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, w, h);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        enc.add_text_chunk("prompt".into(), PROMPT.into()).unwrap();
        enc.add_ztxt_chunk("parameters".into(), PROMPT.into())
            .unwrap();
        enc.add_itxt_chunk("graft.graph".into(), WORKFLOW.into())
            .unwrap();
        let mut wr = enc.write_header().unwrap();
        wr.write_chunk(png::chunk::ChunkType(*b"eXIf"), &exif()[6..])
            .unwrap();
        wr.write_chunk(png::chunk::ChunkType(*b"tIME"), &[7, 234, 12, 17, 1, 2, 3])
            .unwrap();
        wr.write_image_data(&pixels(w, h)).unwrap();
        wr.finish().unwrap();
    }
    out
}

fn segment(marker: u8, body: &[u8]) -> Vec<u8> {
    let mut s = vec![0xFF, marker];
    s.extend_from_slice(&((body.len() + 2) as u16).to_be_bytes());
    s.extend_from_slice(body);
    s
}

/// A JPEG with EXIF (APP1), XMP (APP1), an IPTC block (APP13) and a comment, besides its JFIF header.
pub fn jpeg() -> Vec<u8> {
    let (w, h) = (24, 16);
    let rgb: Vec<u8> = pixels(w, h)
        .chunks(4)
        .flat_map(|p| [p[0], p[1], p[2]])
        .collect();
    let mut plain = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut plain, 90)
        .write_image(&rgb, w, h, ExtendedColorType::Rgb8)
        .unwrap();
    let mut xmp_body = b"http://ns.adobe.com/xap/1.0/\0".to_vec();
    xmp_body.extend_from_slice(&xmp());
    let mut out = plain[..2].to_vec();
    out.extend(segment(0xE1, &exif()));
    out.extend(segment(0xE1, &xmp_body));
    out.extend(segment(0xED, format!("Photoshop 3.0\0{PROMPT}").as_bytes()));
    out.extend(segment(0xFE, format!("COMMENT-MARK {WORKFLOW}").as_bytes()));
    out.extend_from_slice(&plain[2..]);
    out
}

fn chunk(ty: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut c = ty.to_vec();
    c.extend_from_slice(&(body.len() as u32).to_le_bytes());
    c.extend_from_slice(body);
    if body.len() % 2 == 1 {
        c.push(0);
    }
    c
}

/// An extended WebP (VP8X) with a lossless image, EXIF and XMP chunks.
pub fn webp() -> Vec<u8> {
    let (w, h) = (24, 16);
    let mut simple = Vec::new();
    image::codecs::webp::WebPEncoder::new_lossless(&mut simple)
        .write_image(&pixels(w, h), w, h, ExtendedColorType::Rgba8)
        .unwrap();
    // The VP8L chunk of the simple file.
    let vp8l = &simple[12..];
    let mut vp8x = vec![0x10 | 0x08 | 0x04, 0, 0, 0];
    vp8x.extend_from_slice(&(w - 1).to_le_bytes()[..3]);
    vp8x.extend_from_slice(&(h - 1).to_le_bytes()[..3]);
    let mut body = b"WEBP".to_vec();
    body.extend(chunk(b"VP8X", &vp8x));
    body.extend_from_slice(vp8l);
    body.extend(chunk(b"EXIF", &exif()[6..]));
    body.extend(chunk(b"XMP ", &xmp()));
    let mut out = b"RIFF".to_vec();
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend(body);
    out
}

pub fn contains(hay: &[u8], needle: &str) -> bool {
    hay.windows(needle.len()).any(|w| w == needle.as_bytes())
}

pub fn rgba(bytes: &[u8]) -> Vec<u8> {
    image::load_from_memory(bytes)
        .unwrap()
        .to_rgba8()
        .into_raw()
}
