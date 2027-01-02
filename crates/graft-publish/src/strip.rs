//! Metadata stripping: a copy of a PNG, JPEG or WebP file without the text a picture can carry (Graft's
//! PNGs hold the whole workflow and the prompt), for sending. The image data is copied byte for byte, so the
//! pixels are untouched; colour information (ICC profile, gamma, sRGB, JFIF, Adobe) stays. Other files are
//! returned unchanged.

/// The kind of picture, by its first bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Picture {
    Png,
    Jpeg,
    Webp,
}

pub fn sniff(bytes: &[u8]) -> Option<Picture> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some(Picture::Png)
    } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        Some(Picture::Jpeg)
    } else if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        Some(Picture::Webp)
    } else {
        None
    }
}

/// The file without its metadata; `None` when it is not a PNG, JPEG or WebP picture. A picture whose
/// structure cannot be read is an error (nothing is sent rather than a copy that still holds the workflow).
pub fn strip(bytes: &[u8]) -> Option<Result<Vec<u8>, String>> {
    Some(match sniff(bytes)? {
        Picture::Png => png(bytes),
        Picture::Jpeg => jpeg(bytes),
        Picture::Webp => webp(bytes),
    })
}

fn bad(kind: &str) -> String {
    format!(
        "the {kind} file is damaged; nothing was sent (turn Strip metadata off to send it as it is)"
    )
}

/// PNG: the critical chunks, the colour and layout chunks and the animation chunks; every text chunk
/// (tEXt, zTXt, iTXt), eXIf, tIME and any other ancillary chunk is left out.
fn png(b: &[u8]) -> Result<Vec<u8>, String> {
    const KEEP: &[&[u8; 4]] = &[
        b"IHDR", b"PLTE", b"IDAT", b"IEND", b"tRNS", b"gAMA", b"cHRM", b"sRGB", b"iCCP", b"sBIT",
        b"cICP", b"mDCv", b"cLLi", b"pHYs", b"bKGD", b"acTL", b"fcTL", b"fdAT",
    ];
    let mut out = b[..8].to_vec();
    let mut at = 8;
    loop {
        let head = b.get(at..at + 8).ok_or_else(|| bad("PNG"))?;
        let len = u32::from_be_bytes([head[0], head[1], head[2], head[3]]) as usize;
        let ty: [u8; 4] = [head[4], head[5], head[6], head[7]];
        let end = at
            .checked_add(12)
            .and_then(|v| v.checked_add(len))
            .filter(|e| *e <= b.len())
            .ok_or_else(|| bad("PNG"))?;
        if KEEP.contains(&&ty) {
            out.extend_from_slice(&b[at..end]);
        }
        at = end;
        if &ty == b"IEND" {
            return Ok(out);
        }
    }
}

/// JPEG: every segment up to the image data, without APP1 (EXIF, XMP), APP3 to APP13, APP15 and comments,
/// and without APP2 unless it is the ICC profile, also between the scans of a progressive picture. JFIF (APP0) and
/// Adobe (APP14) stay. The image data is copied as it is, and the copy ends at the end mark: what a phone puts behind
/// it (the film of a motion photo, a second picture with EXIF of its own) is left out.
fn jpeg(b: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = vec![0xFF, 0xD8];
    let mut at = 2;
    loop {
        // Fill bytes before a marker.
        while b.get(at) == Some(&0xFF) && b.get(at + 1) == Some(&0xFF) {
            at += 1;
        }
        let (Some(&0xFF), Some(&marker)) = (b.get(at), b.get(at + 1)) else {
            return Err(bad("JPEG"));
        };
        // Markers without a length.
        if marker == 0x01 || (0xD0..=0xD7).contains(&marker) {
            out.extend_from_slice(&b[at..at + 2]);
            at += 2;
            continue;
        }
        if marker == 0xD9 {
            out.extend_from_slice(&b[at..at + 2]);
            return Ok(out);
        }
        let len = b
            .get(at + 2..at + 4)
            .map(|l| u16::from_be_bytes([l[0], l[1]]) as usize)
            .filter(|l| *l >= 2)
            .ok_or_else(|| bad("JPEG"))?;
        let end = at + 2 + len;
        let seg = b.get(at..end).ok_or_else(|| bad("JPEG"))?;
        let body = &seg[4..];
        let keep = match marker {
            0xE1 | 0xE3..=0xED | 0xEF | 0xFE => false,
            0xE2 => body.starts_with(b"ICC_PROFILE\0"),
            _ => true,
        };
        if keep {
            out.extend_from_slice(seg);
        }
        at = end;
        if marker == 0xDA {
            // Start of scan: image data up to the next marker.
            at = scan_end(b, end);
            out.extend_from_slice(&b[end..at]);
            // Cut off before its end mark: nothing stands behind it.
            if at == b.len() {
                return Ok(out);
            }
        }
    }
}

/// Where the image data that starts at `at` ends: at the next marker. A 0xFF byte of the data is followed by 0x00, and
/// restart marks belong to it.
fn scan_end(b: &[u8], at: usize) -> usize {
    let marker = |w: &[u8]| w[0] == 0xFF && !matches!(w[1], 0x00 | 0xD0..=0xD7 | 0xFF);
    (b[at..].windows(2).position(marker)).map_or(b.len(), |n| at + n)
}

/// WebP: the image chunks (VP8, VP8L, ALPH, ANIM, ANMF) and the ICC profile, without EXIF, XMP and unknown
/// chunks; the VP8X flags and the RIFF size follow.
fn webp(b: &[u8]) -> Result<Vec<u8>, String> {
    const KEEP: &[&[u8; 4]] = &[
        b"VP8X", b"VP8 ", b"VP8L", b"ALPH", b"ANIM", b"ANMF", b"ICCP",
    ];
    let mut body = b"WEBP".to_vec();
    let mut at = 12;
    let riff_end = (u32::from_le_bytes([b[4], b[5], b[6], b[7]]) as usize + 8).min(b.len());
    let mut vp8x_at = None;
    while at + 8 <= riff_end {
        let ty: [u8; 4] = [b[at], b[at + 1], b[at + 2], b[at + 3]];
        let len = u32::from_le_bytes([b[at + 4], b[at + 5], b[at + 6], b[at + 7]]) as usize;
        let padded = len + (len & 1);
        let end = at + 8 + padded;
        let chunk = b
            .get(at..end)
            .or_else(|| (at + 8 + len == b.len()).then(|| &b[at..]))
            .ok_or_else(|| bad("WebP"))?;
        if KEEP.contains(&&ty) {
            if &ty == b"VP8X" {
                vp8x_at = Some(body.len());
            }
            body.extend_from_slice(chunk);
            if chunk.len() < 8 + padded {
                body.push(0);
            }
        }
        at = end;
    }
    if let Some(v) = vp8x_at {
        // Flags: EXIF 0x08 and XMP 0x04 are gone with their chunks.
        let flags = body.get_mut(v + 8).ok_or_else(|| bad("WebP"))?;
        *flags &= !0x0C;
    }
    let mut out = b"RIFF".to_vec();
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    Ok(out)
}
