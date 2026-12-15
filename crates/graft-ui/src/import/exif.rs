//! The settings text JPEG and WebP files carry: A1111, Forge and Civitai write their parameters into the
//! EXIF UserComment (UTF-16 after an 8-byte "UNICODE\0" code, or ASCII), some tools into the EXIF
//! ImageDescription or a JPEG comment. Only the segments that hold these are read; every length is
//! bounded because dropped files are untrusted.

use std::io::{self, Read, Seek, SeekFrom};

/// Largest EXIF block or comment read (settings text is a few kilobytes).
const MAX_BLOCK: u64 = 4 << 20;

/// The settings text of a JPEG or WebP image, when it has one.
pub fn settings_text(mut r: impl Read + Seek) -> io::Result<Option<String>> {
    let mut magic = [0u8; 12];
    let n = r.read(&mut magic)?;
    r.seek(SeekFrom::Start(0))?;
    if n >= 3 && magic[..3] == [0xff, 0xd8, 0xff] {
        return jpeg(r);
    }
    if n == 12 && &magic[..4] == b"RIFF" && &magic[8..12] == b"WEBP" {
        return webp(r);
    }
    Ok(None)
}

fn jpeg(mut r: impl Read + Seek) -> io::Result<Option<String>> {
    r.seek(SeekFrom::Start(2))?;
    let mut comment = None;
    loop {
        let mut head = [0u8; 4];
        if r.read_exact(&mut head).is_err() || head[0] != 0xff {
            break;
        }
        let marker = head[1];
        // Start of scan or end of image: no metadata after this.
        if marker == 0xda || marker == 0xd9 {
            break;
        }
        let len = u64::from(u16::from_be_bytes([head[2], head[3]])).saturating_sub(2);
        match marker {
            0xe1 | 0xfe if len <= MAX_BLOCK => {
                let mut body = vec![0u8; len as usize];
                r.read_exact(&mut body)?;
                if marker == 0xfe {
                    comment = comment.or_else(|| {
                        Some(
                            String::from_utf8_lossy(&body)
                                .trim_end_matches('\0')
                                .to_owned(),
                        )
                    });
                } else if let Some(tiff) = body.strip_prefix(b"Exif\0\0")
                    && let Some(text) = tiff_text(tiff)
                {
                    return Ok(Some(text));
                }
            }
            _ => {
                r.seek(SeekFrom::Current(len as i64))?;
            }
        }
    }
    Ok(comment.filter(|c| !c.trim().is_empty()))
}

fn webp(mut r: impl Read + Seek) -> io::Result<Option<String>> {
    r.seek(SeekFrom::Start(12))?;
    loop {
        let mut head = [0u8; 8];
        if r.read_exact(&mut head).is_err() {
            return Ok(None);
        }
        let len = u64::from(u32::from_le_bytes([head[4], head[5], head[6], head[7]]));
        let padded = len + (len & 1);
        if &head[..4] == b"EXIF" && len <= MAX_BLOCK {
            let mut body = vec![0u8; len as usize];
            r.read_exact(&mut body)?;
            let tiff = body.strip_prefix(b"Exif\0\0").unwrap_or(&body);
            return Ok(tiff_text(tiff));
        }
        r.seek(SeekFrom::Current(padded as i64))?;
    }
}

/// UserComment (Exif IFD 0x9286), else ImageDescription (IFD0 0x010e), of a TIFF-structured EXIF block.
fn tiff_text(t: &[u8]) -> Option<String> {
    let le = match t.get(..2)? {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    let u16_at = |o: usize| {
        t.get(o..o + 2).map(|b| {
            if le {
                u16::from_le_bytes([b[0], b[1]])
            } else {
                u16::from_be_bytes([b[0], b[1]])
            }
        })
    };
    let u32_at = |o: usize| {
        t.get(o..o + 4).map(|b| {
            let b = [b[0], b[1], b[2], b[3]];
            if le {
                u32::from_le_bytes(b)
            } else {
                u32::from_be_bytes(b)
            }
        })
    };
    // (tag, type, count, value-or-offset position) of each entry of the IFD at offset 'at'.
    let entries = |at: usize| -> Vec<(u16, u16, u32, usize)> {
        let Some(n) = u16_at(at) else {
            return Vec::new();
        };
        (0..usize::from(n).min(512))
            .filter_map(|i| {
                let e = at + 2 + i * 12;
                Some((u16_at(e)?, u16_at(e + 2)?, u32_at(e + 4)?, e + 8))
            })
            .collect()
    };
    let bytes_of = |count: u32, pos: usize| -> Option<&[u8]> {
        let count = count as usize;
        if count <= 4 {
            return t.get(pos..pos + count);
        }
        let off = u32_at(pos)? as usize;
        t.get(off..off.checked_add(count)?)
    };
    let ifd0 = entries(u32_at(4)? as usize);
    let mut description = None;
    for &(tag, _ty, count, pos) in &ifd0 {
        match tag {
            0x8769 => {
                let exif = entries(u32_at(pos)? as usize);
                if let Some(&(_, _, count, pos)) = exif.iter().find(|e| e.0 == 0x9286)
                    && let Some(text) = bytes_of(count, pos).and_then(user_comment)
                {
                    return Some(text);
                }
            }
            0x010e => {
                description = bytes_of(count, pos)
                    .map(|b| String::from_utf8_lossy(b).trim_end_matches('\0').to_owned());
            }
            _ => {}
        }
    }
    description.filter(|d| !d.trim().is_empty())
}

/// An EXIF UserComment: an 8-byte character code, then the text.
fn user_comment(b: &[u8]) -> Option<String> {
    let (code, body) = (b.get(..8)?, b.get(8..)?);
    let text = match code {
        b"UNICODE\0" => {
            // piexif writes UTF-16 BE; some tools write LE. ASCII text puts the zero byte first in BE.
            let be = body.len() >= 2 && body[0] == 0 && body[1] != 0;
            #[allow(clippy::chunks_exact_to_as_chunks)]
            let units: Vec<u16> = body
                .chunks_exact(2)
                .map(|c| {
                    if be {
                        u16::from_be_bytes([c[0], c[1]])
                    } else {
                        u16::from_le_bytes([c[0], c[1]])
                    }
                })
                .collect();
            String::from_utf16_lossy(&units)
        }
        _ => String::from_utf8_lossy(body).into_owned(),
    };
    let text = text.trim_end_matches('\0').trim().to_owned();
    (!text.is_empty()).then_some(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A little-endian TIFF block with an Exif IFD holding one UNICODE UserComment.
    fn exif_block(text: &str) -> Vec<u8> {
        let mut comment = b"UNICODE\0".to_vec();
        for u in text.encode_utf16() {
            comment.extend_from_slice(&u.to_be_bytes());
        }
        let mut t = b"II*\0".to_vec();
        t.extend_from_slice(&8u32.to_le_bytes());
        // IFD0 at 8: one entry, the Exif IFD pointer.
        t.extend_from_slice(&1u16.to_le_bytes());
        t.extend_from_slice(&0x8769u16.to_le_bytes());
        t.extend_from_slice(&4u16.to_le_bytes());
        t.extend_from_slice(&1u32.to_le_bytes());
        t.extend_from_slice(&26u32.to_le_bytes());
        t.extend_from_slice(&0u32.to_le_bytes());
        // Exif IFD at 26: UserComment, data at 44.
        t.extend_from_slice(&1u16.to_le_bytes());
        t.extend_from_slice(&0x9286u16.to_le_bytes());
        t.extend_from_slice(&7u16.to_le_bytes());
        t.extend_from_slice(&(comment.len() as u32).to_le_bytes());
        t.extend_from_slice(&44u32.to_le_bytes());
        t.extend_from_slice(&0u32.to_le_bytes());
        t.extend_from_slice(&comment);
        t
    }

    #[test]
    fn jpeg_and_webp_user_comment() {
        let text = "a cat\nSteps: 20, Sampler: Euler a, CFG scale: 7, Seed: 1, Size: 512x512";
        let exif = exif_block(text);
        let mut jpeg = vec![0xff, 0xd8, 0xff, 0xe1];
        jpeg.extend_from_slice(&((exif.len() + 8) as u16).to_be_bytes());
        jpeg.extend_from_slice(b"Exif\0\0");
        jpeg.extend_from_slice(&exif);
        jpeg.extend_from_slice(&[0xff, 0xda, 0, 2]);
        assert_eq!(
            settings_text(io::Cursor::new(&jpeg)).unwrap().as_deref(),
            Some(text)
        );

        let mut webp = b"RIFF\0\0\0\0WEBPVP8 ".to_vec();
        webp.extend_from_slice(&3u32.to_le_bytes());
        webp.extend_from_slice(&[1, 2, 3, 0]);
        webp.extend_from_slice(b"EXIF");
        webp.extend_from_slice(&(exif.len() as u32).to_le_bytes());
        webp.extend_from_slice(&exif);
        assert_eq!(
            settings_text(io::Cursor::new(&webp)).unwrap().as_deref(),
            Some(text)
        );
        assert_eq!(
            settings_text(io::Cursor::new(b"GIF89a.......")).unwrap(),
            None
        );
    }
}
