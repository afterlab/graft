//! What an MP4 or MOV file says of itself: pictures, sound, size and length. Read from its `moov` box, so no program
//! is needed for the files Graft itself writes.

use std::io::{self, Read, Seek, SeekFrom};

/// A `moov` of an hour of video is a few MB.
const MAX_MOOV: u64 = 64 << 20;

#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Mp4 {
    pub video: bool,
    pub sound: bool,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub seconds: Option<f64>,
}

/// None: there is no `moov` box that can be read.
pub(crate) fn read(f: &mut (impl Read + Seek)) -> io::Result<Option<Mp4>> {
    let end = f.seek(SeekFrom::End(0))?;
    let mut at = 0u64;
    while at + 8 <= end {
        f.seek(SeekFrom::Start(at))?;
        let mut head = [0u8; 16];
        f.read_exact(&mut head[..8])?;
        let (mut size, mut skip) = (u64::from(be32(&head[..4])), 8);
        if size == 1 && at + 16 <= end {
            f.read_exact(&mut head[8..])?;
            size = u64::from_be_bytes(head[8..].try_into().expect("8 bytes"));
            skip = 16;
        } else if size == 0 {
            size = end - at;
        }
        if size < skip || size > end - at {
            return Ok(None);
        }
        if &head[4..8] == b"moov" {
            if size > MAX_MOOV {
                return Ok(None);
            }
            let mut moov = Vec::new();
            f.take(size - skip).read_to_end(&mut moov)?;
            return Ok(Some(movie(&moov)));
        }
        at += size;
    }
    Ok(None)
}

fn be32(b: &[u8]) -> u32 {
    b.get(..4)
        .map_or(0, |b| u32::from_be_bytes(b.try_into().expect("4 bytes")))
}

/// The boxes directly inside `data`.
fn boxes(mut data: &[u8]) -> impl Iterator<Item = (&[u8], &[u8])> {
    std::iter::from_fn(move || {
        let size = be32(data) as usize;
        if data.len() < 8 || size < 8 || size > data.len() {
            return None;
        }
        let (one, rest) = data.split_at(size);
        data = rest;
        Some((&one[4..8], &one[8..]))
    })
}

fn movie(moov: &[u8]) -> Mp4 {
    let mut out = Mp4::default();
    for (kind, body) in boxes(moov) {
        match kind {
            b"mvhd" => {
                // Version 1 has 64-bit times.
                let wide = body.first() == Some(&1);
                let at = if wide { 20 } else { 12 };
                let scale = be32(body.get(at..).unwrap_or_default());
                let long = body.get(at + 4..).unwrap_or_default();
                let units = if wide {
                    long.get(..8)
                        .map_or(0, |b| u64::from_be_bytes(b.try_into().expect("8 bytes")))
                } else {
                    u64::from(be32(long))
                };
                if scale > 0 && units > 0 && units != u64::from(u32::MAX) {
                    out.seconds = Some(units as f64 / f64::from(scale));
                }
            }
            b"trak" => track(body, &mut out),
            _ => {}
        }
    }
    out
}

fn track(trak: &[u8], out: &mut Mp4) {
    let find = |data, name: &[u8]| boxes(data).find(|(k, _)| *k == name).map(|(_, b)| b);
    let handler = find(trak, b"mdia")
        .and_then(|m| find(m, b"hdlr"))
        .and_then(|h| h.get(8..12));
    match handler {
        Some(b"soun") => out.sound = true,
        Some(b"vide") => {
            out.video = true;
            if let Some(tkhd) = find(trak, b"tkhd")
                && tkhd.len() >= 8
            {
                // The last two fields, 16.16 fixed point.
                let size = &tkhd[tkhd.len() - 8..];
                let (w, h) = (be32(size) >> 16, be32(&size[4..]) >> 16);
                if w > 0 && h > 0 {
                    (out.width, out.height) = (Some(w), Some(h));
                }
            }
        }
        _ => {}
    }
}
