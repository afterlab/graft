//! The PLY reader: text and binary files of either byte order, with polygon faces and vertex colours.

use crate::load::{Builder, srgb_to_linear};
use std::path::Path;

#[derive(Clone, Copy)]
enum Kind {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

impl Kind {
    fn new(name: &str) -> Option<Self> {
        Some(match name {
            "char" | "int8" => Self::I8,
            "uchar" | "uint8" => Self::U8,
            "short" | "int16" => Self::I16,
            "ushort" | "uint16" => Self::U16,
            "int" | "int32" => Self::I32,
            "uint" | "uint32" => Self::U32,
            "float" | "float32" => Self::F32,
            "double" | "float64" => Self::F64,
            _ => return None,
        })
    }

    fn size(self) -> usize {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::F64 => 8,
        }
    }

    /// What stands for full in a colour of this type.
    fn full(self) -> f64 {
        match self {
            Self::U8 => 255.0,
            Self::U16 => 65535.0,
            _ => 1.0,
        }
    }
}

struct Property {
    name: String,
    kind: Kind,
    /// The type of the length, for a list.
    length: Option<Kind>,
}

struct Element {
    name: String,
    count: usize,
    properties: Vec<Property>,
}

/// The numbers after the header, one by one.
enum Values<'a> {
    Text(std::str::SplitAsciiWhitespace<'a>),
    Bytes { data: &'a [u8], big: bool },
}

impl Values<'_> {
    fn next(&mut self, kind: Kind) -> Option<f64> {
        match self {
            Self::Text(words) => words.next()?.parse().ok(),
            Self::Bytes { data, big } => {
                macro_rules! take {
                    ($t:ty) => {{
                        let (head, rest) = data.split_first_chunk::<{ size_of::<$t>() }>()?;
                        *data = rest;
                        f64::from(if *big {
                            <$t>::from_be_bytes(*head)
                        } else {
                            <$t>::from_le_bytes(*head)
                        })
                    }};
                }
                Some(match kind {
                    Kind::I8 => take!(i8),
                    Kind::U8 => take!(u8),
                    Kind::I16 => take!(i16),
                    Kind::U16 => take!(u16),
                    Kind::I32 => take!(i32),
                    Kind::U32 => take!(u32),
                    Kind::F32 => take!(f32),
                    Kind::F64 => take!(f64),
                })
            }
        }
    }
}

const DAMAGED: &str = "the file is damaged or not a PLY file";

pub(crate) fn load(path: &Path) -> Result<Builder, String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let end = b"end_header";
    let at = bytes
        .windows(end.len())
        .position(|w| w == end)
        .filter(|_| bytes.starts_with(b"ply"))
        .ok_or(DAMAGED)?;
    let line = bytes[at..]
        .iter()
        .position(|&b| b == b'\n')
        .ok_or(DAMAGED)?;
    let header = String::from_utf8_lossy(&bytes[..at]);
    let body = &bytes[at + line + 1..];
    let mut elements: Vec<Element> = Vec::new();
    let mut format = String::new();
    for line in header.lines() {
        let words: Vec<&str> = line.split_whitespace().collect();
        match words[..] {
            ["format", f, _] => format = f.to_owned(),
            ["element", name, count] => elements.push(Element {
                name: name.to_owned(),
                count: count.parse().map_err(|_| DAMAGED)?,
                properties: Vec::new(),
            }),
            ["property", "list", length, kind, name] => {
                let list = Property {
                    name: name.to_owned(),
                    kind: Kind::new(kind).ok_or(DAMAGED)?,
                    length: Some(Kind::new(length).ok_or(DAMAGED)?),
                };
                elements.last_mut().ok_or(DAMAGED)?.properties.push(list);
            }
            ["property", kind, name] => {
                let one = Property {
                    name: name.to_owned(),
                    kind: Kind::new(kind).ok_or(DAMAGED)?,
                    length: None,
                };
                elements.last_mut().ok_or(DAMAGED)?.properties.push(one);
            }
            _ => {}
        }
    }
    let text;
    let mut values = match format.as_str() {
        "ascii" => {
            text = String::from_utf8_lossy(body);
            Values::Text(text.split_ascii_whitespace())
        }
        "binary_little_endian" => Values::Bytes {
            data: body,
            big: false,
        },
        "binary_big_endian" => Values::Bytes {
            data: body,
            big: true,
        },
        _ => return Err(DAMAGED.into()),
    };

    let mut b = Builder::new();
    let mut count = 0usize;
    for element in &elements {
        // The least a row takes: a list may be empty, and a value in a text is one character and a space.
        let row: usize = (element.properties.iter())
            .map(|p| match format.as_str() {
                "ascii" => 2,
                _ => p.length.unwrap_or(p.kind).size(),
            })
            .sum();
        if row == 0 && element.name != "vertex" {
            continue;
        }
        if element.count > (body.len() + 1).checked_div(row).unwrap_or(0) {
            return Err(DAMAGED.into());
        }
        if element.name == "vertex" {
            b.check_vertices(element.count)?;
        }
        for _ in 0..element.count {
            let mut position = [0.0f32; 3];
            let mut colour: [Option<f32>; 4] = [None; 4];
            for p in &element.properties {
                if let Some(length) = p.length {
                    let n = values.next(length).ok_or(DAMAGED)?;
                    let face = element.name == "face"
                        && matches!(p.name.as_str(), "vertex_indices" | "vertex_index");
                    let mut corners = Vec::new();
                    for _ in 0..n as usize {
                        let v = values.next(p.kind).ok_or(DAMAGED)?;
                        if face {
                            if v < 0.0 || v >= count as f64 {
                                return Err("a face refers to a vertex that does not exist".into());
                            }
                            corners.push(v as u32);
                        }
                    }
                    if corners.len() > 2 {
                        if b.mesh.parts.is_empty() {
                            b.part(None);
                        }
                        b.polygon(&corners, 0, 0)?;
                    }
                    continue;
                }
                let v = values.next(p.kind).ok_or(DAMAGED)?;
                match p.name.as_str() {
                    "x" => position[0] = v as f32,
                    "y" => position[1] = v as f32,
                    "z" => position[2] = v as f32,
                    "red" | "r" => colour[0] = Some(srgb_to_linear((v / p.kind.full()) as f32)),
                    "green" | "g" => colour[1] = Some(srgb_to_linear((v / p.kind.full()) as f32)),
                    "blue" | "b" => colour[2] = Some(srgb_to_linear((v / p.kind.full()) as f32)),
                    "alpha" | "a" => colour[3] = Some((v / p.kind.full()) as f32),
                    _ => {}
                }
            }
            if element.name == "vertex" {
                b.vertex(position);
                count += 1;
                if let [Some(r), Some(g), Some(bl), a] = colour {
                    b.colour([r, g, bl, a.unwrap_or(1.0)]);
                }
            }
        }
    }
    b.mesh.units = "units";
    if b.mesh.triangles.is_empty() && count > 0 {
        return Err("the file is a point cloud: it has no faces".into());
    }
    Ok(b)
}
