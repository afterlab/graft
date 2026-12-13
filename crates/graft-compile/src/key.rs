//! Merkle cache keys. Normative definition: `docs/contracts/core-api.md` §Cache keys.

use std::fmt;
use unicode_normalization::UnicodeNormalization;

/// blake3 over the canonical encoding of: tag, node type + version, the plugin's implementation
/// hash, each input (constant or upstream key + port) in name order, and model file hashes.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CacheKey(pub [u8; 32]);

impl fmt::Debug for CacheKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CacheKey({self})")
    }
}

impl fmt::Display for CacheKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for b in self.0 {
            write!(f, "{b:02x}")?;
        }
        Ok(())
    }
}

pub(crate) const CACHE_KEY_TAG: &[u8] = b"graft.ck.1";

/// [`canonical`] of a typed constant (its JSON form, `docs/contracts/types.md` §5).
pub fn canonical_const(value: &graft_types::ConstValue) -> Vec<u8> {
    canonical(&serde_json::to_value(value).expect("constants always serialise"))
}

/// Canonical msgpack of a JSON value: the byte form cache keys hash constants in.
///
/// - maps: keys NFC-normalised, then sorted by their UTF-8 bytes; map/array/str headers use the
///   smallest msgpack width;
/// - integers: the smallest width; non-negative values always use the unsigned family (positive
///   fixint, uint 8/16/32/64), negative values the signed family (negative fixint, int 8/16/32/64);
/// - floats: always float 64 (so `1.0` and `1.0f32` agree; `1` and `1.0` stay distinct — the
///   compiler interprets constants against the port type first, so a `Float` port always sees a float);
/// - strings: NFC-normalised UTF-8.
///
/// Equal JSON values (map order aside) give equal bytes; the encoding is valid msgpack.
pub fn canonical(value: &serde_json::Value) -> Vec<u8> {
    let mut out = Vec::new();
    encode(value, &mut out);
    out
}

fn encode(v: &serde_json::Value, out: &mut Vec<u8>) {
    use serde_json::Value as V;
    match v {
        V::Null => out.push(0xc0),
        V::Bool(b) => out.push(if *b { 0xc3 } else { 0xc2 }),
        V::Number(n) => match (n.as_u64(), n.as_i64()) {
            (Some(u), _) => uint(u, out),
            (None, Some(i)) => sint(i, out),
            _ => {
                out.push(0xcb);
                out.extend_from_slice(&n.as_f64().unwrap_or(f64::NAN).to_be_bytes());
            }
        },
        V::String(s) => string(s, out),
        V::Array(items) => {
            header(items.len(), [0x90, 0xdc, 0xdd], 15, out);
            items.iter().for_each(|i| encode(i, out));
        }
        V::Object(map) => {
            let mut entries: Vec<(String, &serde_json::Value)> =
                map.iter().map(|(k, v)| (k.nfc().collect(), v)).collect();
            entries.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
            header(entries.len(), [0x80, 0xde, 0xdf], 15, out);
            for (k, v) in entries {
                raw_str(&k, out);
                encode(v, out);
            }
        }
    }
}

fn uint(u: u64, out: &mut Vec<u8>) {
    match u {
        0..=0x7f => out.push(u as u8),
        0x80..=0xff => out.extend_from_slice(&[0xcc, u as u8]),
        0x100..=0xffff => {
            out.push(0xcd);
            out.extend_from_slice(&(u as u16).to_be_bytes());
        }
        0x1_0000..=0xffff_ffff => {
            out.push(0xce);
            out.extend_from_slice(&(u as u32).to_be_bytes());
        }
        _ => {
            out.push(0xcf);
            out.extend_from_slice(&u.to_be_bytes());
        }
    }
}

/// Negative integers only (non-negative ones go through [`uint`]).
fn sint(i: i64, out: &mut Vec<u8>) {
    if i >= -32 {
        out.push(i as i8 as u8);
    } else if i >= i64::from(i8::MIN) {
        out.extend_from_slice(&[0xd0, i as i8 as u8]);
    } else if i >= i64::from(i16::MIN) {
        out.push(0xd1);
        out.extend_from_slice(&(i as i16).to_be_bytes());
    } else if i >= i64::from(i32::MIN) {
        out.push(0xd2);
        out.extend_from_slice(&(i as i32).to_be_bytes());
    } else {
        out.push(0xd3);
        out.extend_from_slice(&i.to_be_bytes());
    }
}

fn string(s: &str, out: &mut Vec<u8>) {
    let nfc: String = s.nfc().collect();
    raw_str(&nfc, out);
}

fn raw_str(s: &str, out: &mut Vec<u8>) {
    let n = s.len();
    match n {
        0..=31 => out.push(0xa0 | n as u8),
        32..=0xff => out.extend_from_slice(&[0xd9, n as u8]),
        _ => header(n, [0, 0xda, 0xdb], 0, out),
    }
    out.extend_from_slice(s.as_bytes());
}

/// Length header: fix form up to `fix_max` (`fix_base | n`), else the 16- or 32-bit form.
fn header(n: usize, [fix_base, w16, w32]: [u8; 3], fix_max: usize, out: &mut Vec<u8>) {
    if n <= fix_max && fix_max > 0 {
        out.push(fix_base | n as u8);
    } else if let Ok(n) = u16::try_from(n) {
        out.push(w16);
        out.extend_from_slice(&n.to_be_bytes());
    } else {
        out.push(w32);
        out.extend_from_slice(&(n as u32).to_be_bytes());
    }
}
