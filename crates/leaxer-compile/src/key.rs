//! Merkle cache keys. Normative definition: `docs/contracts/core-api.md` §Cache keys.

use std::fmt;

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

pub const CACHE_KEY_TAG: &[u8] = b"leaxer.ck.1";

/// Canonical msgpack: map keys sorted, minimal-width integers, floats as f64, NFC strings.
pub fn canonical(value: &serde_json::Value) -> Vec<u8> {
    let _ = value;
    todo!("core lane: canonical encoding")
}
