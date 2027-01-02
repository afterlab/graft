//! Cache-key computation (`docs/contracts/core-api.md` §6) over the canonical encoding in `key.rs`.
//! Every field is self-delimiting (msgpack strings, tagged inputs), so distinct inputs never collide.

use crate::{CACHE_KEY_TAG, CacheKey, IdempotencyKey, NodePath, canonical};
use graft_types::{PortName, Sha256};
use serde_json::Value;
use std::collections::BTreeMap;

/// One input as the key sees it.
#[derive(Clone, Debug)]
pub(crate) enum KeyIn {
    /// Canonical bytes of the constant interpreted against the port type.
    Const(Vec<u8>),
    /// The upstream node's key and the port read.
    Link(CacheKey, PortName),
    /// A region parameter (resolved per element or iteration at run time).
    Param(PortName),
}

fn text(h: &mut blake3::Hasher, s: &str) {
    h.update(&canonical(&Value::String(s.to_owned())));
}

fn inputs(h: &mut blake3::Hasher, inputs: &BTreeMap<PortName, KeyIn>) {
    for (port, k) in inputs {
        text(h, port.as_str());
        match k {
            KeyIn::Const(bytes) => {
                h.update(&[0x00]);
                h.update(bytes);
            }
            KeyIn::Link(key, out) => {
                h.update(&[0x01]);
                h.update(&key.0);
                text(h, out.as_str());
            }
            KeyIn::Param(name) => {
                h.update(&[0x02]);
                text(h, name.as_str());
            }
        }
    }
}

/// `blake3("graft.ck.1" ‖ type id ‖ impl hash ‖ inputs in name order ‖ model file hashes)`.
pub(crate) fn node_key(
    type_id: &str,
    impl_hash: &str,
    ins: &BTreeMap<PortName, KeyIn>,
    models: &[Sha256],
) -> CacheKey {
    let mut h = blake3::Hasher::new();
    h.update(CACHE_KEY_TAG);
    text(&mut h, type_id);
    text(&mut h, impl_hash);
    inputs(&mut h, ins);
    h.update(&[0xff]);
    for m in models {
        text(&mut h, m.as_str());
    }
    CacheKey(*h.finalize().as_bytes())
}

/// The hash of each of these inputs by itself.
pub(crate) fn sources<'a>(
    ins: impl IntoIterator<Item = (&'a PortName, &'a KeyIn)>,
) -> BTreeMap<PortName, CacheKey> {
    let hash = |port: &PortName, from: &KeyIn| {
        let mut h = blake3::Hasher::new();
        inputs(&mut h, &BTreeMap::from([(port.clone(), from.clone())]));
        CacheKey(*h.finalize().as_bytes())
    };
    let ins = ins.into_iter();
    ins.map(|(port, from)| (port.clone(), hash(port, from)))
        .collect()
}

/// A region node: its kind and settings, the digest of each body, and its outer inputs.
pub(crate) fn region_key(
    type_id: &str,
    impl_hash: &str,
    settings: &Value,
    bodies: &[CacheKey],
    ins: &BTreeMap<PortName, KeyIn>,
) -> CacheKey {
    let mut h = blake3::Hasher::new();
    h.update(CACHE_KEY_TAG);
    text(&mut h, "region");
    text(&mut h, type_id);
    text(&mut h, impl_hash);
    h.update(&canonical(settings));
    for b in bodies {
        h.update(&b.0);
    }
    inputs(&mut h, ins);
    CacheKey(*h.finalize().as_bytes())
}

/// The digest of a body: its node hashes in order, the outputs it hands back and those no node makes.
pub(crate) fn body_digest(
    hashes: &[CacheKey],
    outputs: &[(Option<PortName>, usize, PortName)],
    given: &BTreeMap<PortName, KeyIn>,
) -> CacheKey {
    let mut h = blake3::Hasher::new();
    h.update(b"graft.body.1");
    for k in hashes {
        h.update(&k.0);
    }
    for (name, node, port) in outputs {
        text(&mut h, name.as_ref().map_or("", |n| n.as_str()));
        h.update(&(*node as u64).to_le_bytes());
        text(&mut h, port.as_str());
    }
    if !given.is_empty() {
        text(&mut h, "given");
        inputs(&mut h, given);
    }
    CacheKey(*h.finalize().as_bytes())
}

/// The key of one element (or iteration, or attempt) of a region body node:
/// `blake3(region key ‖ element index ‖ element key)`.
pub fn element_key(region: &CacheKey, index: u64, element: &CacheKey) -> CacheKey {
    let mut h = blake3::Hasher::new();
    h.update(&region.0);
    h.update(&index.to_le_bytes());
    h.update(&element.0);
    CacheKey(*h.finalize().as_bytes())
}

/// `blake3(graph id ‖ node path ‖ the node's input key)`, for the effects ledger.
pub(crate) fn idempotency(graph: &str, path: &NodePath, key: &CacheKey) -> IdempotencyKey {
    let mut h = blake3::Hasher::new();
    text(&mut h, graph);
    text(&mut h, &path.0);
    h.update(&key.0);
    IdempotencyKey(h.finalize().to_hex().to_string())
}
