//! The publishing nodes the app runs in-process (`docs/variables.md`): Variable, HTTP request and Upload to
//! object storage. They are Rust so a key never reaches plugin code: a Secret travels as a variable's name and
//! its value is read from the store the app installs ([`install`]) only at the moment of sending, to the
//! sites its "Only send to" names. Their specs are in the `graft.std` manifest; [`node`] gives their
//! implementations to the engine (`Runtime::set_rust_nodes`).
//!
//! - [`strip`]: PNG, JPEG and WebP without their metadata, pixels untouched.
//! - [`sigv4`]: AWS Signature Version 4.
//! - [`form`]: field rows, the multipart form and JSON bodies.

pub mod form;
pub mod http;
pub mod mime;
pub mod s3;
pub mod sigv4;
pub mod strip;
pub mod variable;
pub mod vars;

pub use vars::{
    MemoryVariables, Secret, VarKind, Variables, install, not_set, not_set_name, valid_name,
};

use graft_std::{RunFn, RustNode};
use graft_types::WorkerKind;
use std::{collections::BTreeMap, sync::LazyLock};

const IMPLS: &[(&str, RunFn)] = &[
    (graft_std::VARIABLE, variable::run),
    (graft_std::HTTP_REQUEST, http::run),
    (graft_std::OBJECT_UPLOAD, s3::run),
];

static TABLE: LazyLock<BTreeMap<&'static str, RustNode>> = LazyLock::new(|| {
    let manifest = graft_std::std_manifest();
    IMPLS
        .iter()
        .map(|&(entry, run)| {
            let spec = manifest
                .nodes
                .iter()
                .find(|n| {
                    n.implementations
                        .iter()
                        .any(|i| i.worker == WorkerKind::Rust && i.entry == entry)
                })
                .unwrap_or_else(|| panic!("the std manifest has no node for entry {entry}"));
            (
                entry,
                RustNode {
                    spec: spec.clone(),
                    run,
                    want: None,
                },
            )
        })
        .collect()
});

/// The implementation of a publishing node's entry id (for `Runtime::set_rust_nodes`).
pub fn node(entry: &str) -> Option<&'static RustNode> {
    TABLE.get(entry)
}

/// Standard Base64 with padding.
pub fn base64(data: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for c in data.chunks(3) {
        let n = (u32::from(c[0]) << 16)
            | (u32::from(*c.get(1).unwrap_or(&0)) << 8)
            | u32::from(*c.get(2).unwrap_or(&0));
        for i in 0..4 {
            if i <= c.len() {
                out.push(T[(n >> (18 - 6 * i)) as usize & 63] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn base64_matches_rfc_4648() {
        for (i, o) in [
            ("", ""),
            ("f", "Zg=="),
            ("fo", "Zm8="),
            ("foo", "Zm9v"),
            ("foobar", "Zm9vYmFy"),
        ] {
            assert_eq!(super::base64(i.as_bytes()), o);
        }
    }

    #[test]
    fn every_publishing_entry_has_an_implementation() {
        for e in [
            graft_std::VARIABLE,
            graft_std::HTTP_REQUEST,
            graft_std::OBJECT_UPLOAD,
        ] {
            assert!(super::node(e).is_some(), "{e}");
        }
    }
}
