//! Deterministic randomness: one ChaCha8 stream per draw, keyed by (domain, seed, node path,
//! occurrence), so the same graph and seed always give the same text and unrelated draws never share
//! a stream.

use rand_chacha::{
    rand_core::{RngCore, SeedableRng},
    ChaCha8Rng,
};
use sha2::{Digest, Sha256};

pub(crate) fn stream(domain: &str, seed: u64, node_path: &str, occurrence: u64) -> ChaCha8Rng {
    let mut h = Sha256::new();
    h.update(b"leaxer.rng.1");
    for part in [domain.as_bytes(), node_path.as_bytes()] {
        h.update((part.len() as u64).to_le_bytes());
        h.update(part);
    }
    h.update(seed.to_le_bytes());
    h.update(occurrence.to_le_bytes());
    ChaCha8Rng::from_seed(h.finalize().into())
}

/// Uniform in `0..n` (`n > 0`) by rejection, so the result does not depend on a library's sampling
/// algorithm and stays reproducible across versions.
pub(crate) fn below(rng: &mut ChaCha8Rng, n: usize) -> usize {
    let n = n as u64;
    let limit = u64::MAX - u64::MAX % n;
    loop {
        let x = rng.next_u64();
        if x < limit {
            return (x % n) as usize;
        }
    }
}
