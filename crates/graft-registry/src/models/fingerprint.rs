//! A short, name-free description of an unrecognised file: tensor count, dominant dtype and the two
//! most common tensor-name patterns (digit runs collapsed). Shown as the "unsupported" reason.

use super::Header;
use std::collections::BTreeMap;

pub fn fingerprint(h: &Header) -> String {
    if let Some(g) = &h.gguf {
        let arch = g.architecture.as_deref().unwrap_or("unknown");
        return format!("GGUF architecture {arch}, {} tensors", h.tensors.len());
    }
    let mut patterns: BTreeMap<String, usize> = BTreeMap::new();
    for name in h.tensors.keys() {
        *patterns.entry(collapse_digits(name)).or_default() += 1;
    }
    let mut ranked: Vec<_> = patterns.into_iter().collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let top: Vec<String> = ranked.into_iter().take(2).map(|(p, _)| p).collect();
    let dtype = h.dominant_dtype().unwrap_or_else(|| "no tensors".into());
    format!(
        "{} tensors, {dtype}; keys like {}",
        h.tensors.len(),
        top.join(", ")
    )
}

/// `blocks.12.attn.3.weight` becomes `blocks.N.attn.N.weight`.
fn collapse_digits(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_digits = false;
    for c in s.chars() {
        if c.is_ascii_digit() {
            if !in_digits {
                out.push('N');
            }
            in_digits = true;
        } else {
            in_digits = false;
            out.push(c);
        }
    }
    out
}
