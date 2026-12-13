//! The wildcard engine: `{a|b|c}` alternatives and `__bank__` references.
//!
//! - Alternatives may nest and may be empty; `{a}` always gives `a`.
//! - `__name__` draws an entry from the bank `name` (letters, digits, `_`, `-`, `.` and `/`); the
//!   entry is expanded again, so banks may use alternatives and other banks. A `__` that does not
//!   close a valid name stays literal text; an unknown bank is an error.
//! - `\{ \} \| \_ \\` write the character itself.
//! - Nesting (braces inside braces, bank inside bank) is limited to [`MAX_DEPTH`]; the number of draws
//!   and the output size are limited too, so a self-referencing bank ends in an error, not a hang.
//! - Every draw has its own ChaCha8 stream keyed by (seed, node path, draw number); draws are numbered in
//!   the order the text is read (outer first, left to right), so a result depends only on those three.

use crate::NodeError;
use crate::rng::{below, stream};
use std::sync::Arc;

pub const MAX_DEPTH: usize = 8;
const MAX_DRAWS: u64 = 4096;
const MAX_OUTPUT: usize = 1 << 20;
const ESCAPABLE: &[u8] = b"{}|_\\";

pub(crate) type BankFn<'a> = dyn Fn(&str) -> Result<Option<Arc<Vec<String>>>, NodeError> + 'a;

fn invalid(msg: impl Into<String>) -> NodeError {
    NodeError::Invalid(msg.into())
}

/// Expands `text` for one node. `banks` answers a bank name with its entries.
pub fn expand_wildcards(
    text: &str,
    seed: u64,
    node_path: &str,
    banks: &BankFn<'_>,
) -> Result<String, NodeError> {
    Expander {
        seed,
        node_path,
        banks,
        draws: 0,
    }
    .expand(text, 0)
}

struct Expander<'a> {
    seed: u64,
    node_path: &'a str,
    banks: &'a BankFn<'a>,
    draws: u64,
}

impl Expander<'_> {
    fn draw(&mut self, n: usize) -> Result<usize, NodeError> {
        if self.draws >= MAX_DRAWS {
            return Err(invalid(format!(
                "the wildcard needs more than {MAX_DRAWS} draws"
            )));
        }
        let mut rng = stream("wildcard", self.seed, self.node_path, self.draws);
        self.draws += 1;
        Ok(below(&mut rng, n))
    }

    fn expand(&mut self, text: &str, depth: usize) -> Result<String, NodeError> {
        if depth > MAX_DEPTH {
            return Err(invalid(format!(
                "wildcards nest deeper than {MAX_DEPTH} levels (a bank that refers to itself?)"
            )));
        }
        let b = text.as_bytes();
        let mut out = String::new();
        let mut i = 0;
        while i < b.len() {
            match b[i] {
                b'\\' if b.get(i + 1).is_some_and(|c| ESCAPABLE.contains(c)) => {
                    out.push(b[i + 1] as char);
                    i += 2;
                }
                b'{' => {
                    let end = closing_brace(text, i)?;
                    let alts = split_alternatives(&text[i + 1..end]);
                    let pick = self.draw(alts.len())?;
                    out.push_str(&self.expand(alts[pick], depth + 1)?);
                    i = end + 1;
                }
                b'_' => match bank_reference(text, i) {
                    Some((name, end)) => {
                        let entries = (self.banks)(name)?
                            .ok_or_else(|| invalid(format!("no wildcard bank named {name}")))?;
                        if entries.is_empty() {
                            return Err(invalid(format!("wildcard bank {name} has no entries")));
                        }
                        let pick = self.draw(entries.len())?;
                        out.push_str(&self.expand(&entries[pick], depth + 1)?);
                        i = end;
                    }
                    None => {
                        out.push('_');
                        i += 1;
                    }
                },
                _ => {
                    let start = i;
                    while i < b.len() && !matches!(b[i], b'\\' | b'{' | b'_') {
                        i += 1;
                    }
                    if i == start {
                        out.push('\\');
                        i += 1;
                    } else {
                        out.push_str(&text[start..i]);
                    }
                }
            }
            if out.len() > MAX_OUTPUT {
                return Err(invalid(format!(
                    "the wildcard text grows past {} KiB",
                    MAX_OUTPUT >> 10
                )));
            }
        }
        Ok(out)
    }
}

/// The index of the `}` closing the `{` at `open`.
fn closing_brace(text: &str, open: usize) -> Result<usize, NodeError> {
    let b = text.as_bytes();
    let (mut depth, mut i) = (0usize, open);
    while i < b.len() {
        match b[i] {
            b'\\' => i += 1,
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Ok(i);
                }
            }
            _ => {}
        }
        i += 1;
    }
    Err(invalid("a { has no closing }"))
}

/// The parts of `inner` between top-level `|`.
fn split_alternatives(inner: &str) -> Vec<&str> {
    let b = inner.as_bytes();
    let (mut parts, mut depth, mut start, mut i) = (Vec::new(), 0usize, 0, 0);
    while i < b.len() {
        match b[i] {
            b'\\' => i += 1,
            b'{' => depth += 1,
            b'}' => depth = depth.saturating_sub(1),
            b'|' if depth == 0 => {
                parts.push(&inner[start..i]);
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    parts.push(&inner[start..]);
    parts
}

/// `__name__` at `at`: the name and the index after the closing `__`.
fn bank_reference(text: &str, at: usize) -> Option<(&str, usize)> {
    let b = text.as_bytes();
    if b.get(at + 1) != Some(&b'_') {
        return None;
    }
    let start = at + 2;
    let mut j = start;
    while j < b.len()
        && (b[j].is_ascii_alphanumeric()
            || matches!(b[j], b'-' | b'.' | b'/')
            || (b[j] == b'_' && b.get(j + 1) != Some(&b'_')))
    {
        j += 1;
    }
    (j > start && b.get(j) == Some(&b'_') && b.get(j + 1) == Some(&b'_'))
        .then(|| (&text[start..j], j + 2))
}
