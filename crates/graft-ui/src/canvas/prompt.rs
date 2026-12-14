//! Prompt text: weight highlighting and wrapping. `(word:1.2)` and `(word)` raise the weight,
//! `[word]` lowers it, `<tag:...>` is a tag, and nesting multiplies. The highlighted text is what
//! a prompt field shows while it is not being edited; the same wrap estimate sizes the field.

use gpui_kit::*;
use graft_tokens::{self as tk, ColorRole, TypeRole};
use std::ops::Range;

/// What a stretch of a prompt is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mark {
    /// Weight above 1.
    Up,
    /// Weight below 1.
    Down,
    /// An angle-bracket tag (`<lora:name:0.8>`).
    Tag,
}

/// The default weight one level of `(` `)` or `[` `]` applies.
const STEP: f32 = 1.1;

/// One matching bracket pair. `close` is the index after the closing bracket; `body_end` is where the
/// text ends and an explicit `:weight` begins (`close - 1` when there is none).
struct Pair {
    open: usize,
    close: usize,
    kind: char,
    weight: f32,
    body_end: usize,
}

fn pairs(text: &str) -> Vec<Pair> {
    let mut stack: Vec<(usize, char)> = Vec::new();
    let mut out = Vec::new();
    let mut escaped = false;
    for (i, c) in text.char_indices() {
        if std::mem::take(&mut escaped) {
            continue;
        }
        match c {
            '\\' => escaped = true,
            '(' | '[' | '<' => stack.push((i, c)),
            ')' | ']' | '>' => {
                let want = match c {
                    ')' => '(',
                    ']' => '[',
                    _ => '<',
                };
                if let Some(at) = stack.iter().rposition(|(_, o)| *o == want) {
                    let (open, kind) = stack.remove(at);
                    stack.truncate(at);
                    let inner = &text[open + 1..i];
                    let explicit = if kind == '(' { explicit(inner) } else { None };
                    let weight = match kind {
                        '(' => explicit.unwrap_or(STEP),
                        '[' => 1.0 / STEP,
                        _ => 1.0,
                    };
                    let body_end = match (explicit, inner.rsplit_once(':')) {
                        (Some(_), Some((head, _))) => open + 1 + head.len(),
                        _ => i,
                    };
                    out.push(Pair { open, close: i + 1, kind, weight, body_end });
                }
            }
            _ => {}
        }
    }
    out
}

/// `1.2` in `word:1.2`.
fn explicit(inner: &str) -> Option<f32> {
    let (_, tail) = inner.rsplit_once(':')?;
    tail.trim().parse().ok().filter(|w: &f32| w.is_finite() && *w > 0.0)
}

/// Non-overlapping marked ranges of `text` (byte ranges, in order).
pub fn marks(text: &str) -> Vec<(Range<usize>, Mark)> {
    let pairs = pairs(text);
    let mut weight = vec![1.0f32; text.len()];
    let mut tag = vec![false; text.len()];
    for p in &pairs {
        if p.kind == '<' {
            tag[p.open..p.close].iter_mut().for_each(|t| *t = true);
        } else {
            weight[p.open..p.close].iter_mut().for_each(|x| *x *= p.weight);
        }
    }
    let mark_at = |i: usize| -> Option<Mark> {
        if tag[i] {
            Some(Mark::Tag)
        } else if weight[i] > 1.001 {
            Some(Mark::Up)
        } else if weight[i] < 0.999 {
            Some(Mark::Down)
        } else {
            None
        }
    };
    let mut out: Vec<(Range<usize>, Mark)> = Vec::new();
    for (i, c) in text.char_indices() {
        let Some(m) = mark_at(i) else { continue };
        match out.last_mut() {
            Some((r, last)) if *last == m && r.end == i => r.end = i + c.len_utf8(),
            _ => out.push((i..i + c.len_utf8(), m)),
        }
    }
    out
}

/// Tokens per chunk CLIP-based encoders pack a prompt into (BOS and EOS take the other two of 77).
pub const CLIP_CHUNK: usize = 75;

/// The weight step of Ctrl+Up / Ctrl+Down.
const NUDGE: f32 = 0.1;
const WEIGHT_MIN: f32 = 0.1;
const WEIGHT_MAX: f32 = 2.0;

fn round1(w: f32) -> f32 {
    (w * 10.0).round() / 10.0
}

/// Start and end (byte offsets) of the word around `at`: letters, digits and the characters inside a
/// token like `well-lit`; whitespace, commas, brackets and `:` end it.
fn word_at(text: &str, at: usize) -> Range<usize> {
    let stop = |c: char| c.is_whitespace() || matches!(c, ',' | '(' | ')' | '[' | ']' | '<' | '>' | ':' | '|');
    let start = text[..at].char_indices().rev().take_while(|(_, c)| !stop(*c)).last().map_or(at, |(i, _)| i);
    let end = text[at..].char_indices().find(|(_, c)| stop(*c)).map_or(text.len(), |(i, _)| at + i);
    start..end
}

/// Ctrl+Up (`up`) or Ctrl+Down on the selection (or the word at the cursor): wraps it as
/// `(text:1.1)` / `(text:0.9)`, steps the weight of a `(text)` or `(text:w)` group the selection or
/// cursor is in by 0.1, and unwraps at 1.0. Returns the byte range to replace, its replacement and the
/// range to select afterwards (the body, so the next press continues); `None` when there is nothing
/// to weigh.
pub fn reweight(text: &str, sel: Range<usize>, up: bool) -> Option<(Range<usize>, String, Range<usize>)> {
    if sel.end > text.len() || !text.is_char_boundary(sel.start) || !text.is_char_boundary(sel.end) {
        return None;
    }
    let delta = if up { NUDGE } else { -NUDGE };
    // The innermost "(" group holding the selection: its body, the body plus brackets, or a cursor inside.
    let group = pairs(text)
        .into_iter()
        .filter(|p| p.kind == '(')
        .filter(|p| {
            let whole = sel.start == p.open && sel.end == p.close;
            let body = sel.start > p.open && sel.end <= p.body_end;
            whole || body
        })
        .min_by_key(|p| p.close - p.open);
    if let Some(p) = group {
        let weight = round1((p.weight + delta).clamp(WEIGHT_MIN, WEIGHT_MAX));
        let body = &text[p.open + 1..p.body_end];
        let (replacement, inner) = if (weight - 1.0).abs() < 0.05 {
            (body.to_owned(), 0..body.len())
        } else {
            (format!("({body}:{weight:.1})"), 1..1 + body.len())
        };
        let shift = p.open;
        return Some((p.open..p.close, replacement, shift + inner.start..shift + inner.end));
    }
    let range = if sel.is_empty() { word_at(text, sel.start) } else { sel };
    let chosen = &text[range.clone()];
    if chosen.trim().is_empty() {
        return None;
    }
    let (lead, tail) = (chosen.len() - chosen.trim_start().len(), chosen.trim_end().len());
    let range = range.start + lead..range.start + tail;
    let weight = round1((1.0 + delta).clamp(WEIGHT_MIN, WEIGHT_MAX));
    let body = &text[range.clone()];
    Some((range.clone(), format!("({body}:{weight:.1})"), range.start + 1..range.start + 1 + body.len()))
}

/// What the syntax looks like it needs, or `None` when every `(` and `[` is matched.
pub fn syntax_hint(text: &str) -> Option<&'static str> {
    let mut stack: Vec<char> = Vec::new();
    let mut escaped = false;
    for c in text.chars() {
        if std::mem::take(&mut escaped) {
            continue;
        }
        match c {
            '\\' => escaped = true,
            '(' | '[' => stack.push(c),
            ')' if stack.last() == Some(&'(') => {
                stack.pop();
            }
            ']' if stack.last() == Some(&'[') => {
                stack.pop();
            }
            ')' => return Some("Unmatched )"),
            ']' => return Some("Unmatched ]"),
            _ => {}
        }
    }
    match stack.last() {
        Some('(') => Some("Unclosed ("),
        Some(_) => Some("Unclosed ["),
        None => None,
    }
}

/// The prompt as the text encoder receives it: no weight markup, no `<tag:…>` and no `BREAK`
/// (the Python `parse_prompt` rules; an escaped bracket stays literal).
pub fn plain_text(text: &str) -> String {
    let tags: Vec<Range<usize>> = pairs(text).into_iter().filter(|p| p.kind == '<').map(|p| p.open..p.close).collect();
    let mut stack: Vec<char> = Vec::new();
    let mut out = String::new();
    let mut chars = text.char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        if tags.iter().any(|t| t.contains(&i)) {
            continue;
        }
        match c {
            '\\' => match chars.next() {
                Some((_, next)) => out.push(next),
                None => out.push(c),
            },
            '(' | '[' => stack.push(c),
            ':' if stack.last() == Some(&'(') => match explicit_weight_len(&text[i..]) {
                Some(n) => {
                    stack.pop();
                    while chars.peek().is_some_and(|(j, _)| *j < i + n) {
                        chars.next();
                    }
                }
                None => out.push(c),
            },
            ')' if stack.last() == Some(&'(') => {
                stack.pop();
            }
            ']' if stack.last() == Some(&'[') => {
                stack.pop();
            }
            _ => out.push(c),
        }
    }
    out.split_whitespace().filter(|w| *w != "BREAK").collect::<Vec<_>>().join(" ")
}

/// Bytes of `:  1.2 )` at the start of `s` (the explicit weight that closes a group), if it is one.
fn explicit_weight_len(s: &str) -> Option<usize> {
    let rest = s.strip_prefix(':')?.trim_start();
    let digits = rest.find(|c: char| !(c.is_ascii_digit() || c == '.' || c == '+' || c == '-')).unwrap_or(rest.len());
    if digits == 0 || rest[..digits].parse::<f32>().is_err() {
        return None;
    }
    let after = rest[digits..].trim_start();
    after.starts_with(')').then(|| s.len() - after.len() + 1)
}

/// Tokens CLIP's tokenizer makes of the prompt (no BOS/EOS): lower-cased, split like its regex
/// (contractions, letter runs, single digits, punctuation runs), byte-level BPE with the merge table
/// of the bundled CLIP-L tokenizer, which SD 1.5, SDXL and FLUX.1 share.
pub fn clip_token_count(text: &str) -> usize {
    use std::cell::RefCell;
    thread_local! {
        static LAST: RefCell<(String, usize)> = const { RefCell::new((String::new(), 0)) };
    }
    let plain = plain_text(text);
    if let Some(n) = LAST.with(|l| (l.borrow().0 == plain).then(|| l.borrow().1)) {
        return n;
    }
    let n = clip_pieces(&plain).iter().map(|w| bpe_len(w)).sum();
    LAST.with(|l| *l.borrow_mut() = (plain, n));
    n
}

/// The pre-tokenized pieces of CLIP's regex over the lower-cased text.
fn clip_pieces(text: &str) -> Vec<String> {
    let text = text.to_lowercase();
    let chars: Vec<char> = text.chars().collect();
    let word = |c: char| c.is_alphabetic();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        let start = i;
        if c == '\'' {
            let rest: String = chars[i + 1..].iter().take(2).collect();
            let take = ["re", "ve", "ll"].iter().find(|s| rest.starts_with(**s)).map(|s| s.len()).or_else(|| matches!(rest.chars().next(), Some('s' | 't' | 'm' | 'd')).then_some(1));
            if let Some(n) = take {
                i += 1 + n;
                out.push(chars[start..i].iter().collect());
                continue;
            }
        }
        if word(c) {
            while i < chars.len() && word(chars[i]) {
                i += 1;
            }
        } else if c.is_numeric() {
            i += 1;
        } else {
            while i < chars.len() && !chars[i].is_whitespace() && !word(chars[i]) && !chars[i].is_numeric() {
                i += 1;
            }
        }
        out.push(chars[start..i].iter().collect());
    }
    out
}

/// GPT-2's byte-to-unicode table.
fn byte_char(b: u8) -> char {
    let printable = |b: u8| (b'!'..=b'~').contains(&b) || (0xA1..=0xAC).contains(&b) || (0xAE..=0xFF).contains(&b);
    if printable(b) {
        return b as char;
    }
    let before = (0..b).filter(|x| !printable(*x)).count() as u32;
    char::from_u32(256 + before).unwrap_or('?')
}

fn merge_ranks() -> &'static std::collections::HashMap<(&'static str, &'static str), usize> {
    static RANKS: std::sync::OnceLock<std::collections::HashMap<(&'static str, &'static str), usize>> = std::sync::OnceLock::new();
    RANKS.get_or_init(|| {
        const MERGES: &str = include_str!("../../../../python/plugins/graft-core-nodes/src/graft_core/configs/clip-l/tokenizer/merges.txt");
        MERGES.lines().skip(1).filter_map(|l| l.split_once(' ')).enumerate().map(|(rank, pair)| (pair, rank)).collect()
    })
}

/// Number of BPE tokens one pre-tokenized piece becomes.
fn bpe_len(piece: &str) -> usize {
    let ranks = merge_ranks();
    let mut symbols: Vec<String> = piece.bytes().map(|b| byte_char(b).to_string()).collect();
    if let Some(last) = symbols.last_mut() {
        last.push_str("</w>");
    }
    loop {
        let best = (0..symbols.len().saturating_sub(1))
            .filter_map(|i| ranks.get(&(symbols[i].as_str(), symbols[i + 1].as_str())).map(|r| (*r, i)))
            .min();
        let Some((_, at)) = best else { break };
        let merged = format!("{}{}", symbols[at], symbols[at + 1]);
        symbols.splice(at..at + 2, [merged]);
    }
    symbols.len()
}

/// The ink of a mark.
pub fn mark_color(mark: Mark) -> Hsla {
    match mark {
        Mark::Up => crate::theme::color(tk::canvas::WEIGHT_UP),
        Mark::Down => crate::theme::color(tk::canvas::WEIGHT_DOWN),
        Mark::Tag => crate::theme::color(ColorRole::Label(5)),
    }
}

/// The text with its weight marks as highlights, to draw with `StyledText`.
pub fn highlights(text: &str) -> Vec<(Range<usize>, HighlightStyle)> {
    marks(text)
        .into_iter()
        .map(|(range, mark)| {
            let strong = matches!(mark, Mark::Up);
            let weight = strong.then(|| FontWeight(f32::from(tk::font(TypeRole::UiSmallStrong).weight)));
            (range, HighlightStyle { color: Some(mark_color(mark)), font_weight: weight, ..HighlightStyle::default() })
        })
        .collect()
}

/// The text broken into lines of at most `per_line` characters (words stay whole unless one is
/// longer than a line); paragraph breaks are kept.
pub fn wrap(text: &str, per_line: usize) -> Vec<String> {
    let per_line = per_line.max(1);
    let mut lines = Vec::new();
    for paragraph in text.split('\n') {
        let mut line = String::new();
        let mut used = 0;
        for word in paragraph.split_whitespace() {
            let mut word = word.to_owned();
            let mut w = word.chars().count();
            if used > 0 && used + 1 + w > per_line {
                lines.push(std::mem::take(&mut line));
                used = 0;
            }
            while w > per_line {
                let head: String = word.chars().take(per_line).collect();
                lines.push(head);
                word = word.chars().skip(per_line).collect();
                w -= per_line;
            }
            if used > 0 {
                line.push(' ');
                used += 1;
            }
            line.push_str(&word);
            used += w;
        }
        lines.push(line);
    }
    lines
}
