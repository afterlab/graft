//! Prompt text: weight highlighting and wrapping. `(word:1.2)` and `(word)` raise the weight,
//! `[word]` lowers it, `<tag:...>` is a tag, and nesting multiplies. The highlighted text is what
//! a prompt field shows while it is not being edited; the same wrap estimate sizes the field.

use gpui_kit::*;
use graft_tokens::{self as tk, ColorRole, TypeRole};
use graft_types::asset_names::{KnownNames, find_names};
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
pub fn reweight(text: &str, sel: Range<usize>, up: bool, names: &KnownNames) -> Option<(Range<usize>, String, Range<usize>)> {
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
    // "@mira.face" is one word, and the full stop behind it is none of it.
    let named = || find_names(text, names).into_iter().map(|n| n.range).find(|r| r.start <= sel.start && sel.start <= r.end);
    let range = if sel.is_empty() { named().unwrap_or_else(|| word_at(text, sel.start)) } else { sel };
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

/// The names of assets in the text, coloured and with a line under them; those of `wrong` have a problem. `\@mira` and
/// words that are no name stay as they are.
pub fn name_highlights(text: &str, names: &KnownNames, wrong: &[SharedString]) -> Vec<(Range<usize>, HighlightStyle)> {
    let style = |bad: bool| {
        let ink = crate::theme::color(if bad { tk::canvas::NAME_PROBLEM_ROLE } else { tk::canvas::NAME_ROLE });
        HighlightStyle {
            // No other weight: a field would have to measure the whole text again with each key.
            color: Some(ink),
            underline: Some(UnderlineStyle { thickness: px(tk::size(tk::Size::Hairline)), color: Some(ink), wavy: bad }),
            ..HighlightStyle::default()
        }
    };
    let all = find_names(text, names).into_iter().filter(|n| !n.escaped);
    all.map(|n| (n.range, style(wrong.iter().any(|w| *w == n.name)))).collect()
}

/// The text with its weights and names as highlights, to draw with `StyledText`.
pub fn highlights(text: &str, names: &KnownNames, wrong: &[SharedString]) -> Vec<(Range<usize>, HighlightStyle)> {
    let names = name_highlights(text, names, wrong);
    if names.is_empty() {
        return weight_highlights(text);
    }
    combine_highlights(weight_highlights(text), names).collect()
}

fn weight_highlights(text: &str) -> Vec<(Range<usize>, HighlightStyle)> {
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


// ---- Completion (AC): `embedding:`, `__bank__` wildcards and LoRA names ----

/// What a completion inserts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Complete {
    /// `embedding:name`.
    Embedding,
    /// `__bank__`.
    Wildcard,
    /// `<lora:name:1>` (typed as `<lora:` or `<lyco:`) and the LoRA's trigger words.
    LoraTag,
    /// A plain word that starts a LoRA's name: the same tag and trigger words.
    LoraName,
    /// `@name` or `@name.file` of an asset.
    Asset,
}

/// The completion the text at the cursor asks for: the kind, the byte range a pick replaces and what
/// was typed so far (the query).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Completion {
    pub kind: Complete,
    pub replace: Range<usize>,
    pub query: String,
    /// A LoRA tag that already has its `:weight>` after the name: a pick only puts the name in.
    pub keeps_weight: bool,
}

/// Shortest plain word that offers LoRA names.
const LORA_WORD_MIN: usize = 3;

fn word_stop(c: char) -> bool {
    c.is_whitespace() || matches!(c, ',' | '(' | ')' | '[' | ']' | '<' | '>' | '|' | '{' | '}' | '"')
}

fn starts_with_ci(text: &str, prefix: &str) -> bool {
    text.len() >= prefix.len() && text.is_char_boundary(prefix.len()) && text[..prefix.len()].eq_ignore_ascii_case(prefix)
}

/// The completion at byte offset `cursor` of `text`, if the text before it is one: an open
/// `<lora:` tag, an `embedding:` word, a word starting with `__`, or a plain word of three or more
/// letters (LoRA names). The cursor must end the word (a pick does not split a word).
pub fn completion_at(text: &str, cursor: usize) -> Option<Completion> {
    if cursor > text.len() || !text.is_char_boundary(cursor) {
        return None;
    }
    if let Some(at) = graft_types::asset_names::name_typed(text, cursor) {
        return Some(Completion { kind: Complete::Asset, replace: at..cursor, query: text[at + 1..cursor].to_owned(), keeps_weight: false });
    }
    let before = &text[..cursor];
    let after = &text[cursor..];
    // An open angle-bracket tag: `<lora:na|`.
    if let Some(lt) = before.rfind('<').filter(|lt| !before[*lt..].contains('>')) {
        let tag = &before[lt + 1..];
        let head = ["lora:", "lyco:"].into_iter().find(|p| starts_with_ci(tag, p))?;
        let typed = &tag[head.len()..];
        if typed.contains(':') || typed.contains(char::is_whitespace) {
            return None;
        }
        let tail = after.char_indices().find(|(_, c)| matches!(c, ':' | '>' | ',') || c.is_whitespace()).map_or(after.len(), |(i, _)| i);
        let rest = &after[tail..];
        let keeps_weight = rest.starts_with(':');
        let end = cursor + tail + usize::from(!keeps_weight && rest.starts_with('>'));
        return Some(Completion { kind: Complete::LoraTag, replace: lt..end, query: typed.to_owned(), keeps_weight });
    }
    // The cursor must end the word.
    if after.chars().next().is_some_and(|c| !word_stop(c) && c != ':') {
        return None;
    }
    let start = before.char_indices().rev().take_while(|(_, c)| !word_stop(*c)).last().map_or(cursor, |(i, _)| i);
    let word = &text[start..cursor];
    if starts_with_ci(word, "embedding:") {
        let typed = &word["embedding:".len()..];
        return Some(Completion { kind: Complete::Embedding, replace: start..cursor, query: typed.to_owned(), keeps_weight: false });
    }
    if let Some(typed) = word.strip_prefix("__") {
        if typed.contains("__") {
            return None;
        }
        return Some(Completion { kind: Complete::Wildcard, replace: start..cursor, query: typed.to_owned(), keeps_weight: false });
    }
    // A plain word (a weight like `word:1.2` or a number is not one).
    let plain = word.chars().all(|c| c.is_alphanumeric() || matches!(c, '_' | '-' | '.'));
    if plain && word.chars().count() >= LORA_WORD_MIN && word.chars().next().is_some_and(char::is_alphabetic) {
        return Some(Completion { kind: Complete::LoraName, replace: start..cursor, query: word.to_owned(), keeps_weight: false });
    }
    None
}

/// How well `query` matches `name` (higher is better), case-insensitive: every query character in
/// order (a fuzzy subsequence), with bonuses for a prefix, runs of adjacent characters and matches at
/// the start of a name part (after `/`, `_`, `-`, `.`, a space or a lower-to-upper case change).
/// `None` when the characters are not all there; an empty query matches everything equally.
pub fn fuzzy_score(query: &str, name: &str) -> Option<i32> {
    let q: Vec<char> = query.chars().flat_map(char::to_lowercase).collect();
    if q.is_empty() {
        return Some(0);
    }
    let n: Vec<char> = name.chars().collect();
    let lower: Vec<char> = n.iter().map(|c| c.to_lowercase().next().unwrap_or(*c)).collect();
    let part_start = |i: usize| i == 0 || matches!(n[i - 1], '/' | '_' | '-' | '.' | ' ') || (n[i - 1].is_lowercase() && n[i].is_uppercase());
    let mut score = 0;
    let mut qi = 0;
    let mut last: Option<usize> = None;
    for (i, c) in lower.iter().enumerate() {
        if qi == q.len() {
            break;
        }
        if *c != q[qi] {
            continue;
        }
        score += 1;
        if last.is_some_and(|l| l + 1 == i) {
            score += 4;
        }
        if part_start(i) {
            score += 6;
        }
        last = Some(i);
        qi += 1;
    }
    if qi < q.len() {
        return None;
    }
    if lower.starts_with(&q) {
        score += 20;
    }
    // Shorter names first among equal matches.
    Some(score * 64 - n.len().min(63) as i32)
}

/// Whether `query` starts `name` or one of its parts (the plain-word LoRA case: a typed word offers
/// only names it begins, so ordinary words rarely open the list).
pub fn starts_part(query: &str, name: &str) -> bool {
    let q = query.to_lowercase();
    let lower = name.to_lowercase();
    lower.starts_with(&q) || lower.match_indices(['_', '-', '.', ' ', '/']).any(|(i, _)| lower[i + 1..].starts_with(&q))
}

/// The names that match `query`, best first, at most `limit` (indices into `names`).
pub fn rank<'a>(query: &str, names: impl IntoIterator<Item = &'a str>, limit: usize) -> Vec<usize> {
    let mut scored: Vec<(i32, usize)> = names.into_iter().enumerate().filter_map(|(i, n)| fuzzy_score(query, n).map(|s| (s, i))).collect();
    scored.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    scored.into_iter().take(limit).map(|(_, i)| i).collect()
}

/// The text a pick puts in place of the completion's range: `embedding:name`, `__name__`, or
/// `<lora:name:1>` followed by the LoRA's trigger words (`, `-separated; those already in the prompt
/// are left out). A tag that keeps its weight gets only `<lora:name`.
pub fn insertion(c: &Completion, name: &str, words: &[String], prompt: &str) -> String {
    match c.kind {
        Complete::Embedding => format!("embedding:{name}"),
        Complete::Wildcard => format!("__{name}__"),
        Complete::Asset => name.to_owned(),
        Complete::LoraTag if c.keeps_weight => format!("<lora:{name}"),
        Complete::LoraTag | Complete::LoraName => {
            let have = prompt.to_lowercase();
            let new: Vec<&str> = words.iter().map(|w| w.trim()).filter(|w| !w.is_empty() && !have.contains(&w.to_lowercase())).collect();
            if new.is_empty() { format!("<lora:{name}:1>") } else { format!("<lora:{name}:1>, {}", new.join(", ")) }
        }
    }
}

/// A file's name without its folder or extension: what `embedding:` and `<lora:` refer to.
pub fn file_stem(name: &str) -> &str {
    let leaf = name.rsplit(['/', '\\']).next().unwrap_or(name);
    leaf.rsplit_once('.').filter(|(stem, _)| !stem.is_empty()).map_or(leaf, |(stem, _)| stem)
}

/// Most bank files listed per folder, and how deep subfolders are read.
const MAX_BANK_FILES: usize = 5000;
const MAX_BANK_DEPTH: usize = 6;

/// Bank names (`a/b` for `a/b.txt`) of the `.txt` files under `dir`, added to `out`; hidden files and
/// folders are skipped.
pub fn bank_names(dir: &std::path::Path, out: &mut Vec<String>) {
    fn walk(root: &std::path::Path, dir: &std::path::Path, depth: usize, out: &mut Vec<String>, seen: &mut usize) {
        let Ok(entries) = std::fs::read_dir(dir) else { return };
        for e in entries.flatten() {
            if *seen >= MAX_BANK_FILES {
                return;
            }
            if e.file_name().to_string_lossy().starts_with('.') {
                continue;
            }
            let path = e.path();
            let Ok(kind) = e.file_type() else { continue };
            if kind.is_dir() {
                if depth < MAX_BANK_DEPTH {
                    walk(root, &path, depth + 1, out, seen);
                }
            } else if path.extension().is_some_and(|x| x.eq_ignore_ascii_case("txt")) {
                let Ok(rel) = path.strip_prefix(root) else { continue };
                let name = rel.with_extension("").components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect::<Vec<_>>().join("/");
                *seen += 1;
                if !out.contains(&name) {
                    out.push(name);
                }
            }
        }
    }
    walk(dir, dir, 0, out, &mut 0);
}

/// One thing a completion can insert.
#[derive(Clone, Debug)]
pub struct Candidate {
    /// What the list shows and the query matches: a LoRA's or embedding's file name without the
    /// extension, a bank's name.
    pub name: String,
    /// The model file (previews and trigger words); none for banks.
    pub path: Option<std::path::PathBuf>,
}

/// What the completions of one canvas draw from: the engine's model registry (embeddings, LoRAs), the
/// wildcard folders and the open document's `banks`. A list is read when a completion starts and kept
/// while it goes on (`forget` ends it). The canvas view and its prompt fields share it
/// (`RowActions::prompt`).
pub struct Sources {
    engine: Option<std::sync::Arc<graft_core::LocalEngine>>,
    doc_banks: std::cell::RefCell<Vec<String>>,
    enabled: std::cell::Cell<bool>,
    /// The names the open document gives to assets.
    names: std::cell::RefCell<std::rc::Rc<graft_types::asset_names::KnownNames>>,
    lists: std::cell::RefCell<Option<(Complete, std::rc::Rc<Vec<Candidate>>)>>,
}

impl Sources {
    pub fn new(engine: Option<std::sync::Arc<graft_core::LocalEngine>>) -> Self {
        Self { engine, doc_banks: Default::default(), enabled: std::cell::Cell::new(true), names: Default::default(), lists: Default::default() }
    }

    /// The Settings toggle (Preferences > Canvas).
    pub fn set_enabled(&self, on: bool) {
        self.enabled.set(on);
    }

    pub fn enabled(&self) -> bool {
        self.enabled.get()
    }

    /// The banks the open document carries (its names win over folder files).
    pub fn note_doc(&self, doc: &graft_graph::GraphDoc) {
        *self.doc_banks.borrow_mut() = doc.banks.keys().cloned().collect();
        *self.names.borrow_mut() = std::rc::Rc::new(graft_graph::assets::known(&doc.assets));
    }

    /// The names that mean an asset in the open document.
    pub fn names(&self) -> std::rc::Rc<graft_types::asset_names::KnownNames> {
        self.names.borrow().clone()
    }

    /// Drop the list, so the next completion reads it again.
    pub fn forget(&self) {
        self.lists.borrow_mut().take();
    }

    /// The candidates for one kind of completion.
    pub fn candidates(&self, kind: Complete) -> std::rc::Rc<Vec<Candidate>> {
        let family = if kind == Complete::LoraName { Complete::LoraTag } else { kind };
        if let Some((k, list)) = self.lists.borrow().as_ref()
            && *k == family
        {
            return list.clone();
        }
        let list = std::rc::Rc::new(self.read(family));
        *self.lists.borrow_mut() = Some((family, list.clone()));
        list
    }

    fn read(&self, kind: Complete) -> Vec<Candidate> {
        // Assets have a list of their own (`assets_tab::at_list`).
        if kind == Complete::Asset {
            return Vec::new();
        }
        let Some(engine) = &self.engine else {
            let banks = if kind == Complete::Wildcard { self.doc_banks.borrow().clone() } else { Vec::new() };
            return banks.into_iter().map(|name| Candidate { name, path: None }).collect();
        };
        if kind == Complete::Wildcard {
            let mut names = self.doc_banks.borrow().clone();
            let config = &engine.config;
            for dir in config.wildcard_dirs.iter().cloned().chain([config.wildcards_folder()]) {
                bank_names(&dir, &mut names);
            }
            names.sort_by_key(|n| n.to_lowercase());
            names.dedup();
            return names.into_iter().map(|name| Candidate { name, path: None }).collect();
        }
        let kind = if kind == Complete::Embedding { "embedding" } else { "lora" };
        let query = graft_registry::ModelQuery { kind: Some(kind.to_owned()), ..Default::default() };
        let mut out: Vec<Candidate> = engine.models().list(&query).into_iter().map(|e| Candidate { name: file_stem(&e.name).to_owned(), path: Some(e.path) }).collect();
        out.sort_by_key(|c| c.name.to_lowercase());
        out.dedup_by(|a, b| a.name.eq_ignore_ascii_case(&b.name));
        out
    }
}
