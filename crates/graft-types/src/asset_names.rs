//! Names of assets: which are allowed, and where a text mentions them. Everything that reads or writes "@mira" uses
//! these functions: the library, the binding of names to a workflow, the compiler, the "@" list and the tools of agents.
//!
//! * [`check_name`] and [`check_label`]: a name as it is stored, or why it cannot be one.
//! * [`clean_name`] and [`free_name`]: a name made from any text, and one that is not taken.
//! * [`KnownNames`]: the names that count, from a workflow's table or from the library.
//! * [`find_names`]: every mention of a known name in a text. A word that is no known name is text and is not reported;
//!   [`unknown_names`] lists those, for "Did you mean @mira?" ([`close_name`]).

use std::{borrow::Cow, collections::HashMap, ops::Range};
use unicode_normalization::{UnicodeNormalization, char::is_combining_mark};

/// Characters of a name or a label at most.
pub const MAX_NAME: usize = 40;

/// A letter or a digit of any language with its marks, or `_`.
fn in_name(c: char) -> bool {
    c == '_' || c.is_alphanumeric() || is_combining_mark(c)
}

/// How names are compared: composed (NFC) and without case.
pub fn name_key(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for c in name.nfc() {
        match c {
            'ß' | 'ẞ' => out.push_str("ss"),
            'ς' => out.push('σ'),
            _ => out.extend(c.to_lowercase()),
        }
    }
    out.nfc().collect()
}

/// The name as it is stored (composed, spaces as `_`), or why it cannot be one.
pub fn check_name(name: &str) -> Result<String, String> {
    let name: String = name
        .trim()
        .trim_start_matches('@')
        .nfc()
        .map(|c| if c.is_whitespace() { '_' } else { c })
        .collect();
    if name.is_empty() {
        return Err("It needs a name.".into());
    }
    if let Some(c) = name.chars().find(|c| !in_name(*c)) {
        return Err(format!(
            "A name has letters, digits and _ only, not “{}”.",
            c.escape_debug()
        ));
    }
    if name.chars().next().is_some_and(is_combining_mark) {
        return Err("A name starts with a letter, a digit or _.".into());
    }
    if name.chars().count() > MAX_NAME {
        return Err(format!("A name has at most {MAX_NAME} characters."));
    }
    Ok(name)
}

/// [`check_name`] for the label of a file: the same rule.
pub fn check_label(label: &str) -> Result<String, String> {
    check_name(label)
}

/// A name made from any text (a file name, a title): what cannot be in a name becomes `_`. `fallback` when nothing is left.
pub fn clean_name(text: &str, fallback: &str) -> String {
    let mut out = String::new();
    for c in text.nfc() {
        if in_name(c) && !(out.is_empty() && is_combining_mark(c)) {
            out.push(c);
        } else if !out.is_empty() && !out.ends_with('_') {
            out.push('_');
        }
    }
    let out: String = out.trim_matches('_').chars().take(MAX_NAME).collect();
    let out = out.trim_end_matches('_');
    if out.is_empty() { fallback } else { out }.to_owned()
}

/// `name`, or `name_2`, `name_3` … when `taken` says so of its key ([`name_key`]).
pub fn free_name(name: &str, taken: impl Fn(&str) -> bool) -> String {
    if !taken(&name_key(name)) {
        return name.to_owned();
    }
    (2u64..)
        .map(|n| {
            let end = format!("_{n}");
            let head: String = name.chars().take(MAX_NAME - end.len()).collect();
            head + &end
        })
        .find(|n| !taken(&name_key(n)))
        .expect("numbers do not run out")
}

/// The names that count in a text, with the labels of their files.
#[derive(Clone, Debug, Default)]
pub struct KnownNames {
    names: HashMap<String, Known>,
}

#[derive(Clone, Debug)]
struct Known {
    name: String,
    labels: HashMap<String, String>,
}

impl KnownNames {
    /// The first of two names that differ only in case counts.
    pub fn new<N, L>(names: impl IntoIterator<Item = (N, L)>) -> Self
    where
        N: AsRef<str>,
        L: IntoIterator,
        L::Item: AsRef<str>,
    {
        let mut all = Self::default();
        for (name, labels) in names {
            let name = name.as_ref();
            all.names.entry(name_key(name)).or_insert_with(|| Known {
                name: name.to_owned(),
                labels: labels
                    .into_iter()
                    .map(|l| (name_key(l.as_ref()), l.as_ref().to_owned()))
                    .collect(),
            });
        }
        all
    }

    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }

    /// The name as it is stored, for one written in any case.
    pub fn get(&self, name: &str) -> Option<&str> {
        self.names.get(&name_key(name)).map(|k| k.name.as_str())
    }
}

/// One mention of a known name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NameUse {
    /// The bytes of the text it takes: `@mira`, `@mira.face` or `\@mira`.
    pub range: Range<usize>,
    /// The name as [`KnownNames`] has it, whatever case the text uses.
    pub name: String,
    /// The label of `@mira.face`, when the asset has such a file.
    pub file: Option<String>,
    /// `voce` of `@mira.voce`: a word right after the dot that is no label. It is not in `range`, and the name means the
    /// whole asset; it may be a typing mistake or the next sentence.
    pub stray: Option<String>,
    /// Between double quotes: spoken text.
    pub quoted: bool,
    /// Written `\@mira`: plain text. The compiler drops the backslash (the first byte of `range`).
    pub escaped: bool,
}

/// Every mention of a known name, in the order of the text.
///
/// A name starts at the start of the text or after a space or a sign, not after a letter, a digit, `.`, `+` or `_`
/// (ann@example.com is an address); after a letter of a writing without spaces it does start. It ends at the first
/// character a name cannot have. In writing without spaces the longest known name counts (`@美咲が走る` is `@美咲`), and
/// so it does before Korean particles (`@미라가` is `@미라`).
pub fn find_names(text: &str, known: &KnownNames) -> Vec<NameUse> {
    if known.is_empty() || !text.contains('@') {
        return Vec::new();
    }
    let quotes = quoted_ranges(text);
    let mut out = Vec::new();
    for at in starts(text) {
        let word = &text[at + 1..];
        let Some((len, found)) = longest(word, &known.names) else {
            continue;
        };
        let mut end = at + 1 + len;
        let (mut file, mut stray) = (None, None);
        // Only a whole word has labels: in "@美咲が.x" the dot belongs to the sentence.
        if let Some(rest) = text[end..].strip_prefix('.')
            && rest.starts_with(|c| in_name(c) && !is_combining_mark(c))
        {
            match longest(rest, &found.labels) {
                Some((len, label)) => {
                    file = Some(label.clone());
                    end += 1 + len;
                }
                None => stray = Some(run(rest).to_owned()),
            }
        }
        let slashes = text[..at].bytes().rev().take_while(|b| *b == b'\\').count();
        let escaped = slashes % 2 == 1;
        out.push(NameUse {
            range: if escaped { at - 1 } else { at }..end,
            name: found.name.clone(),
            file,
            stray,
            quoted: quotes.iter().any(|q| q.contains(&at)),
            escaped,
        });
    }
    out
}

/// `text` with "@…" for everything that may be the name of an asset or of one of its files, for a place where names have
/// no business: the log file, which people send along with a report.
pub fn hide_names(text: &str) -> Cow<'_, str> {
    let mut out = String::new();
    let mut done = 0;
    for at in starts(text) {
        // Writing without spaces: a start inside a word that is hidden already.
        if at < done {
            continue;
        }
        let mut end = at + 1 + run(&text[at + 1..]).len();
        let file = text[end..].strip_prefix('.').map(run).unwrap_or_default();
        if !file.is_empty() {
            end += 1 + file.len();
        }
        out.push_str(&text[done..at]);
        out.push_str("@…");
        done = end;
    }
    if done == 0 {
        return Cow::Borrowed(text);
    }
    out.push_str(&text[done..]);
    Cow::Owned(out)
}

/// The words after an @ that are no known name, with the bytes they take (the @ included).
pub fn unknown_names<'a>(text: &'a str, known: &KnownNames) -> Vec<(Range<usize>, &'a str)> {
    starts(text)
        .filter_map(|at| {
            let word = run(&text[at + 1..]);
            let escaped = text[..at].ends_with('\\');
            (!word.is_empty() && !escaped && longest(word, &known.names).is_none())
                .then(|| (at..at + 1 + word.len(), word))
        })
        .collect()
}

/// The one known name `word` is a typing mistake away from: one letter (two from six letters on) added, left out,
/// changed or swapped with its neighbour.
pub fn close_name<'a>(word: &str, known: &'a KnownNames) -> Option<&'a str> {
    let word: Vec<char> = name_key(word).chars().collect();
    let most = match word.len() {
        0..=2 => return None,
        3..=5 => 1,
        _ => 2,
    };
    let mut near: Vec<(usize, &str)> = known
        .names
        .iter()
        .filter_map(|(key, k)| {
            let key: Vec<char> = key.chars().collect();
            let d = distance(&word, &key, most)?;
            Some((d, k.name.as_str()))
        })
        .collect();
    near.sort();
    match near.as_slice() {
        [one] => Some(one.1),
        [a, b, ..] if a.0 < b.0 => Some(a.1),
        _ => None,
    }
}

/// Where the @ is of the name that is being written at `cursor`, a lone @ included; none in an address, after a
/// backslash, or when the word goes on behind the cursor. Behind the @ may be a name, or a name, a dot and the
/// beginning of a label.
pub fn name_typed(text: &str, cursor: usize) -> Option<usize> {
    let (before, after) = (text.get(..cursor)?, text.get(cursor..)?);
    let at = before.rfind('@')?;
    let word = &before[at + 1..];
    let mut parts = word.splitn(2, '.');
    let fits = |p: &str| p.chars().all(in_name);
    let name = parts.next().unwrap_or_default();
    if !fits(name)
        || parts
            .next()
            .is_some_and(|label| name.is_empty() || !fits(label))
    {
        return None;
    }
    let slashes = before[..at]
        .bytes()
        .rev()
        .take_while(|b| *b == b'\\')
        .count();
    let goes_on = after.starts_with(|c| c == '@' || in_name(c) && !no_spaces(c));
    (may_start(before, at) && slashes % 2 == 0 && !goes_on).then_some(at)
}

/// Whether what stands before the @ at `at` lets a name begin there.
fn may_start(text: &str, at: usize) -> bool {
    // A mark belongs to the letter before it.
    let before = text[..at].chars().rev().find(|c| !is_combining_mark(*c));
    before.is_none_or(|c| {
        !(c.is_alphanumeric() || matches!(c, '.' | '+' | '_')) || no_spaces(c) || hangul(c)
    })
}

/// Where an @ starts a word that may be a name.
fn starts(text: &str) -> impl Iterator<Item = usize> + '_ {
    text.match_indices('@').filter_map(|(at, _)| {
        let begins = text[at + 1..].starts_with(|c| in_name(c) && !is_combining_mark(c));
        (begins && may_start(text, at)).then_some(at)
    })
}

/// The characters a name can have, from the start of `text`.
fn run(text: &str) -> &str {
    let end = text.find(|c| !in_name(c)).unwrap_or(text.len());
    &text[..end]
}

/// The entry `text` starts with, and the bytes it takes: the whole word, else, where words are not separated, the
/// longest beginning of it.
fn longest<'a, T>(text: &str, all: &'a HashMap<String, T>) -> Option<(usize, &'a T)> {
    let word = run(text);
    // Composing makes a text shorter: a name may be typed with up to three characters for one.
    let ends: Vec<usize> = word
        .char_indices()
        .map(|(i, c)| i + c.len_utf8())
        .take(MAX_NAME * 3)
        .collect();
    ends.into_iter().rev().find_map(|end| {
        may_end(&word[end..])
            .then(|| all.get(&name_key(&word[..end])))
            .flatten()
            .map(|found| (end, found))
    })
}

/// Whether a name may end with `rest` of the word still to come.
fn may_end(rest: &str) -> bool {
    match rest.chars().next() {
        None => true,
        Some(c) if is_combining_mark(c) => false,
        Some(c) => no_spaces(c) || particles(rest),
    }
}

/// Letters of the writings that put no space between words: Chinese, Japanese, Thai, Lao, Khmer, Burmese.
fn no_spaces(c: char) -> bool {
    matches!(u32::from(c),
        0x0E00..=0x0EFF | 0x1000..=0x109F | 0x1780..=0x17FF | 0x19E0..=0x19FF
        | 0x2E80..=0x2FDF | 0x3005..=0x3007 | 0x3021..=0x3029 | 0x3031..=0x3035
        | 0x3041..=0x30FF | 0x3105..=0x312F | 0x31A0..=0x31BF | 0x31F0..=0x31FF | 0x3400..=0x4DBF
        | 0x4E00..=0x9FFF | 0xA9E0..=0xA9FF | 0xAA60..=0xAA7F | 0xF900..=0xFAFF | 0xFF66..=0xFF9F
        | 0x20000..=0x3FFFF)
}

fn hangul(c: char) -> bool {
    matches!(u32::from(c), 0x1100..=0x11FF | 0x3130..=0x318F | 0xA960..=0xA97F | 0xAC00..=0xD7FF)
}

/// Whether the rest of a Korean word is nothing but particles: 가, 에게, 와는, 들이.
fn particles(rest: &str) -> bool {
    const ALL: [&str; 47] = [
        "으로부터",
        "에게서",
        "한테서",
        "으로서",
        "으로써",
        "이라고",
        "이라는",
        "이랑",
        "이나",
        "이며",
        "이여",
        "이다",
        "에서",
        "에게",
        "께서",
        "한테",
        "하고",
        "으로",
        "로서",
        "로써",
        "부터",
        "까지",
        "처럼",
        "보다",
        "마저",
        "조차",
        "밖에",
        "라고",
        "라는",
        "은",
        "는",
        "이",
        "가",
        "을",
        "를",
        "의",
        "에",
        "께",
        "와",
        "과",
        "랑",
        "도",
        "만",
        "로",
        "들",
        "나",
        "야",
    ];
    fn only(rest: &str, left: u8) -> bool {
        rest.is_empty()
            || left > 0
                && ALL
                    .iter()
                    .any(|p| rest.strip_prefix(p).is_some_and(|r| only(r, left - 1)))
    }
    let rest: String = rest.nfc().collect();
    let word = rest.find(|c| !hangul(c)).unwrap_or(rest.len());
    word > 0 && word == rest.len() && only(&rest, 3)
}

/// The parts of the text between double quotes, line by line. A mark without its partner opens nothing, and one
/// right after a digit is an inch.
fn quoted_ranges(text: &str) -> Vec<Range<usize>> {
    let mut out = Vec::new();
    let mut from = 0;
    for line in text.split_inclusive('\n') {
        let mut open: Option<(usize, char)> = None;
        let mut before = None;
        for (i, c) in line.char_indices() {
            match (open, c) {
                (None, '"') if !before.is_some_and(|b: char| b.is_numeric()) => {
                    open = Some((i, '"'))
                }
                (None, '“' | '„') => open = Some((i, '”')),
                (Some((start, '"')), '"') | (Some((start, '”')), '”' | '“') => {
                    out.push(from + start..from + i);
                    open = None;
                }
                _ => {}
            }
            before = Some(c);
        }
        from += line.len();
    }
    out
}

/// Letters to change from `a` to `b` (two neighbours swapped count as one), when they are at most `most`.
fn distance(a: &[char], b: &[char], most: usize) -> Option<usize> {
    if a.len().abs_diff(b.len()) > most {
        return None;
    }
    let mut rows = vec![vec![0usize; b.len() + 1]; a.len() + 1];
    for (i, row) in rows.iter_mut().enumerate() {
        row[0] = i;
    }
    for j in 0..=b.len() {
        rows[0][j] = j;
    }
    for i in 1..=a.len() {
        for j in 1..=b.len() {
            let change = usize::from(a[i - 1] != b[j - 1]);
            let mut d = (rows[i - 1][j] + 1)
                .min(rows[i][j - 1] + 1)
                .min(rows[i - 1][j - 1] + change);
            if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                d = d.min(rows[i - 2][j - 2] + 1);
            }
            rows[i][j] = d;
        }
    }
    Some(rows[a.len()][b.len()]).filter(|d| *d <= most)
}

#[cfg(test)]
#[path = "asset_names_tests.rs"]
mod tests;
