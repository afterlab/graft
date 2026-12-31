//! The words of a prompt: which files are sent, what they are called, and the text the model gets. No node is touched here.

use super::{listed, plural};
use graft_types::asset_names::NameUse;
use graft_types::*;
use std::collections::BTreeMap;

/// An asset as a prompt names it, in the order of the first mention.
#[derive(Clone, Debug, Default)]
pub(crate) struct Mentioned {
    pub name: String,
    /// What each file is, and whether it is wired already (then the place in the wired list).
    pub files: Vec<(FileKind, Option<usize>)>,
    /// `@mira`.
    pub whole: bool,
    /// Files named one by one, `@mira.face`.
    pub single: Vec<usize>,
}

/// How much a model takes.
#[derive(Clone, Debug, Default)]
pub(crate) struct Room {
    pub title: String,
    pub most: BTreeMap<FileKind, usize>,
    pub all: usize,
    /// The kinds of the files that are wired.
    pub wired: Vec<FileKind>,
}

impl Room {
    /// "3 pictures", or "9 pictures, 3 videos and 3 sounds, 12 files in all".
    fn words(&self) -> String {
        let kinds: Vec<String> = (self.most.iter())
            .filter(|(_, n)| **n < usize::MAX)
            .map(|(k, n)| plural(*k, *n))
            .collect();
        let all = (self.all < usize::MAX)
            .then(|| format!("{} in all", plural(FileKind::Other, self.all)));
        match (kinds.is_empty(), all) {
            (false, Some(all)) => format!("{}, {all}", listed(&kinds)),
            (false, None) => listed(&kinds),
            (true, all) => all.unwrap_or_else(|| "no more".into()),
        }
    }
}

/// The files that are sent, as (asset, file): those named one by one first, then one of each whole asset in turn. `Err`:
/// something the user asked for has no room.
pub(crate) fn choose(assets: &[Mentioned], room: &Room) -> Result<Vec<(usize, usize)>, String> {
    let mut have = room.wired.clone();
    let mut sent: Vec<(usize, usize)> = Vec::new();
    let fits = |have: &[FileKind], kind: FileKind| {
        let most = room.most.get(&kind).copied().unwrap_or(0);
        have.len() < room.all && have.iter().filter(|k| **k == kind).count() < most
    };
    let takes = |kind: FileKind| room.most.contains_key(&kind);
    let mut full = false;
    for (a, asset) in assets.iter().enumerate() {
        for &f in &asset.single {
            let (kind, wired) = asset.files[f];
            if !takes(kind) || wired.is_some() || sent.contains(&(a, f)) {
                continue;
            }
            if fits(&have, kind) {
                have.push(kind);
                sent.push((a, f));
            } else {
                full = true;
            }
        }
    }
    loop {
        let before = sent.len();
        for (a, asset) in assets.iter().enumerate().filter(|(_, a)| a.whole) {
            let next = asset
                .files
                .iter()
                .enumerate()
                .position(|(f, (kind, wired))| {
                    wired.is_none() && !sent.contains(&(a, f)) && fits(&have, *kind)
                });
            if let Some(f) = next {
                have.push(asset.files[f].0);
                sent.push((a, f));
            }
        }
        if sent.len() == before {
            break;
        }
    }
    let nothing = |a: usize| {
        let asset = &assets[a];
        let any = asset.files.iter().any(|(k, _)| takes(*k));
        let gets =
            asset.files.iter().any(|(_, w)| w.is_some()) || sent.iter().any(|(b, _)| *b == a);
        asset.whole && any && !gets
    };
    if full || (0..assets.len()).any(nothing) {
        let need: Vec<&Mentioned> = (assets.iter())
            .filter(|a| {
                let single = a.single.iter().any(|f| takes(a.files[*f].0));
                single || (a.whole && a.files.iter().any(|(k, _)| takes(*k)))
            })
            .collect();
        let names: Vec<String> = need.iter().map(|a| format!("@{}", a.name)).collect();
        let least: usize = need
            .iter()
            .map(|a| {
                let single = a
                    .single
                    .iter()
                    .filter(|f| takes(a.files[**f].0) && a.files[**f].1.is_none());
                let wired = a.files.iter().any(|(_, w)| w.is_some());
                single.count().max(usize::from(a.whole && !wired))
            })
            .sum();
        let wired = match room.wired.len() {
            0 => String::new(),
            n => format!(" and the {} wired to it", plural(FileKind::Other, n)),
        };
        let verb = if names.len() + room.wired.len() == 1 {
            "needs"
        } else {
            "need"
        };
        return Err(format!(
            "{} takes {}. {}{wired} {verb} {}. Take a name out, or name single files",
            room.title,
            room.words(),
            listed(&names),
            least + room.wired.len(),
        ));
    }
    // Numbers follow the order of the text: by asset, and in an asset by its own order.
    sent.sort_unstable();
    Ok(sent)
}

/// What stands for an asset in the text.
#[derive(Clone, Debug, Default)]
pub(crate) struct Words {
    /// "the woman".
    pub called: String,
    pub description: String,
    /// "Mira".
    pub spoken: String,
    /// The words for each file that is sent, and its kind and label.
    pub files: Vec<(usize, FileKind, String, String)>,
    /// `<Subject 1>`.
    pub subject: Option<String>,
    /// The content, for an asset of texts; and of single text files.
    pub text: Option<String>,
    pub texts: BTreeMap<usize, String>,
    /// Trigger words of its LoRAs.
    pub triggers: Vec<String>,
    /// Only its name is said.
    pub name_only: bool,
    /// Another asset of the prompt is called the same.
    pub shared: bool,
    /// It has a voice rather than a sound.
    pub person: bool,
    /// Its files stand where their words do (`<image>`): each may be written only once.
    pub once: bool,
}

impl Words {
    fn label(&self, text: &str) -> String {
        if self.called.is_empty() {
            text.to_owned()
        } else {
            format!("{} from {text}", self.called)
        }
    }

    /// "the woman from <Picture 1>".
    fn with_files(&self) -> String {
        let of = |sound: bool| -> Vec<String> {
            let mine = self
                .files
                .iter()
                .filter(|(_, k, ..)| (*k == FileKind::Sound) == sound);
            mine.map(|(_, _, _, w)| w.clone()).collect()
        };
        let (seen, heard) = (of(false), of(true));
        let voice = if self.person { "voice" } else { "sound" };
        match (seen.is_empty(), heard.is_empty()) {
            (false, true) => self.label(&listed(&seen)),
            (true, _) if self.called.is_empty() => listed(&heard),
            (true, _) if !self.person => self.label(&listed(&heard)),
            (true, _) => format!("{} with the {voice} of {}", self.called, listed(&heard)),
            _ => format!(
                "{} with the {voice} of {}",
                self.label(&listed(&seen)),
                listed(&heard)
            ),
        }
    }

    /// Whether the text says which files these are: a model that numbers them needs that.
    fn numbered(&self) -> bool {
        self.files.iter().any(|(_, _, _, w)| !w.is_empty())
    }

    fn described(&self, first: bool) -> String {
        match (self.called.as_str(), self.description.as_str()) {
            ("", "") => self.spoken.clone(),
            ("", d) => d.to_owned(),
            (c, "") => c.to_owned(),
            (_, d) if first => d.to_owned(),
            (c, _) => c.to_owned(),
        }
    }

    /// What it is called where its files have a place already.
    fn again(&self) -> String {
        if self.called.is_empty() {
            self.spoken.clone()
        } else {
            self.called.clone()
        }
    }

    /// The words for a mention of the whole asset.
    fn whole(&self, first: bool) -> String {
        if self.once && !first && !self.files.is_empty() {
            return self.again();
        }
        if self.name_only {
            return self.spoken.clone();
        }
        if let Some(text) = &self.text {
            return text.clone();
        }
        let words = if let Some(subject) = &self.subject {
            subject.clone()
        } else if self.numbered() {
            if first || self.shared || self.called.is_empty() {
                self.with_files()
            } else {
                self.called.clone()
            }
        } else if first
            && !self.files.is_empty()
            && !self.called.is_empty()
            && !self.description.is_empty()
        {
            // Sockets the text has no words for: what it is called, and what it looks like.
            format!("{}, {},", self.called, self.description)
        } else {
            self.described(first)
        };
        if first && !self.triggers.is_empty() {
            format!("{}, {words}", self.triggers.join(", "))
        } else {
            words
        }
    }

    /// The words for `@mira.face`.
    fn single(&self, file: usize) -> String {
        if self.name_only {
            return self.spoken.clone();
        }
        if let Some(text) = self.texts.get(&file) {
            return text.clone();
        }
        let sent = self
            .files
            .iter()
            .find(|(f, _, _, w)| *f == file && !w.is_empty());
        sent.map_or_else(|| self.described(false), |(_, _, _, w)| w.clone())
    }

    /// "<Subject 1> is the woman shown in <Picture 1> (face) and <Picture 2> (side), with the voice of <Audio 1>."
    pub fn sentence(&self) -> Option<String> {
        let subject = self.subject.as_ref()?;
        let of = |sound: bool| -> Vec<String> {
            let mine: Vec<_> = self
                .files
                .iter()
                .filter(|(_, k, ..)| (*k == FileKind::Sound) == sound)
                .collect();
            let several = mine.len() > 1;
            let one = |(_, _, label, w): &&(usize, FileKind, String, String)| {
                if several {
                    format!("{w} ({})", label.replace('_', " "))
                } else {
                    w.clone()
                }
            };
            mine.iter().map(one).collect()
        };
        let (seen, heard) = (of(false), of(true));
        let voice = if self.person { "voice" } else { "sound" };
        let what = if self.called.is_empty() {
            String::new()
        } else {
            format!("{} ", self.called)
        };
        let heard = (!heard.is_empty()).then(|| format!("the {voice} of {}", listed(&heard)));
        Some(match (seen.is_empty(), heard) {
            (false, None) => format!("{subject} is {what}shown in {}.", listed(&seen)),
            (false, Some(heard)) => format!(
                "{subject} is {what}shown in {}, with {heard}.",
                listed(&seen)
            ),
            (true, heard) => format!("{subject} is {what}with {}.", heard.unwrap_or_default()),
        })
    }
}

/// The text with the words in the place of the names. `first` says which assets were not mentioned yet and is brought up to
/// date; `file` is the place of a label in its asset.
/// `voice`: the place of a name that only chose a voice, and is taken out.
pub(crate) fn render(
    text: &str,
    mentions: &[(NameUse, usize, Option<usize>)],
    words: &[Words],
    seen: &mut [bool],
    voice: Option<usize>,
) -> String {
    let mut out = String::new();
    let mut at = 0;
    let mut placed = std::collections::BTreeSet::new();
    for (m, asset, file) in mentions {
        out.push_str(&text[at..m.range.start]);
        at = m.range.end;
        if voice == Some(m.range.start) {
            let rest = text[at..].trim_start();
            let rest = rest.strip_prefix([':', ',']).unwrap_or(rest);
            at = text.len() - rest.trim_start().len();
            continue;
        }
        let w = &words[*asset];
        if m.escaped {
            out.push_str(&text[m.range.start + 1..m.range.end]);
            continue;
        }
        if m.quoted {
            out.push_str(&w.spoken);
            continue;
        }
        let new = match file {
            Some(f) if w.once && !placed.insert((*asset, *f)) => w.again(),
            Some(f) => w.single(*f),
            None => w.whole(!std::mem::replace(&mut seen[*asset], true)),
        };
        let own = w
            .files
            .iter()
            .any(|(_, _, _, sent)| !sent.is_empty() && *sent == new);
        let mut new = if own {
            new
        } else {
            quiet(&new, in_group(&text[..m.range.start]))
        };
        // "the woman, a woman with grey hair, walks", but not before a full stop.
        if new.ends_with(',') && !text[at..].starts_with(|c: char| c == ' ' || c.is_alphanumeric())
        {
            new.pop();
        }
        out.push_str(&new);
    }
    out.push_str(&text[at..]);
    out
}

/// Whether the end of this text is inside `(…:1.2)` or `[…:…:0.5]`.
fn in_group(before: &str) -> bool {
    let (mut depth, mut escaped) = (0usize, false);
    for c in before.chars() {
        match c {
            _ if escaped => escaped = false,
            '\\' => escaped = true,
            '(' | '[' => depth += 1,
            ')' | ']' => depth = depth.saturating_sub(1),
            _ => {}
        }
    }
    depth > 0
}

/// Whether `at` is inside a schedule, `[a:b:0.5]` or `[a|b]`. A bracket without a colon or a bar of its own is a weight.
pub(crate) fn in_schedule(text: &str, at: usize) -> bool {
    // The square brackets that are open: where, inside how many round ones, and whether it is a schedule.
    let (mut open, mut round, mut escaped) = (Vec::new(), 0usize, false);
    for (i, c) in text.char_indices() {
        if std::mem::take(&mut escaped) {
            continue;
        }
        match c {
            '\\' => escaped = true,
            '(' => round += 1,
            ')' => round = round.saturating_sub(1),
            '[' => open.push((i, round, false)),
            ':' | '|' => {
                if let Some(last) = open.last_mut().filter(|o| o.1 == round) {
                    last.2 = true;
                }
            }
            ']' => {
                if let Some((from, before, schedule)) = open.pop() {
                    round = before;
                    if schedule && (from..i).contains(&at) {
                        return true;
                    }
                }
            }
            _ => {}
        }
    }
    false
}

/// Words with the signs of weights and schedules made plain. Outside a weight or schedule only what would make one counts.
fn quiet(words: &str, group: bool) -> String {
    let schedule = words.contains('[') && words.contains([':', '|']);
    if !(group || schedule) {
        return words.to_owned();
    }
    let mut out = String::with_capacity(words.len());
    for c in words.chars() {
        let sign = matches!(c, '[' | ']' | ':' | '|') || (group && matches!(c, '(' | ')'));
        if sign {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

/// `<Picture {n}>` with its number.
pub(crate) fn numbered(words: &str, n: usize) -> String {
    const NTH: [&str; 12] = [
        "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth",
        "tenth", "eleventh", "twelfth",
    ];
    let nth = NTH
        .get(n.wrapping_sub(1))
        .map_or_else(|| format!("{n}th"), |s| (*s).to_owned());
    words.replace("{n}", &n.to_string()).replace("{nth}", &nth)
}
