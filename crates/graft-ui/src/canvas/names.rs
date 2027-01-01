//! What the names of assets in a text say under it: one chip for each name with what is sent, what is wrong and the ways
//! out of it. The words come from the engine's report (`EngineApi::asset_report`), which says what a run would do; until it
//! is there, a chip says what the asset holds. No window here: [`super::controls::chips`] draws it, `name_acts` acts.

use gpui_kit::{Bounds, SharedString, point, size};
use graft_graph::assets::AssetTable;
use graft_graph::{AssetInPrompt, AssetReport, AssetSent, PromptAssets, Scope};
use graft_tokens::{self as tk, ColorRole, Size, Space, TypeRole};
use graft_types::asset_names::{KnownNames, close_name, find_names, unknown_names};
use graft_types::{AssetId, AssetKind, BoundFile, FileKind, InPortRef, Sha256};
use std::path::{Path, PathBuf};
use std::rc::Rc;

use super::controls::NameAct;
use crate::assets_tab::words;
use crate::icons::Icon;

/// The sign at the end of a chip: what it says is never told by the colour alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sign {
    None,
    /// The model reads words: its description, its text or its name goes in.
    Words,
    /// Some of it stays out.
    Fewer,
    Earlier,
    Renamed,
    OneOf,
    /// The workflow brought the files along.
    Brought,
    /// The model can do nothing with it.
    Cannot,
    /// The run cannot start.
    Stops,
}

impl Sign {
    pub fn icon(self) -> Option<Icon> {
        Some(match self {
            Sign::None => return None,
            Sign::Words => Icon::TextAa,
            Sign::Fewer => Icon::Info,
            Sign::Earlier => Icon::Clock,
            Sign::Renamed => Icon::Edit,
            Sign::OneOf => Icon::Shuffle,
            Sign::Brought => Icon::Download,
            Sign::Cannot => Icon::Warning,
            Sign::Stops => Icon::ErrorCircle,
        })
    }

    pub fn ink(self) -> ColorRole {
        match self {
            Sign::Cannot => ColorRole::Warn,
            Sign::Stops => ColorRole::Error,
            _ => ColorRole::Muted,
        }
    }

    /// The run stops at it.
    pub fn wrong(self) -> bool {
        matches!(self, Sign::Cannot | Sign::Stops)
    }
}

/// A button under a chip: what helps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Way {
    Import,
    Choose,
    Describe,
    /// To its page in Assets.
    Open,
    Version(u32),
    NewName(SharedString),
    /// Its files go from the workflow into the library.
    Keep,
    Plain,
}

impl Way {
    pub fn label(&self) -> SharedString {
        match self {
            Way::Import => "Import…".into(),
            Way::Choose => "Choose another…".into(),
            Way::Describe => "Add a description".into(),
            Way::Open => "Open in Assets".into(),
            Way::Version(n) => format!("Use version {n}").into(),
            Way::NewName(_) => "Use the new name".into(),
            Way::Keep => "Add to Assets".into(),
            Way::Plain => "Write as plain words".into(),
        }
    }
}

/// The file a small picture is made of.
#[derive(Clone, Debug, PartialEq)]
pub struct Face {
    pub sha256: Sha256,
    pub kind: FileKind,
    /// The copy the workflow brought along, when the library does not have it.
    pub path: Option<PathBuf>,
}

impl Face {
    /// `folder`: where the workflow is.
    pub fn of(f: &BoundFile, folder: Option<&Path>) -> Self {
        let path = f.path.as_ref().zip(folder).map(|(path, folder)| folder.join(path));
        Self { sha256: f.sha256.clone(), kind: f.kind, path }
    }
}

/// One name under a text.
#[derive(Clone, Debug, PartialEq)]
pub struct Chip {
    pub name: SharedString,
    pub id: AssetId,
    pub version: u32,
    pub kind: AssetKind,
    /// The names of its files, as in `@mira.face`.
    pub labels: Vec<SharedString>,
    pub face: Option<Face>,
    /// "3 pictures, voice · Picture 1 to 3, Audio 1".
    pub line: SharedString,
    pub sign: Sign,
    pub ways: Vec<Way>,
    /// What the report says of it, for the details.
    pub said: Option<Rc<AssetInPrompt>>,
}

impl Chip {
    /// For someone who hears it: "mira, 3 pictures, voice, Picture 1 to 3, Audio 1".
    pub fn spoken(&self) -> String {
        format!("{}, {}", self.name, self.line.replace(" · ", ", "))
    }
}

/// A word that is nearly a name: "Did you mean @mira?".
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Meant {
    pub word: SharedString,
    pub name: SharedString,
}

impl Meant {
    pub fn label(&self) -> SharedString {
        format!("Did you mean @{}?", self.name).into()
    }
}

/// What stands under one text.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Names {
    pub chips: Vec<Chip>,
    /// "6 of 12 references".
    pub count: Option<SharedString>,
    /// What the model gets, once the report has it.
    pub gets: Option<Rc<PromptAssets>>,
    pub meant: Option<Meant>,
}

impl Names {
    /// The names in the text that something is wrong with.
    pub fn wrong(&self) -> Vec<SharedString> {
        let wrong = self.chips.iter().filter(|c| c.sign.wrong());
        wrong.map(|c| c.name.clone()).collect()
    }

    pub fn is_empty(&self) -> bool {
        self.chips.is_empty() && self.meant.is_none()
    }

    /// Where the names stand in `line`, a part of the text, and how they look.
    pub fn highlights(&self, line: &str) -> Vec<(std::ops::Range<usize>, gpui_kit::HighlightStyle)> {
        let known = KnownNames::new(self.chips.iter().map(|c| (c.name.as_ref(), c.labels.iter().map(|l| l.as_ref()))));
        super::prompt::name_highlights(line, &known, &self.wrong())
    }
}

/// What the names under a text are made of.
pub struct Source<'a> {
    pub table: &'a AssetTable,
    pub known: &'a KnownNames,
    pub report: Option<&'a AssetReport>,
    /// The report is about the workflow as it is now.
    pub settled: bool,
    /// Where the workflow is.
    pub folder: Option<&'a Path>,
    /// The names of the library, for a word that is nearly one.
    pub library: Option<&'a KnownNames>,
}

/// The chips for the text at `at`; none when it names nothing.
/// `before`: what stood there, which stays until the report is about the text as it is.
pub fn names_of(text: &str, scope: &Scope, at: &InPortRef, from: &Source, before: Option<&Names>) -> Option<Rc<Names>> {
    if !text.contains('@') {
        return None;
    }
    let mut mine: Vec<String> = Vec::new();
    for m in find_names(text, from.known) {
        if !m.escaped && !mine.contains(&m.name) {
            mine.push(m.name);
        }
    }
    let reads = |p: &&PromptAssets| {
        let own = p.scope == *scope && p.node == at.node && p.port == at.port;
        own || p.written_in.iter().any(|(s, i)| s == scope && i == at)
    };
    let all = from.report.map(|r| r.prompts.as_slice()).unwrap_or_default();
    // A text may go to several models: the one a name stops at is the one to know about.
    let mut prompts: Vec<&PromptAssets> = all.iter().filter(reads).collect();
    let stopped = |p: &&PromptAssets| p.names.iter().any(stops);
    prompts.sort_by_key(|p| (!stopped(p), p.references.is_empty()));
    let unread = from.settled && from.report.is_some();
    let chip = |name: &String| {
        let b = from.table.get(name)?;
        let said = prompts.iter().find_map(|p| {
            let n = p.names.iter().find(|n| n.asset.name == *name)?;
            Some((*p, n))
        });
        let old = before.and_then(|old| old.chips.iter().find(|c| c.name == *name && c.id == b.id && c.version == b.version));
        if let (None, false, Some(old)) = (&said, from.settled, old) {
            return Some(old.clone());
        }
        let (line, sign, ways) = match said {
            Some((p, n)) => says(n, p),
            None => {
                let holds = words::kinds_of(b.files.iter().map(|f| (f.kind, f.label.as_str())));
                let line = if unread { format!("{holds} · no model reads this text") } else { holds };
                (line, Sign::None, Vec::new())
            }
        };
        let face = b.files.iter().find(|f| f.kind == FileKind::Picture).or(b.files.first());
        Some(Chip {
            name: name.clone().into(),
            id: b.id.clone(),
            version: b.version,
            kind: b.kind,
            labels: b.files.iter().map(|f| f.label.clone().into()).collect(),
            face: face.map(|f| Face::of(f, from.folder)),
            line: line.into(),
            sign,
            ways,
            said: said.map(|(_, n)| Rc::new(n.clone())),
        })
    };
    let chips: Vec<Chip> = mine.iter().filter_map(chip).collect();
    // Nothing is sent while a name stops the run.
    let gets = prompts.first().filter(|p| !chips.is_empty() && !stopped(p)).copied();
    let meant = match from.library {
        Some(library) => {
            let unknown = unknown_names(text, library).into_iter().map(|(_, word)| word);
            unknown.filter(|w| from.known.get(w).is_none()).find_map(|word| {
                let name = close_name(word, library)?;
                Some(Meant { word: word.to_owned().into(), name: name.to_owned().into() })
            })
        }
        None => before.and_then(|b| b.meant.clone()).filter(|m| unknown_names(text, from.known).iter().any(|(_, w)| *w == m.word.as_ref())),
    };
    let names = Names { chips, count: gets.and_then(count), gets: gets.map(|p| Rc::new(p.clone())), meant };
    (!names.is_empty()).then(|| Rc::new(names))
}

/// "6 of 12 references"; none for a model that takes none.
fn count(p: &PromptAssets) -> Option<SharedString> {
    if p.takes.is_empty() {
        return None;
    }
    let n = p.references.len();
    let kinds: Option<usize> = p.takes.iter().map(|t| t.most).sum();
    let most = match (kinds, p.takes_in_all) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    Some(match most {
        Some(most) => format!("{n} of {most} references"),
        None => words::count(n, "reference", "references"),
    }
    .into())
}

/// "MiniMax H3 with references: up to 9 pictures, 3 videos, 3 sounds, 12 in all. 6 are sent."
pub fn limits(p: &PromptAssets) -> String {
    if p.takes.is_empty() {
        return format!("{} reads words only.", p.model);
    }
    let kinds = p.takes.iter().map(|t| match t.most {
        Some(n) => amount(t.kind, n),
        None => format!("any number of {}", many(t.kind)),
    });
    let kinds: Vec<String> = kinds.collect();
    let all = p.takes_in_all.map(|n| format!(", {n} in all")).unwrap_or_default();
    let sent = match p.references.len() {
        0 => "None is sent".to_owned(),
        1 => "1 is sent".to_owned(),
        n => format!("{n} are sent"),
    };
    format!("{}: up to {}{all}. {sent}.", p.model, kinds.join(", "))
}

fn amount(kind: FileKind, n: usize) -> String {
    words::kinds_of(std::iter::repeat_n((kind, "sound"), n))
}

fn many(kind: FileKind) -> &'static str {
    match kind {
        FileKind::Picture => "pictures",
        FileKind::Video => "videos",
        FileKind::Sound => "sounds",
        FileKind::Text => "texts",
        FileKind::Other => "files",
    }
}

/// "Picture 1 to 3, Audio 1" of "<Picture 1>", "<Picture 2>" and so on: three or more in a row are a range.
pub fn places<'a>(sent_as: impl Iterator<Item = &'a str>) -> String {
    let mut runs: Vec<(String, Vec<u32>)> = Vec::new();
    for label in sent_as {
        let label = label.trim_matches(['<', '>', '[', ']', '@']);
        let digits = label.len() - label.trim_end_matches(|c: char| c.is_ascii_digit()).len();
        let (word, n) = label.split_at(label.len() - digits);
        let word = word.trim_end_matches([' ', '_']).to_owned();
        let n: Option<u32> = n.parse().ok();
        match (runs.last_mut(), n) {
            (Some((w, all)), Some(n)) if *w == word => all.push(n),
            (_, n) => runs.push((word, n.into_iter().collect())),
        }
    }
    let run = |(word, all): &(String, Vec<u32>)| {
        let in_a_row = all.windows(2).all(|w| w[1] == w[0] + 1);
        match all.as_slice() {
            [] => word.clone(),
            [first, .., last] if in_a_row && all.len() > 2 => format!("{word} {first} to {last}"),
            all => {
                let all: Vec<String> = all.iter().map(u32::to_string).collect();
                format!("{word} {}", all.join(", "))
            }
        }
    };
    runs.iter().map(run).collect::<Vec<_>>().join(", ")
}

fn first_sentence(message: &str) -> &str {
    message.split_once(". ").map_or(message, |(first, _)| first).trim_end_matches('.')
}

/// The run does not start at this name.
fn stops(n: &AssetInPrompt) -> bool {
    n.notes.iter().any(|n| n.stops)
}

/// What a chip says, its sign and what helps.
fn says(n: &AssetInPrompt, p: &PromptAssets) -> (String, Sign, Vec<Way>) {
    let model = if p.model.is_empty() { "This model" } else { &p.model };
    let reads = if p.takes.is_empty() { format!("{model} reads words only") } else { format!("{model} takes none of its files") };
    if let Some(stop) = n.notes.iter().find(|n| n.stops) {
        let words_missing = stop.code == "asset.no_references" && stop.message.contains("has no description");
        return match stop.code.as_str() {
            "asset.missing" => ("Not on this PC. The run cannot start.".into(), Sign::Stops, vec![Way::Import, Way::Choose, Way::Plain]),
            "asset.file_gone" => ("A file of it is not where it was. The run cannot start.".into(), Sign::Stops, vec![Way::Open, Way::Choose, Way::Plain]),
            "asset.changed" => ("A file of it was changed outside Graft. The run cannot start.".into(), Sign::Stops, vec![Way::Open, Way::Choose, Way::Plain]),
            _ if words_missing => (format!("{reads}, and there is no description"), Sign::Cannot, vec![Way::Describe, Way::Plain]),
            _ => (first_sentence(&stop.message).to_owned(), Sign::Stops, vec![Way::Plain]),
        };
    }
    let a = &n.asset;
    let mut ways = Vec::new();
    if a.from_workflow {
        ways.push(Way::Keep);
    }
    if let Some(new) = a.now_called.as_ref().filter(|_| !a.from_workflow) {
        ways.push(Way::NewName(new.clone().into()));
    }
    if let Some(v) = a.newer {
        ways.push(Way::Version(v));
    }
    if n.one_of {
        return ("one of these is drawn".into(), Sign::OneOf, ways);
    }
    let used: Vec<_> = a.files.iter().filter(|f| f.used).collect();
    let at = places(used.iter().filter_map(|f| f.sent_as.as_deref()));
    let holds = words::kinds_of(used.iter().map(|f| (f.kind, f.label.as_str())));
    let lora = a.loras.iter().any(|l| l.used);
    let wired = p.references.iter().any(|r| r.wired && r.name.as_ref() == Some(&a.name));
    let note = |code: &str| n.notes.iter().find(|n| n.code == code);
    // Another name stops the run, so nothing is sent yet: what would be.
    let waits = n.sent == AssetSent::Nothing && p.names.iter().any(stops);
    let (mut line, mut sign) = match n.sent {
        AssetSent::Nothing if waits && note("asset.no_references").is_some() => (format!("{reads}: its description is used"), Sign::Words),
        AssetSent::Nothing if waits => (words::kinds_of(a.files.iter().map(|f| (f.kind, f.label.as_str()))), Sign::None),
        AssetSent::Files if note("asset.too_many").is_some() => (fewer(n, p), Sign::Fewer),
        AssetSent::Files => {
            let holds = if wired { "wired".to_owned() } else { holds.clone() };
            let mut line = [holds, at.clone()].into_iter().filter(|t| !t.is_empty()).collect::<Vec<_>>().join(" · ");
            let out = a.files.iter().filter(|f| !f.used).map(|f| f.label.as_str());
            let out: Vec<&str> = out.collect();
            let left = note("asset.kind_left_out").is_some() && !out.is_empty();
            if left {
                let stays = if out.len() == 1 { "stays" } else { "stay" };
                line = format!("{line} · {} {stays} out", out.join(", "));
            }
            (line, if left { Sign::Fewer } else { Sign::None })
        }
        AssetSent::Description => (format!("{reads}: its description is used"), Sign::Words),
        AssetSent::Text => ("its text is used".into(), Sign::Words),
        AssetSent::Name if lora => (format!("{reads}: only its LoRA is used"), Sign::Words),
        AssetSent::Name => ("its name is read as a word".into(), Sign::Words),
        AssetSent::Nothing => ("nothing of it is sent".into(), Sign::Fewer),
    };
    // Where it stands now, behind what is special about it.
    let there = if at.is_empty() { line.clone() } else { at };
    if a.from_workflow {
        (line, sign) = (format!("from this workflow · {there}"), Sign::Brought);
    } else if let Some(new) = &a.now_called {
        (line, sign) = (format!("Now called @{new} · {there}"), Sign::Renamed);
    } else if let Some(v) = a.newer {
        (line, sign) = (format!("Version {} of {v} · {there}", a.version), Sign::Earlier);
    }
    if lora && n.sent == AssetSent::Files {
        line.push_str(" ✓ · LoRA ✓");
    }
    if n.whole_run {
        line.push_str(" · for the whole run");
    }
    (line, sign, ways)
}

/// "2 of 3 pictures: this model takes 3 in all".
fn fewer(n: &AssetInPrompt, p: &PromptAssets) -> String {
    let files = &n.asset.files;
    let kinds = [FileKind::Picture, FileKind::Video, FileKind::Sound];
    let part = kinds.into_iter().filter_map(|kind| {
        let all = files.iter().filter(|f| f.kind == kind).count();
        let used = files.iter().filter(|f| f.kind == kind && f.used).count();
        (used < all && p.takes.iter().any(|t| t.kind == kind)).then_some((kind, used, all))
    });
    let parts: Vec<_> = part.collect();
    let Some((kind, _, all)) = parts.first() else {
        return "some of it stays out".into();
    };
    let out = parts.iter().map(|(kind, used, all)| format!("{used} of {}", amount(*kind, *all)));
    let sent = p.references.iter().filter(|r| r.kind == *kind).count();
    let most = p.takes.iter().find(|t| t.kind == *kind).and_then(|t| t.most);
    // Others took the places when it would have fitted alone.
    let shared = if most.is_some_and(|most| *all <= most) { " in all" } else { "" };
    let limit = match (most, p.takes_in_all) {
        (Some(most), _) if sent >= most => format!("this model takes {}{shared}", amount(*kind, most)),
        (_, Some(all)) => format!("this model takes {all} in all"),
        (Some(most), None) => format!("this model takes {}", amount(*kind, most)),
        (None, None) => "there is no room for more".into(),
    };
    format!("{}: {limit}", out.collect::<Vec<_>>().join(", "))
}

/// A part of what stands under a text.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Part {
    Chip(usize),
    /// A button under a chip.
    Way(usize, usize),
    Meant,
    Count,
    Gets,
}

impl Part {
    /// What a press on it does; none for words.
    pub fn act(self, names: &Names) -> Option<NameAct> {
        Some(match self {
            Part::Chip(i) => NameAct::Details(i),
            Part::Way(i, k) => NameAct::Way(i, names.chips.get(i)?.ways.get(k)?.clone()),
            Part::Meant => NameAct::Meant,
            Part::Gets => NameAct::Gets,
            Part::Count => return None,
        })
    }
}

fn width_of(text: &str, role: TypeRole) -> f32 {
    text.chars().count() as f32 * tk::font(role).size * tk::canvas::PROSE_ADVANCE
}

/// The room beside the text of a button.
fn button(text: &str, icon: bool) -> f32 {
    let icon = if icon { tk::size(Size::IconSmall) + tk::space(Space::Xs) } else { 0.0 };
    width_of(text, tk::canvas::CHIP_BUTTON_TYPE) + icon + 2.0 * tk::space(Space::M)
}

/// The words of the button that shows the text as it is sent.
pub const GETS: &str = "What the model gets";

/// Places every part in a card with `width` for it: chips beside each other while they fit, one with buttons on a line of
/// its own. Returns the parts, from the top left, and the height they take.
pub fn layout(names: &Names, width: f32) -> (Vec<(Part, Bounds<f32>)>, f32) {
    let (gap, high, press) = (tk::space(Space::Xs) * 1.5, tk::canvas::CHIP_HEIGHT, tk::size(Size::Control));
    let mut out = Vec::new();
    let (mut x, mut y, mut line) = (0.0_f32, 0.0_f32, 0.0_f32);
    let mut put = |part: Part, wide: f32, high: f32, own: bool| {
        let wide = wide.min(width);
        if x > 0.0 && (own || x + wide > width) {
            (x, y, line) = (0.0, y + line + gap, 0.0);
        }
        out.push((part, Bounds { origin: point(x, y), size: size(wide, high) }));
        x += wide + gap;
        line = line.max(high);
    };
    let mut alone = false;
    for (i, chip) in names.chips.iter().enumerate() {
        let text = width_of(&chip.line, TypeRole::UiSmall).max(width_of(&chip.name, TypeRole::UiSmallStrong) + tk::font(TypeRole::UiSmallStrong).size);
        let sign = if chip.sign == Sign::None { 0.0 } else { tk::size(Size::IconSmall) + tk::space(Space::S) };
        let wide = tk::space(Space::Xs) + tk::canvas::CHIP_PICTURE + tk::space(Space::S) + text + sign + tk::space(Space::S);
        let own = !chip.ways.is_empty();
        put(Part::Chip(i), wide, high, own || alone);
        for (k, way) in chip.ways.iter().enumerate() {
            put(Part::Way(i, k), button(&way.label(), false), press, k == 0);
        }
        alone = own;
    }
    if let Some(meant) = &names.meant {
        put(Part::Meant, button(&meant.label(), false), press, true);
    }
    let mut bottom = y + line;
    if names.gets.is_some() {
        let top = if bottom > 0.0 { bottom + gap } else { 0.0 };
        let wide = button(GETS, true).min(width);
        let count = names.count.as_ref().map_or(0.0, |c| width_of(c, TypeRole::UiSmall));
        out.push((Part::Gets, Bounds { origin: point(width - wide, top), size: size(wide, press) }));
        bottom = top + press;
        if count > 0.0 {
            let beside = count + gap + wide <= width;
            let at = if beside { point(0.0, top) } else { point(0.0, bottom) };
            out.push((Part::Count, Bounds { origin: at, size: size(width.min(count + gap), press) }));
            bottom = bottom.max(at.y + press);
        }
        // The keyboard goes from left to right.
        let n = out.len();
        if count > 0.0 {
            out.swap(n - 1, n - 2);
        }
    }
    (out, bottom)
}

/// The height under the field of a text, the gap over it included.
pub fn height(names: Option<&Rc<Names>>, width: f32) -> f32 {
    names.map_or(0.0, |n| layout(n, width).1 + tk::space(Space::Xs) * 1.5)
}

#[cfg(test)]
#[path = "names_tests.rs"]
mod tests;
