//! What the picker lists, in which order, and what each row says: pure, so that a test can read it.
//!
//! In the order of use: the one that answers now; what is on this PC and runs; the user's own programs (Claude Agent,
//! Codex); what can be downloaded, the one recommended for this card first; what cannot run here, folded to one line; and a
//! file of the user's own.

use graft_assistant::{
    models::{Choice, Fit, Found, MODELS, Model, Pc},
    outside::{Agent, Row as Program},
};
use std::{
    collections::{HashMap, HashSet},
    path::PathBuf,
};

use crate::dialog::Ask;

/// What a row stands for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Pick {
    /// A model of the assistant's list, by id.
    Listed(String),
    /// A file of the user's own.
    File(PathBuf),
    Program(Agent),
    /// None of the programs is installed: where that is explained.
    Agents,
    /// The line that opens and folds what cannot run here.
    Fold,
    /// "Use a model file…"
    OwnFile,
}

impl Pick {
    /// What to answer with; none for a row that is no model.
    pub fn choice(&self) -> Option<Choice> {
        Some(match self {
            Self::Listed(id) => Choice::Listed(id.clone()),
            Self::File(path) => Choice::File(path.clone()),
            Self::Program(agent) => Choice::Outside(*agent),
            Self::Agents | Self::Fold | Self::OwnFile => return None,
        })
    }

    /// The id `Picked::id` has for it: tells which row is the one in use.
    pub fn id(&self) -> String {
        match self {
            Self::Listed(id) => id.clone(),
            Self::File(path) => path.to_string_lossy().into_owned(),
            Self::Program(agent) => agent.id().to_owned(),
            Self::Agents | Self::Fold | Self::OwnFile => String::new(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Section {
    InUse,
    OnThisPc,
    Programs,
    ToDownload,
    /// What this PC cannot run, whether its files are here or not.
    NotHere,
    OwnFile,
}

impl Section {
    /// The heading over its rows; the last two begin with a row that says it.
    pub fn title(self) -> Option<&'static str> {
        match self {
            Self::InUse => Some("In use"),
            Self::OnThisPc => Some("Ready on this PC"),
            Self::Programs => Some("Your own programs"),
            Self::ToDownload => Some("Download"),
            Self::NotHere | Self::OwnFile => None,
        }
    }
}

/// One row of the picker.
#[derive(Clone, Debug, PartialEq)]
pub struct Item {
    pub pick: Pick,
    pub title: String,
    /// What it is good at; for a file of the user's, what it is.
    pub about: String,
    /// Bytes on disk (all its files); 0 for a program.
    pub size: u64,
    pub fit: Option<Fit>,
    pub recommended: bool,
    /// The one that answers now.
    pub current: bool,
    pub section: Section,
    /// Its files are on this PC.
    pub here: bool,
    /// Of a program: where the words go, in full.
    pub notice: Option<String>,
    /// A program that needs a download first: "209 MB, once".
    pub download: Option<String>,
}

/// What the picker knows.
pub struct Known<'a> {
    pub pc: &'a Pc,
    /// `Picked::id` of the model that answers now.
    pub current: Option<&'a str>,
    pub found: &'a [Found],
    /// Ids of the listed models whose files are here, whole.
    pub here: &'a HashSet<String>,
    pub programs: &'a [Program],
    /// What the last answer said of the sign-in in a program.
    pub signed_in: &'a HashMap<Agent, bool>,
}

impl Item {
    /// It can answer, now or after its download.
    pub fn runs(&self) -> bool {
        !matches!(self.fit, Some(Fit::No))
    }

    /// Its files may be moved to the trash.
    pub fn removable(&self) -> bool {
        self.here && matches!(self.pick, Pick::Listed(_))
    }

    /// A row that is no model.
    fn line(pick: Pick, title: impl Into<String>, about: &str, section: Section) -> Self {
        Self {
            pick,
            title: title.into(),
            about: about.to_owned(),
            size: 0,
            fit: None,
            recommended: false,
            current: false,
            section,
            here: false,
            notice: None,
            download: None,
        }
    }
}

fn fit_rank(fit: Fit) -> u8 {
    match fit {
        Fit::Card { .. } => 0,
        Fit::Slow => 1,
        Fit::No => 2,
    }
}

fn listed(model: &Model, known: &Known, recommended: Option<&str>) -> Item {
    let here = known.here.contains(&model.id);
    let pick = Pick::Listed(model.id.clone());
    Item {
        current: known.current == Some(pick.id().as_str()),
        title: model.title.clone(),
        about: model.good_at.clone(),
        size: model.size(),
        fit: Some(model.fit(known.pc)),
        recommended: recommended == Some(model.id.as_str()),
        pick,
        section: match here {
            true => Section::OnThisPc,
            false => Section::ToDownload,
        },
        here,
        notice: None,
        download: None,
    }
}

fn found(f: &Found, known: &Known) -> Item {
    let file = f.path.file_name().unwrap_or_default().to_string_lossy();
    let sees = if f.sees { "Sees pictures" } else { "Text only" };
    let pick = Pick::File(f.path.clone());
    Item {
        current: known.current == Some(pick.id().as_str()),
        title: f.title.clone(),
        about: format!("{file} · {sees}"),
        size: f.size,
        fit: Some(f.fit),
        recommended: false,
        pick,
        section: Section::OnThisPc,
        here: true,
        notice: None,
        download: None,
    }
}

fn program(row: &Program, known: &Known) -> Item {
    let pick = Pick::Program(row.agent);
    // Graft does not ask the program: it knows what the last answer said.
    let sign_in = match known.signed_in.get(&row.agent) {
        Some(true) => "Signed in".to_owned(),
        Some(false) => "Not signed in".to_owned(),
        None => "Uses your sign-in".to_owned(),
    };
    Item {
        current: known.current == Some(pick.id().as_str()),
        title: row.title.to_owned(),
        about: format!("Messages go to {} · {sign_in}", row.agent.company()),
        size: 0,
        fit: None,
        recommended: false,
        pick,
        section: Section::Programs,
        here: false,
        notice: Some(row.notice.clone()),
        download: row.download.clone(),
    }
}

/// Every row that matches the search (all its words are somewhere in the row), group by group. `open`: what cannot run
/// here is shown too; a search looks there as well.
pub fn items(known: &Known, query: &str, open: bool) -> Vec<Item> {
    let recommended = known.pc.recommended().map(|m| m.id.as_str());
    let models = MODELS.iter().map(|m| listed(m, known, recommended));
    let files = known.found.iter().map(|f| found(f, known));
    let programs = known.programs.iter().map(|p| program(p, known));
    let mut all: Vec<Item> = models.chain(files).chain(programs).collect();
    for item in &mut all {
        if item.current {
            item.section = Section::InUse;
        } else if !item.runs() {
            item.section = Section::NotHere;
        }
    }
    let words: Vec<String> = query.split_whitespace().map(str::to_lowercase).collect();
    if !words.is_empty() {
        all.retain(|i| {
            let text = format!("{} {}", i.title, i.about).to_lowercase();
            words.iter().all(|w| text.contains(w))
        });
        sort(&mut all);
        return all;
    }
    if known.programs.is_empty() {
        let about = "Not installed. Preferences shows how";
        let title = "Claude Code or Codex";
        all.push(Item::line(Pick::Agents, title, about, Section::Programs));
    }
    let cannot = all.iter().filter(|i| i.section == Section::NotHere).count();
    if !open {
        all.retain(|i| i.section != Section::NotHere);
    }
    if cannot > 0 {
        let title = not_here(cannot, known.pc.card.is_some());
        all.push(Item::line(Pick::Fold, title, "", Section::NotHere));
    }
    let own = Item::line(Pick::OwnFile, "Use a model file…", "", Section::OwnFile);
    all.push(own);
    sort(&mut all);
    all
}

/// Group by group; in a group the recommended one first, then what the card runs well, then slowly.
fn sort(all: &mut [Item]) {
    all.sort_by_key(|i| {
        let first = !(i.recommended || i.pick == Pick::Fold);
        (i.section as u8, first, i.fit.map_or(0, fit_rank))
    });
}

/// "6 models need an NVIDIA graphics card".
fn not_here(n: usize, card: bool) -> String {
    let what = match card {
        true => "a larger graphics card",
        false => "an NVIDIA graphics card",
    };
    match n {
        1 => format!("1 model needs {what}"),
        n => format!("{n} models need {what}"),
    }
}

/// Where row `at` stands among everything the list draws: each group has its heading before it.
pub fn place(items: &[Item], at: usize) -> usize {
    let mut section = None;
    let mut headings = 0;
    for item in items.iter().take(at + 1) {
        if section != Some(item.section) {
            section = Some(item.section);
            headings += usize::from(item.section.title().is_some());
        }
    }
    at + headings
}

/// A model that is ready and can look at pictures: offered where the one in use cannot. The recommended one first.
pub fn seeing(known: &Known) -> Option<(Choice, String)> {
    let recommended = known.pc.recommended().map(|m| m.id.as_str());
    // Every model of the list has its picture file.
    let ready = |m: &&Model| known.here.contains(&m.id) && !matches!(m.fit(known.pc), Fit::No);
    let mut listed: Vec<&Model> = MODELS.iter().filter(ready).collect();
    listed.sort_by_key(|m| {
        let rank = fit_rank(m.fit(known.pc));
        (rank, recommended != Some(m.id.as_str()))
    });
    if let Some(m) = listed.first() {
        return Some((Choice::Listed(m.id.clone()), short(&m.title).to_owned()));
    }
    let file = (known.found.iter()).find(|f| f.sees && !matches!(f.fit, Fit::No))?;
    Some((Choice::File(file.path.clone()), file.title.clone()))
}

/// "Qwen3.5 9B, high quality" on the closed button: "Qwen3.5 9B".
pub fn short(title: &str) -> &str {
    title.split(',').next().unwrap_or(title).trim()
}

/// What is asked before a model goes to the trash: the one that answers now is unloaded first, by the same button.
pub fn removal(item: &Item) -> Ask {
    let size = super::words::size(item.size);
    let back =
        format!("You can restore it from there; its {size} are free once the trash is emptied.");
    let title = format!("Move {} to the trash?", item.title);
    match item.current {
        true => Ask::new(title, "Unload and Move to Trash")
            .text(format!("It answers now and is unloaded first. {back}")),
        false => Ask::new(title, "Move to Trash").text(back),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use graft_assistant::models::LONG_CONTEXT;
    use graft_core::host::Card;
    use std::collections::HashSet;

    fn pc(gib: u64) -> Pc {
        let card = Card {
            name: "NVIDIA GeForce RTX 4090".into(),
            total: gib << 30,
        };
        Pc::with(if gib == 0 { Vec::new() } else { vec![card] }, 64 << 30)
    }

    fn own() -> Found {
        Found {
            path: "/models/text_encoders/qwen3-vl-8b.safetensors".into(),
            title: "Qwen3-VL 8B".into(),
            size: 17_000_000_000,
            sees: true,
            fit: Fit::Card {
                context: LONG_CONTEXT,
            },
        }
    }

    fn rows(pc: &Pc, here: &[&str], current: Option<&str>, query: &str) -> Vec<Item> {
        let here: HashSet<String> = here.iter().map(|s| (*s).to_owned()).collect();
        let found = [own()];
        let programs = Vec::new();
        let known = Known {
            pc,
            current,
            found: &found,
            here: &here,
            programs: &programs,
            signed_in: &HashMap::new(),
        };
        items(&known, query, true)
    }

    fn ids(rows: &[Item]) -> Vec<String> {
        rows.iter().map(|r| r.pick.id()).collect()
    }

    #[test]
    fn what_is_here_comes_first_the_one_in_use_at_the_top() {
        let all = rows(
            &pc(24),
            &["qwen3.5-9b", "qwen3.5-4b"],
            Some("qwen3.5-4b"),
            "",
        );
        assert_eq!(all[0].pick, Pick::Listed("qwen3.5-4b".into()));
        assert!(all[0].current && all[0].section == Section::InUse);
        assert_eq!(all.iter().filter(|i| i.current).count(), 1);
        let here: Vec<_> = all
            .iter()
            .filter(|i| i.section == Section::OnThisPc)
            .collect();
        assert!(here.iter().all(|i| i.here));
        // The user's own file is listed among them, and a listed model that is here is not offered again.
        assert!(here.iter().any(|i| matches!(&i.pick, Pick::File(_))));
        let away: Vec<_> = all
            .iter()
            .filter(|i| i.section == Section::ToDownload)
            .collect();
        assert_eq!(away.len(), 4);
        assert!(
            away.iter()
                .all(|i| i.pick != Pick::Listed("qwen3.5-9b".into()))
        );
    }

    #[test]
    fn the_recommended_download_leads_and_what_does_not_fit_comes_last() {
        let all = rows(&pc(12), &[], None, "");
        // What does not fit is under its own line, after what does.
        let away: Vec<_> = all
            .iter()
            .filter(|i| matches!(i.pick, Pick::Listed(_)))
            .collect();
        assert_eq!(
            away[0].pick,
            Pick::Listed("qwen3.5-9b-q8".into()),
            "12 GB: the 9B, high quality"
        );
        assert!(away[0].recommended && away.iter().filter(|i| i.recommended).count() == 1);
        let ranks: Vec<u8> = away.iter().map(|i| fit_rank(i.fit.unwrap())).collect();
        assert!(ranks[1..].windows(2).all(|w| w[0] <= w[1]), "{ranks:?}");
        assert_eq!(
            away.last().unwrap().pick,
            Pick::Listed("qwen3.8-27b".into())
        );
    }

    #[test]
    fn without_a_card_nothing_is_recommended() {
        let all = rows(&pc(0), &[], None, "");
        assert!(all.iter().all(|i| !i.recommended));
    }

    #[test]
    fn the_search_takes_every_word_in_any_part_of_a_row() {
        assert_eq!(ids(&rows(&pc(24), &[], None, "gemma")), ["gemma-4-12b"]);
        assert_eq!(ids(&rows(&pc(24), &[], None, "QWEN 27B")), ["qwen3.8-27b"]);
        assert_eq!(rows(&pc(24), &[], None, "no such model").len(), 0);
        // The file of the user's own is found by its file name too.
        let by_file = rows(&pc(24), &[], None, "safetensors");
        assert!(matches!(by_file[0].pick, Pick::File(_)));
    }

    #[test]
    fn removing_the_model_in_use_says_so_and_unloads_it_first() {
        let all = rows(
            &pc(24),
            &["qwen3.5-9b", "qwen3.5-4b"],
            Some("qwen3.5-4b"),
            "",
        );
        let item = |id: &str| all.iter().find(|i| i.pick.id() == id).unwrap();
        let (title, say, yes) = removal(item("qwen3.5-4b")).words();
        assert!(
            title.starts_with("Move Qwen3.5 4B") && title.ends_with(" to the trash?"),
            "{title}"
        );
        assert!(
            say.contains("answers now") && say.contains("unloaded first"),
            "{say}"
        );
        assert_eq!(yes, "Unload and Move to Trash");
        let (_, say, yes) = removal(item("qwen3.5-9b")).words();
        assert!(
            say.contains("restore it") && !say.contains("unloaded"),
            "{say}"
        );
        assert_eq!(yes, "Move to Trash");
    }

    fn codex() -> Program {
        Program {
            agent: Agent::Codex,
            title: "Codex",
            about: "Runs Codex on this PC",
            notice: Agent::Codex.notice(),
            download: None,
        }
    }

    #[test]
    fn programs_say_where_the_words_go_and_what_is_known_of_the_sign_in() {
        let (here, found, row) = (HashSet::new(), Vec::new(), [codex()]);
        let list = |current, signed_in: &HashMap<Agent, bool>| {
            let known = Known {
                pc: &pc(24),
                current,
                found: &found,
                here: &here,
                programs: &row,
                signed_in,
            };
            items(&known, "", false)
        };
        let all = list(None, &HashMap::new());
        // Nothing is on this PC: the program comes before every download.
        assert_eq!(all[0].pick, Pick::Program(Agent::Codex));
        assert!(all[0].about == "Messages go to OpenAI · Uses your sign-in");
        assert!(
            all[0]
                .notice
                .as_deref()
                .is_some_and(|n| n.contains("OpenAI"))
        );
        let out = list(None, &HashMap::from([(Agent::Codex, false)]));
        assert!(out[0].about.ends_with("Not signed in"));
        let used = list(Some("codex"), &HashMap::from([(Agent::Codex, true)]));
        assert!(used[0].current && used[0].section == Section::InUse);
        assert!(used[0].about.ends_with("· Signed in"));
        assert_eq!(
            Pick::Program(Agent::Codex).choice(),
            Some(Choice::Outside(Agent::Codex))
        );
    }

    #[test]
    fn what_cannot_run_here_is_one_line_until_it_is_opened_or_searched() {
        let (here, found) = (HashSet::new(), Vec::new());
        let known = Known {
            pc: &pc(0),
            current: None,
            found: &found,
            here: &here,
            programs: &[codex()],
            signed_in: &HashMap::new(),
        };
        let picks = |query: &str, open| -> Vec<Pick> {
            let all = items(&known, query, open);
            all.into_iter().map(|i| i.pick).collect()
        };
        let closed = [Pick::Program(Agent::Codex), Pick::Fold, Pick::OwnFile];
        assert_eq!(picks("", false), closed);
        let title = &items(&known, "", false)[1].title;
        assert_eq!(title, "6 models need an NVIDIA graphics card");
        let open = picks("", true);
        assert_eq!(open.len(), 3 + MODELS.len());
        assert_eq!((&open[1], open.last()), (&Pick::Fold, Some(&Pick::OwnFile)));
        assert_eq!(picks("gemma", false), [Pick::Listed("gemma-4-12b".into())]);
        assert_eq!(not_here(1, true), "1 model needs a larger graphics card");
    }

    #[test]
    fn a_row_is_found_among_the_headings() {
        let all = rows(&pc(24), &["qwen3.5-4b"], Some("qwen3.5-4b"), "");
        // Its heading, the row; the next heading, the row after it.
        assert_eq!((place(&all, 0), place(&all, 1)), (1, 3));
        let headings = [
            Section::InUse,
            Section::OnThisPc,
            Section::Programs,
            Section::ToDownload,
        ];
        assert_eq!(place(&all, all.len() - 1), all.len() - 1 + headings.len());
    }

    #[test]
    fn a_model_that_sees_is_offered_when_one_is_ready() {
        let found = [own()];
        let offered = |here: &[&str], found: &[Found]| {
            let here: HashSet<String> = here.iter().map(|s| (*s).to_owned()).collect();
            let known = Known {
                pc: &pc(24),
                current: None,
                found,
                here: &here,
                programs: &[],
                signed_in: &HashMap::new(),
            };
            seeing(&known).map(|(_, title)| title)
        };
        assert_eq!(
            offered(&["qwen3.5-9b-q8"], &found).as_deref(),
            Some("Qwen3.5 9B")
        );
        assert_eq!(offered(&[], &found).as_deref(), Some("Qwen3-VL 8B"));
        assert_eq!(offered(&[], &[]), None);
    }
}
