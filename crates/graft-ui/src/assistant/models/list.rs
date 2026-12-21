//! What the picker lists, in which order, and what each row says: pure, so that a test can read it.
//!
//! Three groups: "On this PC" (what is here and can answer), "To download" (the list of the assistant, the one
//! recommended for this card first) and the user's own programs (Claude Agent, Codex) when they are installed.

use graft_assistant::{
    models::{Choice, Fit, Found, MODELS, Model, Pc},
    outside::{Agent, Row as Program},
};
use std::{collections::HashSet, path::PathBuf};

/// What a row stands for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Pick {
    /// A model of the assistant's list, by id.
    Listed(String),
    /// A file of the user's own.
    File(PathBuf),
    Program(Agent),
}

impl Pick {
    pub fn choice(&self) -> Choice {
        match self {
            Self::Listed(id) => Choice::Listed(id.clone()),
            Self::File(path) => Choice::File(path.clone()),
            Self::Program(agent) => Choice::Outside(*agent),
        }
    }

    /// The id `Picked::id` has for it: tells which row is the one in use.
    pub fn id(&self) -> String {
        match self {
            Self::Listed(id) => id.clone(),
            Self::File(path) => path.to_string_lossy().into_owned(),
            Self::Program(agent) => agent.id().to_owned(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Section {
    OnThisPc,
    ToDownload,
    Programs,
}

impl Section {
    pub fn title(self) -> &'static str {
        match self {
            Self::OnThisPc => "On this PC",
            Self::ToDownload => "To download",
            Self::Programs => "Programs of your own",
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
    /// Under a program's row: where the words go.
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
}

fn fit_rank(fit: Fit) -> u8 {
    match fit {
        Fit::Card { .. } => 0,
        Fit::Slow => 1,
        Fit::No => 2,
    }
}

fn listed(model: &Model, known: &Known, recommended: Option<&str>, section: Section) -> Item {
    let pick = Pick::Listed(model.id.clone());
    Item {
        current: known.current == Some(pick.id().as_str()),
        title: model.title.clone(),
        about: model.good_at.clone(),
        size: model.size(),
        fit: Some(model.fit(known.pc)),
        recommended: recommended == Some(model.id.as_str()),
        pick,
        section,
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
        notice: None,
        download: None,
    }
}

fn program(row: &Program, known: &Known) -> Item {
    let pick = Pick::Program(row.agent);
    Item {
        current: known.current == Some(pick.id().as_str()),
        title: row.title.to_owned(),
        about: row.about.to_owned(),
        size: 0,
        fit: None,
        recommended: false,
        pick,
        section: Section::Programs,
        notice: Some(row.notice.clone()),
        download: row.download.clone(),
    }
}

/// Every row that matches the search (all its words are somewhere in the row), group by group.
pub fn items(known: &Known, query: &str) -> Vec<Item> {
    let recommended = known.pc.recommended().map(|m| m.id.as_str());
    let (mut here, mut away): (Vec<Item>, Vec<Item>) = (Vec::new(), Vec::new());
    for model in MODELS.iter() {
        let on_pc = known.here.contains(&model.id);
        let section = if on_pc {
            Section::OnThisPc
        } else {
            Section::ToDownload
        };
        let item = listed(model, known, recommended, section);
        if on_pc {
            here.push(item)
        } else {
            away.push(item)
        }
    }
    // The best first: what the card runs well, then slowly, then not.
    away.sort_by_key(|i| (!i.recommended, i.fit.map_or(0, fit_rank)));
    here.extend(known.found.iter().map(|f| found(f, known)));
    // The one that answers now is the first of its group.
    here.sort_by_key(|i| !i.current);
    let programs = known.programs.iter().map(|p| program(p, known));
    let all = here.into_iter().chain(away).chain(programs);
    let words: Vec<String> = query.split_whitespace().map(str::to_lowercase).collect();
    all.filter(|i| {
        let text = format!("{} {}", i.title, i.about).to_lowercase();
        words.iter().all(|w| text.contains(w))
    })
    .collect()
}

/// What the row asks before it moves a model to the trash, and what its yes is called: the model that answers now is
/// unloaded first, by the same button.
pub fn removal(item: &Item) -> (String, &'static str) {
    if item.current {
        let say = format!(
            "{} answers now. Unload it and move it to the trash? You can restore it from there.",
            item.title
        );
        (say, "Unload and move to Trash")
    } else {
        let say = format!(
            "Move {} ({}) to the trash? You can restore it from there.",
            item.title,
            super::words::size(item.size)
        );
        (say, "Move to Trash")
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
        };
        items(&known, query)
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
        let here: Vec<_> = all
            .iter()
            .filter(|i| i.section == Section::OnThisPc)
            .collect();
        assert_eq!(here[0].pick, Pick::Listed("qwen3.5-4b".into()));
        assert!(here[0].current && !here[1].current);
        // The user's own file is listed among them, and a listed model that is here is not offered again.
        assert!(here.iter().any(|i| matches!(&i.pick, Pick::File(_))));
        let away: Vec<_> = all
            .iter()
            .filter(|i| i.section == Section::ToDownload)
            .collect();
        assert_eq!(away.len(), 3);
        assert!(
            away.iter()
                .all(|i| i.pick != Pick::Listed("qwen3.5-9b".into()))
        );
    }

    #[test]
    fn the_recommended_download_leads_and_what_does_not_fit_comes_last() {
        let all = rows(&pc(12), &[], None, "");
        let away: Vec<_> = all
            .iter()
            .filter(|i| i.section == Section::ToDownload)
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
        let (say, yes) = removal(item("qwen3.5-4b"));
        assert!(
            say.contains("answers now") && say.contains("Unload"),
            "{say}"
        );
        assert_eq!(yes, "Unload and move to Trash");
        let (say, yes) = removal(item("qwen3.5-9b"));
        assert!(
            say.starts_with("Move Qwen3.5 9B (") && say.contains("trash"),
            "{say}"
        );
        assert_eq!(yes, "Move to Trash");
    }

    #[test]
    fn programs_stand_last_with_their_notice() {
        let row = Program {
            agent: Agent::Codex,
            title: "Codex",
            about: "Runs the Codex on this PC",
            notice: Agent::Codex.notice(),
            download: None,
        };
        let (here, found) = (HashSet::new(), Vec::new());
        let known = Known {
            pc: &pc(24),
            current: Some("codex"),
            found: &found,
            here: &here,
            programs: &[row],
        };
        let all = items(&known, "");
        let last = all.last().unwrap();
        assert_eq!(last.pick, Pick::Program(Agent::Codex));
        assert!(last.current && last.notice.as_deref().is_some_and(|n| n.contains("OpenAI")));
        assert_eq!(
            Pick::Program(Agent::Codex).choice(),
            Choice::Outside(Agent::Codex)
        );
    }
}
