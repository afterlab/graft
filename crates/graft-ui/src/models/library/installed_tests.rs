//! Installed: which lines there are for a choice, in which order, and what they say.

use super::super::catalog::tests::{all as cards, declared, info};
use super::*;
use core::prelude::v1::test;
use graft_core::{InstalledModel, SameFiles, TrashedModels};

pub(crate) const NOW: u64 = 1_790_000_000_000;

fn file(name: &str, kind: &str, days: Option<u64>) -> InstalledFile {
    let leaf = name.rsplit('/').next().unwrap_or(name);
    InstalledFile {
        // One separator on every system: the ids of the lines hold the path as text.
        path: format!("/models/{name}").into(),
        name: name.to_owned(),
        title: leaf.trim_end_matches(".safetensors").to_owned(),
        kind: kind.to_owned(),
        bytes: 1_000_000_000,
        folder: "/models".into(),
        last_used_ms: days.map(|d| NOW - d * DAY_MS),
        ..Default::default()
    }
}

/// Photo One with its reader, Clip (which shares the reader), a checkpoint and a LoRA of one's own, the LoRA twice.
pub(crate) fn some() -> InstalledModels {
    let model =
        |id: &str, title: &str, section: &str, own: usize, parts: Vec<usize>| InstalledModel {
            card: format!("p/{id}"),
            title: title.to_owned(),
            maker: format!("{title} Labs"),
            section: section.to_owned(),
            versions: vec!["big".to_owned()],
            own: vec![own],
            parts,
        };
    let mut files = vec![
        file("unet/photo.safetensors", "diffusion_model", Some(3)),
        file("te/reader.safetensors", "text_encoder", Some(1)),
        file("unet/clip.safetensors", "diffusion_model", Some(40)),
        file("checkpoints/mine.safetensors", "checkpoint", Some(2)),
        file("loras/style.safetensors", "lora", None),
        file("loras/old/style copy.safetensors", "lora", None),
    ];
    files[4].arch = Some("sdxl".to_owned());
    files[5].kept = Some(graft_core::Kept::ReadOnly);
    InstalledModels {
        models: vec![
            model("clip", "Clip", "video", 2, vec![1]),
            model("photo", "Photo One", "pictures", 0, vec![1]),
        ],
        files,
        same: vec![SameFiles {
            files: vec![4, 5],
            bytes: 1_000_000_000,
        }],
        bytes: 6_000_000_000,
        free_bytes: Some(453_000_000_000),
        since_ms: NOW - 50 * DAY_MS,
        ..Default::default()
    }
}

fn shown(all: &InstalledModels, choice: &Choice) -> Vec<String> {
    let rows = lines(all, &cards(), choice, NOW).into_iter();
    rows.map(|row| match row {
        Row::Cards(ids) => match item_of(all, &ids[0]).expect("an item of the list") {
            Item::Model(at) => all.models[at].title.clone(),
            Item::File(at) => all.files[at].title.clone(),
            Item::Trashed(at) => format!("trash {}", all.trash[at].title),
        },
        Row::Other(Line::Shelf(Between::Heading(title, _))) => format!("# {title}"),
        Row::Other(Line::Shelf(Between::Same(count, each, _))) => format!("Same({count}, {each})"),
        Row::Other(Line::Shelf(b)) => format!("{b:?}"),
        Row::Other(line) => format!("{line:?}"),
    })
    .filter(|l| l != "End" && l != "Columns")
    .collect()
}

#[test]
fn a_model_is_one_line_and_files_of_ones_own_stand_below() {
    let all = some();
    let mut choice = Choice::default();
    let own = "# Files of your own";
    assert_eq!(
        shown(&all, &choice),
        ["Photo One", "Clip", own, "mine", "style", "style copy"],
        "the ones used last first; the reader both share is folded into them"
    );
    choice.sort = Sort::Name;
    assert_eq!(shown(&all, &choice)[..2], ["Clip", "Photo One"]);
    choice.of = Some(Type::Section("video"));
    assert_eq!(shown(&all, &choice), ["Clip"]);
    choice.of = Some(Type::Kind("text_encoder".into()));
    assert!(
        shown(&all, &choice).contains(&"reader".to_owned()),
        "a kind of file finds the parts of the models too"
    );
}

#[test]
fn the_search_finds_names_files_and_says_when_there_is_nothing() {
    let all = some();
    let find = |query: &str| {
        let choice = Choice {
            query: query.to_owned(),
            ..Choice::default()
        };
        shown(&all, &choice)
    };
    assert_eq!(find("photo"), ["Photo One"]);
    assert_eq!(
        find("reader.safe"),
        ["Photo One", "Clip"],
        "by a file of it"
    );
    assert_eq!(find("sdxl"), ["# Files of your own", "style"]);
    assert_eq!(find("zzz"), ["Nothing(\"No installed model for “zzz”\")"]);
}

#[test]
fn copies_unused_ones_and_the_trash_are_lists_of_their_own() {
    let mut all = some();
    let only = |all: &InstalledModels, only| {
        let choice = Choice {
            only,
            ..Choice::default()
        };
        shown(all, &choice)
    };
    let same = "Same(2, 1000000000)";
    assert_eq!(only(&all, Only::Copies), [same, "style", "style copy"]);
    // Noted for fifty days and never used counts as long unused.
    let unused = ["Clip", "# Files of your own", "style", "style copy"];
    assert_eq!(only(&all, Only::Unused), unused);
    all.since_ms = NOW - 5 * DAY_MS;
    assert!(
        only(&all, Only::Unused)[0].starts_with("Nothing"),
        "nothing is said while Graft has not looked for a month"
    );
    assert!(only(&all, Only::Trash)[0].starts_with("Nothing"));
    all.trash.push(TrashedModels {
        id: "t1".into(),
        title: "Sketch".into(),
        bytes: 1,
        at_ms: NOW,
        files: vec![vec!["/models/s.safetensors".into()]],
    });
    assert_eq!(only(&all, Only::Trash), ["trash Sketch"]);
}

#[test]
fn a_declared_file_without_its_model_is_no_file_of_ones_own() {
    let mut all = some();
    all.files[4].declared = Some(("p".into(), "style".into()));
    let catalog = Catalog::new(
        vec![info("photo", "Photo One", "pictures", true, "free")],
        vec![declared("style", "lora", 3)],
        None,
        Default::default(),
    );
    let rows = lines(&all, &catalog, &Choice::default(), NOW);
    let headings = rows.iter().filter_map(|r| match r {
        Row::Other(Line::Shelf(Between::Heading(title, _))) => Some(*title),
        _ => None,
    });
    let headings: Vec<_> = headings.collect();
    assert_eq!(headings, ["Files of your own", "Single parts"]);
}

#[test]
fn sizes_times_and_folders_read_short() {
    let all = some();
    assert_eq!(
        summary(&all),
        format!(
            "2 models and 3 other files, {} on this PC, {} free",
            size_label(all.bytes),
            size_label(453_000_000_000)
        )
    );
    let mut one = some();
    one.models.truncate(1);
    one.files.clear();
    assert!(short_summary(&one).starts_with("1 model, "));
    let zone = jiff::tz::TimeZone::UTC;
    assert_eq!(used(NOW, NOW, &zone), "Today");
    assert_eq!(used(NOW - DAY_MS, NOW, &zone), "Yesterday");
    assert_eq!(used(NOW - 3 * DAY_MS, NOW, &zone), "3 days ago");
    assert_eq!(used(NOW - 90 * DAY_MS, NOW, &zone), "23 Jun 2026");
    let slash = std::path::MAIN_SEPARATOR;
    let mut all = all;
    assert_eq!(
        folder_label(&all, &all.files[4]),
        format!("models{slash}loras")
    );
    all.files[4].folder = "/ComfyUI/models".into();
    all.files[4].path = "/ComfyUI/models/loras/style.safetensors".into();
    assert_eq!(
        folder_label(&all, &all.files[4]),
        format!("ComfyUI{slash}loras")
    );
    all.downloads = "/ComfyUI/models".into();
    assert_eq!(folder_label(&all, &all.files[4]), "Graft models");
    let deep = Path::new("/srv").join("a").join("b").join("loras");
    assert_eq!(short_folder(&deep), format!("…{slash}loras"));
    let home = directories::UserDirs::new().expect("a home folder");
    let near = home.home_dir().join("models");
    assert_eq!(short_folder(&near), format!("~{slash}models"));
}

#[test]
fn what_stays_is_said_in_the_question() {
    let mut all = some();
    let photo = vec![all.files[0].path.clone()];
    assert_eq!(shelf::concern(&all, &photo), None, "nothing uses it now");
    all.files[0].used_by = vec![
        ModelUse {
            title: "Poster".into(),
            path: None,
            doc: Some("d1".into()),
        },
        ModelUse {
            title: "Card".into(),
            path: Some("/w/card.graft".into()),
            doc: None,
        },
    ];
    let said = shelf::concern(&all, &photo).expect("it asks");
    assert!(
        said.contains("“Poster” uses it") && said.contains("1 saved workflow"),
        "{said}"
    );
    all.files[0].used_by.remove(0);
    assert_eq!(
        shelf::concern(&all, &photo),
        None,
        "a saved one alone does not ask"
    );
    all.files[0].in_run = true;
    let said = shelf::concern(&all, &photo).expect("it asks");
    assert!(said.contains("run"), "{said}");
}
