//! What the Assets tab says: types and counts, versions and what changed between them, and the sentences a screen reader
//! gets. No sentence is made anywhere else, so a card, the page and a menu say the same.

use graft_types::fs_util::size_label;
use graft_types::{
    Asset, AssetError, AssetFile, AssetKind, AssetSummary, AssetUse, AssetVersion, FileKind,
};
use jiff::tz::TimeZone;
use std::collections::{BTreeMap, HashSet};

use crate::icons::Icon;

/// The last part of a name with folders.
pub(super) fn file_name(name: &str) -> &str {
    name.rsplit('/').next().unwrap_or(name)
}

/// "Character", on a card.
pub fn kind(k: AssetKind) -> &'static str {
    match k {
        AssetKind::Character => "Character",
        AssetKind::Place => "Place",
        AssetKind::Object => "Object",
        AssetKind::Style => "Style",
        AssetKind::Picture => "Picture",
        AssetKind::Video => "Video",
        AssetKind::Sound => "Sound",
        AssetKind::Text => "Text",
        AssetKind::Other => "Other file",
    }
}

/// "Characters", in the list at the left.
pub fn kinds(k: AssetKind) -> &'static str {
    match k {
        AssetKind::Character => "Characters",
        AssetKind::Place => "Places",
        AssetKind::Object => "Objects",
        AssetKind::Style => "Styles",
        AssetKind::Picture => "Pictures",
        AssetKind::Video => "Video",
        AssetKind::Sound => "Sound",
        AssetKind::Text => "Text",
        AssetKind::Other => "Other files",
    }
}

pub fn icon(k: AssetKind) -> Icon {
    match k {
        AssetKind::Character => Icon::Person,
        AssetKind::Place => Icon::Image,
        AssetKind::Object => Icon::Object,
        AssetKind::Style => Icon::Edit,
        AssetKind::Picture => Icon::Gallery,
        AssetKind::Video => Icon::Play,
        AssetKind::Sound => Icon::Waveform,
        AssetKind::Text => Icon::TextAa,
        AssetKind::Other => Icon::File,
    }
}

pub fn count(n: usize, one: &str, many: &str) -> String {
    match n {
        1 => format!("1 {one}"),
        n => format!("{n} {many}"),
    }
}

pub fn assets(n: usize) -> String {
    count(n, "asset", "assets")
}

pub fn files(n: usize) -> String {
    count(n, "file", "files")
}

/// "Picture", for one file.
pub fn file_kind(k: FileKind) -> &'static str {
    match k {
        FileKind::Picture => "Picture",
        FileKind::Video => "Video",
        FileKind::Sound => "Sound",
        FileKind::Text => "Text",
        FileKind::Other => "Other file",
    }
}

pub fn file_icon(k: FileKind) -> Icon {
    match k {
        FileKind::Picture => Icon::Gallery,
        FileKind::Video => Icon::Play,
        FileKind::Sound => Icon::Waveform,
        FileKind::Text => Icon::TextAa,
        FileKind::Other => Icon::File,
    }
}

/// What an asset holds: "3 pictures, voice", "2 pictures, 2 sounds", "31 s" for one sound or film alone.
pub fn holds(files: &[AssetFile]) -> String {
    if let [one] = files
        && let (FileKind::Sound | FileKind::Video, Some(s)) = (one.kind, one.seconds)
    {
        return length(s);
    }
    kinds_of(files.iter().map(|f| (f.kind, f.label.as_str())))
}

/// Files by their kind: "3 pictures, voice". One sound among others goes by its label.
pub fn kinds_of<'a>(files: impl Iterator<Item = (FileKind, &'a str)>) -> String {
    let files: Vec<(FileKind, &str)> = files.collect();
    let all = [
        (FileKind::Picture, "picture", "pictures"),
        (FileKind::Video, "video", "videos"),
        (FileKind::Sound, "sound", "sounds"),
        (FileKind::Text, "text", "texts"),
        (FileKind::Other, "other file", "other files"),
    ];
    let part = |(kind, one, many): (FileKind, &str, &str)| {
        let mut of = files.iter().filter(|f| f.0 == kind);
        let label = of.next()?.1;
        Some(match of.count() + 1 {
            1 if kind == FileKind::Sound && files.len() > 1 => label.replace('_', " "),
            n => count(n, one, many),
        })
    };
    let parts: Vec<String> = all.into_iter().filter_map(part).collect();
    match parts.is_empty() {
        true => "no files".into(),
        false => parts.join(", "),
    }
}

/// "7.2 s", "31 s", "2:05 min".
pub fn length(seconds: f64) -> String {
    match seconds {
        s if s < 9.95 => {
            let text = format!("{s:.1}");
            format!(
                "{} s",
                text.strip_suffix(".0")
                    .filter(|_| s.fract() == 0.0)
                    .unwrap_or(&text)
            )
        }
        s if s < 59.5 => format!("{s:.0} s"),
        s => {
            let s = s.round() as u64;
            format!("{}:{:02} min", s / 60, s % 60)
        }
    }
}

/// At the right of a card: how many files, or how long the one sound or film is. `words`: of its text, when it was read.
pub fn amount(a: &AssetSummary, words: Option<usize>) -> String {
    match a.files.as_slice() {
        [one] => match (one.seconds, words) {
            (Some(s), _) if matches!(one.kind, FileKind::Sound | FileKind::Video) => length(s),
            (_, Some(n)) if one.kind == FileKind::Text => count(n, "word", "words"),
            _ => files(1),
        },
        all => files(all.len()),
    }
}

/// "1024 × 1024", "7.2 s": what a file is beside its size.
pub fn measure(f: &AssetFile) -> Option<String> {
    match (f.kind, f.width, f.height, f.seconds) {
        (FileKind::Sound, _, _, s) => s.map(length),
        (_, Some(w), Some(h), Some(s)) => Some(format!("{w} × {h}, {}", length(s))),
        (_, Some(w), Some(h), None) => Some(format!("{w} × {h}")),
        (_, _, _, s) => s.map(length),
    }
}

/// "1024 × 1024 · 1.8 MB", under a file in the dialog; with `name` its file name first.
pub fn facts(f: &AssetFile, name: bool) -> String {
    let name = name.then(|| f.name.clone());
    let all = name.into_iter().chain(measure(f));
    let all: Vec<String> = all.chain([size_label(f.bytes)]).collect();
    all.join(" · ")
}

pub fn bytes(files: &[AssetFile]) -> u64 {
    files.iter().map(|f| f.bytes).sum()
}

/// What a card says to someone who hears it: "mira, character, 4 files, rain film. A woman with short grey hair".
pub fn spoken(a: &AssetSummary, uses: Option<usize>, ticked: bool) -> String {
    let mut parts = vec![a.name.clone(), kind(a.kind).to_lowercase(), amount(a, None)];
    parts.extend(match uses {
        Some(0) | None => None,
        Some(n) => Some(format!("used in {}", count(n, "workflow", "workflows"))),
    });
    parts.extend(a.tags.iter().cloned());
    if ticked {
        parts.push("selected".into());
    }
    let mut said = parts.join(", ");
    if !a.description.is_empty() {
        said.push_str(". ");
        said.push_str(&a.description);
    }
    said
}

/// What a file shows, for someone who does not see it: its own description, else its label and file name.
pub fn alt(f: &AssetFile, own: Option<&String>) -> String {
    match own.filter(|t| !t.is_empty()) {
        Some(text) => format!("{}: {text}", f.label),
        None => format!("{}, {}", f.label, f.name),
    }
}

/// "today, 09:14" from the time an item has.
pub fn when(at: &str) -> String {
    when_at(at, jiff::Timestamp::now(), &TimeZone::system())
}

fn when_at(at: &str, now: jiff::Timestamp, zone: &TimeZone) -> String {
    let Ok(at) = at.parse::<jiff::Timestamp>() else {
        return String::new();
    };
    let ms = |t: jiff::Timestamp| t.as_millisecond().max(0) as u64;
    crate::models::words::ended(ms(at), ms(now), zone)
}

/// How many whole days a deleted asset still waits.
pub fn days_left(deleted: &str, now: jiff::Timestamp, keeps: u32) -> u32 {
    let Ok(at) = deleted.parse::<jiff::Timestamp>() else {
        return keeps;
    };
    let gone = (now.as_second() - at.as_second()).max(0) / 86_400;
    keeps.saturating_sub(u32::try_from(gone).unwrap_or(keeps))
}

fn named(labels: &[&str], what: &str) -> Option<String> {
    match labels {
        [] => None,
        [one] => Some(format!("{one} {what}")),
        [a, b] => Some(format!("{a} and {b} {what}")),
        all => Some(format!("{} files {what}", all.len())),
    }
}

/// What a version changed: "voice added", "side replaced, description changed". Empty for the first one.
pub fn change(now: &AssetVersion, before: Option<&AssetVersion>) -> String {
    let Some(before) = before else {
        return String::new();
    };
    let was: BTreeMap<&str, &AssetFile> = before.files.iter().map(|f| (&*f.label, f)).collect();
    let is: BTreeMap<&str, &AssetFile> = now.files.iter().map(|f| (&*f.label, f)).collect();
    let old: HashSet<&str> = before.files.iter().map(|f| f.sha256.as_str()).collect();
    let new: HashSet<&str> = now.files.iter().map(|f| f.sha256.as_str()).collect();
    let labels = |keep: &dyn Fn(&AssetFile) -> bool, of: &'_ [AssetFile]| -> Vec<String> {
        let all = of.iter().filter(|f| keep(f));
        all.map(|f| f.label.clone()).collect()
    };
    let is_new = |f: &AssetFile| !old.contains(f.sha256.as_str());
    let added = labels(&|f| is_new(f) && !was.contains_key(&*f.label), &now.files);
    let replaced = labels(&|f| is_new(f) && was.contains_key(&*f.label), &now.files);
    let renamed = labels(&|f| !is_new(f) && !was.contains_key(&*f.label), &now.files);
    let gone = |f: &AssetFile| !new.contains(f.sha256.as_str()) && !is.contains_key(&*f.label);
    let removed = labels(&gone, &before.files);
    let line = |all: &[String], what: &str| {
        let all: Vec<&str> = all.iter().map(String::as_str).collect();
        named(&all, what)
    };
    let mut parts: Vec<String> = [
        line(&added, "added"),
        line(&replaced, "replaced"),
        line(&removed, "removed"),
        line(&renamed, "renamed"),
    ]
    .into_iter()
    .flatten()
    .collect();
    if parts.is_empty() {
        let order = |v: &AssetVersion| -> Vec<String> {
            v.files.iter().map(|f| f.sha256.to_string()).collect()
        };
        let said = |v: &AssetVersion| -> Vec<Option<String>> {
            v.files.iter().map(|f| f.said.clone()).collect()
        };
        if order(now) != order(before) {
            parts.push("order changed".into());
        } else if said(now) != said(before) {
            parts.push("transcript changed".into());
        }
    }
    if now.description != before.description {
        parts.push(
            match (before.description.is_empty(), now.description.is_empty()) {
                (true, _) => "description added".into(),
                (_, true) => "description removed".into(),
                _ => "description changed".into(),
            },
        );
    }
    if now.called != before.called {
        parts.push("called something else".into());
    }
    if now.loras != before.loras {
        parts.push("LoRAs changed".into());
    }
    parts.join(", ")
}

/// The bytes a version added to those before it.
pub fn added_bytes(a: &Asset, n: u32) -> u64 {
    let mut seen: HashSet<&str> = HashSet::new();
    let mut out = 0;
    for v in &a.versions {
        out = 0;
        for f in v.files.iter().filter(|f| f.link.is_none()) {
            if seen.insert(f.sha256.as_str()) {
                out += f.bytes;
            }
        }
        if v.n == n {
            break;
        }
    }
    out
}

/// "@mira.face, @mira.body and @mira.voice send one file only".
pub fn one_file(name: &str, files: &[AssetFile]) -> Option<String> {
    let all: Vec<String> = files
        .iter()
        .map(|f| format!("@{name}.{}", f.label))
        .collect();
    let (last, first) = all.split_last()?;
    if first.is_empty() {
        return None;
    }
    Some(format!(
        "{} and {last} send one file only",
        first.join(", ")
    ))
}

/// Names in a sentence: "@mira", "@mira and @tom", "@mira, @tom and 3 more".
pub fn names<'a>(all: impl IntoIterator<Item = &'a str>) -> String {
    let all: Vec<String> = all.into_iter().map(|n| format!("@{n}")).collect();
    listed(&all, 3)
}

fn listed(all: &[String], most: usize) -> String {
    match all {
        [] => String::new(),
        [one] => one.clone(),
        all if all.len() <= most => {
            let (last, first) = all.split_last().expect("two at least");
            format!("{} and {last}", first.join(", "))
        }
        all => format!(
            "{} and {} more",
            all[..most - 1].join(", "),
            all.len() + 1 - most
        ),
    }
}

/// The question before assets go that workflows use: title and text.
pub fn delete_question(names_: &[String], uses: &[AssetUse]) -> (String, String) {
    let title = match names_ {
        [one] => format!("Delete @{one}?"),
        all => format!("Delete {}?", assets(all.len())),
    };
    let mut flows: Vec<String> = Vec::new();
    for u in uses {
        let title = format!("“{}”", u.title);
        if !flows.contains(&title) {
            flows.push(title);
        }
    }
    let (use_, it, waits) = match (flows.len(), names_.len()) {
        (1, 1) => ("uses", "it", "it waits"),
        (1, _) => ("uses", "them", "they wait"),
        (_, 1) => ("use", "it", "it waits"),
        (_, _) => ("use", "them", "they wait"),
    };
    let text = format!(
        "{} {use_} {it} and cannot run without {it}. In Deleted {waits} 30 days and can be brought back.",
        listed(&flows, 4)
    );
    (title, text)
}

/// After a Save that made a version, when open workflows hold an earlier one: "2 open workflows use version 3."
pub fn behind(open: &[&AssetUse], now: u32) -> Option<String> {
    let old: HashSet<u32> = open
        .iter()
        .map(|u| u.version)
        .filter(|v| *v != now)
        .collect();
    let n = open.iter().filter(|u| u.version != now).count();
    let which = match old.iter().next() {
        None => return None,
        Some(v) if old.len() == 1 => format!("version {v}"),
        Some(_) => "earlier versions".into(),
    };
    Some(match n {
        1 => format!("1 open workflow uses {which}."),
        n => format!("{n} open workflows use {which}."),
    })
}

/// A refusal of the library in the words of the tab.
pub fn problem(e: &AssetError) -> String {
    let text = match e {
        AssetError::NoRoom { needed } => {
            format!("Needs {} more room on the disk", size_label(*needed))
        }
        AssetError::NotFound { .. } => "It is not in the library any more".into(),
        e => e.to_string(),
    };
    let mut letters = text.chars();
    match letters.next() {
        Some(c) => c.to_uppercase().collect::<String>() + letters.as_str(),
        None => text,
    }
}

/// The same for any error of a call.
pub fn failure(e: &graft_core::CoreError) -> String {
    match e {
        graft_core::CoreError::Asset { problem: p } => problem(p),
        e => e.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use graft_types::Sha256;

    fn file(label: &str, sha: &str, bytes: u64) -> AssetFile {
        serde_json::from_value(serde_json::json!({
            "label": label, "kind": "picture", "sha256": sha, "bytes": bytes, "mime": "image/png", "name": format!("{label}.png")
        }))
        .unwrap()
    }

    fn version(n: u32, files: Vec<AssetFile>) -> AssetVersion {
        AssetVersion {
            n,
            files,
            ..AssetVersion::default()
        }
    }

    #[test]
    fn lengths_read_like_lengths() {
        let all = [7.2, 6.0, 9.0, 31.4, 59.6, 125.0].map(length);
        assert_eq!(all, ["7.2 s", "6 s", "9 s", "31 s", "1:00 min", "2:05 min"]);
    }

    #[test]
    fn a_version_says_what_it_changed() {
        let one = version(1, vec![file("face", "a", 5), file("side", "b", 2)]);
        let say = |files| change(&version(2, files), Some(&one));
        assert_eq!(change(&one, None), "");
        assert_eq!(
            say(vec![
                file("face", "a", 5),
                file("side", "b", 2),
                file("voice", "c", 1)
            ]),
            "voice added"
        );
        assert_eq!(
            say(vec![file("face", "a", 5), file("side", "z", 2)]),
            "side replaced"
        );
        assert_eq!(say(vec![file("face", "a", 5)]), "side removed");
        assert_eq!(
            say(vec![file("front", "a", 5), file("side", "b", 2)]),
            "front renamed"
        );
        assert_eq!(
            say(vec![file("side", "b", 2), file("face", "a", 5)]),
            "order changed"
        );
        let mut words = one.clone();
        words.description = "a woman".into();
        assert_eq!(change(&words, Some(&one)), "description added");
        assert_eq!(
            say(vec![
                file("x", "x", 1),
                file("y", "y", 1),
                file("z", "z", 1)
            ]),
            "3 files added, face and side removed"
        );
    }

    #[test]
    fn a_version_costs_only_what_is_new_in_it() {
        let asset: Asset = serde_json::from_value(serde_json::json!({
            "format": "graft.asset", "version": 1, "id": "as_1", "rev": 1, "name": "mira", "kind": "character", "made": "", "changed": "",
            "current": 2, "versions": []
        }))
        .unwrap();
        let versions = vec![
            version(1, vec![file("face", "a", 5), file("side", "b", 2)]),
            version(2, vec![file("face", "a", 5), file("side", "c", 7)]),
        ];
        let asset = Asset { versions, ..asset };
        assert_eq!((added_bytes(&asset, 1), added_bytes(&asset, 2)), (7, 7));
        assert_eq!(asset.versions[0].files[0].sha256, Sha256::new("a"));
    }

    #[test]
    fn a_deleted_one_waits_thirty_days() {
        let now: jiff::Timestamp = "2026-12-31T12:00:00Z".parse().unwrap();
        let left = |at| days_left(at, now, 30);
        assert_eq!(left("2026-12-31T11:00:00Z"), 30);
        assert_eq!(left("2026-12-28T12:00:00Z"), 27);
        assert_eq!(left("2026-11-01T12:00:00Z"), 0);
    }

    #[test]
    fn the_question_names_the_workflows() {
        let used = |title: &str, version| AssetUse {
            title: title.into(),
            path: None,
            doc: None,
            name: "mira".into(),
            version,
        };
        let (title, text) = delete_question(
            &["mira".into()],
            &[used("Rain film", 3), used("Voice test", 3)],
        );
        assert_eq!(title, "Delete @mira?");
        assert!(
            text.starts_with("“Rain film” and “Voice test” use it and cannot run without it."),
            "{text}"
        );
        let (a, b, c) = (used("a", 3), used("b", 3), used("c", 4));
        assert_eq!(
            behind(&[&a, &b, &c], 4).unwrap(),
            "2 open workflows use version 3."
        );
        assert_eq!(behind(&[&c], 4), None);
    }

    #[test]
    fn names_make_a_sentence() {
        assert_eq!(names(["mira"]), "@mira");
        assert_eq!(names(["mira", "tom", "kettle"]), "@mira, @tom and @kettle");
        assert_eq!(names(["a", "b", "c", "d", "e"]), "@a, @b and 3 more");
        let files = [file("face", "a", 1), file("body", "b", 1)];
        assert_eq!(
            one_file("mira", &files).unwrap(),
            "@mira.face and @mira.body send one file only"
        );
        assert_eq!(one_file("mira", &files[..1]), None);
    }
}
