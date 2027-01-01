//! What the dialog fills in for files that were dropped: a label for each, the name they share, and what they are together.
//! "pavel_front.png", "pavel_full.png" and "pavel_take3.wav" are the character pavel with face, body and voice. All of it
//! is a proposal in a field, one word to change.

use graft_types::asset_names::{clean_name, free_name, name_key};
use graft_types::{AssetKind, FileKind};
use std::collections::{BTreeSet, HashSet};

/// Words of file names and the label they stand for.
const LABELS: &[(&str, &[&str])] = &[
    (
        "face",
        &[
            "face", "front", "frontal", "portrait", "head", "headshot", "closeup", "bust",
        ],
    ),
    (
        "body",
        &[
            "body", "full", "fullbody", "figure", "whole", "standing", "outfit",
        ],
    ),
    ("side", &["side", "profile", "sideview"]),
    ("back", &["back", "rear", "behind", "backview"]),
    ("left", &["left"]),
    ("right", &["right"]),
    ("top", &["top", "above", "overhead"]),
    ("detail", &["detail", "macro"]),
    ("logo", &["logo"]),
    ("day", &["day", "daylight"]),
    ("night", &["night"]),
    ("inside", &["inside", "interior", "indoor"]),
    ("outside", &["outside", "exterior", "outdoor"]),
    (
        "voice",
        &[
            "voice", "vocal", "vocals", "speech", "talk", "talking", "spoken",
        ],
    ),
];

/// Labels only somebody has.
const PERSON: &[&str] = &["face", "body", "voice"];

/// Of a single file the name is the rest: "pavel_face.png" is pavel, but "harbour at night.png" is all of it.
const OF_SOMEBODY: &[&str] = &["face", "body", "side", "back", "voice"];

/// Words a camera, a program or a habit puts into a file name: they name nothing.
const EMPTY: &[&str] = &[
    "img",
    "image",
    "dsc",
    "dscf",
    "dscn",
    "pic",
    "picture",
    "photo",
    "screenshot",
    "screen",
    "shot",
    "scan",
    "untitled",
    "unnamed",
    "new",
    "copy",
    "final",
    "output",
    "out",
    "comfyui",
    "comfy",
    "ui",
    "graft",
    "take",
    "vid",
    "video",
    "mov",
    "clip",
    "audio",
    "sound",
    "recording",
    "rec",
    "file",
    "download",
    "view",
    "png",
    "jpg",
    "jpeg",
    "webp",
    "wav",
    "mp3",
    "mp4",
    "edit",
    "edited",
    "crop",
    "cropped",
    "small",
    "large",
    "hd",
    "4k",
    "v",
];

/// The words of a file name without its ending, lower case: "PavelFront-02" is pavel, front, 02.
fn words(name: &str) -> Vec<String> {
    let stem = match name.rsplit_once('.') {
        Some((stem, ending)) if !stem.is_empty() && ending.len() <= 5 => stem,
        _ => name,
    };
    let mut out: Vec<String> = Vec::new();
    let mut last: Option<char> = None;
    for c in stem.chars() {
        if !c.is_alphanumeric() {
            last = None;
            continue;
        }
        let new = last.is_none_or(|l| {
            (l.is_lowercase() && c.is_uppercase()) || (l.is_ascii_digit() != c.is_ascii_digit())
        });
        if new {
            out.push(String::new());
        }
        if let Some(word) = out.last_mut() {
            word.extend(c.to_lowercase());
        }
        last = Some(c);
    }
    out
}

fn label_of(word: &str) -> Option<&'static str> {
    LABELS
        .iter()
        .find(|(_, words)| words.contains(&word))
        .map(|(label, _)| *label)
}

/// Whether a word names something: no number, no camera, no program. A long row of letters and digits is an id.
fn says_something(word: &str) -> bool {
    word.chars().any(|c| !c.is_ascii_digit()) && !EMPTY.contains(&word)
}

/// What a set of files would be called.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Guess {
    /// Empty when the file names say nothing.
    pub name: String,
    pub kind: AssetKind,
    /// One for each file, all different.
    pub labels: Vec<String>,
}

/// `files`: the file names and what the files are. `has`: labels the asset has already.
pub fn guess(files: &[(String, FileKind)], has: &[String]) -> Guess {
    let all: Vec<Vec<String>> = files.iter().map(|(name, _)| words(name)).collect();
    let shared: Vec<String> = match all.as_slice() {
        [one] => one
            .iter()
            .filter(|w| !label_of(w).is_some_and(|l| OF_SOMEBODY.contains(&l)))
            .cloned()
            .collect(),
        [first, rest @ ..] => first
            .iter()
            .filter(|w| rest.iter().all(|r| r.contains(w)))
            .cloned()
            .collect(),
        [] => Vec::new(),
    };
    let named: Vec<&str> = shared
        .iter()
        .map(String::as_str)
        .filter(|w| says_something(w))
        .collect();
    let name = match named.is_empty() {
        true => String::new(),
        false => clean_name(&named.join("_"), ""),
    };

    let sounds = files.iter().filter(|(_, k)| *k == FileKind::Sound).count();
    let pictures = files
        .iter()
        .filter(|(_, k)| *k == FileKind::Picture)
        .count();
    let mut taken: HashSet<String> = has.iter().map(|l| name_key(l)).collect();
    let labels: Vec<String> = files
        .iter()
        .zip(&all)
        .map(|((_, kind), words)| {
            let known = words.iter().find_map(|w| label_of(w));
            // A picture called "voice" is a picture; a sound beside pictures is somebody's voice.
            let known = match kind {
                FileKind::Sound if known == Some("voice") => known,
                FileKind::Sound if pictures > 0 && sounds == 1 => Some("voice"),
                FileKind::Sound => None,
                _ => known.filter(|l| *l != "voice"),
            };
            let own = || {
                let own: Vec<&str> = words
                    .iter()
                    .map(String::as_str)
                    .filter(|w| files.len() > 1 && !shared.iter().any(|s| s == w))
                    .filter(|w| says_something(w))
                    .collect();
                clean_name(&own.join("_"), kind.as_str())
            };
            let label = known.map_or_else(own, str::to_owned);
            let label = free_name(&label, |key| taken.contains(key));
            taken.insert(name_key(&label));
            label
        })
        .collect();
    let kinds: BTreeSet<FileKind> = files.iter().map(|(_, k)| *k).collect();
    let person = labels.iter().any(|l| PERSON.contains(&l.as_str()));
    let kind = match kinds.first() {
        _ if person && pictures > 0 => AssetKind::Character,
        Some(kind) => AssetKind::from(files.first().map_or(*kind, |(_, k)| *k)),
        None => AssetKind::Character,
    };
    Guess { name, kind, labels }
}

/// The name of one file as an asset of its own ("4 assets").
pub fn single(name: &str) -> String {
    let all = words(name);
    let said: Vec<&str> = all
        .iter()
        .map(String::as_str)
        .filter(|w| says_something(w))
        .collect();
    match said.is_empty() {
        // Nothing better: what the file is called.
        true => clean_name(&all.join("_"), ""),
        false => clean_name(&said.join("_"), ""),
    }
}

#[cfg(test)]
mod tests {
    use super::{guess, single};
    use graft_types::{AssetKind, FileKind};

    fn of(files: &[&str]) -> (String, AssetKind, String) {
        let files: Vec<_> = files
            .iter()
            .map(|f| {
                let kind = match f.rsplit('.').next().unwrap() {
                    "wav" | "mp3" => FileKind::Sound,
                    "mp4" => FileKind::Video,
                    "txt" => FileKind::Text,
                    _ => FileKind::Picture,
                };
                (f.to_string(), kind)
            })
            .collect();
        let g = guess(&files, &[]);
        (g.name, g.kind, g.labels.join(" "))
    }

    #[test]
    fn the_four_files_of_a_character_are_one_asset() {
        let (name, kind, labels) = of(&[
            "pavel_front.png",
            "pavel_full.png",
            "pavel-side.jpg",
            "pavel_take3.wav",
        ]);
        assert_eq!(
            (&*name, kind, &*labels),
            ("pavel", AssetKind::Character, "face body side voice")
        );
        let (name, _, labels) = of(&["AnnaLeePortrait.png", "AnnaLeeBody2.png"]);
        assert_eq!((&*name, &*labels), ("anna_lee", "face body"));
    }

    #[test]
    fn labels_differ_and_say_what_the_names_say() {
        assert_eq!(
            of(&["old_radio_red.png", "old_radio_blue.png"]).2,
            "red blue"
        );
        assert_eq!(
            of(&["old_radio_red.png", "old_radio_blue.png"]).0,
            "old_radio"
        );
        assert_eq!(
            of(&["IMG_0412.png", "IMG_0413.png", "IMG_0414.png"]).2,
            "picture picture_2 picture_3"
        );
        assert_eq!(of(&["mira face.png", "mira face 2.png"]).2, "face face_2");
        let known = guess(
            &[("mira_front.png".into(), FileKind::Picture)],
            &["Face".into()],
        );
        assert_eq!(known.labels, ["face_2"], "the asset has a face already");
    }

    #[test]
    fn a_name_that_says_nothing_leaves_the_field_empty() {
        for file in [
            "IMG_0412.png",
            "ComfyUI_00012_.png",
            "Screenshot 2026-12-31.png",
            "1.png",
        ] {
            assert_eq!(of(&[file]).0, "", "{file}");
        }
        assert_eq!(of(&["harbour at night.png"]).0, "harbour_at_night");
        assert_eq!(of(&["美咲_front.png"]).0, "美咲");
        assert_eq!(of(&["cat.png", "dog.png"]).0, "", "they share nothing");
        assert_eq!(of(&[]).0, "");
    }

    #[test]
    fn one_file_is_what_it_is() {
        assert_eq!(
            of(&["rain_on_tin.wav"]),
            ("rain_on_tin".into(), AssetKind::Sound, "sound".into())
        );
        assert_eq!(of(&["notes.txt"]).1, AssetKind::Text);
        assert_eq!(of(&["kettle.png"]).1, AssetKind::Picture);
        assert_eq!(of(&["pavel_face.png"]).1, AssetKind::Character);
        assert_eq!(
            of(&["my voice.wav"]),
            ("my".into(), AssetKind::Sound, "voice".into())
        );
    }

    #[test]
    fn each_file_as_an_asset_of_its_own() {
        assert_eq!(single("harbour at night.png"), "harbour_at_night");
        assert_eq!(single("pavel_front.png"), "pavel_front");
        assert_eq!(single("IMG_0412.png"), "img_0412");
    }
}
