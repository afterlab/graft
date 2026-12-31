//! The artwork of the model library (`examples/library`): a cover, two more pictures, a silent loop or a sound for
//! the cards, and the workflow that made a shot. `index.json` there names the files by the id of the card, with the
//! model, template, prompt, seed and licence of each.

use crate::templates::{anchor_inputs, examples_dir};
use graft_graph::GraphDoc;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtKind {
    /// Made by the model of the card, or with it.
    Shot,
    /// A storyboard card another model drew: it does not show what the model of the card makes.
    Drawn,
}

#[derive(Clone, Debug, Deserialize)]
pub struct CardArt {
    pub kind: ArtKind,
    /// The name of the shot; empty for a drawn card.
    #[serde(default)]
    pub title: String,
    /// What the cover shows, in one sentence.
    pub alt: String,
    /// WebP, 1280 x 528.
    pub cover: PathBuf,
    /// More pictures for the page of the model: WebP, 1280 wide.
    #[serde(default)]
    pub pages: Vec<PathBuf>,
    /// A silent MP4 of 2 to 3 seconds whose end runs into its start.
    #[serde(default, rename = "loop")]
    pub loop_clip: Option<PathBuf>,
    /// Ogg Vorbis.
    #[serde(default)]
    pub sound: Option<PathBuf>,
    #[serde(default)]
    pub workflow: Option<PathBuf>,
    pub made: Vec<Made>,
}

/// How some of the files were made.
#[derive(Clone, Debug, Deserialize)]
pub struct Made {
    pub files: Vec<PathBuf>,
    pub model: String,
    /// The template or example it was made from.
    pub template: String,
    #[serde(default)]
    pub prompt: String,
    #[serde(default)]
    pub seed: Option<u64>,
    pub licence: String,
}

#[derive(Deserialize)]
struct Index {
    cards: BTreeMap<String, CardArt>,
}

/// The artwork by card id, with whole paths. Empty when the examples are not installed or the index does not load.
pub fn library_art() -> BTreeMap<String, CardArt> {
    let Some(dir) = examples_dir().map(|d| d.join("library")) else {
        return BTreeMap::new();
    };
    match read(&dir) {
        Ok(cards) => cards,
        Err(e) => {
            tracing::warn!("no artwork for the model library: {e}");
            BTreeMap::new()
        }
    }
}

fn read(dir: &Path) -> Result<BTreeMap<String, CardArt>, String> {
    let text = std::fs::read_to_string(dir.join("index.json")).map_err(|e| e.to_string())?;
    let mut index: Index = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    for card in index.cards.values_mut() {
        let made = card.made.iter_mut().flat_map(|m| &mut m.files);
        let more = [&mut card.loop_clip, &mut card.sound, &mut card.workflow];
        for path in std::iter::once(&mut card.cover)
            .chain(&mut card.pages)
            .chain(more.into_iter().flatten())
            .chain(made)
        {
            *path = dir.join(&*path);
        }
    }
    Ok(index.cards)
}

impl CardArt {
    /// A new document of the workflow that made the shot, for "Try it": a fresh id, its input files where they are.
    pub fn new_document(&self) -> Option<GraphDoc> {
        let path = self.workflow.as_deref()?;
        let text = std::fs::read_to_string(path).ok()?;
        let mut graph = GraphDoc::load(&text).ok()?.with_new_id();
        anchor_inputs(&mut graph, path.parent()?);
        Some(graph)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use graft_graph::Input;
    use std::collections::BTreeSet;

    fn folder() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/library")
    }

    fn files(dir: &Path, out: &mut Vec<PathBuf>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                files(&path, out);
            } else {
                out.push(path);
            }
        }
    }

    /// The names of the chunks of a WebP file and its size in pixels (from its lossy or lossless picture chunk).
    fn webp(bytes: &[u8]) -> (Vec<String>, (u32, u32)) {
        assert_eq!((&bytes[..4], &bytes[8..12]), (&b"RIFF"[..], &b"WEBP"[..]));
        let (mut at, mut names, mut size) = (12, Vec::new(), (0, 0));
        while at + 8 <= bytes.len() {
            let name = String::from_utf8_lossy(&bytes[at..at + 4]).into_owned();
            let len = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap()) as usize;
            let body = &bytes[at + 8..at + 8 + len];
            if name == "VP8 " {
                let side = |i| u32::from(u16::from_le_bytes([body[i], body[i + 1]]) & 0x3fff);
                size = (side(6), side(8));
            } else if name == "VP8L" {
                let bits = u32::from_le_bytes(body[1..5].try_into().unwrap());
                size = ((bits & 0x3fff) + 1, (bits >> 14 & 0x3fff) + 1);
            }
            names.push(name);
            at += 8 + len + len % 2;
        }
        (names, size)
    }

    #[test]
    fn every_file_of_the_artwork_is_there_and_named_in_the_index() {
        let cards = read(&folder()).unwrap();
        assert!(cards.len() >= 84, "{} cards", cards.len());
        let mut named = BTreeSet::from([folder().join("index.json")]);
        for (id, card) in &cards {
            assert!(!card.alt.is_empty(), "{id}");
            let shown: Vec<&PathBuf> = std::iter::once(&card.cover)
                .chain(&card.pages)
                .chain(&card.loop_clip)
                .chain(&card.sound)
                .collect();
            let made: BTreeSet<&PathBuf> = card.made.iter().flat_map(|m| &m.files).collect();
            for path in shown {
                assert!(
                    made.contains(path),
                    "{id}: {} does not say how it was made",
                    path.display()
                );
            }
            for m in &card.made {
                assert!(!m.model.is_empty() && !m.licence.is_empty(), "{id}");
                let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
                let file = format!("{}.graft", m.template);
                assert!(
                    ["assets/templates", "examples"]
                        .iter()
                        .any(|d| root.join(d).join(&file).is_file()),
                    "{id}: {file}"
                );
            }
            assert_eq!(card.kind == ArtKind::Shot, card.workflow.is_some(), "{id}");
            named.extend(made.into_iter().chain(&card.workflow).cloned());
        }
        let mut found = Vec::new();
        files(&folder(), &mut found);
        assert_eq!(found.into_iter().collect::<BTreeSet<_>>(), named);
    }

    #[test]
    fn covers_have_one_shape_and_the_artwork_stays_small() {
        for (id, card) in read(&folder()).unwrap() {
            let (_, size) = webp(&std::fs::read(&card.cover).unwrap());
            assert_eq!(size, (1280, 528), "{id}");
            for page in &card.pages {
                let (_, (width, height)) = webp(&std::fs::read(page).unwrap());
                assert!(width == 1280 && height < 760, "{id}: {width}x{height}");
            }
        }
        let mut all = Vec::new();
        files(&folder(), &mut all);
        let mut total = 0;
        for path in &all {
            let len = std::fs::metadata(path).unwrap().len();
            assert!(len < 600_000, "{}: {len} bytes", path.display());
            total += len;
        }
        assert!(total < 25_000_000, "{total} bytes");
    }

    /// Nothing in the files tells where or by whom they were made.
    #[test]
    fn the_artwork_carries_no_metadata_paths_or_names() {
        let mut all = Vec::new();
        files(&folder(), &mut all);
        for path in &all {
            let bytes = std::fs::read(path).unwrap();
            let name = path.display();
            if path.extension().is_some_and(|e| e == "webp") {
                let (chunks, _) = webp(&bytes);
                assert!(
                    chunks.iter().all(|c| c == "VP8 " || c == "VP8L"),
                    "{name}: {chunks:?}"
                );
            }
            for mark in [
                "/home/",
                "/mnt/",
                "/Users/",
                "\\Users\\",
                "Exif",
                "http://ns.adobe",
                "cprt",
                "mdta",
                "x264 - core",
                "TITLE=",
                "ARTIST=",
                "COMMENT=",
                "graft-manifest",
            ] {
                let there = bytes.windows(mark.len()).any(|w| w == mark.as_bytes());
                assert!(!there, "{name}: has {mark}");
            }
            // The title, author, comment and tool tags of an MP4 start with a copyright sign.
            for tag in [b"\xa9nam", b"\xa9ART", b"\xa9cmt", b"\xa9too"] {
                assert!(!bytes.windows(4).any(|w| w == tag), "{name}: has a tag");
            }
        }
    }

    #[test]
    fn try_it_opens_the_shot_with_its_input_files() {
        let mut shots = 0;
        for (id, card) in read(&folder()).unwrap() {
            if card.workflow.is_none() {
                assert!(card.new_document().is_none());
                continue;
            }
            shots += 1;
            let graph = card.new_document().unwrap_or_else(|| panic!("{id}"));
            assert_eq!(graph.meta.title, card.title, "{id}");
            for node in graph.nodes.values() {
                for (_, input) in &node.inputs {
                    if let Input::Const { value } = input
                        && let Some(path) = value.get("path").and_then(|p| p.as_str())
                    {
                        assert!(
                            Path::new(path).is_absolute() && Path::new(path).is_file(),
                            "{id}: {path}"
                        );
                    }
                }
            }
        }
        assert_eq!(shots, 16);
    }

    /// The cards stand in the packs' manifests.
    #[test]
    fn every_card_has_artwork_and_every_first_choice_a_shot() {
        let art = read(&folder()).unwrap();
        let packs = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../python/plugins");
        for pack in std::fs::read_dir(packs).unwrap() {
            let Ok(text) = std::fs::read_to_string(pack.unwrap().path().join("graft-plugin.json"))
            else {
                continue;
            };
            let manifest: serde_json::Value = serde_json::from_str(&text).unwrap();
            for card in manifest["cards"].as_array().into_iter().flatten() {
                let id = card["id"].as_str().unwrap();
                let kind = art.get(id).map(|a| a.kind);
                assert!(kind.is_some(), "{id} has no picture");
                // The licence of MiniMax H3 reaches to its outputs and leaves out some countries.
                if card["pick"] == true && id != "minimax-h3" {
                    assert_eq!(kind, Some(ArtKind::Shot), "{id}");
                }
            }
        }
    }
}
