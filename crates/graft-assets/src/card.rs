//! Character cards of graft.utils (a folder with `character.json` and its pictures) as assets.

use crate::{
    Library, Result,
    bundle::{self, Files, Source},
    disk, ops,
    store::lock,
};
use graft_types::{
    AssetEdit, AssetError, AssetId, AssetKind, AssetLora, FileKind, asset_names::clean_name,
    fs_util::hex,
};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    io::Read,
    path::{Path, PathBuf},
};

const CARD: &str = "character.json";
const MAX_CARD: u64 = 1 << 20;

#[derive(Deserialize)]
#[serde(untagged)]
enum Words {
    One(String),
    Many(Vec<String>),
}

#[derive(Deserialize)]
struct Card {
    name: String,
    #[serde(default)]
    description: String,
    #[serde(default)]
    trigger_words: Option<Words>,
    #[serde(default)]
    lora: Option<String>,
    #[serde(default)]
    lora_strength: Option<f64>,
    #[serde(default)]
    images: Vec<String>,
}

fn card_file(path: &Path) -> PathBuf {
    if path.is_dir() {
        path.join(CARD)
    } else {
        path.to_owned()
    }
}

pub(crate) fn is_card(path: &Path) -> bool {
    path.is_dir()
        || path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("json"))
}

/// One asset with the pictures of the card. Its LoRA is taken along when it is installed; else its trigger words go in
/// front of the description, as the Character node puts them in front of a prompt.
pub(crate) fn read(path: &Path, lib: &Library) -> Result<Source> {
    let bad = |message: String| AssetError::BadBundle { message };
    let path = card_file(path);
    let (file, _) = disk::open_source(&path)?;
    let mut json = Vec::new();
    file.take(MAX_CARD)
        .read_to_end(&mut json)
        .map_err(|e| bad(e.to_string()))?;
    let card: Card =
        serde_json::from_slice(&json).map_err(|e| bad(format!("it is no character card: {e}")))?;
    let words: Vec<String> = match card.trigger_words {
        Some(Words::One(s)) => s.split([',', '\n']).map(str::to_owned).collect(),
        Some(Words::Many(all)) => all,
        None => Vec::new(),
    };
    let words: Vec<&str> = words
        .iter()
        .map(|w| w.trim())
        .filter(|w| !w.is_empty())
        .collect();
    let words = words.join(", ");
    let mut description = card.description.trim().to_owned();
    let finder = lock(&lib.options).find_lora.clone();
    let name = card.lora.filter(|l| !l.is_empty());
    let lora = name.and_then(|name| finder.and_then(|find| find(&name)));
    let loras: Vec<AssetLora> = lora
        .into_iter()
        .map(|l| AssetLora {
            strength: card.lora_strength.unwrap_or(l.strength),
            words: words.clone(),
            ..l
        })
        .collect();
    if loras.is_empty() && !words.is_empty() {
        description = match description.as_str() {
            "" => words,
            d => format!("{words}, {d}"),
        };
    }
    let folder = path.parent().unwrap_or(Path::new("."));
    let (mut files, mut paths, mut bytes) = (Vec::new(), HashMap::new(), json);
    for image in &card.images {
        // Plain names of files beside the card, never a way out of its folder.
        if image.is_empty() || image.contains(['/', '\\', ':']) || image == ".." || image == "." {
            return Err(bad(format!("{image:?} is no picture of the card")));
        }
        let at = folder.join(image);
        let file = lib.describe(&at)?;
        if file.kind != FileKind::Picture {
            return Err(bad(format!("{image} is no picture")));
        }
        bytes.extend(file.sha256.as_str().bytes());
        paths.insert(file.sha256.clone(), at);
        files.push(ops::Taken {
            file,
            label: None,
            alt: None,
        });
    }
    if files.is_empty() {
        return Err(bad("the card has no pictures".into()));
    }
    let edit = AssetEdit {
        name: Some(clean_name(&card.name, "character")),
        kind: Some(AssetKind::Character),
        description: Some(description),
        loras: Some(loras),
        ..AssetEdit::default()
    };
    let mut asset = ops::make(edit, files, &bundle::now())?;
    // The same card gives the same asset, so a second import adds nothing.
    let hash = hex(&Sha256::digest(&bytes));
    asset.id = AssetId::new(format!("as_{}", &hash[..32]));
    Ok(Source {
        assets: vec![asset],
        files: Files::Folder(paths),
    })
}
