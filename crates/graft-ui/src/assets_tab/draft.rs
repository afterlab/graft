//! What the dialog Add asset / Edit asset holds, and what its Save asks of the library. The same rules for one asset from
//! several files, an asset from each file, and a change of one that is there. Nothing here draws.

use graft_types::asset_names::{check_label, check_name, free_name, name_key};
use graft_types::{
    Asset, AssetEdit, AssetFile, AssetKind, AssetLora, FileInput, FileKind, FileSource,
    LINK_FROM_BYTES, NewAsset,
};
use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;

use super::guess::{self, guess};

/// A file of the dialog.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    /// Its number in the dialog; it stays when the order changes.
    pub key: u64,
    /// New, or put in the place of the one that was there: where it is on this computer.
    pub path: Option<PathBuf>,
    /// What is known of it. A new one has no SHA-256 here.
    pub file: AssetFile,
    pub label: String,
    /// What is said in it (a sound, a video).
    pub said: String,
    /// What it shows, for people who do not see it.
    pub alt: String,
    /// A new file that stays where it is.
    pub link: bool,
    /// It must be copied: it is no file of the user (a result, a pasted picture).
    pub must_copy: bool,
    /// The name of the asset made of this file alone.
    pub part: String,
}

impl Row {
    pub fn takes_words(&self) -> bool {
        matches!(self.file.kind, FileKind::Sound | FileKind::Video)
    }

    fn input(&self) -> FileInput {
        let source = match &self.path {
            Some(path) => FileSource::Path {
                path: path.clone(),
                link: self.link,
            },
            None => FileSource::Keep {
                sha256: self.file.sha256.clone(),
            },
        };
        FileInput {
            source,
            label: Some(self.label.trim().to_owned()),
            said: self.takes_words().then(|| self.said.trim().to_owned()),
            alt: (self.file.kind == FileKind::Picture).then(|| self.alt.trim().to_owned()),
        }
    }
}

/// A file that was looked at, on its way into the dialog.
#[derive(Clone, Debug, PartialEq)]
pub struct Found {
    pub path: PathBuf,
    pub file: AssetFile,
    pub must_copy: bool,
}

/// What is wrong, by the field it belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum At {
    Name,
    Files,
    Label(u64),
}

/// The dialog as it was opened and as it is.
#[derive(Clone, Debug, Default)]
pub struct Draft {
    /// The asset that is changed; none for a new one.
    pub was: Option<Asset>,
    pub rows: Vec<Row>,
    pub name: String,
    pub kind: Option<AssetKind>,
    pub called: String,
    pub description: String,
    pub tags: Vec<String>,
    pub loras: Vec<AssetLora>,
    /// Each file is an asset of its own.
    pub apart: bool,
    pub made_by: Option<String>,
    next: u64,
    /// The name and the type were typed or chosen, so files that come later do not change them.
    pub named: bool,
    pub typed: bool,
    /// The rows it was opened with: files that came with a menu row, not by hand.
    pub given: Vec<FileInput>,
    /// The name it was opened with.
    pub given_name: String,
}

impl Draft {
    /// A new asset, empty.
    pub fn new() -> Self {
        Self::default()
    }

    /// The asset as its current version is.
    pub fn of(asset: &Asset) -> Self {
        let now = asset.now().cloned().unwrap_or_default();
        let mut draft = Self {
            name: asset.name.clone(),
            kind: Some(asset.kind),
            called: now.called,
            description: now.description,
            tags: asset.tags.clone(),
            loras: now.loras,
            was: Some(asset.clone()),
            named: true,
            typed: true,
            ..Self::default()
        };
        for file in now.files {
            let row = Row {
                key: draft.key(),
                path: None,
                label: file.label.clone(),
                said: file.said.clone().unwrap_or_default(),
                alt: asset
                    .alt
                    .get(file.sha256.as_str())
                    .cloned()
                    .unwrap_or_default(),
                link: file.link.is_some(),
                must_copy: false,
                part: String::new(),
                file,
            };
            draft.rows.push(row);
        }
        draft
    }

    fn key(&mut self) -> u64 {
        self.next += 1;
        self.next
    }

    /// Adds files, with a label for each that none has yet; a new asset gets the name and the type they suggest.
    pub fn add(&mut self, files: Vec<Found>) {
        // The first files together say more than each alone: those that have no typed label are guessed again.
        let has: Vec<String> = self.rows.iter().map(|r| r.label.clone()).collect();
        let new: Vec<(String, FileKind)> = files
            .iter()
            .map(|f| (f.file.name.clone(), f.file.kind))
            .collect();
        if new.is_empty() {
            return;
        }
        let guessed = guess(&new, &has);
        if self.was.is_none() && self.rows.is_empty() {
            if !self.named {
                self.name = guessed.name;
            }
            if !self.typed {
                self.kind = Some(guessed.kind);
            }
        }
        let mut parts: HashSet<String> = self.rows.iter().map(|r| name_key(&r.part)).collect();
        for (found, label) in files.into_iter().zip(guessed.labels) {
            let part = guess::single(&found.file.name);
            let part = if part.is_empty() {
                found.file.kind.as_str().to_owned()
            } else {
                part
            };
            let part = free_name(&part, |key| parts.contains(key));
            parts.insert(name_key(&part));
            let row = Row {
                key: self.key(),
                part,
                must_copy: found.must_copy,
                link: !found.must_copy && found.file.bytes >= LINK_FROM_BYTES,
                path: Some(found.path),
                said: found.file.said.clone().unwrap_or_default(),
                file: found.file,
                label,
                alt: String::new(),
            };
            self.rows.push(row);
        }
    }

    #[cfg(test)]
    pub fn row(&self, key: u64) -> Option<&Row> {
        self.rows.iter().find(|r| r.key == key)
    }

    pub fn row_mut(&mut self, key: u64) -> Option<&mut Row> {
        self.rows.iter_mut().find(|r| r.key == key)
    }

    /// Another file in the place of this one, under the same label.
    pub fn replace(&mut self, key: u64, with: Found) {
        let link = !with.must_copy && with.file.bytes >= LINK_FROM_BYTES;
        if let Some(row) = self.row_mut(key) {
            // What was said in, and seen on, the old one is not true of the new one.
            row.said = with.file.said.clone().unwrap_or_default();
            row.alt = String::new();
            row.path = Some(with.path);
            row.file = with.file;
            row.link = link;
            row.must_copy = with.must_copy;
        }
    }

    pub fn remove(&mut self, key: u64) {
        self.rows.retain(|r| r.key != key);
        if self.rows.len() < 2 {
            self.apart = false;
        }
    }

    /// One place up or down; whether it moved.
    pub fn shift(&mut self, key: u64, down: bool) -> bool {
        let Some(at) = self.rows.iter().position(|r| r.key == key) else {
            return false;
        };
        let to = if down { at + 1 } else { at.wrapping_sub(1) };
        if to >= self.rows.len() {
            return false;
        }
        self.rows.swap(at, to);
        true
    }

    /// To the place `to` (a drag).
    pub fn place(&mut self, key: u64, to: usize) {
        if let Some(at) = self.rows.iter().position(|r| r.key == key) {
            let row = self.rows.remove(at);
            self.rows.insert(to.min(self.rows.len()), row);
        }
    }

    /// Whether one may choose between one asset and one of each file.
    pub fn can_part(&self) -> bool {
        self.was.is_none() && self.rows.len() > 1
    }

    /// Whether Save makes an asset of each file.
    pub fn parts(&self) -> bool {
        self.apart && self.can_part()
    }

    /// The bytes that would be copied into the library.
    pub fn copies(&self) -> u64 {
        let new = self.rows.iter().filter(|r| r.path.is_some() && !r.link);
        new.map(|r| r.file.bytes).sum()
    }

    /// Gives each file's asset a name no other has. `taken`: keys of names.
    pub fn free_parts(&mut self, taken: &HashSet<String>) {
        let mut taken = taken.clone();
        for row in &mut self.rows {
            row.part = free_name(&row.part, |key| taken.contains(key));
            taken.insert(name_key(&row.part));
        }
    }

    /// The new files that may stay where they are, and their bytes.
    pub fn can_stay(&self) -> u64 {
        let new = self
            .rows
            .iter()
            .filter(|r| r.path.is_some() && !r.link && !r.must_copy);
        new.map(|r| r.file.bytes).sum()
    }

    pub fn keep_where_they_are(&mut self) {
        for row in &mut self.rows {
            row.link |= row.path.is_some() && !row.must_copy;
        }
    }

    /// Everything that keeps Save from working. `taken`: the keys of the names other assets have.
    pub fn problems(&self, taken: &HashSet<String>) -> BTreeMap<At, String> {
        let mut out = BTreeMap::new();
        if self.rows.is_empty() {
            out.insert(At::Files, "Add at least one file.".to_owned());
        }
        let named = |name: &str| match check_name(name) {
            Err(e) => Some(e),
            Ok(name) if taken.contains(&name_key(&name)) => {
                let free = free_name(&name, |key| taken.contains(key));
                Some(format!(
                    "There is an asset @{name} already. @{free} is free."
                ))
            }
            Ok(_) => None,
        };
        if self.parts() {
            let mut seen: HashSet<String> = HashSet::new();
            for row in &self.rows {
                let twice = !seen.insert(name_key(row.part.trim()));
                let twice = twice.then(|| format!("Two files are named @{}.", row.part.trim()));
                if let Some(problem) = named(&row.part).or(twice) {
                    out.insert(At::Label(row.key), problem);
                }
            }
            return out;
        }
        if let Some(problem) = named(&self.name) {
            out.insert(At::Name, problem);
        }
        let mut seen: HashSet<String> = HashSet::new();
        for row in &self.rows {
            let problem = match check_label(&row.label) {
                Err(_) if row.label.trim().is_empty() => Some("It needs a label.".to_owned()),
                Err(e) => Some(e.replace("A name", "A label")),
                Ok(label) => (!seen.insert(name_key(&label)))
                    .then(|| format!("Two files have the label “{label}”.")),
            };
            if let Some(problem) = problem {
                out.insert(At::Label(row.key), problem);
            }
        }
        out
    }

    /// What Save adds: one asset, or one for each file.
    pub fn new_assets(&self) -> Vec<NewAsset> {
        if self.parts() {
            return self
                .rows
                .iter()
                .map(|row| NewAsset {
                    name: row.part.trim().to_owned(),
                    kind: None,
                    files: vec![FileInput {
                        label: Some(row.file.kind.as_str().to_owned()),
                        ..row.input()
                    }],
                    tags: self.tags.clone(),
                    made_by: self.made_by.clone(),
                    ..NewAsset::default()
                })
                .collect();
        }
        vec![NewAsset {
            name: self.name.trim().to_owned(),
            kind: self.kind,
            files: self.rows.iter().map(Row::input).collect(),
            called: self.called.trim().to_owned(),
            description: self.description.trim().to_owned(),
            tags: self.tags.clone(),
            loras: self.loras.clone(),
            made_by: self.made_by.clone(),
        }]
    }

    /// Whether this Save makes a version.
    pub fn makes_version(&self) -> bool {
        self.edit().is_some_and(|e| {
            e.files.is_some() || e.called.is_some() || e.description.is_some() || e.loras.is_some()
        })
    }

    /// What Save changes: only what is different. None when nothing is.
    pub fn edit(&self) -> Option<AssetEdit> {
        let was = self.was.as_ref()?;
        let before = Self::of(was);
        let new = |now: &str, old: &str| (now.trim() != old).then(|| now.trim().to_owned());
        let inputs = |d: &Self| -> Vec<FileInput> { d.rows.iter().map(Row::input).collect() };
        // A picture's description alone is no new list of files, so it makes no version.
        let plain = |d: &Self| -> Vec<FileInput> {
            let all = inputs(d).into_iter();
            all.map(|f| FileInput { alt: None, ..f }).collect()
        };
        let files = (plain(self) != plain(&before)).then(|| inputs(self));
        let alt: BTreeMap<String, String> = self
            .rows
            .iter()
            .filter(|r| r.path.is_none())
            .filter(|r| {
                let old = was.alt.get(r.file.sha256.as_str());
                old.map_or("", String::as_str) != r.alt.trim()
            })
            .map(|r| (r.file.sha256.to_string(), r.alt.trim().to_owned()))
            .collect();
        let edit = AssetEdit {
            name: new(&self.name, &before.name),
            kind: self.kind.filter(|k| *k != was.kind),
            tags: (self.tags != before.tags).then(|| self.tags.clone()),
            called: new(&self.called, &before.called),
            description: new(&self.description, &before.description),
            alt: (files.is_none() && !alt.is_empty()).then_some(alt),
            files,
            loras: (self.loras != before.loras).then(|| self.loras.clone()),
            ..AssetEdit::default()
        };
        (edit != AssetEdit::default()).then_some(edit)
    }

    /// The files as they would be saved.
    pub fn inputs(&self) -> Vec<FileInput> {
        self.rows.iter().map(Row::input).collect()
    }

    /// Whether closing the dialog loses something typed or chosen.
    pub fn dirty(&self) -> bool {
        let untouched = !self.given.is_empty() && self.inputs() == self.given;
        match &self.was {
            Some(_) if untouched => {
                let mut without = self.clone();
                without.rows.retain(|r| r.path.is_none());
                without.edit().is_some()
            }
            Some(_) => self.edit().is_some(),
            None => {
                let name = match untouched && (!self.named || self.name == self.given_name) {
                    true => "",
                    false => &self.name,
                };
                !(self.rows.is_empty() || untouched)
                    || (untouched && self.typed)
                    || [name, &self.called, &self.description]
                        .iter()
                        .any(|t| !t.trim().is_empty())
                    || !self.tags.is_empty()
                    || !self.loras.is_empty()
            }
        }
    }

    /// Somebody else changed the asset meanwhile: what was changed here stays, the rest is as it is now.
    pub fn rebase(&mut self, now: &Asset) {
        let Some(edit) = self.edit() else {
            *self = Self::of(now);
            return;
        };
        let new = Self::of(now);
        if edit.name.is_none() {
            self.name = new.name;
        }
        if edit.kind.is_none() {
            self.kind = new.kind;
        }
        if edit.tags.is_none() {
            self.tags = new.tags;
        }
        if edit.called.is_none() {
            self.called = new.called;
        }
        if edit.description.is_none() {
            self.description = new.description;
        }
        if edit.loras.is_none() {
            self.loras = new.loras;
        }
        if edit.files.is_none() && edit.alt.is_none() {
            // Numbers go on, so a field of the dialog never shows another file.
            let from = self.next;
            self.rows = new.rows;
            for row in &mut self.rows {
                row.key += from;
            }
            self.next = from + new.next;
        }
        self.was = Some(now.clone());
    }
}

/// "rain film, #Lead ,lead" is rain film and Lead: tags as they are typed.
pub fn tags(text: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    text.split([',', ';', '\n'])
        .map(|t| t.trim().trim_start_matches('#').trim())
        .filter(|t| !t.is_empty() && seen.insert(t.to_lowercase()))
        .map(str::to_owned)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn found(name: &str, kind: &str, bytes: u64) -> Found {
        Found {
            must_copy: false,
            path: PathBuf::from(format!("/somewhere/{name}")),
            file: file("", kind, "", name, bytes),
        }
    }

    fn file(label: &str, kind: &str, sha: &str, name: &str, bytes: u64) -> AssetFile {
        serde_json::from_value(serde_json::json!({
            "label": label, "kind": kind, "sha256": sha, "bytes": bytes, "mime": "x/y", "name": name
        }))
        .unwrap()
    }

    fn mira() -> Asset {
        serde_json::from_value(serde_json::json!({
            "format": "graft.asset", "version": 1, "id": "as_1", "rev": 4, "name": "mira", "kind": "character", "made": "", "changed": "",
            "current": 1, "tags": ["rain film"], "alt": {"aa": "A woman"},
            "versions": [{"n": 1, "made": "", "called": "the woman", "files": [
                file("face", "picture", "aa", "face.png", 5), file("voice", "sound", "bb", "voice.wav", 6)
            ]}]
        }))
        .unwrap()
    }

    fn none() -> HashSet<String> {
        HashSet::new()
    }

    #[test]
    fn four_dropped_files_are_one_asset_ready_to_save() {
        let mut d = Draft::new();
        assert!(!d.dirty());
        d.add(vec![
            found("pavel_front.png", "picture", 5),
            found("pavel_full.png", "picture", 5),
            found("pavel_side.png", "picture", 5),
            found("pavel_take3.wav", "sound", 5),
        ]);
        assert!(d.dirty() && d.problems(&none()).is_empty());
        // The same files brought by a menu row: nothing of the user's is lost until something is changed.
        let mut menu = d.clone();
        menu.given = menu.inputs();
        assert!(!menu.dirty());
        menu.rows[0].label = "front".into();
        assert!(menu.dirty());
        let all = d.new_assets();
        assert_eq!(all.len(), 1);
        assert_eq!(
            (&*all[0].name, all[0].kind),
            ("pavel", Some(AssetKind::Character))
        );
        let labels: Vec<_> = all[0]
            .files
            .iter()
            .map(|f| f.label.clone().unwrap())
            .collect();
        assert_eq!(labels, ["face", "body", "side", "voice"]);
        d.apart = true;
        let taken = ["pavel_full".to_owned()].into();
        assert!(
            d.problems(&taken)
                .values()
                .any(|p| p.contains("@pavel_full_2 is free"))
        );
        d.free_parts(&taken);
        assert!(d.problems(&taken).is_empty());
        let names: Vec<_> = d.new_assets().into_iter().map(|a| a.name).collect();
        assert_eq!(
            names,
            ["pavel_front", "pavel_full_2", "pavel_side", "pavel"]
        );
    }

    #[test]
    fn problems_stand_at_their_field() {
        let mut d = Draft::new();
        assert_eq!(
            d.problems(&none()).keys().copied().collect::<Vec<_>>(),
            [At::Name, At::Files]
        );
        d.add(vec![
            found("a.png", "picture", 5),
            found("b.png", "picture", 5),
        ]);
        d.name = "Mira".into();
        let taken = ["mira".to_owned()].into();
        assert!(d.problems(&taken)[&At::Name].contains("@Mira_2 is free"));
        d.name = "mira stone!".into();
        assert!(d.problems(&none())[&At::Name].contains("“!”"));
        d.name = "mira".into();
        let (one, two) = (d.rows[0].key, d.rows[1].key);
        d.row_mut(one).unwrap().label = "Face".into();
        d.row_mut(two).unwrap().label = "face".into();
        assert_eq!(
            d.problems(&none()).keys().copied().collect::<Vec<_>>(),
            [At::Label(two)]
        );
        d.row_mut(two).unwrap().label = " ".into();
        assert_eq!(d.problems(&none())[&At::Label(two)], "It needs a label.");
    }

    #[test]
    fn a_large_file_stays_where_it_is_unless_it_must_be_copied() {
        let mut d = Draft::new();
        d.add(vec![
            found("film.mp4", "video", LINK_FROM_BYTES),
            found("a.png", "picture", 7),
        ]);
        assert_eq!(
            (d.rows[0].link, d.rows[1].link, d.copies()),
            (true, false, 7)
        );
        d.keep_where_they_are();
        assert_eq!((d.copies(), d.can_stay()), (0, 0));
        let mut d = Draft::new();
        let film = found("film.mp4", "video", LINK_FROM_BYTES);
        d.add(vec![Found {
            must_copy: true,
            ..film
        }]);
        d.keep_where_they_are();
        assert_eq!((d.rows[0].link, d.can_stay()), (false, 0));
    }

    #[test]
    fn an_edit_holds_only_what_changed() {
        let mut d = Draft::of(&mira());
        assert_eq!((d.edit(), d.dirty()), (None, false));
        d.rows[0].alt = "A woman, from the front".into();
        let e = d.edit().unwrap();
        assert!(
            e.files.is_none(),
            "a description of a picture is no new version"
        );
        assert_eq!(e.alt.unwrap()["aa"], "A woman, from the front");
        let mut d = Draft::of(&mira());
        d.shift(d.rows[1].key, false);
        let files = d.edit().unwrap().files.unwrap();
        assert_eq!(
            files[0].source,
            FileSource::Keep {
                sha256: graft_types::Sha256::new("bb")
            }
        );
        let mut d = Draft::of(&mira());
        d.replace(d.rows[0].key, found("new.png", "picture", 9));
        assert_eq!((&*d.rows[0].label, &*d.rows[0].alt), ("face", ""));
        assert!(matches!(
            &d.edit().unwrap().files.unwrap()[0].source,
            FileSource::Path { link: false, .. }
        ));
        assert!(!d.can_part(), "a change is of one asset");
    }

    #[test]
    fn a_change_by_somebody_else_keeps_what_was_typed() {
        let mut d = Draft::of(&mira());
        d.description = "Short grey hair".into();
        let mut now = mira();
        now.rev = 5;
        now.name = "mira_stone".into();
        now.versions[0].files.pop();
        d.rebase(&now);
        assert_eq!(
            (&*d.name, &*d.description, d.rows.len()),
            ("mira_stone", "Short grey hair", 1)
        );
        assert_eq!(d.was.as_ref().unwrap().rev, 5);
        let e = d.edit().unwrap();
        assert!(e.name.is_none() && e.files.is_none() && e.description.is_some());
    }

    #[test]
    fn files_move_and_go() {
        let mut d = Draft::of(&mira());
        let (face, voice) = (d.rows[0].key, d.rows[1].key);
        assert!(!d.shift(face, false) && d.shift(face, true) && !d.shift(face, true));
        d.place(face, 0);
        assert_eq!(d.rows[0].key, face);
        d.remove(voice);
        assert!(d.row(voice).is_none());
    }

    #[test]
    fn tags_are_words_between_commas() {
        assert_eq!(tags(" rain film, #Lead ,lead,, "), ["rain film", "Lead"]);
        assert!(tags(" , ").is_empty());
    }
}
