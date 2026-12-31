//! Tests of the library on real files; [`crash`] with real processes.

mod bundles;
mod crash;
mod links;
mod media;
mod scale;
mod versions;

use crate::{Library, Options, disk, store::files_of};
use graft_types::{
    Asset, AssetChange, AssetEdit, AssetError, AssetId, AssetKind, AssetQuery, FileInput, NewAsset,
    fs_util::sha256_file,
};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU32, Ordering},
    time::{Duration, SystemTime},
};

pub(crate) struct Home(pub PathBuf);

impl Drop for Home {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

impl Home {
    pub fn new(name: &str) -> Self {
        static N: AtomicU32 = AtomicU32::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("graft-lib-{name}-{}-{n}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(graft_types::fs_util::canonicalize(&dir).unwrap())
    }

    pub fn open(&self) -> Library {
        open(&self.0)
    }

    pub fn file(&self, name: &str, bytes: impl AsRef<[u8]>) -> PathBuf {
        let path = self.0.join(name);
        fs::write(&path, bytes).unwrap();
        path
    }

    pub fn text(&self, name: &str) -> FileInput {
        FileInput::path(self.file(name, format!("the text of {name}")))
    }
}

pub(crate) fn open(dir: &Path) -> Library {
    let lib = Library::new(Options {
        keep_free: 0,
        ..Options::new(dir.join("assets"), dir.join("thumbs"))
    });
    lib.load();
    lib
}

pub(crate) fn new(name: &str, files: Vec<FileInput>) -> NewAsset {
    NewAsset {
        name: name.into(),
        files,
        ..NewAsset::default()
    }
}

pub(crate) fn edit(lib: &Library, a: &Asset, e: AssetEdit) -> AssetChange {
    lib.edit(&a.id, a.rev, e).unwrap()
}

pub(crate) fn describe(text: &str) -> AssetEdit {
    AssetEdit {
        description: Some(text.into()),
        ..AssetEdit::default()
    }
}

/// Every item can be read, and every copy it names has the content its name says.
pub(crate) fn check_whole(lib: &Library) -> usize {
    let list = lib.list(&AssetQuery::default()).unwrap();
    assert_eq!(list.damaged, []);
    let d = lib.derived().unwrap();
    for e in &d.entries {
        for f in files_of(&e.asset).filter(|f| f.link.is_none()) {
            let path = lib.layout.path_of(f);
            let sha =
                sha256_file(&path, None).unwrap_or_else(|x| panic!("{}: {x}", path.display()));
            assert_eq!(sha, f.sha256.as_str(), "{}", path.display());
        }
    }
    d.entries.len()
}

pub(crate) fn age(path: &Path, days: u64) {
    let t = SystemTime::now() - Duration::from_secs(days * 86_400 + 60);
    let f = fs::OpenOptions::new().write(true).open(path).unwrap();
    f.set_modified(t).unwrap();
}

/// Every file below `dir`.
pub(crate) fn tree(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for e in fs::read_dir(dir).into_iter().flatten().flatten() {
        if e.file_type().unwrap().is_dir() {
            out.extend(tree(&e.path()));
        } else {
            out.push(e.path());
        }
    }
    out.sort();
    out
}

#[test]
fn file_names_work_on_every_system() {
    let cases = [
        ("face.png", "face.png"),
        ("/a/b/face.png", "face.png"),
        (r"C:\a\b\face.png", "face.png"),
        ("..", "file"),
        ("a/..", "file"),
        ("", "file"),
        ("CON", "_CON"),
        ("con.png", "_con.png"),
        ("nul.tar.gz", "_nul.tar.gz"),
        ("COM1", "_COM1"),
        ("lpt9.txt", "_lpt9.txt"),
        ("COM10.txt", "COM10.txt"),
        ("console.txt", "console.txt"),
        ("trailing. ", "trailing"),
        ("dot.", "dot"),
        (".hidden", "hidden"),
        ("a:b?.png", "a_b_.png"),
        ("a\u{0}b\n.png", "a_b_.png"),
        ("美咲 顔.png", "美咲 顔.png"),
    ];
    for (from, want) in cases {
        let name = disk::safe_name(from);
        assert_eq!(name, want, "{from:?}");
        assert_eq!(disk::safe_name(&name), name, "{from:?} twice");
    }
    for long in [
        "é".repeat(400) + ".png",
        "顔".repeat(400) + ".jpeg",
        "a.".repeat(300),
    ] {
        let name = disk::safe_name(&long);
        assert!(name.len() <= 200 && name.chars().count() <= 100, "{name}");
        assert_eq!(disk::safe_name(&name), name);
    }
}

#[test]
fn a_name_is_asked_for_by_the_rules() {
    let h = Home::new("names");
    let lib = h.open();
    let made = lib
        .add(new("My Mira", vec![h.text("a.txt")]))
        .unwrap()
        .asset;
    assert_eq!(
        (made.name.as_str(), made.kind),
        ("My_Mira", AssetKind::Text)
    );
    let taken = lib.add(new("my_mira", vec![h.text("b.txt")])).unwrap_err();
    assert_eq!(
        taken,
        AssetError::NameTaken {
            name: "my_mira".into(),
            free: "my_mira_2".into()
        }
    );
    assert!(matches!(
        lib.add(new("a-b", vec![h.text("b.txt")])).unwrap_err(),
        AssetError::BadName { .. }
    ));
    // Nothing of what was refused is left behind.
    assert_eq!(tree(&lib.layout.files()).len(), 1);
    // Its own name in other letters is its own to take.
    let e = AssetEdit {
        name: Some("MY_MIRA".into()),
        ..AssetEdit::default()
    };
    assert_eq!(edit(&lib, &made, e).asset.name, "MY_MIRA");
    let (name, binding) = lib.bind("@my_mira").unwrap();
    assert_eq!((name.as_str(), binding.version), ("MY_MIRA", 1));
    let path = lib.layout.path_of(&made.versions[0].files[0]);
    assert_eq!(
        lib.known_hash(&path).as_ref(),
        Some(&binding.files[0].sha256)
    );
    assert_eq!(lib.known_names().get("My_Mira"), Some("MY_MIRA"));
}

#[test]
fn an_id_is_a_plain_file_name() {
    for bad in [
        "",
        "as_",
        "../x",
        "as_../../../etc/passwd000000000000000",
        "as_019AB",
    ] {
        assert!(!AssetId::is_valid(bad), "{bad}");
    }
    let id = crate::ops::new_id();
    assert!(AssetId::is_valid(id.as_str()));
    let h = Home::new("ids");
    let lib = h.open();
    h.file("victim.json", "{}");
    let evil = AssetId::new("../../victim");
    assert!(lib.edit(&evil, 1, describe("x")).is_err());
    assert!(h.0.join("victim.json").is_file());
}
