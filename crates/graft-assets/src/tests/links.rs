//! Linked originals and everything else outside the assets folder: only ever read.

use super::*;
use graft_types::{AssetCall, AssetReply, FileSource, FileState};

fn linked(path: &Path) -> FileInput {
    FileInput::of(FileSource::Path {
        path: path.to_owned(),
        link: true,
    })
}

fn state(lib: &Library, id: &AssetId) -> FileState {
    lib.files(id, None).unwrap().remove(0).state
}

#[test]
fn a_linked_file_is_followed_and_never_touched() {
    let h = Home::new("links");
    let lib = h.open();
    let film = h.file("film.txt", "a long film");
    age(&film, 400);
    let before = (
        fs::read(&film).unwrap(),
        fs::metadata(&film).unwrap().modified().unwrap(),
    );
    let a = lib.add(new("film", vec![linked(&film)])).unwrap().asset;
    assert!(tree(&lib.layout.files()).is_empty());
    assert_eq!(state(&lib, &a.id), FileState::Ready { path: film.clone() });
    // Another time, the same content: hashed again, and it is the same file.
    age(&film, 300);
    let lib = h.open();
    assert_eq!(state(&lib, &a.id), FileState::Ready { path: film.clone() });
    // Moved: Find file… takes only the same content.
    let to = h.0.join("moved.txt");
    fs::rename(&film, &to).unwrap();
    assert_eq!(state(&lib, &a.id), FileState::Gone { path: film.clone() });
    let find = |path: &Path| {
        lib.call(AssetCall::FindFile {
            id: a.id.clone(),
            sha256: a.versions[0].files[0].sha256.clone(),
            path: path.to_owned(),
        })
    };
    let other = h.file("other.txt", "another film");
    assert!(matches!(
        find(&other).unwrap_err(),
        AssetError::BadFile { .. }
    ));
    let AssetReply::Change(c) = find(&to).unwrap() else {
        panic!()
    };
    assert!(!c.new_version && c.asset.versions.len() == 1);
    assert_eq!(state(&lib, &a.id), FileState::Ready { path: to.clone() });
    // Changed outside Graft, of the same length: the run would stop; the new content can become a version.
    fs::write(&to, "a LONG film").unwrap();
    assert_eq!(state(&lib, &a.id), FileState::Changed { path: to.clone() });
    let e = AssetEdit {
        files: Some(vec![linked(&to)]),
        ..AssetEdit::default()
    };
    let v2 = edit(&lib, &c.asset, e);
    assert!(v2.new_version);
    assert_eq!(state(&lib, &a.id), FileState::Ready { path: to.clone() });
    // Deleted, waited for and tidied: the original is where it was.
    fs::write(&to, &before.0).unwrap();
    lib.call(AssetCall::Delete {
        ids: vec![a.id.clone()],
    })
    .unwrap();
    let item = lib.layout.deleted().join(format!("{}.json", a.id));
    let json = fs::read_to_string(&item).unwrap();
    let at = json.split("\"deleted\": \"").nth(1).unwrap()[..20].to_owned();
    fs::write(
        &item,
        json.replace(
            &format!("\"deleted\": \"{at}\""),
            "\"deleted\": \"2020-01-01T00:00:00Z\"",
        ),
    )
    .unwrap();
    age(&item, 40);
    lib.refresh().unwrap();
    lib.tidy();
    assert!(!item.exists());
    assert_eq!(fs::read(&to).unwrap(), before.0);
}

#[test]
fn a_copy_that_went_away_can_be_brought_back() {
    let h = Home::new("bring");
    let lib = h.open();
    let a = lib.add(new("a", vec![h.text("a.txt")])).unwrap().asset;
    let copy = lib.layout.path_of(&a.versions[0].files[0]);
    fs::remove_file(&copy).unwrap();
    assert!(matches!(state(&lib, &a.id), FileState::Gone { .. }));
    // Editing the rest goes on.
    edit(&lib, &a, describe("still here"));
    let same = h.file("under another name.txt", "the text of a.txt");
    lib.call(AssetCall::FindFile {
        id: a.id.clone(),
        sha256: a.versions[0].files[0].sha256.clone(),
        path: same,
    })
    .unwrap();
    assert_eq!(state(&lib, &a.id), FileState::Ready { path: copy });
    assert_eq!(tree(&lib.layout.files()).len(), 1);
    check_whole(&lib);
}

#[test]
fn only_plain_files_are_taken() {
    let h = Home::new("plain");
    let lib = h.open();
    assert!(lib.add(new("a", vec![FileInput::path(&h.0)])).is_err());
    assert!(lib.add(new("a", vec![linked(&h.0)])).is_err());
    assert!(
        lib.add(new("a", vec![FileInput::path(h.0.join("no"))]))
            .is_err()
    );
    #[cfg(unix)]
    {
        let pipe = h.0.join("pipe");
        let made = std::process::Command::new("mkfifo").arg(&pipe).status();
        if made.is_ok_and(|s| s.success()) {
            assert!(lib.add(new("a", vec![FileInput::path(&pipe)])).is_err());
        }
    }
    assert!(tree(&lib.layout.files()).is_empty());
}

/// Folders of the library that were made links to somewhere else: nothing there is deleted.
#[cfg(unix)]
#[test]
fn nothing_is_deleted_through_a_link() {
    use std::os::unix::fs::symlink;
    let h = Home::new("outside");
    let lib = h.open();
    lib.add(new("a", vec![h.text("a.txt")])).unwrap();
    let out = h.0.join("photos");
    fs::create_dir(&out).unwrap();
    let photo = out.join("holiday.png");
    fs::write(&photo, "mine").unwrap();
    symlink(&out, lib.layout.files().join("00000000000000bb")).unwrap();
    symlink(&photo, h.0.join("one")).unwrap();
    let folder = lib.layout.files().join("00000000000000cc");
    fs::create_dir(&folder).unwrap();
    symlink(&photo, folder.join("link.png")).unwrap();
    age(&photo, 99);
    lib.tidy();
    assert!(photo.is_file());
    for parts in [
        &["files", "00000000000000bb", "holiday.png"][..],
        &["..", "photos", "holiday.png"],
        &["files", "..", "..", "photos", "holiday.png"],
        &["files/../../photos/holiday.png"],
        &["files"],
        &[""],
    ] {
        assert!(disk::remove(&lib.layout, parts).is_err(), "{parts:?}");
    }
    assert_eq!(fs::read(&photo).unwrap(), b"mine");
    // A link itself can go; what it points to stays.
    disk::remove(&lib.layout, &["files", "00000000000000cc", "link.png"]).unwrap();
    assert!(photo.is_file());
}
