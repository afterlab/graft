//! Real processes: one that is killed at any moment, several that write at once, and a disk that is really full.

use super::*;
use crate::store::lock;
use graft_types::{AssetCall, asset_names::name_key};
use std::{
    collections::BTreeSet,
    process::{Child, Command, Stdio},
};

/// This test program again, as another Graft on the library in `dir`.
fn command(job: &str, dir: &Path) -> Command {
    let mut c = Command::new(std::env::current_exe().unwrap());
    c.args(["--ignored", "--exact", "tests::crash::child", "--nocapture"])
        .env("GRAFT_TEST_JOB", job)
        .env("GRAFT_TEST_DIR", dir)
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    c
}

fn done(child: Child) {
    let out = child.wait_with_output().unwrap();
    let text = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{}: {text}", out.status);
}

#[test]
#[ignore = "the other processes of the tests here"]
fn child() {
    let Ok(job) = std::env::var("GRAFT_TEST_JOB") else {
        return;
    };
    let dir = PathBuf::from(std::env::var_os("GRAFT_TEST_DIR").unwrap());
    match job.as_str() {
        "write until killed" => write_on(&dir),
        "add" => {
            let files = vec![FileInput::path(dir.join("new.txt"))];
            open(&dir).add(new("new", files)).unwrap();
        }
        "edit" => {
            let lib = open(&dir);
            let a = lib.find("old").unwrap();
            let e = AssetEdit {
                files: Some(vec![FileInput::path(dir.join("new.txt"))]),
                ..AssetEdit::default()
            };
            edit(&lib, &a, e);
        }
        "delete" => {
            let lib = open(&dir);
            let ids = vec![lib.find("old").unwrap().id];
            lib.call(AssetCall::Delete { ids }).unwrap();
        }
        "share" => share(&dir),
        "sweep" => {
            let lib = open(&dir);
            for _ in 0..60 {
                lib.tidy();
            }
        }
        "full" => full(&dir),
        other => panic!("{other}"),
    }
}

/// Adds, edits, deletes and takes back without end.
fn write_on(dir: &Path) {
    let lib = open(dir);
    let mut n = 0u64;
    loop {
        n += 1;
        let source = dir.join(format!("source-{}", std::process::id()));
        fs::write(&source, format!("{n} {}", "x".repeat(200_000))).unwrap();
        let name = lib.write(|w| w.free_name("a", None)).unwrap();
        let a = lib.add(new(&name, vec![FileInput::path(&source)])).unwrap();
        fs::write(&source, format!("{n} again")).unwrap();
        let e = AssetEdit {
            files: Some(vec![FileInput::path(&source)]),
            tags: Some(vec![format!("t{n}")]),
            ..AssetEdit::default()
        };
        let b = edit(&lib, &a.asset, e);
        let changes = vec![b.undo.unwrap()];
        lib.call(AssetCall::Undo { changes }).unwrap();
        if n % 3 == 0 {
            let ids = vec![a.asset.id];
            lib.call(AssetCall::Delete { ids }).unwrap();
        }
    }
}

/// The items in the library, the deleted ones too, by the names in its folders.
fn made(root: &Path) -> usize {
    let layout = disk::Layout {
        root: root.join("assets"),
    };
    let ids: BTreeSet<_> = [layout.items(), layout.deleted()]
        .iter()
        .flat_map(|d| disk::names(d).unwrap_or_default())
        .filter_map(|n| disk::item_id(&n))
        .collect();
    ids.len()
}

#[test]
fn killed_at_any_moment_the_library_is_whole() {
    let h = Home::new("killed");
    let mut last = 0;
    for round in 0..25u64 {
        let mut c = command("write until killed", &h.0).spawn().unwrap();
        // The clock starts when it has made one, however slow the computer is: every kill falls into its work.
        let started = std::time::Instant::now();
        while made(&h.0) <= last {
            assert!(
                c.try_wait().unwrap().is_none(),
                "the writer ended by itself"
            );
            assert!(
                started.elapsed() < Duration::from_secs(60),
                "it writes nothing"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        std::thread::sleep(Duration::from_millis(round * 37 % 240));
        c.kill().unwrap();
        c.wait().unwrap();
        let lib = h.open();
        let n = check_whole(&lib);
        assert!(n >= last, "{n} assets after {last}");
        last = n;
        lib.tidy();
        assert_eq!(check_whole(&lib), n);
    }
    assert!(last >= 25, "only {last} assets were made in all rounds");
    println!("{last} assets after 25 kills, all whole");
}

#[test]
fn a_crash_between_two_steps_leaves_the_state_before_or_after() {
    for (job, place, after) in [
        ("add", "copied", false),
        ("add", "before", false),
        ("add", "item", true),
        ("edit", "copied", false),
        ("edit", "before", false),
        ("edit", "item", true),
        ("delete", "before", false),
        ("delete", "item", true),
    ] {
        let h = Home::new("steps");
        let old = h
            .open()
            .add(new("old", vec![h.text("old.txt")]))
            .unwrap()
            .asset;
        h.text("new.txt");
        let mut c = command(job, &h.0);
        let out = c.env("GRAFT_TEST_DIE_AT", place).output().unwrap();
        assert!(!out.status.success(), "{job} at {place} went on");
        let lib = h.open();
        check_whole(&lib);
        let is = match job {
            "add" => lib.find("new").is_some(),
            "edit" => lib.get(&old.id).unwrap().versions.len() == 2,
            _ => lib.find("old").is_none(),
        };
        assert_eq!(is, after, "{job} at {place}");
        // The lock went with the process, the same goes through now, and the copy left over is swept.
        if !after {
            done(command(job, &h.0).spawn().unwrap());
            lib.refresh().unwrap();
            check_whole(&lib);
        }
        for f in tree(&lib.layout.files()) {
            age(&f, 2);
        }
        lib.tidy();
        check_whole(&lib);
        let named = lib.derived().unwrap();
        let names: usize = named
            .entries
            .iter()
            .map(|e| files_of(&e.asset).count())
            .sum();
        assert_eq!(tree(&lib.layout.files()).len(), names, "{job} at {place}");
    }
}

const EACH: usize = 15;

fn share(dir: &Path) {
    let lib = open(dir);
    let me = std::process::id();
    for i in 0..EACH {
        let source = dir.join(format!("{me}-{i}.txt"));
        fs::write(&source, format!("{}", i % 4)).unwrap();
        // The same names and the same contents as everybody else.
        loop {
            let AssetError::NameTaken { .. } = (match lib.add(new(
                &lib.write(|w| w.free_name("x", None)).unwrap(),
                vec![FileInput::path(&source)],
            )) {
                Ok(_) => break,
                Err(e) => e,
            }) else {
                panic!("not a taken name");
            };
        }
        // Everybody adds a tag of its own to one asset.
        loop {
            lib.refresh().unwrap();
            let a = lib.find("shared").unwrap();
            let mut tags = a.tags.clone();
            tags.push(format!("{me}-{i}"));
            let e = AssetEdit {
                tags: Some(tags),
                ..AssetEdit::default()
            };
            match lib.edit(&a.id, a.rev, e) {
                Ok(_) => break,
                Err(AssetError::Outdated { .. }) => {}
                Err(e) => panic!("{e}"),
            }
        }
    }
}

#[test]
fn several_grafts_write_at_once_and_nothing_is_lost() {
    let h = Home::new("share");
    let lib = h.open();
    lib.add(new("shared", vec![h.text("s.txt")])).unwrap();
    let mut all: Vec<Child> = (0..4)
        .map(|_| command("share", &h.0).spawn().unwrap())
        .collect();
    all.push(command("sweep", &h.0).spawn().unwrap());
    all.into_iter().for_each(done);
    lib.refresh().unwrap();
    assert_eq!(check_whole(&lib), 4 * EACH + 1);
    let shared = lib.find("shared").unwrap();
    assert_eq!(
        (shared.tags.len(), shared.rev),
        (4 * EACH, 4 * EACH as u64 + 1)
    );
    let names: std::collections::HashSet<String> = lib
        .names()
        .unwrap()
        .iter()
        .map(|n| name_key(&n.name))
        .collect();
    assert_eq!(names.len(), 4 * EACH + 1);
}

/// Without the reserve the disk itself says no: at every step, with everything left as it was.
fn full(dir: &Path) {
    let lib = open(dir);
    *lock(&lib.free) = Some(u64::MAX);
    let small = dir.join("small.bin");
    fs::write(&small, vec![7u8; 30_000]).unwrap();
    let old = lib
        .add(new("old", vec![FileInput::path(&small)]))
        .unwrap()
        .asset;
    let big = std::env::var_os("GRAFT_TEST_BIG").unwrap();
    let e = lib
        .add(new("big", vec![FileInput::path(&big)]))
        .unwrap_err();
    assert!(matches!(e, AssetError::NoRoom { .. }), "{e}");
    assert_eq!(tree(&lib.layout.files()).len(), 1);
    let filler = dir.join("filler");
    let (mut refused, mut went) = (0, 0);
    for left in (0..80_000).step_by(4096) {
        // Fill it, then give back a little.
        let mut f = fs::File::create(&filler).unwrap();
        while std::io::Write::write(&mut f, &[1u8; 4096]).is_ok_and(|n| n > 0) {}
        let len = f.metadata().unwrap().len();
        f.set_len(len.saturating_sub(left)).unwrap();
        let source = dir.join("source.bin");
        let known = lib.derived().unwrap().entries.len();
        // The source itself is there before the disk is full.
        fs::write(&small, vec![(left / 4096) as u8; 30_000]).unwrap();
        let _ = &source;
        let now = lib.get(&old.id).unwrap();
        let add = lib.add(new(&format!("a{left}"), vec![FileInput::path(&small)]));
        let change = lib.edit(&now.id, now.rev, describe(&format!("{left}")));
        for r in [&add, &change] {
            match r {
                Ok(_) => went += 1,
                Err(_) => refused += 1,
            }
        }
        let again = open(dir);
        check_whole(&again);
        assert_eq!(
            again.derived().unwrap().entries.len(),
            known + usize::from(add.is_ok())
        );
        let is = again.get(&old.id).unwrap();
        assert_eq!(is.rev, now.rev + u64::from(change.is_ok()));
        let parts = tree(&lib.layout.root);
        assert!(
            !parts
                .iter()
                .any(|p| p.to_string_lossy().contains(".part-")
                    || p.to_string_lossy().contains(".tmp-")),
            "{parts:?}"
        );
        fs::remove_file(&filler).unwrap();
    }
    assert!(refused >= 5 && went >= 5, "{refused} refused, {went} went");
    eprintln!("a full disk: {refused} refused, {went} went, all whole");
}

/// A volume of 4 MB of this test's own, where Linux lets a process have one (a private mount).
#[cfg(target_os = "linux")]
#[test]
fn on_a_full_disk_nothing_is_half_written() {
    let h = Home::new("volume");
    let mount = "mount -t tmpfs -o size=4m none \"$1\" && shift && exec \"$@\"";
    let inside = |dir: &Path| {
        let mut c = Command::new("unshare");
        c.args(["-rm", "sh", "-c", mount, "sh"]).arg(dir);
        c
    };
    let volume = h.0.join("volume");
    fs::create_dir(&volume).unwrap();
    if !inside(&volume)
        .arg("true")
        .output()
        .is_ok_and(|o| o.status.success())
    {
        println!("skipped: no private mounts on this computer");
        return;
    }
    let big = h.file("big.bin", vec![3u8; 6 << 20]);
    let child = command("full", &volume);
    let mut c = inside(&volume);
    c.arg(child.get_program()).args(child.get_args());
    c.env("GRAFT_TEST_JOB", "full")
        .env("GRAFT_TEST_DIR", &volume)
        .env("GRAFT_TEST_BIG", big)
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    let out = c.output().unwrap();
    let text = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{text}");
    println!("{text}");
}

#[test]
fn the_free_space_graft_leaves_is_not_used() {
    let h = Home::new("reserve");
    let lib = h.open();
    lib.set_keep_free(10 << 30);
    let a = |lib: &Library| lib.add(new("a", vec![h.text("a.txt")]));
    *lock(&lib.free) = Some((10 << 30) + 5);
    let len = "the text of a.txt".len() as u64;
    assert_eq!(a(&lib).unwrap_err(), AssetError::NoRoom { needed: len - 5 });
    assert!(tree(&lib.layout.files()).is_empty());
    *lock(&lib.free) = Some((10 << 30) + len);
    let made = a(&lib).unwrap().asset;
    // What needs no room goes on below it: words, a link, deleting.
    *lock(&lib.free) = Some(1 << 20);
    let made = edit(&lib, &made, describe("x")).asset;
    let film = FileInput::of(graft_types::FileSource::Path {
        path: h.file("film.txt", "film"),
        link: true,
    });
    lib.add(new("film", vec![film])).unwrap();
    lib.call(AssetCall::Delete { ids: vec![made.id] }).unwrap();
}
