use super::*;
use std::sync::atomic::{AtomicU64, Ordering};

struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("graft-import-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("models")).unwrap();
        Self(dir)
    }

    fn file(&self, name: &str, bytes: &[u8]) -> (PathBuf, FileStamp) {
        let path = self.0.join(name);
        fs::write(&path, bytes).unwrap();
        let stamp = FileStamp::of(&path).unwrap();
        (path, stamp)
    }

    fn to(&self, name: &str) -> PathBuf {
        self.0.join("models").join(name)
    }

    fn models(&self) -> Vec<String> {
        let all = fs::read_dir(self.0.join("models")).unwrap();
        let mut names: Vec<String> = all
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        names
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn copy(
    (from, stamp): &(PathBuf, FileStamp),
    to: &Path,
    check: bool,
    go: Go,
) -> Result<Sha256, ImportError> {
    let part = part_path(to, "p1");
    let one = Import {
        from,
        stamp,
        part: &part,
        to,
        check,
    };
    one.copy(&|_| false, go)
}

#[test]
fn a_copy_is_whole_and_leaves_its_source() {
    let d = Dir::new("copy");
    let from = d.file("a.ckpt", b"weights");
    // What a try that was killed left behind.
    fs::write(part_path(&d.to("a.ckpt"), "p1"), b"old").unwrap();
    let read = AtomicU64::new(0);
    let go = |n| {
        read.fetch_add(n, Ordering::Relaxed);
        true
    };
    let hash = copy(&from, &d.to("a.ckpt"), true, &go).unwrap();
    assert_eq!(hash, super::super::hash_file(&from.0, None).unwrap());
    assert_eq!(fs::read(d.to("a.ckpt")).unwrap(), b"weights");
    assert_eq!(d.models(), ["a.ckpt"]);
    assert!(from.0.is_file());
    assert_eq!(read.into_inner(), 14, "once to copy, once to compare");
}

#[test]
fn nothing_is_ever_written_over() {
    let d = Dir::new("taken");
    let from = d.file("a.ckpt", b"new");
    let to = d.to("a.ckpt");
    fs::write(&to, b"old").unwrap();
    let taken = |r: Result<(), ImportError>| assert!(matches!(r, Err(ImportError::Taken)), "{r:?}");
    taken(copy(&from, &to, false, &|_| true).map(drop));
    taken(move_file(&from.0, &from.1, &to));
    taken(link_file(&from.0, &from.1, &to));
    #[cfg(unix)]
    taken(put_new_by_name(&from.0, &to).map_err(ImportError::from));
    assert_eq!(fs::read(&to).unwrap(), b"old");
    assert_eq!(d.models(), ["a.ckpt"]);
    assert_eq!(fs::read(&from.0).unwrap(), b"new");
    assert_eq!(free_name(to.parent().unwrap(), "a.ckpt"), "a-2.ckpt");
}

/// Eight copies want one name at the same moment: one gets it, and its file is whole.
#[test]
fn in_a_race_for_a_name_one_wins() {
    let d = Dir::new("race");
    let all: Vec<_> = (0..8u8)
        .map(|n| d.file(&format!("{n}.ckpt"), &vec![n; 1 << 20]))
        .collect();
    let to = d.to("one.ckpt");
    let start = std::sync::Barrier::new(all.len());
    let won = std::thread::scope(|s| {
        let tasks: Vec<_> = (all.iter().enumerate())
            .map(|(n, (from, stamp))| {
                let (to, start) = (&to, &start);
                s.spawn(move || {
                    let part = part_path(to, &format!("p{n}"));
                    let one = Import {
                        from,
                        stamp,
                        part: &part,
                        to,
                        check: false,
                    };
                    start.wait();
                    one.copy(&|_| false, &|_| true)
                })
            })
            .collect();
        let ends = tasks.into_iter().map(|t| t.join().unwrap());
        let won: Vec<usize> = (ends.enumerate())
            .filter_map(|(n, r)| match r {
                Ok(_) => Some(n),
                Err(ImportError::Taken) => None,
                Err(e) => panic!("{e:?}"),
            })
            .collect();
        won
    });
    assert_eq!(won.len(), 1);
    assert_eq!(fs::read(&to).unwrap(), vec![won[0] as u8; 1 << 20]);
    assert_eq!(d.models(), ["one.ckpt"]);
}

#[test]
fn another_file_in_its_place_is_not_taken() {
    let d = Dir::new("changed");
    let changed = |r: Result<(), ImportError>| {
        assert!(matches!(r, Err(ImportError::Changed)), "{r:?}");
        assert!(d.models().is_empty());
    };
    let from = d.file("a.ckpt", b"looked at");
    // Same name, size and time, another file.
    let time = fs::metadata(&from.0).unwrap().modified().unwrap();
    let other = d.file("b.ckpt", b"swapped !");
    let file = File::options().write(true).open(&other.0).unwrap();
    file.set_modified(time).unwrap();
    drop(file);
    fs::rename(&other.0, &from.0).unwrap();
    changed(copy(&from, &d.to("a.ckpt"), false, &|_| true).map(drop));
    changed(move_file(&from.0, &from.1, &d.to("a.ckpt")));
    changed(link_file(&from.0, &from.1, &d.to("a.ckpt")));
    changed(remove_source(&from.0, &from.1));
    assert!(from.0.is_file());
    fs::remove_file(&from.0).unwrap();
    changed(copy(&from, &d.to("a.ckpt"), false, &|_| true).map(drop));
    // Written to while it was copied.
    let from = d.file("c.ckpt", b"before");
    let go = |n| {
        if n > 0 {
            fs::write(&from.0, b"after that").unwrap();
        }
        true
    };
    changed(copy(&from, &d.to("c.ckpt"), false, &go).map(drop));
}

#[test]
fn a_stopped_copy_and_a_full_disk_leave_nothing() {
    let d = Dir::new("stop");
    let from = d.file("a.ckpt", &vec![1; 9 << 20]);
    let asked = AtomicU64::new(0);
    let stopped = copy(&from, &d.to("a.ckpt"), false, &|_| {
        asked.fetch_add(1, Ordering::Relaxed) < 2
    });
    assert!(matches!(stopped, Err(ImportError::Stopped)));
    assert!(d.models().is_empty());

    struct Full(usize);
    impl Write for Full {
        fn write(&mut self, b: &[u8]) -> io::Result<usize> {
            self.0 = self
                .0
                .checked_sub(b.len())
                .ok_or(io::ErrorKind::StorageFull)?;
            Ok(b.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let full = copy_hashed(
        &mut File::open(&from.0).unwrap(),
        &mut Full(5 << 20),
        &|_| true,
    );
    assert!(matches!(
        full.map_err(ImportError::from),
        Err(ImportError::DiskFull)
    ));
}

#[test]
fn the_same_content_ends_a_copy() {
    let d = Dir::new("same");
    let from = d.file("a.ckpt", b"weights");
    let to = d.to("a.ckpt");
    let part = part_path(&to, "p1");
    let one = Import {
        from: &from.0,
        stamp: &from.1,
        part: &part,
        to: &to,
        check: false,
    };
    assert!(matches!(
        one.copy(&|_| true, &|_| true),
        Err(ImportError::Same(_))
    ));
    assert!(d.models().is_empty());
}

#[test]
fn a_move_takes_the_file_and_a_link_leaves_it() {
    let d = Dir::new("move");
    let (from, stamp) = d.file("a.ckpt", b"weights");
    link_file(&from, &stamp, &d.to("link.ckpt")).unwrap();
    assert_eq!(fs::read(d.to("link.ckpt")).unwrap(), b"weights");
    assert_eq!(FileStamp::of(&d.to("link.ckpt")).unwrap(), stamp);
    fs::remove_file(d.to("link.ckpt")).unwrap();
    assert!(from.is_file());
    move_file(&from, &stamp, &d.to("a.ckpt")).unwrap();
    assert!(!from.exists());
    assert_eq!(fs::read(d.to("a.ckpt")).unwrap(), b"weights");
    #[cfg(unix)]
    {
        put_new_by_name(&d.to("a.ckpt"), &from).unwrap();
        assert!(from.is_file() && d.models().is_empty());
    }
}

/// A pipe is not a file, and nobody waits for it.
#[cfg(unix)]
#[test]
fn a_pipe_is_not_a_file() {
    let d = Dir::new("pipe");
    let from = d.file("a.ckpt", b"weights");
    fs::remove_file(&from.0).unwrap();
    let made = std::process::Command::new("mkfifo").arg(&from.0).status();
    assert!(made.unwrap().success());
    assert!(FileStamp::of(&from.0).is_none());
    assert!(matches!(
        copy(&from, &d.to("a.ckpt"), false, &|_| true),
        Err(ImportError::Changed)
    ));
}

#[test]
fn a_name_is_one_part_that_every_system_takes() {
    for good in [
        "a.ckpt",
        "Flux 1 dev (fp8).safetensors",
        "ä.gguf",
        "com10.pt",
        "console.pt",
    ] {
        assert!(is_safe_name(good), "{good}");
    }
    for bad in [
        "",
        ".",
        "..",
        ".a.ckpt",
        "a/b.ckpt",
        "..\\b.ckpt",
        "c:b.ckpt",
        "a.ckpt ",
        "a.ckpt.",
        "a\n.ckpt",
        "nul.ckpt",
        "COM1.ckpt",
        "lpt¹.ckpt",
        "con .ckpt",
        "a?.ckpt",
    ] {
        assert!(!is_safe_name(bad), "{bad:?}");
    }
    assert!(!is_safe_name(&"a".repeat(201)));
}
