//! A file that is still being written is listed, and read for its hash once it rests.

use super::*;
use crate::models::RootLayout;
use std::{fs, io::Write};

fn registry(name: &str) -> (PathBuf, ModelRegistry) {
    let dir = std::env::temp_dir().join(format!("graft-rest-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("models")).unwrap();
    let root = ModelRoot {
        path: dir.join("models"),
        layout: RootLayout::Flat,
        read_only: true,
    };
    let reg = ModelRegistry::open(vec![root], dir.join("index.json")).unwrap();
    (dir, reg)
}

fn append(path: &Path, bytes: &[u8]) {
    let mut f = fs::File::options()
        .create(true)
        .append(true)
        .open(path)
        .unwrap();
    f.write_all(bytes).unwrap();
}

fn aged(path: &Path) {
    let f = fs::File::options().write(true).open(path).unwrap();
    f.set_modified(SystemTime::now() - Duration::from_secs(3600))
        .unwrap();
}

fn until_hashed(reg: &ModelRegistry) {
    let end = Instant::now() + Duration::from_secs(30);
    while reg.hash_state().files_left > 0 {
        assert!(Instant::now() < end, "the file is not hashed");
        drop(reg.start_hashing(2, |_| {}));
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn reads(reg: &ModelRegistry) -> usize {
    reg.inner.reads.lock().unwrap().len()
}

/// A copy that goes on over several scans, as it is seen about every ten seconds.
fn grows(name: &str, then: impl Fn(&Path)) {
    let (dir, reg) = registry(name);
    let path = dir.join("models/big.safetensors");
    for _ in 0..6 {
        append(&path, &[7; 4096]);
        then(&path);
        assert_eq!(reg.scan().unwrap().files, 1, "it is listed");
        drop(reg.start_hashing(2, |_| {}));
        std::thread::sleep(Duration::from_millis(250));
    }
    assert_eq!(reads(&reg), 0, "not read while it grows");
    until_hashed(&reg);
    assert_eq!(reads(&reg), 1);
    reg.close();
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_file_that_grows_over_several_scans_is_read_once() {
    grows("grows", |_| {});
}

/// Some copy programs give the new file the time of the old one from the start.
#[test]
fn a_growing_file_with_an_old_time_is_not_read_either() {
    grows("old-time", aged);
}

#[test]
fn a_file_that_rests_is_hashed_at_once() {
    let (dir, reg) = registry("rests");
    let path = dir.join("models/a.safetensors");
    append(&path, b"weights");
    aged(&path);
    reg.scan().unwrap();
    let since = Instant::now();
    assert_eq!(reg.start_hashing(2, |_| {}).join().hashed, 1);
    assert!(
        since.elapsed() < Duration::from_secs(3),
        "{:?}",
        since.elapsed()
    );
    reg.close();
    let _ = fs::remove_dir_all(&dir);
}

/// A drive whose clock is ahead gives times that never get old.
#[test]
fn a_time_in_the_future_does_not_keep_a_file_from_being_hashed() {
    let (dir, reg) = registry("future");
    let path = dir.join("models/a.safetensors");
    append(&path, b"weights");
    let f = fs::File::options().write(true).open(&path).unwrap();
    f.set_modified(SystemTime::now() + Duration::from_secs(3600))
        .unwrap();
    drop(f);
    reg.scan().unwrap();
    let job = reg.start_hashing(2, |_| {});
    assert_eq!(job.join().hashed, 1);
    reg.close();
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn stopping_ends_the_wait_for_a_file_that_is_not_at_rest() {
    let (dir, reg) = registry("stop");
    append(&dir.join("models/a.safetensors"), b"weights");
    reg.scan().unwrap();
    let job = reg.start_hashing(2, |_| {});
    std::thread::sleep(Duration::from_millis(100));
    reg.stop_hashing();
    let report = job.join();
    assert_eq!((report.hashed, report.cancelled), (0, true));
    reg.close();
    let _ = fs::remove_dir_all(&dir);
}
