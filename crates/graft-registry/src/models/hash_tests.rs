//! The background hashing: it leaves the disk to runs, stops when the person says so, and misses no file.

use super::*;
use std::{path::Path, time::Duration};

fn registry(name: &str) -> (PathBuf, ModelRegistry) {
    let dir = std::env::temp_dir().join(format!("graft-hash-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("models")).unwrap();
    let root = ModelRoot {
        path: dir.join("models"),
        layout: RootLayout::Flat,
        read_only: true,
    };
    let reg = ModelRegistry::open(vec![root], dir.join("index.json")).unwrap();
    (dir, reg)
}

fn put(dir: &Path, name: &str) {
    let mut bytes = 2u64.to_le_bytes().to_vec();
    bytes.extend_from_slice(b"{}");
    bytes.extend_from_slice(name.as_bytes());
    std::fs::write(dir.join("models").join(name), bytes).unwrap();
}

#[test]
fn it_waits_while_runs_go_and_then_does_also_what_came_meanwhile() {
    let (dir, reg) = registry("held");
    put(&dir, "a.safetensors");
    reg.scan().unwrap();
    reg.hold_hashing(true);
    let job = reg.start_hashing(2, |_| {});
    std::thread::sleep(Duration::from_millis(300));
    let state = reg.hash_state();
    assert!(state.held && state.files_left == 1 && state.bytes_left > 0);
    // What a run itself needs does not wait.
    put(&dir, "b.safetensors");
    reg.scan().unwrap();
    let b = dir.join("models/b.safetensors");
    reg.hash_now(&b).unwrap();
    put(&dir, "c.safetensors");
    reg.scan().unwrap();
    assert_eq!(reg.hash_state().files_left, 2);
    reg.hold_hashing(false);
    assert_eq!(job.join().hashed, 2);
    assert_eq!(reg.hash_state(), HashState::default());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn stopped_it_stays_stopped_until_the_person_starts_it() {
    let (dir, reg) = registry("stopped");
    put(&dir, "a.safetensors");
    reg.scan().unwrap();
    reg.hold_hashing(true);
    let job = reg.start_hashing(1, |_| {});
    reg.stop_hashing();
    let until = std::time::Instant::now() + Duration::from_secs(10);
    while !job.is_finished() {
        assert!(
            std::time::Instant::now() < until,
            "stop ends it, held or not"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    reg.hold_hashing(false);
    // The next scan does not start it again.
    assert_eq!(reg.start_hashing(1, |_| {}).join().hashed, 0);
    assert!(reg.hash_state().stopped);
    reg.go_on_hashing();
    while reg.hash_state().files_left > 0 {
        assert!(std::time::Instant::now() < until);
        std::thread::sleep(Duration::from_millis(5));
    }
    // The index may still be written.
    reg.close();
    let _ = std::fs::remove_dir_all(&dir);
}
