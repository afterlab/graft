//! Model folders that are not there for a while: a drive that is mounted late, or was unplugged.

use super::*;
use crate::models::RootLayout;
use std::{fs, sync::mpsc::Receiver};

struct Drive {
    dir: PathBuf,
}

impl Drive {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("graft-away-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self { dir }
    }

    fn models(&self) -> PathBuf {
        self.dir.join("drive")
    }

    fn put(&self, name: &str) -> PathBuf {
        let path = self.models().join(name);
        let mut bytes = 2u64.to_le_bytes().to_vec();
        bytes.extend_from_slice(b"{}");
        bytes.extend_from_slice(name.as_bytes());
        fs::create_dir_all(self.models()).unwrap();
        fs::write(&path, bytes).unwrap();
        path
    }

    fn unplug(&self) {
        // A file that is being hashed holds its folder on Windows.
        graft_types::fs_util::rename(&self.models(), &self.dir.join("away")).unwrap();
    }

    fn plug_in(&self) {
        graft_types::fs_util::rename(&self.dir.join("away"), &self.models()).unwrap();
    }

    fn open(&self) -> ModelRegistry {
        let root = ModelRoot {
            path: self.models(),
            layout: RootLayout::Flat,
            read_only: true,
        };
        ModelRegistry::open(vec![root], self.dir.join("index.json")).unwrap()
    }
}

impl Drop for Drive {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn hash_all(reg: &ModelRegistry) -> usize {
    let never = AtomicBool::new(false);
    reg.hash_pending(1, &never, &|_| {}).hashed
}

fn hashes(reg: &ModelRegistry) -> Vec<(String, Option<Sha256>)> {
    let all = reg.list(&ModelQuery::default());
    all.into_iter().map(|e| (e.name, e.sha256)).collect()
}

#[test]
fn a_drive_that_was_away_is_not_read_again() {
    let drive = Drive::new("hashes");
    (0..5).for_each(|n| drop(drive.put(&format!("{n}.safetensors"))));
    let reg = drive.open();
    reg.scan().unwrap();
    assert_eq!(hash_all(&reg), 5);
    let before = hashes(&reg);

    // Graft starts twice while the drive is not there.
    drive.unplug();
    for _ in 0..2 {
        let reg = drive.open();
        reg.scan().unwrap();
        assert!(
            hashes(&reg).is_empty(),
            "nothing is listed that is not there"
        );
    }
    drive.plug_in();
    let reg = drive.open();
    assert_eq!(reg.scan().unwrap().pending_hash, 0);
    assert_eq!(hashes(&reg), before);
    assert_eq!(hash_all(&reg), 0);
}

#[test]
fn a_file_that_comes_back_as_another_one_is_read() {
    let drive = Drive::new("other");
    let (a, b) = (drive.put("a.safetensors"), drive.put("b.safetensors"));
    let reg = drive.open();
    reg.scan().unwrap();
    hash_all(&reg);
    drive.unplug();
    reg.scan().unwrap();
    drive.plug_in();
    // Another size, and another time alone.
    fs::write(&a, b"\x02\0\0\0\0\0\0\0{}something longer than it was").unwrap();
    let file = fs::File::options().write(true).open(&b).unwrap();
    let hour = Duration::from_secs(3600);
    file.set_modified(SystemTime::now() - hour).unwrap();
    drop(file);
    assert_eq!(reg.scan().unwrap().pending_hash, 2);
}

fn watched(reg: &ModelRegistry) -> (ModelWatcher, Receiver<usize>) {
    let (tx, rx) = mpsc::channel();
    let (quiet, look) = (Duration::from_millis(50), Duration::from_millis(100));
    let watcher = reg.watch_looking(quiet, look, move |report| {
        let _ = tx.send(report.files);
    });
    (watcher.unwrap(), rx)
}

/// Waits until a scan has found so many files.
fn until(rx: &Receiver<usize>, files: usize) {
    let end = Instant::now() + Duration::from_secs(20);
    loop {
        let left = end.saturating_duration_since(Instant::now());
        match rx.recv_timeout(left) {
            Ok(n) if n == files => return,
            Ok(_) => {}
            Err(_) => panic!("no scan found {files} files"),
        }
    }
}

#[test]
fn a_folder_that_appears_is_found_and_watched() {
    let drive = Drive::new("appears");
    let reg = drive.open();
    reg.scan().unwrap();
    let (_watcher, rx) = watched(&reg);
    drive.put("a.safetensors");
    until(&rx, 1);
    // From then on by what the system says.
    drive.put("b.safetensors");
    until(&rx, 2);

    // The same when it goes and comes back.
    drive.unplug();
    std::thread::sleep(Duration::from_millis(300));
    drive.plug_in();
    until(&rx, 2);
    drive.put("c.safetensors");
    until(&rx, 3);
    reg.close();
}

/// Between two looks a folder may go and come back: it is the same one, and the system tells nothing of it any more.
/// (Windows goes on telling of a folder that was renamed, so there is nothing to mend.)
#[cfg(unix)]
#[test]
fn a_folder_that_was_away_for_a_moment_is_watched_again() {
    let drive = Drive::new("moment");
    drive.put("a.safetensors");
    let mut watcher = {
        let (root, quiet) = (drive.models(), Duration::from_millis(50));
        let ours = move |path: &Path| is_model_path(std::slice::from_ref(&root), path);
        FolderWatcher::start(&[], quiet, ours, |_| {}).unwrap()
    };
    let mut place = Place::new(drive.models());
    assert!(place.look(&mut watcher) && !place.look(&mut watcher));
    drive.unplug();
    drive.plug_in();
    let end = Instant::now() + Duration::from_secs(20);
    while watcher.hears(&drive.models()) {
        assert!(Instant::now() < end, "the system said nothing");
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(place.look(&mut watcher), "it is scanned again");
    assert!(watcher.hears(&drive.models()) && !place.look(&mut watcher));
}
