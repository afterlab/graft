//! Which changes are told, and when. What the system says is made up where its timing would decide.

use super::*;
use notify::{Event, event::Flag};
use std::fs;

const QUIET: Duration = Duration::from_millis(200);

fn is_shown(path: &Path) -> bool {
    !path.components().any(|c| {
        let name = c.as_os_str().to_str();
        name.is_some_and(|n| n.starts_with(".big"))
    })
}

fn change(path: &str) -> Heard {
    let kind = EventKind::Modify(ModifyKind::Any);
    Heard::Event(Ok(Event::new(kind).add_path(path.into())))
}

/// What is told of the changes somebody sends.
fn settled(quiet: Duration) -> (Sender<Heard>, Receiver<Vec<PathBuf>>) {
    let (tell, heard) = mpsc::channel();
    let (tx, told) = mpsc::channel();
    std::thread::spawn(move || {
        settle(&heard, quiet, is_shown, move |paths| {
            let _ = tx.send(paths);
        })
    });
    (tell, told)
}

/// A download writes its part into a hidden folder of the model folder all the time.
#[test]
fn a_file_beside_a_part_that_is_written_is_told() {
    let dir = std::env::temp_dir().join(format!("graft-watch-part-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join(".big.download")).unwrap();
    let (tx, told) = mpsc::channel();
    let paths = [dir.clone()];
    let watcher = FolderWatcher::start(&paths, QUIET, is_shown, move |paths| {
        let _ = tx.send(paths);
    })
    .unwrap();
    let part = dir.join(".big.download/file.part");
    let (stop, stopped) = mpsc::channel::<()>();
    let writer = std::thread::spawn(move || {
        let mut n = 0u32;
        while stopped.recv_timeout(Duration::from_millis(20)) == Err(RecvTimeoutError::Timeout) {
            n += 1;
            fs::write(&part, n.to_le_bytes()).unwrap();
        }
    });
    std::thread::sleep(Duration::from_millis(300));
    fs::write(dir.join("new.safetensors"), b"x").unwrap();
    let said = told.recv_timeout(Duration::from_secs(20));
    drop(stop);
    writer.join().unwrap();
    drop(watcher);
    let _ = fs::remove_dir_all(&dir);
    let said = said.expect("told while the part is still written");
    assert!(said.iter().any(|p| p.ends_with("new.safetensors")));
    assert!(said.iter().all(|p| is_shown(p)), "{said:?}");
}

/// Changes that count and do not stop, such as a large file that is copied, are told now and then.
#[test]
fn changes_without_a_pause_are_told_at_the_latest_moment() {
    let (tell, told) = settled(Duration::from_millis(50));
    let (stop, stopped) = mpsc::channel::<()>();
    let writer = std::thread::spawn(move || {
        while stopped.recv_timeout(Duration::from_millis(5)) == Err(RecvTimeoutError::Timeout) {
            let _ = tell.send(change("large.safetensors"));
        }
    });
    let said = told.recv_timeout(Duration::from_secs(20));
    drop(stop);
    writer.join().unwrap();
    assert_eq!(said, Ok(vec![PathBuf::from("large.safetensors")]));
}

/// Several changes one after the other are one.
#[test]
fn what_comes_together_is_told_once() {
    let (tell, told) = settled(QUIET);
    for name in ["a", "b", ".big.download/file.part", "a"] {
        tell.send(change(name)).unwrap();
    }
    let said = told.recv_timeout(Duration::from_secs(20));
    assert_eq!(said, Ok(vec![PathBuf::from("a"), PathBuf::from("b")]));
    // Nothing is told of hidden files alone.
    tell.send(change(".big.download/file.part")).unwrap();
    assert!(told.recv_timeout(QUIET * 3).is_err());
}

/// The system drops changes when too many come at once, and says that it did.
#[test]
fn changes_the_system_lost_count_of_are_told() {
    let (tell, told) = settled(QUIET);
    let lost = Event::new(EventKind::Other).set_flag(Flag::Rescan);
    tell.send(Heard::Event(Ok(lost))).unwrap();
    let said = told.recv_timeout(Duration::from_secs(20));
    assert_eq!(said, Ok(Vec::new()));
}

/// A drive that is taken out is told as a removal on Linux and as an error on Windows.
#[test]
fn a_folder_that_is_gone_or_fails_is_heard_no_more() {
    let drive = PathBuf::from("drive");
    let event = |kind| Ok(Event::new(kind).add_path(drive.clone()));
    let all = std::slice::from_ref(&drive);
    assert_eq!(
        ended(&event(EventKind::Remove(notify::event::RemoveKind::Other))),
        all
    );
    let failed = notify::Error::generic("the drive is gone").add_path(drive.clone());
    assert_eq!(ended(&Err(failed)), all);
    assert!(ended(&event(EventKind::Modify(ModifyKind::Any))).is_empty());
}
