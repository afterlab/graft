//! Session folders, `<data>/tmp/session-<pid>/`: previews and worker temp files of one engine,
//! removed when it shuts down. A folder left behind by an engine that ended without shutting down
//! (killed, crashed) is removed by the next start: its lock file is no longer held.

use std::{fs::File, path::Path, time::Duration};

const LOCK: &str = ".lock";
/// A folder without a lock file (written by an older release) is removed once it is this old.
const UNLOCKED_AGE: Duration = Duration::from_secs(24 * 3600);

/// Removes the session folders next to `own` that no engine holds, then locks `own`. The lock is
/// held as long as the returned file is open.
pub(crate) fn claim(own: &Path) -> Option<File> {
    if let Some(parent) = own.parent()
        && let Ok(entries) = std::fs::read_dir(parent)
    {
        for e in entries.flatten() {
            let dir = e.path();
            if dir == own || !e.file_name().to_string_lossy().starts_with("session-") {
                continue;
            }
            if stale(&dir) {
                let _ = std::fs::remove_dir_all(&dir);
            }
        }
    }
    let file = File::create(own.join(LOCK)).ok()?;
    file.try_lock().ok()?;
    Some(file)
}

/// An engine that runs now holds this session folder.
pub(crate) fn held(dir: &Path) -> bool {
    File::open(dir.join(LOCK)).is_ok_and(|f| f.try_lock().is_err())
}

fn stale(dir: &Path) -> bool {
    match File::open(dir.join(LOCK)) {
        Ok(f) => f.try_lock().is_ok(),
        Err(_) => dir
            .metadata()
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.elapsed().ok())
            .is_some_and(|age| age > UNLOCKED_AGE),
    }
}
