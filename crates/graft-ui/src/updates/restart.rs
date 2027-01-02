//! Starting the new version after an update on Linux.
//!
//! An AppImage's runtime stays (a small process holding the old image) until the last copy of a pipe it gave the
//! program is closed, and every program started from it inherits that pipe. The updater needs it: it runs from
//! inside the old image. The new version must not get it, or the old runtime stays as long as the new one runs.
//! So the updater does not start the new version itself: a shell of the system does, handed nothing but its
//! three standard streams, once the updater has ended.

use std::os::unix::process::CommandExt as _;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

/// How long an updater has to end for it to count as one that does not go: it waits for this process.
const PATIENCE: Duration = Duration::from_secs(1);

/// Parent, name and whether it still runs, from `/proc/<pid>/stat`.
fn stat(pid: u32) -> Option<(u32, String, bool)> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    // "pid (name) state parent ...", and the name may hold anything.
    let (name, rest) = stat.split_once('(')?.1.rsplit_once(") ")?;
    let mut rest = rest.split(' ');
    // Z: ended, and not yet looked after.
    let runs = !matches!(rest.next()?, "Z" | "X");
    Some((rest.next()?.parse().ok()?, name.to_owned(), runs))
}

/// Whether the process still runs after [`PATIENCE`].
pub(super) fn stays(pid: u32) -> bool {
    let until = Instant::now() + PATIENCE;
    while stat(pid).is_some_and(|(.., runs)| runs) {
        if Instant::now() >= until {
            return true;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    false
}

/// The updater this process started and that still runs.
pub(super) fn updater() -> Option<u32> {
    let me = std::process::id();
    let processes = std::fs::read_dir("/proc").ok()?;
    processes.flatten().find_map(|entry| {
        let pid: u32 = entry.file_name().to_str()?.parse().ok()?;
        let (parent, name, runs) = stat(pid)?;
        (name == "UpdateNix" && runs && parent == me && pid != me).then_some(pid)
    })
}

/// Starts `program` once the process `after` has ended, with none of this process's other open files.
pub(super) fn start_after(after: u32, program: &Path) -> std::io::Result<Child> {
    let mut shell = Command::new("/bin/sh");
    let wait = r#"while kill -0 "$1" 2>/dev/null; do sleep 0.2; done; exec "$2""#;
    shell
        .args(["-c", wait, "sh", &after.to_string()])
        .arg(program)
        .stdin(Stdio::null())
        .process_group(0);
    // The folder this process works in may be inside the old image.
    if let Some(home) = std::env::var_os("HOME") {
        shell.current_dir(home);
    }
    // SAFETY: only system calls between fork and exec. The files are marked, not closed, so that the pipe `spawn`
    // reports a failed start on stays until then.
    unsafe {
        shell.pre_exec(|| {
            if libc::syscall(
                libc::SYS_close_range,
                3u32,
                u32::MAX,
                libc::CLOSE_RANGE_CLOEXEC,
            ) != 0
            {
                for fd in 3..4096 {
                    libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC);
                }
            }
            Ok(())
        });
    }
    shell.spawn()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt as _;
    use std::time::Duration;

    /// What the AppImage runtime does: a pipe every child inherits. The program started after the updater must
    /// not hold it, and starts only when the updater is done.
    #[test]
    fn the_new_version_is_handed_no_file_of_the_old_one_and_starts_after_the_updater() {
        let dir = std::env::temp_dir().join(format!("graft-restart-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (seen, program) = (dir.join("seen"), dir.join("program"));
        let script = format!(
            "#!/bin/sh\nls -l /proc/$$/fd > '{0}.part'\nmv '{0}.part' '{0}'\n",
            seen.display()
        );
        std::fs::write(&program, script).unwrap();
        std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o755)).unwrap();
        let mut ends = [0; 2];
        // SAFETY: two new descriptors, closed below; without CLOEXEC, like the runtime's.
        assert_eq!(unsafe { libc::pipe(ends.as_mut_ptr()) }, 0);
        let inode = std::fs::read_link(format!("/proc/self/fd/{}", ends[0])).unwrap();

        let mut updater = Command::new("sleep").arg("60").spawn().unwrap();
        let mut shell = start_after(updater.id(), &program).unwrap();
        std::thread::sleep(Duration::from_millis(500));
        assert!(!seen.exists(), "it started while the updater ran");
        updater.kill().unwrap();
        updater.wait().unwrap();
        shell.wait().unwrap();

        let files = std::fs::read_to_string(&seen).unwrap();
        // SAFETY: the two descriptors made above.
        for fd in ends {
            unsafe { libc::close(fd) };
        }
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(!files.contains(inode.to_str().unwrap()), "{files}");
    }
}
