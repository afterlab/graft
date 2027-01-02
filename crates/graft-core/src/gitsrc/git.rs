//! Running git: never interactive (no terminal prompt, no askpass, ssh in batch mode), only the
//! transports a plugin source may use, and every call bounded by a timeout after which git is killed.

use std::{
    io::Read,
    path::Path,
    process::{Command, Stdio},
    time::{Duration, Instant},
};

/// Listing a remote's refs.
pub(crate) const LIST_TIMEOUT: Duration = Duration::from_secs(60);
/// Fetching one commit (or, for an abbreviated commit, the whole history).
pub(crate) const FETCH_TIMEOUT: Duration = Duration::from_secs(600);
/// Local operations (init, read-tree, checkout-index).
pub(crate) const LOCAL_TIMEOUT: Duration = Duration::from_secs(120);

/// `GRAFT_GIT_TIMEOUT` (seconds) overrides the network timeouts.
fn network_timeout(default: Duration) -> Duration {
    std::env::var("GRAFT_GIT_TIMEOUT")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|s| *s > 0)
        .map_or(default, Duration::from_secs)
}

pub(crate) fn list_timeout() -> Duration {
    network_timeout(LIST_TIMEOUT)
}

pub(crate) fn fetch_timeout() -> Duration {
    network_timeout(FETCH_TIMEOUT)
}

/// Runs `git <args>` in `cwd` and returns its trimmed stdout, or the last line git printed on stderr.
pub fn run(args: &[&str], cwd: Option<&Path>, timeout: Duration) -> Result<String, String> {
    let mut cmd = Command::new("git");
    // Configuration that keeps a fetched repository inert and the call non-interactive.
    cmd.args([
        "-c",
        "protocol.ext.allow=never",
        "-c",
        "core.fsmonitor=false",
        "-c",
        "submodule.recurse=false",
        "-c",
        "advice.detachedHead=false",
    ]);
    cmd.args(args)
        .env("GIT_TERMINAL_PROMPT", "0")
        .env("GIT_ALLOW_PROTOCOL", "https:http:ssh:git:file")
        .env("GCM_INTERACTIVE", "never")
        .env("GIT_LFS_SKIP_SMUDGE", "1")
        .env_remove("GIT_ASKPASS")
        .env_remove("SSH_ASKPASS")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    // Windows: no console window over the app for each git call.
    graft_types::process::hide_console(&mut cmd);
    if std::env::var_os("GIT_SSH_COMMAND").is_none() {
        cmd.env("GIT_SSH_COMMAND", "ssh -o BatchMode=yes");
    }
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    let what = args
        .iter()
        .find(|a| !a.starts_with('-'))
        .copied()
        .unwrap_or("git");
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("cannot run git (is it installed?): {e}"))?;
    let mut out = child.stdout.take().map(|mut s| {
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = s.read_to_end(&mut buf);
            buf
        })
    });
    let mut err = child.stderr.take().map(|mut s| {
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = s.read_to_end(&mut buf);
            buf
        })
    });
    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!(
                    "git {what} timed out after {} s",
                    timeout.as_secs()
                ));
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(25)),
            Err(e) => return Err(format!("git {what}: {e}")),
        }
    };
    let stdout = out.take().and_then(|h| h.join().ok()).unwrap_or_default();
    let stderr = err.take().and_then(|h| h.join().ok()).unwrap_or_default();
    if status.success() {
        return Ok(String::from_utf8_lossy(&stdout).trim().to_owned());
    }
    let text = String::from_utf8_lossy(&stderr);
    // The first `fatal:` is the reason; lines of advice can follow it.
    let lines = || text.lines().map(str::trim).filter(|l| !l.is_empty());
    let why = lines()
        .find(|l| l.starts_with("fatal:"))
        .or_else(|| lines().last())
        .unwrap_or("failed");
    Err(format!("git {what}: {why}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_repository_that_is_gone_is_named_in_the_reason() {
        let gone = std::env::temp_dir().join(format!("graft-gone-{}", std::process::id()));
        let said = run(
            &["ls-remote", "--symref", &gone.display().to_string()],
            None,
            LOCAL_TIMEOUT,
        )
        .unwrap_err();
        assert!(said.starts_with("git ls-remote: fatal:"), "{said}");
        assert!(said.contains("graft-gone-"), "{said}");
    }
}
