//! Where the engine listens: endpoint names, the run directory and its permissions.

use sha2::{Digest, Sha256};
use std::{
    io,
    path::{Path, PathBuf},
};

/// Longest Unix socket path that is portable (`sun_path` is 104 bytes on macOS, 108 on Linux).
const MAX_SOCKET_PATH: usize = 100;

/// `<data>/run`: the endpoint (when it lives under the data dir), the token and the info file.
pub(crate) fn run_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("run")
}

/// Random 32-byte token in `<data>/run/engine.token` (user-only permissions); clients present it.
pub fn token_path(data_dir: &Path) -> PathBuf {
    run_dir(data_dir).join("engine.token")
}

/// Held by the engine that serves the endpoint (see [`crate::lock`]).
pub fn lock_path(data_dir: &Path) -> PathBuf {
    data_dir.join("engine.lock")
}

/// Who holds the lock, for error messages (the lock file itself cannot be read on Windows while held).
pub(crate) fn info_path(data_dir: &Path) -> PathBuf {
    run_dir(data_dir).join("engine.info")
}

/// Documents saved by a handover, for the starting app to open.
pub fn recovery_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("recovery")
}

/// Linux: `$XDG_RUNTIME_DIR/graft/engine.sock` (fallback `<data>/run/engine.sock`, directory mode 0700);
/// macOS: `<data>/run/engine.sock`; Windows: `\\.\pipe\graft-engine-<hash of the user>` with a DACL granting
/// only the current user. An explicit `GRAFT_DATA_DIR` switches every OS to `<data>/run/engine.sock`
/// (Windows: the pipe name adds a hash of the data dir).
pub fn endpoint(data_dir: &Path) -> String {
    // A test never meets the Graft of the person who runs it.
    let explicit = std::env::var_os("GRAFT_DATA_DIR").is_some_and(|v| !v.is_empty())
        || graft_types::test_run::home().is_some();
    let xdg = std::env::var_os("XDG_RUNTIME_DIR").map(PathBuf::from);
    endpoint_for(data_dir, explicit, xdg.as_deref(), &user_identity())
}

pub(crate) fn endpoint_for(
    data_dir: &Path,
    explicit: bool,
    xdg: Option<&Path>,
    user: &str,
) -> String {
    if cfg!(windows) {
        let mut seed = user.to_string();
        if explicit {
            seed.push('|');
            seed.push_str(&data_dir.to_string_lossy());
        }
        return format!(r"\\.\pipe\graft-engine-{}", short_hash(&seed));
    }
    let runtime = xdg.filter(|p| p.is_absolute());
    match runtime {
        Some(x) if cfg!(target_os = "linux") && !explicit => x.join("graft").join("engine.sock"),
        _ => run_dir(data_dir).join("engine.sock"),
    }
    .to_string_lossy()
    .into_owned()
}

fn short_hash(s: &str) -> String {
    Sha256::digest(s.as_bytes())
        .iter()
        .take(8)
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// A stable per-user string. The pipe name only separates users; the DACL is what keeps others out.
fn user_identity() -> String {
    ["USERDOMAIN", "USERNAME", "USER", "LOGNAME"]
        .iter()
        .filter_map(|k| std::env::var(k).ok())
        .collect::<Vec<_>>()
        .join("\\")
}

/// An endpoint with a name of its own in the engine's place. Nobody has to find it, so it is in the runtime directory also
/// with an explicit `GRAFT_DATA_DIR`, whose path may be too long for a socket.
pub(crate) fn side_endpoint(data_dir: &Path, name: &str) -> io::Result<String> {
    let xdg = std::env::var_os("XDG_RUNTIME_DIR").map(PathBuf::from);
    let engine = endpoint_for(data_dir, false, xdg.as_deref(), &user_identity());
    let Some(folder) = socket_path(&engine).and_then(|p| p.parent().map(Path::to_path_buf)) else {
        return Ok(format!("{engine}-{name}"));
    };
    private_dir(&folder)?;
    remove_dead(&folder, SETTLED);
    let path = folder.join(format!("{name}.sock"));
    Ok(path.to_string_lossy().into_owned())
}

/// A socket exists for a moment before anybody can listen on it: a younger one is let be.
const SETTLED: std::time::Duration = std::time::Duration::from_secs(60);

/// The sockets of chats whose app ended without taking them along. One somebody listens on stays.
#[cfg(unix)]
pub(crate) fn remove_dead(folder: &Path, settled: std::time::Duration) {
    for entry in std::fs::read_dir(folder).into_iter().flatten().flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let made = entry.metadata().and_then(|m| m.modified()).ok();
        let age = made.and_then(|t| t.elapsed().ok()).unwrap_or_default();
        let refused = |e: &io::Error| e.kind() == io::ErrorKind::ConnectionRefused;
        if name.starts_with("chat-")
            && age >= settled
            && std::os::unix::net::UnixStream::connect(entry.path()).is_err_and(|e| refused(&e))
        {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

/// A pipe is gone with its program.
#[cfg(not(unix))]
fn remove_dead(_folder: &Path, _settled: std::time::Duration) {}

/// Creates the directories the endpoint, token and info file live in, readable by this user only.
pub(crate) fn prepare_dirs(data_dir: &Path) -> io::Result<()> {
    private_dir(&run_dir(data_dir))?;
    if let Some(parent) =
        socket_path(&endpoint(data_dir)).and_then(|p| p.parent().map(Path::to_path_buf))
        && !parent.starts_with(data_dir)
    {
        private_dir(&parent)?;
    }
    Ok(())
}

/// The filesystem path of a Unix endpoint; `None` for a Windows pipe name.
pub(crate) fn socket_path(endpoint: &str) -> Option<PathBuf> {
    (!cfg!(windows)).then(|| PathBuf::from(endpoint))
}

pub(crate) fn check_endpoint_len(endpoint: &str) -> io::Result<()> {
    if socket_path(endpoint).is_some() && endpoint.len() > MAX_SOCKET_PATH {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "the socket path is too long for a Unix socket ({} bytes): set a shorter GRAFT_DATA_DIR",
                endpoint.len()
            ),
        ));
    }
    Ok(())
}

#[cfg(unix)]
fn private_dir(dir: &Path) -> io::Result<()> {
    use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
    std::fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(dir)?;
    // Only the owner can change the mode, so this also fails for a directory owned by someone else.
    std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))
}

#[cfg(not(unix))]
fn private_dir(dir: &Path) -> io::Result<()> {
    // The data dir sits under the user profile, whose ACL already excludes other users.
    std::fs::create_dir_all(dir)
}

#[cfg(unix)]
pub(crate) fn restrict_file(path: &Path) -> io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))
}

#[cfg(not(unix))]
pub(crate) fn restrict_file(_path: &Path) -> io::Result<()> {
    Ok(())
}

pub(crate) fn socket_name(endpoint: &str) -> io::Result<interprocess::local_socket::Name<'static>> {
    use interprocess::local_socket::{GenericFilePath, GenericNamespaced, ToFsName, ToNsName};
    if cfg!(windows) {
        let bare = endpoint
            .strip_prefix(r"\\.\pipe\")
            .unwrap_or(endpoint)
            .to_string();
        bare.to_ns_name::<GenericNamespaced>()
    } else {
        endpoint.to_string().to_fs_name::<GenericFilePath>()
    }
}
