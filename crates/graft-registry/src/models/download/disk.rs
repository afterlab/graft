//! Free disk space, checked before a model download starts and while it goes on.

use std::path::Path;

/// Bytes available to this user on the volume holding `path` (the nearest existing ancestor).
pub fn free_bytes(path: &Path) -> Option<u64> {
    let mut p = path;
    while !p.exists() {
        p = p.parent()?;
    }
    imp(p)
}

/// Whether two folders lie on one drive (each by its nearest existing ancestor).
pub fn same_drive(a: &Path, b: &Path) -> bool {
    let there = |p: &Path| p.ancestors().find(|p| p.exists()).map(Path::to_path_buf);
    match (there(a), there(b)) {
        (Some(a), Some(b)) => same(&a, &b),
        _ => false,
    }
}

#[cfg(unix)]
fn same(a: &Path, b: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    let drive = |p: &Path| p.metadata().map(|m| m.dev()).ok();
    drive(a).is_some() && drive(a) == drive(b)
}

#[cfg(not(unix))]
fn same(a: &Path, b: &Path) -> bool {
    use std::path::Component;
    let drive = |p: &Path| {
        let whole = p.canonicalize().ok()?;
        match whole.components().next()? {
            Component::Prefix(p) => Some(p.as_os_str().to_ascii_uppercase()),
            _ => None,
        }
    };
    drive(a).is_some() && drive(a) == drive(b)
}

#[cfg(unix)]
fn imp(path: &Path) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt;
    let c = std::ffi::CString::new(path.as_os_str().as_bytes()).ok()?;
    // SAFETY: `c` is a valid NUL-terminated path and `stat` a properly sized out-parameter.
    let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statvfs(c.as_ptr(), &mut stat) } != 0 {
        return None;
    }
    #[allow(clippy::unnecessary_cast)]
    Some(stat.f_bavail as u64 * stat.f_frsize as u64)
}

#[cfg(windows)]
fn imp(path: &Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
    let wide: Vec<u16> = path
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let mut free: u64 = 0;
    // SAFETY: `wide` is NUL-terminated; the two other out-parameters are optional and passed as null.
    let ok = unsafe {
        GetDiskFreeSpaceExW(
            wide.as_ptr(),
            &mut free,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    (ok != 0).then_some(free)
}

#[cfg(not(any(unix, windows)))]
fn imp(_: &Path) -> Option<u64> {
    None
}
