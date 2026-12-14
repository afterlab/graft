//! Directory junctions: the folder link Windows lets every user make.
//!
//! Why: a symbolic link to a folder needs Developer Mode or an administrator on Windows
//! (ERROR_PRIVILEGE_NOT_HELD), so `graft plugin add --link` failed for most users. A junction needs
//! no privilege and works for any folder on a local drive; Graft and Python follow it like a link.
//! It cannot point at a network folder (a `\\server\share` path or a mapped network drive): Windows
//! makes one but never follows it, so [`not_local`] is asked first.

use std::{
    ffi::c_void,
    io,
    os::windows::ffi::OsStrExt,
    path::{Component, Path, Prefix},
};
use windows_sys::Win32::{
    Foundation::{CloseHandle, GENERIC_WRITE, INVALID_HANDLE_VALUE},
    Storage::FileSystem::{
        CreateFileW, FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OPEN_REPARSE_POINT, GetDriveTypeW,
        OPEN_EXISTING,
    },
    System::{IO::DeviceIoControl, Ioctl::FSCTL_SET_REPARSE_POINT},
};

const IO_REPARSE_TAG_MOUNT_POINT: u32 = 0xA000_0003;
/// MAXIMUM_REPARSE_DATA_BUFFER_SIZE.
const MAX_REPARSE: usize = 16 * 1024;
/// GetDriveTypeW's answer for a network drive.
const DRIVE_REMOTE: u32 = 4;

/// What `target` is when a junction cannot point at it: "a network share" (`\\server\share\…`) or "a
/// mapped network drive" (`Z:\…` mapped to one); `None` for a folder on a local drive.
pub(crate) fn not_local(target: &Path) -> Option<&'static str> {
    let abs = std::path::absolute(target).ok()?;
    let Some(Component::Prefix(prefix)) = abs.components().next() else {
        return None;
    };
    match prefix.kind() {
        Prefix::UNC(..) | Prefix::VerbatimUNC(..) => Some("a network share"),
        Prefix::Disk(d) | Prefix::VerbatimDisk(d) => {
            let root: Vec<u16> = format!("{}:\\", d as char)
                .encode_utf16()
                .chain([0])
                .collect();
            // SAFETY: `root` is a NUL-terminated drive root such as `C:\`.
            (unsafe { GetDriveTypeW(root.as_ptr()) } == DRIVE_REMOTE)
                .then_some("a mapped network drive")
        }
        _ => None,
    }
}

/// The reparse data of a junction to `target` (an absolute, plain `C:\…` path).
fn reparse_data(target: &str) -> io::Result<Vec<u8>> {
    let target = target.trim_end_matches('\\');
    let subst: Vec<u16> = format!(r"\??\{target}").encode_utf16().collect();
    let print: Vec<u16> = target.encode_utf16().collect();
    let names = (subst.len() + 1 + print.len() + 1) * 2;
    // Four u16 offsets and lengths, then both names, each NUL-terminated.
    let data_len = 8 + names;
    let mut buf = Vec::with_capacity(8 + data_len);
    buf.extend(IO_REPARSE_TAG_MOUNT_POINT.to_le_bytes());
    buf.extend((data_len as u16).to_le_bytes());
    buf.extend(0u16.to_le_bytes());
    buf.extend(0u16.to_le_bytes());
    buf.extend(((subst.len() * 2) as u16).to_le_bytes());
    buf.extend((((subst.len() + 1) * 2) as u16).to_le_bytes());
    buf.extend(((print.len() * 2) as u16).to_le_bytes());
    for u in subst.iter().chain(&[0]).chain(&print).chain(&[0]) {
        buf.extend(u.to_le_bytes());
    }
    if buf.len() > MAX_REPARSE {
        return Err(io::Error::other(
            "the folder path is too long for a junction",
        ));
    }
    Ok(buf)
}

/// Makes `link` (which must not exist) a junction to the folder `target`.
pub(crate) fn create(target: &Path, link: &Path) -> io::Result<()> {
    if let Some(what) = not_local(target) {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!("a junction cannot point at {what}"),
        ));
    }
    let target = graft_types::fs_util::simplify(&std::path::absolute(target)?);
    let data = reparse_data(&target.to_string_lossy())?;
    std::fs::create_dir(link)?;
    let wide: Vec<u16> = link.as_os_str().encode_wide().chain([0]).collect();
    // SAFETY: `wide` is NUL-terminated; the optional security and template arguments are null.
    let handle = unsafe {
        CreateFileW(
            wide.as_ptr(),
            GENERIC_WRITE,
            0,
            std::ptr::null(),
            OPEN_EXISTING,
            FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS,
            std::ptr::null_mut(),
        )
    };
    if handle == INVALID_HANDLE_VALUE {
        let e = io::Error::last_os_error();
        let _ = std::fs::remove_dir(link);
        return Err(e);
    }
    let mut returned = 0u32;
    // SAFETY: `handle` is the open folder; `data` is a complete reparse buffer of the length given.
    let ok = unsafe {
        DeviceIoControl(
            handle,
            FSCTL_SET_REPARSE_POINT,
            data.as_ptr() as *const c_void,
            data.len() as u32,
            std::ptr::null_mut(),
            0,
            &mut returned,
            std::ptr::null_mut(),
        )
    };
    let e = io::Error::last_os_error();
    // SAFETY: `handle` is open and closed once.
    unsafe { CloseHandle(handle) };
    if ok == 0 {
        let _ = std::fs::remove_dir(link);
        return Err(e);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_junction_reads_and_removes_like_a_link() {
        let base = std::env::temp_dir().join(format!("graft-junction-{}", std::process::id()));
        let (target, link) = (base.join("target"), base.join("link"));
        std::fs::create_dir_all(&target).unwrap();
        std::fs::write(target.join("graft-plugin.json"), b"{}").unwrap();
        super::create(&target, &link).unwrap();
        assert_eq!(
            std::fs::read(link.join("graft-plugin.json")).unwrap(),
            b"{}"
        );
        assert!(link.symlink_metadata().unwrap().file_type().is_symlink());
        super::super::install::remove_link(&link).unwrap();
        assert!(!link.exists() && target.join("graft-plugin.json").is_file());
        std::fs::remove_dir_all(&base).unwrap();
    }

    #[test]
    fn network_folders_are_not_local() {
        use std::path::Path;
        assert_eq!(
            super::not_local(Path::new(r"\\srv\share\plugin")),
            Some("a network share")
        );
        assert_eq!(
            super::not_local(Path::new(r"\\?\UNC\srv\share\plugin")),
            Some("a network share")
        );
        assert_eq!(super::not_local(&std::env::temp_dir()), None);
        let err = super::create(
            Path::new(r"\\srv\share\plugin"),
            &std::env::temp_dir().join("never"),
        )
        .unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::Unsupported, "{err}");
    }
}
