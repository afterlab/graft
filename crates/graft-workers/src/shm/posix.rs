//! POSIX backend: `shm_open` + `ftruncate` + `posix_fallocate` (Linux) + `mmap` through memmap2.

use memmap2::{MmapMut, MmapOptions};
use std::{
    ffi::CString,
    fs::File,
    io,
    os::fd::{FromRawFd, OwnedFd},
};

pub struct Map {
    map: MmapMut,
}

fn c_name(name: &str) -> io::Result<CString> {
    CString::new(format!("/{name}"))
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "NUL in segment name"))
}

fn shm_open(name: &str, flags: libc::c_int, mode: libc::mode_t) -> io::Result<File> {
    let c = c_name(name)?;
    // SAFETY: `c` is a valid NUL-terminated string; the returned descriptor is owned by the File.
    let fd = unsafe { libc::shm_open(c.as_ptr(), flags | libc::O_CLOEXEC, mode) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `fd` is a fresh descriptor nobody else owns.
    Ok(File::from(unsafe { OwnedFd::from_raw_fd(fd) }))
}

impl Map {
    pub fn create(name: &str, len: u64) -> io::Result<Self> {
        let file = shm_open(name, libc::O_CREAT | libc::O_EXCL | libc::O_RDWR, 0o600)?;
        let made = (|| {
            file.set_len(len)?;
            reserve(&file, len)?;
            // SAFETY: the segment is private to this user and sized above; concurrent writers are the
            // protocol's other side, which only touches it between the handshake messages.
            unsafe { MmapOptions::new().len(len as usize).map_mut(&file) }
        })();
        match made {
            Ok(map) => Ok(Self { map }),
            Err(e) => {
                let _ = unlink(name);
                Err(e)
            }
        }
    }

    pub fn open(name: &str, len: u64) -> io::Result<Self> {
        let file = shm_open(name, libc::O_RDWR, 0)?;
        if file.metadata()?.len() < len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("segment {name} is smaller than the {len} bytes announced"),
            ));
        }
        // SAFETY: as in `create`; the length was checked against the segment's size.
        let map = unsafe { MmapOptions::new().len(len as usize).map_mut(&file)? };
        Ok(Self { map })
    }

    pub fn as_slice(&self) -> &[u8] {
        &self.map
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.map
    }
}

#[cfg(target_os = "linux")]
fn reserve(file: &File, len: u64) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    // SAFETY: plain syscall on a descriptor we own. It returns the error code instead of setting errno.
    let rc = unsafe { libc::posix_fallocate(file.as_raw_fd(), 0, len as libc::off_t) };
    if rc == 0 {
        Ok(())
    } else {
        Err(io::Error::from_raw_os_error(rc))
    }
}

#[cfg(not(target_os = "linux"))]
fn reserve(_file: &File, _len: u64) -> io::Result<()> {
    Ok(())
}

pub fn unlink(name: &str) -> io::Result<()> {
    let c = c_name(name)?;
    // SAFETY: valid NUL-terminated name.
    if unsafe { libc::shm_unlink(c.as_ptr()) } == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

const SHM_DIR: &str = "/dev/shm";
/// The prefix of earlier builds; the stale-host sweep still removes such segments.
const OLD_HOST_PREFIX: &str = "lx";

/// Linux only: segments are files in `/dev/shm`.
pub(crate) fn sweep(matches: impl Fn(&str) -> bool) -> usize {
    let Ok(dir) = std::fs::read_dir(SHM_DIR) else {
        return 0;
    };
    dir.flatten()
        .filter(|e| e.file_name().to_str().is_some_and(&matches))
        .filter(|e| std::fs::remove_file(e.path()).is_ok())
        .count()
}

/// `gr<pid>-…` segments (and `lx<pid>-…` from earlier builds) whose host process is gone.
pub(crate) fn sweep_dead_hosts() -> usize {
    let me = std::process::id();
    sweep(|name| {
        let Some(rest) = name
            .strip_prefix(super::HOST_PREFIX)
            .or_else(|| name.strip_prefix(OLD_HOST_PREFIX))
        else {
            return false;
        };
        let Some((pid, _)) = rest.split_once('-') else {
            return false;
        };
        let Ok(pid) = pid.parse::<u32>() else {
            return false;
        };
        // SAFETY: signal 0 only checks that the process exists.
        pid != me
            && unsafe { libc::kill(pid as libc::pid_t, 0) } != 0
            && io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH)
    })
}
