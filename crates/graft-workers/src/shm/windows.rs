//! Windows backend: named file mappings backed by the paging file (`CreateFileMappingW` with
//! `INVALID_HANDLE_VALUE`), opened with `OpenFileMappingW` and viewed with `MapViewOfFile`. Python's
//! `SharedMemory` uses the same calls with the same names. The mapping lives while any handle is open,
//! so "unlinking" is closing the creator's handle once the reader has answered `TransferDone`.

use std::{io, ptr};
use windows_sys::Win32::{
    Foundation::{CloseHandle, ERROR_ALREADY_EXISTS, GetLastError, HANDLE, INVALID_HANDLE_VALUE},
    System::Memory::{
        CreateFileMappingW, FILE_MAP_ALL_ACCESS, MapViewOfFile, OpenFileMappingW, PAGE_READWRITE,
        UnmapViewOfFile,
    },
};

pub struct Map {
    handle: HANDLE,
    view: *mut u8,
    len: usize,
}

// SAFETY: the view is plain memory owned by this value; access follows Rust's borrow rules through
// `as_slice` / `as_mut_slice`, and the handle is only closed in `Drop`.
unsafe impl Send for Map {}
unsafe impl Sync for Map {}

fn wide(name: &str) -> Vec<u16> {
    name.encode_utf16().chain(std::iter::once(0)).collect()
}

impl Map {
    pub fn create(name: &str, len: u64) -> io::Result<Self> {
        let wname = wide(name);
        // SAFETY: `wname` is NUL-terminated and outlives the call.
        let handle = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                ptr::null(),
                PAGE_READWRITE,
                (len >> 32) as u32,
                len as u32,
                wname.as_ptr(),
            )
        };
        if handle.is_null() {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: reading the calling thread's last error right after the call above.
        if unsafe { GetLastError() } == ERROR_ALREADY_EXISTS {
            // SAFETY: `handle` was just returned and is not used again.
            unsafe { CloseHandle(handle) };
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!("segment {name} already exists"),
            ));
        }
        Self::view(handle, len as usize)
    }

    pub fn open(name: &str, len: u64) -> io::Result<Self> {
        let wname = wide(name);
        // SAFETY: `wname` is NUL-terminated and outlives the call.
        let handle = unsafe { OpenFileMappingW(FILE_MAP_ALL_ACCESS, 0, wname.as_ptr()) };
        if handle.is_null() {
            return Err(io::Error::last_os_error());
        }
        Self::view(handle, len as usize)
    }

    fn view(handle: HANDLE, len: usize) -> io::Result<Self> {
        // SAFETY: `handle` is a live file-mapping handle; `len` bytes at most are requested.
        let view = unsafe { MapViewOfFile(handle, FILE_MAP_ALL_ACCESS, 0, 0, len) };
        if view.Value.is_null() {
            let e = io::Error::last_os_error();
            // SAFETY: closing the handle we own.
            unsafe { CloseHandle(handle) };
            return Err(e);
        }
        Ok(Self {
            handle,
            view: view.Value.cast(),
            len,
        })
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `view` maps `len` bytes for as long as `self` lives.
        unsafe { std::slice::from_raw_parts(self.view, self.len) }
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: as above, with exclusive access through `&mut self`.
        unsafe { std::slice::from_raw_parts_mut(self.view, self.len) }
    }
}

impl Drop for Map {
    fn drop(&mut self) {
        // SAFETY: the view and handle belong to this value and are released exactly once.
        unsafe {
            UnmapViewOfFile(
                windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: self.view.cast(),
                },
            );
            CloseHandle(self.handle);
        }
    }
}

/// Nothing to remove: the mapping disappears with its last handle (the caller drops the `Map`).
pub fn unlink(_name: &str) -> io::Result<()> {
    Ok(())
}

/// Mappings cannot be listed, and a dead process's handles are closed by the OS.
pub(crate) fn sweep(_matches: impl Fn(&str) -> bool) -> usize {
    0
}

pub(crate) fn sweep_dead_hosts() -> usize {
    0
}
