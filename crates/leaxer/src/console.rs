//! Windows: one GUI-subsystem binary that attaches to the parent console for subcommands, so
//! double-clicking never flashes a console and a prompt still gets output. Elsewhere a no-op.

#[cfg(not(windows))]
pub fn attach() {}

#[cfg(windows)]
pub fn attach() {
    use std::{ffi::c_void, fs::OpenOptions, os::windows::io::IntoRawHandle};

    unsafe extern "system" {
        fn AttachConsole(process_id: u32) -> i32;
        fn GetStdHandle(which: u32) -> *mut c_void;
        fn SetStdHandle(which: u32, handle: *mut c_void) -> i32;
    }
    const ATTACH_PARENT_PROCESS: u32 = u32::MAX;
    const STD_INPUT: u32 = -10i32 as u32;
    const STD_OUTPUT: u32 = -11i32 as u32;
    const STD_ERROR: u32 = -12i32 as u32;

    // SAFETY: plain kernel32 calls with valid arguments; the handles come from files we open here
    // and are handed to the process on purpose (never closed).
    unsafe {
        if AttachConsole(ATTACH_PARENT_PROCESS) == 0 {
            return; // no parent console (double-click, or redirected): keep the inherited handles
        }
        for (which, name, write) in [(STD_INPUT, "CONIN$", false), (STD_OUTPUT, "CONOUT$", true), (STD_ERROR, "CONOUT$", true)] {
            let current = GetStdHandle(which);
            if !current.is_null() && current as isize != -1 {
                continue; // redirected to a file or pipe by the shell
            }
            if let Ok(file) = OpenOptions::new().read(!write).write(write).open(name) {
                SetStdHandle(which, file.into_raw_handle());
            }
        }
    }
}
