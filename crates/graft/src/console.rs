//! Windows: one GUI-subsystem binary that attaches to the parent console for subcommands, so
//! double-clicking never flashes a console and a prompt still gets output. Elsewhere a no-op.

#[cfg(not(windows))]
pub fn attach() {}

/// The app failed before or outside its window: a window says it when there is a desktop and no terminal
/// that shows stderr (the app menu, a double-click).
#[cfg(not(windows))]
pub fn alert(message: &str) {
    use std::io::IsTerminal;
    let desktop = ["WAYLAND_DISPLAY", "DISPLAY"]
        .iter()
        .any(|v| std::env::var_os(v).is_some_and(|v| !v.is_empty()));
    if desktop && !std::io::stderr().is_terminal() {
        graft_ui::show_start_failure(message);
    }
}

/// The app failed before or outside its window: a message box, since a double-clicked app has no
/// console to print to.
#[cfg(windows)]
pub fn alert(message: &str) {
    unsafe extern "system" {
        fn MessageBoxW(
            window: *mut core::ffi::c_void,
            text: *const u16,
            caption: *const u16,
            kind: u32,
        ) -> i32;
    }
    const MB_OK_ICONERROR: u32 = 0x0000_0010;
    let wide = |s: &str| {
        s.encode_utf16()
            .chain(std::iter::once(0))
            .collect::<Vec<u16>>()
    };
    let (text, caption) = (wide(message), wide("Graft"));
    // SAFETY: both strings are NUL-terminated and outlive the call; no owner window.
    unsafe {
        MessageBoxW(
            std::ptr::null_mut(),
            text.as_ptr(),
            caption.as_ptr(),
            MB_OK_ICONERROR,
        )
    };
}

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
        for (which, name, write) in [
            (STD_INPUT, "CONIN$", false),
            (STD_OUTPUT, "CONOUT$", true),
            (STD_ERROR, "CONOUT$", true),
        ] {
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
