//! Starting helper programs (uv, git, nvidia-smi, Python) the same way from every crate.

use std::process::Command;

/// `CREATE_NO_WINDOW`: the child gets no console window of its own.
#[cfg(windows)]
pub const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Starts `cmd` without a console window on Windows; elsewhere it changes nothing.
///
/// Why: `graft.exe` is a windowed (GUI-subsystem) program, so it has no console to share. Windows
/// gives every console program it starts (uv, git, nvidia-smi, python) a new console window of its
/// own, which flashes up over the app on every call. A tokio command passes `as_std_mut()`.
pub fn hide_console(cmd: &mut Command) -> &mut Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}
