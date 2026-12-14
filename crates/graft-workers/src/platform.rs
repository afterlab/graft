//! Everything that differs between operating systems: process setup (orphan prevention, no console
//! window, no Ctrl+C propagation), venv layout, executable names and exit descriptions. Windows
//! behaviour is written to the documented API and verified only on Windows (PLAN §5, H6).

use std::{
    io,
    path::{Path, PathBuf},
    process::{Child, Command, ExitStatus},
};

/// A host path as a worker opens it (model files and folders, input files): on Windows an absolute
/// path of 248 characters or more gets the verbatim `\\?\` prefix (`\\?\UNC\` for a share), so the
/// 260-character limit cannot cut a deep model folder; elsewhere the path is unchanged.
pub fn worker_path(path: &Path) -> String {
    let s = path.to_string_lossy().into_owned();
    if cfg!(windows) { long_path(&s) } else { s }
}

/// The Windows long-path form of an absolute path (see [`worker_path`]).
pub fn long_path(s: &str) -> String {
    if s.len() < 248 || s.starts_with(r"\\?\") {
        return s.to_owned();
    }
    let s2 = s.replace('/', "\\");
    if let Some(share) = s2.strip_prefix(r"\\") {
        return format!(r"\\?\UNC\{share}");
    }
    if s2.as_bytes().get(1) == Some(&b':') {
        return format!(r"\\?\{s2}");
    }
    s.to_owned()
}

/// `<env>/.venv/bin/python`, `<env>\.venv\Scripts\python.exe` on Windows.
pub(crate) fn venv_python(env_dir: &Path) -> PathBuf {
    if cfg!(windows) {
        env_dir.join(".venv").join("Scripts").join("python.exe")
    } else {
        env_dir.join(".venv").join("bin").join("python")
    }
}

pub(crate) fn exe_name(base: &str) -> String {
    if cfg!(windows) {
        format!("{base}.exe")
    } else {
        base.to_string()
    }
}

/// Exit code (negative signal number on Unix, like Python) and a readable description.
pub(crate) fn describe_exit(status: ExitStatus) -> (Option<i32>, String) {
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(sig) = status.signal() {
            return (Some(-sig), format!("signal {sig} ({})", signal_name(sig)));
        }
    }
    match status.code() {
        Some(code) => (Some(code), format!("exit code {code}")),
        None => (None, "unknown exit status".into()),
    }
}

#[cfg(unix)]
fn signal_name(sig: i32) -> &'static str {
    match sig {
        libc::SIGKILL => "SIGKILL",
        libc::SIGSEGV => "SIGSEGV",
        libc::SIGABRT => "SIGABRT",
        libc::SIGTERM => "SIGTERM",
        libc::SIGINT => "SIGINT",
        libc::SIGBUS => "SIGBUS",
        libc::SIGILL => "SIGILL",
        libc::SIGFPE => "SIGFPE",
        libc::SIGHUP => "SIGHUP",
        _ => "signal",
    }
}

/// Process setup before spawn. Unix: own process group (a Ctrl+C in the host's terminal does not
/// reach the worker); Linux: `PR_SET_PDEATHSIG = SIGKILL` so the worker dies with the host. The
/// death signal follows the *thread* that forked, which is why workers are spawned from one
/// long-lived thread (`pool::process`). Windows: no console window, own process group.
pub(crate) fn prepare(cmd: &mut Command) {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::process::CommandExt;
        let host = std::process::id() as libc::pid_t;
        // SAFETY: the closure runs in the forked child before exec and calls only async-signal-safe
        // functions (prctl, getppid, _exit); it captures a plain integer.
        unsafe {
            cmd.pre_exec(move || {
                if libc::prctl(
                    libc::PR_SET_PDEATHSIG,
                    libc::SIGKILL as libc::c_ulong,
                    0,
                    0,
                    0,
                ) != 0
                {
                    return Err(io::Error::last_os_error());
                }
                // The host died between fork and prctl: never outlive it.
                if libc::getppid() != host {
                    libc::_exit(1);
                }
                Ok(())
            });
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW);
    }
}

/// After spawn. Windows: put the worker into the host's kill-on-close Job Object, so closing the
/// host (even by crash) ends every worker. Elsewhere nothing is needed.
pub(crate) fn adopt(child: &Child) -> io::Result<()> {
    #[cfg(windows)]
    {
        windows_job::assign(child)
    }
    #[cfg(not(windows))]
    {
        let _ = child;
        Ok(())
    }
}

/// [`adopt`] for a tokio child (uv). Windows: uv and whatever it starts (a build backend, Python
/// compiling bytecode) join the host's kill-on-close job, so they end with the host instead of running
/// on, holding files in the environment, after Graft has closed or crashed.
pub(crate) fn adopt_tokio(child: &tokio::process::Child) -> io::Result<()> {
    #[cfg(windows)]
    {
        match child.raw_handle() {
            Some(handle) => windows_job::assign_handle(handle),
            None => Ok(()),
        }
    }
    #[cfg(not(windows))]
    {
        let _ = child;
        Ok(())
    }
}

#[cfg(windows)]
mod windows_job {
    use std::{ffi::c_void, io, os::windows::io::AsRawHandle, process::Child, sync::OnceLock};
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
        SetInformationJobObject,
    };

    /// One job per host process, created on first use and never closed: the OS closes the handle
    /// when the host exits, which kills every process in the job.
    static JOB: OnceLock<Result<usize, String>> = OnceLock::new();

    fn job() -> io::Result<usize> {
        let job = JOB.get_or_init(|| {
            // SAFETY: plain Win32 calls with valid pointers to a zeroed, correctly sized struct.
            unsafe {
                let handle = CreateJobObjectW(std::ptr::null(), std::ptr::null());
                if handle.is_null() {
                    return Err(io::Error::last_os_error().to_string());
                }
                let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
                info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                let ok = SetInformationJobObject(
                    handle,
                    JobObjectExtendedLimitInformation,
                    &info as *const _ as *const c_void,
                    std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                );
                if ok == 0 {
                    return Err(io::Error::last_os_error().to_string());
                }
                Ok(handle as usize)
            }
        });
        job.clone().map_err(io::Error::other)
    }

    pub(super) fn assign(child: &Child) -> io::Result<()> {
        assign_handle(child.as_raw_handle())
    }

    pub(super) fn assign_handle(process: std::os::windows::io::RawHandle) -> io::Result<()> {
        let job = job()?;
        // SAFETY: `job` is a live job handle owned by this process; `process` is a live process handle
        // the caller borrows for the duration of the call.
        let ok = unsafe { AssignProcessToJobObject(job as *mut c_void, process as *mut c_void) };
        if ok == 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(())
        }
    }
}
