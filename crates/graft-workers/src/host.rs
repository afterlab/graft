//! What this machine has, asked the same way by the setup (which PyTorch build) and the status bar
//! (VRAM, RAM): the NVIDIA driver through `nvidia-smi`, and the host's memory.
//!
//! Why `nvidia-smi` is looked up and not just started by name: on Windows it lives in
//! `%SystemRoot%\System32` (DCH drivers) or `%ProgramFiles%\NVIDIA Corporation\NVSMI` (older ones),
//! and neither is reliably on the PATH a program started from the Start menu or the installer gets.
//! Started by bare name it then "is not there", and a machine with a GPU silently got the CPU build of
//! PyTorch. It also runs without a console window (the app is a windowed program) and with a time
//! limit, so a hung driver never stalls the setup or the status bar.

use std::{
    io::Read,
    path::PathBuf,
    process::{Command, Stdio},
    sync::Mutex,
    time::{Duration, Instant},
};

/// How long `nvidia-smi` may take; the first call after boot can take a few seconds.
const SMI_TIMEOUT: Duration = Duration::from_secs(15);
/// The driver answer is kept this long (the setup asks once per environment).
const DRIVER_TTL: Duration = Duration::from_secs(30);

/// The NVIDIA driver, or why none was found (shown in the setup's Details).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Driver {
    Found { major: u32, version: String },
    Missing(String),
}

/// The places `nvidia-smi` is looked for, in order: PATH, then where NVIDIA's installers put it.
pub fn smi_candidates() -> Vec<PathBuf> {
    let name = crate::platform::exe_name("nvidia-smi");
    let mut out: Vec<PathBuf> = std::env::var_os("PATH")
        .map(|p| std::env::split_paths(&p).map(|d| d.join(&name)).collect())
        .unwrap_or_default();
    #[cfg(windows)]
    {
        let root = std::env::var_os("SystemRoot")
            .or_else(|| std::env::var_os("windir"))
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(r"C:\Windows"));
        out.push(root.join("System32").join(&name));
        for var in ["ProgramW6432", "ProgramFiles"] {
            if let Some(dir) = std::env::var_os(var) {
                out.push(
                    PathBuf::from(dir)
                        .join("NVIDIA Corporation")
                        .join("NVSMI")
                        .join(&name),
                );
            }
        }
        out.push(PathBuf::from(r"C:\Program Files\NVIDIA Corporation\NVSMI").join(&name));
    }
    #[cfg(unix)]
    out.extend(["/usr/bin", "/usr/local/bin", "/opt/bin"].map(|d| PathBuf::from(d).join(&name)));
    let mut seen = std::collections::HashSet::new();
    out.retain(|p| seen.insert(p.to_string_lossy().to_ascii_lowercase()));
    out
}

fn not_found() -> String {
    if cfg!(windows) {
        "nvidia-smi was not found (looked on PATH, in %SystemRoot%\\System32 and in Program Files\\NVIDIA Corporation\\NVSMI): no NVIDIA driver seems to be installed".into()
    } else {
        "nvidia-smi was not found on PATH or in /usr/bin: no NVIDIA driver seems to be installed"
            .into()
    }
}

/// Runs `nvidia-smi <args>` (found by [`smi_candidates`]) with no console window and a time limit, and
/// returns its output, or a sentence saying why it gave none.
pub fn run_smi(args: &[&str]) -> Result<String, String> {
    let exe = smi_candidates()
        .into_iter()
        .find(|p| p.is_file())
        .ok_or_else(not_found)?;
    let mut cmd = Command::new(&exe);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    graft_types::process::hide_console(&mut cmd);
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("{} could not start: {e}", exe.display()))?;
    // Both pipes are read on their own threads, so the wait below can give up after the time limit.
    let reader = |pipe: Option<Box<dyn Read + Send>>| {
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            if let Some(mut p) = pipe {
                let _ = p.read_to_end(&mut buf);
            }
            buf
        })
    };
    let out = reader(
        child
            .stdout
            .take()
            .map(|p| Box::new(p) as Box<dyn Read + Send>),
    );
    let err = reader(
        child
            .stderr
            .take()
            .map(|p| Box::new(p) as Box<dyn Read + Send>),
    );
    let started = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if started.elapsed() < SMI_TIMEOUT => {
                std::thread::sleep(Duration::from_millis(25))
            }
            Ok(None) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!(
                    "nvidia-smi did not answer within {} s (the driver may be hung or still starting)",
                    SMI_TIMEOUT.as_secs()
                ));
            }
            Err(e) => return Err(format!("waiting for nvidia-smi: {e}")),
        }
    };
    let text = |h: std::thread::JoinHandle<Vec<u8>>| {
        String::from_utf8_lossy(&h.join().unwrap_or_default()).into_owned()
    };
    let (out, err) = (text(out), text(err));
    if !status.success() {
        let why = out
            .lines()
            .chain(err.lines())
            .map(str::trim)
            .find(|l| !l.is_empty())
            .unwrap_or("no message");
        return Err(format!("nvidia-smi failed ({status}): {why}"));
    }
    Ok(out)
}

/// The driver version in `nvidia-smi --query-gpu=driver_version` output (`581.57` → 581).
pub fn parse_driver(text: &str) -> Option<(u32, String)> {
    let version = text
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())?
        .to_owned();
    let major = version.split('.').next()?.trim().parse().ok()?;
    Some((major, version))
}

/// The NVIDIA driver of this machine (asked at most every 30 s).
pub fn driver() -> Driver {
    static CACHE: Mutex<Option<(Instant, Driver)>> = Mutex::new(None);
    if let Some((at, d)) = crate::lock(&CACHE).clone()
        && at.elapsed() < DRIVER_TTL
    {
        return d;
    }
    let d = match run_smi(&["--query-gpu=driver_version", "--format=csv,noheader"]) {
        Ok(text) => match parse_driver(&text) {
            Some((major, version)) => Driver::Found { major, version },
            None => Driver::Missing(format!(
                "nvidia-smi gave no driver version (it printed {:?})",
                text.trim()
            )),
        },
        Err(why) => Driver::Missing(why),
    };
    if let Driver::Missing(why) = &d {
        tracing::info!(target: "graft::host", "no NVIDIA driver: {why}");
    }
    *crate::lock(&CACHE) = Some((Instant::now(), d.clone()));
    d
}

/// [`driver`] off the async runtime's threads.
pub async fn driver_async() -> Driver {
    tokio::task::spawn_blocking(driver)
        .await
        .unwrap_or_else(|e| Driver::Missing(format!("the driver check stopped: {e}")))
}

/// Used and total bytes of the first line of `--query-gpu=memory.used,memory.total --format=csv,noheader,nounits`.
pub fn parse_vram(text: &str) -> Option<(u64, u64)> {
    let mut it = text
        .lines()
        .next()?
        .split(',')
        .map(|x| x.trim().parse::<u64>().ok());
    let (used, total) = (it.next()??, it.next()??);
    Some((used << 20, total << 20))
}

/// Used and total VRAM of GPU `index` (the first one when `None`), from the same `nvidia-smi` the
/// setup uses; `None` without an NVIDIA driver.
pub fn vram(index: Option<&str>) -> Option<(u64, u64)> {
    let mut args = vec![
        "--query-gpu=memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ];
    if let Some(i) = index {
        args.extend(["-i", i]);
    }
    parse_vram(&run_smi(&args).ok()?)
}

/// Used and total bytes of the host's RAM.
pub fn ram() -> Option<(u64, u64)> {
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        let field = |name: &str| -> Option<u64> {
            let line = text.lines().find(|l| l.starts_with(name))?;
            line.split_whitespace()
                .nth(1)?
                .parse::<u64>()
                .ok()
                .map(|kb| kb * 1024)
        };
        let (total, avail) = (field("MemTotal:")?, field("MemAvailable:")?);
        Some((total.saturating_sub(avail), total))
    }
    // Windows has no /proc/meminfo: without this the status bar showed no RAM until a worker reported.
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        // SAFETY: a zeroed MEMORYSTATUSEX with dwLength set is what the call expects.
        let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 {
            return None;
        }
        Some((
            m.ullTotalPhys.saturating_sub(m.ullAvailPhys),
            m.ullTotalPhys,
        ))
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_driver_and_memory_lines() {
        assert_eq!(parse_driver("581.57\n"), Some((581, "581.57".into())));
        assert_eq!(
            parse_driver("\n  560.35.03\n560.35.03\n"),
            Some((560, "560.35.03".into()))
        );
        assert_eq!(parse_driver("No devices were found"), None);
        assert_eq!(parse_vram("1024, 24576\n"), Some((1024 << 20, 24576 << 20)));
        assert_eq!(parse_vram("[N/A], [N/A]"), None);
    }

    #[test]
    fn candidates_include_the_windows_install_folders() {
        let c = smi_candidates();
        assert!(!c.is_empty());
        if cfg!(windows) {
            let all: Vec<String> = c
                .iter()
                .map(|p| p.to_string_lossy().to_ascii_lowercase())
                .collect();
            assert!(
                all.iter().any(|p| p.ends_with(r"system32\nvidia-smi.exe")),
                "{all:?}"
            );
            assert!(
                all.iter().any(|p| p.ends_with(r"nvsmi\nvidia-smi.exe")),
                "{all:?}"
            );
        }
    }

    #[test]
    fn a_missing_driver_gives_a_reason() {
        // CI machines have no NVIDIA driver; a machine with one reports its version.
        match driver() {
            Driver::Missing(why) => assert!(!why.is_empty()),
            Driver::Found { major, .. } => assert!(major > 0),
        }
    }

    #[test]
    fn host_ram_is_known() {
        let (used, total) = ram().expect("RAM");
        assert!(total > 0 && used <= total);
    }
}
