//! What this machine has, asked the same way by the setup (which PyTorch build) and the status bar
//! (VRAM, RAM): the NVIDIA driver through `nvidia-smi`, and the host's memory.
//!
//! Why `nvidia-smi` is looked up and not just started by name: on Windows it lives in
//! `%SystemRoot%\System32` (DCH drivers) or `%ProgramFiles%\NVIDIA Corporation\NVSMI` (older drivers).
//! A bare-name start finds the System32 copy (Rust searches the system folder before PATH) but never the
//! NVSMI one, so a machine with an older driver silently got the CPU build of PyTorch, and nothing said
//! why. Looking it up in each place lets the setup's Details name where it looked. It also runs without
//! a console window (the app is a windowed program) and with a time limit, so a hung driver never
//! stalls the setup or the status bar.

use std::{
    ffi::OsString,
    io::Read,
    path::{Path, PathBuf},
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
    candidates_in(&|name| std::env::var_os(name))
}

/// [`smi_candidates`] with the environment variables (PATH, SystemRoot, ProgramFiles) read through
/// `var`: the tests point them at folders of their own.
fn candidates_in(var: &dyn Fn(&str) -> Option<OsString>) -> Vec<PathBuf> {
    let name = crate::platform::exe_name("nvidia-smi");
    let mut out: Vec<PathBuf> = var("PATH")
        .map(|p| std::env::split_paths(&p).map(|d| d.join(&name)).collect())
        .unwrap_or_default();
    #[cfg(windows)]
    {
        let root = var("SystemRoot")
            .or_else(|| var("windir"))
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(r"C:\Windows"));
        out.push(root.join("System32").join(&name));
        for var_name in ["ProgramW6432", "ProgramFiles"] {
            if let Some(dir) = var(var_name) {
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
    run_from(&smi_candidates(), args, SMI_TIMEOUT)
}

/// The first of `candidates` that exists.
fn find_smi(candidates: &[PathBuf]) -> Option<&Path> {
    candidates
        .iter()
        .map(PathBuf::as_path)
        .find(|p| p.is_file())
}

fn run_from(candidates: &[PathBuf], args: &[&str], timeout: Duration) -> Result<String, String> {
    run_at(find_smi(candidates).ok_or_else(not_found)?, args, timeout)
}

/// Runs the program `exe` with `args`, killed after `timeout`.
fn run_at(exe: &Path, args: &[&str], timeout: Duration) -> Result<String, String> {
    let mut cmd = Command::new(exe);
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
            Ok(None) if started.elapsed() < timeout => {
                std::thread::sleep(Duration::from_millis(25))
            }
            Ok(None) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!(
                    "nvidia-smi did not answer within {} s (the driver may be hung or still starting)",
                    timeout.as_secs()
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
    let d = driver_from(&smi_candidates(), SMI_TIMEOUT);
    if let Driver::Missing(why) = &d {
        tracing::info!(target: "graft::host", "no NVIDIA driver: {why}");
    }
    *crate::lock(&CACHE) = Some((Instant::now(), d.clone()));
    d
}

/// The driver as the `nvidia-smi` first found among `candidates` reports it.
fn driver_from(candidates: &[PathBuf], timeout: Duration) -> Driver {
    let args = ["--query-gpu=driver_version", "--format=csv,noheader"];
    match run_from(candidates, &args, timeout) {
        Ok(text) => match parse_driver(&text) {
            Some((major, version)) => Driver::Found { major, version },
            None => Driver::Missing(format!(
                "nvidia-smi gave no driver version (it printed {:?})",
                text.trim()
            )),
        },
        Err(why) => Driver::Missing(why),
    }
}

/// [`driver`] off the async runtime's threads.
pub async fn driver_async() -> Driver {
    tokio::task::spawn_blocking(driver)
        .await
        .unwrap_or_else(|e| Driver::Missing(format!("the driver check stopped: {e}")))
}

/// The lowest CUDA compute capability (`6.1`, `7.5`, `8.9`) among the NVIDIA GPUs in the `nvidia-smi`
/// `--query-gpu=compute_cap` output; the PyTorch build has to run on every one of them.
pub fn parse_compute_cap(text: &str) -> Option<(u32, u32)> {
    text.lines()
        .filter_map(|l| {
            let (major, minor) = l.trim().split_once('.')?;
            Some((major.trim().parse().ok()?, minor.trim().parse().ok()?))
        })
        .min()
}

/// The name of the card with the lowest compute capability in `--query-gpu=name,compute_cap` output, as people say it
/// (`GTX 1080`), and that capability.
pub fn parse_oldest_card(text: &str) -> Option<(String, (u32, u32))> {
    let cards = text.lines().filter_map(|l| {
        let (name, cap) = l.rsplit_once(',')?;
        let name = name.trim();
        let name = name.strip_prefix("NVIDIA ").unwrap_or(name);
        let name = name.strip_prefix("GeForce ").unwrap_or(name);
        Some((name.to_owned(), parse_compute_cap(cap)?))
    });
    cards.min_by_key(|(_, cap)| *cap)
}

/// The card that decides which PyTorch build runs here, or `None` when `nvidia-smi` cannot say
/// (no driver, or a driver older than 510 that has no `compute_cap` field).
pub fn oldest_card() -> Option<(String, (u32, u32))> {
    let args = ["--query-gpu=name,compute_cap", "--format=csv,noheader"];
    parse_oldest_card(&run_from(&smi_candidates(), &args, SMI_TIMEOUT).ok()?)
}

/// [`oldest_card`] off the async runtime's threads.
pub async fn oldest_card_async() -> Option<(String, (u32, u32))> {
    tokio::task::spawn_blocking(oldest_card)
        .await
        .ok()
        .flatten()
}

/// The first NVIDIA Windows driver with the "CUDA - Sysmem Fallback Policy" (536.40).
const SYSMEM_FALLBACK_DRIVER: (u32, u32) = (536, 40);

/// Windows only: from driver 536.40 the NVIDIA driver, by default, lets a CUDA program that runs out
/// of video memory spill into system RAM instead of failing. Generation then keeps running but slows
/// down by an order of magnitude, with no error. The setting lives in the driver's profile, which
/// `nvidia-smi` cannot read, so the warning is shown for every such driver. `None` elsewhere and for
/// older drivers.
pub fn sysmem_fallback_warning(driver_version: &str, windows: bool) -> Option<String> {
    let mut parts = driver_version.trim().split('.');
    let major: u32 = parts.next()?.parse().ok()?;
    let minor: u32 = parts.next()?.parse().ok()?;
    (windows && (major, minor) >= SYSMEM_FALLBACK_DRIVER).then(|| {
        "The NVIDIA driver may use system memory when video memory runs out, which makes generation \
         many times slower instead of failing. To get an error (and Graft's memory modes) instead, \
         open the NVIDIA Control Panel, Manage 3D settings, Global Settings, and set \"CUDA - Sysmem \
         Fallback Policy\" to \"Prefer No Sysmem Fallback\"."
            .into()
    })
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
    vram_from(&smi_candidates(), index, SMI_TIMEOUT)
}

fn vram_from(candidates: &[PathBuf], index: Option<&str>, timeout: Duration) -> Option<(u64, u64)> {
    let mut args = vec![
        "--query-gpu=memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ];
    if let Some(i) = index {
        args.extend(["-i", i]);
    }
    parse_vram(&run_from(candidates, &args, timeout).ok()?)
}

/// A card as it is now.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CardNow {
    pub name: Option<String>,
    /// Bytes.
    pub used: u64,
    pub total: u64,
    /// Percent.
    pub busy: Option<u8>,
    pub celsius: Option<i16>,
}

/// The name is last, since it may hold a comma.
const CARD_NOW: &str = "--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu,name";

/// The first line of [`CARD_NOW`] with `--format=csv,noheader,nounits`. What the driver does not tell (`[N/A]`) is
/// missing; without its memory there is no card to speak of.
pub fn parse_card_now(text: &str) -> Option<CardNow> {
    let mut it = text.lines().next()?.splitn(5, ',').map(str::trim);
    let mib = |v: &str| v.parse::<u64>().ok().map(|n| n << 20);
    let (used, total) = (mib(it.next()?)?, mib(it.next()?)?);
    let busy = it.next().and_then(|v| v.parse().ok());
    let celsius = it.next().and_then(|v| v.parse().ok());
    let name = it.next().filter(|n| !n.is_empty() && !n.starts_with('['));
    (total > 0).then(|| CardNow {
        name: name.map(str::to_owned),
        used,
        total,
        busy,
        celsius,
    })
}

/// The card a worker computes on (the first that `CUDA_VISIBLE_DEVICES` names), asked now; `None` without an NVIDIA
/// driver or when no card is to be seen. Starts `nvidia-smi`: not for the window's own thread.
pub fn card_now() -> Option<CardNow> {
    let visible = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    card_now_from(&smi_candidates(), visible.as_deref(), SMI_TIMEOUT)
}

fn card_now_from(
    candidates: &[PathBuf],
    visible: Option<&str>,
    timeout: Duration,
) -> Option<CardNow> {
    let mut args = vec![CARD_NOW, "--format=csv,noheader,nounits"];
    if let Some(list) = visible {
        let first = list.split(',').next().unwrap_or_default().trim();
        if first.is_empty() {
            return None;
        }
        args.extend(["-i", first]);
    }
    parse_card_now(&run_from(candidates, &args, timeout).ok()?)
}

/// One NVIDIA card of this machine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Card {
    /// `NVIDIA GeForce RTX 4090`.
    pub name: String,
    /// Bytes of memory it has, used or not.
    pub total: u64,
}

/// The cards in `nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader,nounits` output. `visible` is
/// `CUDA_VISIBLE_DEVICES`: empty hides them all, a list of numbers names those that count, **in the order the list
/// gives them**: the first one is the device a worker's `cuda` means. Without a list the order of `nvidia-smi`.
pub fn parse_cards(text: &str, visible: Option<&str>) -> Vec<Card> {
    let only: Option<Vec<&str>> = visible.map(|v| v.split(',').map(str::trim).collect());
    let numbers = |v: &&Vec<&str>| v.iter().all(|s| s.bytes().all(|b| b.is_ascii_digit()));
    let only = only.as_ref().filter(numbers);
    let all: Vec<(&str, Card)> = text
        .lines()
        .filter_map(|line| {
            let (index, rest) = line.split_once(',')?;
            // The name may hold a comma, the memory does not.
            let (name, total) = rest.rsplit_once(',')?;
            let card = Card {
                name: name.trim().to_owned(),
                total: total.trim().parse::<u64>().ok()? << 20,
            };
            Some((index.trim(), card))
        })
        .collect();
    match only {
        None => all.into_iter().map(|(_, card)| card).collect(),
        Some(list) => list
            .iter()
            .filter_map(|want| all.iter().find(|(index, _)| index == want))
            .map(|(_, card)| card.clone())
            .collect(),
    }
}

/// The card a worker computes on: the first of [`cards`] (its `cuda:0`). Everything that sizes a model for "this card"
/// uses this one, never the largest.
pub fn worker_card(cards: Vec<Card>) -> Option<Card> {
    cards.into_iter().next()
}

/// The NVIDIA cards Graft may use, the worker's own first; none without a driver. Starts `nvidia-smi`: not for the window's own thread.
pub fn cards() -> Vec<Card> {
    let args = [
        "--query-gpu=index,name,memory.total",
        "--format=csv,noheader,nounits",
    ];
    let visible = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    match run_from(&smi_candidates(), &args, SMI_TIMEOUT) {
        Ok(text) => parse_cards(&text, visible.as_deref()),
        Err(_) => Vec::new(),
    }
}

/// [`worker_card`] of [`cards`]. Starts `nvidia-smi`.
pub fn card_of_worker() -> Option<Card> {
    worker_card(cards())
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
    #[cfg(target_os = "macos")]
    {
        macos_ram()
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
    {
        None
    }
}

/// Free and inactive pages are what macOS can hand out without compressing or swapping.
#[cfg(target_os = "macos")]
fn macos_ram() -> Option<(u64, u64)> {
    let mut total = 0u64;
    let mut size = std::mem::size_of::<u64>();
    // SAFETY: `hw.memsize` is a 64-bit integer, and the buffer and its size say so.
    let ok = unsafe {
        libc::sysctlbyname(
            c"hw.memsize".as_ptr(),
            (&raw mut total).cast(),
            &raw mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if ok != 0 || total == 0 {
        return None;
    }
    // SAFETY: plain integers, for which zero is a value; the call fills at most `count` of them.
    let mut stats: libc::vm_statistics64 = unsafe { std::mem::zeroed() };
    let mut count = libc::HOST_VM_INFO64_COUNT;
    #[allow(deprecated)] // libc points to the mach2 crate; this is the only call
    let host = unsafe { libc::mach_host_self() };
    let ok = unsafe {
        libc::host_statistics64(
            host,
            libc::HOST_VM_INFO64,
            (&raw mut stats).cast(),
            &raw mut count,
        )
    };
    if ok != libc::KERN_SUCCESS {
        return None;
    }
    let page = u64::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).ok()?;
    let available = (u64::from(stats.free_count) + u64::from(stats.inactive_count)) * page;
    Some((total.saturating_sub(available), total))
}

/// Hands memory this process freed back to the system: glibc keeps freed blocks of up to 32 MB in its heap.
/// Windows and macOS return large blocks when they are freed.
pub fn give_back() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    // SAFETY: no arguments to get wrong; it only releases pages the allocator holds free.
    unsafe {
        libc::malloc_trim(0);
    }
}

#[cfg(test)]
#[path = "host_tests.rs"]
mod tests;
