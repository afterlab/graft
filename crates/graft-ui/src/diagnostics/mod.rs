//! Help > Copy System Info and Help > Copy Error Report (lane UIQ): plain text for a bug report. Both are copied to
//! the clipboard; nothing is sent anywhere. Home folders and the user name are replaced with `~`, so the text names
//! no personal path.
//!
//! - System info: Graft version, OS, CPU, memory, GPU and driver, and the engine's state.
//! - Error report: the system info, the warnings and errors of the log, and its last lines.
//!
//! Mounts: `install` runs once at start-up (the actions) and `menu_items` adds rows to the menu named by the
//! section (`crate::mounts`).

use gpui_kit::*;
use std::{fmt::Write as _, time::UNIX_EPOCH};

use crate::bridge::{EngineBridge, Severity};
use crate::mounts::Section;

actions!(graft, [CopySystemInfo, CopyErrorReport]);

/// The log lines an error report carries, and how many of the latest it adds whatever their severity.
const REPORT_PROBLEMS: usize = 60;
const REPORT_TAIL: usize = 40;

/// The bridge made last: the actions read its log and memory.
struct LastBridge(WeakEntity<EngineBridge>);

impl Global for LastBridge {}

pub(crate) fn install(cx: &mut App) {
    cx.observe_new(|_: &mut EngineBridge, _, cx: &mut Context<EngineBridge>| {
        let me = cx.weak_entity();
        cx.defer(move |cx| cx.set_global(LastBridge(me)));
    })
    .detach();
    // The main window handles both itself and says so on screen (`Shell::copy_diagnostics`).
    cx.on_action(|_: &CopySystemInfo, cx| {
        copy(false, cx);
    });
    cx.on_action(|_: &CopyErrorReport, cx| {
        copy(true, cx);
    });
}

pub(crate) fn menu_items(section: Section) -> Vec<MenuItem> {
    match section {
        Section::Help => vec![
            MenuItem::action("Copy System Info", CopySystemInfo),
            MenuItem::action("Copy Error Report", CopyErrorReport),
        ],
        _ => Vec::new(),
    }
}

/// Copies it and gives the words that say so.
pub(crate) fn copy(report: bool, cx: &mut App) -> &'static str {
    let bridge = cx.try_global::<LastBridge>().and_then(|b| b.0.upgrade());
    let text = redact(&if report {
        error_report(bridge.as_ref(), cx)
    } else {
        system_info(bridge.as_ref(), cx)
    });
    cx.write_to_clipboard(ClipboardItem::new_string(text));
    let said = if report {
        "Error report copied. Paste it into a bug report."
    } else {
        "System info copied. Paste it where it is needed."
    };
    if let Some(bridge) = bridge {
        bridge.update(cx, |b, cx| b.note(Severity::Info, "diagnostics", said, cx));
    }
    said
}

fn gib(bytes: u64) -> String {
    format!("{:.1} GiB", bytes as f64 / (1u64 << 30) as f64)
}

/// The machine and the app, one fact per line.
fn system_info(bridge: Option<&Entity<EngineBridge>>, cx: &App) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "Graft {} ({} {})",
        env!("CARGO_PKG_VERSION"),
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    if let Some(os) = os_name() {
        let _ = writeln!(out, "OS: {os}");
    }
    let cores = std::thread::available_parallelism().map_or(0, |n| n.get());
    let _ = writeln!(
        out,
        "CPU: {} ({cores} threads)",
        cpu_name().unwrap_or_else(|| "unknown".into())
    );
    let memory = bridge.and_then(|b| b.read(cx).memory().cloned());
    if let Some(ram) = memory.as_ref().and_then(|m| m.ram) {
        let _ = writeln!(
            out,
            "RAM: {} total, {} in use",
            gib(ram.total),
            gib(ram.used)
        );
    }
    match gpu() {
        Some(gpu) => {
            let _ = writeln!(out, "GPU: {gpu}");
        }
        None => {
            let _ = writeln!(out, "GPU: none found (no NVIDIA driver)");
        }
    }
    if let Some(vram) = memory.as_ref().and_then(|m| m.vram) {
        let _ = writeln!(
            out,
            "VRAM: {} total, {} in use",
            gib(vram.total),
            gib(vram.used)
        );
    }
    if let Some(bridge) = bridge {
        let bridge = bridge.read(cx);
        let _ = writeln!(
            out,
            "Engine: {}",
            if bridge.is_connected() {
                "connected"
            } else {
                "not connected"
            }
        );
        if let Some(missing) = bridge.missing_packs() {
            let _ = writeln!(out, "Missing node packs: {missing}");
        }
    }
    out
}

fn error_report(bridge: Option<&Entity<EngineBridge>>, cx: &App) -> String {
    let mut out = String::from("# Graft error report\n\n## System\n");
    out.push_str(&system_info(bridge, cx));
    let Some(bridge) = bridge else { return out };
    let bridge = bridge.read(cx);
    let line = |l: &crate::bridge::LogLine| {
        let secs = l.at.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
        let level = match l.severity {
            Severity::Error => "ERROR",
            Severity::Warn => "WARN",
            Severity::Info => "INFO",
            Severity::Debug => "DEBUG",
        };
        let (h, m, s) = (secs / 3600 % 24, secs / 60 % 60, secs % 60);
        format!(
            "{h:02}:{m:02}:{s:02} UTC {level} [{}] {}\n",
            bridge.source_name(&l.source),
            l.message
        )
    };
    let mut problems: Vec<_> = bridge
        .log()
        .rev()
        .filter(|l| matches!(l.severity, Severity::Warn | Severity::Error))
        .take(REPORT_PROBLEMS)
        .collect();
    problems.reverse();
    out.push_str("\n## Warnings and errors\n");
    if problems.is_empty() {
        out.push_str("none in the log\n");
    }
    out.extend(problems.into_iter().map(line));
    let mut tail: Vec<_> = bridge.log().rev().take(REPORT_TAIL).collect();
    tail.reverse();
    out.push_str("\n## Latest log lines\n");
    out.extend(tail.into_iter().map(line));
    out
}

/// Home folders and the user name become `~`.
fn redact(text: &str) -> String {
    let mut out = text.to_owned();
    let home = directories::BaseDirs::new().map(|d| d.home_dir().display().to_string());
    if let Some(home) = home.filter(|h| h.len() > 1) {
        out = out
            .replace(&home, "~")
            .replace(&home.replace('\\', "/"), "~");
    }
    out
}

fn os_name() -> Option<String> {
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/etc/os-release").ok()?;
        text.lines()
            .find_map(|l| l.strip_prefix("PRETTY_NAME="))
            .map(|v| v.trim_matches('"').to_owned())
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

fn cpu_name() -> Option<String> {
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/cpuinfo").ok()?;
        text.lines()
            .find_map(|l| l.strip_prefix("model name"))
            .and_then(|l| l.split_once(':'))
            .map(|(_, v)| v.trim().to_owned())
    }
    #[cfg(not(target_os = "linux"))]
    {
        std::env::var("PROCESSOR_IDENTIFIER").ok()
    }
}

/// The first GPU's name and the driver version, from NVML (loaded at run time).
fn gpu() -> Option<String> {
    let nvml = nvml_wrapper::Nvml::init().ok()?;
    let name = nvml.device_by_index(0).ok()?.name().ok()?;
    let driver = nvml.sys_driver_version().unwrap_or_default();
    Some(format!("{name}, driver {driver}"))
}
