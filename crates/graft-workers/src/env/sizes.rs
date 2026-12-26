//! Download sizes, known before anything is fetched. uv lockfiles record each wheel's size: the
//! wheel uv would pick for this platform and Python is chosen and its size counted. Wheels the
//! PyTorch index lists without a size are measured with a HEAD request when allowed, else estimated.
//! Packages already installed in the environment are not counted.

use super::plan::{locked_pins, normalize};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
};
use toml::{Table, Value};

pub(crate) const MIB: u64 = 1 << 20;
/// A uv-managed CPython 3.13 archive (uv prints the exact size when it downloads it).
pub(crate) const PYTHON_ESTIMATE: u64 = 36 * MIB;
/// A wheel listed without a size and not measured: PyTorch itself, by wheel set and system.
fn estimate(name: &str, cuda: bool) -> u64 {
    match (name, cuda, cfg!(windows)) {
        ("torch", true, true) => 1900 * MIB,
        ("torch", true, false) => 560 * MIB,
        ("torch", false, _) => 200 * MIB,
        _ => 10 * MIB,
    }
}

/// One package as it would be downloaded here.
#[derive(Clone, Debug)]
pub(crate) struct Package {
    pub name: String,
    pub version: String,
    pub bytes: Option<u64>,
    pub url: Option<String>,
    /// From the PyTorch index (`download.pytorch.org`).
    pub torch_index: bool,
}

/// Packages of the PyTorch step: PyTorch, its CUDA libraries and compiler.
pub(crate) fn is_torch(name: &str) -> bool {
    matches!(name, "torch" | "torchvision" | "torchaudio" | "triton")
        || name.starts_with("nvidia-")
        || name.starts_with("cuda-")
}

/// The registry packages `lock` installs on this platform for `python` (`3.13`).
pub(crate) fn lock_packages(lock: &Path, python: &str) -> Vec<Package> {
    let Ok(pins) = locked_pins(lock) else {
        return Vec::new();
    };
    let Some(doc) = std::fs::read_to_string(lock)
        .ok()
        .and_then(|t| toml::from_str::<Table>(&t).ok())
    else {
        return Vec::new();
    };
    let entries: Vec<&Table> = doc
        .get("package")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_table).collect())
        .unwrap_or_default();
    let py = python_tuple(python);
    let mut out = Vec::new();
    for pin in pins {
        if pin.marker.as_deref().is_some_and(|m| !marker_holds(m, py)) {
            continue;
        }
        let Some(entry) = entries.iter().find(|p| {
            p.get("name")
                .and_then(Value::as_str)
                .map(normalize)
                .as_deref()
                == Some(pin.name.as_str())
                && p.get("version").and_then(Value::as_str) == Some(pin.version.as_str())
        }) else {
            continue;
        };
        let torch_index = pin
            .registry
            .as_deref()
            .is_some_and(|r| r.contains("download.pytorch.org"));
        let wheels: Vec<&Table> = entry
            .get("wheels")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_table).collect())
            .unwrap_or_default();
        let best = wheels
            .iter()
            .filter_map(|w| Some((wheel_score(w.get("url")?.as_str()?, py)?, *w)))
            .max_by_key(|(s, _)| *s)
            .map(|(_, w)| w);
        let (bytes, url) = match (best, wheels.is_empty()) {
            (Some(w), _) => (
                w.get("size").and_then(Value::as_integer).map(|s| s as u64),
                w.get("url").and_then(Value::as_str).map(str::to_string),
            ),
            // Wheels exist, none for this platform: the package is not installed here.
            (None, false) => continue,
            (None, true) => (
                entry
                    .get("sdist")
                    .and_then(|s| s.get("size"))
                    .and_then(Value::as_integer)
                    .map(|s| s as u64),
                None,
            ),
        };
        out.push(Package {
            name: pin.name,
            version: pin.version,
            bytes,
            url,
            torch_index,
        });
    }
    out
}

/// Fill in sizes the lock does not have: a HEAD request each when `probe`, else the estimate.
/// Returns whether every size is exact.
pub(crate) fn fill_sizes(packages: &mut [Package], probe: bool, cuda: bool) -> bool {
    let mut exact = true;
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(std::time::Duration::from_secs(5)))
        .http_status_as_error(false)
        .build()
        .into();
    let mut probe = probe;
    for p in packages.iter_mut().filter(|p| p.bytes.is_none()) {
        let measured = match p
            .url
            .as_deref()
            .filter(|_| probe)
            .map(|u| agent.head(u).call())
        {
            Some(Ok(r)) if r.status().is_success() => r
                .headers()
                .get("content-length")
                .and_then(|v| v.to_str().ok()?.parse::<u64>().ok()),
            // Offline or a proxy that does not answer: the other requests would fail the same way.
            Some(Err(_)) => {
                probe = false;
                None
            }
            _ => None,
        };
        if measured.is_none() {
            exact = false;
        }
        p.bytes = Some(measured.unwrap_or_else(|| estimate(&p.name, cuda)));
    }
    exact
}

/// `(name, version)` of every distribution in the environment's `.venv` that uv will keep. `uv sync` removes a `.venv`
/// whose Python is not one of Graft's own (`py_dir`): the folder was copied or moved, or its Python is gone. Everything
/// in it is then installed anew.
pub(crate) fn installed(env_dir: &Path, python: &str, py_dir: &Path) -> BTreeSet<(String, String)> {
    let venv = env_dir.join(".venv");
    if !venv_is_kept(env_dir, py_dir) {
        return BTreeSet::new();
    }
    let site = if cfg!(windows) {
        venv.join("Lib").join("site-packages")
    } else {
        venv.join("lib")
            .join(format!("python{python}"))
            .join("site-packages")
    };
    let Ok(dir) = std::fs::read_dir(site) else {
        return BTreeSet::new();
    };
    dir.filter_map(Result::ok)
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            let stem = name.strip_suffix(".dist-info")?;
            let (n, v) = stem.split_once('-')?;
            Some((normalize(n), v.to_string()))
        })
        .collect()
}

/// `(name, version, from the PyTorch index)` of every wheel uv's cache holds unpacked for this system and `python`: uv
/// will not download those. Only the newest `wheels-v*` folder counts (an older uv's files are not read again), and only a
/// wheel whose `WHEEL` tags install here (the cache may hold another Python's; metadata alone, or an emptied archive,
/// counts for nothing). Entries are `pypi/<name>/…` and `index/<hash>/<name>/…`.
pub(crate) fn cached(cache_dir: &Path, python: &str) -> BTreeSet<(String, String, bool)> {
    let mut out = BTreeSet::new();
    let list = |dir: &Path| {
        std::fs::read_dir(dir)
            .into_iter()
            .flatten()
            .filter_map(Result::ok)
            .map(|e| e.path())
            .collect::<Vec<_>>()
    };
    let newest = list(cache_dir)
        .into_iter()
        .filter_map(|p| {
            let n = p.file_name()?.to_str()?.strip_prefix("wheels-v")?;
            Some((n.parse::<u32>().ok()?, p))
        })
        .max();
    let Some((_, wheels)) = newest else {
        return out;
    };
    let py = python_tuple(python);
    let mut add = |pkg_dir: &Path, torch_index: bool| {
        let Some(name) = pkg_dir.file_name().map(|n| normalize(&n.to_string_lossy())) else {
            return;
        };
        for entry in list(pkg_dir) {
            let file = entry
                .file_name()
                .map(|f| f.to_string_lossy().into_owned())
                .unwrap_or_default();
            // The pointer to the unpacked archive has no extension; .http/.msgpack/.lock are metadata.
            if ![".http", ".msgpack", ".lock", ".tmp"]
                .iter()
                .any(|ext| file.ends_with(ext))
                && let Some(version) = file.split('-').next().filter(|v| !v.is_empty())
                && installs_here(&entry, py)
            {
                out.insert((name.clone(), version.to_string(), torch_index));
            }
        }
    };
    for pkg in list(&wheels.join("pypi")) {
        add(&pkg, false);
    }
    for index in list(&wheels.join("index")) {
        for pkg in list(&index) {
            add(&pkg, true);
        }
    }
    out
}

/// Whether the unpacked wheel at `dir` has a tag that installs on this system with Python `py`.
fn installs_here(dir: &Path, py: (u32, u32)) -> bool {
    let Ok(files) = std::fs::read_dir(dir) else {
        return false;
    };
    files
        .filter_map(Result::ok)
        .filter(|e| e.file_name().to_string_lossy().ends_with(".dist-info"))
        .filter_map(|e| std::fs::read_to_string(e.path().join("WHEEL")).ok())
        .any(|wheel| {
            wheel
                .lines()
                .filter_map(|l| l.strip_prefix("Tag:"))
                .any(|tag| wheel_score(&format!("x-0-{}.whl", tag.trim()), py).is_some())
        })
}

/// The `.venv`'s interpreter is there and is one of `py_dir` (`home` of its `pyvenv.cfg`).
fn venv_is_kept(env_dir: &Path, py_dir: &Path) -> bool {
    let cfg = std::fs::read_to_string(env_dir.join(".venv").join("pyvenv.cfg")).unwrap_or_default();
    let home = cfg.lines().find_map(|l| {
        let (key, value) = l.split_once('=')?;
        (key.trim() == "home").then(|| PathBuf::from(value.trim()))
    });
    let real = |p: &Path| std::fs::canonicalize(p).ok();
    crate::platform::venv_python(env_dir).is_file()
        && (home.and_then(|h| real(&h)).zip(real(py_dir))).is_some_and(|(h, p)| h.starts_with(p))
}

/// Whether `<data>/py` holds a uv-managed CPython of `version` (`3.13`).
pub(crate) fn python_installed(py_dir: &Path, version: &str) -> bool {
    let prefix = format!("cpython-{version}.");
    std::fs::read_dir(py_dir)
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .any(|e| e.file_name().to_string_lossy().starts_with(&prefix) && e.path().is_dir())
}

/// Sizes by package name, for the progress of a sync (from the environment's own lock).
pub(crate) fn size_map(packages: &[Package]) -> BTreeMap<String, u64> {
    packages
        .iter()
        .map(|p| (p.name.clone(), p.bytes.unwrap_or(0)))
        .collect()
}

pub(crate) fn python_tuple(v: &str) -> (u32, u32) {
    let mut it = v.split('.').filter_map(|p| p.parse().ok());
    (it.next().unwrap_or(3), it.next().unwrap_or(13))
}

/// How well a wheel file name fits this platform and Python; `None` when it does not install here.
fn wheel_score(url: &str, py: (u32, u32)) -> Option<u32> {
    let file = url.rsplit('/').next()?.strip_suffix(".whl")?;
    let parts: Vec<&str> = file.split('-').collect();
    if parts.len() < 5 {
        return None;
    }
    let (pytag, abi, plat) = (
        parts[parts.len() - 3],
        parts[parts.len() - 2],
        parts[parts.len() - 1],
    );
    if !plat.split('.').any(platform_fits) {
        return None;
    }
    let cp = format!("cp{}{}", py.0, py.1);
    let py_ok = pytag.split('.').any(|t| {
        t == cp
            || t == "py3"
            || t == format!("py{}{}", py.0, py.1)
            || (abi == "abi3"
                && t.strip_prefix("cp3")
                    .and_then(|m| m.parse::<u32>().ok())
                    .is_some_and(|m| m <= py.1))
    });
    let abi_ok = abi == "none" || abi == "abi3" || abi == cp;
    (py_ok && abi_ok).then_some(if abi == cp {
        3
    } else if abi == "abi3" {
        2
    } else {
        1
    })
}

fn platform_fits(tag: &str) -> bool {
    let arch = std::env::consts::ARCH;
    match std::env::consts::OS {
        _ if tag == "any" => true,
        "linux" => {
            (tag.starts_with("manylinux") || tag.starts_with("linux_")) && tag.ends_with(arch)
        }
        "windows" => {
            tag == if arch == "aarch64" {
                "win_arm64"
            } else {
                "win_amd64"
            }
        }
        "macos" => {
            tag.starts_with("macosx_")
                && (tag.ends_with(if arch == "aarch64" { "arm64" } else { "x86_64" })
                    || tag.ends_with("universal2"))
        }
        _ => false,
    }
}

/// A PEP 508 marker as uv writes them in `resolution-markers` (`sys_platform == 'linux' or ...`),
/// evaluated for this platform. Unknown variables count as true, so nothing is wrongly left out.
pub(crate) fn marker_holds(marker: &str, py: (u32, u32)) -> bool {
    let tokens = tokenize(marker);
    let mut pos = 0;
    or_expr(&tokens, &mut pos, py)
}

fn tokenize(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
        } else if c == '(' || c == ')' {
            out.push(c.to_string());
            i += 1;
        } else if c == '\'' || c == '"' {
            let end = chars[i + 1..]
                .iter()
                .position(|&d| d == c)
                .map_or(chars.len(), |p| i + 1 + p);
            out.push(format!("'{}", chars[i + 1..end].iter().collect::<String>()));
            i = end + 1;
        } else if "=!<>~".contains(c) {
            let end = chars[i..]
                .iter()
                .position(|&d| !"=!<>~".contains(d))
                .map_or(chars.len(), |p| i + p);
            out.push(chars[i..end].iter().collect());
            i = end;
        } else {
            let end = chars[i..]
                .iter()
                .position(|&d| d.is_whitespace() || "()'\"=!<>~".contains(d))
                .map_or(chars.len(), |p| i + p);
            out.push(chars[i..end].iter().collect());
            i = end;
        }
    }
    out
}

fn or_expr(t: &[String], pos: &mut usize, py: (u32, u32)) -> bool {
    let mut v = and_expr(t, pos, py);
    while t.get(*pos).map(String::as_str) == Some("or") {
        *pos += 1;
        v |= and_expr(t, pos, py);
    }
    v
}

fn and_expr(t: &[String], pos: &mut usize, py: (u32, u32)) -> bool {
    let mut v = atom(t, pos, py);
    while t.get(*pos).map(String::as_str) == Some("and") {
        *pos += 1;
        v &= atom(t, pos, py);
    }
    v
}

fn atom(t: &[String], pos: &mut usize, py: (u32, u32)) -> bool {
    if t.get(*pos).map(String::as_str) == Some("(") {
        *pos += 1;
        let v = or_expr(t, pos, py);
        if t.get(*pos).map(String::as_str) == Some(")") {
            *pos += 1;
        }
        return v;
    }
    let lhs = t.get(*pos).cloned().unwrap_or_default();
    let mut op = t.get(*pos + 1).cloned().unwrap_or_default();
    let mut step = 3;
    if op == "not" && t.get(*pos + 2).map(String::as_str) == Some("in") {
        op = "not in".into();
        step = 4;
    }
    let rhs = t.get(*pos + step - 1).cloned().unwrap_or_default();
    *pos += step;
    compare(&lhs, &op, &rhs, py)
}

fn compare(lhs: &str, op: &str, rhs: &str, py: (u32, u32)) -> bool {
    let value = |s: &str| -> Option<String> {
        if let Some(lit) = s.strip_prefix('\'') {
            return Some(lit.to_string());
        }
        let os = std::env::consts::OS;
        Some(match s {
            "sys_platform" => match os {
                "windows" => "win32",
                "macos" => "darwin",
                o => o,
            }
            .to_string(),
            "platform_system" => match os {
                "windows" => "Windows",
                "macos" => "Darwin",
                _ => "Linux",
            }
            .to_string(),
            "os_name" => if os == "windows" { "nt" } else { "posix" }.to_string(),
            "platform_machine" => match (os, std::env::consts::ARCH) {
                ("windows", "x86_64") => "AMD64",
                ("windows", "aarch64") => "ARM64",
                ("macos", "aarch64") => "arm64",
                (_, a) => a,
            }
            .to_string(),
            "python_version" | "python_full_version" => format!("{}.{}", py.0, py.1),
            "implementation_name" => "cpython".into(),
            "platform_python_implementation" => "CPython".into(),
            _ => return None,
        })
    };
    let (Some(a), Some(b)) = (value(lhs), value(rhs)) else {
        return true;
    };
    let version = |s: &str| {
        s.split('.')
            .map(|p| p.parse::<u32>().unwrap_or(0))
            .collect::<Vec<_>>()
    };
    match op {
        "==" => a == b,
        "!=" => a != b,
        "in" => b.contains(&a),
        "not in" => !b.contains(&a),
        "<" => version(&a) < version(&b),
        "<=" => version(&a) <= version(&b),
        ">" => version(&a) > version(&b),
        ">=" => version(&a) >= version(&b),
        _ => true,
    }
}
