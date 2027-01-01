//! The generated environment project: one `pyproject.toml` per environment whose dependencies are the
//! group's direct dependencies plus the SDK and worker runtime, constrained to the versions the plan
//! took from the plugins' locks, with the PyTorch wheel index chosen for this machine as an explicit index for `torch*`.
//! `uv lock` + `uv sync --frozen` then build `.venv` next to it.

use super::{
    EnvError, EnvInfo, EnvPlugin,
    plan::{Pin, is_own, locked, normalize, public},
    ranges,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
};
use toml::{Table, Value};

pub(super) const TORCH_INDEX_PREFIX: &str = "https://download.pytorch.org/whl/";
/// Closes the description of a generated project, which names its plugins (`old` reads them there).
pub(super) const DESCRIPTION_END: &str = ". Generated; do not edit.";
/// The runtime projects every environment gets, from `python_root` (never from a plugin).
const RUNTIME: [&str; 2] = ["graft-sdk", "graft-worker"];

/// Lowest NVIDIA driver (major) for each CUDA wheel set PyTorch publishes.
const CUDA_DRIVERS: [(&str, u32); 7] = [
    ("cu130", 580),
    ("cu129", 575),
    ("cu128", 570),
    ("cu126", 560),
    ("cu124", 550),
    ("cu121", 530),
    ("cu118", 520),
];

/// The last torch and torchvision of the wheel sets PyTorch no longer builds for both systems. The two belong
/// together: torchvision works with the one torch it was built for.
const LAST_RELEASE: [(&str, &str, &str); 6] = [
    ("cu130", "2.14.1", "0.29.1"),
    ("cu128", "2.11.0", "0.26.0"),
    ("cu126", "2.14.1", "0.29.1"),
    ("cu124", "2.6.0", "0.21.0"),
    ("cu121", "2.5.1", "0.20.1"),
    ("cu118", "2.7.1", "0.22.1"),
];

/// The last release of a package from PyPI that was built for CUDA 12; the next ones need the libraries of CUDA 13, which a
/// PyTorch for CUDA 12 does not bring. onnxruntime-gpu would then run everything on the CPU.
const LAST_FOR_CUDA_12: [(&str, &str); 1] = [("onnxruntime-gpu", "1.26.0")];

/// The version of `package` (torch, torchvision) to install from the wheel set `set` where a lock has `locked`: the
/// same release, or the last one of the set when it ended before that.
pub(crate) fn release_in(set: &str, package: &str, locked: &str) -> String {
    let locked = public(locked);
    let last = LAST_RELEASE.iter().find(|(name, ..)| *name == set);
    let last = last.and_then(|(_, torch, vision)| match package {
        "torch" => Some(*torch),
        "torchvision" => Some(*vision),
        _ => None,
    });
    match last {
        Some(last) if !ranges::admits(&format!("<={last}"), locked) => last.to_string(),
        _ => locked.to_string(),
    }
}

/// The CUDA number of a wheel set (`cu126` is 126).
fn cuda_number(set: &str) -> Option<u32> {
    set.strip_prefix("cu")?.parse().ok()
}

/// Whether the wheel set `set` has kernels for a GPU of compute capability `cap`. PyTorch's CUDA
/// 12.8 and newer builds dropped Maxwell, Pascal and Volta (below 7.5), so those GPUs need `cu126`;
/// Blackwell (10.0 and up) needs 12.8 or newer. `cpu` and sets this does not know always pass; an
/// unknown capability does not exclude anything.
pub(crate) fn arch_supports(set: &str, cap: Option<(u32, u32)>) -> bool {
    let (Some(n), Some(cap)) = (cuda_number(set), cap) else {
        return true;
    };
    if cap < (7, 5) {
        n <= 126
    } else if cap.0 >= 10 {
        n >= 128
    } else {
        true
    }
}

/// The wheel set to use, from the plugins' preference list `preferred`, the driver's major version and
/// the lowest GPU compute capability: the first CUDA set both the driver and the GPU support, else
/// `cpu` (when listed), else the first listed.
pub(crate) fn pick_torch_index(
    preferred: &[String],
    driver: Option<u32>,
    cap: Option<(u32, u32)>,
) -> Option<String> {
    let supported = |ix: &str| match CUDA_DRIVERS.iter().find(|(name, _)| *name == ix) {
        Some((_, min)) => driver.is_some_and(|d| d >= *min) && arch_supports(ix, cap),
        None => ix == "cpu",
    };
    preferred
        .iter()
        .find(|ix| supported(ix))
        .or_else(|| preferred.iter().find(|ix| *ix == "cpu"))
        .or(preferred.first())
        .cloned()
}

/// What the wheel-set choice looks at on this machine.
pub(crate) struct Machine {
    pub driver: crate::host::Driver,
    /// The card with the lowest compute capability: every build has to run on it.
    pub card: Option<(String, (u32, u32))>,
}

impl Machine {
    pub(crate) async fn probe() -> Self {
        let (driver, card) = tokio::join!(
            crate::host::driver_async(),
            crate::host::oldest_card_async()
        );
        Self { driver, card }
    }

    fn cap(&self) -> Option<(u32, u32)> {
        self.card.as_ref().map(|(_, cap)| *cap)
    }

    fn driver_major(&self) -> Option<u32> {
        match &self.driver {
            crate::host::Driver::Found { major, .. } => Some(*major),
            crate::host::Driver::Missing(_) => None,
        }
    }
}

/// Pick the wheel set from the plugins' preference list: `GRAFT_TORCH_INDEX` if set, else the first
/// CUDA set the installed driver and GPU support, else `cpu` (when listed).
pub(crate) fn choose_torch_index(preferred: &[String], machine: &Machine) -> Option<String> {
    if preferred.is_empty() {
        return None;
    }
    if let Some(forced) = forced_index() {
        return Some(forced);
    }
    pick_torch_index(preferred, machine.driver_major(), machine.cap())
}

fn forced_index() -> Option<String> {
    std::env::var("GRAFT_TORCH_INDEX")
        .ok()
        .filter(|v| !v.is_empty())
}

/// Why [`choose_torch_index`] picked no CUDA build for `preferred`, in a sentence, and for the setup's Details what
/// looking for the driver said: no driver (not found, failed, timed out), a driver too old for every CUDA build
/// listed, a GPU too old or too new for every one, or `GRAFT_TORCH_INDEX`.
pub(crate) fn no_cuda_reason(preferred: &[String], machine: &Machine) -> (String, Option<String>) {
    if let crate::host::Driver::Missing(why) = &machine.driver
        && forced_index().is_none()
    {
        let plain = if why.contains("was not found") {
            "No NVIDIA driver was found."
        } else {
            "The NVIDIA driver did not answer."
        };
        return (plain.into(), Some(why.clone()));
    }
    (no_cuda_build(preferred, machine), None)
}

fn no_cuda_build(preferred: &[String], machine: &Machine) -> String {
    if let Some(forced) = forced_index() {
        return format!("The variable GRAFT_TORCH_INDEX chooses the {forced} build.");
    }
    let (version, major) = match &machine.driver {
        crate::host::Driver::Found { version, major } => (version, major),
        crate::host::Driver::Missing(why) => return format!("{why}."),
    };
    let listed: Vec<(&str, u32)> = preferred
        .iter()
        .filter_map(|ix| CUDA_DRIVERS.iter().find(|(name, _)| name == ix))
        .map(|(name, min)| (*name, *min))
        .collect();
    let for_driver: Vec<&str> = listed
        .iter()
        .filter(|(_, min)| major >= min)
        .map(|(name, _)| *name)
        .collect();
    match (
        listed.iter().map(|(_, min)| *min).min(),
        for_driver.is_empty(),
    ) {
        (None, _) => format!("NVIDIA driver {version} found, but the plugins list no CUDA build."),
        (Some(min), true) => format!(
            "NVIDIA driver {version} is older than {min}, the oldest the plugins' CUDA builds of PyTorch support: update the driver, then run the setup again."
        ),
        (Some(_), false) => {
            let card = machine.card.as_ref().map_or("This card", |(name, _)| name);
            let newer = listed
                .iter()
                .filter(|(set, min)| major < min && arch_supports(set, machine.cap()));
            match newer.map(|(_, min)| *min).min() {
                Some(min) => format!(
                    "{card} needs NVIDIA driver {min} or newer, and {version} is installed: update the driver, then run the setup again."
                ),
                None => {
                    format!("{card} does not run with the CUDA builds of PyTorch that there are.")
                }
            }
        }
    }
}

/// The PyTorch build this computer gets, and why, in one line: its driver or its card decided. Where a newer driver gives
/// the card a newer build, that too. `None` for the CPU build, which has its own words ([`no_cuda_reason`]).
pub(crate) fn build_line(
    preferred: &[String],
    chosen: Option<&str>,
    machine: &Machine,
) -> Option<String> {
    let chosen = chosen.filter(|set| cuda_number(set).is_some())?;
    let label = super::torch_set_label;
    let build = format!("PyTorch build: {}", label(chosen));
    if forced_index().is_some() {
        return Some(format!("{build}, as the variable GRAFT_TORCH_INDEX says."));
    }
    let crate::host::Driver::Found { version, .. } = &machine.driver else {
        return None;
    };
    let any_driver = pick_torch_index(preferred, Some(u32::MAX), machine.cap())?;
    if any_driver != chosen {
        let needs = CUDA_DRIVERS.iter().find(|(set, _)| *set == any_driver);
        // Only for a card that is known to run the newer one.
        let advice = needs.filter(|_| machine.card.is_some()).map(|(_, min)| {
            format!(
                " With driver {min} or newer it gets the newer {} build: update the driver, then run the setup again.",
                label(&any_driver)
            )
        });
        let card = machine.card.as_ref().map_or("Your card", |(name, _)| name);
        return Some(format!(
            "{build}. {card} runs it with your driver {version}.{}",
            advice.unwrap_or_default()
        ));
    }
    let any_card = pick_torch_index(preferred, Some(u32::MAX), None)?;
    Some(match &machine.card {
        Some((card, _)) if any_card != chosen => {
            format!("{build}. {card} needs this one: newer builds no longer run on it.")
        }
        _ => format!("{build}. Your driver {version} supports it."),
    })
}

/// Accumulates one environment project.
struct Builder<'a> {
    env: &'a EnvInfo,
    torch_index: Option<&'a str>,
    deps: Vec<String>,
    sources: Table,
    indexes: BTreeMap<String, String>,
    pins: Vec<Pin>,
    uses_torch_index: bool,
    /// Packages whose source became the chosen `pytorch` index (torch, torchvision).
    torch_packages: BTreeSet<String>,
    /// Some plugin declares a PyTorch wheel set other than the chosen one.
    foreign_torch_set: bool,
}

impl Builder<'_> {
    fn add_plugin(&mut self, plugin: &EnvPlugin) -> Result<(), EnvError> {
        let root = plugin.root.as_path();
        let doc = read_pyproject(root)?;
        let uv = doc.get("tool").and_then(|t| t.get("uv"));
        let plugin_indexes: BTreeMap<String, String> = uv
            .and_then(|u| u.get("index"))
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|ix| {
                Some((
                    ix.get("name")?.as_str()?.to_string(),
                    ix.get("url")?.as_str()?.to_string(),
                ))
            })
            .collect();
        let deps = doc
            .get("project")
            .and_then(|p| p.get("dependencies"))
            .and_then(Value::as_array);
        for req in deps.into_iter().flatten().filter_map(Value::as_str) {
            if !is_runtime(&requirement_name(req)) && !self.deps.iter().any(|d| d == req) {
                self.deps.push(req.to_string());
            }
        }
        if let Some(chosen) = self.torch_index {
            self.foreign_torch_set |= plugin_indexes.values().any(|url| {
                url.strip_prefix(TORCH_INDEX_PREFIX)
                    .is_some_and(|set| set.trim_end_matches('/') != chosen)
            });
        }
        let sources = uv.and_then(|u| u.get("sources")).and_then(Value::as_table);
        for (pkg, spec) in sources.into_iter().flatten() {
            let name = normalize(pkg);
            if is_runtime(&name) || self.sources.contains_key(pkg) {
                continue;
            }
            // A package Graft locks comes from where Graft takes it.
            if !is_own(&plugin.name) && self.env.pins.own.contains(&name) {
                continue;
            }
            let spec = self.remap(spec, root, &plugin_indexes);
            if names_index(&spec, "pytorch") {
                self.torch_packages.insert(pkg.clone());
            }
            self.sources.insert(pkg.clone(), spec);
        }
        Ok(())
    }

    /// Plugin-relative paths become absolute; an index on download.pytorch.org becomes the chosen
    /// `pytorch` index; any other named index is carried over.
    fn remap(
        &mut self,
        spec: &Value,
        root: &Path,
        plugin_indexes: &BTreeMap<String, String>,
    ) -> Value {
        match spec {
            Value::Array(items) => Value::Array(
                items
                    .iter()
                    .map(|s| self.remap(s, root, plugin_indexes))
                    .collect(),
            ),
            Value::Table(t) => {
                let mut t = t.clone();
                if let Some(path) = t.get("path").and_then(Value::as_str) {
                    let abs = root.join(path);
                    t.insert(
                        "path".into(),
                        Value::String(abs.to_string_lossy().into_owned()),
                    );
                }
                if let Some(name) = t.get("index").and_then(Value::as_str).map(str::to_string)
                    && let Some(url) = plugin_indexes.get(&name)
                {
                    if url.starts_with(TORCH_INDEX_PREFIX) && self.torch_index.is_some() {
                        t.insert("index".into(), Value::String("pytorch".into()));
                        self.uses_torch_index = true;
                    } else {
                        self.indexes.entry(name).or_insert_with(|| url.clone());
                    }
                }
                Value::Table(t)
            }
            other => other.clone(),
        }
    }

    /// A pin from another PyTorch wheel set (`+cu130` when this machine gets `cpu`) is dropped and
    /// re-resolved against the chosen index.
    fn keeps(&self, pin: &Pin) -> bool {
        match (
            pin.registry
                .as_deref()
                .and_then(|r| r.strip_prefix(TORCH_INDEX_PREFIX)),
            self.torch_index,
        ) {
            (Some(set), Some(chosen)) => set.trim_end_matches('/') == chosen,
            _ => true,
        }
    }

    /// The locks were made with another PyTorch wheel set than the one this machine gets.
    fn other_set(&self) -> bool {
        self.env.pins.list.iter().any(|pin| !self.keeps(pin))
    }

    /// The pins of the SDK and the worker only fill names no plugin pinned.
    fn add_runtime_pins(&mut self, pins: Vec<Pin>) {
        for pin in pins {
            if self.keeps(&pin) && !self.pins.iter().any(|p| p.name == pin.name) {
                self.pins.push(pin);
            }
        }
    }
}

pub(crate) fn read_pyproject(root: &Path) -> Result<Table, EnvError> {
    let file = root.join("pyproject.toml");
    let text = std::fs::read_to_string(&file)?;
    toml::from_str(&text).map_err(|e| EnvError::Uv(format!("{}: {e}", file.display())))
}

fn is_runtime(name: &str) -> bool {
    RUNTIME.contains(&name)
}

/// The source spec (a table or a list of them) points at the index named `name`.
fn names_index(spec: &Value, name: &str) -> bool {
    match spec {
        Value::Array(items) => items.iter().any(|s| names_index(s, name)),
        Value::Table(t) => t.get("index").and_then(Value::as_str) == Some(name),
        _ => false,
    }
}

/// `override-dependencies` that put every requirement on the PyTorch packages onto the chosen wheel set:
/// one entry per package, carrying the direct dependencies' version bounds (markers dropped).
///
/// Why: a plugin another plugin depends on by path (graft-core-nodes, which the other built-in packs
/// use) is installed from its folder, and uv applies that folder's own `tool.uv.sources` to its
/// requirements: `torch` from its `pytorch-cu130` index. With any other wheel set chosen (`cpu` on a
/// machine without an NVIDIA driver, `cu128` on an older driver) uv refused the environment with
/// "conflicting indexes for package torch". An override is lowered with this project's sources, so
/// those requirements resolve from the chosen index too; the pins still bound the versions.
///
/// An override also hides which torch a torchvision was built for, so the two must come as the pair in `releases`
/// (package, version, marker); without one, only the bounds count.
fn torch_overrides(
    packages: &BTreeSet<String>,
    deps: &[String],
    releases: &[(String, String, Option<String>)],
) -> Vec<String> {
    packages
        .iter()
        .flat_map(|pkg| {
            let bounds: Vec<&str> = deps
                .iter()
                .filter(|d| requirement_name(d) == normalize(pkg))
                .map(|d| {
                    let req = d.split(';').next().unwrap_or_default().trim();
                    req[req
                        .find(|c: char| {
                            !(c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
                        })
                        .unwrap_or(req.len())..]
                        .trim()
                })
                .filter(|b| !b.is_empty())
                .collect();
            let name = normalize(pkg);
            let entries: Vec<String> = releases
                .iter()
                .filter(|(n, ..)| *n == name)
                .map(|(_, version, marker)| {
                    let mut all: Vec<String> = bounds.iter().map(|b| b.to_string()).collect();
                    all.push(format!("=={version}"));
                    let marker = marker.as_ref().map(|m| format!(" ; {m}"));
                    format!("{pkg}{}{}", all.join(","), marker.unwrap_or_default())
                })
                .collect();
            if entries.is_empty() {
                return vec![format!("{pkg}{}", bounds.join(","))];
            }
            entries
        })
        .collect()
}

/// The distribution name at the start of a PEP 508 requirement.
pub(crate) fn requirement_name(req: &str) -> String {
    let end = req
        .find(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.')))
        .unwrap_or(req.len());
    normalize(&req[..end])
}

fn table(entries: impl IntoIterator<Item = (&'static str, Value)>) -> Table {
    entries
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect()
}

fn strings(items: impl IntoIterator<Item = String>) -> Value {
    Value::Array(items.into_iter().map(Value::String).collect())
}

/// What the plugins' locks count for when this machine gets another PyTorch wheel set than the one they were made with.
/// With the locks' own set all three give the same text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Locks {
    /// Every version is required, but those only PyTorch asks for: its builds need different ones.
    Required,
    /// Every version is a wish: for a set whose PyTorch does not go with some of them.
    Preferred,
    /// As Graft up to 0.1.5 wrote it. An environment that was built that way works and stays.
    Before,
}

/// A generated environment project.
pub(crate) struct Project {
    pub text: String,
    /// The `uv.lock` to start from, with another wheel set than the one of the locks: uv keeps its versions where they
    /// fit. They are the plugins' locked ones.
    pub wishes: Option<String>,
}

/// A `uv.lock` with these versions and nothing else. uv takes what a lock holds as preferences and writes it anew.
fn wishes(pins: &[Pin], python: &str) -> String {
    let mut text = format!("version = 1\nrequires-python = \"=={python}.*\"\n");
    // A package with a version per system is torch or torchvision, which the overrides settle.
    for pin in pins.iter().filter(|p| p.marker.is_none()) {
        if let Some(registry) = &pin.registry {
            text += &format!(
                "\n[[package]]\nname = \"{}\"\nversion = \"{}\"\nsource = {{ registry = \"{registry}\" }}\n",
                pin.name, pin.version
            );
        }
    }
    text
}

/// The project for `env`. Deterministic: same plugins, locks and index give the same bytes,
/// so the hash of its text tells whether an existing environment is current.
pub(crate) fn generate(
    env: &EnvInfo,
    python_root: &Path,
    torch_index: Option<&str>,
    locks: Locks,
) -> Result<Project, EnvError> {
    let mut b = Builder {
        env,
        torch_index,
        deps: Vec::new(),
        sources: Table::new(),
        indexes: BTreeMap::new(),
        pins: Vec::new(),
        uses_torch_index: false,
        torch_packages: Default::default(),
        foreign_torch_set: false,
    };
    for plugin in &env.plugins {
        b.add_plugin(plugin)?;
    }
    let other_set = b.other_set() && locks != Locks::Before;
    let mut apart = env.pins.apart.clone();
    b.pins = env
        .pins
        .list
        .iter()
        .filter(|p| b.keeps(p))
        .cloned()
        .collect();
    for name in RUNTIME {
        let dir: PathBuf = python_root.join(name);
        if !dir.join("pyproject.toml").is_file() {
            return Err(EnvError::Uv(format!(
                "the {name} project is missing under {}",
                python_root.display()
            )));
        }
        let (pins, needed) = locked(&dir.join("uv.lock")).unwrap_or_default();
        b.add_runtime_pins(pins);
        apart.extend(needed);
        let source = table([
            ("path", Value::String(dir.to_string_lossy().into_owned())),
            ("editable", Value::Boolean(true)),
        ]);
        b.sources.insert(name.into(), Value::Table(source));
    }

    let names: Vec<&str> = env.plugins.iter().map(|p| p.name.as_str()).collect();
    let mut deps: Vec<String> = RUNTIME.iter().map(|s| s.to_string()).collect();
    deps.append(&mut b.deps);
    // Only when some plugin names another wheel set: an environment for the set the plugins declare
    // (cu130 for the built-in packs) generates the same text as before, so it is not rebuilt.
    let mut releases = Vec::new();
    let mut wanted = None;
    if let (true, Some(set)) = (other_set, torch_index) {
        for pin in &env.pins.list {
            let version = if b.keeps(pin) {
                pin.version.clone()
            } else {
                release_in(set, &pin.name, &pin.version)
            };
            releases.push((pin.name.clone(), version, pin.marker.clone()));
        }
        if cuda_number(set).is_some_and(|n| n / 10 == 12) {
            for (name, last) in LAST_FOR_CUDA_12 {
                let newer = |p: &&mut Pin| {
                    p.name == name && !ranges::admits(&format!("<={last}"), &p.version)
                };
                for pin in b.pins.iter_mut().filter(newer) {
                    pin.version = last.to_string();
                }
            }
        }
        wanted = Some(wishes(&b.pins, &env.python_version));
        b.pins
            .retain(|p| locks == Locks::Required && apart.contains(&p.name));
    }
    let overrides = (b.uses_torch_index && b.foreign_torch_set && !b.torch_packages.is_empty())
        .then(|| torch_overrides(&b.torch_packages, &deps, &releases));
    let project = table([
        ("name", Value::String(format!("graft-env-{}", env.id.0))),
        ("version", Value::String("0.0.0".into())),
        (
            "description",
            Value::String(format!(
                "Graft environment {} (group {}): {}{DESCRIPTION_END}",
                env.id.0,
                env.group,
                names.join(", ")
            )),
        ),
        (
            "requires-python",
            Value::String(format!("=={}.*", env.python_version)),
        ),
        ("dependencies", strings(deps)),
    ]);
    let mut uv = table([
        ("package", Value::Boolean(false)),
        (
            "constraint-dependencies",
            strings(b.pins.iter().map(Pin::requirement)),
        ),
        ("sources", Value::Table(b.sources)),
    ]);
    if let Some(overrides) = overrides {
        uv.insert("override-dependencies".into(), strings(overrides));
    }
    let mut indexes: Vec<Value> = Vec::new();
    if let (true, Some(set)) = (b.uses_torch_index, torch_index) {
        let url = format!("{TORCH_INDEX_PREFIX}{set}");
        indexes.push(Value::Table(table([
            ("name", Value::String("pytorch".into())),
            ("url", Value::String(url)),
            ("explicit", Value::Boolean(true)),
        ])));
    }
    for (name, url) in b.indexes {
        indexes.push(Value::Table(table([
            ("name", Value::String(name)),
            ("url", Value::String(url)),
            ("explicit", Value::Boolean(true)),
        ])));
    }
    if !indexes.is_empty() {
        uv.insert("index".into(), Value::Array(indexes));
    }
    let doc = table([
        ("project", Value::Table(project)),
        ("tool", Value::Table(table([("uv", Value::Table(uv))]))),
    ]);
    let body = toml::to_string(&doc)
        .map_err(|e| EnvError::Uv(format!("generating the environment project: {e}")))?;
    let text = format!(
        "# Generated by Graft for environment {}. Rebuilt from the plugins' manifests and locks; edits are lost.\n{body}",
        env.id.0
    );
    Ok(Project {
        text,
        wishes: wanted,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What looking for the driver said is for Details; the setup screen gets a sentence.
    #[test]
    fn a_missing_driver_is_one_sentence() {
        let machine = |why: &str| super::Machine {
            driver: crate::host::Driver::Missing(why.into()),
            card: None,
        };
        let reason = |why| super::no_cuda_reason(&["cu126".into()], &machine(why));
        let raw = "nvidia-smi was not found on PATH or in /usr/bin: no NVIDIA driver seems to be installed";
        assert_eq!(
            reason(raw),
            ("No NVIDIA driver was found.".into(), Some(raw.into()))
        );
        assert_eq!(
            reason("nvidia-smi gave no answer in 5 s").0,
            "The NVIDIA driver did not answer."
        );
    }

    #[test]
    fn overrides_carry_the_direct_bounds_without_markers() {
        let packages = ["torch".to_string(), "torchvision".to_string()]
            .into_iter()
            .collect();
        let deps: Vec<String> = [
            "graft-sdk",
            "torch>=2.9",
            "torchvision >=0.24; sys_platform == 'linux'",
            "torch<3",
        ]
        .map(String::from)
        .into();
        assert_eq!(
            torch_overrides(&packages, &deps, &[]),
            ["torch>=2.9,<3", "torchvision>=0.24"]
        );
        let linux = Some("sys_platform == 'linux'".to_string());
        let releases = [
            ("torch".to_string(), "2.14.1".to_string(), linux),
            ("torch".to_string(), "2.15.0".to_string(), None),
        ];
        assert_eq!(
            torch_overrides(&packages, &deps, &releases),
            [
                "torch>=2.9,<3,==2.14.1 ; sys_platform == 'linux'",
                "torch>=2.9,<3,==2.15.0",
                "torchvision>=0.24"
            ]
        );
        let spec: Value = toml::from_str::<Table>("s = [{ index = \"pytorch\", marker = \"x\" }]")
            .unwrap()["s"]
            .clone();
        assert!(names_index(&spec, "pytorch") && !names_index(&spec, "other"));
    }
}

#[cfg(test)]
mod torch_choice_tests {
    use super::{Machine, build_line, no_cuda_build, pick_torch_index};
    use crate::host::Driver;

    /// As the built-in packs list them: CUDA 12.6 has the PyTorch release of the locks, CUDA 12.8 ends before it.
    const SETS: [&str; 4] = ["cu130", "cu126", "cu128", "cpu"];

    fn pick(driver: Option<u32>, cap: Option<(u32, u32)>) -> String {
        pick_torch_index(&SETS.map(String::from), driver, cap).unwrap_or_default()
    }

    #[test]
    fn the_setup_says_which_build_and_why() {
        let list = SETS.map(String::from);
        let machine = |driver: &str, card: Option<(&str, (u32, u32))>| Machine {
            driver: Driver::Found {
                major: driver.split('.').next().unwrap().parse().unwrap(),
                version: driver.into(),
            },
            card: card.map(|(name, cap)| (name.to_string(), cap)),
        };
        let line = |driver: &str, card| {
            let m = machine(driver, card);
            let chosen = pick_torch_index(&list, m.driver_major(), m.cap());
            build_line(&list, chosen.as_deref(), &m).unwrap_or_else(|| no_cuda_build(&list, &m))
        };
        let (old, mid, new) = (
            ("GTX 1080", (6, 1)),
            ("RTX 3070", (8, 6)),
            ("RTX 5070", (12, 0)),
        );
        assert_eq!(
            line("581.57", Some(mid)),
            "PyTorch build: CUDA 13.0. Your driver 581.57 supports it."
        );
        assert_eq!(
            line("566.36", Some(mid)),
            "PyTorch build: CUDA 12.6. RTX 3070 runs it with your driver 566.36. With driver 580 or newer it gets the newer CUDA 13.0 build: update the driver, then run the setup again."
        );
        // No advice where a driver changes nothing, or nobody knows.
        for driver in ["566.36", "581.57"] {
            assert_eq!(
                line(driver, Some(old)),
                "PyTorch build: CUDA 12.6. GTX 1080 needs this one: newer builds no longer run on it."
            );
        }
        assert_eq!(
            line("566.36", None),
            "PyTorch build: CUDA 12.6. Your card runs it with your driver 566.36."
        );
        assert!(
            line("572.16", Some(new)).starts_with("PyTorch build: CUDA 12.8. RTX 5070 runs it")
        );
        assert_eq!(
            line("566.36", Some(new)),
            "RTX 5070 needs NVIDIA driver 570 or newer, and 566.36 is installed: update the driver, then run the setup again."
        );
    }

    #[test]
    fn the_wheel_set_follows_driver_and_gpu_architecture() {
        assert_eq!(pick(Some(581), Some((8, 9))), "cu130");
        assert_eq!(pick(Some(575), Some((8, 9))), "cu126");
        assert_eq!(pick(Some(575), Some((12, 0))), "cu128");
        assert_eq!(pick(Some(565), Some((8, 6))), "cu126");
        assert_eq!(pick(Some(581), Some((7, 5))), "cu130");
        // Pascal and Volta: only the CUDA 12.6 build still has their kernels.
        assert_eq!(pick(Some(581), Some((6, 1))), "cu126");
        assert_eq!(pick(Some(581), Some((7, 0))), "cu126");
        // Blackwell needs 12.8 or newer.
        assert_eq!(pick(Some(581), Some((12, 0))), "cu130");
        assert_eq!(pick(Some(565), Some((12, 0))), "cpu");
        // Too old a driver for the build the GPU needs, no driver, or an unknown GPU.
        assert_eq!(pick(Some(555), Some((6, 1))), "cpu");
        assert_eq!(pick(None, Some((8, 9))), "cpu");
        assert_eq!(pick(Some(581), None), "cu130");
    }
}
