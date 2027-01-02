//! Which plugins share an environment, with which versions, and which are turned off.

use super::*;
use serde_json::json;

const PYPI: &str = "https://pypi.org/simple";

/// Plugin folders as their authors commit them: a manifest, a `pyproject.toml` and a `uv.lock`.
pub(crate) struct Folders {
    pub dir: PathBuf,
    pub plugins: Vec<(PluginManifest, PathBuf)>,
}

impl Drop for Folders {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

pub(crate) fn lock_text(pins: &[(&str, &str)]) -> String {
    let names: Vec<String> = pins
        .iter()
        .map(|(n, _)| format!("{{ name = \"{n}\" }}"))
        .collect();
    let mut text = format!(
        "version = 1\n[[package]]\nname = \"root\"\nversion = \"0.1.0\"\nsource = {{ editable = \".\" }}\ndependencies = [{}]\n",
        names.join(", ")
    );
    for (name, version) in pins {
        text += &format!(
            "[[package]]\nname = \"{name}\"\nversion = \"{version}\"\nsource = {{ registry = \"{PYPI}\" }}\n"
        );
    }
    text
}

impl Folders {
    pub fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("graft-plan-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self {
            dir,
            plugins: Vec::new(),
        }
    }

    /// `group` empty: a plugin without a Python side.
    pub fn add(
        mut self,
        name: &str,
        group: &str,
        requires: &[&str],
        needs: &[&str],
        pins: &[(&str, &str)],
    ) -> Self {
        let root = self.dir.join(name);
        std::fs::create_dir_all(&root).unwrap();
        let requires: BTreeMap<&str, &str> = requires.iter().map(|r| (*r, "^0.1")).collect();
        let mut manifest = json!({
            "manifest_version": 1, "name": name, "version": "0.1.0", "title": name, "license": "",
            "sdk": ">=0.1, <0.2", "requires": requires, "nodes": [], "manifest_hash": ""
        });
        if !group.is_empty() {
            manifest["environment"] = json!({"kind": "python", "python": "3.13", "group": group});
            std::fs::write(
                root.join("pyproject.toml"),
                format!("[project]\nname = \"x\"\ndependencies = {needs:?}\n"),
            )
            .unwrap();
            std::fs::write(root.join("uv.lock"), lock_text(pins)).unwrap();
        }
        self.plugins
            .push((serde_json::from_value(manifest).unwrap(), root));
        self
    }

    /// Graft's core pack with torch 2.9.1 and numpy 2.3.0.
    pub fn with_core(name: &str) -> Self {
        Self::new(name).add(
            "graft.core",
            "torch",
            &[],
            &["torch>=2.9", "numpy>=2.2"],
            &[("torch", "2.9.1"), ("numpy", "2.3.0")],
        )
    }

    fn append(&self, plugin: &str, text: &str) {
        let file = self.dir.join(plugin).join("pyproject.toml");
        let old = std::fs::read_to_string(&file).unwrap();
        std::fs::write(file, old + text).unwrap();
    }

    fn plan(&self) -> Plan {
        self.plan_with(&Fits::new())
    }

    fn plan_with(&self, fits: &Fits) -> Plan {
        group(&self.plugins, &self.dir, fits)
    }
}

/// The plugins of every environment, sorted.
fn shared(plan: &Plan) -> Vec<String> {
    let mut out: Vec<String> = plan
        .envs
        .iter()
        .map(|e| {
            let names: Vec<&str> = e.plugins.iter().map(|p| p.name.as_str()).collect();
            names.join(" ")
        })
        .collect();
    out.sort();
    out
}

/// `torch==2.9.1` and so on, of the environment `plugin` is in.
fn versions(plan: &Plan, plugin: &str) -> Vec<String> {
    let has = |e: &&EnvInfo| e.plugins.iter().any(|p| p.name == plugin);
    let env = plan.envs.iter().find(has).expect("planned");
    let mut out: Vec<String> = env.pins.list.iter().map(Pin::requirement).collect();
    out.sort();
    out
}

/// The break this rule ends: one other version in the lock moved a plugin away from the toolkit it imports.
#[test]
fn a_plugin_that_uses_the_toolkit_stays_beside_it_whatever_its_lock_says() {
    let dir = Folders::with_core("toolkit").add(
        "acme.depth",
        "torch",
        &["graft.core"],
        &["torch>=2.8", "einops>=0.8"],
        &[("torch", "2.8.0"), ("einops", "0.8.1"), ("numpy", "2.2.6")],
    );
    let plan = dir.plan();
    assert_eq!(shared(&plan), ["graft.core acme.depth"]);
    assert_eq!(plan.off, []);
    // Graft's versions, and from the plugin's lock what Graft does not have.
    assert_eq!(
        versions(&plan, "acme.depth"),
        ["einops==0.8.1", "numpy==2.3.0", "torch==2.9.1"]
    );
}

#[test]
fn the_plugin_takes_the_group_and_python_of_what_it_builds_on() {
    let mut dir =
        Folders::with_core("group").add("acme.own", "acme.own", &["graft.core"], &[], &[]);
    let environment = dir.plugins[1].0.environment.as_mut().unwrap();
    environment.python = Some("3.12".into());
    let plan = dir.plan();
    assert_eq!(shared(&plan), ["graft.core acme.own"]);
    let env = &plan.envs[0];
    assert_eq!(
        (env.group.as_str(), env.python_version.as_str()),
        ("torch", "3.13")
    );
}

#[test]
fn a_range_without_grafts_version_turns_the_plugin_off_and_says_why() {
    let dir = Folders::with_core("range")
        .add(
            "acme.old",
            "torch",
            &["graft.core"],
            &["torch>=2.7,<2.9"],
            &[("torch", "2.8.0")],
        )
        .add("acme.user", "torch", &["acme.old"], &[], &[])
        .add("acme.fine", "torch", &["graft.core"], &["torch<3"], &[]);
    let plan = dir.plan();
    assert_eq!(shared(&plan), ["graft.core acme.fine"]);
    let reason = "it needs torch >=2.7,<2.9, and Graft has torch 2.9.1. Look for a newer version of acme.old. \
                  Its author can test with torch 2.9.1 and allow it in [project].dependencies.";
    // The registry turns acme.user off with it.
    assert_eq!(plan.off, [("acme.old".to_string(), reason.to_string())]);
}

#[test]
fn another_python_and_a_copy_of_its_own_are_reasons_too() {
    let dir = Folders::with_core("own")
        .add("acme.python", "torch", &["graft.core"], &[], &[])
        .add("acme.fork", "torch", &["graft.core"], &["torch"], &[])
        .add("acme.patch", "torch", &["graft.core"], &[], &[]);
    dir.append("acme.python", "requires-python = \">=3.14\"\n");
    dir.append("acme.patch", "requires-python = \">=3.13.2,<3.14\"\n");
    dir.append(
        "acme.fork",
        "[tool.uv.sources]\ntorch = { git = \"https://example.org/torch\" }\n",
    );
    let plan = dir.plan();
    assert_eq!(shared(&plan), ["graft.core acme.patch"]);
    let said = |plugin: &str| &plan.off.iter().find(|(n, _)| n == plugin).unwrap().1;
    assert!(
        said("acme.python")
            .starts_with("it needs Python >=3.14, and Graft runs with Python 3.13. "),
        "{:?}",
        plan.off
    );
    assert!(
        said("acme.fork").starts_with("it brings a torch of its own, and Graft has torch 2.9.1. "),
        "{:?}",
        plan.off
    );
}

#[test]
fn a_plugin_that_requires_nothing_still_gets_its_own_environment() {
    let dir = Folders::with_core("split")
        .add(
            "acme.alone",
            "torch",
            &[],
            &["torch"],
            &[("torch", "2.8.0")],
        )
        .add(
            "acme.agrees",
            "torch",
            &[],
            &["torch"],
            &[("torch", "2.9.1")],
        )
        .add(
            "acme.group",
            "acme.group",
            &[],
            &["torch"],
            &[("torch", "2.9.1")],
        );
    let plan = dir.plan();
    assert_eq!(
        shared(&plan),
        ["acme.alone", "acme.group", "graft.core acme.agrees"]
    );
    assert_eq!(versions(&plan, "acme.alone"), ["torch==2.8.0"]);
    let notes: Vec<&String> = plan.envs.iter().flat_map(|e| &e.notes).collect();
    assert_eq!(
        notes,
        [
            "acme.alone has its own environment: it locks torch 2.8.0 where group 'torch' (graft.core) locks 2.9.1"
        ]
    );
}

#[test]
fn two_plugins_that_pin_differently_get_a_version_both_take() {
    let two = |name: &str, first: &str, second: &str| {
        Folders::with_core(name)
            .add(
                "acme.a",
                "torch",
                &["graft.core"],
                &[first],
                &[("scipy", "1.14.0")],
            )
            .add(
                "acme.b",
                "torch",
                &["graft.core"],
                &[second],
                &[("scipy", "1.16.0")],
            )
            .plan()
    };
    // Both take 1.14.0: the first by name has its way.
    let plan = two("both", "scipy>=1.13", "scipy>=1.14");
    assert_eq!(plan.off, []);
    assert!(versions(&plan, "acme.b").contains(&"scipy==1.14.0".to_string()));
    // Only 1.16.0 suits both.
    let plan = two("second", "scipy>=1.13", "scipy>=1.15");
    assert_eq!(shared(&plan), ["graft.core acme.a acme.b"]);
    assert!(versions(&plan, "acme.a").contains(&"scipy==1.16.0".to_string()));
    // Nothing does.
    let plan = two("none", "scipy<1.15", "scipy>=1.15");
    assert_eq!(shared(&plan), ["graft.core acme.a"]);
    assert!(
        plan.off[0].1.starts_with(
            "it needs scipy >=1.15, and acme.a, which runs beside it, has scipy 1.14.0. Look for"
        ),
        "{:?}",
        plan.off
    );
}

/// One that can be elsewhere takes no place from one that cannot.
#[test]
fn a_plugin_that_requires_nothing_gives_way_to_one_that_builds_on_graft() {
    let dir = Folders::with_core("way")
        .add(
            "acme.alone",
            "torch",
            &[],
            &["scipy"],
            &[("scipy", "1.14.0")],
        )
        .add(
            "acme.depth",
            "torch",
            &["graft.core"],
            &["scipy>=1.15"],
            &[("scipy", "1.16.0")],
        );
    let plan = dir.plan();
    assert_eq!(shared(&plan), ["acme.alone", "graft.core acme.depth"]);
}

#[test]
fn chains_circles_and_plugins_of_graphs_lead_to_one_environment() {
    let dir = Folders::with_core("chain")
        .add("acme.a", "a", &["acme.b"], &[], &[("numpy", "2.2.0")])
        .add("acme.b", "b", &["acme.c"], &[], &[])
        .add("acme.c", "c", &["graft.core"], &[], &[]);
    assert_eq!(shared(&dir.plan()), ["graft.core acme.a acme.b acme.c"]);

    let dir = Folders::with_core("circle")
        .add("acme.a", "a", &["acme.b"], &[], &[("numpy", "2.2.0")])
        .add("acme.b", "b", &["acme.a"], &[], &[])
        .add(
            "acme.x",
            "x",
            &["acme.y", "graft.core"],
            &[],
            &[("numpy", "2.2.0")],
        )
        .add("acme.y", "y", &["acme.x"], &[], &[]);
    assert_eq!(
        shared(&dir.plan()),
        ["acme.b acme.a", "graft.core acme.x acme.y"]
            .map(|s| s.replace("acme.b acme.a", "acme.a acme.b"))
    );

    let dir = Folders::with_core("graphs")
        .add("acme.graphs", "", &["graft.core"], &[], &[])
        .add(
            "acme.user",
            "user",
            &["acme.graphs"],
            &[],
            &[("numpy", "2.2.0")],
        );
    assert_eq!(shared(&dir.plan()), ["graft.core acme.user"]);
}

#[test]
fn a_plugin_on_two_others_brings_them_together_or_is_turned_off() {
    let with = |name: &str, needs: &str| {
        Folders::with_core(name)
            .add("acme.base", "base", &[], &[needs], &[("numpy", "2.2.6")])
            .add("acme.user", "user", &["acme.base", "graft.core"], &[], &[])
            .plan()
    };
    let plan = with("merge", "numpy>=2");
    assert_eq!(shared(&plan), ["graft.core acme.base acme.user"]);
    assert_eq!(
        versions(&plan, "acme.base"),
        ["numpy==2.3.0", "torch==2.9.1"]
    );
    // acme.base runs alone as it always did; only the plugin that wants both cannot.
    let plan = with("apart", "numpy<2.3");
    assert_eq!(shared(&plan), ["acme.base", "graft.core"]);
    assert_eq!(plan.off.len(), 1);
    assert!(
        plan.off[0].0 == "acme.user"
            && plan.off[0].1.starts_with("it builds on acme.base, which cannot run in one environment with Graft: it needs numpy <2.3, and Graft has numpy 2.3.0."),
        "{:?}",
        plan.off
    );
}

/// The packs of this checkout and both sample plugins.
pub(crate) fn checkout_plugins() -> Vec<(PluginManifest, PathBuf)> {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut plugins = Vec::new();
    for dir in ["python/plugins", "examples/plugins"] {
        for entry in std::fs::read_dir(repo.join(dir)).unwrap() {
            let root = entry.unwrap().path();
            if let Ok(text) = std::fs::read_to_string(root.join("graft-plugin.json")) {
                plugins.push((serde_json::from_str(&text).unwrap(), root));
            }
        }
    }
    assert!(plugins.len() > 10);
    plugins
}

/// The packs of this checkout and both sample plugins share one environment, whose name is made of theirs as before; only
/// graft.sand3d has one of its own (bpy and no torch), built on demand.
#[test]
fn the_packs_and_the_samples_share_one_environment() {
    let plan = group(&checkout_plugins(), Path::new("data"), &Fits::new());
    assert_eq!(plan.off, []);
    assert_eq!(plan.envs.len(), 2, "{:?}", shared(&plan));
    let (sand3d, torch): (Vec<&EnvInfo>, Vec<&EnvInfo>) =
        plan.envs.iter().partition(|e| e.group == "sand3d");
    let names: Vec<&str> = sand3d[0].plugins.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(names, ["graft.sand3d"]);
    assert_eq!(
        sand3d[0].on_demand.as_ref().map(|d| d.package.as_str()),
        Some("bpy")
    );
    assert!(sand3d[0].pins.list.iter().any(|p| p.name == "bpy"));
    assert!(!sand3d[0].pins.list.iter().any(|p| p.name == "torch"));
    let env = torch[0];
    assert!(env.on_demand.is_none());
    assert!(
        !env.pins
            .list
            .iter()
            .any(|p| p.name == "bpy" || p.name == "sand3d")
    );
    let names: Vec<&str> = env.plugins.iter().map(|p| p.name.as_str()).collect();
    let mut sorted = names.clone();
    sorted.sort_by_key(|n| (!n.starts_with("graft."), n.to_string()));
    assert_eq!(names, sorted);
    let key = format!("Python|torch|3.13|{}", names.join(","));
    assert_eq!(env.id.0, blake3::hash(key.as_bytes()).to_hex()[..8]);
}

/// bpy is downloaded only for a user who wants Sand3D: the first-run setup (and `graft env sync` without a name) never lists
/// graft.sand3d's environment, and building that one names bpy, its size and its licence first.
#[tokio::test]
async fn the_first_run_setup_never_lists_bpy_and_the_sand3d_environment_asks_first() {
    let data = std::env::temp_dir().join(format!("graft-on-demand-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&data);
    let manager = crate::env::EnvManager::new(crate::env::UvLocator::default(), data.clone());
    let envs = manager.plan(&checkout_plugins());
    let has = |e: &&EnvInfo| e.plugins.iter().any(|p| p.name == "graft.sand3d");
    let sand3d = envs.iter().find(has).expect("planned").id.clone();
    assert!(manager.is_on_demand(&sand3d));
    for env in envs.iter().filter(|e| e.id != sand3d) {
        assert!(!manager.is_on_demand(&env.id));
        assert!(
            !env.pins
                .list
                .iter()
                .any(|p| p.name == "bpy" || p.name == "sand3d")
        );
    }
    let first = manager.setup_plan(false, None).await;
    assert!(!first.envs.contains(&sand3d), "{:?}", first.envs);
    assert!(!first.envs.is_empty());
    assert!(
        !first.warnings.iter().any(|w| w.contains("bpy")),
        "{:?}",
        first.warnings
    );
    let packages = first
        .steps
        .iter()
        .find(|s| s.key == crate::env::StepKey::Packages)
        .unwrap();
    assert!(
        !packages.detail.contains("graft.sand3d"),
        "{}",
        packages.detail
    );
    assert!(first.notes.iter().any(|n| n
        == "graft.sand3d is set up when a workflow uses it, or by `graft env sync graft.sand3d`"));
    let question = manager.on_demand_question(&sand3d).unwrap();
    // The bpy wheel of this platform, as the pack's lock lists it.
    let bytes: u64 = if cfg!(windows) {
        339_474_748
    } else if cfg!(target_os = "macos") {
        245_209_962
    } else {
        402_861_846
    };
    let size = graft_types::fs_util::size_label(bytes);
    assert_eq!(
        question,
        format!(
            "graft.sand3d needs bpy 5.2.5 (Blender as a Python module, which Sand3D programs run on, {size} to download, \
             licence GPL-3.0). It is downloaded only for the workflows that use graft.sand3d, into an environment of its own."
        )
    );
    let asked = manager
        .setup_plan(false, Some(std::slice::from_ref(&sand3d)))
        .await;
    assert_eq!(asked.envs, [sand3d.clone()]);
    assert_eq!(asked.warnings, [question.clone()]);
    // A run that waits for it: the first-run environments and it, with its question.
    let with = manager
        .setup_plan_with(false, std::slice::from_ref(&sand3d))
        .await;
    assert_eq!(with.envs.len(), first.envs.len() + 1);
    assert!(with.warnings.contains(&question));
    let _ = std::fs::remove_dir_all(&data);
}

/// The question before a run is one text of the plan and the question: when the environment already holds bpy, neither
/// names a download.
#[tokio::test]
async fn the_question_never_names_a_download_the_plan_does_not_count() {
    let data = std::env::temp_dir().join(format!("graft-on-demand-held-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&data);
    let manager = crate::env::EnvManager::new(crate::env::UvLocator::default(), data.clone());
    let envs = manager.plan(&checkout_plugins());
    let has = |e: &&EnvInfo| e.plugins.iter().any(|p| p.name == "graft.sand3d");
    let env = envs.iter().find(has).expect("planned").clone();
    let only = std::slice::from_ref(&env.id);
    let before = manager.setup_plan(false, Some(only)).await;
    assert!(
        before.download_label().contains("to download"),
        "{}",
        before.download_label()
    );
    // A working `.venv` that holds every locked package, while the environment is to be built anew.
    let site = if cfg!(windows) {
        env.dir.join(".venv/Lib/site-packages")
    } else {
        let lib = format!(".venv/lib/python{}/site-packages", env.python_version);
        env.dir.join(lib)
    };
    let locked = crate::env::sizes::lock_packages(&env.plugins[0].lock, &env.python_version);
    for p in &locked {
        let info = format!("{}-{}.dist-info", p.name.replace('-', "_"), p.version);
        std::fs::create_dir_all(site.join(info)).unwrap();
    }
    std::fs::create_dir_all(env.python.parent().unwrap()).unwrap();
    std::fs::write(&env.python, "").unwrap();
    let home = data.join("py/cpython/bin");
    std::fs::create_dir_all(&home).unwrap();
    let cfg = format!("home = {}\n", home.display());
    std::fs::write(env.dir.join(".venv/pyvenv.cfg"), cfg).unwrap();
    let bpy = locked.iter().find(|p| p.name == "bpy").unwrap();
    let after = manager.setup_plan(false, Some(only)).await;
    assert!(after.download_bytes + bpy.bytes.unwrap() <= before.download_bytes);
    let question = manager.on_demand_question(&env.id).unwrap();
    assert!(question.contains("already downloaded"), "{question}");
    assert!(!question.contains("to download"), "{question}");
    // Sizes that are not known are not nothing.
    let unknown = crate::env::SetupPlan::default();
    assert!(unknown.download_label().contains("not known"));
    let _ = std::fs::remove_dir_all(&data);
}

/// The plan names what will really be fetched: everything with an empty cache; less by exactly what uv's cache holds
/// unpacked for this system and Python, or the environment's own working `.venv` holds. Nothing else counts.
#[tokio::test]
async fn the_plan_counts_what_will_really_be_downloaded() {
    let data = std::env::temp_dir().join(format!("graft-plan-sizes-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&data);
    let manager = crate::env::EnvManager::new(crate::env::UvLocator::default(), data.clone());
    let envs = manager.plan(&checkout_plugins());
    let torch = envs
        .iter()
        .find(|e| e.plugins.iter().any(|p| p.name == "graft.core"))
        .expect("planned")
        .clone();
    let only = std::slice::from_ref(&torch.id);
    let download = || async { manager.setup_plan(false, Some(only)).await.download_bytes };
    let empty = download().await;

    let core = (torch.plugins.iter())
        .find(|p| p.name == "graft.core")
        .unwrap();
    let locked = crate::env::sizes::lock_packages(&core.lock, &torch.python_version);
    let named = |n: &str| locked.iter().find(|p| p.name == n).unwrap().clone();
    let (st, np) = (named("safetensors"), named("numpy"));
    let (st_bytes, np_bytes) = (st.bytes.unwrap(), np.bytes.unwrap());
    // An unpacked wheel as uv keeps it: `wheels-vN/pypi/<name>/<version>-<hash>/<name>.dist-info/WHEEL`.
    let unpacked = |bucket: &str, name: &str, version: &str, tag: &str| {
        let dir = data
            .join("uvc")
            .join(bucket)
            .join("pypi")
            .join(name)
            .join(format!("{version}-0123456789abcdef"));
        let info = dir.join(format!("{name}-{version}.dist-info"));
        std::fs::create_dir_all(&info).unwrap();
        std::fs::write(
            info.join("WHEEL"),
            format!("Wheel-Version: 1.0\nTag: {tag}\n"),
        )
        .unwrap();
    };
    // What uv will not use: an older uv's folder, another Python's wheel, metadata alone, an emptied archive.
    unpacked("wheels-v1", "numpy", &np.version, "py3-none-any");
    unpacked("wheels-v8", "numpy", &np.version, "cp310-cp310-any");
    let pkg = data.join("uvc/wheels-v8/pypi/numpy");
    std::fs::write(pkg.join(format!("{}-x.msgpack", np.version)), "m").unwrap();
    std::fs::create_dir_all(pkg.join(format!("{}-emptied", np.version))).unwrap();
    assert_eq!(download().await, empty);
    // Partly filled: one wheel is there.
    unpacked("wheels-v8", "safetensors", &st.version, "py3-none-any");
    assert_eq!(download().await, empty - st_bytes);
    unpacked("wheels-v8", "numpy", &np.version, "py3-none-any");
    assert_eq!(download().await, empty - st_bytes - np_bytes);

    // Installed in the environment: counts only while uv keeps the `.venv`, which needs one of Graft's own Pythons.
    std::fs::remove_dir_all(data.join("uvc")).unwrap();
    let site = if cfg!(windows) {
        torch.dir.join(".venv/Lib/site-packages")
    } else {
        torch.dir.join(format!(
            ".venv/lib/python{}/site-packages",
            torch.python_version
        ))
    };
    std::fs::create_dir_all(site.join(format!("numpy-{}.dist-info", np.version))).unwrap();
    assert_eq!(download().await, empty);
    std::fs::create_dir_all(torch.python.parent().unwrap()).unwrap();
    std::fs::write(&torch.python, "").unwrap();
    // As `graft-env` writes it, with `home` the folder of the interpreter the `.venv` was made from.
    let home = |dir: std::path::PathBuf| {
        std::fs::create_dir_all(&dir).unwrap();
        let cfg = format!("home = {}\nimplementation = CPython\n", dir.display());
        std::fs::write(torch.dir.join(".venv/pyvenv.cfg"), cfg).unwrap();
    };
    // A copied or moved data folder: the interpreter is another folder's, and uv makes the `.venv` anew.
    std::fs::create_dir_all(data.join("py")).unwrap();
    home(data.with_extension("elsewhere").join("py/cpython/bin"));
    assert_eq!(download().await, empty);
    home(data.join("py/cpython/bin"));
    assert_eq!(download().await, empty - np_bytes);
    let _ = std::fs::remove_dir_all(data.with_extension("elsewhere"));
    let _ = std::fs::remove_dir_all(&data);
}

#[test]
fn what_a_build_found_out_counts_until_something_changes() {
    let mut dir = Folders::with_core("fits").add(
        "acme.depth",
        "torch",
        &["graft.core"],
        &["scipy>=1.13"],
        &[("scipy", "1.14.0")],
    );
    let key = dir.plan().keys["acme.depth"].clone();
    let fits = |fit| Fits::from([("acme.depth".to_string(), (key.clone(), fit))]);
    // Its locked versions did not go with Graft's: only its ranges count.
    let plan = dir.plan_with(&fits(Fit::Ranges));
    assert_eq!(
        versions(&plan, "acme.depth"),
        ["numpy==2.3.0", "torch==2.9.1"]
    );
    let none = fits(Fit::None("scipy 1.14.0 depends on numpy<2.3.".into()));
    let plan = dir.plan_with(&none);
    assert_eq!(shared(&plan), ["graft.core"]);
    assert!(
        plan.off[0].1.starts_with("its packages and those of Graft have no versions that go together: scipy 1.14.0 depends on numpy<2.3. Look for"),
        "{:?}",
        plan.off
    );
    // A new version of the plugin is tried again.
    let root = dir.plugins.pop().unwrap().1;
    std::fs::write(root.join("uv.lock"), lock_text(&[("scipy", "1.16.0")])).unwrap();
    let dir = dir.add(
        "acme.depth",
        "torch",
        &["graft.core"],
        &["scipy>=1.13"],
        &[("scipy", "1.16.0")],
    );
    assert_eq!(shared(&dir.plan_with(&none)), ["graft.core acme.depth"]);
}

/// uv links the files of an environment to those in its cache where the disk can: they take no space of their own.
#[tokio::test]
async fn an_environment_needs_room_of_its_own_only_where_it_cannot_share_the_cache() {
    let data = std::env::temp_dir().join(format!("graft-shared-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&data);
    std::fs::create_dir_all(&data).unwrap();
    let plan = async |link: fn(&Path, &Path) -> std::io::Result<()>| {
        let mut manager =
            crate::env::EnvManager::new(crate::env::UvLocator::default(), data.clone());
        manager.link = link;
        manager.plan(&checkout_plugins());
        manager.setup_plan(false, None).await
    };
    let shared = plan(|from, to| std::fs::hard_link(from, to)).await;
    let apart = plan(|_, _| Err(std::io::ErrorKind::CrossesDevices.into())).await;
    let bytes = |key| shared.step(key).map_or(0, |s| s.bytes);
    let installed = bytes(crate::env::StepKey::Torch) + bytes(crate::env::StepKey::Packages);
    assert!(installed > 0);
    assert_eq!(shared.disk_needed, shared.download_bytes * 2 + (2 << 30));
    assert_eq!(apart.disk_needed, shared.disk_needed + installed * 2);
    // Nothing of the trial is left.
    let left: Vec<_> = std::fs::read_dir(&data).unwrap().flatten().collect();
    assert!(left.is_empty(), "{left:?}");
    std::fs::remove_dir_all(&data).unwrap();
}
