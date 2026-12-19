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

/// The packs of this checkout and both sample plugins share one environment, whose name is made of theirs as before.
#[test]
fn the_packs_and_the_samples_share_one_environment() {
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
    let plan = group(&plugins, Path::new("data"), &Fits::new());
    assert_eq!(plan.off, []);
    assert_eq!(plan.envs.len(), 1, "{:?}", shared(&plan));
    let env = &plan.envs[0];
    let names: Vec<&str> = env.plugins.iter().map(|p| p.name.as_str()).collect();
    let mut sorted = names.clone();
    sorted.sort_by_key(|n| (!n.starts_with("graft."), n.to_string()));
    assert_eq!(names, sorted);
    let key = format!("Python|torch|3.13|{}", names.join(","));
    assert_eq!(env.id.0, blake3::hash(key.as_bytes()).to_hex()[..8]);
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
