//! An environment with another PyTorch wheel set than the one its plugins' locks were made with.

use super::{
    EnvInfo, EnvManager, UvLocator,
    plan::{self, Fits, Pin, locked_pins, public, tests::checkout_plugins},
    project::{self, Locks},
    uv::Uv,
};
use graft_types::PluginManifest;
use serde_json::json;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
};

const CU130: &str = "https://download.pytorch.org/whl/cu130";
const PYPI: &str = "https://pypi.org/simple";
const LINUX_OR_WINDOWS: &str = "sys_platform == 'linux' or sys_platform == 'win32'";

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("graft-set-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A plugin whose lock has torch from the CUDA 13.0 set, which alone brings triton and cuda-bindings; and setuptools,
/// which torch and the plugin need. `also`: more direct dependencies of the lock.
fn plugin(dir: &Path, name: &str, sets: &[&str], also: &[&str]) -> (PluginManifest, PathBuf) {
    let root = dir.join(name);
    std::fs::create_dir_all(&root).unwrap();
    let text = format!(
        "[project]\nname = \"x\"\ndependencies = [\"torch>=2.9\", \"setuptools>=70\"]\n\
         [tool.uv.sources]\ntorch = [{{ index = \"pytorch-cu130\", marker = \"{LINUX_OR_WINDOWS}\" }}]\n\
         [[tool.uv.index]]\nname = \"pytorch-cu130\"\nurl = \"{CU130}\"\nexplicit = true\n"
    );
    std::fs::write(root.join("pyproject.toml"), text).unwrap();
    let list = |names: &[&str]| {
        let items: Vec<String> = names
            .iter()
            .map(|n| format!("{{ name = \"{n}\" }}"))
            .collect();
        items.join(", ")
    };
    let direct: Vec<&str> = ["torch", "setuptools"]
        .iter()
        .chain(also)
        .copied()
        .collect();
    let mut lock = format!(
        "version = 1\n[[package]]\nname = \"x\"\nversion = \"0.1.0\"\nsource = {{ editable = \".\" }}\ndependencies = [{}]\n",
        list(&direct)
    );
    for (name, version, registry, needs) in [
        (
            "torch",
            "2.14.1+cu130",
            CU130,
            &["triton", "cuda-bindings", "setuptools"][..],
        ),
        ("triton", "3.8.0", PYPI, &[]),
        ("cuda-bindings", "13.5.1", PYPI, &[]),
        ("setuptools", "84.2.1", PYPI, &[]),
    ] {
        lock += &format!(
            "[[package]]\nname = \"{name}\"\nversion = \"{version}\"\nsource = {{ registry = \"{registry}\" }}\ndependencies = [{}]\n",
            list(needs)
        );
    }
    std::fs::write(root.join("uv.lock"), lock).unwrap();
    let manifest = json!({
        "manifest_version": 1, "name": name, "version": "0.1.0", "title": name, "license": "",
        "sdk": ">=0.1, <0.2", "requires": {}, "nodes": [], "manifest_hash": "",
        "environment": {"kind": "python", "python": "3.13", "group": "torch", "torch": {"indexes": sets}}
    });
    (serde_json::from_value(manifest).unwrap(), root)
}

fn python_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../python")
}

/// The pins and the overrides of the generated project.
fn lists(env: &EnvInfo, set: &str, locks: Locks) -> (Vec<String>, Vec<String>) {
    let text = project::generate(env, &python_root(), Some(set), locks)
        .unwrap()
        .text;
    let doc: toml::Table = toml::from_str(&text).unwrap();
    let list = |key: &str| {
        let items = doc["tool"]["uv"].get(key).and_then(|v| v.as_array());
        let items = items.into_iter().flatten();
        items.map(|v| v.as_str().unwrap().to_string()).collect()
    };
    (
        list("constraint-dependencies"),
        list("override-dependencies"),
    )
}

#[test]
fn what_only_pytorch_asks_for_is_free_with_another_build_of_it() {
    let dir = scratch("pins");
    let group = |plugins: &[(PluginManifest, PathBuf)]| {
        plan::group(plugins, &dir, &Fits::new()).envs.remove(0)
    };
    let sets = ["cu130", "cu128", "cu126", "cpu"];
    let env = group(&[plugin(&dir, "acme.a", &sets, &[])]);
    let has = |pins: &[String], pin: &str| pins.iter().any(|p| p == pin);

    let (pins, overrides) = lists(&env, "cu126", Locks::Required);
    assert!(has(&pins, "setuptools==84.2.1"), "{pins:?}");
    for name in ["torch", "triton", "cuda-bindings"] {
        assert!(
            !pins.iter().any(|p| p.starts_with(name)),
            "{name}: {pins:?}"
        );
    }
    assert_eq!(overrides, ["torch>=2.9,==2.14.1"]);
    // PyTorch ended the CUDA 12.8 set with 2.11.0.
    assert_eq!(
        lists(&env, "cu128", Locks::Required).1,
        ["torch>=2.9,==2.11.0"]
    );
    // The second try: no version is required, and all of them are still where uv starts from.
    assert!(lists(&env, "cu128", Locks::Preferred).0.is_empty());
    let project = project::generate(&env, &python_root(), Some("cu128"), Locks::Preferred).unwrap();
    let wishes = project.wishes.unwrap();
    for (name, version) in [("triton", "3.8.0"), ("setuptools", "84.2.1")] {
        let entry = format!("name = \"{name}\"\nversion = \"{version}\"");
        assert!(wishes.contains(&entry), "{wishes}");
    }
    assert!(!wishes.contains("\"torch\""), "{wishes}");

    // A plugin that needs such a package itself keeps its version.
    let both = [
        plugin(&dir, "acme.a", &sets, &[]),
        plugin(&dir, "acme.b", &sets, &["triton"]),
    ];
    let (pins, _) = lists(&group(&both), "cu126", Locks::Required);
    assert!(
        has(&pins, "triton==3.8.0") && !has(&pins, "cuda-bindings==13.5.1"),
        "{pins:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// Nobody whose setup works gets a new one: the set of the locks gives the text it always gave, and an environment
/// another set was built for by an earlier version is taken as it is.
#[test]
fn a_built_environment_stays_what_it_was() {
    let data = scratch("stays");
    let plugins = checkout_plugins();
    for env in &plan::group(&plugins, &data, &Fits::new()).envs {
        let text = |set, locks| project::generate(env, &python_root(), Some(set), locks).unwrap();
        for locks in [Locks::Required, Locks::Preferred] {
            let now = text("cu130", locks);
            assert!(now.text == text("cu130", Locks::Before).text && now.wishes.is_none());
        }
    }
    let manager = EnvManager::new(UvLocator::default(), data.clone());
    let env = manager
        .plan(&plugins)
        .into_iter()
        .find(|e| e.group == "torch")
        .unwrap();
    std::fs::create_dir_all(env.python.parent().unwrap()).unwrap();
    std::fs::write(&env.python, "").unwrap();
    for (locks, text_is_current) in [
        (Locks::Required, true),
        (Locks::Before, true),
        (Locks::Preferred, false),
    ] {
        let text = project::generate(&env, &manager.python_root, Some("cpu"), locks)
            .unwrap()
            .text;
        let state = json!({"inputs_hash": super::inputs_hash(&text), "lock_hash": "l", "torch_index": "cpu"});
        std::fs::write(env.dir.join(super::STATE_FILE), state.to_string()).unwrap();
        let now = manager
            .plan(&plugins)
            .into_iter()
            .find(|e| e.id == env.id)
            .unwrap();
        assert_eq!(
            now.state == super::EnvState::Ready,
            text_is_current,
            "{locks:?}"
        );
    }
    let _ = std::fs::remove_dir_all(&data);
}

/// uv refuses the locked setuptools, with more lines than are kept, and takes the project without it.
#[cfg(unix)]
#[tokio::test]
async fn versions_that_do_not_fit_are_tried_once_more_as_preferences() {
    const UV: &str = r#"
case "$1" in
lock) cp uv.lock "$0.start"
  if grep -q "setuptools==84" pyproject.toml; then
    echo "error: No solution found when resolving dependencies" >&2
    i=0; while [ $i -lt 60 ]; do echo "         And because of reason $i, we can conclude that it does not go." >&2; i=$((i+1)); done
    exit 1
  fi
  echo lock > uv.lock ;;
sync) mkdir -p .venv/bin; echo > .venv/bin/python ;;
esac
exit 0"#;
    let dir = scratch("again");
    let uv = super::retry_tests::fake_uv(&dir, UV);
    let plugins = [plugin(&dir, "acme.a", &["cpu"], &[])];
    let locator = UvLocator { explicit: Some(uv) };
    let manager = EnvManager::new(locator, dir.join("data"));
    let (mut lines, mut progress) = (manager.subscribe(), manager.subscribe_progress());
    let env = manager.plan(&plugins).remove(0);
    let built = manager.ensure(&env.id).await.unwrap();
    assert_eq!(built.state, super::EnvState::Ready);
    let text = std::fs::read_to_string(built.dir.join("pyproject.toml")).unwrap();
    assert!(!text.contains("setuptools=="), "{text}");
    let start = std::fs::read_to_string(dir.join("uv.start")).unwrap();
    assert!(
        start.contains("name = \"setuptools\"\nversion = \"84.2.1\""),
        "{start}"
    );
    let mut said = Vec::new();
    while let Ok(e) = lines.try_recv() {
        assert_ne!(e.phase, "failed");
        said.extend(e.line);
    }
    assert!(
        said.iter().any(|l| l.contains("as preferences only")),
        "{said:?}"
    );
    while let Ok(p) = progress.try_recv() {
        assert_ne!(p.state, super::StepState::Failed, "{p:?}");
    }
    // The next start finds it ready.
    assert_eq!(manager.plan(&plugins)[0].state, super::EnvState::Ready);
    let _ = std::fs::remove_dir_all(&dir);
}

/// What a real uv answers, in the order a setup asks: the locked versions required, then preferred.
async fn resolve(
    manager: &EnvManager,
    env: &EnvInfo,
    set: &str,
) -> Result<(Locks, PathBuf), String> {
    let uv = Uv {
        exe: manager.uv_exe(&env.id).await.map_err(|e| e.to_string())?,
        vars: manager.uv_vars(&env.id, &env.python_version),
    };
    let mut said = String::new();
    for locks in [Locks::Required, Locks::Preferred] {
        let project = project::generate(env, &manager.python_root, Some(set), locks).unwrap();
        let dir = manager
            .data_dir
            .join("lock")
            .join(format!("{}-{set}-{locks:?}", env.id));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("pyproject.toml"), &project.text).unwrap();
        if let Some(wishes) = &project.wishes {
            std::fs::write(dir.join("uv.lock"), wishes).unwrap();
        }
        match uv.run(&["lock"], &dir, &|_| {}).await {
            Ok(()) => return Ok((locks, dir.join("uv.lock"))),
            Err(f) => said += &f.tail,
        }
    }
    Err(said)
}

/// Every wheel set a plugin lists can be installed, on Linux and on Windows: a real uv resolves the environments of the
/// built-in packs and the samples, and those of plugins with one of their own, for each set. Downloads package lists and
/// metadata only. CI runs it on both systems; here: `cargo test -p graft-workers --lib every_wheel_set -- --ignored`.
#[tokio::test]
#[ignore = "needs the network"]
async fn every_wheel_set_has_a_solution() {
    let data = scratch("real");
    let mut plugins = checkout_plugins();
    let compat = python_root().join("graft-worker/tests/compat");
    for name in ["graft_diarize", "graft_heic"] {
        let root = compat.join(name);
        let text = std::fs::read_to_string(root.join("graft-plugin.json")).unwrap();
        plugins.push((serde_json::from_str(&text).unwrap(), root));
    }
    let manager = EnvManager::new(UvLocator::from_env(), data.clone());
    let envs = manager.plan(&plugins);
    assert!(envs.iter().filter(|e| !e.torch_indexes.is_empty()).count() > 1);
    let mut wrong = Vec::new();
    for env in &envs {
        manager.allow_downloads(&env.id);
        let sets = match env.torch_indexes.as_slice() {
            [] => vec!["none".to_string()],
            sets => sets.to_vec(),
        };
        for set in &sets {
            let what = format!("{} with {set}", env.group);
            match resolve(&manager, env, set).await {
                Ok((locks, lock)) => wrong.extend(check(&what, env, set, locks, &lock)),
                Err(e) => wrong.push(format!("{what}: {e}")),
            }
        }
    }
    let _ = std::fs::remove_dir_all(&data);
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// What is wrong with a resolved lock: torch is not from the set, torchvision is not the one built for it, or a version is
/// another than the plugins' locks have although PyTorch does not ask for the package.
fn check(what: &str, env: &EnvInfo, set: &str, locks: Locks, lock: &Path) -> Vec<String> {
    let pins = locked_pins(lock).unwrap();
    let of = |name: &str| -> Option<&Pin> {
        let here =
            |p: &&Pin| p.name == name && (set == "none" || p.version.ends_with(&format!("+{set}")));
        pins.iter().find(here)
    };
    let (torch, vision) = (of("torch"), of("torchvision"));
    let shown = |p: Option<&Pin>| p.map_or("none".to_string(), |p| p.version.clone());
    let mut versions: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for p in &pins {
        versions
            .entry(&p.name)
            .or_default()
            .insert(public(&p.version));
    }
    let mut others = Vec::new();
    for pin in env
        .pins
        .list
        .iter()
        .filter(|p| env.pins.apart.contains(&p.name))
    {
        let (name, want) = (pin.name.as_str(), public(&pin.version));
        if let Some(have) = versions.get(name).filter(|have| !have.contains(want)) {
            others.push(format!("{name} {want} -> {have:?}"));
        }
    }
    println!(
        "{what} ({locks:?}): torch {}, torchvision {}, {} packages, others than locked: {others:?}",
        shown(torch),
        shown(vision),
        pins.len()
    );
    let mut wrong = Vec::new();
    if set != "none" && torch.is_none() {
        wrong.push(format!("{what}: no torch of this set"));
    }
    // torchvision 0.N is built for torch 2.(N - 15).
    if let (Some(torch), Some(vision)) = (torch, vision) {
        let minor = |p: &Pin| {
            p.version
                .split('.')
                .nth(1)
                .and_then(|n| n.parse::<u32>().ok())
        };
        if minor(torch).map(|n| n + 15) != minor(vision) {
            wrong.push(format!(
                "{what}: {} with torchvision {}",
                torch.version, vision.version
            ));
        }
    }
    let for_cuda_12 = set.starts_with("cu12");
    let expected = |o: &String| {
        o.starts_with("torch")
            || (locks == Locks::Preferred && o.starts_with("setuptools"))
            || (for_cuda_12 && o.starts_with("onnxruntime-gpu"))
    };
    // From 1.27 on it needs the libraries of CUDA 13, which this PyTorch does not bring.
    let onnx = pins.iter().find(|p| p.name == "onnxruntime-gpu");
    if for_cuda_12 && onnx.is_some_and(|p| !super::ranges::admits("<1.27", &p.version)) {
        wrong.push(format!("{what}: an onnxruntime-gpu for CUDA 13"));
    }
    wrong.extend(
        others
            .iter()
            .filter(|o| !expected(o))
            .map(|o| format!("{what}: {o}")),
    );
    wrong
}
