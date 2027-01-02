//! What was made is kept, and what was made before is not taken for it: saved files, the disk cache, sent requests.

use crate::{
    CacheMode, Holding, JobId, JobSnapshot, JobSpec, JobStatus, NodeRunState, OutputRecord,
    Runtime,
    holding::tests::{Bench, graph, own, plugin, t},
    storage::{
        StorageLimits,
        tests::{files_spec, folder, node, plan, runtime},
    },
};
use graft_compile::{ModelResolver, Plan, ResolvedModel};
use graft_std::{NodeError, RValue, RustNode};
use graft_types::{CachePolicy, ConstValue, FileRef, ModelRef, NodeSpec, PortName, Sha256};
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    sync::{
        LazyLock, Mutex,
        atomic::{AtomicUsize, Ordering::SeqCst},
        mpsc,
    },
    time::{Duration, Instant},
};

const PLENTY: StorageLimits = StorageLimits {
    temp: 1 << 40,
    cache: 1 << 40,
    keep_free: 0,
};

/// A model file whose content is told by one digit.
struct Installed(char);

impl ModelResolver for Installed {
    fn resolve(&self, _: &ModelRef) -> Option<ResolvedModel> {
        let hash: String = std::iter::repeat_n(self.0, 64).collect();
        Some(ResolvedModel {
            sha256: Sha256::new(hash),
            size: 1,
            arch: None,
            path: PathBuf::from("model"),
            capabilities: Vec::new(),
        })
    }
}

/// A pack that makes: `Make` a value, `Load` one out of a model file.
fn maker() -> graft_types::PluginManifest {
    let spec = |id: &str, inputs: Value, by: Value| {
        json!({"id": id, "version": "1.0", "title": id, "category": "t", "inputs": inputs,
            "outputs": [{"name": "out", "ty": "Int"}], "implementations": [by]})
    };
    let seed = json!([{"name": "seed", "ty": "Seed", "optional": true}]);
    let model = json!([{"name": "model", "ty": "ModelFile<lora>"}]);
    let make = spec("Make", seed, json!({"worker": "python", "entry": "t:run"}));
    let load = spec("Load", model, json!({"worker": "rust", "entry": "t.load"}));
    plugin("acme.up", vec![make, load])
}

/// A pack that saves, like the Saves of Graft: no cache.
fn keeper() -> graft_types::PluginManifest {
    let inputs =
        json!([{"name": "after", "ty": "Int"}, {"name": "seed", "ty": "Seed", "optional": true}]);
    let save = json!({"id": "Save", "version": "1.0", "title": "Save", "category": "t", "inputs": inputs,
        "outputs": [{"name": "out", "ty": "Int"}], "output_node": true, "cache": "none",
        "implementations": [{"worker": "python", "entry": "t:run"}]});
    plugin("acme.keep", vec![save])
}

fn save(after: &str) -> Value {
    json!({"type": "acme.keep@1.0/Save", "inputs": {"after": {"from": after}}})
}

static LOAD: LazyLock<RustNode> = LazyLock::new(|| {
    rust_node(|_, _| {
        let one = RValue::Const(ConstValue::Int(1));
        Ok([(PortName::new("out"), one)].into())
    })
});

fn bench(name: &str) -> Bench {
    let bench = Bench::new(
        name,
        vec![own(), graft_std::std_manifest(), maker(), keeper()],
    );
    (bench.rt).set_rust_nodes(|entry| (entry == "t.load").then(|| &*LOAD));
    bench
}

fn make(seed: u64) -> Value {
    json!({"type": "acme.up@1.0/Make", "inputs": {"seed": {"value": {"mode": "fixed", "value": seed}}}})
}

fn load(model: Value) -> Value {
    json!({"type": "acme.up@1.0/Load", "inputs": {"model": model}})
}

fn lora() -> Value {
    json!({"value": {"name": "a.safetensors", "kind": "lora"}})
}

/// A body for a region.
fn body(inputs: Value, outputs: Value, nodes: Value) -> Value {
    json!({"title": "Body", "inputs": inputs, "outputs": outputs, "nodes": nodes})
}

fn region(kind: &str, props: Value, inputs: Value) -> Value {
    json!({"type": format!("graft.flow@1.0/{kind}"), "props": props, "inputs": inputs})
}

/// The Saves among the nodes the worker ran.
fn saves(bench: &Bench) -> usize {
    let ran = bench.ran();
    ran.iter().filter(|p| p.contains("save")).count()
}

async fn saved(bench: &Bench, doc: &Value, models: &dyn ModelResolver, code: &str) -> usize {
    let plan = bench.plan_with(doc, models, &[("acme.up", code)]);
    bench.run_plan(plan, Holding::default()).await;
    saves(bench)
}

/// A Save at the top and one in every kind of region, each behind a node of another pack.
fn everywhere() -> Vec<(&'static str, usize, Value)> {
    let x = json!({"name": "x", "type": "Int"});
    let gives = json!({"name": "out", "type": "Int", "from": "save:out"});
    let state = json!({"name": "state_x", "type": "Int"});
    let next = json!({"name": "state_x", "type": "Int", "from": "work:out"});
    let accept = json!({"name": "accept", "type": "Bool", "from": "yes:result"});
    let (attempt, seed) = (
        json!({"name": "attempt", "type": "Int"}),
        json!({"name": "seed", "type": "Seed"}),
    );
    let one = json!({"value": 1});
    let yes = json!({"type": "graft.std@1.0/Compare", "inputs": {"op": {"value": "eq"}, "a": one, "b": one}});
    let bodies = json!({
        "plain": body(json!([x]), json!([gives]), json!({"save": save("$in:x")})),
        "turn": body(json!([state]), json!([next]), json!({"work": t("Work", "$in:state_x"), "save": save("work:out")})),
        "try": body(json!([x, attempt, seed]), json!([gives, accept]), json!({"save": save("$in:x"), "yes": yes})),
    });
    let list = json!({"type": "graft.std@1.0/MakeList", "inputs": {"items.0": {"from": "a:out"}, "items.1": {"from": "b:out"}}});
    let a = json!({"from": "a:out"});
    let branches = json!({"then": "plain", "else": "plain"});
    let doc = |nodes: Value| graph(nodes, bodies.clone());
    vec![
        (
            "top",
            1,
            doc(json!({"a": make(1), "mid": t("Work", "a:out"), "save": save("mid:out")})),
        ),
        (
            "lifted",
            2,
            doc(json!({"a": make(1), "b": make(2), "list": list, "save": save("list:list")})),
        ),
        (
            "map",
            2,
            doc(json!({"a": make(1), "b": make(2), "list": list,
                "map": region("Map", json!({"body": "plain", "over": ["x"]}), json!({"x": {"from": "list:list"}})),
                "show": t("Show", "map:out")})),
        ),
        (
            "if",
            1,
            doc(json!({"a": make(1), "cond": t("Yes", ""),
                "if": region("If", branches, json!({"cond": {"from": "cond:out"}, "x": a})),
                "show": t("Show", "if:out")})),
        ),
        (
            "loop",
            2,
            doc(json!({"a": make(1),
                "loop": region("Loop", json!({"body": "turn"}), json!({"count": {"value": 2}, "state_x": a})),
                "show": t("Show", "loop:state_x")})),
        ),
        (
            "retry",
            1,
            doc(json!({"a": make(1),
                "retry": region("Retry", json!({"body": "try"}), json!({"x": a, "max_attempts": one,
                    "seed": {"value": {"mode": "fixed", "value": 1}}})),
                "show": t("Show", "retry:out")})),
        ),
    ]
}

/// What other code made is another result, also when every setting is the same: it is saved. The same run is not saved twice.
#[tokio::test(flavor = "multi_thread")]
async fn a_result_of_changed_code_is_saved_wherever_the_save_is() {
    for (place, count, doc) in everywhere() {
        let bench = bench(&format!("code-{place}"));
        assert_eq!(
            saved(&bench, &doc, &Installed('1'), "old").await,
            count,
            "{place}: the first run"
        );
        assert_eq!(
            saved(&bench, &doc, &Installed('1'), "old").await,
            0,
            "{place}: the same again"
        );
        assert_eq!(
            saved(&bench, &doc, &Installed('1'), "new").await,
            count,
            "{place}: other code"
        );
        assert_eq!(
            saved(&bench, &doc, &Installed('1'), "new").await,
            0,
            "{place}: the same again"
        );
    }
}

/// A model file that was replaced under its name, loaded at the top, in a region, and given to a region.
#[tokio::test(flavor = "multi_thread")]
async fn a_result_of_a_replaced_model_file_is_saved() {
    let list = json!({"type": "graft.std@1.0/MakeList", "inputs": {"items.0": {"value": 3}, "items.1": {"value": 5}}});
    let inputs =
        json!([{"name": "x", "type": "Int"}, {"name": "model", "type": "ModelFile<lora>"}]);
    let nodes = json!({"load": load(json!({"from": "$in:model"})), "save": save("load:out")});
    let gives = json!([{"name": "out", "type": "Int", "from": "save:out"}]);
    let given = json!({"x": {"from": "list:list"}, "model": lora()});
    let map = region("Map", json!({"body": "loads", "over": ["x"]}), given);
    let bodies = json!({"loads": body(inputs, gives, nodes)});
    let docs = [
        (
            "top",
            1,
            json!({"load": load(lora()), "save": save("load:out")}),
        ),
        (
            "given",
            2,
            json!({"list": list, "map": map, "show": t("Show", "map:out")}),
        ),
    ];
    for (place, count, nodes) in docs {
        let bench = bench(&format!("model-{place}"));
        let doc = graph(nodes, bodies.clone());
        assert_eq!(
            saved(&bench, &doc, &Installed('1'), "same").await,
            count,
            "{place}: the first run"
        );
        assert_eq!(
            saved(&bench, &doc, &Installed('1'), "same").await,
            0,
            "{place}: the same again"
        );
        assert_eq!(
            saved(&bench, &doc, &Installed('2'), "same").await,
            count,
            "{place}: another file"
        );
    }
}

/// In a region too only what a Save is given counts: a setting of the node beside it writes nothing twice.
#[tokio::test(flavor = "multi_thread")]
async fn a_change_beside_a_save_does_not_write_its_files_again() {
    let bench = bench("beside");
    let doc = |seed: u64| {
        let mut other = save("list:list");
        other["inputs"]["seed"] = json!({"value": {"mode": "fixed", "value": seed}});
        graph(
            json!({"a": make(1), "b": make(2), "save": save("list:list"), "other": other,
                "list": {"type": "graft.std@1.0/MakeList", "inputs": {"items.0": {"from": "a:out"}, "items.1": {"from": "b:out"}}}}),
            json!({}),
        )
    };
    assert_eq!(saved(&bench, &doc(1), &Installed('1'), "same").await, 2);
    let plan = bench.plan_with(&doc(2), &Installed('1'), &[("acme.up", "same")]);
    bench.run_plan(plan, Holding::default()).await;
    let ran = bench.ran();
    assert!(ran.iter().all(|p| p.contains("other")), "{ran:?}");
    assert_eq!(ran.len(), 2, "{ran:?}");
}

struct Stage {
    rt: Runtime,
    dir: PathBuf,
}

impl Drop for Stage {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

type Lookup = fn(&str) -> Option<&'static RustNode>;

fn stage(name: &str, nodes: Lookup) -> Stage {
    let dir = folder(&format!("keep-{name}"));
    let rt = runtime(&dir, PLENTY);
    rt.set_rust_nodes(nodes);
    Stage { rt, dir }
}

fn job(plan: Plan, cache: CacheMode) -> JobSpec {
    JobSpec {
        job: JobId::fresh(),
        title: String::new(),
        compile: Box::new(move || Ok(plan)),
        priority: 0,
        cache,
        input_dir: None,
        outputs_dir: None,
        batch: None,
        doc: None,
        files: Vec::new(),
        holding: Default::default(),
        by: None,
        values: Default::default(),
        shown: Default::default(),
    }
}

async fn end(rt: &Runtime, job: &JobId) -> JobSnapshot {
    let end = tokio::time::timeout(Duration::from_secs(20), rt.wait(job)).await;
    end.expect("the job ends").unwrap()
}

async fn until(what: &str, mut done: impl FnMut() -> bool) {
    let began = Instant::now();
    while !done() {
        assert!(began.elapsed() < Duration::from_secs(20), "{what}");
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
}

fn rust_node(run: graft_std::RunFn) -> RustNode {
    RustNode {
        spec: files_spec(),
        run,
        want: None,
    }
}

fn number(n: usize) -> Result<std::collections::BTreeMap<PortName, RValue>, NodeError> {
    let n = ConstValue::Int(n as i64);
    Ok([(PortName::new("file"), RValue::Const(n))].into())
}

/// Refresh makes a new file, and that is the one the runs after it show.
#[tokio::test(flavor = "multi_thread")]
async fn the_file_of_a_refresh_is_the_one_that_counts() {
    static MADE: AtomicUsize = AtomicUsize::new(0);
    static SAVE: LazyLock<RustNode> = LazyLock::new(|| {
        rust_node(|ctx, _| {
            let root = ctx.temp_dir.and_then(|d| d.ancestors().nth(3));
            let n = MADE.fetch_add(1, SeqCst) + 1;
            let path = root.expect("a folder").join(format!("{n}.bin"));
            std::fs::write(&path, [1])?;
            let file = ConstValue::File(FileRef {
                path: path.to_string_lossy().into_owned(),
                sha256: None,
            });
            Ok([(PortName::new("file"), RValue::Const(file))].into())
        })
    });
    let s = stage("refresh-save", |e| (e == "t.save").then(|| &*SAVE));
    let spec = NodeSpec {
        cache: CachePolicy::None,
        output_node: true,
        ..files_spec()
    };
    let run = async |cache| {
        let id = s.rt.enqueue(job(
            plan(vec![node("save", spec.clone(), "t.save", None)]),
            cache,
        ));
        let end = end(&s.rt, &id).await;
        assert_eq!(end.status, JobStatus::Succeeded, "{:?}", end.error);
        let name = |o: &OutputRecord| o.path.file_name().unwrap().to_string_lossy().into_owned();
        (
            name(&end.outputs[0]),
            end.nodes["save"] == NodeRunState::Cached,
        )
    };
    assert_eq!(run(CacheMode::Use).await, ("1.bin".into(), false));
    assert_eq!(run(CacheMode::Use).await, ("1.bin".into(), true));
    assert_eq!(run(CacheMode::Refresh).await, ("2.bin".into(), false));
    assert_eq!(run(CacheMode::Use).await, ("2.bin".into(), true));
}

fn on_disk() -> NodeSpec {
    NodeSpec {
        cache: CachePolicy::Disk,
        output_node: true,
        ..files_spec()
    }
}

/// What a refresh made is in the disk cache too: after a restart it comes back, not the one before it.
#[tokio::test(flavor = "multi_thread")]
async fn the_result_of_a_refresh_comes_back_after_a_restart() {
    static MADE: AtomicUsize = AtomicUsize::new(0);
    static COUNT: LazyLock<RustNode> =
        LazyLock::new(|| rust_node(|_, _| number(MADE.fetch_add(1, SeqCst) + 1)));
    let dir = folder("keep-refresh-disk");
    let made = || node("made", on_disk(), "t.count", Some(1));
    for (cache, times) in [
        (CacheMode::Use, 1),
        (CacheMode::Refresh, 2),
        (CacheMode::Use, 2),
    ] {
        let rt = runtime(&dir, PLENTY);
        rt.set_rust_nodes(|e| (e == "t.count").then(|| &*COUNT));
        let id = rt.enqueue(job(plan(vec![made()]), cache));
        let end = end(&rt, &id).await;
        assert_eq!(end.status, JobStatus::Succeeded, "{:?}", end.error);
        assert_eq!(MADE.load(SeqCst), times);
        rt.shutdown().await;
    }
    let rt = runtime(&dir, PLENTY);
    let kept = rt.inner.disk.load(&made().key.unwrap()).expect("an entry");
    let kept = kept[&PortName::new("file")].as_const().cloned();
    assert!(matches!(kept, Some(ConstValue::Int(2))), "{kept:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Two runs make the same result: the second asks whether the entry is there and does not read it.
#[tokio::test(flavor = "multi_thread")]
async fn an_entry_that_is_there_is_not_read_to_learn_that() {
    static BOTH: AtomicUsize = AtomicUsize::new(0);
    static MEET: LazyLock<RustNode> = LazyLock::new(|| {
        rust_node(|_, _| {
            let second = BOTH.fetch_add(1, SeqCst) == 1;
            let began = Instant::now();
            while BOTH.load(SeqCst) < 2 && began.elapsed() < Duration::from_secs(20) {
                std::thread::sleep(Duration::from_millis(1));
            }
            // By then the first has its entry.
            std::thread::sleep(Duration::from_millis(if second { 500 } else { 0 }));
            number(1)
        })
    });
    let s = stage("no-read", |e| (e == "t.meet").then(|| &*MEET));
    let go = || {
        let made = node("made", on_disk(), "t.meet", Some(1));
        s.rt.enqueue(job(plan(vec![made]), CacheMode::Use))
    };
    let jobs = [go(), go()];
    for id in &jobs {
        assert_eq!(end(&s.rt, id).await.status, JobStatus::Succeeded);
    }
    assert_eq!(BOTH.load(SeqCst), 2, "both made it");
    assert_eq!(s.rt.inner.disk.usage().0, 1);
    assert_eq!(s.rt.inner.disk.reads.load(SeqCst), 0);
}

/// A result read from the disk does not stop the others: nothing of it happens on a thread of the engine, of which there is
/// one here. What holds the files meanwhile is this test.
#[tokio::test(flavor = "multi_thread", worker_threads = 1)]
async fn a_result_from_the_disk_holds_up_no_engine_thread() {
    static ONE: LazyLock<RustNode> = LazyLock::new(|| rust_node(|_, _| number(1)));
    let dir = folder("keep-off-thread");
    let go = |rt: &Runtime| {
        rt.set_rust_nodes(|e| (e == "t.one").then(|| &*ONE));
        let made = node("made", on_disk(), "t.one", Some(1));
        rt.enqueue(job(plan(vec![made]), CacheMode::Use))
    };
    let rt = runtime(&dir, PLENTY);
    end(&rt, &go(&rt)).await;
    rt.shutdown().await;
    let rt = runtime(&dir, PLENTY);
    let others_go_on = {
        let _held = rt.inner.storage.gate.write().unwrap();
        go(&rt);
        // This thread is not one of the engine's, and it waits without its clock.
        (0..50).all(|_| {
            std::thread::sleep(Duration::from_millis(10));
            let (done, other) = mpsc::channel();
            tokio::spawn(async move { done.send(()) });
            other.recv_timeout(Duration::from_secs(3)).is_ok()
        })
    };
    assert!(others_go_on);
    rt.shutdown().await;
    let _ = std::fs::remove_dir_all(&dir);
}

fn send() -> Plan {
    let effect = json!({"kind": "network", "requires_approval": true});
    let spec = NodeSpec {
        output_node: true,
        effect: Some(serde_json::from_value(effect).unwrap()),
        ..files_spec()
    };
    plan(vec![node("send", spec, "t.send", None)])
}

/// The same request of two runs at once goes out once, and both have its answer.
#[tokio::test(flavor = "multi_thread")]
async fn two_runs_at_once_send_a_request_once() {
    static SENT: AtomicUsize = AtomicUsize::new(0);
    static SEND: LazyLock<RustNode> = LazyLock::new(|| {
        rust_node(|_, _| {
            let n = SENT.fetch_add(1, SeqCst) + 1;
            std::thread::sleep(Duration::from_millis(300));
            number(n)
        })
    });
    let s = stage("once", |e| (e == "t.send").then(|| &*SEND));
    let jobs = [(); 3].map(|()| s.rt.enqueue(job(send(), CacheMode::Use)));
    for id in &jobs {
        let end = end(&s.rt, id).await;
        assert_eq!(end.status, JobStatus::Succeeded, "{:?}", end.error);
    }
    assert_eq!(SENT.load(SeqCst), 1);
}

/// Who waits for a request that fails or is cancelled sends its own, and can be cancelled while it waits.
#[tokio::test(flavor = "multi_thread")]
async fn a_request_that_did_not_go_through_lets_the_next_one_go() {
    static LOG: Mutex<Vec<&str>> = Mutex::new(Vec::new());
    static SEND: LazyLock<RustNode> = LazyLock::new(|| {
        rust_node(|ctx, _| {
            let n = {
                let mut log = crate::lock(&LOG);
                log.push("sent");
                log.len()
            };
            match n {
                1 => {
                    let began = Instant::now();
                    while !(ctx.cancelled)() && began.elapsed() < Duration::from_secs(30) {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    Err(NodeError::Cancelled)
                }
                2 => {
                    std::thread::sleep(Duration::from_millis(200));
                    Err(NodeError::Invalid("refused".into()))
                }
                _ => number(n),
            }
        })
    });
    let s = stage("again", |e| (e == "t.send").then(|| &*SEND));
    let sent = || crate::lock(&LOG).len();
    let go = || s.rt.enqueue(job(send(), CacheMode::Use));
    let first = go();
    until("the first request goes out", || sent() == 1).await;
    let waits = go();
    until("the second run is under way", || {
        let snap = s.rt.snapshot(&waits).unwrap();
        snap.status == JobStatus::Running
    })
    .await;
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(sent(), 1, "one request at a time");
    s.rt.cancel(&waits);
    assert_eq!(end(&s.rt, &waits).await.status, JobStatus::Cancelled);
    assert_eq!(sent(), 1, "the one that waited never sent");

    let second = go();
    tokio::time::sleep(Duration::from_millis(50)).await;
    s.rt.cancel(&first);
    assert_eq!(end(&s.rt, &first).await.status, JobStatus::Cancelled);
    until("the second request goes out", || sent() == 2).await;
    let third = go();
    assert_eq!(end(&s.rt, &second).await.status, JobStatus::Failed);
    assert_eq!(end(&s.rt, &third).await.status, JobStatus::Succeeded);
    assert_eq!(sent(), 3);
    assert_eq!(end(&s.rt, &go()).await.status, JobStatus::Succeeded);
    assert_eq!(sent(), 3, "the third went through: it is not repeated");
}

/// The list of saved files of 0.1.6 is read: its lines stay while their files do, and new ones come behind them.
#[test]
fn the_list_of_saved_files_of_0_1_6_is_read() {
    let dir = folder("keep-old-list");
    let file = dir.join("old.png");
    std::fs::write(&file, [1]).unwrap();
    let line = |key: &str, file: &Path| {
        json!({"key": key, "outputs": {"file": {"id": "ab".repeat(32), "file": {"env": "e", "desc":
            {"ty": "File<image/png>", "repr": {"repr": "file", "path": file, "delete_after": false}}}}}})
            .to_string()
            + "\n"
    };
    let list = dir.join("saved-outputs.jsonl");
    std::fs::write(
        &list,
        line("there", &file) + &line("gone", &dir.join("gone.png")),
    )
    .unwrap();
    let saved = crate::exec::saved::SavedOutputs::open(list.clone());
    assert!(saved.get("there").is_some() && saved.get("gone").is_none());
    let outs = saved.get("there").unwrap();
    saved.put("new".into(), &outs, &dir.join("tmp")).unwrap();
    let again = crate::exec::saved::SavedOutputs::open(list);
    assert!(again.get("there").is_some() && again.get("new").is_some());
    let _ = std::fs::remove_dir_all(&dir);
}
