//! Runs that hold something, against a worker made here that sends and writes whenever it is given a node: what is held
//! never reaches it. Each case also runs without hold, so that a run that does nothing cannot pass.

use super::*;
use crate::{
    CacheMode, JobId, JobSnapshot, JobSpec, JobStatus, NodeRunState, RunEvent, Runtime,
    RuntimeConfig,
};
use graft_compile::*;
use graft_graph::GraphDoc;
use graft_protocol::{Execute, HostMsg, TaskStats, WorkerMsg};
use graft_registry::{ModelRegistry, NodeRegistry};
use graft_types::{ModelRef, PluginManifest};
use graft_workers::{EnvManager, UvLocator, WorkerPool, WorkersConfig, pool::fake::FakeWorker};
use serde_json::{Value, json};
use std::{
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

const FILES: Hold = Hold {
    requests: false,
    files: true,
};
const REQUESTS: Hold = Hold {
    requests: true,
    files: false,
};
const BOTH: Hold = Hold {
    requests: true,
    files: true,
};

struct NoModels;

impl ModelResolver for NoModels {
    fn resolve(&self, _: &ModelRef) -> Option<ResolvedModel> {
        None
    }
}

pub(crate) struct Bench {
    pub rt: Runtime,
    dir: PathBuf,
    seeds: Arc<JsonSeedState>,
    /// What the worker was given.
    pub ran: Arc<Mutex<Vec<Execute>>>,
    /// The requests a server on this computer got.
    sent: Arc<AtomicUsize>,
}

impl Drop for Bench {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// Every node asks the server and writes into the outputs folder it is told.
fn work(host: &FakeWorker, e: &Execute, port: u16, usual: &Path) {
    let mut server = TcpStream::connect(("127.0.0.1", port)).unwrap();
    server.write_all(b"GET / HTTP/1.0\r\n\r\n").unwrap();
    server.read_to_end(&mut Vec::new()).unwrap();
    let folder = e
        .outputs_dir
        .as_ref()
        .map_or(usual.to_path_buf(), PathBuf::from);
    std::fs::create_dir_all(&folder).unwrap();
    std::fs::write(folder.join(e.node_path.replace(['/', '[', ']'], "_")), "x").unwrap();
    let (ty, value) = match e.node_type.ends_with("/Yes") {
        true => ("Bool", json!(true)),
        false => ("Int", json!(1)),
    };
    let value = json!({"ty": ty, "repr": {"repr": "inline", "value": value}});
    let outputs = e.want.iter().map(|port| {
        let value = serde_json::from_value(value.clone()).unwrap();
        (port.clone(), value)
    });
    host.send(WorkerMsg::Started { task: e.task });
    host.send(WorkerMsg::Result {
        task: e.task,
        outputs: outputs.collect(),
        stats: TaskStats::default(),
    });
}

/// A node that the worker runs: `more` is what it declares besides.
pub(crate) fn spec(id: &str, more: Value) -> Value {
    let mut spec = json!({
        "id": id, "version": "1.0", "title": id, "category": "t", "outputs": [{"name": "out", "ty": "Int"}],
        "inputs": [{"name": "after", "ty": "Int", "optional": true}, {"name": "seed", "ty": "Seed", "optional": true}],
        "implementations": [{"worker": "python", "entry": "t:run"}]
    });
    let more = more.as_object().unwrap().clone();
    spec.as_object_mut().unwrap().extend(more);
    spec
}

pub(crate) fn plugin(name: &str, nodes: Vec<Value>) -> PluginManifest {
    serde_json::from_value(json!({
        "manifest_version": 1, "name": name, "version": "1.0.0", "title": name, "license": "", "sdk": ">=0.1, <0.2",
        "environment": null, "manifest_hash": "t", "code_hash": "", "nodes": nodes,
    }))
    .unwrap()
}

/// What the small tests use.
pub(crate) fn own() -> PluginManifest {
    let effect = json!({"kind": "network", "requires_approval": true});
    plugin(
        "acme.t",
        vec![
            spec("Work", json!({})),
            spec("Yes", json!({"outputs": [{"name": "out", "ty": "Bool"}]})),
            spec("Send", json!({"effect": effect})),
            spec("Save", json!({"output_node": true})),
            spec("Show", json!({"output_node": true, "writes": "session"})),
        ],
    )
}

impl Bench {
    pub fn new(name: &str, mut plugins: Vec<PluginManifest>) -> Self {
        static BENCHES: AtomicUsize = AtomicUsize::new(0);
        let (process, n) = (std::process::id(), BENCHES.fetch_add(1, Ordering::SeqCst));
        let dir = std::env::temp_dir().join(format!("graft-held-{name}-{process}-{n}"));
        let _ = std::fs::remove_dir_all(&dir);
        let text = |name: &str| dir.join(name).to_string_lossy().into_owned();
        let workers = WorkersConfig::new(graft_protocol::WorkerDirs {
            temp: text("temp"),
            cache: text("worker"),
            outputs: text("outputs"),
        });
        let envs = EnvManager::new(UvLocator { explicit: None }, dir.clone());
        let pool = Arc::new(WorkerPool::new(workers, Arc::new(envs)));
        let server = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = server.local_addr().unwrap().port();
        let (sent, ran) = (Arc::new(AtomicUsize::new(0)), Arc::default());
        let count = sent.clone();
        std::thread::spawn(move || {
            for asked in server.incoming() {
                count.fetch_add(1, Ordering::SeqCst);
                let mut asked = asked.unwrap();
                let _ = asked.read(&mut [0; 64]);
                let _ = asked.write_all(b"HTTP/1.0 200 OK\r\n\r\n");
            }
        });
        let (noted, usual): (Arc<Mutex<Vec<Execute>>>, _) = (Arc::clone(&ran), dir.join("outputs"));
        let script = move |host: FakeWorker| {
            while let Ok(msg) = host.host.recv() {
                match msg {
                    HostMsg::Execute(e) => {
                        crate::lock(&noted).push(e.clone());
                        work(&host, &e, port, &usual);
                    }
                    HostMsg::Shutdown { .. } => return,
                    _ => {}
                }
            }
        };
        assert!(pool.fake.set(Arc::new(script)).is_ok());
        plugins.push(graft_std::flow_manifest());
        let rt = Runtime::new(
            RuntimeConfig::new(&dir, dir.join("outputs")),
            Arc::new(NodeRegistry::load(plugins, &[]).unwrap()),
            Arc::new(ModelRegistry::open(Vec::new(), dir.join("models.json")).unwrap()),
            pool,
        );
        let seeds = Arc::new(JsonSeedState::in_memory());
        rt.set_seed_state(seeds.clone());
        Self {
            rt,
            dir,
            seeds,
            ran,
            sent,
        }
    }

    pub fn plan(&self, doc: &Value) -> Plan {
        self.plan_with(doc, &NoModels, &[])
    }

    /// The plan with these models installed, and with other code for some of the plugins.
    pub fn plan_with(
        &self,
        doc: &Value,
        models: &dyn ModelResolver,
        code: &[(&str, &str)],
    ) -> Plan {
        let mut impl_hashes = self.rt.impl_hashes();
        for (plugin, hash) in code {
            impl_hashes.insert(graft_types::PluginName::new(*plugin), (*hash).to_owned());
        }
        let doc: GraphDoc = serde_json::from_value(doc.clone()).unwrap();
        let registry = self.rt.inner.nodes.get();
        let envs = registry.plugins();
        let envs = envs
            .map(|p| (p.manifest.name.clone(), "env".to_owned()))
            .collect();
        let opts = CompileOptions {
            targets: Targets::AllOutputs,
            inputs: Default::default(),
            set: Vec::new(),
            seeds: &self.seeds,
            run_index: 0,
            models,
            files: &InputDir::new(self.dir.clone()),
            folder: &graft_std::StdFolder::new(graft_std::BankSource::empty()),
            impl_hashes: &impl_hashes,
            environments: &envs,
        };
        graft_compile::compile(&doc, &*registry, &opts).unwrap()
    }

    pub async fn run(&self, doc: &Value, holding: Holding) -> JobSnapshot {
        self.run_plan(self.plan(doc), holding).await
    }

    pub async fn run_plan(&self, plan: Plan, holding: Holding) -> JobSnapshot {
        let job = self.rt.enqueue(JobSpec {
            job: JobId::fresh(),
            title: String::new(),
            compile: Box::new(move || Ok(plan)),
            priority: 0,
            cache: CacheMode::Use,
            input_dir: None,
            outputs_dir: None,
            batch: None,
            doc: None,
            files: Vec::new(),
            holding,
            by: None,
            values: Default::default(),
            shown: Default::default(),
        });
        let end = tokio::time::timeout(std::time::Duration::from_secs(60), self.rt.wait(&job));
        let end = end.await.expect("the job ends").unwrap();
        assert_eq!(end.status, JobStatus::Succeeded, "{:?}", end.error);
        end
    }

    async fn hold(&self, doc: &Value, hold: Hold) -> JobSnapshot {
        let holding = Holding {
            hold,
            ..Default::default()
        };
        self.run(doc, holding).await
    }

    /// The nodes the worker ran since this was asked last.
    pub fn ran(&self) -> Vec<String> {
        let mut ran: Vec<String> = std::mem::take(&mut *crate::lock(&self.ran))
            .into_iter()
            .map(|e| e.node_path)
            .collect();
        ran.sort();
        ran
    }

    fn sent(&self) -> usize {
        self.sent.swap(0, Ordering::SeqCst)
    }

    fn saved(&self) -> usize {
        std::fs::read_dir(self.dir.join("outputs")).map_or(0, Iterator::count)
    }
}

pub(crate) fn graph(nodes: Value, subgraphs: Value) -> Value {
    json!({"format": "graft.graph", "version": 1, "id": "t", "nodes": nodes, "subgraphs": subgraphs})
}

pub(crate) fn t(id: &str, after: &str) -> Value {
    let inputs = match after {
        "" => json!({}),
        from => json!({"after": {"from": from}}),
    };
    json!({"type": format!("acme.t@1.0/{id}"), "inputs": inputs})
}

fn held(end: &JobSnapshot) -> Vec<&str> {
    end.held.iter().map(|h| h.node.as_str()).collect()
}

fn not_run(end: &JobSnapshot) -> Vec<(&str, &str)> {
    let mut all: Vec<_> = (end.not_run.iter())
        .map(|n| (n.node.as_str(), n.why.as_str()))
        .collect();
    all.sort();
    all
}

/// Every node of Graft that acts outside or saves files, with what it declares for that and nothing else, so that it
/// needs no input.
fn acting() -> Vec<PluginManifest> {
    let packs = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../python/plugins");
    let packs = std::fs::read_dir(packs).unwrap().filter_map(|d| {
        let text = std::fs::read_to_string(d.unwrap().path().join("graft-plugin.json")).ok()?;
        Some(serde_json::from_str::<PluginManifest>(&text).unwrap())
    });
    let all = packs.chain([graft_std::std_manifest()]);
    let all = all.map(|pack| {
        let acts = pack.nodes.iter().filter(|n| n.effect.is_some() || n.output_node);
        let nodes = acts.map(|n| {
            let more = json!({"output_node": n.output_node, "effect": n.effect, "writes": n.writes, "version": n.version});
            spec(&n.id, more)
        });
        let mut made = plugin(pack.name.as_str(), nodes.collect());
        made.nodes.extend(pack.nodes.iter().filter(|n| n.id == "MakeList").cloned());
        made
    });
    all.filter(|p| !p.nodes.is_empty()).collect()
}

/// At the top, and in the body of each kind of region, with a node beside them that holds nothing.
#[tokio::test(flavor = "multi_thread")]
async fn no_acting_node_of_graft_runs_wherever_it_is() {
    let packs = acting();
    let mut all: Vec<(String, bool, bool)> = Vec::new();
    for pack in &packs {
        for n in pack.nodes.iter().filter(|n| n.id != "MakeList") {
            let ty = format!("{}@{}/{}", pack.name, n.version, n.id);
            let saves = n.output_node && n.writes != Some(Writes::Session);
            all.push((ty, n.effect.is_some(), saves));
        }
    }
    assert!(all.len() > 30, "the packs are there: {}", all.len());
    let bench = Bench::new("everywhere", packs.into_iter().chain([own()]).collect());
    // Another value in each place: what was sent once is not sent again.
    let nodes = |prefix: &str, after: Value| {
        let nodes = all.iter().enumerate();
        let mut nodes: serde_json::Map<String, Value> = nodes
            .map(|(i, (ty, ..))| {
                (
                    format!("{prefix}{i}"),
                    json!({"type": ty, "inputs": {"after": after}}),
                )
            })
            .collect();
        nodes.insert("beside".into(), t("Work", ""));
        nodes.insert("yes".into(), t("Yes", ""));
        nodes
    };
    let body = |gives: &str, after: Value, inputs: Value, more: Value| {
        let mut outputs: Vec<Value> = (0..all.len())
            .map(|i| json!({"name": format!("{gives}{i}"), "type": "Int", "from": format!("n{i}:out")}))
            .collect();
        outputs.push(json!({"name": format!("{gives}k"), "type": "Int", "from": "beside:out"}));
        outputs.extend(more.as_array().unwrap().iter().cloned());
        json!({"title": "Body", "inputs": inputs, "outputs": outputs, "nodes": nodes("n", after)})
    };
    // Every result of each region is read, so that each node is asked for.
    let mut root = nodes("r", json!({"value": 1}));
    root.insert("end".into(), t("Show", "beside:out"));
    let value = |v: Value| json!({"value": v});
    let region = |kind: &str, props: Value, inputs: Value| json!({"type": format!("graft.flow@1.0/{kind}"), "props": props, "inputs": inputs});
    root.insert(
        "map".into(),
        region(
            "Map",
            json!({"body": "map", "over": ["x"]}),
            json!({"x": {"from": "list:list"}}),
        ),
    );
    root.insert("list".into(), json!({"type": "graft.std@1.0/MakeList", "inputs": {"items.0": value(json!(2)), "items.1": value(json!(3))}}));
    root.insert(
        "loop".into(),
        region(
            "Loop",
            json!({"body": "loop"}),
            json!({"count": value(json!(2))}),
        ),
    );
    root.insert(
        "if".into(),
        region(
            "If",
            json!({"then": "plain", "else": "plain"}),
            json!({"cond": value(json!(true))}),
        ),
    );
    let seed = json!({"mode": "fixed", "value": 1});
    root.insert(
        "retry".into(),
        region(
            "Retry",
            json!({"body": "retry", "on_exhausted": "last"}),
            json!({"max_attempts": value(json!(1)), "seed": value(seed)}),
        ),
    );
    for (region, gives) in [
        ("map", "o"),
        ("loop", "collect_"),
        ("if", "o"),
        ("retry", "o"),
    ] {
        for i in (0..all.len())
            .map(|i| format!("{gives}{i}"))
            .chain([format!("{gives}k")])
        {
            root.insert(format!("{region}_{i}"), t("Show", &format!("{region}:{i}")));
        }
    }
    let doc = graph(
        root.into(),
        json!({
            "map": body("o", json!({"from": "$in:x"}), json!([{"name": "x", "type": "Int"}]), json!([])),
            "loop": body("collect_", json!({"value": 4}), json!([]), json!([])),
            "plain": body("o", json!({"value": 5}), json!([]), json!([])),
            "retry": body("o", json!({"value": 6}), json!([{"name": "attempt", "type": "Int"}, {"name": "seed", "type": "Seed"}]), json!([{"name": "accept", "type": "Bool", "from": "yes:out"}])),
        }),
    );
    let places = [
        "",
        "map[0]/",
        "map[1]/",
        "loop[0]/",
        "loop[1]/",
        "if/then/",
        "retry[0]/",
    ];
    let at =
        |place: &str, i: usize| format!("{place}{}{i}", if place.is_empty() { 'r' } else { 'n' });
    let mut ran = BTreeSet::new();
    for (hold, name) in [(REQUESTS, "requests"), (FILES, "files"), (BOTH, "both")] {
        let before = bench.saved();
        let end = bench.hold(&doc, hold).await;
        let acts = |i: usize| (hold.requests && all[i].1) || (hold.files && all[i].2);
        let of = |path: &str| {
            let node = path.rsplit('/').next().unwrap();
            node[1..]
                .parse::<usize>()
                .ok()
                .filter(|_| node.starts_with(['n', 'r']))
        };
        for path in bench.ran() {
            assert!(!of(&path).is_some_and(acts), "{name}: {path} ran");
            ran.insert(path);
        }
        let held = held(&end);
        for i in (0..all.len()).filter(|i| acts(*i)) {
            for path in places.map(|place| at(place, i)) {
                assert!(
                    held.contains(&path.as_str()),
                    "{name}: {path} ({}) is not in {held:?}",
                    all[i].0
                );
            }
        }
        for path in places.map(|place| format!("{place}beside")) {
            let state = &end.nodes[&path];
            assert!(
                matches!(state, NodeRunState::Done { .. } | NodeRunState::Cached),
                "{path}: {state:?}"
            );
        }
        if hold.files {
            assert_eq!(bench.saved(), before, "{name}");
        }
        bench.sent();
    }
    bench.run(&doc, Holding::default()).await;
    // What was sent in the run that holds files only is not sent again.
    ran.extend(bench.ran());
    for i in 0..all.len() {
        let again = |place: &str| all[i].1 && place == "loop[1]/";
        for path in places
            .iter()
            .filter(|p| !again(p))
            .map(|place| at(place, i))
        {
            assert!(
                ran.contains(&path),
                "{path} ({}) runs without hold: {ran:?}",
                all[i].0
            );
        }
    }
    assert!(bench.sent() > 0 && bench.saved() > 0);
}

/// The tests of a process run beside each other, and another one may take the same name.
#[test]
fn a_folder_is_of_one_bench_only() {
    let threads = tokio::runtime::Runtime::new().unwrap();
    let _inside = threads.enter();
    let [one, other] = [0; 2].map(|_| Bench::new("name", vec![own()]));
    assert_ne!(one.dir, other.dir);
}

/// What needs a held node does not run and says which; what is beside it does.
#[tokio::test(flavor = "multi_thread")]
async fn a_held_node_takes_only_what_needs_it() {
    let bench = Bench::new("beside", vec![own()]);
    let doc = graph(
        json!({
            "work": t("Work", ""), "send": t("Send", "work:out"), "after": t("Work", "send:out"), "show": t("Show", "after:out"),
            "beside": t("Work", "work:out"), "look": t("Show", "beside:out"), "save": t("Save", "beside:out"),
            "before": t("Work", "beside:out"), "more": t("Show", "sum:out"),
            "sum": {"type": "acme.t@1.0/Work", "inputs": {"after": {"from": "send:out"}}},
        }),
        json!({}),
    );
    let mut events = bench.rt.subscribe();
    let asked = ["save".to_owned()].into();
    let holding = Holding {
        hold: BOTH,
        asked,
        ..Default::default()
    };
    let told = path(&bench.plan(&doc), &holding);
    let end = bench.run(&doc, holding).await;
    assert_eq!(
        held(&end),
        ["save", "send"],
        "what was asked for is told first"
    );
    assert_eq!(end.held[0].why, "This target did not run. It saves files");
    assert_eq!(end.held[1].why, "It sends data to another computer");
    assert_eq!(end.held[1].held, HeldFor::Requests);
    let needs = "needs send";
    assert_eq!(
        not_run(&end),
        [
            ("after", needs),
            ("more", needs),
            ("show", needs),
            ("sum", needs)
        ]
    );
    assert_eq!(bench.ran(), ["beside", "look", "work"]);
    assert_eq!(
        (end.nodes["send"].clone(), end.outputs.len()),
        (NodeRunState::Skipped, 0)
    );
    // What was told before the run is what it did.
    assert_eq!(told.held, end.held);
    let mut before: Vec<_> = told
        .not_run
        .iter()
        .map(|n| (n.node.as_str(), n.why.as_str()))
        .collect();
    before.sort();
    assert_eq!(before, not_run(&end));
    let mut runs = told.runs;
    runs.sort();
    assert_eq!(runs, ["beside", "look", "work"]);
    let mut seen = Vec::new();
    while let Ok(event) = events.try_recv() {
        if let RunEvent::NodeHeld { held, .. } = event {
            seen.push(held.node);
        }
    }
    seen.sort();
    assert_eq!(seen, ["save", "send"]);
}

/// A result from an earlier run is no way around: the node is held before its result is looked up. And a held run leaves
/// nothing behind: no result, no seed, no file.
#[tokio::test(flavor = "multi_thread")]
async fn a_held_run_uses_no_result_of_a_held_node_and_leaves_none() {
    let bench = Bench::new("cached", vec![own()]);
    let seed = json!({"seed": {"value": {"mode": "increment", "value": 5}}});
    let doc = graph(
        json!({
            "work": {"type": "acme.t@1.0/Work", "inputs": seed}, "send": t("Send", "work:out"), "show": t("Show", "send:out"), "save": t("Save", "work:out"),
        }),
        json!({}),
    );
    let seed = |bench: &Bench| bench.plan(&doc).seeds.values().next().copied();
    let first = seed(&bench);
    for _ in 0..2 {
        let end = bench.hold(&doc, BOTH).await;
        assert_eq!(held(&end).len(), 2);
        assert_eq!(
            bench.ran(),
            ["work"],
            "the result of a held run is not kept"
        );
        assert_eq!(seed(&bench), first, "its seed is not used up");
        assert_eq!(bench.saved(), 0);
    }
    bench.hold(&doc, Hold::default()).await;
    assert_eq!(bench.ran(), ["save", "send", "show", "work"]);
    assert_ne!(seed(&bench), first);

    let fixed = graph(
        json!({"send": t("Send", ""), "show": t("Show", "send:out")}),
        json!({}),
    );
    bench.hold(&fixed, Hold::default()).await;
    bench.ran();
    let end = bench.hold(&fixed, REQUESTS).await;
    assert_eq!((held(&end), bench.ran()), (vec!["send"], vec![]));
}

/// The regions themselves go on with what they have.
#[tokio::test(flavor = "multi_thread")]
async fn a_region_gives_what_its_held_nodes_do_not_make() {
    let bench = Bench::new("regions", vec![own(), graft_std::std_manifest()]);
    let body = |inputs: Value, outputs: Value| {
        json!({"title": "b", "inputs": inputs, "outputs": outputs, "nodes": {
            "send": t("Send", ""), "after": t("Work", "send:out"), "ok": t("Work", ""),
        }})
    };
    let out = |name: &str, from: &str| json!({"name": name, "type": "Int", "from": from});
    let doc = graph(
        json!({
            "list": {"type": "graft.std@1.0/MakeList", "inputs": {"items.0": {"value": 1}, "items.1": {"value": 2}}},
            "map": {"type": "graft.flow@1.0/Map", "props": {"body": "map", "over": ["x"]}, "inputs": {"x": {"from": "list:list"}}},
            "map_ok": t("Show", "map:ok"), "map_sent": t("Show", "map:sent"),
            "loop": {"type": "graft.flow@1.0/Loop", "props": {"body": "loop"}, "inputs": {"count": {"value": 2}, "state_n": {"value": 0}, "state_m": {"value": 0}}},
            "loop_ok": t("Show", "loop:state_m"), "loop_sent": t("Show", "loop:state_n"),
            "retry": {"type": "graft.flow@1.0/Retry", "props": {"body": "retry", "on_exhausted": "fail"}, "inputs": {"max_attempts": {"value": 3}, "seed": {"value": {"mode": "fixed", "value": 1}}}},
            "retry_sent": t("Show", "retry:sent"),
        }),
        json!({
            "map": body(json!([{"name": "x", "type": "Int"}]), json!([out("sent", "after:out"), out("ok", "ok:out")])),
            "loop": body(json!([{"name": "state_n", "type": "Int"}, {"name": "state_m", "type": "Int"}]), json!([out("state_n", "after:out"), out("state_m", "ok:out")])),
            "retry": body(json!([{"name": "attempt", "type": "Int"}, {"name": "seed", "type": "Seed"}]), json!([out("sent", "ok:out"), {"name": "accept", "type": "Bool", "from": "after:out"}])),
        }),
    );
    let end = bench.hold(&doc, REQUESTS).await;
    assert!(
        bench
            .ran()
            .iter()
            .all(|p| !p.contains("send") && !p.contains("after"))
    );
    for path in ["map_ok", "loop_ok"] {
        assert!(
            matches!(end.nodes[path], NodeRunState::Done { .. }),
            "{path}: {:?}",
            end.nodes
        );
    }
    let missing: Vec<_> = not_run(&end)
        .into_iter()
        .filter(|(n, _)| n.contains("_sent") || *n == "retry")
        .collect();
    let names: Vec<&str> = missing.iter().map(|m| m.0).collect();
    assert_eq!(
        names,
        ["loop_sent", "map_sent", "retry", "retry_sent"],
        "{:?}",
        end.not_run
    );
    assert!(
        missing
            .iter()
            .all(|m| m.1.starts_with("needs ") && m.1.ends_with("send")),
        "{missing:?}"
    );
}

/// A value that is held in one round and handed on to the next, also by way of another value.
#[tokio::test(flavor = "multi_thread")]
async fn a_check_follows_a_held_value_through_the_rounds_of_a_loop() {
    let bench = Bench::new("rounds", vec![own()]);
    let int = |name: &str| json!({"name": name, "type": "Int"});
    let out = |name: &str, from: &str| json!({"name": name, "type": "Int", "from": from});
    let doc = |count: Value| {
        graph(
            json!({
                "two": t("Work", ""),
                "loop": {"type": "graft.flow@1.0/Loop", "props": {"body": "loop"}, "inputs": {"count": count, "state_a": {"value": 0}, "state_b": {"value": 0}, "state_c": {"value": 0}}},
                "sent": t("Show", "loop:state_a"), "late": t("Show", "loop:state_b"), "ok": t("Show", "loop:state_c"),
            }),
            json!({"loop": {"title": "b", "inputs": [int("state_a"), int("state_b"), int("state_c")],
                "outputs": [out("state_a", "send:out"), out("state_b", "uses:out"), out("state_c", "free:out")],
                "nodes": {"send": t("Send", ""), "free": t("Work", ""),
                    "uses": {"type": "acme.t@1.0/Work", "inputs": {"after": {"from": "$in:state_a"}}}}}}),
        )
    };
    let holding = Holding {
        hold: REQUESTS,
        ..Default::default()
    };
    let told = |doc: &Value| {
        let told = path(&bench.plan(doc), &holding);
        let of = |n: &NotRun| (n.node.clone(), n.why.clone());
        let mut not_run: Vec<_> = told.not_run.iter().map(of).collect();
        not_run.sort();
        (told.runs, not_run)
    };
    let entry = |node: &str, why: &str| (node.to_owned(), why.to_owned());
    for count in [json!({"value": 2}), json!({"from": "two:out"})] {
        let (runs, not_run) = told(&doc(count));
        assert!(
            runs.contains(&"loop/uses".into()),
            "the first round: {runs:?}"
        );
        let expected = [
            entry("late", "needs loop/send"),
            entry("loop/uses", "needs loop/send, after the first rounds"),
            entry("sent", "needs loop/send"),
        ];
        assert_eq!(not_run, expected);
    }
    let end = bench.run(&doc(json!({"value": 2})), holding.clone()).await;
    assert_eq!(
        not_run(&end),
        [
            ("late", "needs loop[0]/send"),
            ("loop[1]/uses", "needs loop[0]/send"),
            ("sent", "needs loop[0]/send")
        ]
    );
    let once = [entry("sent", "needs loop/send")];
    assert_eq!(
        told(&doc(json!({"value": 1}))).1,
        once,
        "one round hands nothing on"
    );
}

/// What the compiler lifts over a list is told by the names of its nodes, by a run as by a check.
#[tokio::test(flavor = "multi_thread")]
async fn a_lifted_node_is_told_by_its_own_name() {
    let bench = Bench::new("lifted", vec![own(), graft_std::std_manifest()]);
    let doc = graph(
        json!({
            "list": {"type": "graft.std@1.0/MakeList", "inputs": {"items.0": {"value": 1}, "items.1": {"value": 2}}},
            "send": t("Send", "list:list"), "after": t("Work", "send:out"), "show": t("Show", "after:out"),
            "one": t("Send", ""), "both": {"type": "acme.t@1.0/Show", "inputs": {"after": {"from": "list:list"}, "seed": {"from": "one:out"}}},
        }),
        json!({}),
    );
    let holding = Holding {
        hold: REQUESTS,
        ..Default::default()
    };
    let told = path(&bench.plan(&doc), &holding);
    let end = bench.run(&doc, holding).await;
    let all = |not_run: &[NotRun], held: &[HeldNode]| {
        let not_run = not_run.iter().map(|n| (n.node.clone(), n.why.clone()));
        let held = held.iter().map(|h| (h.node.clone(), h.why.clone()));
        not_run.chain(held).collect::<BTreeSet<_>>()
    };
    assert_eq!(all(&end.not_run, &end.held), all(&told.not_run, &told.held));
    assert_eq!(end.held.len(), 2);
    for node in ["after", "show", "both"] {
        assert!(
            end.not_run.iter().any(|n| n.node == node),
            "{node}: {:?}",
            end.not_run
        );
        assert_eq!(end.nodes[node], NodeRunState::Skipped, "{node}");
    }
}

/// A node that runs once per element of a list is told once.
#[tokio::test(flavor = "multi_thread")]
async fn a_held_node_that_runs_per_element_is_told_once() {
    let bench = Bench::new("elements", vec![own(), graft_std::std_manifest()]);
    let doc = graph(
        json!({
            "work": t("Work", ""), "first": t("Save", ""), "save": t("Save", "list:list"),
            "list": {"type": "graft.std@1.0/MakeList", "inputs": {"items.0": {"from": "work:out"}, "items.1": {"value": 2}}},
        }),
        json!({}),
    );
    let holding = Holding {
        hold: FILES,
        asked: ["save".to_owned()].into(),
        ..Default::default()
    };
    let end = bench.run(&doc, holding).await;
    assert_eq!(held(&end), ["save", "first"]);
    assert!(end.held[0].why.starts_with("This target did not run. "));
}

/// A plugin that may reach something is held as a whole, with the reason. The worker is told what each node may not do.
#[tokio::test(flavor = "multi_thread")]
async fn a_plugin_that_may_reach_out_is_held_and_the_worker_guards_the_rest() {
    let other = plugin("acme.calls", vec![spec("Plain", json!({}))]);
    let bench = Bench::new("reach", vec![own(), other]);
    let doc = graph(
        json!({"plain": {"type": "acme.calls@1.0/Plain", "inputs": {}}, "show": t("Show", "plain:out"), "work": t("Work", ""), "look": t("Show", "work:out")}),
        json!({}),
    );
    let holding = Holding {
        hold: REQUESTS,
        reach: [(
            PluginName::new("acme.calls"),
            "uses the network (nodes.py:1)".to_owned(),
        )]
        .into(),
        own: [PluginName::new("acme.t")].into(),
        ..Default::default()
    };
    let end = bench.run(&doc, holding.clone()).await;
    assert_eq!(held(&end), ["plain"]);
    assert_eq!(
        end.held[0].why,
        "Its plugin acme.calls uses the network (nodes.py:1)"
    );
    for e in crate::lock(&bench.ran).drain(..) {
        let told = e.hold.expect("the worker is told");
        assert_eq!((told.requests, told.files, told.own), (true, false, true));
    }
    let files = Holding {
        hold: FILES,
        ..holding
    };
    let before = bench.saved();
    bench.run(&doc, files).await;
    for e in crate::lock(&bench.ran).drain(..) {
        let told = e.hold.expect("the worker is told");
        let own = e.node_type.starts_with("acme.t@");
        assert_eq!((told.requests, told.files, told.own), (false, true, own));
        let folder = e.outputs_dir.expect("a folder of the session");
        assert!(
            Path::new(&folder).starts_with(bench.dir.join("tmp")),
            "{folder}"
        );
    }
    assert_eq!(bench.saved(), before);
    bench.run(&doc, Holding::default()).await;
    assert!(crate::lock(&bench.ran).iter().all(|e| e.hold.is_none()));
}
