//! Steering a running node, against a worker made here: what reaches it, what is refused, and that a steered take never
//! passes for the result of the values it started with.

use super::*;
use crate::{CacheMode, JobId, JobSpec, JobStatus, NodeRunState, RuntimeConfig};
use graft_compile::{CacheKey, ExecTarget, NodePath, Plan, ResolvedResources};
use graft_protocol::{Execute, HostMsg, TaskStats, WorkerMsg};
use graft_registry::{ModelRegistry, NodeRegistry};
use graft_types::{ConstValue, NodeSpec, WorkerKind};
use graft_workers::{EnvManager, UvLocator, WorkerPool, WorkersConfig, pool::fake::FakeWorker};
use serde_json::json;
use std::{path::PathBuf, sync::Arc, time::Duration};

const TAKE: usize = 0;

fn text(value: &str) -> ValueDesc {
    ValueDesc {
        ty: Type::String,
        repr: ValueRepr::Inline {
            value: value.into(),
        },
        meta: ValueMeta::None,
    }
}

fn read(d: &ValueDesc) -> String {
    match &d.repr {
        ValueRepr::Inline {
            value: Value::String(s),
        } => s.clone(),
        ValueRepr::Inline { value } => value.to_string(),
        other => panic!("{other:?}"),
    }
}

/// What the worker did, a line each.
type Log = Arc<Mutex<Vec<String>>>;

/// `take` plays until it is told to finish, or for `length` tenths of a second, and returns its last prompt. `again` and `other`
/// return what they got with their name.
fn serve(host: FakeWorker, log: Log, features: Option<Vec<&'static str>>) {
    if let Some(f) = &features {
        host.features(f);
    }
    let note = |line: String| crate::lock(&log).push(line);
    while let Ok(msg) = host.host.recv() {
        let e = match msg {
            HostMsg::Execute(e) => e,
            HostMsg::Shutdown { .. } => return,
            HostMsg::Live(l) => {
                note(format!("late {}", l.task));
                continue;
            }
            _ => continue,
        };
        host.send(WorkerMsg::Started { task: e.task });
        let given = read(&e.inputs[&PortName::new("prompt")]);
        note(format!("{} {given}", e.node_path));
        let result = match e.node_path.as_str() {
            "take" => match play(&host, &e, given, &note) {
                Some(heard) => heard,
                None => continue,
            },
            name => format!("{name}({given})"),
        };
        host.send(WorkerMsg::Result {
            task: e.task,
            outputs: [(PortName::new("out"), text(&result))].into(),
            stats: TaskStats::default(),
        });
    }
}

fn play(
    host: &FakeWorker,
    e: &Execute,
    mut prompt: String,
    note: &dyn Fn(String),
) -> Option<String> {
    let length: u64 = read(&e.inputs[&PortName::new("length")]).parse().unwrap();
    loop {
        match host.host.recv_timeout(Duration::from_millis(100 * length)) {
            Ok(HostMsg::Live(l)) if l.task == e.task => {
                if let Some(p) = l.playback {
                    note(format!("heard {:?} {}", p.position_s, p.playing));
                }
                for (name, value) in &l.values {
                    note(format!("{}={}", name.as_str(), read(value)));
                    if name.as_str() == "prompt" {
                        prompt = read(value);
                    }
                }
                if l.finish {
                    return Some(prompt);
                }
            }
            Ok(HostMsg::Cancel { task, .. }) if task == e.task => {
                host.send(WorkerMsg::Cancelled { task });
                return None;
            }
            Ok(_) => {}
            Err(_) => return Some(prompt),
        }
    }
}

struct Bench {
    rt: Runtime,
    log: Log,
    dir: PathBuf,
}

impl Drop for Bench {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

impl Bench {
    fn new(name: &str, features: Option<Vec<&'static str>>) -> Self {
        let dir = std::env::temp_dir().join(format!("graft-live-{name}-{}", std::process::id()));
        let at = |name: &str| dir.join(name).to_string_lossy().into_owned();
        let workers = WorkersConfig::new(graft_protocol::WorkerDirs {
            temp: at("temp"),
            cache: at("worker"),
            outputs: at("outputs"),
        });
        let envs = EnvManager::new(UvLocator { explicit: None }, dir.clone());
        let pool = Arc::new(WorkerPool::new(workers, Arc::new(envs)));
        let log = Log::default();
        let shared = log.clone();
        let script = move |host| serve(host, shared.clone(), features.clone());
        assert!(pool.fake.set(Arc::new(script)).is_ok());
        let rt = Runtime::new(
            RuntimeConfig::new(&dir, dir.join("outputs")),
            Arc::new(NodeRegistry::load(Vec::new(), &[]).unwrap()),
            Arc::new(ModelRegistry::open(Vec::new(), dir.join("models.json")).unwrap()),
            pool,
        );
        Self { rt, log, dir }
    }

    /// The take and two nodes behind it, for `length` tenths of a second.
    fn run(&self, length: i64) -> JobId {
        self.run_linked(length, false)
    }

    fn run_linked(&self, length: i64, linked: bool) -> JobId {
        let plan = plan(length, linked);
        self.rt.enqueue(JobSpec {
            job: JobId::fresh(),
            title: "live".into(),
            compile: Box::new(move || Ok(plan)),
            priority: 0,
            cache: CacheMode::Use,
            input_dir: None,
            outputs_dir: None,
            batch: None,
        })
    }

    async fn until_it_plays(&self, job: &JobId) {
        for _ in 0..1000 {
            let snap = self.rt.snapshot(job).unwrap();
            if matches!(snap.nodes.get("take"), Some(NodeRunState::Running { .. })) {
                return;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        panic!("the take never played: {:?}", self.rt.snapshot(job));
    }

    async fn ends(&self, job: &JobId, status: JobStatus) {
        let end = tokio::time::timeout(Duration::from_secs(20), self.rt.wait(job)).await;
        let end = end.expect("the job ends").unwrap();
        assert_eq!(end.status, status, "{:?}", end.error);
    }

    /// What the worker did since the last call.
    fn did(&self) -> Vec<String> {
        std::mem::take(&mut *crate::lock(&self.log))
    }

    fn steer(&self, job: &JobId, update: Value) -> Result<(), String> {
        let mut whole = json!({"node": "take"});
        for (key, value) in update.as_object().unwrap() {
            whole[key] = value.clone();
        }
        self.rt.steer(job, serde_json::from_value(whole).unwrap())
    }
}

fn node(path: &str, inputs: Vec<(&str, PlanInput)>, key: Option<u8>, output: bool) -> PlanNode {
    let live = path == "take";
    let spec: NodeSpec = serde_json::from_value(json!({
        "id": path, "version": "1.0", "title": "Live music", "category": "t", "output_node": output,
        "inputs": [
            {"name": "prompt", "ty": "String", "live": live},
            {"name": "blend", "ty": "Float", "live": live, "constraints": {"min": 0.0, "max": 1.0}},
            {"name": "part", "ty": "String", "live": live, "constraints": {"choices": ["free", "bass"]}},
            {"name": "top_k", "ty": "Int", "live": live},
            {"name": "length", "ty": "Int"},
        ],
        "outputs": [{"name": "out", "ty": "String"}],
        "implementations": [{"worker": "python", "entry": "t:run"}]
    }))
    .unwrap();
    PlanNode {
        path: NodePath(path.into()),
        ty: format!("t@1.0/{path}").parse().unwrap(),
        spec: Arc::new(spec),
        inputs: inputs
            .into_iter()
            .map(|(p, v)| (PortName::new(p), v))
            .collect(),
        coercions: BTreeMap::new(),
        output_types: [(PortName::new("out"), Type::String)].into(),
        key: key.map(|k| CacheKey([k; 32])),
        exec: ExecTarget::Worker {
            env: "env".into(),
            kind: WorkerKind::Python,
            entry: "t:run".into(),
        },
        resources: ResolvedResources::default(),
        effect: None,
    }
}

fn plan(length: i64, linked: bool) -> Plan {
    let word = |s: &str| PlanInput::Const(ConstValue::String(s.into()));
    let link = |node| PlanInput::Link {
        node,
        port: PortName::new("out"),
    };
    let mut nodes = vec![
        node(
            "take",
            vec![
                ("prompt", word("guitar")),
                ("length", PlanInput::Const(ConstValue::Int(length))),
            ],
            Some(1),
            false,
        ),
        node("again", vec![("prompt", link(TAKE))], Some(2), false),
        node("PreviewIt", vec![("prompt", link(1))], None, true),
    ];
    if linked {
        nodes.push(node(
            "other",
            vec![("prompt", word("words"))],
            Some(4),
            false,
        ));
        // The take reads its words over a link: the nodes keep their order, links may only go back.
        let words = nodes.pop().unwrap();
        nodes.insert(0, words);
        nodes[1].inputs.insert(PortName::new("prompt"), link(0));
        nodes[2].inputs.insert(PortName::new("prompt"), link(1));
        nodes[3].inputs.insert(PortName::new("prompt"), link(2));
    }
    Plan {
        graph_id: "t".into(),
        nodes,
        regions: Vec::new(),
        outputs: Vec::new(),
        resolved: serde_json::from_value(
            json!({"format": "graft.graph", "version": 1, "id": "t", "nodes": {}}),
        )
        .unwrap(),
        seeds: BTreeMap::new(),
        diagnostics: Default::default(),
        folded: Vec::new(),
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_running_node_hears_what_changes_and_when_to_finish() {
    let b = Bench::new("hears", None);
    let job = b.run(50);
    b.until_it_plays(&job).await;
    b.steer(
        &job,
        json!({"values": {"prompt": "piano", "blend": 1, "part": "bass", "top_k": 3.0}}),
    )
    .unwrap();
    b.steer(
        &job,
        json!({"playback": {"position_s": 1.5, "playing": true}}),
    )
    .unwrap();
    b.steer(
        &job,
        json!({"playback": {"position_s": null, "playing": false}}),
    )
    .unwrap();
    b.steer(&job, json!({"finish": true})).unwrap();
    b.ends(&job, JobStatus::Succeeded).await;
    let did = b.did();
    let want = [
        "take guitar",
        "blend=1",
        "part=bass",
        "prompt=piano",
        "top_k=3",
        "heard Some(1.5) true",
        "heard None false",
        "again piano",
        "PreviewIt again(piano)",
    ];
    assert_eq!(did, want);
    assert!(
        b.steer(&job, json!({"finish": true})).is_err(),
        "it has ended"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn what_an_input_does_not_take_is_refused_with_a_sentence_and_changes_nothing() {
    let b = Bench::new("refuses", None);
    let job = b.run(50);
    assert!(b.steer(&job, json!({"node": "again"})).is_err());
    b.until_it_plays(&job).await;
    let refused = |values: Value| b.steer(&job, json!({"values": values})).unwrap_err();
    assert_eq!(
        refused(json!({"tempo": 3})),
        "Live music has no live input tempo"
    );
    assert_eq!(
        refused(json!({"length": 3})),
        "Live music has no live input length"
    );
    assert_eq!(
        refused(json!({"blend": 1.5, "prompt": "piano"})),
        "blend of Live music: 1.5 is above the maximum 1"
    );
    assert!(refused(json!({"part": "drums"})).contains("is not one of free, bass"));
    assert!(refused(json!({"top_k": 1.5})).contains("expected an integer"));
    assert!(refused(json!({"prompt": null})).contains("cannot be null"));
    let unknown = b.steer(&job, json!({"node": "again", "finish": true}));
    assert!(unknown.unwrap_err().contains("not running"));
    b.rt.cancel(&job);
    b.ends(&job, JobStatus::Cancelled).await;
    assert_eq!(b.did(), ["take guitar"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_linked_input_is_not_steered() {
    let b = Bench::new("linked", None);
    let job = b.run_linked(50, true);
    b.until_it_plays(&job).await;
    let refused = b.steer(&job, json!({"values": {"prompt": "piano"}}));
    assert!(refused.unwrap_err().contains("comes over a link"));
    b.steer(&job, json!({"values": {"blend": 0.5}})).unwrap();
    b.rt.cancel(&job);
    b.ends(&job, JobStatus::Cancelled).await;
}

/// The cached result of a key is what the values at the start give: a run that was left alone is one, a steered or shortened
/// one is not, and neither is anything made from it.
#[tokio::test(flavor = "multi_thread")]
async fn a_steered_take_is_not_reused_for_the_values_it_started_with() {
    for update in [
        json!({"values": {"prompt": "piano"}}),
        json!({"finish": true}),
    ] {
        let b = Bench::new("cache", None);
        let steered = b.run(50);
        b.until_it_plays(&steered).await;
        b.steer(&steered, update).unwrap();
        b.steer(&steered, json!({"finish": true}))
            .unwrap_or_default();
        b.ends(&steered, JobStatus::Succeeded).await;
        b.did();
        let alone = b.run(1);
        b.ends(&alone, JobStatus::Succeeded).await;
        let whole = ["take guitar", "again guitar", "PreviewIt again(guitar)"];
        assert_eq!(b.did(), whole, "both nodes run again");
        // Hearing it changes nothing about it.
        let same = b.run(1);
        b.ends(&same, JobStatus::Succeeded).await;
        assert_eq!(
            b.did(),
            ["PreviewIt again(guitar)"],
            "a take left alone is reused"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_take_that_was_only_heard_is_reused() {
    let b = Bench::new("heard", None);
    let job = b.run(3);
    b.until_it_plays(&job).await;
    b.steer(
        &job,
        json!({"playback": {"position_s": 0.1, "playing": true}}),
    )
    .unwrap();
    b.ends(&job, JobStatus::Succeeded).await;
    b.did();
    let same = b.run(3);
    b.ends(&same, JobStatus::Succeeded).await;
    assert_eq!(b.did(), ["PreviewIt again(guitar)"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_worker_that_does_not_know_live_is_never_sent_it() {
    let b = Bench::new("old", Some(Vec::new()));
    let job = b.run(5);
    b.until_it_plays(&job).await;
    let refused = b.steer(&job, json!({"values": {"prompt": "piano"}}));
    assert!(refused.unwrap_err().contains("takes no changes"));
    b.ends(&job, JobStatus::Succeeded).await;
    assert_eq!(b.did()[..2], ["take guitar", "again guitar"]);
}
