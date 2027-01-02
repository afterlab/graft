//! Jobs of host nodes with previews, on a disk whose free space the test makes up.

use super::*;
use crate::{
    CacheMode, JobSpec, JobStatus, RuntimeConfig,
    value::{Val, Value},
};
use graft_compile::{ExecTarget, NodePath, Plan, PlanInput, PlanNode};
use graft_protocol::ValueMeta;
use graft_registry::{ModelRegistry, NodeRegistry};
use graft_types::{ConstValue, FileRef, NodeSpec, Type};
use graft_workers::{
    EnvManager, HostData, HostTensor, HostValue, TensorBundle, UvLocator, WorkerPool, WorkersConfig,
};
use serde_json::json;
use std::sync::atomic::{AtomicU64, Ordering};

const SIDE: u64 = 48;

struct Stage {
    rt: Runtime,
    dir: PathBuf,
}

impl Drop for Stage {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// An empty folder, with links in the way of the temporary folder resolved.
pub(crate) fn folder(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("graft-storage-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn stage(name: &str, limits: StorageLimits) -> Stage {
    let dir = folder(name);
    let rt = runtime(&dir, limits);
    Stage { rt, dir }
}

pub(crate) fn runtime(dir: &Path, limits: StorageLimits) -> Runtime {
    let text = |name: &str| dir.join(name).to_string_lossy().into_owned();
    let workers = WorkersConfig::new(graft_protocol::WorkerDirs {
        temp: text("worker-temp"),
        cache: text("worker"),
        outputs: text("outputs"),
    });
    let envs = Arc::new(EnvManager::new(
        UvLocator { explicit: None },
        dir.to_path_buf(),
    ));
    let mut config = RuntimeConfig::new(dir, dir.join("outputs"));
    config.results.keep_free = 0;
    config.temp_bytes = limits.temp;
    config.disk_cache_bytes = limits.cache;
    config.keep_free_bytes = limits.keep_free;
    let rt = Runtime::new(
        config,
        Arc::new(NodeRegistry::load(Vec::new(), &[]).unwrap()),
        Arc::new(ModelRegistry::open(Vec::new(), dir.join("models.json")).unwrap()),
        Arc::new(WorkerPool::new(workers, envs)),
    );
    rt.set_rust_nodes(|entry| (entry == "t.files").then(files_node));
    rt
}

/// Writes `t1-1.bin` (its output) and `t1-2.bin`, which nothing names.
fn files_node() -> &'static graft_std::RustNode {
    static NODE: std::sync::LazyLock<graft_std::RustNode> =
        std::sync::LazyLock::new(|| graft_std::RustNode {
            spec: files_spec(),
            run: |ctx, _| {
                let dir = ctx.temp_dir.expect("a session folder");
                std::fs::create_dir_all(dir)?;
                std::fs::write(dir.join("t1-1.bin"), [1; 5000])?;
                std::fs::write(dir.join("t2-2.bin"), [2; 5000])?;
                let file = ConstValue::File(FileRef {
                    path: dir.join("t1-1.bin").to_string_lossy().into_owned(),
                    sha256: None,
                });
                Ok([(PortName::new("file"), graft_std::RValue::Const(file))].into())
            },
            want: None,
        });
    &NODE
}

pub(crate) fn files_spec() -> NodeSpec {
    serde_json::from_value(json!({
        "id": "Files", "version": "1.0", "title": "", "category": "t", "inputs": [],
        "outputs": [{"name": "file", "ty": "File<application/octet-stream>"}],
        "implementations": [{"worker": "rust", "entry": "t.files"}]
    }))
    .unwrap()
}

fn std_spec(id: &str) -> NodeSpec {
    let nodes = graft_std::std_manifest().nodes;
    let found = nodes.into_iter().find(|n| n.id == id);
    found.expect("a node of graft.std")
}

pub(crate) fn node(path: &str, spec: NodeSpec, entry: &str, key: Option<u32>) -> PlanNode {
    PlanNode {
        path: NodePath(path.into()),
        ty: "t@1.0/Any".parse().unwrap(),
        spec: Arc::new(spec),
        inputs: BTreeMap::new(),
        coercions: BTreeMap::new(),
        output_types: BTreeMap::new(),
        key: key.map(|n| cache_key(path, n)),
        hash: cache_key(path, key.unwrap_or_default()),
        exec: ExecTarget::Rust {
            entry: entry.into(),
        },
        resources: Default::default(),
        effect: None,
    }
}

fn cache_key(path: &str, n: u32) -> CacheKey {
    CacheKey(*blake3::hash(format!("{path}{n}").as_bytes()).as_bytes())
}

pub(crate) fn plan(nodes: Vec<PlanNode>) -> Plan {
    let empty = json!({"format": "graft.graph", "version": 1, "id": "t", "nodes": {}});
    Plan {
        seeds_given: false,
        graph_id: "t".into(),
        nodes,
        regions: Vec::new(),
        outputs: Vec::new(),
        resolved: serde_json::from_value(empty).unwrap(),
        seeds: BTreeMap::new(),
        diagnostics: Default::default(),
        folded: Vec::new(),
        assets: Default::default(),
        reads: None,
    }
}

/// A batch of two noisy pictures.
fn pictures(n: u32) -> Arc<HostValue> {
    let mut state = n.wrapping_mul(2_654_435_761) | 1;
    let noise = std::iter::repeat_with(|| {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state as u8
    });
    let tensor = HostTensor {
        name: "image".into(),
        dtype: "U8".into(),
        shape: vec![2, SIDE, SIDE, 3],
        data: noise.take((2 * SIDE * SIDE * 3) as usize).collect(),
    };
    Arc::new(HostValue {
        ty: Type::Image,
        meta: ValueMeta::Image {
            batch: 2,
            height: SIDE as u32,
            width: SIDE as u32,
            channels: 3,
        },
        data: HostData::Bundle(TensorBundle {
            tensors: vec![tensor],
            meta: serde_json::Value::Null,
        }),
    })
}

impl Stage {
    fn enqueue(&self, plan: Plan, doc: Option<&str>) -> JobId {
        self.rt.enqueue(JobSpec {
            job: JobId::fresh(),
            title: String::new(),
            compile: Box::new(move || Ok(plan)),
            priority: 0,
            cache: CacheMode::Use,
            input_dir: None,
            outputs_dir: None,
            batch: None,
            doc: doc.map(str::to_owned),
            files: Vec::new(),
            holding: Default::default(),
            by: None,
            values: Default::default(),
            shown: Default::default(),
        })
    }

    async fn ended(&self, job: &JobId) -> Vec<OutputRecord> {
        let end = tokio::time::timeout(Duration::from_secs(20), self.rt.wait(job)).await;
        let end = end.expect("the job ends").unwrap();
        assert_eq!(end.status, JobStatus::Succeeded, "{:?}", end.error);
        end.outputs
    }

    /// Run `n`: a Pick over two pictures only this run has, with the first picked, and a text of its own.
    fn previews(&self, n: u32) -> Plan {
        let port = PortName::new;
        let made = Value {
            v: Val::Host(pictures(n)),
            id: *blake3::hash(&n.to_le_bytes()).as_bytes(),
        };
        let source = node("source", files_spec(), "t.files", Some(n));
        let outs = Outs::from([(port("file"), made)]);
        self.rt.inner.remember(&source.key.unwrap(), Arc::new(outs));
        let mut pick = node("pick", std_spec("Pick"), graft_std::PICK, Some(n));
        let link = PlanInput::Link {
            node: 0,
            port: port("file"),
        };
        let one = PlanInput::Const(ConstValue::String("1".into()));
        pick.inputs = BTreeMap::from([(port("images"), link), (port("pick"), one)]);
        let mut text = node("text", std_spec("PreviewText"), "std.preview_text", Some(n));
        let words = ConstValue::String(format!("run {n}"));
        text.inputs = BTreeMap::from([(port("text"), PlanInput::Const(words))]);
        plan(vec![source, pick, text])
    }

    async fn run(&self, n: u32, doc: Option<&str>) -> Vec<OutputRecord> {
        let job = self.enqueue(self.previews(n), doc);
        let mut outputs = self.ended(&job).await;
        outputs.sort_by_key(|o| (o.node.clone(), o.index)); // they come as their nodes finish
        assert_eq!(outputs.len(), 3, "two candidates and a text");
        outputs
    }

    fn session(&self) -> u64 {
        tree_size(&self.rt.config.temp_dir)
    }

    fn set_free(&self, free: impl Fn(&Path) -> Option<u64> + Send + Sync + 'static) {
        self.rt.inner.storage.set_free(free);
    }
}

fn there(outputs: &[OutputRecord]) -> bool {
    outputs.iter().all(|o| o.path.is_file())
}

fn gone(outputs: &[OutputRecord]) -> bool {
    outputs.iter().all(|o| !o.path.exists())
}

const PLENTY: StorageLimits = StorageLimits {
    temp: 1 << 40,
    cache: 1 << 40,
    keep_free: 0,
};

/// The night of a long batch, small: the session folder stays under its limit, the newest previews open.
#[tokio::test(flavor = "multi_thread")]
async fn a_thousand_runs_with_previews_stay_under_the_limit() {
    let limit = 400_000;
    let s = stage(
        "soak",
        StorageLimits {
            temp: limit,
            ..PLENTY
        },
    );
    let saved = s.dir.join("outputs/kept.png");
    std::fs::write(&saved, b"saved").unwrap();
    let mut changes = s.rt.subscribe_storage();
    let (mut most, mut made, mut removed, mut last) = (0, 0, 0, Vec::new());
    for n in 0..1000 {
        last = s.run(n, Some("doc")).await;
        made += last.iter().map(|o| o.bytes).sum::<u64>();
        assert!(there(&last), "run {n} shows what it made");
        most = most.max(s.session());
        while let Ok(change) = changes.try_recv() {
            removed += change.removed.len();
        }
    }
    assert!(made > 20 * limit, "the runs made {made} bytes");
    assert!(most <= limit, "{most} bytes at the most");
    assert!(there(&last) && saved.is_file());
    assert!(
        removed > 2900,
        "who shows a removed preview is told: {removed}"
    );
    let state = s.rt.storage().await;
    assert_eq!(state.temp.bytes, s.session());
    println!(
        "1000 runs made {made} bytes; the session folder held {most} at the most (limit {limit})"
    );
}

/// Each choice in Preferences asks by itself, and the answers are worked on in any order.
#[tokio::test(flavor = "multi_thread")]
async fn of_two_limits_the_one_set_last_holds() {
    let s = stage("order", PLENTY);
    let keep = |keep_free| StorageLimits {
        keep_free,
        ..PLENTY
    };
    let first = s.rt.set_storage_limits(keep(1));
    let last = s.rt.set_storage_limits(keep(2));
    assert_eq!(last.await.keep_free, 2);
    assert_eq!(first.await.keep_free, 2);
    assert_eq!(s.rt.storage_limits().keep_free, 2);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_cached_result_whose_preview_went_is_made_again() {
    let s = stage("again", PLENTY);
    let first = s.run(1, None).await;
    let again = s.run(1, None).await;
    assert_eq!(first[0].path, again[0].path, "from the cache");
    let cleared = s.rt.clear_temp().await;
    assert!(cleared.bytes > 0 && gone(&first), "{cleared:?}");
    let seen = s.rt.snapshot(&first[0].job).unwrap();
    assert!(
        seen.outputs.iter().all(|o| o.removed),
        "the history can say so"
    );
    let made = s.run(1, None).await;
    assert!(there(&made) && made[0].path != first[0].path);
}

#[tokio::test(flavor = "multi_thread")]
async fn what_somebody_uses_stays() {
    let s = stage("used", StorageLimits { temp: 0, ..PLENTY });
    let open = Arc::new(Mutex::new(OpenDocuments::default()));
    crate::lock(&open).docs = ["a", "b"].map(String::from).into();
    let ask = open.clone();
    s.rt.set_open_documents(move || crate::lock(&ask).clone());

    let old = s.run(1, Some("a")).await;
    let shown = s.run(2, Some("a")).await; // in place of the ones before
    let held = s.run(3, None).await;
    s.rt.hold_files("viewer", &[held[0].path.clone()]);
    let leased = s.run(4, None).await;
    s.rt.lease_files(&leased);
    let named = s.run(5, None).await;
    crate::lock(&open).files = vec![named[0].path.clone()];
    let newest = s.run(6, None).await;
    assert!(gone(&old), "nothing shows them any more");
    assert!(there(&shown) && there(&held[..1]) && there(&leased) && there(&named[..1]));
    assert!(
        gone(&held[1..]) && gone(&named[1..]),
        "the others of that job went"
    );
    assert!(there(&newest), "what just ended, also with a limit of 0");

    s.rt.hold_files("viewer", &[]);
    *crate::lock(&open) = OpenDocuments::default(); // both closed
    s.rt.clear_temp().await;
    assert!(gone(&shown) && gone(&held) && gone(&named) && gone(&newest));
    assert!(there(&leased));
}

#[tokio::test(flavor = "multi_thread")]
async fn files_between_nodes_go_with_the_job_unless_a_result_names_them() {
    let s = stage("between", PLENTY);
    let one = |key| plan(vec![node("n", files_spec(), "t.files", key)]);
    // Nothing reads the node: it runs when it is an output of the plan.
    let run = |key| {
        let mut p = one(key);
        p.outputs = vec![graft_compile::PlanOutput {
            node: 0,
            port: PortName::new("file"),
            name: None,
        }];
        p
    };
    let folder = |job: &JobId| s.rt.config.temp_dir.join(&job.0);
    let uncached = s.enqueue(run(None), None);
    s.ended(&uncached).await;
    assert!(!folder(&uncached).exists());
    let cached = s.enqueue(run(Some(1)), None);
    s.ended(&cached).await;
    assert!(
        folder(&cached).join("t1-1.bin").is_file(),
        "the cached result is this file"
    );
    assert!(!folder(&cached).join("t2-2.bin").exists());
    s.rt.clear_results().await;
    s.run(1, None).await;
    assert!(!folder(&cached).exists(), "no result names it now");
}

/// A link in a job's folder, or in place of it, is never followed out of the session folder.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn a_link_is_removed_and_never_followed() {
    use std::os::unix::fs::symlink;
    let s = stage("links", PLENTY);
    let mine = s.dir.join("mine");
    std::fs::create_dir_all(mine.join("deep")).unwrap();
    for name in ["photo.png", "deep/other.png"] {
        std::fs::write(mine.join(name), b"mine").unwrap();
    }
    let all_there = || mine.join("photo.png").is_file() && mine.join("deep/other.png").is_file();

    // Links the job leaves in its own folder, also inside a folder it wrote.
    let job = JobId::fresh();
    let folder = s.rt.config.temp_dir.join(&job.0);
    std::fs::create_dir_all(folder.join("material")).unwrap();
    symlink(&mine, folder.join("a")).unwrap();
    symlink(mine.join("photo.png"), folder.join("b.png")).unwrap();
    symlink(&mine, folder.join("material/c")).unwrap();
    s.rt.inner.job_files_done(&job, &[]);
    assert!(!folder.exists() && all_there());

    // The whole folder swapped for a link after the job ended.
    let outputs = s.run(1, None).await;
    let folder = outputs[0].path.parent().unwrap().to_owned();
    std::fs::remove_dir_all(&folder).unwrap();
    symlink(&mine, &folder).unwrap();
    let name = outputs[0].path.file_name().unwrap();
    std::fs::write(mine.join(name), b"mine too").unwrap();
    s.rt.clear_temp().await;
    assert!(all_there() && mine.join(name).is_file());

    // The same in the disk cache.
    let cache = &s.rt.config.cache_dir;
    symlink(&mine, cache.join("ab")).unwrap();
    let key = "cd".repeat(32);
    std::fs::create_dir_all(cache.join("cd")).unwrap();
    symlink(&mine, cache.join("cd").join(&key)).unwrap();
    s.rt.clear_disk_cache().await;
    assert!(all_there());
}

/// Too little space: the previews go first, then the oldest cache entries; the queue pauses only when that is not
/// enough, says why once, and goes on by itself.
#[tokio::test(flavor = "multi_thread")]
async fn a_full_disk_pauses_the_queue_until_there_is_room() {
    let s = stage("full", PLENTY);
    // A disk of 1 MB that others filled up to `other`.
    let other = Arc::new(AtomicU64::new(0));
    let (used, root) = (other.clone(), s.dir.clone());
    s.set_free(move |_| {
        let ours = tree_size(&root.join("tmp")) + tree_size(&root.join("cache"));
        Some(1_000_000u64.saturating_sub(ours + used.load(Ordering::Relaxed)))
    });
    let store = |n: u32| {
        let item = crate::cache::Item::Bundle(pictures(n));
        let ports = vec![(PortName::new("image"), item, [0; 32])];
        let inner = &s.rt.inner;
        inner
            .disk
            .store(&cache_key("disk", n), ports, vec![])
            .unwrap()
    };
    let entry = store(1);
    store(2);
    let old = s.run(1, None).await;
    s.run(2, None).await;
    let limits = StorageLimits {
        keep_free: 100_000,
        ..PLENTY
    };
    s.rt.set_storage_limits(limits).await;
    assert!(there(&old) && s.rt.queue_pause().is_none());

    // 10 kB short: an old preview is enough.
    let ours = || tree_size(&s.dir.join("tmp")) + tree_size(&s.dir.join("cache"));
    let short = |by: u64| other.store(900_000 + by - ours(), Ordering::Relaxed);
    short(10_000);
    assert!(s.rt.inner.make_room(None));
    assert!(gone(&old));
    assert_eq!(s.rt.inner.disk.usage().0, 2, "the cache is not touched yet");
    // More: the oldest entry of the cache.
    short(entry / 2);
    assert!(s.rt.inner.make_room(None));
    assert_eq!(s.rt.inner.disk.usage().0, 1);
    // An entry finds no room: the one before it is not pushed out for nothing.
    short(0);
    assert!(!s.rt.inner.room_for(500_000));
    assert_eq!(s.rt.inner.disk.usage().0, 1);

    // More than Graft has: the queue waits.
    let mut events = s.rt.subscribe();
    other.store(2_000_000, Ordering::Relaxed);
    let jobs = [3, 4, 5].map(|n| s.enqueue(s.previews(n), None));
    tokio::time::sleep(LOOK_EVERY * 10).await;
    for job in &jobs {
        let snap = s.rt.snapshot(job).unwrap();
        assert_eq!(snap.status, JobStatus::Queued);
        assert!(snap.paused.unwrap().starts_with("Paused: disk space."));
    }
    assert_eq!(s.rt.queued(), jobs, "they keep their places");
    let pause = s.rt.storage().await.paused.unwrap();
    assert_eq!(
        (pause.reason, pause.free, pause.needed),
        (PauseReason::DiskSpace, 0, 100_000)
    );
    s.rt.cancel(&jobs[1]);
    assert_eq!(
        s.rt.snapshot(&jobs[1]).unwrap().status,
        JobStatus::Cancelled
    );

    other.store(0, Ordering::Relaxed);
    for job in [&jobs[0], &jobs[2]] {
        assert!(!s.ended(job).await.is_empty());
    }
    assert!(s.rt.queue_pause().is_none());
    let mut said = Vec::new();
    while let Ok(event) = events.try_recv() {
        if let crate::RunEvent::Log {
            source, message, ..
        } = event
            && source == "queue"
        {
            said.push(message);
        }
    }
    assert_eq!(
        said.len(),
        2,
        "one message for the pause, one for its end: {said:?}"
    );
}

/// The same on a real volume of 100 to 1000 MB: `TMPDIR=<folder on it> cargo test -p graft-engine small_volume -- --ignored`.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs a small volume as TMPDIR"]
async fn a_small_volume_never_fills_up() {
    let s = stage("volume", PLENTY);
    let free = || graft_registry::download::free_bytes(&s.dir).unwrap();
    let size = free();
    assert!(
        size < 1_000_000_000,
        "TMPDIR is on a disk with {size} bytes free"
    );
    let inner = &s.rt.inner;
    let half_written = || std::fs::read_dir(s.dir.join("cache/tmp")).map_or(0, |d| d.count());
    let entry = |n: u32| {
        let tensor = HostTensor {
            name: "image".into(),
            dtype: "U8".into(),
            shape: vec![10_000_000],
            data: vec![n as u8; 10_000_000],
        };
        let value = HostValue {
            ty: Type::Image,
            meta: ValueMeta::None,
            data: HostData::Bundle(TensorBundle {
                tensors: vec![tensor],
                meta: serde_json::Value::Null,
            }),
        };
        let item = Item::Bundle(Arc::new(value));
        inner.store(
            &cache_key("v", n),
            vec![(PortName::new("image"), item, [0; 32])],
            vec![],
            false,
        )
    };
    let many = (3 * size / 10_000_000) as u32;

    // No reserve: the disk really is full at times, and an entry takes the place of older ones.
    for n in 0..many {
        entry(n).unwrap_or_else(|e| panic!("entry {n}: {e}"));
        assert_eq!(half_written(), 0);
    }
    println!(
        "{many} entries of 10 MB on {size} bytes: {} stay",
        inner.disk.usage().0
    );
    // With one: it holds, also while previews are made.
    let keep_free = size / 4;
    s.rt.set_storage_limits(StorageLimits {
        keep_free,
        ..PLENTY
    })
    .await;
    let mut least = free();
    for n in many..2 * many {
        entry(n).unwrap();
        s.run(n, Some("doc")).await;
        least = least.min(free());
    }
    assert!(least + 1_000_000 >= keep_free, "{least} of {keep_free}");
    println!("with {keep_free} kept free, {least} was the least");
    // Something else fills the disk, and Graft has nothing left that may go.
    s.rt.clear_disk_cache().await;
    s.rt.clear_temp().await;
    let other = s.dir.join("other.bin");
    let mut file = std::fs::File::create(&other).unwrap();
    while std::io::Write::write_all(&mut file, &[1; 1 << 20]).is_ok() {}
    drop(file);
    let job = s.enqueue(s.previews(9_000_000), None);
    while s.rt.queue_pause().is_none() {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    println!("{}", s.rt.queue_pause().unwrap().message);
    assert_eq!(s.rt.snapshot(&job).unwrap().status, JobStatus::Queued);
    std::fs::remove_file(&other).unwrap();
    s.ended(&job).await;
    assert!(s.rt.queue_pause().is_none());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_pause_with_nothing_left_to_run_ends() {
    let s = stage(
        "nothing",
        StorageLimits {
            keep_free: 1000,
            ..PLENTY
        },
    );
    s.set_free(|_| Some(0));
    let job = s.enqueue(s.previews(1), None);
    while s.rt.queue_pause().is_none() {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    s.rt.cancel(&job);
    let calm = async {
        while s.rt.queue_pause().is_some() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };
    tokio::time::timeout(Duration::from_secs(5), calm)
        .await
        .expect("nothing waits");
}

/// The outputs can lie on another disk, which has to be nearly full to stop the queue.
#[tokio::test(flavor = "multi_thread")]
async fn a_full_outputs_disk_pauses_too() {
    let keep_free = 5 * GB;
    let s = stage(
        "outputs",
        StorageLimits {
            keep_free,
            ..PLENTY
        },
    );
    let left = Arc::new(AtomicU64::new(2 * GB));
    let (free, outputs) = (left.clone(), s.dir.join("outputs"));
    s.set_free(move |p| {
        let there = p.starts_with(&outputs);
        Some(if there {
            free.load(Ordering::Relaxed)
        } else {
            100 * GB
        })
    });
    s.run(1, None).await;
    left.store(1000, Ordering::Relaxed);
    let job = s.enqueue(s.previews(2), None);
    while s.rt.queue_pause().is_none() {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(s.rt.queue_pause().unwrap().folder, s.dir.join("outputs"));
    left.store(2 * GB, Ordering::Relaxed);
    s.ended(&job).await;
}

/// Leftovers of an engine that ended go at the next start; those of one that runs stay.
#[tokio::test(flavor = "multi_thread")]
async fn a_start_removes_what_was_left_half_written() {
    let dir = folder("leftovers");
    let other = dir.join("tmp/session-1");
    std::fs::create_dir_all(&other).unwrap();
    let lock = std::fs::File::create(other.join(".lock")).unwrap();
    lock.try_lock().unwrap();
    let part = |pid: u32| {
        dir.join("cache/tmp")
            .join(format!("{}-{pid}", "ab".repeat(32)))
    };
    for pid in [1, 4_000_000] {
        std::fs::create_dir_all(part(pid)).unwrap();
        std::fs::write(part(pid).join("t1.safetensors"), [0; 100]).unwrap();
    }
    std::fs::create_dir_all(dir.join("cache/tmp/notes")).unwrap();
    let s = Stage {
        rt: runtime(&dir, PLENTY),
        dir: dir.clone(),
    };
    assert!(part(1).is_dir(), "its engine still runs");
    assert!(!part(4_000_000).exists());
    assert!(dir.join("cache/tmp/notes").is_dir(), "not Graft's");
    drop(s);
}
