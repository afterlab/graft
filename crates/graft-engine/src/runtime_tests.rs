use super::*;
use graft_workers::{EnvManager, UvLocator, WorkersConfig};

fn runtime(dir: &Path, keep_free: u64) -> Runtime {
    let text = |name: &str| dir.join(name).to_string_lossy().into_owned();
    let workers = WorkersConfig::new(graft_protocol::WorkerDirs {
        temp: text("temp"),
        cache: text("worker"),
        outputs: text("outputs"),
    });
    let envs = Arc::new(EnvManager::new(
        UvLocator { explicit: None },
        dir.to_path_buf(),
    ));
    let mut config = RuntimeConfig::new(dir, dir.join("outputs"));
    config.results.keep_free = keep_free;
    Runtime::new(
        config,
        Arc::new(NodeRegistry::load(Vec::new(), &[]).unwrap()),
        Arc::new(ModelRegistry::open(Vec::new(), dir.join("models.json")).unwrap()),
        Arc::new(WorkerPool::new(workers, envs)),
    )
}

fn manifest(job: &JobId) -> crate::RunManifest {
    serde_json::from_value(serde_json::json!({
        "format": "graft.manifest", "version": 1, "job": job.0, "created": "", "app": {"version": "", "os": ""},
        "graph": {}, "seeds": {}, "models": [], "plugins": [], "workers": [], "outputs": [],
        "timings": {"total_ms": 0, "nodes": {}}, "cache": {"hits": 0, "misses": 0}
    }))
    .unwrap()
}

#[tokio::test]
async fn a_long_session_keeps_the_last_jobs_only() {
    let dir = std::env::temp_dir().join(format!("graft-retire-{}", std::process::id()));
    let rt = runtime(&dir, 0);
    let job = |n: usize| JobId(format!("j{n:05}"));
    let waiting = Arc::new(JobState::new(JobId("waiting".into()), String::new(), 0));
    crate::lock(&rt.inner.jobs).insert(waiting.id.clone(), waiting.clone());
    let count = KEEP_JOBS + 500;
    for n in 0..count {
        let state = Arc::new(JobState::new(job(n), String::new(), 0));
        *crate::lock(&state.manifest) = Some(manifest(&state.id));
        crate::lock(&rt.inner.jobs).insert(state.id.clone(), state.clone());
        rt.inner.retire(&state);
    }
    assert_eq!(rt.jobs().len(), KEEP_JOBS + 1); // and the one that has not ended
    assert!(rt.snapshot(&waiting.id).is_some());
    let with_manifest = (0..count)
        .filter(|n| rt.manifest(&job(*n)).is_some())
        .count();
    assert_eq!(with_manifest, KEEP_MANIFESTS);
    assert!(rt.manifest(&job(count - 1)).is_some());
    assert!(rt.snapshot(&job(count - KEEP_JOBS)).is_some());
    assert!(rt.snapshot(&job(count - KEEP_JOBS - 1)).is_none());
    drop(rt);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn a_job_that_ended_before_anybody_waited_is_not_waited_for() {
    let dir = std::env::temp_dir().join(format!("graft-wait-{}", std::process::id()));
    let rt = runtime(&dir, 0);
    let job = rt.enqueue(JobSpec {
        job: JobId::fresh(),
        title: String::new(),
        compile: Box::new(|| Err(graft_graph::Diagnostics::default())),
        priority: 0,
        cache: CacheMode::Use,
        input_dir: None,
        outputs_dir: None,
        batch: None,
    });
    while rt.snapshot(&job).unwrap().status != JobStatus::Failed {
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
    let end = tokio::time::timeout(Duration::from_secs(5), rt.wait(&job)).await;
    assert_eq!(
        end.expect("it has ended").unwrap().status,
        JobStatus::Failed
    );
    drop(rt);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A result of one megabyte on the host.
fn result() -> Arc<Outs> {
    let tensor = graft_workers::HostTensor {
        name: "image".into(),
        dtype: "U8".into(),
        shape: vec![1_000_000],
        data: vec![1; 1_000_000],
    };
    let v = crate::value::Val::Host(Arc::new(graft_workers::HostValue {
        ty: graft_types::Type::Image,
        meta: graft_protocol::ValueMeta::None,
        data: graft_workers::HostData::Bundle(graft_workers::TensorBundle {
            tensors: vec![tensor],
            meta: serde_json::Value::Null,
        }),
    }));
    let value = crate::value::Value { v, id: [0; 32] };
    Arc::new(Outs::from([(graft_types::PortName::new("image"), value)]))
}

#[tokio::test]
async fn results_go_when_the_system_runs_low_on_memory() {
    assert!(graft_workers::host::ram().is_some());
    let dir = std::env::temp_dir().join(format!("graft-relieve-{}", std::process::id()));
    let rt = runtime(&dir, 0);
    for n in 0..3 {
        rt.inner.remember(&CacheKey([n; 32]), result());
    }
    let kept = rt.memory_state().results;
    assert_eq!((kept.entries, kept.ram_bytes), (3, 3_000_000));
    let cleared = rt.clear_results().await;
    assert_eq!((cleared.entries, cleared.ram_bytes), (3, 3_000_000));
    assert_eq!(cleared.after.results.entries, 0);
    drop(rt);

    // No machine has this much to spare.
    let rt = runtime(&dir, u64::MAX);
    let mut events = rt.subscribe();
    rt.inner.remember(&CacheKey([0; 32]), result());
    assert_eq!(rt.memory_state().results.entries, 0);
    assert!(
        matches!(events.try_recv(), Ok(RunEvent::Log { message, .. }) if message.contains("of memory left"))
    );
    drop(rt);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A node's warning is said again when its result comes from the cache. The memory of one session knows it; a hit of the
/// disk cache in the next session has it from the entry.
#[tokio::test]
async fn a_warning_is_said_again_for_a_disk_cache_hit_of_the_next_session() {
    let dir = std::env::temp_dir().join(format!("graft-warned-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let (said, quiet) = (CacheKey([7; 32]), CacheKey([8; 32]));
    let one = || {
        vec![(
            graft_types::PortName::new("n"),
            crate::cache::Item::Const(graft_types::ConstValue::Int(1)),
            [0; 32],
        )]
    };
    let first = runtime(&dir, 0);
    let words = vec!["the input mask is not read by this model".to_owned()];
    first.inner.disk.store(&said, one(), words.clone()).unwrap();
    first.inner.disk.store(&quiet, one(), Vec::new()).unwrap();
    drop(first);

    let second = runtime(&dir, 0);
    assert!(
        crate::lock(&second.inner.warned).is_empty(),
        "a new session knows nothing yet"
    );
    second.inner.restore_warnings(&said);
    second.inner.restore_warnings(&quiet);
    second.inner.restore_warnings(&CacheKey([9; 32]));
    assert_eq!(crate::lock(&second.inner.warned).get(&said), Some(&words));
    assert_eq!(
        crate::lock(&second.inner.warned).len(),
        1,
        "no entry, or none that warned, adds nothing"
    );
    // What this session saw when it made the result is the newer word.
    let newer = vec!["newer".to_owned()];
    crate::lock(&second.inner.warned).insert(said, newer.clone());
    second.inner.restore_warnings(&said);
    assert_eq!(crate::lock(&second.inner.warned).get(&said), Some(&newer));
    drop(second);
    let _ = std::fs::remove_dir_all(&dir);
}
