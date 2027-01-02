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
    // Jobs cancelled before they ran push no manifest out.
    for n in 0..KEEP_MANIFESTS + 5 {
        let state = Arc::new(JobState::new(JobId(format!("k{n}")), String::new(), 0));
        rt.inner.retire(&state);
    }
    assert!(rt.manifest(&job(count - 1)).is_some());
    drop(rt);
    let rt = runtime(&dir, 0);
    for n in 0..count {
        let state = Arc::new(JobState::new(job(n), String::new(), 0));
        crate::lock(&rt.inner.jobs).insert(state.id.clone(), state.clone());
        rt.inner.retire(&state);
    }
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
        doc: None,
        files: Vec::new(),
        holding: Default::default(),
        by: None,
        values: Default::default(),
        shown: Default::default(),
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

/// A bumpy ball of about 2 x `n` x `n` triangles as OBJ text.
fn ball(n: usize) -> String {
    let mut text = String::new();
    for i in 0..=n {
        for j in 0..n {
            let (a, b) = (
                std::f64::consts::PI * i as f64 / n as f64,
                std::f64::consts::TAU * j as f64 / n as f64,
            );
            let r = 1.0 + 0.1 * (3.0 * a).sin() * (2.0 * b).cos();
            text += &format!(
                "v {} {} {}\n",
                r * a.sin() * b.cos(),
                r * a.cos(),
                r * a.sin() * b.sin()
            );
        }
    }
    let at = |i: usize, j: usize| i * n + j % n + 1;
    for i in 0..n {
        for j in 0..n {
            let [a, b, c, d] = [at(i, j), at(i, j + 1), at(i + 1, j + 1), at(i + 1, j)];
            text += &format!("f {a} {b} {c}\nf {a} {c} {d}\n");
        }
    }
    text
}

fn remesh_job(dir: &Path, inputs: serde_json::Value) -> JobSpec {
    let doc = serde_json::json!({
        "format": "graft.graph", "version": 1, "id": "t",
        "nodes": {"n_remesh": {"type": "graft.std@1.0/Remesh", "inputs": inputs}},
    });
    job_of(dir, doc, graft_std::std_manifest())
}

fn job_of(dir: &Path, doc: serde_json::Value, std: graft_types::PluginManifest) -> JobSpec {
    use graft_compile::*;
    let folder = dir.to_path_buf();
    let doc: graft_graph::GraphDoc = serde_json::from_value(doc).unwrap();
    struct NoModels;
    impl ModelResolver for NoModels {
        fn resolve(&self, _: &graft_types::ModelRef) -> Option<ResolvedModel> {
            None
        }
    }
    let compile = move || {
        let registry = NodeRegistry::load(vec![std, graft_std::flow_manifest()], &[]).unwrap();
        let hashes = registry
            .plugins()
            .map(|p| (p.manifest.name.clone(), p.impl_hash.clone()))
            .collect();
        let opts = CompileOptions {
            targets: Targets::AllOutputs,
            inputs: Default::default(),
            set: Vec::new(),
            seeds: &JsonSeedState::in_memory(),
            run_index: 0,
            models: &NoModels,
            files: &InputDir::new(folder),
            folder: &graft_std::StdFolder::new(graft_std::BankSource::empty()),
            impl_hashes: &hashes,
            environments: &Default::default(),
        };
        graft_compile::compile(&doc, &registry, &opts)
    };
    JobSpec {
        job: JobId::fresh(),
        title: String::new(),
        compile: Box::new(compile),
        priority: 0,
        cache: CacheMode::Use,
        input_dir: Some(dir.to_path_buf()),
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

/// Remesh reads a file, shows how far it is and records both files, on a computer that has no Python: this runtime has
/// no uv, no environment and no worker.
#[tokio::test(flavor = "multi_thread")]
async fn remesh_runs_without_python() {
    let dir = std::env::temp_dir().join(format!("graft-remesh-node-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("ball.obj"), ball(60)).unwrap();
    let rt = runtime(&dir, 0);
    let mut events = rt.subscribe();
    let set = |v: serde_json::Value| serde_json::json!({"value": v});
    let inputs = serde_json::json!({"file": set(serde_json::json!({"path": "ball.obj"})), "target": set("faces".into()), "count": set(800.into())});
    let job = rt.enqueue(remesh_job(&dir, inputs));
    let end = rt.wait(&job).await.unwrap();
    assert_eq!(end.status, JobStatus::Succeeded, "{end:?}");
    let (mut steps, mut files, mut said) = (Vec::new(), Vec::new(), String::new());
    while let Ok(e) = events.try_recv() {
        match e {
            RunEvent::NodeState {
                state:
                    NodeRunState::Running {
                        step,
                        total,
                        activity,
                    },
                ..
            } => steps.push((step, total, activity)),
            RunEvent::NodeOutputs { outputs, .. } => files.extend(outputs),
            RunEvent::Log { message, .. } => said += &message,
            _ => {}
        }
    }
    assert!(steps.is_sorted_by_key(|s| s.0) && steps.iter().all(|s| s.1 == 100));
    for what in ["reading", "directions", "positions", "faces"] {
        assert!(steps.iter().any(|s| s.2 == what), "{what}: {steps:?}");
    }
    assert!(said.contains("in 1 piece remeshed to"), "{said}");
    files.sort_by(|a, b| a.path.cmp(&b.path));
    let mimes: Vec<&str> = files.iter().map(|f| f.mime.as_str()).collect();
    assert_eq!(mimes, ["model/gltf-binary", "model/obj"]);
    assert_eq!(
        Path::new(&files[0].path),
        dir.join("outputs/remesh_00001.glb")
    );
    assert!(files.iter().all(|f| f.kind == crate::OutputKind::Saved));
    for f in &files {
        let mesh = graft_mesh::load::load(Path::new(&f.path), &f.mime).unwrap();
        assert!(mesh.polygons.abs_diff(800) < 80, "{}", mesh.polygons);
        assert_eq!(mesh.triangles.len(), 2 * mesh.polygons, "quads only");
    }
    drop(rt);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread")]
async fn remesh_stops_and_says_what_is_wrong() {
    let dir = std::env::temp_dir().join(format!("graft-remesh-stop-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("ball.obj"), ball(500)).unwrap();
    std::fs::write(dir.join("broken.glb"), b"no mesh").unwrap();
    let rt = runtime(&dir, 0);
    let set = |v: serde_json::Value| serde_json::json!({"value": v});
    let mut events = rt.subscribe();
    let inputs = serde_json::json!({"file": set(serde_json::json!({"path": "ball.obj"})), "count": set(400_000.into())});
    let job = rt.enqueue(remesh_job(&dir, inputs));
    let begun = async {
        while let Some(e) = events.recv().await {
            if matches!(&e, RunEvent::NodeState { state: NodeRunState::Running { activity, .. }, .. } if activity == "directions")
            {
                return;
            }
        }
    };
    tokio::time::timeout(Duration::from_secs(60), begun)
        .await
        .expect("it begins");
    rt.cancel(&job);
    let end = tokio::time::timeout(Duration::from_secs(20), rt.wait(&job)).await;
    assert_eq!(end.expect("it stops").unwrap().status, JobStatus::Cancelled);
    let broken = serde_json::json!({"file": set(serde_json::json!({"path": "broken.glb"}))});
    let edge = serde_json::json!({"file": set(serde_json::json!({"path": "ball.obj"})), "target": set("edge length".into())});
    for (inputs, says) in [(broken, "broken.glb"), (edge, "set Edge length")] {
        let end = rt
            .wait(&rt.enqueue(remesh_job(&dir, inputs)))
            .await
            .unwrap();
        assert_eq!(end.status, JobStatus::Failed);
        assert!(format!("{:?}", end).contains(says), "{end:?}");
    }
    drop(rt);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A name of an asset in a text that is only known during the run stays text, and the node that reads it says so once. One
/// that the workflow writes is in the manifest: which asset, and the text as it was sent.
#[tokio::test(flavor = "multi_thread")]
async fn a_name_written_during_the_run_is_told_and_the_manifest_lists_the_assets() {
    let dir = std::env::temp_dir().join(format!("graft-names-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // A node that reads a prompt, without Python: PreviewText as if it were one.
    let mut std = graft_std::std_manifest();
    let show = std.nodes.iter_mut().find(|n| n.id == "PreviewText");
    show.unwrap().names_in = Some(vec!["text".into()]);
    let id = format!("as_{:032x}", 1);
    let doc = serde_json::json!({
        "format": "graft.graph", "version": 1, "id": "t",
        "assets": {"mira": {"id": id, "version": 3, "kind": "character", "files": [], "called": "the woman",
            "description": "a woman with a green raincoat"}},
        "nodes": {
            "n_list": {"type": "graft.std@1.0/MakeList", "inputs": {"items.0": {"value": "@mira and @mira"}, "items.1": {"value": "@mira"}}},
            "n_each": {"type": "graft.flow@1.0/Map", "props": {"body": "sg_show", "over": ["text"]}, "inputs": {"text": {"from": "n_list:list"}}},
            "n_show": {"type": "graft.std@1.0/PreviewText", "inputs": {"text": {"value": "@mira walks"}}},
            "n_end": {"type": "graft.std@1.0/PreviewAny", "inputs": {"value": {"from": "n_each:file"}}}
        },
        "subgraphs": {"sg_show": {"title": "Show", "inputs": [{"name": "text", "type": "String"}], "outputs": [{"name": "file", "type": "File<text/plain>", "from": "n_say:file"}],
            "nodes": {"n_say": {"type": "graft.std@1.0/PreviewText", "inputs": {"text": {"from": "$in:text"}}}}}}
    });
    let rt = runtime(&dir, 0);
    let mut events = rt.subscribe();
    let job = rt.enqueue(job_of(&dir, doc, std));
    let end = rt.wait(&job).await.unwrap();
    assert_eq!(end.status, JobStatus::Succeeded, "{end:?}");
    let mut told = Vec::new();
    while let Ok(e) = events.try_recv() {
        if let RunEvent::NodeWarning { node, message, .. } = e {
            told.push((node, message));
        }
    }
    let message = "@mira was written during the run and stays text. Wire an Asset node";
    assert_eq!(told, [("n_each/n_say".to_owned(), message.to_owned())]);
    let manifest = rt.manifest(&job).unwrap();
    assert_eq!(
        (manifest.assets[0].name.as_str(), manifest.assets[0].version),
        ("mira", 3)
    );
    assert_eq!(manifest.prompts.len(), 1);
    assert_eq!(
        manifest.prompts[0].text,
        "a woman with a green raincoat walks"
    );
    // The graph keeps the name and the table, for Restore Graph.
    let kept = manifest.graph.to_string();
    assert!(kept.contains("@mira walks") && kept.contains(&id));
    drop(rt);
    let _ = std::fs::remove_dir_all(&dir);
}
