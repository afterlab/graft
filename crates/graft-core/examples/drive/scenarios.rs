use crate::support::*;
use graft_core::*;
use graft_graph::{EditOp, GraphDoc, Origin, Scope, SelectOp, Transaction};
use serde_json::json;
use std::{collections::BTreeMap, sync::Arc, time::Duration};

const DIAG: &str = "graft.diag@1.0";
const STD: &str = "graft.std@1.0";

fn example(name: &str) -> std::path::PathBuf {
    repo_root().join("docs/contracts/examples").join(name)
}

/// The layers, with a hand-made user file, development file and environment so the order shows.
pub fn layers() {
    let dir = std::env::temp_dir().join(format!("graft-drive-config-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (user, dev) = (dir.join("user.toml"), dir.join("dev.toml"));
    std::fs::write(&user, "data_dir = \"/user/data\"\n[workers]\nmemory_mode = \"model_offload\"\nidle_timeout = 120\n[[models.roots]]\npath = \"/user/models\"\n").unwrap();
    std::fs::write(&dev, "data_dir = \"/dev/data\"\n[cache]\ndisk_gb = 5\n[media]\nffmpeg = \"/opt/ffmpeg/bin/ffmpeg\"\n[[models.roots]]\npath = \"/dev/models\"\nlayout = \"flat\"\n").unwrap();
    let env: BTreeMap<String, std::ffi::OsString> = [
        ("GRAFT_OUTPUT_DIR", "/env/outputs"),
        ("GRAFT_MODEL_DIRS", "/dev/models:/env/extra-models"),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_owned(), v.into()))
    .collect();
    say("defaults: memory_mode auto, idle 600 s, disk cache 20 GiB, no model roots");
    say(
        "user file: data_dir /user/data, memory_mode model_offload, idle 120 s, model root /user/models",
    );
    say("dev file:  data_dir /dev/data, disk_gb 5, [media] ffmpeg, model root /dev/models (flat)");
    say("env:       GRAFT_OUTPUT_DIR /env/outputs, GRAFT_MODEL_DIRS /dev/models:/env/extra-models");
    let (cfg, applied) = Config::load_from(&Layers {
        user_file: Some(user),
        dev_file: Some(dev),
        env,
    })
    .expect("layers");
    for line in applied {
        say(format!(
            "applied: {}",
            line.replace(dir.to_str().unwrap(), "<tmp>")
        ));
    }
    say(format!(
        "result: data_dir {} (dev beats user)",
        cfg.data_dir.display()
    ));
    say(format!(
        "        outputs_dir {} (env beats defaults)",
        cfg.outputs_dir.display()
    ));
    say(format!(
        "        workers memory_mode {} idle {} s (user, untouched by dev)",
        cfg.workers.memory_mode,
        cfg.workers.idle_timeout.as_secs()
    ));
    say(format!(
        "        cache disk_gb {} memory_entries {}",
        cfg.cache.disk_gb, cfg.cache.memory_entries
    ));
    say(format!(
        "        media ffmpeg {:?} ffprobe {:?}",
        cfg.media.ffmpeg, cfg.media.ffprobe
    ));
    let host = |var: &str| {
        (var == "GRAFT_FFPROBE").then(|| std::ffi::OsString::from("/usr/local/bin/ffprobe"))
    };
    say(format!(
        "        worker env (ffprobe only in the host environment): {:?}",
        cfg.media.worker_env(host)
    ));
    for r in &cfg.models.roots {
        say(format!(
            "        model root {} layout {:?} (env list replaces the files' lists, a known root keeps its layout)",
            r.path.display(),
            r.layout
        ));
    }
    let broken = dir.join("broken.toml");
    std::fs::write(&broken, "data_dir = [unclosed").unwrap();
    let err = Config::load_from(&Layers {
        user_file: Some(broken),
        ..Layers::default()
    })
    .unwrap_err();
    say(format!(
        "a broken file is an error, not a silent default: {}",
        err.replace(dir.to_str().unwrap(), "<tmp>")
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let real = Layers::discover(&std::env::current_dir().unwrap());
    let (cfg, applied) = Config::load_from(&real).expect("this machine's layers");
    say(format!(
        "this machine: {} layer(s): {}; {} model root(s); workers memory_mode {}",
        applied.len(),
        applied
            .iter()
            .map(|l| l.split_whitespace().take(2).collect::<Vec<_>>().join(" "))
            .collect::<Vec<_>>()
            .join(", "),
        cfg.models.roots.len(),
        cfg.workers.memory_mode
    ));
}

pub async fn sdxl() {
    for (label, models) in [
        ("models missing (no model roots configured)", false),
        ("with this machine's model roots", true),
    ] {
        say(format!("--- {label}"));
        let engine = start(config(models), true);
        let printer = print_events(&engine);
        if models {
            let report = engine.scan_models().await.expect("scan");
            say(format!(
                "model scan: {} file(s) indexed, {} listed by list_models",
                report.files,
                engine
                    .list_models(ModelQuery::default())
                    .await
                    .unwrap()
                    .len()
            ));
        }
        let doc = engine
            .open_document(DocSource::Path {
                path: example("sdxl-vpred-full.graft"),
            })
            .await
            .expect("open");
        let infos = engine.list_documents().await.unwrap();
        say(format!(
            "open documents: {}",
            infos
                .iter()
                .map(|i| format!(
                    "{} {:?} rev {} dirty {} active {}",
                    i.doc.0,
                    i.title.chars().take(40).collect::<String>(),
                    i.revision,
                    i.dirty,
                    i.active
                ))
                .collect::<Vec<_>>()
                .join("; ")
        ));
        let diags = engine
            .validate(GraphSource::Doc { doc: doc.clone() })
            .await
            .unwrap();
        let mut by_code: BTreeMap<&str, usize> = BTreeMap::new();
        for d in &diags.0 {
            *by_code.entry(&d.code).or_default() += 1;
        }
        say(format!("{} diagnostic(s): {by_code:?}", diags.0.len()));
        for d in diags.0.iter().take(12) {
            say(format!(
                "  {:?} {} node {:?}: {}",
                d.severity,
                d.code,
                d.node.as_ref().map(ToString::to_string),
                d.message
            ));
        }
        match engine
            .run(run_request(GraphSource::Doc { doc }, Origin::Cli))
            .await
        {
            Ok(jobs) => say(format!("run queued: {jobs:?}")),
            Err(CoreError::Invalid { diagnostics }) => say(format!(
                "run refused before queueing: graph is invalid ({} diagnostics, {} errors; first: {})",
                diagnostics.0.len(),
                diagnostics
                    .0
                    .iter()
                    .filter(|d| d.severity == graft_graph::Severity::Error)
                    .count(),
                diagnostics
                    .0
                    .first()
                    .map(|d| format!("{} {}", d.code, d.message))
                    .unwrap_or_default()
            )),
            Err(e) => say(format!("run error: {e}")),
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
        printer.abort();
        engine.shutdown().await;
    }
}

/// Edits from the UI, an agent and the CLI on one document; undo/redo; selection.
pub async fn docs() {
    let engine = start(config(false), false);
    let printer = print_events(&engine);
    let doc = engine
        .open_document(DocSource::New {
            title: "drive: edits".into(),
        })
        .await
        .unwrap();
    let add = |id: &str| EditOp::AddNode {
        scope: Scope::Root,
        id: Some(id.into()),
        ty: format!("{STD}/StringConcat").parse().unwrap(),
        inputs: Default::default(),
        pos: None,
        title: None,
        props: Default::default(),
    };
    let tx = |label: &str, ops: Vec<EditOp>| Transaction {
        ops,
        label: Some(label.into()),
        coalesce: None,
    };
    let a = engine
        .edit_graph(
            doc.clone(),
            tx("UI: add a concat", vec![add("n_a")]),
            None,
            Origin::Ui,
        )
        .await
        .unwrap();
    say(format!(
        "ui edit -> revision {} id_map {:?}",
        a.revision, a.id_map
    ));
    let b = engine
        .edit_graph(
            doc.clone(),
            tx("Agent: add a second concat", vec![add("n_b")]),
            Some(a.revision),
            Origin::Mcp {
                client: "drive-agent".into(),
            },
        )
        .await
        .unwrap();
    say(format!(
        "agent edit based on revision {} -> revision {}",
        a.revision, b.revision
    ));
    match engine
        .edit_graph(
            doc.clone(),
            tx("Agent: stale edit", vec![add("n_c")]),
            Some(a.revision),
            Origin::Mcp {
                client: "drive-agent".into(),
            },
        )
        .await
    {
        Err(e) => say(format!("stale base revision refused: {e}")),
        Ok(_) => say("BUG: stale edit applied"),
    }
    let noop = engine
        .edit_graph(doc.clone(), tx("no-op", vec![]), None, Origin::Cli)
        .await
        .unwrap();
    say(format!(
        "an empty transaction keeps revision {} and sends no event",
        noop.revision
    ));
    let sel = engine
        .set_selection(
            doc.clone(),
            SelectOp::Set(vec![graft_graph::Item::Node(Scope::Root, "n_b".into())]),
            Origin::Mcp {
                client: "drive-agent".into(),
            },
        )
        .await
        .unwrap();
    say(format!(
        "agent selection: {} item(s), revision still {}",
        sel.items.len(),
        engine.graph_revision(&doc)
    ));
    say(format!(
        "undo -> {:?}",
        engine.undo(doc.clone(), Origin::Ui).await.unwrap()
    ));
    say(format!(
        "undo -> {:?}",
        engine.undo(doc.clone(), Origin::Ui).await.unwrap()
    ));
    say(format!(
        "undo on an empty stack -> {:?}",
        engine.undo(doc.clone(), Origin::Ui).await.unwrap()
    ));
    say(format!(
        "redo -> {:?}",
        engine.redo(doc.clone(), Origin::Ui).await.unwrap()
    ));
    let (rev, graph) = engine.get_graph(doc.clone()).await.unwrap();
    say(format!(
        "revision {rev}: nodes {:?}",
        graph
            .nodes
            .keys()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
    ));
    let path = std::env::temp_dir().join(format!("graft-drive-{}.graft", std::process::id()));
    let saved = engine
        .save_document(doc.clone(), Some(path.clone()))
        .await
        .unwrap();
    say(format!(
        "saved {} bytes; dirty now {}",
        std::fs::metadata(&saved).map(|m| m.len()).unwrap_or(0),
        engine.list_documents().await.unwrap()[0].dirty
    ));
    let _ = std::fs::remove_file(saved);
    tokio::time::sleep(Duration::from_millis(200)).await;
    printer.abort();
    engine.shutdown().await;
}

fn primitives() -> GraphDoc {
    graph(
        1,
        "K7 primitives",
        json!({
            "n_list": {"type": format!("{STD}/MakeList"), "inputs": {"items.0": {"value": "red"}, "items.1": {"value": "green"}, "items.2": {"value": "blue"}}},
            "n_cat": {"type": format!("{STD}/StringConcat"), "inputs": {"parts.0": {"value": "colours"}, "parts.1": {"value": "cool"}, "separator": {"value": ": "}}},
        }),
    )
}

fn diag_graph() -> GraphDoc {
    graph(
        2,
        "K7 diagnostic worker",
        json!({
            "n_src": {"type": format!("{DIAG}/TensorSource"), "inputs": {"seed": {"value": 7}, "side": {"value": 192}}},
            "n_save": {"type": format!("{DIAG}/SavePng"), "inputs": {"image": {"from": "n_src:image"}}},
            "n_noise": {"type": format!("{DIAG}/NoiseHash"), "inputs": {"seed": {"value": {"mode": "increment", "value": 40}}, "batch": {"value": 1}, "channels": {"value": 4}, "height": {"value": 16}, "width": {"value": 16}}},
        }),
    )
}

pub async fn run() {
    let engine = start(worker_config(), true);
    for e in engine.environments() {
        say(format!(
            "environment {} state {:?}, plugins {:?}",
            e.id,
            e.state,
            e.plugins.iter().map(|p| p.name.clone()).collect::<Vec<_>>()
        ));
    }
    let printer = print_events(&engine);
    let doc = engine
        .open_document(DocSource::Json {
            graph: primitives(),
        })
        .await
        .unwrap();
    let mut req = run_request(GraphSource::Doc { doc: doc.clone() }, Origin::Cli);
    req.targets = RunTargets::Nodes(vec!["n_cat".into()]);
    let plan = engine.dry_compile(&req).await.unwrap();
    say(
        "primitives graph compiled for the target n_cat (inputs folded to constants, a target itself is not folded):",
    );
    for line in plan.render().lines() {
        say(format!("  {line}"));
    }
    let jobs = engine.run(req).await.unwrap();
    summary(&engine.wait_job(&jobs[0]).await.unwrap());

    say(
        "diagnostic-worker graph (a worker process starts; first run builds nothing if the environment is ready):",
    );
    let diag = engine
        .open_document(DocSource::Json {
            graph: diag_graph(),
        })
        .await
        .unwrap();
    for pass in 1..=2 {
        say(format!("--- run {pass}"));
        let mut req = run_request(GraphSource::Doc { doc: diag.clone() }, Origin::Cli);
        req.approvals = cli_grants();
        let jobs = engine.run(req).await.unwrap();
        let snap = engine.wait_job(&jobs[0]).await.unwrap();
        summary(&snap);
        if let Some(m) = engine.runtime().manifest(&jobs[0]) {
            say(format!(
                "manifest: seeds {:?}, cache hits {} misses {}",
                m.seeds, m.cache.hits, m.cache.misses
            ));
        }
    }
    say("--- count 2 (increment seeds advance per run)");
    let mut req = run_request(GraphSource::Doc { doc: diag.clone() }, Origin::Cli);
    req.count = 2;
    req.targets = RunTargets::Nodes(vec!["n_save".into(), "n_noise".into()]);
    req.approvals = cli_grants();
    req.cache = CacheMode::Off;
    for job in engine.run(req).await.unwrap() {
        engine.wait_job(&job).await.unwrap();
        say(format!(
            "job {} seeds {:?}",
            job.0,
            engine
                .runtime()
                .manifest(&job)
                .map(|m| m.seeds)
                .unwrap_or_default()
        ));
    }
    say(format!(
        "seed store: {}",
        std::fs::read_to_string(engine.config.data_dir.join("seed-state.json"))
            .unwrap_or_default()
            .replace('\n', " ")
    ));
    tokio::time::sleep(Duration::from_millis(300)).await;
    printer.abort();
    engine.shutdown().await;
}

fn recovery_files(engine: &LocalEngine) -> Vec<(String, u64)> {
    std::fs::read_dir(engine.recovery_dir())
        .map(|r| {
            r.flatten()
                .map(|e| {
                    (
                        e.file_name().to_string_lossy().into_owned(),
                        e.metadata().map(|m| m.len()).unwrap_or(0),
                    )
                })
                .collect()
        })
        .unwrap_or_default()
}

pub async fn recovery() {
    let mut cfg = config(false);
    cfg.data_dir = cfg.data_dir.join("drive-recovery");
    let _ = std::fs::remove_dir_all(&cfg.data_dir);
    let engine = start(cfg.clone(), true);
    let doc = engine
        .open_document(DocSource::Json {
            graph: primitives(),
        })
        .await
        .unwrap();
    say(format!(
        "opened {}; recovery files: {:?}",
        doc.0,
        recovery_files(&engine)
    ));
    let tx = Transaction {
        ops: vec![EditOp::AddNode {
            scope: Scope::Root,
            id: Some("n_extra".into()),
            ty: format!("{STD}/StringConcat").parse().unwrap(),
            inputs: Default::default(),
            pos: None,
            title: None,
            props: Default::default(),
        }],
        label: Some("add a node".into()),
        coalesce: None,
    };
    engine
        .edit_graph(doc.clone(), tx, None, Origin::Ui)
        .await
        .unwrap();
    say("edited; waiting for the autosave (interval 1 s)");
    tokio::time::sleep(Duration::from_millis(2500)).await;
    say(format!("recovery files: {:?}", recovery_files(&engine)));
    say("simulated crash: the engine is dropped without shutdown or save");
    drop(engine);
    tokio::time::sleep(Duration::from_millis(300)).await;
    let engine = start(cfg, true);
    let found = engine.list_recovery();
    say(format!(
        "after restart, recoverable: {}",
        found
            .iter()
            .map(|r| format!(
                "{} {:?} saved_at {} {} bytes",
                r.id, r.title, r.saved_at, r.bytes
            ))
            .collect::<Vec<_>>()
            .join("; ")
    ));
    let restored = engine.restore_recovery(&found[0].id).unwrap();
    let (rev, graph) = engine.get_graph(restored.clone()).await.unwrap();
    say(format!(
        "restored as {}: revision {rev}, nodes {:?}, dirty {}",
        restored.0,
        graph
            .nodes
            .keys()
            .map(ToString::to_string)
            .collect::<Vec<_>>(),
        engine.list_documents().await.unwrap()[0].dirty
    ));
    let path = engine.config.data_dir.join("restored.graft");
    engine
        .save_document(restored, Some(path.clone()))
        .await
        .unwrap();
    say(format!(
        "saved; recovery files now: {:?}; recoverable: {}",
        recovery_files(&engine),
        engine.list_recovery().len()
    ));
    let _ = std::fs::remove_file(path);
    engine.shutdown().await;
}

pub async fn recipes() {
    let cfg = config(false);
    let dir = cfg.recipes_dir.clone().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let engine = start(cfg, true);
    let printer = print_events(&engine);
    say(format!(
        "recipes before: {}",
        engine.list_recipes().await.unwrap().len()
    ));
    std::fs::copy(
        example("sdxl-vpred-full.graft"),
        dir.join("sdxl_portrait.graft"),
    )
    .unwrap();
    std::fs::copy(
        example("flux-dev-gguf-sdxl-detail.graft"),
        dir.join("flux_detail.graft"),
    )
    .unwrap();
    std::fs::write(dir.join("broken.graft"), "{ not json").unwrap();
    tokio::time::sleep(Duration::from_millis(1200)).await;
    for r in engine.list_recipes().await.unwrap() {
        say(format!(
            "recipe {} {:?}: {} interface input(s), {} output(s) — {}",
            r.slug,
            r.title.chars().take(40).collect::<String>(),
            r.interface.inputs.len(),
            r.interface.outputs.len(),
            r.description.chars().take(60).collect::<String>()
        ));
    }
    std::fs::remove_file(dir.join("flux_detail.graft")).unwrap();
    tokio::time::sleep(Duration::from_millis(1200)).await;
    say(format!(
        "recipes after removing one: {:?}",
        engine
            .list_recipes()
            .await
            .unwrap()
            .iter()
            .map(|r| r.slug.clone())
            .collect::<Vec<_>>()
    ));
    printer.abort();
    engine.shutdown().await;
    let _ = std::fs::remove_dir_all(dir);
}

/// A side-effect approval for node type `drive.<key>` (each key is its own subject).
fn effect_request(key: &str) -> ApprovalRequest {
    ApprovalRequest {
        id: format!("drive-{}", &key[..4]),
        kind: ApprovalKind::SideEffect {
            node: format!("drive.{key}"),
            effect: "post".into(),
        },
        summary: format!("drive.{key} has a side effect (post) and this run asks to perform it"),
        details: json!({}),
        origin: Origin::Cli,
    }
}

fn show(label: &str, d: &ApprovalDecision) {
    match d {
        ApprovalDecision::Approved { remember } => {
            say(format!("{label}: APPROVED (remember={remember})"))
        }
        ApprovalDecision::Denied { reason } => say(format!(
            "{label}: DENIED: {}",
            reason.clone().unwrap_or_default()
        )),
    }
}

pub async fn approvals() {
    let cfg = worker_config();
    let _ = std::fs::remove_file(cfg.data_dir.join("approvals.json"));
    let (sha_a, sha_b) = ("a".repeat(8), "b".repeat(8));
    let headless = start(cfg.clone(), true);
    let printer = print_events(&headless);

    say("--- headless engine, nothing remembered, no grants");
    show(
        "side_effect",
        &headless
            .request_approval(effect_request(&sha_a))
            .await
            .unwrap(),
    );

    say("--- the app engine asks; its user approves with \"remember\" (writes approvals.json)");
    let app = start(cfg.clone(), false);
    let asker = {
        let app = app.clone();
        let req = effect_request(&sha_a);
        tokio::spawn(async move { app.request_approval(req).await })
    };
    while app.pending_approvals().is_empty() {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    say(format!(
        "app queue: {:?}",
        app.pending_approvals()
            .iter()
            .map(|p| format!("{} {}", p.id, p.kind.tag()))
            .collect::<Vec<_>>()
    ));
    app.resolve_approval("drive-aaaa", ApprovalDecision::Approved { remember: true });
    show("app answer", &asker.await.unwrap().unwrap());
    say(format!(
        "approvals.json: {}",
        std::fs::read_to_string(cfg.data_dir.join("approvals.json"))
            .unwrap()
            .replace('\n', " ")
    ));
    app.shutdown().await;

    say("--- the headless engine again: the remembered entry is honoured, another node is not");
    show(
        "same node",
        &headless
            .request_approval(effect_request(&sha_a))
            .await
            .unwrap(),
    );
    show(
        "other node",
        &headless
            .request_approval(effect_request(&sha_b))
            .await
            .unwrap(),
    );

    say("--- CLI grants (RunRequest.approvals) and an MCP-origin grant for the other node");
    let grant = |origin: Origin| RunConsent {
        origin,
        grants: vec!["side_effect".parse().unwrap()],
    };
    let mut cli_req = effect_request(&sha_b);
    cli_req.origin = Origin::Cli;
    show(
        "CLI origin + --approve side_effect",
        &headless
            .request_approval_with(cli_req, Some(grant(Origin::Cli)))
            .await
            .unwrap(),
    );
    let mut mcp_req = effect_request(&sha_b);
    mcp_req.origin = Origin::Mcp {
        client: "drive-agent".into(),
    };
    show(
        "MCP origin carrying the same grant",
        &headless
            .request_approval_with(
                mcp_req,
                Some(grant(Origin::Mcp {
                    client: "drive-agent".into(),
                })),
            )
            .await
            .unwrap(),
    );
    let subject = RunConsent {
        origin: Origin::Cli,
        grants: vec![format!("side_effect=drive.{sha_a}:post").parse().unwrap()],
    };
    show(
        "CLI grant naming another node",
        &headless
            .request_approval_with(effect_request(&sha_b), Some(subject))
            .await
            .unwrap(),
    );

    say(
        "--- real runs of a side-effect node (graft.diag EffectWrite, requires_approval): your own runs perform it, an agent's run follows the agents row",
    );
    let fx = graph(
        3,
        "K7 effect",
        json!({"n_fx": {"type": format!("{DIAG}/EffectWrite"), "inputs": {"text": {"value": "drive"}}}}),
    );
    let doc = headless
        .open_document(DocSource::Json { graph: fx })
        .await
        .unwrap();
    let mut req = run_request(GraphSource::Doc { doc: doc.clone() }, Origin::Cli);
    req.targets = RunTargets::Nodes(vec!["n_fx".into()]);
    req.approvals = cli_grants();
    run_and_say(
        &headless,
        "CLI origin, no --approve side_effect",
        req.clone(),
    )
    .await;
    let mut mcp = req.clone();
    mcp.origin = Origin::Mcp {
        client: "drive-agent".into(),
    };
    mcp.approvals = vec!["side_effect".parse().unwrap()];
    say(format!(
        "MCP origin, agents row Ask (a side_effect grant in the request is ignored): {}",
        describe_run(headless.run(mcp.clone()).await)
    ));
    headless.set_approval_policy(ApprovalsSection {
        agent_actions: ApprovalMode::Allow,
        ..ApprovalsSection::default()
    });
    run_and_say(&headless, "MCP origin, agents row Allow", mcp).await;
    headless.set_approval_policy(ApprovalsSection::default());
    tokio::time::sleep(Duration::from_millis(300)).await;
    printer.abort();
    headless.shutdown().await;

    say(
        "--- an environment that is not built (the plugin set with the detect plugin has none here): the build needs approval",
    );
    let engine = start(config(false), true);
    for e in engine
        .environments()
        .iter()
        .filter(|e| e.state != graft_workers::EnvState::Ready)
    {
        say(format!(
            "environment {} state {:?}, plugins {:?}",
            e.id,
            e.state,
            e.plugins.iter().map(|p| p.name.clone()).collect::<Vec<_>>()
        ));
    }
    let doc = engine
        .open_document(DocSource::Json {
            graph: diag_graph(),
        })
        .await
        .unwrap();
    say(format!(
        "CLI origin, no grant: {}",
        describe_run(
            engine
                .run(run_request(
                    GraphSource::Doc { doc: doc.clone() },
                    Origin::Cli
                ))
                .await
        )
    ));
    let mut mcp = run_request(
        GraphSource::Doc { doc },
        Origin::Mcp {
            client: "drive-agent".into(),
        },
    );
    mcp.approvals = cli_grants();
    say(format!(
        "MCP origin with a sync_environment grant: {}",
        describe_run(engine.run(mcp).await)
    ));
    say(
        "(a CLI grant here would build the environment; the run scenario shows a worker run in a ready one)",
    );
    engine.shutdown().await;
    let _ = std::fs::remove_file(cfg.data_dir.join("approvals.json"));
    downloads_asked().await;
}

/// A model download clicked in the app (origin Ui, `asked`) needs no second question; one an agent
/// or the app asks for without the click still asks. The declared file points at a closed local port,
/// so nothing is downloaded either way.
async fn downloads_asked() {
    say("--- declared model downloads: the app's Download click is the consent");
    let mut cfg = worker_config();
    let plugin = cfg.data_dir.join("drive-plugins").join("drive.dl");
    std::fs::create_dir_all(&plugin).unwrap();
    let manifest = json!({
        "manifest_version": 1, "name": "drive.dl", "version": "0.1.0", "title": "Drive download", "license": "", "sdk": ">=0.1, <0.2",
        "requires": {}, "environment": null, "archs": [], "opaque_types": [], "nodes": [], "subgraph_nodes": [],
        "manifest_hash": "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945", "code_hash": "",
        "models": [{"id": "tiny", "title": "Tiny file", "kind": "drive_tiny", "source": {"type": "url"},
                    "files": [{"path": "tiny.bin", "size": 10, "sha256": "0".repeat(64), "url": "https://127.0.0.1:9/tiny.bin"}]}]
    });
    std::fs::write(plugin.join("graft-plugin.json"), manifest.to_string()).unwrap();
    cfg.plugin_dirs.push(plugin.clone());
    let headless = start(cfg, true);
    let requests = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let counter = {
        let (rx, n) = (headless.subscribe(), requests.clone());
        tokio::spawn(async move {
            while let Ok(ev) = rx.recv().await {
                if let EngineEvent::ApprovalRequested { req } = ev {
                    n.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    say(format!(
                        "event approval_requested {}: {}",
                        req.kind.tag(),
                        req.summary
                    ));
                }
            }
        })
    };
    for (label, origin, asked) in [
        ("Ui origin, asked (the Download click)", Origin::Ui, true),
        (
            "MCP origin, asked claimed",
            Origin::Mcp {
                client: "drive-agent".into(),
            },
            true,
        ),
        ("Ui origin, not asked", Origin::Ui, false),
    ] {
        let before = requests.load(std::sync::atomic::Ordering::SeqCst);
        let req = ModelDownloadRequest {
            plugin: "drive.dl".into(),
            model: Some("tiny".into()),
            origin,
            approvals: Vec::new(),
            asked,
        };
        let report = headless.download_models(req).await.unwrap();
        tokio::time::sleep(Duration::from_millis(100)).await;
        let error = report
            .outcomes
            .iter()
            .find_map(|o| o.error.as_ref().map(|e| e.message.clone()))
            .unwrap_or_default();
        say(format!(
            "{label}: approval requests {}; outcome: {error}",
            requests.load(std::sync::atomic::Ordering::SeqCst) - before
        ));
    }
    counter.abort();
    headless.shutdown().await;
    let _ = std::fs::remove_dir_all(plugin.parent().unwrap());
}

async fn run_and_say(engine: &LocalEngine, label: &str, req: RunRequest) {
    match engine.run(req).await {
        Ok(jobs) => {
            let snap = engine.wait_job(&jobs[0]).await.unwrap();
            say(format!("{label}: job {:?}", snap.status));
            summary(&snap);
        }
        Err(e) => say(format!("{label}: {}", describe_run(Err(e)))),
    }
}

fn describe_run(r: Result<Vec<graft_engine::JobId>>) -> String {
    match r {
        Ok(jobs) => format!("queued {jobs:?}"),
        Err(e) => format!(
            "refused: {e}{}",
            if let CoreError::Denied { reason } = &e {
                format!(" ({reason})")
            } else {
                String::new()
            }
        ),
    }
}

pub async fn keychain() {
    let store = CredentialStore::new("graft-drive-check");
    let account = format!("dummy-{}", std::process::id());
    let secret = "dummy-secret-for-the-drive-transcript";
    say(format!(
        "service {:?}, account {account:?}; the secret is a dummy value",
        "graft-drive-check"
    ));
    match store.set_async(account.clone(), secret.into()).await {
        Ok(()) => say("stored"),
        Err(e) => return say(format!("store failed: {e}")),
    }
    let back = store.get_async(account.clone()).await;
    say(format!(
        "read back: {}",
        match &back {
            Ok(Some(s)) if s == secret => "the same value (verified, not printed)".to_owned(),
            Ok(Some(_)) => "a DIFFERENT value".into(),
            Ok(None) => "nothing".into(),
            Err(e) => format!("error {e}"),
        }
    ));
    say(format!(
        "delete: {:?}",
        store.delete_async(account.clone()).await
    ));
    say(format!(
        "read after delete: {:?}",
        store.get_async(account.clone()).await
    ));
    say(format!(
        "delete again: {:?}",
        store.delete_async(account).await
    ));
    say(format!(
        "an invalid name is refused: {}",
        store.set("", "x").unwrap_err()
    ));
    say(format!(
        "debug output of the store holds no secret: {store:?}"
    ));
}

/// An out-of-memory failure carries a one-click fix; applying it to the open document makes the next run fit.
pub async fn oom() {
    let engine = start(worker_config(), true);
    let printer = print_events(&engine);
    let graph = graph(
        4,
        "K7 out of memory",
        json!({
            "n_load": {"type": format!("{DIAG}/FakeMemoryModelLoad"), "inputs": {"name": {"value": "fake-big-model"}, "size_mb": {"value": 1536}, "memory_mode": {"value": "gpu"}}},
            "n_use": {"type": format!("{DIAG}/FakeMemoryModelUse"), "inputs": {"model": {"from": "n_load:model"}, "card_mb": {"value": 1024}}},
        }),
    );
    let doc = engine
        .open_document(DocSource::Json { graph })
        .await
        .unwrap();
    let mut req = run_request(GraphSource::Doc { doc: doc.clone() }, Origin::Ui);
    req.targets = RunTargets::Nodes(vec!["n_use".into()]);
    req.approvals = cli_grants();
    let job = engine.run(req.clone()).await.unwrap().remove(0);
    let snap = engine.wait_job(&job).await.unwrap();
    summary(&snap);
    let fix = snap.error.as_ref().and_then(|e| e.fix.clone());
    say(format!(
        "the failure offers: {:?} ({} op(s))",
        fix.as_ref().and_then(|t| t.label.clone()),
        fix.as_ref().map(|t| t.ops.len()).unwrap_or(0)
    ));
    let applied = engine
        .apply_failure_fix(&job, doc.clone(), Origin::Ui)
        .await
        .unwrap();
    say(format!(
        "applied to the open document: revision {:?}",
        applied.map(|a| a.revision)
    ));
    let job = engine.run(req).await.unwrap().remove(0);
    summary(&engine.wait_job(&job).await.unwrap());
    tokio::time::sleep(Duration::from_millis(300)).await;
    printer.abort();
    engine.shutdown().await;
}
