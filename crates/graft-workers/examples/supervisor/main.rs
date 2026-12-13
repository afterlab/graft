//! Supervisor transcripts on the CPU with the diagnostic plugin: environment creation from the core
//! pack lock, kill -9 mid-task, cancel, hang → kill after grace, idle shutdown, print spam, a slow
//! plugin import shown as start-up progress, crash backoff → disabled (kept through re-plans and
//! rebuilds until enable), an unresponsive worker,
//! and model commands matched to their replies.
//!
//! `cargo run -p graft-workers --example supervisor -- <scenario> [--approve-downloads]`
//! Scenarios: env, plan, outdated, kill, cancel, hang, idle, spam, slow-import, crash-loop, unresponsive,
//! models.
//! Uses `GRAFT_DATA_DIR` for the environment (else a temp folder). Run with
//! `CUDA_VISIBLE_DEVICES=` so torch never creates a CUDA context.

mod common;
mod crash_loop;
mod outdated;

use common::*;
use graft_protocol::*;
use graft_workers::*;
use serde_json::json;
use std::{sync::atomic::Ordering, time::Duration, time::Instant};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let scenario = args.first().map(String::as_str).unwrap_or("env");
    let approve = args.iter().any(|a| a == "--approve-downloads");
    say(format!("scenario {scenario}"));
    match scenario {
        "env" => env(approve).await,
        "kill" => kill().await,
        "cancel" => cancel().await,
        "hang" => hang().await,
        "idle" => idle().await,
        "spam" => spam().await,
        "slow-import" => slow_import().await,
        "crash-loop" => crash_loop::scenario().await,
        "unresponsive" => unresponsive().await,
        "models" => models().await,
        "plan" => plan().await,
        "outdated" => outdated::scenario(approve).await,
        other => anyhow::bail!("unknown scenario {other}"),
    }
}

async fn env(approve: bool) -> anyhow::Result<()> {
    let envs = EnvManager::new(UvLocator::from_env(), data_dir());
    say(format!("uv: {}", UvLocator::from_env().locate()?.display()));
    for info in envs.plan(&plugins()) {
        say(format!(
            "planned {} group={} kind={:?} python={} plugins=[{}] torch_indexes={:?} state={:?} notes={:?}",
            info.id,
            info.group,
            info.kind,
            info.python_version,
            info.plugins
                .iter()
                .map(|p| format!("{} {}", p.name, p.version))
                .collect::<Vec<_>>()
                .join(", "),
            info.torch_indexes,
            info.state,
            info.notes
        ));
    }
    let id = envs.env_of("graft.core").expect("core planned");
    if approve {
        envs.allow_downloads(&id);
    }
    let printer = print_env_events(&envs);
    for round in 1..=2 {
        let t = Instant::now();
        let info = envs.ensure(&id).await?;
        say(format!(
            "ensure #{round} took {:.1} s: state={:?} torch_index={:?} lock_hash={} python={}",
            t.elapsed().as_secs_f64(),
            info.state,
            info.torch_index,
            &info.lock_hash[..16],
            info.python
                .strip_prefix(data_dir())
                .unwrap_or(&info.python)
                .display()
        ));
    }
    let info = envs.info(&id).expect("env");
    let project = std::fs::read_to_string(info.dir.join("pyproject.toml"))?;
    say("generated pyproject.toml (paths shortened):");
    let root = repo_root().to_string_lossy().into_owned();
    for line in project.lines() {
        println!("    {}", line.replace(&root, "<repo>"));
    }
    drop(envs);
    printer.abort();

    let (pool, env) = pool(config(&data_dir()));
    let handle = pool.ensure(&env).await?;
    if let Some(h) = handle.hello() {
        say(format!(
            "hello: pid={} python={:?} torch={:?} cuda={:?} devices={:?} transfer={:?}",
            h.pid,
            h.runtime.python,
            h.runtime.torch,
            h.runtime.cuda,
            h.devices.iter().map(|d| &d.kind).collect::<Vec<_>>(),
            h.transfer
        ));
    }
    run(
        &handle,
        exec(
            1,
            "Echo",
            &[("value", "String", json!("hello from the core environment"))],
        ),
    )
    .await?;
    run(
        &handle,
        exec(
            2,
            "NoiseHash",
            &[
                ("seed", "Seed", json!(1234)),
                ("batch", "Int", json!(2)),
                ("channels", "Int", json!(4)),
                ("height", "Int", json!(32)),
                ("width", "Int", json!(32)),
                ("start_index", "Int", json!(0)),
            ],
        ),
    )
    .await?;
    pool.shutdown().await;
    Ok(())
}

async fn kill() -> anyhow::Result<()> {
    let (pool, env) = pool(config(&data_dir()));
    let handle = pool.ensure(&env).await?;
    let first = handle.pid();
    let h = handle.clone();
    let task = tokio::spawn(async move {
        run(
            &h,
            exec(
                1,
                "Sleep",
                &[
                    ("seconds", "Float", json!(10.0)),
                    ("steps", "Int", json!(10)),
                ],
            ),
        )
        .await
    });
    sleep_s(2.5).await;
    signal(first, "9");
    let outcome = task.await?;
    say(format!("job-level result: {}", describe(&outcome)));
    say("next task: ensure restarts the worker (crash backoff 1 s)");
    let handle = pool.ensure(&env).await?;
    say(format!("new worker pid {} (was {first})", handle.pid()));
    run(&handle, exec(2, "Echo", &[("value", "Int", json!(42))])).await?;
    pool.shutdown().await;
    Ok(())
}

async fn cancel() -> anyhow::Result<()> {
    let (pool, env) = pool(config(&data_dir()));
    let handle = pool.ensure(&env).await?;
    let h = handle.clone();
    let task = tokio::spawn(async move {
        run(
            &h,
            exec(
                1,
                "Sleep",
                &[
                    ("seconds", "Float", json!(5.0)),
                    ("steps", "Int", json!(25)),
                ],
            ),
        )
        .await
    });
    sleep_s(1.5).await;
    let t = Instant::now();
    say("host   -> cancel task 1 (one step = 200 ms)");
    handle.cancel(1, CancelReason::User).await;
    let outcome = task.await?;
    say(format!(
        "cancel acknowledged after {} ms: {}",
        t.elapsed().as_millis(),
        describe(&outcome)
    ));
    run(&handle, exec(2, "Echo", &[("value", "Bool", json!(true))])).await?;
    say(format!("same worker afterwards: pid {}", handle.pid()));
    pool.shutdown().await;
    Ok(())
}

async fn hang() -> anyhow::Result<()> {
    let mut cfg = config(&data_dir());
    cfg.cancel_grace = Duration::from_secs(2);
    let (pool, env) = pool(cfg);
    let handle = pool.ensure(&env).await?;
    let first = handle.pid();
    let h = handle.clone();
    let task = tokio::spawn(async move {
        run(&h, exec(1, "Hang", &[("seconds", "Float", json!(3600.0))])).await
    });
    sleep_s(1.0).await;
    let t = Instant::now();
    say("host   -> cancel task 1 (Hang ignores cancel; grace 2 s)");
    handle.cancel(1, CancelReason::User).await;
    let outcome = task.await?;
    say(format!(
        "task resolved after {} ms: {}",
        t.elapsed().as_millis(),
        describe(&outcome)
    ));
    let handle = pool.ensure(&env).await?;
    say(format!(
        "next ensure: new worker pid {} (was {first}), no crash backoff",
        handle.pid()
    ));
    run(&handle, exec(2, "Echo", &[("value", "Int", json!(7))])).await?;
    pool.shutdown().await;
    Ok(())
}

async fn idle() -> anyhow::Result<()> {
    let mut cfg = config(&data_dir());
    cfg.idle_timeout = Duration::from_secs(3);
    let (pool, env) = pool(cfg);
    let handle = pool.ensure(&env).await?;
    run(&handle, exec(1, "Echo", &[("value", "Float", json!(1.5))])).await?;
    say("waiting 5 s without tasks (idle timeout 3 s)");
    sleep_s(5.0).await;
    say(format!(
        "workers(): {:?}",
        pool.workers()
            .iter()
            .map(|w| (w.env.to_string(), w.pid, w.state.to_string()))
            .collect::<Vec<_>>()
    ));
    let handle = pool.ensure(&env).await?;
    say(format!(
        "next task starts a new worker: pid {}",
        handle.pid()
    ));
    run(&handle, exec(2, "Echo", &[("value", "Float", json!(2.5))])).await?;
    pool.shutdown().await;
    Ok(())
}

async fn spam() -> anyhow::Result<()> {
    let (pool, env) = pool(config(&data_dir()));
    let handle = pool.ensure(&env).await?;
    QUIET_LOGS.store(true, Ordering::Relaxed);
    let before = LOG_LINES.load(Ordering::Relaxed);
    run(
        &handle,
        exec(
            1,
            "PrintSpam",
            &[
                ("lines", "Int", json!(20000)),
                ("width", "Int", json!(80)),
                ("source", "String", json!("both")),
            ],
        ),
    )
    .await?;
    sleep_s(0.5).await;
    say(format!(
        "log lines received during the task: {}",
        LOG_LINES.load(Ordering::Relaxed) - before
    ));
    let tail = handle.stderr_tail();
    say(format!(
        "stderr ring holds {} lines; last: {:?}",
        tail.len(),
        tail.last()
    ));
    QUIET_LOGS.store(false, Ordering::Relaxed);
    run(
        &handle,
        exec(2, "Echo", &[("value", "String", json!("frames intact"))]),
    )
    .await?;
    say(format!("same worker: pid {}", handle.pid()));
    pool.shutdown().await;
    Ok(())
}

async fn slow_import() -> anyhow::Result<()> {
    let mut cfg = config(&data_dir());
    cfg.extra_env
        .push(("GRAFT_DIAG_IMPORT_DELAY_S".into(), "12".into()));
    say(format!(
        "startup_timeout = {:?}; graft.diag sleeps 12 s silently on import",
        cfg.startup_timeout
    ));
    let (pool, env) = pool(cfg);
    let t = Instant::now();
    let handle = pool.ensure(&env).await?;
    say(format!(
        "ready after {:.1} s (no handshake timeout)",
        t.elapsed().as_secs_f64()
    ));
    run(
        &handle,
        exec(1, "Echo", &[("value", "String", json!("slow import done"))]),
    )
    .await?;
    pool.shutdown().await;
    Ok(())
}

async fn unresponsive() -> anyhow::Result<()> {
    let mut cfg = config(&data_dir());
    cfg.ping_interval = Duration::from_secs(1);
    cfg.unresponsive_after = Duration::from_secs(3);
    let (pool, env) = pool(cfg);
    let handle = pool.ensure(&env).await?;
    let pid = handle.pid();
    let h = handle.clone();
    let task = tokio::spawn(async move {
        run(
            &h,
            exec(
                1,
                "Sleep",
                &[("seconds", "Float", json!(4.0)), ("steps", "Int", json!(8))],
            ),
        )
        .await
    });
    sleep_s(1.0).await;
    signal(pid, "STOP");
    sleep_s(5.5).await;
    say(format!("state while stopped: {}", handle.state()));
    signal(pid, "CONT");
    let outcome = task.await?;
    say(format!(
        "after SIGCONT: {} (never auto-killed)",
        describe(&outcome)
    ));
    pool.shutdown().await;
    Ok(())
}

async fn models() -> anyhow::Result<()> {
    let (pool, env) = pool(config(&data_dir()));
    let handle = pool.ensure(&env).await?;
    run(
        &handle,
        exec(
            1,
            "FakeModelLoad",
            &[
                ("name", "String", json!("fake-a")),
                ("size_mb", "Int", json!(256)),
                ("load_ms", "Int", json!(200)),
            ],
        ),
    )
    .await?;
    let show = |label: &str, s: Option<ModelState>| {
        let entries: Vec<String> = s
            .map(|s| {
                s.entries
                    .iter()
                    .map(|e| format!("{}({:?},{} MiB)", e.label, e.tier, e.bytes >> 20))
                    .collect()
            })
            .unwrap_or_default();
        say(format!("{label}: [{}]", entries.join(", ")));
    };
    show("model_state after the task", handle.model_state());
    show("query model_state", Some(handle.query_model_state().await?));
    say("host   -> model_cmd unload_all");
    handle.model_cmd(ModelCmd::UnloadAll).await?;
    show("model_state after unload_all", handle.model_state());
    let refused = handle
        .model_cmd(ModelCmd::Prefetch {
            descriptor: Descriptor(json!({})),
            tier: Tier::Cpu,
        })
        .await;
    say(format!(
        "prefetch answered with: {}",
        refused
            .err()
            .map(|e| e.to_string())
            .unwrap_or_else(|| "ok".into())
    ));
    pool.shutdown().await;
    Ok(())
}

/// Group planning beyond the shipped plugins: a scratch plugin whose lock pins numpy at another
/// version gets its own environment, and a plugin of a declared-only worker kind is refused.
async fn plan() -> anyhow::Result<()> {
    let scratch = std::env::var_os("GRAFT_SCRATCH_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join("w3-plan");
    let mut all = plugins();
    let (diag, _) = all[1].clone();
    for (name, kind, numpy) in [
        ("demo.oldnumpy", "python", "2.2.6"),
        ("demo.native", "native", "2.5.5"),
    ] {
        let dir = scratch.join(name);
        std::fs::create_dir_all(&dir)?;
        let mut manifest = serde_json::to_value(&diag)?;
        manifest["name"] = json!(name);
        manifest["environment"]["kind"] = json!(kind);
        std::fs::write(
            dir.join("graft-plugin.json"),
            serde_json::to_string_pretty(&manifest)?,
        )?;
        let lock = format!(
            "version = 1\nrequires-python = \"==3.13.*\"\n\n[[package]]\nname = \"{name}\"\nversion = \"0.1.0\"\nsource = {{ editable = \".\" }}\ndependencies = [{{ name = \"numpy\" }}]\n\n[[package]]\nname = \"numpy\"\nversion = \"{numpy}\"\nsource = {{ registry = \"https://pypi.org/simple\" }}\n"
        );
        std::fs::write(dir.join("uv.lock"), lock)?;
        all.push(load_manifest(&dir));
        say(format!(
            "scratch plugin {name}: kind {kind}, locks numpy {numpy}"
        ));
    }
    let envs = std::sync::Arc::new(EnvManager::new(UvLocator::from_env(), data_dir()));
    for info in envs.plan(&all) {
        say(format!(
            "env {} kind={:?} group={} plugins=[{}] state={:?} notes={:?}",
            info.id,
            info.kind,
            info.group,
            info.plugins
                .iter()
                .map(|p| p.name.as_str())
                .collect::<Vec<_>>()
                .join(", "),
            info.state,
            info.notes
        ));
    }
    let pool = WorkerPool::new(config(&data_dir()), envs.clone());
    for plugin in ["demo.oldnumpy", "demo.native"] {
        let env = envs.env_of(plugin).expect("planned");
        if plugin == "demo.native" {
            match pool.ensure(&env).await {
                Ok(_) => say(format!("{plugin}: unexpectedly started")),
                Err(e) => say(format!("{plugin}: ensure refused: {e}")),
            }
        } else {
            say(format!(
                "{plugin}: separate environment {env} (not built here)"
            ));
        }
    }
    Ok(())
}
