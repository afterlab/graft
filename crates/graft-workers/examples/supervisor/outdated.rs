//! A plugin's lock changes after its environment was built. Re-planning reports `Outdated` instead
//! of `Ready`, and the next worker start rebuilds the environment instead of reusing the stale one
//! (and its old lock hash). Uses a scratch copy of the core pack whose lock moves `idna` to another
//! version; the original lock is put back at the end and `sync_env` rebuilds again.

use crate::common::*;
use graft_workers::*;
use serde_json::json;
use std::path::Path;

const PACKAGE: &str = "idna";
const LOCKED: &str = "3.22";
const CHANGED: &str = "3.20";

pub async fn scenario(approve: bool) -> anyhow::Result<()> {
    let core = ScratchCore::new("w3-outdated", PACKAGE, LOCKED)?;
    let plugins = core.plugins();
    let (pool, env) = pool_with(config(&data_dir()), &plugins);
    // The approved builds of this scenario may download.
    let allow = || {
        if approve {
            pool.envs.allow_downloads(&env)
        }
    };
    let printer = print_env_events(&pool.envs);

    say("1. built environment, unchanged inputs: a worker start reuses it without running uv");
    allow();
    start(&pool, &env, 1).await?;
    pool.stop(&env).await;

    say(format!(
        "2. the plugin's lock changes: {PACKAGE} {LOCKED} -> {CHANGED}; re-plan"
    ));
    core.pin(CHANGED)?;
    replan(&pool, &plugins, &env);
    say("   next worker start (plan -> env_of -> WorkerPool::ensure): rebuild, not reuse");
    allow();
    start(&pool, &env, 2).await?;
    replan(&pool, &plugins, &env);

    say("3. the original lock is restored while the worker runs; re-plan, then sync_env");
    core.restore()?;
    replan(&pool, &plugins, &env);
    allow();
    let info = pool.sync_env(&env).await?;
    say(format!(
        "   sync_env: state={:?} lock_hash={} {PACKAGE} installed: {}",
        info.state,
        short(&info.lock_hash),
        installed(&info.dir, PACKAGE)
    ));
    allow();
    start(&pool, &env, 3).await?;
    pool.shutdown().await;
    printer.abort();
    Ok(())
}

async fn start(pool: &WorkerPool, env: &EnvId, task: u64) -> anyhow::Result<()> {
    let handle = pool.ensure(env).await?;
    let info = pool.envs.info(env).expect("env");
    say(format!(
        "   worker pid {}: env state={:?} lock_hash={} {PACKAGE} installed: {}",
        handle.pid(),
        info.state,
        short(&info.lock_hash),
        installed(&info.dir, PACKAGE)
    ));
    run(
        &handle,
        exec(
            task,
            "Echo",
            &[("value", "String", json!(format!("run {task}")))],
        ),
    )
    .await?;
    Ok(())
}

/// The version of a package in the environment's venv, from its `dist-info` folder name.
fn installed(env_dir: &Path, package: &str) -> String {
    let site = env_dir.join(".venv/lib/python3.13/site-packages");
    let prefix = format!("{package}-");
    std::fs::read_dir(site)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| e.file_name().into_string().ok())
        .find_map(|n| {
            n.strip_prefix(&prefix)
                .and_then(|v| v.strip_suffix(".dist-info"))
                .map(str::to_string)
        })
        .unwrap_or_else(|| "none".into())
}
