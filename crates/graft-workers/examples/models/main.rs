//! Model manager transcripts through the real worker on the CPU with the diagnostic plugin's fake
//! models: tier moves under a RAM budget (the `graft.models` log lines arrive as worker log frames),
//! pin protection while a task loads more models, `model_cmd` unload / offload / prefetch, and a model
//! handle rebuilt from its descriptor after the worker was killed.
//!
//! `cargo run -p graft-workers --example models -- <scenario>`   (tiers | restart)
//! Run with `CUDA_VISIBLE_DEVICES=`; `GRAFT_DATA_DIR` holds the environment.

#[allow(dead_code)]
#[path = "../supervisor/common.rs"]
mod common;

use common::*;
use graft_protocol::*;
use graft_workers::*;
use serde_json::json;

const MIB: u64 = 1 << 20;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let scenario = std::env::args().nth(1).unwrap_or_else(|| "tiers".into());
    say(format!("scenario {scenario}"));
    match scenario.as_str() {
        "tiers" => tiers().await,
        "restart" => restart().await,
        other => anyhow::bail!("unknown scenario {other}"),
    }
}

fn show(label: &str, s: &ModelState) {
    let rows: Vec<String> = s
        .entries
        .iter()
        .map(|e| {
            format!(
                "{}:{:?}{}",
                e.label,
                e.tier,
                if e.pinned { "*" } else { "" }
            )
        })
        .collect();
    let cpu: u64 = s
        .entries
        .iter()
        .filter(|e| e.tier == Tier::Cpu)
        .map(|e| e.bytes)
        .sum();
    say(format!(
        "   {label}: [{}]  cpu tier {} MiB; * = pinned",
        rows.join(", "),
        cpu / MIB
    ));
}

/// FakeModelLoad; returns the model value as the worker described it (resident handle + descriptor).
async fn load(
    handle: &WorkerHandle,
    task: u64,
    name: &str,
    size_mb: i64,
) -> anyhow::Result<ValueDesc> {
    let req = exec(
        task,
        "FakeModelLoad",
        &[
            ("name", "String", json!(name)),
            ("size_mb", "Int", json!(size_mb)),
            ("load_ms", "Int", json!(40)),
        ],
    );
    match run(handle, req).await? {
        TaskOutcome::Done { mut outputs, .. } => {
            Ok(outputs.remove(&"model".into()).expect("model output"))
        }
        other => anyhow::bail!("load did not finish: {other:?}"),
    }
}

async fn run_with_model(
    handle: &WorkerHandle,
    task: u64,
    node: &str,
    model: &ValueDesc,
    extra: &[(&str, &str, serde_json::Value)],
) -> anyhow::Result<std::collections::BTreeMap<graft_types::PortName, ValueDesc>> {
    let mut req = exec(task, node, extra);
    req.inputs.insert("model".into(), model.clone());
    match run(handle, req).await? {
        TaskOutcome::Done { outputs, .. } => Ok(outputs),
        other => anyhow::bail!("{node} did not finish: {other:?}"),
    }
}

fn text(
    outputs: &std::collections::BTreeMap<graft_types::PortName, ValueDesc>,
    name: &str,
) -> String {
    match outputs
        .iter()
        .find(|(k, _)| k.as_str() == name)
        .map(|(_, v)| &v.repr)
    {
        Some(ValueRepr::Inline { value }) => value.as_str().unwrap_or_default().to_string(),
        other => format!("{other:?}"),
    }
}

async fn tiers() -> anyhow::Result<()> {
    let cfg = config(&data_dir());
    cfg.settings.lock().unwrap().ram_budget_bytes = Some(600 * MIB);
    say(
        "RAM budget 600 MiB for the cpu tier; fake models of 256 MiB (accounting only, no real memory)",
    );
    let (pool, env) = pool(cfg);
    let handle = pool.ensure(&env).await?;
    let mut a = None;
    for (i, name) in ["model-a", "model-b", "model-c"].into_iter().enumerate() {
        let v = load(&handle, 1 + i as u64, name, 256).await?;
        a = a.or(Some(v));
        show(
            &format!("after loading {name}"),
            &handle.query_model_state().await?,
        );
    }
    let a = a.expect("model a");
    say(
        "--- FakeModelUse(model-a): a was dropped to the mmap tier, it is rebuilt through its loader and pinned during the call",
    );
    let out = run_with_model(&handle, 10, "FakeModelUse", &a, &[]).await?;
    say(format!(
        "   the node saw {} in tier {}",
        text(&out, "label"),
        text(&out, "tier")
    ));
    show("after the call", &handle.query_model_state().await?);

    say("--- FakeModelPressure(model-a): while a is pinned the task loads three more models");
    let out = run_with_model(
        &handle,
        11,
        "FakeModelPressure",
        &a,
        &[("others", "Int", json!(3)), ("size_mb", "Int", json!(256))],
    )
    .await?;
    say(format!("   {}", text(&out, "report")));
    show("after the call", &handle.query_model_state().await?);

    say(
        "--- model_cmd: offload model-a to mmap, unload pressure-0, then prefetch model-a back into the cpu tier from its descriptor",
    );
    let key = |n: &str| format!("diag:{n}:256");
    handle
        .model_cmd(ModelCmd::Offload {
            key: key("model-a"),
            tier: Tier::Mmap,
        })
        .await?;
    handle
        .model_cmd(ModelCmd::Unload {
            key: key("pressure-0"),
        })
        .await?;
    show("after offload + unload", &handle.query_model_state().await?);
    let descriptor = match &a.repr {
        ValueRepr::Resident {
            descriptor: Some(d),
            ..
        } => d.clone(),
        other => anyhow::bail!("no descriptor: {other:?}"),
    };
    handle
        .model_cmd(ModelCmd::Prefetch {
            descriptor,
            tier: Tier::Cpu,
        })
        .await?;
    show("after prefetch", &handle.query_model_state().await?);
    handle.model_cmd(ModelCmd::UnloadAll).await?;
    show("after unload_all", &handle.query_model_state().await?);
    pool.shutdown().await;
    Ok(())
}

async fn restart() -> anyhow::Result<()> {
    let (pool, env) = pool(config(&data_dir()));
    let handle = pool.ensure(&env).await?;
    let model = load(&handle, 1, "model-r", 128).await?;
    show("worker 1", &handle.query_model_state().await?);
    let first = handle.pid();
    say(format!(
        "kill -9 {first}; the host still holds the handle {:?}",
        match &model.repr {
            ValueRepr::Resident { id, worker, .. } => (*id, worker.clone()),
            _ => unreachable!(),
        }
    ));
    signal(first, "9");
    sleep_s(1.5).await;
    let handle = pool.ensure(&env).await?;
    say(format!(
        "next ensure: new worker pid {} ({}); its model manager is empty",
        handle.pid(),
        handle.worker_id()
    ));
    show(
        "worker 2 before the call",
        &handle.query_model_state().await?,
    );
    let out = run_with_model(&handle, 2, "FakeModelUse", &model, &[]).await?;
    say(format!(
        "the old handle worked: the descriptor named the loader and the new worker rebuilt it: {} in tier {}",
        text(&out, "label"),
        text(&out, "tier")
    ));
    show(
        "worker 2 after the call",
        &handle.query_model_state().await?,
    );
    pool.shutdown().await;
    Ok(())
}
