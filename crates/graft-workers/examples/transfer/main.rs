//! Transfer transcripts on the CPU with the diagnostic plugin: a 4096 x 4096 float image made in the
//! worker is exported through shared memory, chunk frames and a file, and imported back through each;
//! SHA-256 and timings are printed for both sides, and the shared-memory folder is checked for
//! leftovers.
//!
//! `cargo run -p graft-workers --example transfer -- <scenario>`
//! Scenarios: roundtrip (default), fallback (a worker without shared memory), crash (a killed worker's
//! segments are swept).
//! Uses `GRAFT_DATA_DIR` for the environment. Run with `CUDA_VISIBLE_DEVICES=` so torch never
//! creates a CUDA context.

#[allow(dead_code)]
#[path = "../supervisor/common.rs"]
mod common;

use common::*;
use graft_protocol::*;
use graft_workers::*;
use serde_json::json;
use std::time::Instant;

const SIDE: i64 = 4096;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let scenario = std::env::args().nth(1).unwrap_or_else(|| "roundtrip".into());
    say(format!("scenario {scenario}"));
    match scenario.as_str() {
        "roundtrip" => roundtrip().await,
        "fallback" => fallback().await,
        "crash" => crash().await,
        other => anyhow::bail!("unknown scenario {other}"),
    }
}

/// Segments of this host still present in the shared-memory folder (Linux).
fn leftovers() -> Vec<String> {
    let prefix = format!("{}{}-", graft_workers::shm::HOST_PREFIX, std::process::id());
    let mut names: Vec<String> = std::fs::read_dir("/dev/shm").into_iter().flatten().flatten().filter_map(|e| e.file_name().into_string().ok()).filter(|n| n.starts_with(&prefix)).collect();
    names.sort();
    names
}

fn mib(bytes: u64) -> f64 {
    bytes as f64 / (1 << 20) as f64
}

fn rate(bytes: u64, t: Instant) -> String {
    let s = t.elapsed().as_secs_f64();
    format!("{:7.1} ms ({:7.0} MiB/s)", s * 1000.0, mib(bytes) / s.max(1e-9))
}

fn output_text(outputs: &std::collections::BTreeMap<graft_types::PortName, ValueDesc>, name: &str) -> String {
    match outputs.iter().find(|(k, _)| k.as_str() == name).map(|(_, v)| &v.repr) {
        Some(ValueRepr::Inline { value }) => value.as_str().map(str::to_string).unwrap_or_else(|| value.to_string()),
        other => panic!("output {name} is {other:?}"),
    }
}

/// Run TensorSource: the resident image id, the worker's SHA-256 of its bytes, its byte count.
async fn produce(handle: &WorkerHandle, task: u64) -> anyhow::Result<(ValueId, String, u64)> {
    produce_side(handle, task, SIDE).await
}

async fn produce_side(handle: &WorkerHandle, task: u64, side: i64) -> anyhow::Result<(ValueId, String, u64)> {
    let req = exec(task, "TensorSource", &[("seed", "Int", json!(7)), ("side", "Int", json!(side))]);
    match run(handle, req).await? {
        TaskOutcome::Done { outputs, .. } => {
            let id = match outputs.iter().find(|(k, _)| k.as_str() == "image").map(|(_, v)| &v.repr) {
                Some(ValueRepr::Resident { id, .. }) => *id,
                other => anyhow::bail!("image output is {other:?}"),
            };
            Ok((id, output_text(&outputs, "sha256"), output_text(&outputs, "bytes").parse()?))
        }
        other => anyhow::bail!("TensorSource did not finish: {other:?}"),
    }
}

/// Run TensorDigest on a resident image: the worker's SHA-256 and shape.
async fn digest(handle: &WorkerHandle, task: u64, id: ValueId) -> anyhow::Result<(String, String)> {
    let mut req = exec(task, "TensorDigest", &[]);
    let ty = "Image".parse().expect("type");
    req.inputs.insert("image".into(), ValueDesc { ty, repr: ValueRepr::Resident { id, worker: handle.worker_id().to_string(), descriptor: None }, meta: ValueMeta::None });
    match run(handle, req).await? {
        TaskOutcome::Done { outputs, .. } => Ok((output_text(&outputs, "sha256"), output_text(&outputs, "shape"))),
        other => anyhow::bail!("TensorDigest did not finish: {other:?}"),
    }
}

fn verdict(a: &str, b: &str) -> &'static str {
    if a == b { "EQUAL" } else { "DIFFERENT" }
}

async fn start(extra: &[(&str, &str)]) -> anyhow::Result<(std::sync::Arc<WorkerPool>, WorkerHandle)> {
    let mut cfg = config(&data_dir());
    cfg.extra_env.extend(extra.iter().map(|(k, v)| (k.to_string(), v.to_string())));
    let (pool, env) = pool(cfg);
    let handle = pool.ensure(&env).await?;
    let hello = handle.hello().expect("hello");
    say(format!("hello: pid={} torch={:?} devices={:?} transfer={:?}", hello.pid, hello.runtime.torch, hello.devices.iter().map(|d| &d.kind).collect::<Vec<_>>(), hello.transfer));
    Ok((pool, handle))
}

async fn roundtrip() -> anyhow::Result<()> {
    say(format!("segments before: {:?}", leftovers()));
    let (pool, handle) = start(&[]).await?;
    let (id, worker_sha, bytes) = produce(&handle, 1).await?;
    say(format!("worker made a [1, {SIDE}, {SIDE}, 3] float32 image: {:.1} MiB, sha256 {}", mib(bytes), short(&worker_sha)));

    say("--- export (worker to host) ---");
    let mut exported = Vec::new();
    for (round, mode) in [TransferMode::Shm, TransferMode::Shm, TransferMode::Chunked, TransferMode::File].into_iter().enumerate() {
        let t = Instant::now();
        let value = handle.export(id, mode).await?;
        let took = rate(bytes, t);
        let bundle = value.bundle().expect("bundle");
        let t = Instant::now();
        let host_sha = bundle.sha256();
        say(format!(
            "export #{} via {mode:?}: {took}; host sha256 {} vs worker {}: {}  (hash {:.0} ms; tensors {:?}; value meta {:?}; host segments: {})",
            round + 1,
            short(&host_sha),
            short(&worker_sha),
            verdict(&host_sha, &worker_sha),
            t.elapsed().as_secs_f64() * 1000.0,
            bundle.tensors.iter().map(|t| (&t.name, &t.dtype, &t.shape)).collect::<Vec<_>>(),
            value.meta,
            handle.transfer_stats()
        ));
        exported.push(value);
    }
    say(format!("segments in the shared-memory folder while the worker lives (pooled for reuse): {:?}", leftovers()));

    say("--- import (host to worker), then the worker hashes what it received ---");
    let value = &exported[0];
    for (round, mode) in [TransferMode::Shm, TransferMode::Shm, TransferMode::Chunked, TransferMode::File].into_iter().enumerate() {
        let t = Instant::now();
        let new_id = handle.import(value, mode).await?;
        let took = rate(bytes, t);
        let (sha, shape) = digest(&handle, 10 + round as u64, new_id).await?;
        say(format!("import #{} via {mode:?}: {took}; the worker sees resident#{new_id} shape {shape}, sha256 {} vs host {}: {}  (host segments: {})", round + 1, short(&sha), short(&worker_sha), verdict(&sha, &worker_sha), handle.transfer_stats()));
        handle.release(vec![new_id]).await;
    }

    say("--- automatic mode selection ---");
    let (auto, mode) = handle.export_auto(id).await?;
    say(format!("export_auto chose {mode:?}; sha256 {}", verdict(&auto.bundle().expect("bundle").sha256(), &worker_sha)));
    let (new_id, mode) = handle.import_auto(&auto).await?;
    say(format!("import_auto chose {mode:?}; resident#{new_id}"));

    say("--- an image whose bundle length is not a multiple of 64 bytes (the last tensor is padded to the layout)");
    let (odd, odd_sha, odd_bytes) = produce_side(&handle, 40, 33).await?;
    for (i, mode) in [TransferMode::Shm, TransferMode::Chunked, TransferMode::File].into_iter().enumerate() {
        let value = handle.export(odd, mode).await?;
        let bundle = value.bundle().expect("bundle");
        let (_, total) = bundle.layout().map_err(anyhow::Error::msg)?;
        let new_id = handle.import(&value, mode).await?;
        let (sha, shape) = digest(&handle, 50 + i as u64, new_id).await?;
        say(format!("{mode:?}: {odd_bytes} data bytes in a {total} byte bundle; export sha256 {} and import sha256 {} (shape {shape}) vs worker {}", verdict(&bundle.sha256(), &odd_sha), verdict(&sha, &odd_sha), short(&odd_sha)));
    }

    say(format!("segments before shutdown: {:?}", leftovers()));
    pool.shutdown().await;
    sleep_s(0.5).await;
    drop(handle);
    drop(pool);
    say(format!("segments after shutdown: {:?} (none left behind: {})", leftovers(), leftovers().is_empty()));
    Ok(())
}

async fn fallback() -> anyhow::Result<()> {
    for (disabled, label) in [("shm", "no shared memory"), ("shm,chunked", "neither shared memory nor chunk frames")] {
        say(format!("=== worker started with GRAFT_TRANSFER_DISABLE={disabled} ({label}) ==="));
        let (pool, handle) = start(&[("GRAFT_TRANSFER_DISABLE", disabled)]).await?;
        let (id, worker_sha, bytes) = produce(&handle, 1).await?;
        match handle.export(id, TransferMode::Shm).await {
            Ok(_) => say("export via Shm unexpectedly worked"),
            Err(e) => say(format!("export via Shm refused: {e}")),
        }
        let t = Instant::now();
        let (value, mode) = handle.export_auto(id).await?;
        say(format!("export_auto fell back to {mode:?}: {}; sha256 {}", rate(bytes, t), verdict(&value.bundle().expect("bundle").sha256(), &worker_sha)));
        let t = Instant::now();
        let (new_id, mode) = handle.import_auto(&value).await?;
        let took = rate(bytes, t);
        let (sha, _) = digest(&handle, 5, new_id).await?;
        say(format!("import_auto fell back to {mode:?}: {took}; the worker's sha256 {}", verdict(&sha, &worker_sha)));
        pool.shutdown().await;
        sleep_s(0.3).await;
    }
    say(format!("segments left behind: {:?}", leftovers()));
    Ok(())
}

async fn crash() -> anyhow::Result<()> {
    let (pool, handle) = start(&[]).await?;
    let (id, _, _) = produce(&handle, 1).await?;
    handle.export(id, TransferMode::Shm).await?;
    handle.import(&handle.export(id, TransferMode::Chunked).await?, TransferMode::Shm).await?;
    say(format!("worker alive, pooled segments in the shared-memory folder: {:?}", leftovers()));
    let pid = handle.pid();
    say(format!("kill -9 {pid}"));
    signal(pid, "9");
    sleep_s(1.5).await;
    say(format!("after the crash: {:?} (the supervisor swept them: {})", leftovers(), leftovers().is_empty()));
    pool.shutdown().await;
    Ok(())
}
