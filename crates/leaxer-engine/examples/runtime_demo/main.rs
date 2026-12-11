//! Runtime evidence (package K6), on the CPU with the diagnostic worker plugin.
//!
//! `cargo run -p leaxer-engine --example runtime_demo -- [scenario…] [--approve-downloads] [--fresh]`
//! Scenarios (default: all, in this order): `cache` (run twice: the second run is all cached with the
//! same output; a fresh runtime then reads the disk cache bit-exact), `png` (the PNG's embedded
//! graph and manifest, the sidecar), `cancel` (cancel mid-task), `kill` (kill -9 the worker mid-run:
//! clean failure, the next run restarts it), `swap` (a map over prompts using two model sets: one swap,
//! then FIFO order for comparison), `retry` (a Retry body with a side-effect node: the effect runs only
//! for the accepted attempt, the ledger stops a repeat, an unapproved run skips it), `oom` (one
//! automatic retry after out of memory, then a clean failure).
//! Uses `LEAXER_DATA_DIR` (environments, runtime state) and `LEAXER_OUTPUT_DIR`. Run with
//! `CUDA_VISIBLE_DEVICES=` so torch never creates a CUDA context.

mod graphs;
mod support;

use leaxer_engine::*;
use std::{
    sync::{atomic::{AtomicUsize, Ordering}, Arc},
    time::Instant,
};
use support::*;

const ALL: [&str; 7] = ["cache", "png", "cancel", "kill", "swap", "retry", "oom"];

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let approve = args.iter().any(|a| a == "--approve-downloads");
    if args.iter().any(|a| a == "--fresh") {
        let _ = std::fs::remove_dir_all(demo_dir());
    }
    std::fs::create_dir_all(demo_dir().join("inputs"))?;
    let picked: Vec<&str> = args.iter().map(String::as_str).filter(|a| !a.starts_with("--")).collect();
    let scenarios: Vec<&str> = if picked.is_empty() { ALL.to_vec() } else { picked };
    say(format!("CUDA_VISIBLE_DEVICES={:?}", std::env::var("CUDA_VISIBLE_DEVICES").ok()));
    let opts = |order, ram| Options { approve_downloads: approve, run_order: order, ram_budget_mb: ram };
    for s in scenarios {
        say(format!("==================== scenario {s} ===================="));
        match s {
            "cache" => cache(&opts(RunOrder::Scored, None)).await,
            "png" => png(&opts(RunOrder::Scored, None)).await,
            "cancel" => cancel(&opts(RunOrder::Scored, None)).await,
            "kill" => kill(&opts(RunOrder::Scored, None)).await,
            "swap" => swap(approve).await,
            "retry" => retry(&opts(RunOrder::Scored, None)).await,
            "oom" => oom(&opts(RunOrder::Scored, None)).await,
            other => anyhow::bail!("unknown scenario {other}"),
        }
    }
    Ok(())
}

fn again(o: &Options) -> Options {
    Options { approve_downloads: o.approve_downloads, run_order: o.run_order, ram_budget_mb: o.ram_budget_mb }
}

/// SHA-256 of a PNG's decoded pixels (the file bytes also hold the run's manifest).
fn pixel_sha(path: &std::path::Path) -> String {
    use sha2::Digest;
    let Ok(f) = std::fs::File::open(path) else { return "missing".into() };
    let mut reader = png::Decoder::new(std::io::BufReader::new(f)).read_info().expect("png");
    let mut buf = vec![0; reader.output_buffer_size().expect("size")];
    let info = reader.next_frame(&mut buf).expect("frame");
    sha2::Sha256::digest(&buf[..info.buffer_size()]).iter().map(|b| format!("{b:02x}")).collect()
}

async fn cache(o: &Options) {
    let demo = Demo::start(again(o));
    say("--- run 1: everything computed (TensorSource is cache: disk in this demo)");
    let s1 = demo.run(&graphs::cache(), CacheMode::Use, false).await;
    say("--- run 2: the same graph again in the same runtime");
    let s2 = demo.run(&graphs::cache(), CacheMode::Use, false).await;
    let cached = s2.nodes.values().filter(|s| matches!(s, NodeRunState::Cached)).count();
    say(format!("run 2: {cached} of {} nodes cached", s2.nodes.len()));
    let (a, b) = (s1.outputs.first().map(|o| file_sha(&o.path)), s2.outputs.first().map(|o| file_sha(&o.path)));
    say(format!("output file sha256 run 1 {:?}\n                      run 2 {:?} -> identical: {}", a, b, a == b));
    let ((n, bytes), mem) = demo.rt.cache_usage();
    say(format!("disk cache: {n} entries, {bytes} bytes; memory cache: {mem} entries"));
    demo.stop().await;
    say("--- run 3: a fresh runtime and worker pool (empty memory cache, new worker): TensorSource from disk");
    let demo = Demo::start(again(o));
    let s3 = demo.run(&graphs::cache(), CacheMode::Use, false).await;
    let (p1, p3) = (s1.outputs.first().map(|o| pixel_sha(&o.path)), s3.outputs.first().map(|o| pixel_sha(&o.path)));
    say(format!("PNG pixel sha256 run 1 {:?}\n                 run 3 {:?} -> identical: {}", p1, p3, p1 == p3));
    say("compare the SHOW lines: n_show_src (TensorSource's own digest, replayed from disk) and n_show_digest (the worker's digest of the imported tensor)");
    demo.stop().await;
}

async fn png(o: &Options) {
    let demo = Demo::start(again(o));
    let s = demo.run(&graphs::cache(), CacheMode::Refresh, false).await;
    demo.stop().await;
    let Some(out) = s.outputs.first() else {
        say("no PNG output");
        return;
    };
    say(format!("reading {}", out.path.file_name().unwrap_or_default().to_string_lossy()));
    let chunks = png_meta::read_text_chunks(&out.path).expect("png text");
    say(format!("text chunks: {:?}", chunks.keys().collect::<Vec<_>>()));
    let graph = graph_from_png(&out.path).expect("png").expect("leaxer.graph chunk");
    let doc = leaxer_graph::GraphDoc::load(&graph).expect("embedded graph parses");
    say(format!("leaxer.graph: {} bytes, title {:?}, {} nodes: {:?}", graph.len(), doc.meta.title, doc.nodes.len(), doc.nodes.keys().map(|k| k.as_str()).collect::<Vec<_>>()));
    let m: RunManifest = serde_json::from_str(&png_meta::manifest_from_png(&out.path).expect("png").expect("manifest chunk")).expect("manifest parses");
    say(format!("leaxer.manifest: job {} created {} app {:?} seeds {:?}", m.job, m.created, m.app, m.seeds));
    say(format!("  plugins {:?}", m.plugins.iter().map(|p| format!("{} {} manifest {}", p.name, p.version, &p.manifest_hash[..p.manifest_hash.len().min(12)])).collect::<Vec<_>>()));
    say(format!("  workers {:?}", m.workers.iter().map(|w| format!("env {} python {:?} torch {:?} device {:?} lock {}", w.env, w.python, w.torch, w.device, &w.lock_hash[..w.lock_hash.len().min(12)])).collect::<Vec<_>>()));
    let side: RunManifest = serde_json::from_slice(&std::fs::read(&out.manifest).expect("sidecar")).expect("sidecar parses");
    say(format!("sidecar {}: outputs {:?}", out.manifest.file_name().unwrap_or_default().to_string_lossy(), side.outputs.iter().map(|e| format!("{}:{} {} {}", e.node, e.port, e.file, &e.sha256[..16])).collect::<Vec<_>>()));
    say(format!("  timings total {} ms, nodes {:?}; cache {:?}", side.timings.total_ms, side.timings.nodes, (side.cache.hits, side.cache.misses)));
    say(format!("  sidecar output sha256 equals the file: {}", side.outputs.first().map(|e| e.sha256 == file_sha(&out.path)).unwrap_or(false)));
}

fn worker_pid(rt: &Runtime) -> Option<u32> {
    rt.workers.workers().into_iter().find_map(|w| w.pid)
}

/// Waits for a progress event of `job` at or past `step`.
async fn progress(rx: &mut tokio::sync::broadcast::Receiver<RunEvent>, job: &JobId, step: u32) {
    while let Ok(ev) = rx.recv().await {
        if let RunEvent::NodeProgress { job: j, step: s, .. } = ev
            && &j == job
            && s >= step
        {
            return;
        }
    }
}

async fn cancel(o: &Options) {
    let demo = Demo::start(again(o));
    demo.run(&graphs::short("warm up"), CacheMode::Off, false).await;
    let pid = worker_pid(&demo.rt);
    let mut rx = demo.rt.subscribe();
    let id = demo.rt.enqueue(demo.job(&graphs::sleep(10.0, 50), CacheMode::Off, false));
    progress(&mut rx, &id, 10).await;
    let t = Instant::now();
    say(format!("DEMO    cancel {} at step 10 of 50 (one step = 200 ms)", id.0));
    demo.rt.cancel(&id);
    let s = demo.rt.wait(&id).await.expect("job");
    say(format!("DEMO    job ended {:?} {} ms after cancel", s.status, t.elapsed().as_millis()));
    summary(&demo.rt, &s);
    demo.run(&graphs::short("after cancel"), CacheMode::Off, false).await;
    say(format!("DEMO    worker pid before {pid:?}, after {:?} (same worker: cancel was cooperative)", worker_pid(&demo.rt)));
    demo.stop().await;
}

async fn kill(o: &Options) {
    let demo = Demo::start(again(o));
    demo.run(&graphs::short("warm up"), CacheMode::Off, false).await;
    let pid = worker_pid(&demo.rt).expect("worker running");
    let mut rx = demo.rt.subscribe();
    let id = demo.rt.enqueue(demo.job(&graphs::sleep(8.0, 40), CacheMode::Off, false));
    progress(&mut rx, &id, 10).await;
    say(format!("DEMO    kill -9 {pid} (the worker, mid-task)"));
    let _ = std::process::Command::new("kill").arg("-9").arg(pid.to_string()).status();
    let s = demo.rt.wait(&id).await.expect("job");
    say(format!("DEMO    job ended {:?}", s.status));
    summary(&demo.rt, &s);
    say("--- next run: the worker restarts on demand");
    demo.run(&graphs::sleep(1.0, 5), CacheMode::Off, false).await;
    say(format!("DEMO    worker pid before {pid}, now {:?}", worker_pid(&demo.rt)));
    demo.stop().await;
}

/// Counts log lines containing `needle`.
fn count(rt: &Runtime, needle: &'static str) -> Arc<AtomicUsize> {
    let n = Arc::new(AtomicUsize::new(0));
    let (c, mut rx) = (n.clone(), rt.subscribe());
    tokio::spawn(async move {
        while let Ok(ev) = rx.recv().await {
            if let RunEvent::Log { message, .. } = ev
                && message.contains(needle)
            {
                c.fetch_add(1, Ordering::Relaxed);
            }
        }
    });
    n
}

async fn swap(approve: bool) {
    for order in [RunOrder::Scored, RunOrder::Fifo] {
        say(format!("--- run order {order:?}; worker RAM budget 600 MiB, two 400 MiB fake models (only one fits)"));
        let demo = Demo::start(Options { approve_downloads: approve, run_order: order, ram_budget_mb: Some(600) });
        let swaps = count(&demo.rt, "model set swap");
        demo.run(&graphs::swap(4), CacheMode::Off, false).await;
        say(format!("DEMO    {order:?}: {} model set swap(s) for 4 elements x 2 model sets", swaps.load(Ordering::Relaxed)));
        demo.stop().await;
    }
}

async fn retry(o: &Options) {
    let _ = std::fs::remove_file(demo_dir().join("effects-ledger.jsonl"));
    let _ = std::fs::remove_file(notify_log());
    let demo = Demo::start(again(o));
    say("--- run 1: effects approved; accept = (attempt >= 2), computed through a worker Echo");
    demo.run(&graphs::retry(), CacheMode::Off, true).await;
    print_ledger(&demo.rt);
    say("--- run 2: the same graph again (cache off, so every attempt re-runs): the ledger stops a second notification");
    demo.run(&graphs::retry(), CacheMode::Off, true).await;
    print_ledger(&demo.rt);
    say("--- run 3: effects not approved: the effect node and what reads it are skipped");
    demo.run(&graphs::retry(), CacheMode::Off, false).await;
    print_ledger(&demo.rt);
    demo.stop().await;
}

fn print_ledger(rt: &Runtime) {
    for e in rt.ledger() {
        say(format!("LEDGER  {} node {} job {} at {} outputs {:?}", &e.key[..16], e.node, e.job, e.at, e.outputs));
    }
    let log = std::fs::read_to_string(notify_log()).unwrap_or_default();
    say(format!("NOTIFICATION LOG ({} line(s)):", log.lines().count()));
    for l in log.lines() {
        say(format!("        {l}"));
    }
}

async fn oom(o: &Options) {
    let demo = Demo::start(again(o));
    let s = demo.run(&graphs::oom(), CacheMode::Off, false).await;
    say(format!("DEMO    failure fix offered: {:?}", demo.rt.failure_fix(&s.job).map(|t| t.label)));
    demo.stop().await;
}
