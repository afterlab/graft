//! A long session: many runs with another seed each and large pictures, all in one worker, with a table of
//! the worker's memory next to what the result cache holds. Memory must level off instead of growing with
//! the number of runs. `RUNTIME_DEMO_RUNS` (default 220, three worker tasks each) and `RUNTIME_DEMO_SIDE`
//! (picture side in pixels, default 1600) change the size.

use crate::{graphs, scenarios::worker_pid, support::*};
use graft_engine::*;
use std::time::Instant;

const MB: f64 = 1e6;

fn setting(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// (resident, private) bytes of a process; Linux only, elsewhere `None`.
fn process_memory(pid: u32) -> Option<(u64, u64)> {
    let text = std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    let field = |name: &str| -> Option<u64> {
        let line = text.lines().find(|l| l.starts_with(name))?;
        line.split_whitespace().nth(1)?.parse::<u64>().ok()
    };
    Some((field("VmRSS:")? * 1024, field("RssAnon:")? * 1024))
}

fn row(demo: &Demo, runs: usize, per_run: u64) -> Option<u64> {
    let (rss, anon) = worker_pid(&demo.rt)
        .and_then(process_memory)
        .unwrap_or_default();
    let engine = process_memory(std::process::id()).unwrap_or_default().1;
    let (_, entries) = demo.rt.cache_usage();
    let bytes = entries as u64 / 4 * per_run;
    println!(
        "| {runs:>5} | {:>6} | {:>13.0} | {:>17.0} | {:>7} | {:>12.0} | {:>17.0} |",
        runs * 3,
        rss as f64 / MB,
        anon as f64 / MB,
        entries,
        bytes as f64 / MB,
        engine as f64 / MB,
    );
    Some(anon)
}

async fn quiet_run(demo: &Demo, seed: usize, side: usize, factor: f64) -> (u64, usize) {
    let t = Instant::now();
    let id = demo
        .rt
        .enqueue(demo.job(&graphs::long(seed, side, factor), CacheMode::Use));
    let s = demo.rt.wait(&id).await.expect("job exists");
    assert_eq!(s.status, JobStatus::Succeeded, "{:?}", s.error);
    let cached = s
        .nodes
        .values()
        .filter(|n| matches!(n, NodeRunState::Cached))
        .count();
    (t.elapsed().as_millis() as u64, cached)
}

pub async fn long(o: &Options) {
    let (runs, side) = (
        setting("RUNTIME_DEMO_RUNS", 220),
        setting("RUNTIME_DEMO_SIDE", 1600),
    );
    let demo = Demo::start(Options {
        quiet: true,
        disk_source: false,
        ..o.clone()
    });
    // The source picture, the half-size copy and its two masks.
    let px = (side * side) as u64;
    let per_run = px * 12 + px / 4 * 12 + px / 4 * 8;
    say(format!(
        "{runs} runs, {side}x{side} pictures, {:.0} MB of results per run",
        per_run as f64 / MB
    ));
    println!(
        "| runs  | tasks  | worker RSS MB | worker private MB | results | results MB   | engine private MB |"
    );
    println!(
        "|-------|--------|---------------|-------------------|---------|--------------|-------------------|"
    );
    for i in 0..runs {
        quiet_run(&demo, i, side, 0.5).await;
        if (i + 1) % (runs / 11).max(1) == 0 {
            row(&demo, i + 1, per_run);
        }
    }
    let last = runs - 1;
    for (what, factor) in [("nothing changed", 0.5), ("only the scale changed", 0.25)] {
        let (ms, cached) = quiet_run(&demo, last, side, factor).await;
        say(format!(
            "rerun of the last run, {what}: {cached} of 4 nodes from the cache, {ms} ms"
        ));
    }
    demo.stop().await;
}
