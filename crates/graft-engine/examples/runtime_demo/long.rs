//! A long session: many runs with another seed each and large pictures, all in one worker, with a table of
//! the worker's memory next to what the result cache holds. Memory must level off instead of growing with
//! the number of runs, an unchanged rerun must still come from the cache, and clearing the results must give
//! their memory back to the system. Exits non-zero when one of these does not hold. `RUNTIME_DEMO_RUNS`
//! (default 220, three worker tasks each) and `RUNTIME_DEMO_SIDE` (picture side in pixels, default 1600)
//! change the size, `RUNTIME_DEMO_RESULTS_MB` and `RUNTIME_DEMO_KEEP_FREE_MB` the cache's limits.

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

/// Prints a line of the table; the worker's private bytes and the results' bytes.
fn row(demo: &Demo, runs: usize, ms: u64) -> (u64, u64) {
    let (rss, anon) = worker_pid(&demo.rt)
        .and_then(process_memory)
        .unwrap_or_default();
    let engine = process_memory(std::process::id()).unwrap_or_default().1;
    let results = demo.rt.memory_state().results;
    println!(
        "| {runs:>5} | {:>6} | {:>13.0} | {:>17.0} | {:>7} | {:>10.0} | {:>17.0} | {ms:>10} |",
        runs * 3,
        rss as f64 / MB,
        anon as f64 / MB,
        results.entries,
        results.ram_bytes as f64 / MB,
        engine as f64 / MB,
    );
    (anon, results.ram_bytes)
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

fn check(ok: bool, what: &str) {
    say(format!("{}: {what}", if ok { "PASS" } else { "FAIL" }));
    if !ok {
        std::process::exit(1);
    }
}

pub async fn long(o: &Options) {
    let mut limits = ResultLimits::for_ram(limits::machine_ram());
    limits.ram = (setting("RUNTIME_DEMO_RESULTS_MB", (limits.ram >> 20) as usize) as u64) << 20;
    limits.keep_free = (setting(
        "RUNTIME_DEMO_KEEP_FREE_MB",
        (limits.keep_free >> 20) as usize,
    ) as u64)
        << 20;
    let (runs, side) = (
        setting("RUNTIME_DEMO_RUNS", 220),
        setting("RUNTIME_DEMO_SIDE", 1600),
    );
    let demo = Demo::start(Options {
        quiet: true,
        disk_source: false,
        results: Some(limits),
        ..o.clone()
    });
    // The source picture, the half-size copy and its two masks.
    let px = (side * side) as u64;
    let per_run = px * 12 + px / 4 * 12 + px / 4 * 8;
    say(format!(
        "{runs} runs, {side}x{side} pictures, {:.0} MB of results per run; limit {:.0} MB, {:.0} MB kept free",
        per_run as f64 / MB,
        limits.ram as f64 / MB,
        limits.keep_free as f64 / MB
    ));
    println!(
        "| runs  | tasks  | worker RSS MB | worker private MB | results | results MB | engine private MB | ms per run |"
    );
    println!(
        "|-------|--------|---------------|-------------------|---------|------------|-------------------|------------|"
    );
    let every = (runs / 11).max(1);
    let (mut ms, mut first, mut last_row) = (0, None, (0, 0));
    for i in 0..runs {
        ms += quiet_run(&demo, i, side, 0.5).await.0;
        if (i + 1) % every == 0 {
            last_row = row(&demo, i + 1, ms / every as u64);
            first.get_or_insert(last_row);
            ms = 0;
        }
    }
    let (first, full) = (first.unwrap_or_default(), last_row);
    // What the worker needs without any result: the first row says.
    let base = first.0.saturating_sub(first.1);
    check(full.1 <= limits.ram, "the results stay within their limit");
    check(
        full.0 <= base + limits.ram + limits.ram / 10 + (300 << 20),
        "the worker holds no more than its results and what it started with",
    );
    let last = runs - 1;
    for (what, factor) in [("nothing changed", 0.5), ("only the scale changed", 0.25)] {
        let (ms, cached) = quiet_run(&demo, last, side, factor).await;
        say(format!(
            "rerun of the last run, {what}: {cached} of 4 nodes from the cache, {ms} ms"
        ));
        // Without memory to spare nothing is kept for the next run.
        if limits.ram > 2 * per_run && full.1 > 0 {
            check(
                cached == if factor == 0.5 { 4 } else { 1 },
                "the steps before the change come from the cache",
            );
        }
    }
    let gone = demo.rt.clear_results().await;
    tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    let (anon, _) = row(&demo, runs, 0);
    say(format!(
        "cleared {} results of {:.0} MB; the worker's private memory went from {:.0} to {:.0} MB",
        gone.entries,
        gone.ram_bytes as f64 / MB,
        full.0 as f64 / MB,
        anon as f64 / MB
    ));
    check(
        anon <= base + (300 << 20),
        "cleared memory goes back to the system",
    );
    demo.stop().await;
}
