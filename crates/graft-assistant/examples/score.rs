//! How well a model does the twenty tasks (`tasks/`), on this PC's card, with Graft's own worker.
//!
//! ```sh
//! GRAFT_DATA_DIR=<a data folder with Graft's Python set up> \
//!   cargo run --release -p graft-assistant --example score -- qwen3.5-9b [--thinking 1024] [--task 09] [--times 3] [--card 8]
//! ```
//!
//! `--card 8` stands for a card of 8 GiB: the model is chosen and sized for it, and the worker may use no more of the card
//! (`workers.vram_budget_mb`, the allocator capped as on the smaller card).
//!
//! The model is an id of the list (installed below a model folder of the config) or a file. The chats it writes go into that
//! data folder: do not take your own.

use graft_assistant::{
    Assistant,
    models::{self, Choice, Pc},
    tasks,
};
use graft_core::{Config, LocalEngine, host};
use std::path::PathBuf;

fn option(args: &mut Vec<String>, name: &str) -> Option<String> {
    let at = args.iter().position(|a| a == name)?;
    args.remove(at);
    (at < args.len()).then(|| args.remove(at))
}

#[tokio::main]
async fn main() -> Result<(), String> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let number = |v: Option<String>| v.and_then(|v| v.parse::<u32>().ok());
    let thinking = number(option(&mut args, "--thinking"));
    let times = number(option(&mut args, "--times")).unwrap_or(1);
    let only = option(&mut args, "--task").unwrap_or_default();
    let log = option(&mut args, "--log").map(PathBuf::from);
    let card = option(&mut args, "--card").and_then(|v| v.parse::<f64>().ok());
    let name = args
        .first()
        .ok_or("which model? an id of the list, or a file")?;

    let here = std::env::current_dir().map_err(|e| e.to_string())?;
    let mut config = Config::load(&here)?;
    let folders: Vec<PathBuf> = config.models.roots.iter().map(|r| r.path.clone()).collect();
    let choice = match models::model(name) {
        Some(m) => Choice::Listed(m.id.clone()),
        None => Choice::File(PathBuf::from(name)),
    };
    let pc = match card {
        None => Pc::look(),
        Some(gib) => {
            let total = (gib * 1_073_741_824.0) as u64;
            config.workers.vram_budget_mb = Some(total >> 20);
            let card = host::Card {
                name: format!("a card of {gib} GiB"),
                total,
            };
            Pc::with(vec![card], host::ram().map_or(0, |(_, total)| total))
        }
    };
    let mut model = (*models::pick(&choice, &pc, &folders)?).clone();
    model.thinking = thinking.unwrap_or(model.thinking);

    // The tasks' own files are the only ones the workflows see: the same everywhere.
    let files = std::env::temp_dir().join(format!("graft-score-{}", std::process::id()));
    tasks::put_models(&files).map_err(|e| e.to_string())?;
    let root = serde_json::json!([{"path": files}]);
    config.models.roots = serde_json::from_value(root).map_err(|e| e.to_string())?;
    config.models.download_dir = Some(files.clone());
    let engine = LocalEngine::start(config, true).map_err(|e| e.to_string())?;
    engine.scan_models().await.map_err(|e| e.to_string())?;

    println!(
        "{} ({} tokens of context, thinking {})",
        model.title, model.context, model.thinking
    );
    println!(
        "task                        solved  calls  refused  unreadable  first word  took     tokens/s"
    );
    let (mut solved, mut asked) = (0, 0);
    let assistant = Assistant::with_model(engine.clone(), model);
    for task in tasks::all().iter().filter(|t| t.id.starts_with(&only)) {
        for _ in 0..times {
            let s = tasks::run(&engine, &assistant, task).await?;
            asked += 1;
            solved += u32::from(s.solved.is_ok());
            let first = s.first_word.map_or(f64::NAN, |d| d.as_secs_f64());
            println!(
                "{:<26}  {:<6}  {:>5}  {:>7}  {:>10}  {:>9.1}s  {:>6.1}s  {:>7.0}",
                task.id,
                if s.solved.is_ok() { "yes" } else { "no" },
                s.calls,
                s.refused,
                s.unreadable,
                first,
                s.took.as_secs_f64(),
                s.per_second,
            );
            if let Some(log) = &log {
                let line = serde_json::json!({
                    "task": task.id,
                    "solved": s.solved.is_ok(),
                    "why": s.solved.as_ref().err(),
                    "calls": s.calls,
                    "refused": s.refused,
                    "unreadable": s.unreadable,
                    "first_word": s.first_word.map(|d| d.as_secs_f64()),
                    "took": s.took.as_secs_f64(),
                    "tokens": s.tokens,
                    "per_second": s.per_second,
                    "turn": s.turn,
                });
                use std::io::Write;
                let mut file = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(log);
                let wrote = file.as_mut().map(|f| writeln!(f, "{line}"));
                wrote
                    .map_err(|e| e.to_string())?
                    .map_err(|e| e.to_string())?;
            }
            if let Err(why) = s.solved {
                println!("    {why}");
            }
        }
    }
    println!("{solved} of {asked}");
    engine.shutdown().await;
    let _ = std::fs::remove_dir_all(files);
    Ok(())
}
