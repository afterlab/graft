//! How well a model does the twenty tasks (`tasks/`), on this PC's card, with Graft's own worker.
//!
//! ```sh
//! GRAFT_DATA_DIR=<a data folder with Graft's Python set up> \
//!   cargo run --release -p graft-assistant --example score -- qwen3.5-9b [--thinking 1024] [--task 09] [--times 3]
//! ```
//!
//! The model is an id of the list (installed below a model folder of the config) or a file. The chats it writes go into that
//! data folder: do not take your own.

use graft_assistant::{
    Assistant,
    models::{self, Choice, Pc},
    tasks,
};
use graft_core::{Config, LocalEngine};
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
    let pc = Pc::look();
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
