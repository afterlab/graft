//! "Suggest" of the asset dialog with a real model on this PC's card: the words for a character of the pictures given on
//! the command line, and for the first picture alone. Nothing is kept.
//!
//! ```sh
//! GRAFT_DATA_DIR=<a data folder with Graft's Python set up> \
//!   cargo run --release -p graft-assistant --example suggest -- <picture> [<picture> ...]
//! ```

use graft_assistant::{Assistant, agent::Words, models::Choice};
use graft_core::{Config, LocalEngine};
use std::{path::PathBuf, time::Instant};

#[tokio::main]
async fn main() -> Result<(), String> {
    let text = |e: std::io::Error| e.to_string();
    let pictures: Result<Vec<PathBuf>, _> =
        std::env::args().skip(1).map(std::path::absolute).collect();
    let pictures = pictures.map_err(text)?;
    let config =
        Config::load(&std::env::current_dir().map_err(text)?).map_err(|e| e.to_string())?;
    let engine = LocalEngine::start(config, true).map_err(|e| e.to_string())?;
    let assistant = Assistant::new(engine.clone(), Choice::default());
    println!("a model that sees: {}", assistant.can_look().await);
    let first = pictures.iter().take(1).cloned().collect();
    let what = "character";
    for (pictures, words) in [(pictures, Words::Asset { what }), (first, Words::Picture)] {
        let began = Instant::now();
        let on_its_way = assistant.describe(pictures, words);
        let said = on_its_way.answer.recv().await.map_err(|e| e.to_string())?;
        println!(
            "{words:?} after {:.1} s: {said:?}",
            began.elapsed().as_secs_f64()
        );
    }
    engine.shutdown().await;
    Ok(())
}
