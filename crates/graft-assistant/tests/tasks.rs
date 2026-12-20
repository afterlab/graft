//! The twenty tasks through the whole loop, with recorded answers: the solutions pass, and doing nothing does not.

use graft_assistant::{
    Assistant,
    fake::{Fake, Step},
    tasks::{self, Task},
};
use graft_core::{Config, LocalEngine};
use std::{path::PathBuf, sync::Arc};

struct Pc {
    engine: Arc<LocalEngine>,
    dir: PathBuf,
}

impl Drop for Pc {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

async fn pc(name: &str) -> Pc {
    let dir = std::env::temp_dir().join(format!("graft-tasks-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    tasks::put_models(&dir.join("models")).unwrap();
    let mut config = Config {
        data_dir: dir.join("data"),
        outputs_dir: dir.join("outputs"),
        ..Config::defaults()
    };
    config.models =
        serde_json::from_value(serde_json::json!({"roots": [{"path": dir.join("models")}]}))
            .unwrap();
    let engine = LocalEngine::start(config, true).unwrap();
    engine.scan_models().await.unwrap();
    Pc { engine, dir }
}

impl Pc {
    async fn score(&self, task: &Task, steps: Vec<Step>) -> tasks::Score {
        let assistant = Assistant::scripted(self.engine.clone(), Fake::steps(steps));
        tasks::run(&self.engine, &assistant, task).await.unwrap()
    }
}

#[test]
fn there_are_twenty_in_their_groups() {
    let all = tasks::all();
    let of = |group: &str| all.iter().filter(|t| t.group == group).count();
    let groups = ["build", "change", "repair", "explain", "language"];
    assert_eq!((all.len(), groups.map(of)), (20, [5, 6, 4, 3, 2]));
}

#[tokio::test(flavor = "multi_thread")]
async fn each_task_is_solved_by_its_solution() {
    let pc = pc("solved").await;
    let mut wrong = Vec::new();
    for task in tasks::all() {
        let score = pc.score(&task, task.solution.clone()).await;
        if let Err(why) = &score.solved {
            wrong.push(format!("{}: {why}", task.id));
        }
        if score.refused > 0 {
            wrong.push(format!("{}: {} calls refused", task.id, score.refused));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[tokio::test(flavor = "multi_thread")]
async fn no_task_is_solved_by_words_alone() {
    let pc = pc("words").await;
    let said: Vec<String> = tasks::all()
        .iter()
        .filter_map(|t| t.solution.last().map(|s| s.text.clone()))
        .collect();
    for task in tasks::all() {
        let says = match task.group.as_str() {
            // Those want words; these are the wrong ones.
            "explain" => "Done.".to_owned(),
            // The right words without the work.
            _ => said.join(" "),
        };
        let score = pc.score(&task, vec![Step::say(&says)]).await;
        assert!(score.solved.is_err(), "{}", task.id);
    }
}
