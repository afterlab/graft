//! The assistant and the runs on one card (plan §1 D), on this PC: for each workflow a run alone, a run after the assistant
//! answered, and a run asked for while the assistant writes. Every engine event goes to `<out>/events.jsonl` with its time;
//! `<out>/summary.json` says, per workflow, the pictures' hashes, how long a run waited for its slot and for the card, and
//! how the answer ended.
//!
//! ```sh
//! GRAFT_DATA_DIR=<a data folder with Graft's Python set up> \
//!   cargo run --release -p graft-assistant --example memory -- --out DIR [--card 12] [--model qwen3.5-9b] zimage-turbo sdxl-hires-fix
//! ```
//!
//! `--no-assistant` makes only the runs alone, in a process where the assistant never answers.
//!
//! `--card 12` stands for a card of 12 GiB as in the `score` example: the default model of that card, and the workers may
//! use no more of it. Seeds that a workflow draws at random are fixed, and nothing comes from the cache, so that the
//! pictures of the three runs can be compared.

use graft_assistant::{
    Assistant, Event, State,
    chats::Draft,
    models::{self, Choice, Pc},
};
use graft_core::{
    CacheMode, Config, DocId, DocSource, EngineApi, GraphSource, JobId, JobStatus, LocalEngine,
    RunRequest, host, templates,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    io::Write,
    path::PathBuf,
    sync::{Arc, Mutex},
    time::Instant,
};

fn said(turn: &graft_assistant::chats::Turn) -> String {
    let parts = turn.parts.iter().filter_map(|p| match p {
        graft_assistant::chats::Part::Text { text } => Some(text.as_str()),
        _ => None,
    });
    parts.collect::<Vec<_>>().join("")
}

fn option(args: &mut Vec<String>, name: &str) -> Option<String> {
    let at = args.iter().position(|a| a == name)?;
    args.remove(at);
    (at < args.len()).then(|| args.remove(at))
}

/// The random seeds of a template, fixed.
fn fixed(graph: &mut Value) {
    match graph {
        Value::Object(map) => {
            if map.get("mode").and_then(Value::as_str) == Some("random")
                && map.contains_key("value")
            {
                map.insert("mode".into(), json!("fixed"));
                map.insert("value".into(), json!(42));
            }
            map.values_mut().for_each(fixed);
        }
        Value::Array(all) => all.iter_mut().for_each(fixed),
        _ => {}
    }
}

struct Log {
    began: Instant,
    file: Mutex<std::fs::File>,
}

impl Log {
    fn note(&self, what: Value) {
        let line = json!({"t": self.began.elapsed().as_secs_f64(), "e": what});
        let mut text = line.to_string();
        // Previews carry pictures: their size is enough.
        if text.len() > 4000 {
            text = json!({"t": line["t"], "long": text.len(), "start": &text[..300]}).to_string();
        }
        let _ = writeln!(self.file.lock().unwrap(), "{text}");
    }
    fn at(&self) -> f64 {
        self.began.elapsed().as_secs_f64()
    }
}

async fn run(
    engine: &Arc<LocalEngine>,
    doc: &DocId,
    log: &Log,
    what: &str,
) -> Result<Value, String> {
    let asked = log.at();
    log.note(json!({"mark": format!("{what}: run asked")}));
    let request = RunRequest {
        source: GraphSource::Doc { doc: doc.clone() },
        inputs: Default::default(),
        set: vec![],
        targets: Default::default(),
        count: 1,
        priority: 0,
        approvals: vec![],
        cache: CacheMode::Off,
        hold: Default::default(),
        values: Default::default(),
        origin: graft_core::graph::Origin::Ui,
    };
    let jobs = engine.run(request).await.map_err(|e| e.to_string())?;
    let job: JobId = jobs.first().cloned().ok_or("no job")?;
    let snapshot = loop {
        let s = engine
            .job_status(job.clone())
            .await
            .map_err(|e| e.to_string())?;
        if matches!(
            s.status,
            JobStatus::Succeeded | JobStatus::Failed | JobStatus::Cancelled
        ) {
            break s;
        }
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    };
    let mut files = Vec::new();
    for o in engine
        .outputs(job.clone())
        .await
        .map_err(|e| e.to_string())?
    {
        let bytes = std::fs::read(&o.path).map_err(|e| e.to_string())?;
        let hash = format!("{:x}", Sha256::digest(&bytes));
        files.push(json!({"node": o.node, "path": o.path, "sha256": hash}));
    }
    log.note(
        json!({"mark": format!("{what}: run ended"), "status": format!("{:?}", snapshot.status)}),
    );
    Ok(json!({
        "job": job.0,
        "asked_at": asked,
        "took": log.at() - asked,
        "status": format!("{:?}", snapshot.status),
        "error": snapshot.error.as_ref().map(|e| format!("{e:?}")),
        "files": files,
    }))
}

#[tokio::main]
async fn main() -> Result<(), String> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let out = PathBuf::from(option(&mut args, "--out").ok_or("--out DIR")?);
    let card = option(&mut args, "--card").and_then(|v| v.parse::<f64>().ok());
    let wanted = option(&mut args, "--model");
    // The runs alone, in a process where the assistant never answers: what the others are compared with.
    let alone_only = args.iter().any(|a| a == "--no-assistant");
    args.retain(|a| a != "--no-assistant");
    std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;

    let here = std::env::current_dir().map_err(|e| e.to_string())?;
    let mut config = Config::load(&here)?;
    let folders: Vec<PathBuf> = config.models.roots.iter().map(|r| r.path.clone()).collect();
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
    let choice = wanted.map_or(Choice::Recommended, Choice::Listed);
    let model = (*models::pick(&choice, &pc, &folders)?).clone();
    let engine = LocalEngine::start(config, true).map_err(|e| e.to_string())?;
    engine.scan_models().await.map_err(|e| e.to_string())?;

    let log = Arc::new(Log {
        began: Instant::now(),
        file: Mutex::new(
            std::fs::File::create(out.join("events.jsonl")).map_err(|e| e.to_string())?,
        ),
    });
    let events = engine.subscribe();
    let listen = log.clone();
    tokio::spawn(async move {
        while let Ok(e) = events.recv().await {
            listen.note(serde_json::to_value(&e).unwrap_or(Value::Null));
        }
    });
    println!(
        "{} ({} tokens of context) on {:?}",
        model.title, model.context, pc
    );
    let assistant = Assistant::with_model(engine.clone(), model.clone());
    let mut summary = Vec::new();
    for name in &args {
        let all = templates::templates();
        let template = all
            .iter()
            .find(|t| t.name == *name)
            .ok_or(format!("no template {name}"))?;
        let mut graph = serde_json::to_value(template.new_document()).map_err(|e| e.to_string())?;
        fixed(&mut graph);
        let graph = serde_json::from_value(graph).map_err(|e| e.to_string())?;
        let doc = engine
            .open_document(DocSource::Json { graph })
            .await
            .map_err(|e| e.to_string())?;
        log.note(json!({"mark": format!("{name}: opened")}));
        let alone = run(&engine, &doc, &log, &format!("{name} alone")).await?;
        println!("{name}: alone {}", alone["took"]);
        if alone_only {
            summary.push(json!({"workflow": name, "alone": alone}));
            let _ = engine.close_document(&doc);
            continue;
        }

        let talk = assistant.talk(&doc).ok_or("the workflow did not open")?;
        let states = talk.events();
        log.note(json!({"mark": format!("{name}: asked")}));
        talk.send(Draft::from(
            "In two sentences: what does this workflow make?",
        ));
        loop {
            if let Ok(Event::State(State::Idle)) = states.recv().await {
                break;
            }
        }
        let answered = talk.snapshot();
        let first = answered.chat.turns().next_back().cloned();
        let after = run(&engine, &doc, &log, &format!("{name} after")).await?;
        println!("{name}: after an answer {}", after["took"]);

        // A run asked for while the assistant writes.
        log.note(json!({"mark": format!("{name}: asked again")}));
        talk.send(Draft::from(
            "Describe each node of this workflow in one sentence each.",
        ));
        let mut seen = Vec::new();
        let mut ended = false;
        loop {
            match states.recv().await {
                Ok(Event::State(State::Writing)) => break,
                // An answer that ended before it wrote (not enough memory, say): the run goes after it.
                Ok(Event::State(State::Idle)) if !seen.is_empty() => {
                    ended = true;
                    break;
                }
                Ok(Event::State(s)) => seen.push(format!("{s:?}")),
                Ok(_) => {}
                Err(e) => return Err(e.to_string()),
            }
        }
        let watch = {
            let (states, log) = (states.clone(), log.clone());
            tokio::spawn(async move {
                let mut seen = Vec::new();
                if ended {
                    return seen;
                }
                while let Ok(e) = states.recv().await {
                    if let Event::State(s) = e {
                        log.note(json!({"talk": format!("{s:?}")}));
                        let idle = s == State::Idle;
                        seen.push(format!("{s:?}"));
                        if idle {
                            break;
                        }
                    }
                }
                seen
            })
        };
        let during = run(&engine, &doc, &log, &format!("{name} during")).await?;
        println!("{name}: asked during an answer {}", during["took"]);
        let later = watch.await.map_err(|e| e.to_string())?;
        let second = talk.snapshot().chat.turns().next_back().cloned();
        let same = |a: &Value, b: &Value| {
            a["files"]
                .as_array()
                .map(|f| f.iter().map(|f| f["sha256"].clone()).collect::<Vec<_>>())
                == b["files"]
                    .as_array()
                    .map(|f| f.iter().map(|f| f["sha256"].clone()).collect::<Vec<_>>())
        };
        summary.push(json!({
            "workflow": name,
            "alone": alone,
            "after": after,
            "during": during,
            "same_files": [same(&alone, &after), same(&alone, &during)],
            "first_answer": first.as_ref().map(|t| json!({"end": format!("{:?}", t.end), "text": said(t)})),
            "second_answer": second.as_ref().map(|t| json!({"end": format!("{:?}", t.end), "chars": said(t).chars().count()})),
            "states_before_writing": seen,
            "states_after_the_run_was_asked": later,
        }));
        let _ = engine.close_document(&doc);
    }
    let summary = json!({"model": model.id, "card": card, "workflows": summary});
    std::fs::write(
        out.join("summary.json"),
        serde_json::to_string_pretty(&summary).unwrap(),
    )
    .map_err(|e| e.to_string())?;
    engine.shutdown().await;
    Ok(())
}
