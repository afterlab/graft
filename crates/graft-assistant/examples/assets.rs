//! One talk about assets with a real model on this PC's card: a workflow with a prompt and a finished picture, a library
//! with one character, and the messages given on the command line. Prints every tool call and every answer.
//!
//! ```sh
//! GRAFT_DATA_DIR=<a data folder with Graft's Python set up> \
//!   cargo run --release -p graft-assistant --example assets -- qwen3.5-9b <picture of a person> "use @mira in this and save the last picture as harbour"
//! ```
//!
//! The chat, the asset and the picture go into that data folder: do not take your own.

use graft_assistant::{
    Assistant, Event, State,
    chats::{Draft, Part},
    models::{self, Choice, Pc},
};
use graft_core::{
    AssetsExt, Config, DocSource, EngineApi, GraphSource, JobId, LocalEngine, RunRequest,
    RunTargets,
    graph::{GraphDoc, Origin},
    types::{AssetKind, FileInput, NewAsset},
};
use serde_json::json;
use std::path::PathBuf;

type Fails<T> = Result<T, String>;

fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

#[tokio::main]
async fn main() -> Fails<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [model, picture, messages @ ..] = args.as_slice() else {
        return Err("give a model, a picture of a person and one or more messages".into());
    };
    let picture = std::path::absolute(picture).map_err(text)?;
    let config = Config::load(&std::env::current_dir().map_err(text)?)?;
    let folders: Vec<PathBuf> = config.models.roots.iter().map(|r| r.path.clone()).collect();
    let choice = match models::model(model) {
        Some(m) => Choice::Listed(m.id.clone()),
        None => Choice::File(PathBuf::from(model)),
    };
    let model = (*models::pick(&choice, &Pc::look(), &folders)?).clone();
    let engine = LocalEngine::start(config, true).map_err(text)?;
    let assets = engine.assets();
    for name in ["mira", "harbour"] {
        if let Some(old) = assets.find(name).await.map_err(text)? {
            assets.delete(vec![old.id]).await.map_err(text)?;
        }
    }
    let mira = NewAsset {
        name: "mira".into(),
        kind: Some(AssetKind::Character),
        files: vec![FileInput::path(picture.clone()).label("face")],
        description: "a woman with a green raincoat".into(),
        ..NewAsset::default()
    };
    assets.add(mira).await.map_err(text)?;

    let graph = json!({
        "format": "graft.graph", "version": 1, "id": "assets-talk", "meta": {"title": "At the harbour"},
        "nodes": {
            "photo": {"type": "graft.core@1.0/LoadImage", "title": "Photo of the harbour", "inputs": {"file": {"value": {"path": picture}}}},
            "small": {"type": "graft.core@1.0/ImageScale", "inputs": {"image": {"from": "photo:image"}, "mode": {"value": "megapixels"}, "megapixels": {"value": 0.25}}},
            "save": {"type": "graft.core@1.0/SaveImage", "inputs": {"images": {"from": "small:image"}}},
            "prompt": {"type": "graft.core@1.0/TextEncodeQwenImageEdit", "title": "Prompt", "inputs": {"text": {"value": "a woman walks along the quay at dusk"}}},
        },
    });
    let graph = GraphDoc::load(&graph.to_string()).map_err(text)?;
    let doc = engine
        .open_document(DocSource::Json { graph })
        .await
        .map_err(text)?;
    let source = GraphSource::Doc { doc: doc.clone() };
    let request = RunRequest {
        source,
        inputs: Default::default(),
        set: Vec::new(),
        targets: RunTargets::Nodes(vec!["save".into()]),
        count: 1,
        priority: 0,
        approvals: Vec::new(),
        cache: Default::default(),
        hold: Default::default(),
        values: Default::default(),
        origin: Origin::Ui,
    };
    let jobs = engine.run(request).await.map_err(text)?;
    finished(&engine, &jobs).await?;

    println!("{}\n", model.title);
    let assistant = Assistant::with_model(engine.clone(), model);
    let talk = assistant.talk(&doc).ok_or("the workflow did not open")?;
    for message in messages {
        println!("USER  {message}");
        let events = talk.events();
        let began = std::time::Instant::now();
        talk.send(Draft::from(message.as_str()));
        while !matches!(
            events.recv().await.map_err(text)?,
            Event::State(State::Idle)
        ) {}
        let now = talk.snapshot();
        let turn = now.chat.turns().next_back().ok_or("no turn")?;
        for part in &turn.parts {
            match part {
                Part::Tool(t) => println!("TOOL  {} {}\n   -> {}", t.name, t.arguments, t.result),
                Part::Text { text } => println!("SAYS  {text}"),
                _ => {}
            }
        }
        println!("({:.1} s, {:?})\n", began.elapsed().as_secs_f64(), turn.end);
    }
    let (_, graph) = engine.get_graph(doc).await.map_err(text)?;
    let graph = serde_json::to_value(&graph).map_err(text)?;
    println!("prompt now: {}", graph["nodes"]["prompt"]["inputs"]["text"]);
    println!("assets of the workflow: {}", graph["assets"]);
    let harbour = assets.find("harbour").await.map_err(text)?;
    println!("@harbour: {}", json!(harbour.map(|a| a.now().cloned())));
    engine.shutdown().await;
    Ok(())
}

async fn finished(engine: &LocalEngine, jobs: &[JobId]) -> Fails<()> {
    for _ in 0..1200 {
        let mut over = 0;
        for job in jobs {
            over += usize::from(!engine.outputs(job.clone()).await.map_err(text)?.is_empty());
        }
        if over == jobs.len() {
            return Ok(());
        }
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    }
    Err("the picture was not made within two minutes".into())
}
