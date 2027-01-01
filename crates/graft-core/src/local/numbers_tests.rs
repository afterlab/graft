//! `memory`, with stand-in workers that hold models and real runs of the user held by a paused queue.

use super::*;
use crate::{Config, EngineApi, EngineEvent, GraphSource, MemoryReport, QueueAction, RunRequest};
use graft_protocol::{HostMsg, MemInfo, ModelCmd, ModelEntryState, ModelState, WorkerMsg};
use graft_workers::{EnvId, pool::fake::FakeWorker};
use serde_json::{from_value, json};
use std::{
    path::Path,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

/// Worker environment, name, bytes, tier, in use.
type Held = (String, String, u64, Tier, bool);

/// The models of the workers, as stand-ins hold them, and what the workers were told to do with them.
#[derive(Default)]
struct World {
    models: Mutex<Vec<Held>>,
    told: Mutex<Vec<String>>,
}

impl World {
    fn serve(&self, host: &FakeWorker) {
        let env = host.env.0.clone();
        let state = |reply_to| {
            let models = self.models.lock().unwrap();
            let entries = models
                .iter()
                .filter(|m| m.0 == env)
                .map(|m| ModelEntryState {
                    key: format!("key-{}", m.1),
                    label: m.1.clone(),
                    arch: None,
                    bytes: m.2,
                    tier: m.3,
                    pinned: m.4,
                    last_used_ms: 0,
                    residency: Default::default(),
                    assistant: false,
                });
            WorkerMsg::ModelState(ModelState {
                reply_to,
                entries: entries.collect(),
                vram: Some(MemInfo {
                    total: 1000,
                    free: 300,
                    reserved: None,
                }),
                ram: MemInfo::default(),
                pinned_host_bytes: None,
            })
        };
        host.send(state(None));
        while let Ok(msg) = host.host.recv() {
            match msg {
                HostMsg::ModelCmd { req, cmd } => {
                    let mut models = self.models.lock().unwrap();
                    match cmd {
                        ModelCmd::Unload { key } => {
                            self.told
                                .lock()
                                .unwrap()
                                .push(format!("{env}: unload {key}"));
                            models.retain(|m| m.0 != env || format!("key-{}", m.1) != key);
                        }
                        ModelCmd::UnloadAll => {
                            self.told.lock().unwrap().push(format!("{env}: unload all"));
                            models.retain(|m| m.0 != env || m.4);
                        }
                        other => panic!("{other:?}"),
                    }
                    drop(models);
                    host.send(state(Some(req)));
                }
                HostMsg::Query { req, .. } => host.send(state(Some(req))),
                HostMsg::Ping { nonce } => host.send(WorkerMsg::Pong { nonce, busy: None }),
                HostMsg::Shutdown { .. } => return,
                _ => {}
            }
        }
    }

    fn names(&self) -> Vec<String> {
        let models = self.models.lock().unwrap();
        models.iter().map(|m| m.1.clone()).collect()
    }

    fn told(&self) -> Vec<String> {
        std::mem::take(&mut *self.told.lock().unwrap())
    }
}

struct Home {
    dir: PathBuf,
    engine: Arc<LocalEngine>,
    world: Arc<World>,
}

impl Home {
    fn new(name: &str, headless: bool) -> Self {
        let dir = std::env::temp_dir().join(format!("graft-numbers-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut config = Config {
            data_dir: dir.join("data"),
            outputs_dir: dir.join("outputs"),
            ..Config::defaults()
        };
        config.models.roots = Vec::new();
        let engine = LocalEngine::start(config, headless).unwrap();
        let world: Arc<World> = Arc::default();
        let shared = world.clone();
        let script = move |host: FakeWorker| shared.serve(&host);
        assert!(engine.runtime.workers.fake.set(Arc::new(script)).is_ok());
        Self { dir, engine, world }
    }

    /// Two workers with four models between them; the last one is in use.
    async fn load(&self) {
        let model = |env: &str, name: &str, bytes, tier, in_use| {
            (env.to_owned(), name.to_owned(), bytes, tier, in_use)
        };
        *self.world.models.lock().unwrap() = vec![
            model("e1", "unet.safetensors", 600, Tier::Gpu, false),
            model("e1", "clip.safetensors", 200, Tier::Cpu, false),
            model("e1", "vae.safetensors", 90, Tier::Mmap, false),
            model("e2", "writer.gguf", 400, Tier::Gpu, true),
        ];
        for env in ["e1", "e2"] {
            self.engine
                .runtime
                .workers
                .ensure(&EnvId(env.into()))
                .await
                .unwrap();
        }
        let end = Instant::now() + Duration::from_secs(20);
        while self.engine.runtime.memory_state().models.len() < 4 {
            assert!(Instant::now() < end, "the workers report their models");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    /// Runs of the user that wait: the queue is paused, so nothing starts.
    async fn waiting(&self, count: u32) {
        self.engine
            .queue(QueueAction::Pause, Origin::Ui)
            .await
            .unwrap();
        self.run(Origin::Ui, count).await;
    }

    async fn run(&self, origin: Origin, count: u32) {
        let graph = json!({"format": "graft.graph", "version": 1, "id": "d", "meta": {"title": "Harbour"}, "nodes": {
            "a": {"type": "graft.std@1.0/PreviewText", "inputs": {"text": {"value": "x"}}}}});
        let req: RunRequest = from_value(json!({
            "source": GraphSource::graph(from_value(graph).unwrap()), "origin": origin, "count": count,
        }))
        .unwrap();
        self.engine.run(req).await.unwrap();
    }

    /// Calls `memory` to free, and answers the question it raises, if any; what was asked and what was done.
    async fn free(
        &self,
        free: &[&str],
        origin: Origin,
        yes: bool,
    ) -> (Vec<ApprovalKind>, Result<MemoryReport>) {
        let req = MemoryAsk {
            free: free.iter().map(|s| (*s).to_owned()).collect(),
            origin,
        };
        let events = self.engine.subscribe();
        let mut call = std::pin::pin!(self.engine.memory(req));
        let mut asked = Vec::new();
        let done = loop {
            tokio::select! {
                done = &mut call => break done,
                event = events.recv() => if let Ok(EngineEvent::ApprovalRequested { req }) = event {
                    asked.push(req.kind);
                    // Nothing goes before the answer.
                    assert_eq!(self.world.told(), Vec::<String>::new());
                    let decision = match yes {
                        true => ApprovalDecision::Approved { remember: true },
                        false => ApprovalDecision::Denied { reason: None },
                    };
                    while !self.engine.resolve_approval(&req.id, decision.clone()) {
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                },
            }
        };
        (asked, done)
    }
}

impl Drop for Home {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn agent() -> Origin {
    Origin::Mcp {
        client: "assistant".into(),
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn named_models_go_and_those_in_use_stay() {
    let home = Home::new("names", false);
    home.load().await;
    let names = ["UNET.safetensors", "vae.safetensors", "writer.gguf"];
    let (asked, done) = home.free(&names, agent(), true).await;
    assert!(asked.is_empty(), "no run of the user's: {asked:?}");
    let report = done.unwrap();
    let freed = report.freed.unwrap();
    assert_eq!(freed.models, ["unet.safetensors", "vae.safetensors"]);
    assert_eq!(freed.in_use, ["writer.gguf"]);
    // The one read from its file again had given its memory back already.
    assert_eq!((freed.bytes, freed.results), (600, 0));
    let left: Vec<&str> = report.models.iter().map(|m| m.name.as_str()).collect();
    assert_eq!(
        left,
        ["writer.gguf", "clip.safetensors"],
        "the largest first"
    );
    assert!(report.models[0].in_use && report.models[1].tier == Tier::Cpu);
    assert_eq!(
        home.world.told(),
        [
            "e1: unload key-unet.safetensors",
            "e1: unload key-vae.safetensors"
        ]
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn all_and_a_wrong_name() {
    let home = Home::new("all", false);
    home.load().await;
    let (_, wrong) = home
        .free(&["unet.safetensors", "no.such", "results"], agent(), true)
        .await;
    let wrong = wrong.unwrap_err().to_string();
    assert!(
        wrong.contains("no.such") && wrong.contains("clip.safetensors"),
        "{wrong}"
    );
    assert!(
        home.world.told().is_empty() && home.world.names().len() == 4,
        "nothing was freed"
    );

    let (_, done) = home.free(&["all"], agent(), true).await;
    let freed = done.unwrap().freed.unwrap();
    assert_eq!(
        freed.models,
        ["unet.safetensors", "clip.safetensors", "vae.safetensors"]
    );
    assert_eq!(
        (freed.bytes, freed.in_use.as_slice()),
        (800, &["writer.gguf".to_owned()][..])
    );
    let mut told = home.world.told();
    told.sort();
    assert_eq!(told, ["e1: unload all", "e2: unload all"]);

    let (_, done) = home.free(&[], agent(), true).await;
    assert_eq!(done.unwrap().freed, None);
    assert!(home.world.told().is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn kept_results_are_told_and_freed() {
    let home = Home::new("results", false);
    home.run(Origin::Ui, 1).await;
    let end = Instant::now() + Duration::from_secs(20);
    while home
        .engine
        .runtime
        .jobs()
        .iter()
        .any(|j| !j.status.eq(&JobStatus::Succeeded))
    {
        assert!(Instant::now() < end, "the run ends");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let (_, told) = home.free(&[], agent(), true).await;
    let kept = told.unwrap().results;
    assert!(kept.count > 0, "{kept:?}");
    let (_, done) = home.free(&["results"], agent(), true).await;
    let report = done.unwrap();
    assert_eq!(report.freed.unwrap().results, kept.count);
    assert_eq!(report.results, KeptResults::default());
}

#[tokio::test(flavor = "multi_thread")]
async fn an_agent_asks_while_runs_of_the_user_wait() {
    let home = Home::new("ask", false);
    home.load().await;
    // A run of an agent's own is nobody else's business.
    home.engine
        .queue(QueueAction::Pause, Origin::Ui)
        .await
        .unwrap();
    home.run(agent(), 1).await;
    let (asked, done) = home.free(&["clip.safetensors"], agent(), false).await;
    assert!(asked.is_empty() && done.is_ok(), "{asked:?}");
    home.world.told();

    home.waiting(2).await;
    let (asked, refused) = home.free(&["all"], agent(), false).await;
    let question = ApprovalKind::Runs {
        action: RunsQuestion::FreeMemory,
        count: 2,
        workflow: "Harbour".into(),
    };
    assert_eq!(format!("{asked:?}"), format!("[{question:?}]"));
    assert!(
        matches!(refused, Err(CoreError::Denied { .. })),
        "{refused:?}"
    );
    assert!(home.world.told().is_empty() && home.world.names().len() == 3);

    // A yes counts once: the next call asks again.
    for name in ["unet.safetensors", "vae.safetensors"] {
        let (asked, done) = home.free(&[name], agent(), true).await;
        assert_eq!(asked.len(), 1);
        assert_eq!(done.unwrap().freed.unwrap().models, [name]);
        home.world.told();
    }
    // A call that would free nothing asks nothing, and neither does the user's own hand.
    let (asked, _) = home.free(&["writer.gguf"], agent(), true).await;
    assert!(asked.is_empty(), "it is in use: {asked:?}");
    let (asked, done) = home.free(&["all"], Origin::Ui, true).await;
    assert!(asked.is_empty() && done.is_ok());
}

#[tokio::test(flavor = "multi_thread")]
async fn without_a_window_the_answer_is_no() {
    let home = Home::new("headless", true);
    home.load().await;
    home.waiting(1).await;
    let (_, refused) = home.free(&["all"], agent(), true).await;
    assert!(
        matches!(refused, Err(CoreError::Denied { .. })),
        "{refused:?}"
    );
    assert!(home.world.told().is_empty() && home.world.names().len() == 4);
}

#[tokio::test(flavor = "multi_thread")]
async fn the_numbers_of_an_engine_with_nothing_loaded() {
    let home = Home::new("tells", true);
    let req = MemoryAsk {
        free: Vec::new(),
        origin: agent(),
    };
    let report = home.engine.memory(req).await.unwrap();
    let holds: Vec<DiskHolds> = report.disks.iter().map(|d| d.holds).collect();
    assert_eq!(holds, [DiskHolds::Outputs, DiskHolds::Models]);
    assert!(
        report
            .disks
            .iter()
            .all(|d| d.free > 0 && Path::new(&d.path).is_absolute())
    );
    assert!(report.ram.is_some_and(|r| r.total > 0));
    assert!(report.models.is_empty() && report.freed.is_none());
    assert_eq!(report.results, KeptResults::default());
    // Without a card to ask, and no worker that has one, there is none: not a card of zeros.
    if graft_workers::host::card_now().is_none() {
        assert!(report.card.is_none_or(|c| c.vram.total > 0));
    }

    // With nothing loaded, nothing goes, and a name is no model's.
    let free = |name: &str| MemoryAsk {
        free: vec![name.into()],
        origin: agent(),
    };
    let all = home.engine.memory(free("all")).await.unwrap();
    assert_eq!(all.freed, Some(Freed::default()));
    assert!(home.engine.memory(free("unet.safetensors")).await.is_err());
}
