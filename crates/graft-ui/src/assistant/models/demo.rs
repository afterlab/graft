//! Development builds only (`dev_app --assistant-demo SCENE`): states of downloads and of the Python setup for pictures,
//! because nothing is downloaded for them. The rows and cards draw from the same state a real download leaves.

use gpui_kit::*;
use graft_assistant::models;
use graft_core::{
    Preparation, PrepareFile, PrepareFileState, PrepareHelp, PrepareProblem, PrepareState,
};
use std::cell::RefCell;

use super::hub::{Hub, Needs, Problem, Python, key_of};

thread_local! {
    static SCENE: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// The scene the next hub starts in.
pub fn set(scene: String) {
    SCENE.with(|s| *s.borrow_mut() = Some(scene));
}

const GB: u64 = 1_000_000_000;

/// A download in a state, as the engine tells it: nothing runs behind it.
fn put(hub: &Hub, id: &str, state: PrepareState, done: u64, cx: &mut Context<Hub>) {
    let model = models::model(id).expect("a model of the list");
    let failed = state == PrepareState::Failed;
    let on = state == PrepareState::Downloading;
    let rate = if on { 40_000_000 } else { 0 };
    let file = PrepareFile {
        plugin: "Hugging Face".into(),
        model: key_of(id),
        title: model.title.clone(),
        bytes: model.size(),
        done_bytes: done,
        state: match state {
            PrepareState::Downloading => PrepareFileState::Downloading,
            PrepareState::Failed => PrepareFileState::Failed,
            _ => PrepareFileState::Waiting,
        },
        note: None,
        problem: failed.then(|| PrepareProblem {
            help: PrepareHelp::Retry,
            message: "The connection to huggingface.co was lost. What has arrived is kept.".into(),
        }),
    };
    let shown = Preparation {
        id: format!("demo-{id}"),
        graph: String::new(),
        doc: None,
        title: model.title.clone(),
        state,
        files: vec![file],
        python: None,
        done_bytes: done,
        total_bytes: model.size(),
        bytes_per_sec: rate,
        seconds_left: on.then(|| (model.size() - done) / rate),
        ready: false,
        problems: Vec::new(),
        then_run: false,
        jobs: Vec::new(),
        origin: graft_graph::Origin::Ui,
        turn: None,
        card: None,
        ended_ms: None,
        stopping: false,
        removed_bytes: 0,
    };
    if let Some(engine) = hub.engine(cx) {
        engine.show_preparation(shown);
    }
}

/// Called by a new hub: the scene, if one was asked for.
pub fn apply(hub: &mut Hub, cx: &mut Context<Hub>) {
    let Some(scene) = SCENE.with(|s| s.borrow().clone()) else {
        return;
    };
    let needs = || {
        Python::Needed(Needs {
            bytes: 2_800_000_000,
            disk_needed: 9 * GB,
            disk_free: Some(300 * GB),
        })
    };
    hub.fixed = true;
    let (a, b, c) = ("qwen3.8-27b", "qwen3.5-9b", "gemma-4-12b");
    match scene.as_str() {
        // The PC is still being asked: skeletons.
        "looking" => hub.looked = true,
        "python-needed" => hub.python = needs(),
        "python-ready" => hub.python = Python::Ready,
        "running" => {
            hub.python = Python::Running {
                done: 1_100_000_000,
                total: 2_800_000_000,
            };
            put(hub, a, PrepareState::Downloading, 3_100_000_000, cx);
            hub.details = true;
        }
        "running-model" => {
            hub.python = Python::Ready;
            put(hub, a, PrepareState::Downloading, 3_100_000_000, cx);
        }
        "paused" => {
            hub.python = Python::Ready;
            put(hub, a, PrepareState::Paused, 5_200_000_000, cx);
        }
        "failed" => {
            hub.python = Python::Ready;
            put(hub, a, PrepareState::Failed, 2_000_000_000, cx);
        }
        "python-failed" => {
            hub.python = Python::Failed {
                title: "No connection".into(),
                hint: "Check the network, then retry".into(),
            };
        }
        "no-room" => {
            hub.python = Python::Ready;
            hub.problems.insert(
                a.into(),
                Problem::NoRoom {
                    needed: 17_300_000_000,
                    free: 2_100_000_000,
                },
            );
        }
        // A picker with every state at once.
        "picker" => {
            hub.python = Python::Ready;
            put(hub, a, PrepareState::Downloading, 6_800_000_000, cx);
            put(hub, b, PrepareState::Paused, 2_400_000_000, cx);
            put(hub, c, PrepareState::Failed, 100_000_000, cx);
        }
        other => tracing::warn!("no assistant demo called {other}"),
    }
}
