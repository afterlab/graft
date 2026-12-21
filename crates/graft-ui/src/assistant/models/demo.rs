//! Development builds only (`dev_app --assistant-demo SCENE`): states of downloads and of the Python setup for pictures,
//! because nothing is downloaded for them. The rows and cards draw from the same state a real download leaves.

use gpui_kit::*;
use graft_assistant::models;
use graft_registry::download::{DownloadProgress, DownloadState};
use std::cell::RefCell;

use super::hub::{Hub, Needs, Problem, Python, key_of};
use crate::models::downloads::{DownloadItem, get_view};

thread_local! {
    static SCENE: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// The scene the next hub starts in.
pub fn set(scene: String) {
    SCENE.with(|s| *s.borrow_mut() = Some(scene));
}

const GB: u64 = 1_000_000_000;

fn progress(id: &str, state: DownloadState, done: u64, rate: u64) -> DownloadItem {
    let model = models::model(id).expect("a model of the list");
    let p = DownloadProgress {
        plugin: "huggingface.co".into(),
        model: key_of(id),
        title: model.title.clone(),
        state,
        file: Some(model.file.path.clone()),
        file_index: 0,
        files: 2,
        done_bytes: done,
        total_bytes: model.size(),
        bytes_per_sec: rate,
        message: None,
    };
    let (failed, cancelled) = (
        matches!(state, DownloadState::Failed),
        matches!(state, DownloadState::Cancelled),
    );
    DownloadItem {
        plugin: p.plugin.clone(),
        model: p.model.clone(),
        title: p.title.clone(),
        progress: Some(p),
        message: failed.then(|| "huggingface.co: the connection dropped: timed out".to_owned()),
        failed: failed || cancelled,
        finished: false,
        waiting: false,
    }
}

fn put(id: &str, item: DownloadItem, cx: &mut App) {
    let model = models::model(id).expect("a model of the list");
    let resolved = model.resolved(&graft_core::sources::NetworkSettings::default());
    if let Some(view) = get_view() {
        view.update(cx, |get, cx| get.demo(resolved, item, cx));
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
            put(
                a,
                progress(a, DownloadState::Downloading, 3_100_000_000, 38_000_000),
                cx,
            );
            hub.details = true;
        }
        "running-model" => {
            hub.python = Python::Ready;
            put(
                a,
                progress(a, DownloadState::Downloading, 3_100_000_000, 38_000_000),
                cx,
            );
        }
        "paused" => {
            hub.python = Python::Ready;
            put(
                a,
                progress(a, DownloadState::Cancelled, 5_200_000_000, 0),
                cx,
            );
        }
        "failed" => {
            hub.python = Python::Ready;
            put(a, progress(a, DownloadState::Failed, 2_000_000_000, 0), cx);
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
            put(
                a,
                progress(a, DownloadState::Downloading, 6_800_000_000, 41_000_000),
                cx,
            );
            put(
                b,
                progress(b, DownloadState::Cancelled, 2_400_000_000, 0),
                cx,
            );
            put(c, progress(c, DownloadState::Failed, 100_000_000, 0), cx);
        }
        other => tracing::warn!("no assistant demo called {other}"),
    }
}
