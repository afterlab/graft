//! The engine's events on their way to the window. A background task gathers what has come since the window last
//! took events, leaves out progress a later event of the same batch replaces and turns preview pictures into images,
//! so the UI thread gets one batch at a time, at most one per frame, with nothing left to convert.

use async_channel::{Receiver, Sender, TryRecvError};
use gpui_kit::{BackgroundExecutor, RenderImage};
use graft_core::EngineEvent;
use graft_engine::RunEvent;
use std::collections::HashSet;
use std::sync::Arc;

/// Events in one batch at most, so a long backlog never holds one frame up.
const BATCH: usize = 1024;

pub struct Arrived {
    pub event: EngineEvent,
    /// The picture of a preview or a streamed picture.
    pub image: Option<Arc<RenderImage>>,
}

/// The events of `rx` in batches. Only one waits at a time: while the window is busy, the next one grows.
pub fn batches(
    rx: Receiver<EngineEvent>,
    background: &BackgroundExecutor,
) -> Receiver<Vec<Arrived>> {
    let (tx, out) = async_channel::bounded(1);
    background.spawn(gather(rx, tx)).detach();
    out
}

async fn gather(rx: Receiver<EngineEvent>, tx: Sender<Vec<Arrived>>) {
    while let Ok(first) = rx.recv().await {
        let mut events = vec![first];
        // What came while the last batch waited to be taken.
        while events.len() < BATCH {
            match rx.try_recv() {
                Ok(event) => events.push(event),
                Err(TryRecvError::Empty | TryRecvError::Closed) => break,
            }
        }
        let batch = latest(events).into_iter().map(arrived).collect();
        if tx.send(batch).await.is_err() {
            return;
        }
    }
}

fn arrived(event: EngineEvent) -> Arrived {
    let image = match &event {
        EngineEvent::Run {
            run:
                RunEvent::NodePreview {
                    width, height, rgb, ..
                }
                | RunEvent::NodeImage {
                    width, height, rgb, ..
                },
        } => crate::canvas::render_rgb(*width, *height, rgb),
        _ => None,
    };
    Arrived { event, image }
}

/// `events` without the steps and pictures of a node that a later one of the same node replaces. A step that says
/// something stays, and so does the last one before the node changes its state.
fn latest(mut events: Vec<EngineEvent>) -> Vec<EngineEvent> {
    let mut newer: HashSet<(u8, String, String)> = HashSet::new();
    let mut keep: Vec<bool> = events
        .iter()
        .rev()
        .map(|event| {
            let EngineEvent::Run { run } = event else {
                return true;
            };
            match run {
                RunEvent::NodeProgress {
                    job, node, message, ..
                } => newer.insert((0, job.0.clone(), node.clone())) || message.is_some(),
                RunEvent::NodePreview { job, node, .. } => {
                    newer.insert((1, job.0.clone(), node.clone()))
                }
                RunEvent::NodeImage {
                    job, node, port, ..
                } => newer.insert((2, job.0.clone(), format!("{node}\n{port}"))),
                RunEvent::NodeState { job, node, .. } => {
                    newer.retain(|(_, j, n)| *j != job.0 || n.split('\n').next() != Some(node));
                    true
                }
                _ => true,
            }
        })
        .collect();
    events.retain(|_| keep.pop().unwrap_or(true));
    events
}

#[cfg(test)]
mod tests {
    use super::*;
    use graft_engine::{JobId, NodeRunState};

    fn step(node: &str, step: u32) -> EngineEvent {
        EngineEvent::Run {
            run: RunEvent::NodeProgress {
                job: JobId("j".into()),
                node: node.into(),
                step,
                total: 9,
                activity: String::new(),
                message: None,
            },
        }
    }

    fn preview(step: u32) -> EngineEvent {
        EngineEvent::Run {
            run: RunEvent::NodePreview {
                job: JobId("j".into()),
                node: "a".into(),
                step,
                width: 2,
                height: 1,
                rgb: vec![step as u8, 0, 9, 1, 2, 3],
            },
        }
    }

    fn done(node: &str) -> EngineEvent {
        EngineEvent::Run {
            run: RunEvent::NodeState {
                job: JobId("j".into()),
                node: node.into(),
                state: NodeRunState::Done { ms: 1 },
            },
        }
    }

    fn log(message: &str) -> EngineEvent {
        EngineEvent::Run {
            run: RunEvent::Log {
                level: "info".into(),
                source: "a".into(),
                message: message.into(),
            },
        }
    }

    fn said(events: &[EngineEvent]) -> Vec<String> {
        events
            .iter()
            .map(|e| match e {
                EngineEvent::Run {
                    run: RunEvent::NodeProgress { node, step, .. },
                } => format!("{node}{step}"),
                EngineEvent::Run {
                    run: RunEvent::NodePreview { step, .. },
                } => format!("picture{step}"),
                EngineEvent::Run {
                    run: RunEvent::NodeState { node, .. },
                } => format!("{node} done"),
                EngineEvent::Run {
                    run: RunEvent::Log { message, .. },
                } => message.clone(),
                _ => "other".into(),
            })
            .collect()
    }

    #[test]
    fn a_later_step_replaces_the_ones_before_it() {
        let events = vec![
            step("a", 1),
            log("one"),
            preview(1),
            step("b", 1),
            step("a", 2),
            preview(2),
            log("two"),
            done("a"),
            step("a", 1),
            step("a", 2),
        ];
        assert_eq!(
            said(&latest(events)),
            ["one", "b1", "a2", "picture2", "two", "a done", "a2"],
            "in their order, log lines and states all there"
        );
    }

    #[test]
    fn a_step_with_words_stays() {
        let EngineEvent::Run {
            run:
                RunEvent::NodeProgress {
                    job,
                    node,
                    step: at,
                    total,
                    activity,
                    ..
                },
        } = step("a", 1)
        else {
            unreachable!()
        };
        let words = EngineEvent::Run {
            run: RunEvent::NodeProgress {
                job,
                node,
                step: at,
                total,
                activity,
                message: Some("halfway".into()),
            },
        };
        assert_eq!(latest(vec![words, step("a", 2)]).len(), 2);
    }

    #[gpui_kit::test]
    fn events_that_pile_up_come_as_one_batch_with_their_pictures_ready(
        cx: &mut gpui_kit::TestAppContext,
    ) {
        let (tx, rx) = async_channel::unbounded();
        let batches = batches(rx, &cx.executor());
        tx.send_blocking(log("first")).unwrap();
        cx.run_until_parked();
        // The window has not taken the first batch: everything after it waits together.
        for at in 1..=500 {
            tx.send_blocking(step("a", at)).unwrap();
            tx.send_blocking(preview(at)).unwrap();
        }
        cx.run_until_parked();
        let first = batches.try_recv().expect("the first event did not wait");
        assert_eq!(first.len(), 1);
        cx.run_until_parked();
        let mut rest = Vec::new();
        while let Ok(batch) = batches.try_recv() {
            rest.push(batch);
            cx.run_until_parked();
        }
        assert!(
            rest.len() <= 3,
            "a thousand events in {} batches",
            rest.len()
        );
        let last = rest
            .last()
            .unwrap()
            .iter()
            .rev()
            .find_map(|a| a.image.clone())
            .expect("a picture");
        assert_eq!(
            last.as_bytes(0).unwrap(),
            [9, 0, 244, 255, 3, 2, 1, 255],
            "blue first, as the window draws it"
        );
    }
}
