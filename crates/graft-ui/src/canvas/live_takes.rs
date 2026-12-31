//! The sound of nodes that hear the listener (live inputs). Its player belongs to the canvas and is fed as the pieces come, so
//! a take plays on while its node is out of view, in another scope or tab, or in a window nobody sees; the node's card shows
//! the same player. How far it has been heard goes back to the node.

use gpui_kit::*;
use graft_core::{EngineApi, LiveUpdate, Playback};
use graft_engine::{JobId, NodeRunState, RunEvent};
use std::collections::{HashMap, HashSet};

use super::view::CanvasView;
use crate::media::{
    MediaEvent,
    audio::{AudioLayout, AudioPlayer},
};

/// A node of a job.
type Key = (JobId, String);

#[derive(Default)]
pub(super) struct LiveTakes {
    /// The nodes that take changes while they run.
    listening: HashSet<Key>,
    takes: HashMap<Key, Take>,
    lines: HashMap<Key, Line>,
}

struct Take {
    /// The workflow it belongs to.
    uid: u64,
    player: Entity<AudioPlayer>,
    _heard: Subscription,
}

/// What a node is told: one message at a time, and after it only the newest.
#[derive(Default)]
struct Line {
    busy: bool,
    next: Option<Playback>,
}

impl LiveTakes {
    /// The player of the take the first of `paths` made in `job`.
    pub fn player(&self, job: &JobId, paths: &[String]) -> Option<&Entity<AudioPlayer>> {
        paths.iter().find_map(|p| self.takes.get(&(job.clone(), p.clone()))).map(|t| &t.player)
    }
}

impl CanvasView {
    /// A run event of the workflow `uid`.
    pub(super) fn feed_take(&mut self, uid: u64, event: &RunEvent, cx: &mut Context<Self>) {
        match event {
            // A new run: the last one's stream leaves the card, unless its file has taken its place.
            RunEvent::JobStarted { job } => self.drop_takes(|(j, _), t| t.uid == uid && j != job, cx),
            RunEvent::NodeLive { job, node } => {
                let key = (job.clone(), node.clone());
                self.drop_takes(|(_, n), t| t.uid == uid && n == node, cx);
                self.live_takes.listening.insert(key);
            }
            RunEvent::NodeAudio { job, node, sample_rate, channels, pcm, .. } => {
                let key = (job.clone(), node.clone());
                if !self.live_takes.listening.contains(&key) {
                    return;
                }
                let channels = (*channels).clamp(1, u32::from(u16::MAX)) as u16;
                let same = |t: &Take, cx: &App| t.player.read(cx).pcm().is_some_and(|p| p.rate == *sample_rate && p.channels == channels);
                if !self.live_takes.takes.get(&key).is_some_and(|t| same(t, cx)) {
                    if self.tab_of(uid).is_none() {
                        return;
                    }
                    let take = Self::new_take(uid, key.clone(), *sample_rate, channels, cx);
                    self.live_takes.takes.insert(key.clone(), take);
                }
                let samples: Vec<f32> = pcm.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
                self.live_takes.takes[&key].player.update(cx, |p, cx| p.push_stream(&samples, usize::from(channels), cx));
            }
            RunEvent::NodeState { job, node, state } => {
                let cut = match state {
                    NodeRunState::Failed { .. } | NodeRunState::Cancelled | NodeRunState::Skipped => true,
                    NodeRunState::Done { .. } | NodeRunState::Cached => false,
                    NodeRunState::Running { .. } | NodeRunState::Queued => return,
                };
                let key = (job.clone(), node.clone());
                self.live_takes.listening.remove(&key);
                if let Some(take) = self.live_takes.takes.get(&key) {
                    take.player.update(cx, |p, cx| p.end_stream(cut, cx));
                }
            }
            RunEvent::JobFinished { job, .. } => {
                self.live_takes.listening.retain(|(j, _)| j != job);
                self.live_takes.lines.retain(|(j, _), _| j != job);
                for (_, take) in self.live_takes.takes.iter().filter(|((j, _), _)| j == job) {
                    take.player.update(cx, |p, cx| p.end_stream(true, cx));
                }
            }
            _ => {}
        }
    }

    fn new_take(uid: u64, key: Key, rate: u32, channels: u16, cx: &mut Context<Self>) -> Take {
        let player = cx.new(|cx| {
            let mut player = AudioPlayer::new(AudioLayout::node_body(), cx);
            player.begin_stream(rate, channels, cx);
            player.set_live(cx);
            player
        });
        let heard = cx.subscribe(&player, move |this: &mut Self, _, event: &MediaEvent, cx| {
            if let MediaEvent::Heard { position, playing } = event {
                this.tell_heard(key.clone(), Playback { position_s: Some(*position), playing: *playing }, cx);
            }
        });
        Take { uid, player, _heard: heard }
    }

    /// Takes whose tab was closed stop.
    pub(super) fn drop_closed_takes(&mut self, cx: &mut Context<Self>) {
        let open: HashSet<u64> = self.live_takes.takes.values().map(|t| t.uid).filter(|uid| self.tab_of(*uid).is_some()).collect();
        self.drop_takes(|_, t| !open.contains(&t.uid), cx);
    }

    fn drop_takes(&mut self, gone: impl Fn(&Key, &Take) -> bool, cx: &mut Context<Self>) {
        let keys: Vec<Key> = self.live_takes.takes.iter().filter(|(k, t)| gone(k, t)).map(|(k, _)| k.clone()).collect();
        for key in keys {
            let Some(take) = self.live_takes.takes.remove(&key) else { continue };
            // A card may still hold it.
            take.player.update(cx, |p, cx| {
                if p.is_streaming() {
                    p.pause(cx);
                }
            });
            if self.live_takes.listening.contains(&key) {
                self.tell_heard(key, Playback { position_s: None, playing: false }, cx);
            }
        }
    }

    fn tell_heard(&mut self, key: Key, heard: Playback, cx: &mut Context<Self>) {
        let Some(engine) = self.engine.clone() else { return };
        if !self.live_takes.listening.contains(&key) {
            return;
        }
        let line = self.live_takes.lines.entry(key.clone()).or_default();
        if line.busy {
            line.next = Some(heard);
            return;
        }
        line.busy = true;
        let update = LiveUpdate { node: key.1.clone(), playback: Some(heard), ..LiveUpdate::default() };
        let job = key.0.clone();
        // An error says that the node has just ended: there is nobody left to tell.
        crate::rt::call(cx, async move { engine.steer(job, update).await.is_ok() }, move |this: &mut Self, heard, cx| {
            let Some(line) = this.live_takes.lines.get_mut(&key) else { return };
            line.busy = false;
            if let Some(next) = line.next.take().filter(|_| heard) {
                this.tell_heard(key, next, cx);
            }
        });
    }
}
