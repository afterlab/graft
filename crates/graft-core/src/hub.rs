//! Event fan-out: every subscriber gets its own queue, so one slow UI never holds the engine or the
//! other clients up. A subscriber more than [`BACKLOG`] events behind misses progress events (the
//! next one replaces them) but never a job, node-state, document or approval event.

use crate::{util::lock, EngineEvent, EventStream};
use std::sync::Mutex;

pub const BACKLOG: usize = 8192;

struct Subscriber {
    tx: async_channel::Sender<EngineEvent>,
    /// Shedding progress since the queue passed [`BACKLOG`] (logged once per episode).
    shedding: bool,
}

#[derive(Default)]
pub struct EventHub {
    subscribers: Mutex<Vec<Subscriber>>,
}

impl EventHub {
    pub fn subscribe(&self) -> EventStream {
        let (tx, rx) = async_channel::unbounded();
        lock(&self.subscribers).push(Subscriber { tx, shedding: false });
        rx
    }

    /// Never blocks. A subscriber that stopped listening is removed.
    pub fn publish(&self, event: EngineEvent) {
        let progress = event.is_progress();
        lock(&self.subscribers).retain_mut(|s| {
            if progress && s.tx.len() >= BACKLOG {
                if !s.shedding {
                    s.shedding = true;
                    tracing::warn!("an event subscriber is {BACKLOG} events behind; it misses progress events until it catches up");
                }
                return !s.tx.is_closed();
            }
            s.shedding &= s.tx.len() >= BACKLOG / 2;
            s.tx.try_send(event.clone()).is_ok()
        });
    }

    pub fn subscribers(&self) -> usize {
        lock(&self.subscribers).len()
    }
}
