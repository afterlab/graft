//! Event fan-out: every subscriber gets its own bounded queue, so one slow UI never holds the
//! engine or the other clients up.

use crate::{util::lock, EngineEvent, EventStream};
use async_channel::TrySendError;
use std::sync::Mutex;

const QUEUE: usize = 8192;

#[derive(Default)]
pub struct EventHub {
    subscribers: Mutex<Vec<async_channel::Sender<EngineEvent>>>,
}

impl EventHub {
    pub fn subscribe(&self) -> EventStream {
        let (tx, rx) = async_channel::bounded(QUEUE);
        lock(&self.subscribers).push(tx);
        rx
    }

    /// Never blocks. A subscriber that stopped listening is dropped; one whose queue is full misses
    /// this event (progress and previews are the bulk, and the next one replaces it).
    pub fn publish(&self, event: EngineEvent) {
        lock(&self.subscribers).retain(|s| match s.try_send(event.clone()) {
            Ok(()) => true,
            Err(TrySendError::Closed(_)) => false,
            Err(TrySendError::Full(_)) => {
                tracing::warn!("an event subscriber is {QUEUE} events behind; dropping one event");
                true
            }
        });
    }

    pub fn subscribers(&self) -> usize {
        lock(&self.subscribers).len()
    }
}
