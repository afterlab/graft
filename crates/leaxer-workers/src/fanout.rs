//! A small broadcast to any number of unbounded subscribers (worker lifecycle, worker logs,
//! environment events). Closed receivers are dropped on the next send.

use std::sync::Mutex;
use tokio::sync::mpsc;

pub(crate) struct Fanout<T: Clone> {
    subs: Mutex<Vec<mpsc::UnboundedSender<T>>>,
}

impl<T: Clone> Default for Fanout<T> {
    fn default() -> Self {
        Self { subs: Mutex::new(Vec::new()) }
    }
}

impl<T: Clone> Fanout<T> {
    pub(crate) fn subscribe(&self) -> mpsc::UnboundedReceiver<T> {
        let (tx, rx) = mpsc::unbounded_channel();
        crate::lock(&self.subs).push(tx);
        rx
    }

    pub(crate) fn send(&self, value: T) {
        crate::lock(&self.subs).retain(|tx| tx.send(value.clone()).is_ok());
    }

    /// Skip building a value nobody would receive (a print storm produces many log lines).
    pub(crate) fn is_empty(&self) -> bool {
        crate::lock(&self.subs).is_empty()
    }
}
