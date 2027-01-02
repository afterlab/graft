//! A word to a turn that goes on, seen by everything that waits: Stop, set once; and that the user said something, until it
//! is read.

use tokio::sync::watch;

#[derive(Debug)]
pub struct Stop(watch::Sender<bool>);

impl Default for Stop {
    fn default() -> Self {
        Self(watch::Sender::new(false))
    }
}

impl Stop {
    pub fn set(&self) {
        self.0.send_replace(true);
    }

    pub fn say(&self, set: bool) {
        self.0.send_replace(set);
    }

    pub fn is_set(&self) -> bool {
        *self.0.borrow()
    }

    pub async fn wait(&self) {
        let _ = self.0.subscribe().wait_for(|set| *set).await;
    }
}
