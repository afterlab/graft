//! The global decoder budget (contract §10): at most [`MAX_DECODERS`] playback decoders run at once
//! across every window. A player that gets no permit shows its poster and waits in line; a released
//! permit wakes the longest-waiting player first.

use std::{
    collections::VecDeque,
    sync::{Mutex, PoisonError},
};

/// Playback decoders allowed at once. One-frame decodes (posters, scrub previews, frame steps) are
/// short-lived and not counted.
pub const MAX_DECODERS: usize = 4;

struct Budget {
    running: usize,
    waiting: VecDeque<(u64, async_channel::Sender<()>)>,
}

static BUDGET: Mutex<Budget> = Mutex::new(Budget {
    running: 0,
    waiting: VecDeque::new(),
});

fn budget() -> std::sync::MutexGuard<'static, Budget> {
    BUDGET.lock().unwrap_or_else(PoisonError::into_inner)
}

/// One running decoder's place in the budget; released on drop.
#[derive(Debug)]
pub struct Permit(());

impl Drop for Permit {
    fn drop(&mut self) {
        let mut b = budget();
        b.running = b.running.saturating_sub(1);
        // Wake the first waiter that is still listening; it retries `try_acquire`.
        while let Some((_, tx)) = b.waiting.pop_front() {
            if tx.try_send(()).is_ok() {
                break;
            }
        }
    }
}

/// A permit if fewer than [`MAX_DECODERS`] run.
pub fn try_acquire() -> Option<Permit> {
    let mut b = budget();
    (b.running < MAX_DECODERS).then(|| {
        b.running += 1;
        Permit(())
    })
}

/// Join the line as `ticket` (one entry per player); the receiver fires when a permit frees up.
pub fn wait(ticket: u64) -> async_channel::Receiver<()> {
    let (tx, rx) = async_channel::bounded(1);
    let mut b = budget();
    b.waiting.retain(|(t, _)| *t != ticket);
    b.waiting.push_back((ticket, tx));
    rx
}

/// Leave the line (the player paused, was hidden or dropped).
pub fn leave(ticket: u64) {
    budget().waiting.retain(|(t, _)| *t != ticket);
}

/// Decoders running now.
#[cfg(feature = "dev")]
pub fn running() -> usize {
    budget().running
}
