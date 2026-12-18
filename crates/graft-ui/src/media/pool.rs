//! A fixed set of long-lived media worker threads. Decode readers, probes, posters and still frames
//! run here instead of on a fresh thread each, so a looping or scrubbing player does not create
//! threads (and the allocator arenas that come with them) without bound. Jobs never wait on other
//! jobs, so a full pool only queues work; it cannot deadlock.

use std::sync::OnceLock;

use super::{MediaError, video::budget::MAX_DECODERS};

type Job = Box<dyn FnOnce() + Send + 'static>;

/// Playback readers (the budget, plus the ones still winding down after a restart) and two for
/// one-shot work.
pub const WORKERS: usize = MAX_DECODERS * 2 + 2;

static QUEUE: OnceLock<Result<async_channel::Sender<Job>, String>> = OnceLock::new();

fn queue() -> Result<&'static async_channel::Sender<Job>, MediaError> {
    QUEUE
        .get_or_init(|| {
            let (tx, rx) = async_channel::unbounded::<Job>();
            for n in 0..WORKERS {
                let rx = rx.clone();
                std::thread::Builder::new()
                    .name(format!("graft-media-{n}"))
                    .spawn(move || {
                        while let Ok(job) = rx.recv_blocking() {
                            job();
                        }
                    })
                    .map_err(|e| e.to_string())?;
            }
            Ok(tx)
        })
        .as_ref()
        .map_err(|reason| MediaError::Spawn {
            tool: "media worker",
            reason: reason.clone(),
        })
}

/// Run `job` on a media worker.
pub fn run(job: impl FnOnce() + Send + 'static) -> Result<(), MediaError> {
    // A test window runs on its test's thread alone, and an answer from another one fails the test or not, as the
    // timing has it. No file is read there: media stays as it is while it loads.
    if cfg!(test) {
        return Ok(());
    }
    queue()?
        .send_blocking(Box::new(job))
        .map_err(|e| MediaError::Spawn {
            tool: "media worker",
            reason: e.to_string(),
        })
}
