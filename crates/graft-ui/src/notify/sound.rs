//! The run-finished chime: two short notes made here (no sound file), played on the default output device.

use crate::media::audio::{AudioOutput, Pcm};
use std::{sync::Arc, time::Duration};

const RATE: u32 = 44_100;

/// Notes as (frequency in Hz, start in seconds): rising for a finished run, falling for a failed one.
fn notes(finished: bool) -> [(f32, f32); 2] {
    if finished {
        [(659.3, 0.0), (880.0, 0.16)]
    } else {
        [(392.0, 0.0), (277.2, 0.2)]
    }
}

fn chime(finished: bool) -> Pcm {
    let notes = notes(finished);
    let samples = (0..RATE * 7 / 10)
        .map(|n| {
            let t = n as f32 / RATE as f32;
            let v: f32 = notes
                .iter()
                .filter(|(_, start)| t >= *start)
                .map(|(hz, start)| {
                    let age = t - start;
                    (age * hz * std::f32::consts::TAU).sin()
                        * (age / 0.004).min(1.0)
                        * (-age * 6.0).exp()
                })
                .sum();
            (v * 0.3 * f32::from(i16::MAX)) as i16
        })
        .collect::<Vec<_>>();
    Pcm {
        rate: RATE,
        channels: 1,
        samples: samples.into(),
        truncated: false,
    }
}

/// Play the chime on its own thread (the device stream is not Send); no device or a failure is only logged.
pub(super) fn play(finished: bool) {
    // A test makes no sound, and on Windows the audio system goes with the thread of the first chime when no
    // window of the app keeps it loaded.
    if cfg!(test) {
        return;
    }
    std::thread::spawn(move || {
        let pcm = Arc::new(chime(finished));
        let seconds = pcm.duration_s();
        match AudioOutput::start(pcm, 0.0) {
            Ok(out) => {
                std::thread::sleep(Duration::from_secs_f64(seconds + 0.2));
                drop(out);
            }
            Err(e) => tracing::debug!("the run chime did not play: {e}"),
        }
    });
}
