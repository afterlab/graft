//! Frame times of the main window, for looking into stutter on a real PC. Off unless `GRAFT_FRAME_LOG` names a
//! file ("-": standard error): then one line a second says how many frames were drawn, how far apart they were and
//! what the UI thread spent on each, and at what pace things move and why (`pace`). `tools/frame_times.py` runs Graft with it and sums the lines up.

use gpui_kit::*;
use std::io::Write;
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use crate::pace::Reason;

const REPORT: Duration = Duration::from_secs(1);
/// Two frames further apart than this had nothing to show in between: the gap is no stutter.
const IDLE: Duration = Duration::from_millis(250);

#[derive(Default)]
struct Seen {
    last: Option<Instant>,
    /// Between the starts of two frames, and from the start to the end of each (ms).
    gaps: Vec<f32>,
    work: Vec<f32>,
    reason: Reason,
}

fn seen() -> Option<&'static Mutex<Seen>> {
    static SEEN: OnceLock<Option<&'static Mutex<Seen>>> = OnceLock::new();
    *SEEN.get_or_init(|| {
        let to = std::env::var_os("GRAFT_FRAME_LOG").filter(|p| !p.is_empty())?;
        let mut out: Box<dyn Write + Send> = if to == "-" {
            Box::new(std::io::stderr())
        } else {
            match std::fs::File::create(&to) {
                Ok(file) => Box::new(file),
                Err(e) => {
                    tracing::warn!("no frame log at {}: {e}", to.display());
                    return None;
                }
            }
        };
        let seen: &'static Mutex<Seen> = Box::leak(Box::default());
        std::thread::spawn(move || {
            let start = Instant::now();
            loop {
                std::thread::sleep(REPORT);
                let (gaps, work, reason) = {
                    let mut s = seen.lock().unwrap_or_else(PoisonError::into_inner);
                    let gaps = std::mem::take(&mut s.gaps);
                    (gaps, std::mem::take(&mut s.work), s.reason)
                };
                if writeln!(out, "{}", line(start.elapsed(), gaps, work, reason))
                    .and_then(|()| out.flush())
                    .is_err()
                {
                    return;
                }
            }
        });
        Some(seen)
    })
}

/// The value `share` of the way through the sorted `values` (0 without any).
fn at(values: &[f32], share: f32) -> f32 {
    let last = values.len().saturating_sub(1);
    values
        .get((last as f32 * share).round() as usize)
        .copied()
        .unwrap_or(0.0)
}

fn line(t: Duration, mut gaps: Vec<f32>, mut work: Vec<f32>, reason: Reason) -> String {
    let frames = work.len();
    gaps.sort_by(f32::total_cmp);
    work.sort_by(f32::total_cmp);
    let mean = |v: &[f32]| {
        if v.is_empty() {
            0.0
        } else {
            v.iter().sum::<f32>() / v.len() as f32
        }
    };
    format!(
        "t={:.1} frames={frames} gap_avg={:.2} gap_p95={:.2} gap_p99={:.2} gap_max={:.2} work_avg={:.2} work_p95={:.2} work_max={:.2} {}",
        t.as_secs_f32(),
        mean(&gaps),
        at(&gaps, 0.95),
        at(&gaps, 0.99),
        at(&gaps, 1.0),
        mean(&work),
        at(&work, 0.95),
        at(&work, 1.0),
        reason.words()
    )
}

/// What moves has another pace from now on.
pub fn paced(reason: Reason) {
    if let Some(seen) = seen() {
        seen.lock().unwrap_or_else(PoisonError::into_inner).reason = reason;
    }
}

/// The window starts a frame.
pub fn begin() {
    let Some(seen) = seen() else { return };
    let mut s = seen.lock().unwrap_or_else(PoisonError::into_inner);
    let now = Instant::now();
    if let Some(gap) = s
        .last
        .replace(now)
        .map(|last| now - last)
        .filter(|gap| *gap < IDLE)
    {
        s.gaps.push(gap.as_secs_f32() * 1000.0);
    }
}

/// The last thing the window draws: it ends the frame's work.
pub fn end() -> Option<impl IntoElement> {
    let seen = seen()?;
    let done = move |_: Bounds<Pixels>, (): (), _: &mut Window, _: &mut App| {
        let mut s = seen.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(start) = s.last {
            s.work.push(start.elapsed().as_secs_f32() * 1000.0);
        }
    };
    Some(canvas(|_, _, _| (), done).absolute().size_0())
}

#[cfg(test)]
mod tests {
    use super::{Duration, REPORT, Reason, line};

    #[test]
    fn a_line_says_how_far_apart_the_frames_were_and_what_they_cost() {
        let gaps = (1..=100).map(|i| i as f32).collect();
        let said = line(
            Duration::from_millis(1500),
            gaps,
            vec![2.0, 4.0],
            Reason::Free,
        );
        assert_eq!(
            said,
            "t=1.5 frames=2 gap_avg=50.50 gap_p95=95.00 gap_p99=99.00 gap_max=100.00 work_avg=3.00 work_p95=4.00 work_max=4.00 pace=60 reason=free"
        );
        assert!(
            line(REPORT, Vec::new(), Vec::new(), Reason::Free).contains("frames=0 gap_avg=0.00")
        );
        for (reason, said) in [
            (Reason::Run, "pace=30 reason=run"),
            (Reason::Late, "pace=30 reason=late"),
        ] {
            assert!(line(REPORT, Vec::new(), Vec::new(), reason).ends_with(said));
        }
    }
}
