//! Run on Change: a moment after an edit to the workflow on screen, with no run going, queue it again.

use gpui_kit::*;
use std::time::Duration;

use crate::actions::RunGraph;
use crate::canvas::CanvasView;
use crate::notify::settings;

/// Run > Run on Change: switch the option.
#[derive(Clone, Debug, PartialEq, Action)]
#[action(namespace = graft, no_json)]
pub(crate) struct ToggleRunOnChange;

/// How long the workflow must stay unedited (and the queue empty) before it runs.
const QUIET: Duration = Duration::from_millis(1200);

pub(super) fn install(cx: &mut App) {
    cx.on_action(|_: &ToggleRunOnChange, _| {
        // A failure to save is in the log; the option holds until Graft quits.
        let _ = settings::update(|o| o.run_on_change = !o.run_on_change);
    });
    // Every canvas follows its own edits.
    cx.observe_new(|view: &mut CanvasView, _, cx: &mut Context<CanvasView>| {
        let mut last = view.change_stamp();
        cx.observe_self(move |view, cx| {
            let stamp = view.change_stamp();
            let (before, last_now) = (last, stamp);
            last = last_now;
            // Another workflow coming to the front is not an edit.
            if stamp != before && stamp.0 == before.0 && settings::get().run_on_change {
                schedule(stamp, cx);
            }
        })
        .detach();
    })
    .detach();
}

/// After [`QUIET`], run if nothing was edited since and no run is going; otherwise look again later.
fn schedule(stamp: (u64, u64), cx: &mut Context<CanvasView>) {
    cx.spawn(async move |this, cx| {
        loop {
            cx.background_executor().timer(QUIET).await;
            let Ok(now) = this.read_with(cx, |v, _| v.change_stamp()) else {
                return;
            };
            if now != stamp || !settings::get().run_on_change {
                // Edited again (the newer edit scheduled its own run) or switched off.
                return;
            }
            if crate::notify::running() {
                continue;
            }
            cx.update(|cx| {
                if let Some(window) = cx.active_window() {
                    let _ = window.update(cx, |_, window, cx| {
                        window.dispatch_action(Box::new(RunGraph), cx)
                    });
                }
            });
            return;
        }
    })
    .detach();
}
