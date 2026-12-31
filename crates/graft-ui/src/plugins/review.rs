//! The capability review of an install or update, and "Remove unused versions": the engine calls
//! behind the two confirmation boxes the Plugins window shows.

use gpui_kit::*;
use graft_core::{CapabilityRequest, EngineApi, graph::Origin};
use graft_tokens as tk;
use graft_types::fs_util::size_label;

use super::window::{PluginsWindow, Review};
use crate::rt;

impl PluginsWindow {
    /// Reads what the plugin in the confirmation box can do (its files are fetched into the store, nothing
    /// runs). The answer is ignored when the box has moved on to another commit meanwhile.
    pub(super) fn start_review(&mut self, cx: &mut Context<Self>) {
        let (Some(engine), Some(p)) = (self.engine.clone(), self.pending.clone()) else {
            return;
        };
        self.review = Some(Review::Loading);
        let commit = p.resolved.resolution.commit.clone();
        let req = CapabilityRequest {
            source: p.source.clone(),
            commit: commit.clone(),
        };
        rt::call(
            cx,
            async move { engine.plugin_capabilities(req).await },
            move |this, result, cx| {
                if this
                    .pending
                    .as_ref()
                    .map(|p| p.resolved.resolution.commit.as_str())
                    != Some(commit.as_str())
                {
                    return;
                }
                this.review = Some(match result {
                    Ok(caps) => Review::Ready(caps),
                    Err(e) => {
                        let raw = e.to_string();
                        let plain = crate::plain::trouble(&raw).text;
                        cx.emit(super::PluginsEvent::Raw(raw));
                        Review::Failed(plain)
                    }
                });
                cx.notify();
            },
        );
    }

    /// "Remove unused versions": lists what nothing uses and shows the size; nothing is deleted yet.
    pub(super) fn unused_versions(&mut self, cx: &mut Context<Self>) {
        let Some(engine) = self.engine.clone() else {
            return;
        };
        self.busy = true;
        self.gc = None;
        cx.notify();
        rt::call(
            cx,
            async move { engine.plugin_gc(false, Origin::Ui).await },
            |this, result, cx| match result {
                Ok(plan) if plan.entries.is_empty() => {
                    let kept = plan.kept;
                    this.say(
                        format!(
                            "No unused versions: {kept} plugin version{} in the store, all in use.",
                            if kept == 1 { "" } else { "s" }
                        ),
                        tk::ColorRole::Ok,
                        cx,
                    )
                }
                Ok(plan) => {
                    this.gc = Some(plan);
                    this.say(
                        "Check what would be removed, then confirm.",
                        tk::ColorRole::Muted,
                        cx,
                    )
                }
                Err(e) => this.failed("Could not look at the plugin store", &e, cx),
            },
        );
    }

    /// The user confirmed: delete exactly the listed versions.
    pub(super) fn remove_unused(&mut self, cx: &mut Context<Self>) {
        let (Some(engine), Some(_)) = (self.engine.clone(), self.gc.take()) else {
            return;
        };
        self.busy = true;
        cx.notify();
        rt::call(
            cx,
            async move { engine.plugin_gc(true, Origin::Ui).await },
            |this, result, cx| match result {
                Ok(done) => {
                    let n = done.entries.len();
                    this.say(
                        format!(
                            "Removed {n} unused version{}, freed {}.",
                            if n == 1 { "" } else { "s" },
                            size_label(done.bytes)
                        ),
                        tk::ColorRole::Ok,
                        cx,
                    )
                }
                Err(e) => this.failed("Could not remove them", &e, cx),
            },
        );
    }

    pub(super) fn cancel_unused(&mut self, cx: &mut Context<Self>) {
        self.gc = None;
        self.status = None;
        cx.notify();
    }
}
