//! The approval queue and its answers.

use gpui_kit::*;
use graft_core::{ApprovalDecision, ApprovalKind, ApprovalKindTag, ApprovalRequest, EngineEvent, RememberedApproval};
use graft_tokens as tk;

use crate::bridge::{BridgeEvent, EngineBridge};

/// Which choice the keyboard would activate.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Choice {
    Deny,
    Approve,
}

pub struct ApprovalCenter {
    pub(super) bridge: Entity<EngineBridge>,
    /// Requests waiting for the user, oldest first.
    pub(super) queue: Vec<ApprovalRequest>,
    pub(super) choice: Choice,
    pub(super) remember: bool,
    /// The settings list is open.
    pub(super) settings: bool,
    pub(super) remembered: Vec<RememberedApproval>,
    pub(super) focus: FocusHandle,
    pub(super) was_open: bool,
    /// What the user answered, newest last (also the record a dev feed without an engine keeps).
    pub answers: Vec<(String, ApprovalDecision)>,
    _subscription: Subscription,
}

fn is_setup(req: &ApprovalRequest) -> bool {
    matches!(req.kind, ApprovalKind::SyncEnvironment { .. })
}

impl ApprovalCenter {
    pub fn new(bridge: Entity<EngineBridge>, cx: &mut Context<Self>) -> Self {
        let subscription = cx.subscribe(&bridge, |this, _, event: &BridgeEvent, cx| this.on_event(&event.0, cx));
        let mut center = Self {
            bridge,
            queue: Vec::new(),
            choice: Choice::Deny,
            remember: false,
            settings: false,
            remembered: Vec::new(),
            focus: cx.focus_handle(),
            was_open: false,
            answers: Vec::new(),
            _subscription: subscription,
        };
        center.sync(cx);
        center
    }

    /// The waiting requests, from the engine's memory (no file is read here).
    fn sync(&mut self, cx: &mut Context<Self>) {
        if let Some(engine) = self.bridge.read(cx).engine().cloned() {
            // Environment setups are the setup screen's to ask (sizes, progress, retry).
            self.queue = engine.pending_approvals().into_iter().filter(|r| !is_setup(r)).collect();
        }
    }

    /// The remembered list reads the approvals file: only when that list is shown.
    fn load_remembered(&mut self, cx: &mut Context<Self>) {
        if let Some(engine) = self.bridge.read(cx).engine().cloned() {
            self.remembered = engine.remembered_approvals();
        }
    }

    fn on_event(&mut self, event: &EngineEvent, cx: &mut Context<Self>) {
        match event {
            EngineEvent::ApprovalRequested { req } if is_setup(req) => {}
            EngineEvent::ApprovalRequested { req } => {
                if self.bridge.read(cx).engine().is_some() {
                    // The engine publishes the request before it knows whether a remembered approval
                    // answers it; ask the engine again a moment later so those never flash a dialog.
                    let id = req.id.clone();
                    cx.spawn(async move |this, cx| {
                        cx.background_executor().timer(tk::timing::DEV_FEED_INTERVAL).await;
                        this.update(cx, |this, cx| {
                            this.sync(cx);
                            this.reset_choice(&id);
                            cx.notify();
                        })
                        .ok();
                    })
                    .detach();
                } else if !self.queue.iter().any(|r| r.id == req.id) {
                    self.queue.push(req.clone());
                    self.reset_choice(&req.id);
                    cx.notify();
                }
            }
            EngineEvent::ApprovalResolved { id, .. } => {
                self.queue.retain(|r| r.id != *id);
                self.sync(cx);
                cx.notify();
            }
            _ => {}
        }
    }

    fn reset_choice(&mut self, _id: &str) {
        if self.queue.len() == 1 {
            self.choice = Choice::Deny;
            self.remember = false;
        }
    }

    pub fn waiting(&self) -> usize {
        self.queue.len()
    }

    /// Answer the oldest request. `remember` only counts for an approval.
    pub(super) fn answer(&mut self, approve: bool, cx: &mut Context<Self>) {
        let Some(req) = self.queue.first().cloned() else { return };
        let decision = if approve {
            ApprovalDecision::Approved { remember: self.remember }
        } else {
            ApprovalDecision::Denied { reason: Some("Denied by the user in the app.".into()) }
        };
        if let Some(engine) = self.bridge.read(cx).engine().cloned() {
            engine.resolve_approval(&req.id, decision.clone());
        }
        self.answers.push((req.id.clone(), decision));
        self.queue.retain(|r| r.id != req.id);
        self.choice = Choice::Deny;
        self.remember = false;
        self.sync(cx);
        cx.notify();
    }

    /// Escape: deny the oldest waiting request, else close the remembered list. `false` when
    /// there was nothing to close.
    pub fn dismiss(&mut self, cx: &mut Context<Self>) -> bool {
        if !self.queue.is_empty() {
            self.answer(false, cx);
            true
        } else if self.settings {
            self.close_settings(cx);
            true
        } else {
            false
        }
    }

    pub fn open_settings(&mut self, cx: &mut Context<Self>) {
        self.sync(cx);
        self.load_remembered(cx);
        self.settings = true;
        cx.notify();
    }

    pub(super) fn close_settings(&mut self, cx: &mut Context<Self>) {
        self.settings = false;
        cx.notify();
    }

    pub(super) fn forget(&mut self, kind: ApprovalKindTag, hash: &str, cx: &mut Context<Self>) {
        if let Some(engine) = self.bridge.read(cx).engine().cloned() {
            if let Err(e) = engine.forget_approval(kind, hash) {
                tracing::warn!("could not forget an approval: {e}");
            }
        }
        self.load_remembered(cx);
        cx.notify();
    }
}
