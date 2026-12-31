//! The approval queue and its answers.

use gpui_kit::*;
use graft_core::{ApprovalDecision, ApprovalKind, ApprovalRequest, EngineEvent};
use graft_tokens as tk;

use crate::bridge::{BridgeEvent, EngineBridge};

/// Which choice the keyboard would activate.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Choice {
    Deny,
    Approve,
}

/// Answers kept for the record.
const KEEP_ANSWERS: usize = 200;

pub struct ApprovalCenter {
    pub(super) bridge: Entity<EngineBridge>,
    /// Requests waiting for the user, oldest first.
    pub(super) queue: Vec<ApprovalRequest>,
    pub(super) choice: Choice,
    pub(super) remember: bool,
    pub(super) focus: FocusHandle,
    pub(super) was_open: bool,
    /// The question the open Assistant chat shows: the dialog leaves it to the chat, so it is asked once.
    pub(super) chat: Option<String>,
    /// What the user answered, newest last (also the record a dev feed without an engine keeps).
    pub answers: Vec<(String, ApprovalDecision)>,
    _subscription: Subscription,
}

fn is_setup(req: &ApprovalRequest) -> bool {
    matches!(req.kind, ApprovalKind::SyncEnvironment { .. })
}

/// The button Enter presses: Download for a download (a plugin or an agent asked for it and the dialog
/// shows its size, source and licence), Deny for everything else.
fn default_choice(req: Option<&ApprovalRequest>) -> Choice {
    match req.map(|r| &r.kind) {
        Some(ApprovalKind::Download { .. }) => Choice::Approve,
        _ => Choice::Deny,
    }
}

impl ApprovalCenter {
    pub fn new(bridge: Entity<EngineBridge>, cx: &mut Context<Self>) -> Self {
        let subscription = cx.subscribe(&bridge, |this, _, event: &BridgeEvent, cx| {
            this.on_event(&event.0, cx)
        });
        let mut center = Self {
            bridge,
            queue: Vec::new(),
            choice: Choice::Deny,
            remember: false,
            focus: cx.focus_handle(),
            was_open: false,
            chat: None,
            answers: Vec::new(),
            _subscription: subscription,
        };
        center.sync(cx);
        center.choice = default_choice(center.first());
        center
    }

    /// The waiting requests, from the engine's memory (no file is read here).
    fn sync(&mut self, cx: &mut Context<Self>) {
        if let Some(engine) = self.bridge.read(cx).engine().cloned() {
            // Environment setups are the setup screen's to ask (sizes, progress, retry).
            self.queue = engine
                .pending_approvals()
                .into_iter()
                .filter(|r| !is_setup(r))
                .collect();
        }
    }

    fn on_event(&mut self, event: &EngineEvent, cx: &mut Context<Self>) {
        match event {
            EngineEvent::ApprovalRequested { req } if is_setup(req) => {}
            EngineEvent::ApprovalRequested { req } => {
                if self.bridge.read(cx).engine().is_some() {
                    // The engine publishes the request before it knows whether a remembered approval
                    // answers it; ask the engine again a moment later so those never flash a dialog.
                    cx.spawn(async move |this, cx| {
                        cx.background_executor()
                            .timer(tk::timing::DEV_FEED_INTERVAL)
                            .await;
                        this.update(cx, |this, cx| {
                            this.sync(cx);
                            this.reset_choice();
                            cx.notify();
                        })
                        .ok();
                    })
                    .detach();
                } else if !self.queue.iter().any(|r| r.id == req.id) {
                    self.queue.push(req.clone());
                    self.reset_choice();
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

    fn reset_choice(&mut self) {
        if self.dialogs() == 1 {
            self.choice = default_choice(self.first());
            self.remember = false;
        }
    }

    /// The oldest request the dialog asks: the one the chat shows is not among them.
    pub(crate) fn first(&self) -> Option<&ApprovalRequest> {
        self.queue
            .iter()
            .find(|r| self.chat.as_ref() != Some(&r.id))
    }

    /// How many the dialog asks.
    pub(crate) fn dialogs(&self) -> usize {
        let in_chat = self
            .queue
            .iter()
            .filter(|r| self.chat.as_ref() == Some(&r.id));
        self.queue.len() - in_chat.count()
    }

    /// The Assistant panel is open and shows this question (or none): the dialog leaves it alone, or takes it back.
    pub fn in_chat(&mut self, id: Option<String>, cx: &mut Context<Self>) {
        if self.chat != id {
            self.chat = id;
            // A question just answered in the chat is over: word of it is still on its way here, and the dialog must
            // not open for that moment.
            if let Some(engine) = self.bridge.read(cx).engine() {
                let waiting = engine.pending_approvals();
                self.queue.retain(|r| waiting.iter().any(|w| w.id == r.id));
            }
            self.reset_choice();
            cx.notify();
        }
    }

    pub fn waiting(&self) -> usize {
        self.queue.len()
    }

    /// Answer the oldest request. `remember` only counts for an approval.
    pub(super) fn answer(&mut self, approve: bool, cx: &mut Context<Self>) {
        let Some(req) = self.first().cloned() else {
            return;
        };
        let decision = if approve {
            ApprovalDecision::Approved {
                remember: self.remember,
            }
        } else {
            ApprovalDecision::Denied {
                reason: Some("Denied by the user in the app.".into()),
            }
        };
        if let Some(engine) = self.bridge.read(cx).engine().cloned() {
            engine.resolve_approval(&req.id, decision.clone());
        }
        self.answers.push((req.id.clone(), decision));
        if self.answers.len() > KEEP_ANSWERS {
            self.answers.remove(0);
        }
        self.queue.retain(|r| r.id != req.id);
        self.remember = false;
        self.sync(cx);
        self.choice = default_choice(self.first());
        cx.notify();
    }
}
