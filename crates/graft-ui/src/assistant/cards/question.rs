//! A question of the chat as a card, in place of the next line: what, how large, from where, and two buttons. The
//! keyboard goes to it, Escape is "Not now". Answered, it leaves one line: "You allowed the download".

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_assistant::State;
use graft_assistant::chats::{Draft, Part, ToolState};
use graft_core::{ApprovalRequest, PreparePlan};
use graft_tokens as tk;

use super::ask::{self, Asked};
use super::{button, buttons, danger, fact, frame, head, note, plan};
use crate::approvals::text::takes_away;
use crate::assistant::panel::AssistantPanel;
use crate::assistant::transcript;
use crate::icons::Icon;
use crate::theme;
use crate::widgets::with_icon;

type Cx<'a> = Context<'a, AssistantPanel>;

/// The turn waits for the user's answer (`State::Question`; `Talk::answer`).
pub(in crate::assistant) fn question(
    panel: &mut AssistantPanel,
    window: &mut Window,
    cx: &mut Cx,
) -> AnyElement {
    let Some(req) = panel.asking_request() else {
        // The answer came while the row was still there.
        return transcript::line(Icon::Info, "Waiting for your answer", false).into_any_element();
    };
    let names = panel.names(cx);
    let refused = match PreparePlan::asked(&req) {
        Some(_) => "You chose not to download".to_owned(),
        None => ask::asked(&req, Some(&names.doc)).refused,
    };
    let card = match PreparePlan::asked(&req) {
        Some(list) => plan::plan(panel, &req, &list, cx),
        None => generic(panel, &req, &ask::asked(&req, Some(&names.doc)), window, cx),
    };
    let me = cx.entity();
    let id = req.id.clone();
    div()
        .w_full()
        .id(("question", hash(&req.id)))
        .key_context("Question")
        .track_focus(&panel.cards.focus)
        .on_key_down(move |event, _, cx| {
            if event.keystroke.key == "escape" {
                let id = id.clone();
                me.update(cx, |this, cx| this.answer(&id, false, false, &refused, cx));
                cx.stop_propagation();
            }
        })
        .child(card)
        .into_any_element()
}

fn hash(of: &str) -> u64 {
    use std::hash::{Hash as _, Hasher as _};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    of.hash(&mut h);
    h.finish()
}

/// The answer the card asks for; red with its sign when it takes something away.
fn yes(label: &'static str, takes_away: bool) -> Stateful<Div> {
    match takes_away {
        true => with_icon(
            danger("question-yes", label),
            Icon::Trash,
            tk::ColorRole::Error,
        ),
        false => button("question-yes", label, true),
    }
}

fn generic(
    panel: &AssistantPanel,
    req: &ApprovalRequest,
    asked: &Asked,
    window: &mut Window,
    cx: &mut Cx,
) -> Div {
    let shown = super::asset::pictures(req, window, cx);
    let counted = super::asset::counted(req, cx);
    let (yes_me, no_me) = (cx.entity(), cx.entity());
    let (id_yes, id_no) = (req.id.clone(), req.id.clone());
    let remember = panel.cards.remember.contains(&req.id);
    let (allowed, refused) = (asked.allowed.clone(), asked.refused.clone());
    let page = asked.page.clone();
    frame()
        .child(head(asked.glyph, tk::ColorRole::Muted, asked.title.clone()))
        .children(shown)
        .children(asked.facts.iter().map(|(label, value)| match *label {
            "What" => fact(
                label,
                format!("{value}{}", counted.clone().unwrap_or_default()),
            ),
            _ => fact(label, value.clone()),
        }))
        .children(asked.note.clone().map(|n| note(n, tk::ColorRole::Muted)))
        .children(page.map(|url| {
            div()
                .w_full()
                .flex()
                .pl(theme::px_space(tk::Space::Gutter))
                .child(
                    transcript::words("question-terms", "Open the terms page")
                        .on_click(move |_, _, cx| cx.open_url(&url)),
                )
        }))
        .when(asked.remember, |card| {
            let (me, id) = (cx.entity(), req.id.clone());
            card.child(
                div().w_full().pl(theme::px_space(tk::Space::Gutter)).child(
                    gpui_kit::component::checkbox::Checkbox::new("question-remember")
                        .label("Do not ask again for downloads")
                        .checked(remember)
                        .on_click(move |_, _, cx| {
                            me.update(cx, |this, cx| {
                                let set = &mut this.cards.remember;
                                if !set.remove(&id) {
                                    set.insert(id.clone());
                                }
                                cx.notify();
                            })
                        }),
                ),
            )
        })
        .child(
            buttons()
                .child(
                    button("question-no", asked.no, false).on_click(move |_, _, cx| {
                        no_me.update(cx, |this, cx| {
                            this.answer(&id_no, false, false, &refused, cx)
                        })
                    }),
                )
                .child(
                    yes(asked.yes, takes_away(&req.kind)).on_click(move |_, _, cx| {
                        yes_me.update(cx, |this, cx| {
                            let remember = this.cards.remember.contains(&id_yes);
                            this.answer(&id_yes, true, remember, &allowed, cx)
                        })
                    }),
                ),
        )
}

impl AssistantPanel {
    /// Tells the tab row and the status bar which chat works now (a turn goes on in a tab that is not shown, too), and
    /// keeps looking while one does.
    pub(in crate::assistant) fn watch_work(&mut self, cx: &mut Cx) {
        let Some(assistant) = self.assistant.clone() else {
            return;
        };
        let now = assistant.at_work().map(|t| t.doc());
        if crate::assistant::working(cx) != now {
            cx.set_global(crate::assistant::Working(now.clone()));
        }
        if now.is_none() || self.cards.work.is_some() {
            return;
        }
        self.cards.work = Some(cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor().timer(tk::chat::WATCH).await;
                let more = this.update(cx, |this, cx| {
                    // Whether one still works is asked before the rows are read: a turn that ends in between is then
                    // seen by the next look, never left "Answering" by the last one.
                    let busy = assistant.at_work().map(|t| t.doc());
                    // The rows of the chats that answer, also those not on screen.
                    this.keep_list(cx);
                    if crate::assistant::working(cx) != busy {
                        cx.set_global(crate::assistant::Working(busy.clone()));
                    }
                    if busy.is_none() {
                        this.cards.work = None;
                    }
                    busy.is_some()
                });
                if !more.unwrap_or(false) {
                    break;
                }
            }
        }));
    }

    /// When a question comes, the keyboard goes to its card (once; the user may leave it).
    pub(in crate::assistant) fn take_question_focus(&mut self, window: &mut Window, cx: &mut Cx) {
        if std::mem::take(&mut self.cards.refocus) {
            self.focus_box(window, cx);
        }
        match self.asking() {
            Some(id) if self.cards.focused.as_ref() != Some(&id) => {
                self.cards.focused = Some(id);
                let card = self.cards.focus.clone();
                cx.defer_in(window, move |_, window, cx| window.focus(&card, cx));
            }
            None => self.cards.focused = None,
            Some(_) => {}
        }
    }

    /// The question of the turn that is shown, while it waits.
    pub(in crate::assistant) fn asking_request(&self) -> Option<ApprovalRequest> {
        match &self.shown.as_ref()?.state {
            State::Question(req) => Some((**req).clone()),
            _ => None,
        }
    }

    /// Its id: the window's dialog leaves it to the chat while the chat is open.
    pub fn asking(&self) -> Option<String> {
        self.asking_request().map(|r| r.id)
    }

    /// The tool that asks: the newest one of the newest turn that has not finished.
    fn asker(&self) -> Option<(String, usize)> {
        let turn = self.shown.as_ref()?.chat.turns().next_back()?;
        let at = turn.parts.iter().rposition(|p| {
            matches!(p, Part::Tool(t) if matches!(t.state, ToolState::Writing | ToolState::Running))
        })?;
        Some((turn.id.clone(), at))
    }

    /// The user's answer to a question: it goes to the engine, and one line stays in the chat.
    pub(in crate::assistant) fn answer(
        &mut self,
        id: &str,
        allow: bool,
        remember: bool,
        said: &str,
        cx: &mut Cx,
    ) {
        self.leave(id, said, cx);
        if let Some(talk) = &self.talk {
            talk.answer(id, allow, remember);
        }
    }

    /// "Download all" of a list: with the rows left out and the files taken instead.
    pub(in crate::assistant) fn answer_plan(
        &mut self,
        id: &str,
        plan: &PreparePlan,
        choices: &plan::Choices,
        said: String,
        cx: &mut Cx,
    ) {
        self.leave(id, &said, cx);
        let (skip, instead) = choices.answer(plan);
        if let Some(talk) = &self.talk {
            talk.answer_list(id, skip, instead);
        }
    }

    /// The question that what is in the box can answer: one of a tool, not whether a program may be used at all.
    pub(in crate::assistant) fn answerable(&self) -> Option<String> {
        self.asker().and_then(|_| self.asking())
    }

    /// Answers it with a message: a no with these words, and the turn goes on with them.
    pub(in crate::assistant) fn answer_in_words(&mut self, id: &str, draft: Draft, cx: &mut Cx) {
        self.leave(id, "You answered with a message", cx);
        if let Some(talk) = &self.talk {
            talk.answer_with(id, draft);
        }
    }

    fn leave(&mut self, id: &str, said: &str, cx: &mut Cx) {
        if let Some(at) = self.asker() {
            self.cards.answered.insert(at, said.to_owned());
        }
        self.cards.plans.remove(id);
        self.cards.remember.remove(id);
        // The card that had the keyboard is gone: it goes back to the box.
        self.cards.refocus = true;
        self.lay_out(cx);
        cx.notify();
    }
}
