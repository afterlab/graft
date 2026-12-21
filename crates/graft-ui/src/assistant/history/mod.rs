//! The history of chats: a list over the transcript, opened with the clock button of the panel. The chats of this
//! workflow first, then the others, by day; a click opens one, the pencil renames it, the bin deletes it (after one
//! question). While the chats are read there are grey shapes in their places.

mod days;

use gpui_kit::component::Sizable as _;
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::skeleton::Skeleton;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_assistant::chats::Head;
use graft_tokens as tk;

use super::panel::AssistantPanel;
use super::transcript;
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt as _};

type Cx<'a> = Context<'a, AssistantPanel>;

/// What the history keeps while it is open.
#[derive(Default)]
pub(super) struct History {
    pub open: bool,
    /// The chats, once they are read.
    heads: Option<Vec<Head>>,
    /// The chat that is being renamed, and its field.
    renaming: Option<(String, Entity<InputState>)>,
    /// The chat that waits for "Remove this chat?".
    deleting: Option<String>,
    /// A chat of another workflow: opened as soon as that workflow's talk is shown.
    pub(super) pending: Option<String>,
    _enter: Option<Subscription>,
}

impl AssistantPanel {
    /// The clock button: opens the list, or closes it.
    pub(super) fn toggle_history(&mut self, cx: &mut Cx) {
        match self.history.open {
            true => self.close_history(cx),
            false => {
                self.history.open = true;
                self.history.heads = None;
                self.read_history(cx);
            }
        }
        cx.notify();
    }

    fn close_history(&mut self, cx: &mut Cx) {
        self.history = History::default();
        cx.notify();
    }

    /// Reads the stored chats: many files, so not on the window's thread.
    fn read_history(&mut self, cx: &mut Cx) {
        let (Some(assistant), Some(now)) = (self.assistant.clone(), &self.shown) else {
            self.history.heads = Some(Vec::new());
            return;
        };
        let graph = now.chat.head.graph.clone();
        crate::rt::call(
            cx,
            async move { assistant.chats(&graph) },
            |this, heads, cx| {
                if this.history.open {
                    this.history.heads = Some(heads);
                    cx.notify();
                }
            },
        );
    }

    /// Opens a chat: one of this workflow here, one of another workflow in that workflow's tab.
    pub(super) fn open_from_history(&mut self, head: &Head, cx: &mut Cx) {
        let here = self
            .shown
            .as_ref()
            .is_some_and(|s| s.chat.head.graph == head.graph);
        self.close_history(cx);
        if here {
            return self.open_chat(&head.id, cx);
        }
        let Some(path) = head.path.clone() else {
            return;
        };
        self.history.pending = Some(head.id.clone());
        let opened = self
            .graph
            .update(cx, |canvas, cx| canvas.open_workflow_path(path, cx));
        if !opened {
            self.history.pending = None;
            tracing::warn!("the workflow of the chat could not be opened");
        }
    }

    /// The talk of the workflow that was opened for a chat is shown: the chat comes into it.
    pub(super) fn open_pending_chat(&mut self, cx: &mut Cx) {
        if let Some(id) = self.history.pending.take() {
            self.open_chat(&id, cx);
        }
    }

    pub(super) fn start_rename(&mut self, head: &Head, window: &mut Window, cx: &mut Cx) {
        let title = head.title.clone();
        let state = cx.new(|cx| InputState::new(window, cx).default_value(title));
        let id = head.id.clone();
        let enter = cx.subscribe_in(
            &state,
            window,
            move |this, state, event: &InputEvent, _, cx| {
                if let InputEvent::PressEnter { .. } = event {
                    let name = state.read(cx).value().to_string();
                    if let (Some(assistant), false) = (&this.assistant, name.trim().is_empty())
                        && let Err(e) = assistant.rename_chat(&id, &name)
                    {
                        tracing::warn!("the chat was not renamed: {e}");
                    }
                    this.history.renaming = None;
                    this.read_history(cx);
                    cx.notify();
                }
            },
        );
        state.update(cx, |input, cx| input.focus(window, cx));
        self.history.renaming = Some((head.id.clone(), state));
        self.history._enter = Some(enter);
        self.history.deleting = None;
        cx.notify();
    }

    pub(super) fn delete(&mut self, id: &str, cx: &mut Cx) {
        if let Some(assistant) = &self.assistant
            && let Err(e) = assistant.delete_chat(id)
        {
            tracing::warn!("the chat was not deleted: {e}");
        }
        self.history.deleting = None;
        self.refresh(cx);
        self.read_history(cx);
        cx.notify();
    }

    /// The titles of the chats the list shows, once they are read.
    #[cfg(test)]
    pub(super) fn history_titles(&self) -> Option<Vec<String>> {
        let heads = self.history.heads.as_ref()?;
        Some(heads.iter().map(|h| h.title.clone()).collect())
    }

    /// The rename field, while one is open.
    #[cfg(test)]
    pub(super) fn renaming(&self) -> Option<Entity<InputState>> {
        self.history
            .renaming
            .as_ref()
            .map(|(_, state)| state.clone())
    }

    /// The list, over the transcript.
    pub(super) fn history_view(&mut self, cx: &mut Cx) -> Option<AnyElement> {
        if !self.history.open {
            return None;
        }
        let body = match self.history.heads.clone() {
            None => skeleton().into_any_element(),
            Some(heads) => {
                let graph = self
                    .shown
                    .as_ref()
                    .map(|s| s.chat.head.graph.clone())
                    .unwrap_or_default();
                let today = graft_types::fs_util::rfc3339_now();
                let parts = days::parts(heads, &graph, &today);
                match parts.is_empty() {
                    true => div()
                        .w_full()
                        .p(theme::px_space(tk::Space::L))
                        .text_center()
                        .type_role(tk::TypeRole::Ui)
                        .text_color(theme::color(tk::ColorRole::Muted))
                        .child("No earlier chats yet")
                        .into_any_element(),
                    false => self.parts_view(parts, cx).into_any_element(),
                }
            }
        };
        let me = cx.entity();
        Some(
            div()
                .id("assistant-history")
                .role(Role::Dialog)
                .aria_label("Earlier chats")
                .absolute()
                .inset_0()
                .flex()
                .flex_col()
                .bg(theme::color(tk::ColorRole::Surface))
                .on_key_down(move |event, _, cx| {
                    if event.keystroke.key == "escape" {
                        me.update(cx, |this, cx| this.close_history(cx));
                        cx.stop_propagation();
                    }
                })
                .child(
                    div()
                        .flex_none()
                        .w_full()
                        .flex()
                        .items_center()
                        .justify_between()
                        .px(theme::px_space(tk::Space::M))
                        .py(theme::px_space(tk::Space::S))
                        .child(div().type_role(tk::TypeRole::Title).child("Earlier chats"))
                        .child(
                            transcript::press("history-close", Icon::Close, "Close")
                                .on_click(cx.listener(|this, _, _, cx| this.close_history(cx))),
                        ),
                )
                .child(
                    div()
                        .id("assistant-history-list")
                        .flex_1()
                        .min_h_0()
                        .w_full()
                        .overflow_y_scroll()
                        .child(body),
                )
                .into_any_element(),
        )
    }

    fn parts_view(&mut self, parts: Vec<days::Part>, cx: &mut Cx) -> Div {
        let here = self.talk.as_ref().map(|t| t.chat_id());
        let free = !self.running();
        let mut list = div()
            .w_full()
            .flex()
            .flex_col()
            .px(theme::px_space(tk::Space::M))
            .pb(theme::px_space(tk::Space::M));
        for part in parts {
            list = list.child(
                div()
                    .pt(theme::px_space(tk::Space::M))
                    .type_role(tk::TypeRole::UiSmallStrong)
                    .text_color(theme::color(tk::ColorRole::Foreground))
                    .child(part.title),
            );
            let other = part.title != "This workflow";
            for day in part.days {
                list = list.child(
                    div()
                        .pt(theme::px_space(tk::Space::S))
                        .pb(theme::px_space(tk::Space::Xxs))
                        .type_role(tk::TypeRole::UiSmall)
                        .text_color(theme::color(tk::ColorRole::Muted))
                        .child(day.label),
                );
                for head in day.chats {
                    let current = here.as_deref() == Some(head.id.as_str());
                    list = list.child(self.chat_row(&head, current, other, free, cx));
                }
            }
        }
        list
    }

    fn chat_row(
        &mut self,
        head: &Head,
        current: bool,
        other: bool,
        free: bool,
        cx: &mut Cx,
    ) -> AnyElement {
        let key = ElementId::Name(format!("chat-{}", head.id).into());
        if let Some((id, field)) = &self.history.renaming
            && *id == head.id
        {
            return div()
                .id(key)
                .w_full()
                .py(theme::px_space(tk::Space::Xxs))
                .child(Input::new(field).small())
                .into_any_element();
        }
        if self.history.deleting.as_deref() == Some(head.id.as_str()) {
            let id = head.id.clone();
            return div()
                .id(key)
                .w_full()
                .flex()
                .flex_wrap()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
                .py(theme::px_space(tk::Space::S))
                .px(theme::px_space(tk::Space::S))
                .rounded(theme::px_radius(tk::Radius::Medium))
                .border_1()
                .border_color(theme::color(tk::ColorRole::Border))
                .type_role(tk::TypeRole::Ui)
                .child(div().flex_1().min_w_0().child("Remove this chat for good?"))
                .child(
                    transcript::words("history-delete-yes", "Remove")
                        .on_click(cx.listener(move |this, _, _, cx| this.delete(&id, cx))),
                )
                .child(
                    transcript::words("history-delete-no", "Keep it").on_click(cx.listener(
                        |this, _, _, cx| {
                            this.history.deleting = None;
                            cx.notify();
                        },
                    )),
                )
                .into_any_element();
        }
        let (open, rename, delete) = (head.clone(), head.clone(), head.id.clone());
        let name = head.title.clone();
        let workflow = head.workflow.clone();
        let group = SharedString::from(format!("chat-group-{}", head.id));
        div()
            .id(key)
            .group(group.clone())
            .role(Role::ListItem)
            .aria_label(name.clone())
            .tab_index(1)
            .w_full()
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .min_h(theme::px_size(tk::Size::ListRow))
            .px(theme::px_space(tk::Space::S))
            .rounded(theme::px_radius(tk::Radius::Medium))
            .when(free || other, |row| row.cursor_pointer())
            .hover(|s| s.bg(theme::color(tk::ColorRole::Field)))
            .focus_visible(|s| s.bg(theme::color(tk::ColorRole::Field)))
            .when(current, |row| row.bg(theme::color(tk::ColorRole::Field)))
            .on_click(cx.listener(move |this, _, _, cx| {
                if this.running() && this.history_is_here(&open) {
                    return;
                }
                this.open_from_history(&open, cx)
            }))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .flex_col()
                    .child(div().truncate().type_role(tk::TypeRole::Ui).child(name))
                    .when(other, |c| {
                        c.child(
                            div()
                                .truncate()
                                .type_role(tk::TypeRole::UiSmall)
                                .text_color(theme::color(tk::ColorRole::Muted))
                                .child(workflow),
                        )
                    }),
            )
            .when(current, |row| {
                row.child(icon(Icon::Check, tk::Size::ChatIcon, tk::ColorRole::Muted))
            })
            .child(
                div()
                    .flex_none()
                    .flex()
                    .gap(theme::px_space(tk::Space::Xxs))
                    .child(
                        transcript::press(("chat-rename", hash(&rename.id)), Icon::Edit, "Rename")
                            .on_click(cx.listener(move |this, _, window, cx| {
                                cx.stop_propagation();
                                this.start_rename(&rename, window, cx)
                            })),
                    )
                    .child(
                        transcript::press(("chat-delete", hash(&delete)), Icon::Trash, "Remove")
                            .on_click(cx.listener(move |this, _, _, cx| {
                                cx.stop_propagation();
                                this.history.deleting = Some(delete.clone());
                                cx.notify();
                            })),
                    ),
            )
            .into_any_element()
    }

    /// The chat is one of the workflow on screen: it cannot be opened while an answer is written.
    fn history_is_here(&self, head: &Head) -> bool {
        self.shown
            .as_ref()
            .is_some_and(|s| s.chat.head.graph == head.graph)
    }
}

fn hash(of: &str) -> u64 {
    use std::hash::{Hash as _, Hasher as _};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    of.hash(&mut h);
    h.finish()
}

/// Chats that are being read: a line and a smaller one each.
fn skeleton() -> Div {
    let bone = |share: f32, high: tk::Size| {
        Skeleton::new()
            .w(relative(share))
            .h(theme::px_size(high))
            .rounded(theme::px_radius(tk::Radius::Small))
    };
    div()
        .w_full()
        .flex()
        .flex_col()
        .gap(theme::px_space(tk::Space::M))
        .p(theme::px_space(tk::Space::M))
        .child(bone(0.3, tk::Size::IconSmall))
        .children([0.8, 0.65, 0.72, 0.5].map(|share| {
            div()
                .w_full()
                .flex()
                .flex_col()
                .gap(theme::px_space(tk::Space::Xs))
                .child(bone(share, tk::Size::Icon))
                .child(bone(share * 0.5, tk::Size::IconSmall))
        }))
}
