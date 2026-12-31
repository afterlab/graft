//! The list of chats. In a wide panel it stands at the panel's left side and stays (it folds away; whether it is open
//! and how wide it is are kept in `<data>/ui/chats.json`); in a narrow one the clock button of the header opens it over
//! the chat, and it closes after a pick. The chats of this workflow first, then the others, by day; each row says its
//! title, its workflow and when, marks the open chat and a chat that answers now. A click switches, the pencil renames
//! in place (Enter keeps, Escape leaves), the bin deletes after one question. While the chats are read there are grey
//! shapes in their places.

mod days;

use gpui_kit::component::Sizable as _;
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::skeleton::Skeleton;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_assistant::State;
use graft_assistant::chats::Head;
use graft_tokens as tk;
use serde::{Deserialize, Serialize};
use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use super::panel::AssistantPanel;
use super::transcript;
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt as _};

type Cx<'a> = Context<'a, AssistantPanel>;

/// What the list keeps.
#[derive(Default)]
pub(super) struct History {
    /// Over the chat, in a narrow panel.
    pub open: bool,
    /// Its place in the keyboard's order, so that Escape reaches it, and whether it is to have the keyboard next.
    focus: Option<FocusHandle>,
    take_focus: bool,
    /// Beside the chat, in a wide panel.
    pub side: Side,
    /// Where `side` is kept. None: nowhere.
    file: Option<PathBuf>,
    /// The chats, once they are read.
    pub(super) heads: Option<Vec<Head>>,
    /// What the list was read for: the chat on screen as it was then, and the chats that answered.
    read_for: Option<String>,
    /// The chats whose answer goes on, and whether each waits for the model.
    busy: Vec<(String, bool)>,
    /// The chat that is being renamed, and its field.
    renaming: Option<(String, Entity<InputState>)>,
    /// The chat that waits for "Remove this chat?".
    deleting: Option<String>,
    /// A chat of another workflow, with that workflow's id: opened as soon as that workflow is on screen.
    pub(super) pending: Option<(String, String)>,
    /// The left edge of the list beside the chat, for its divider.
    left: Rc<Cell<Pixels>>,
    _enter: Option<Subscription>,
}

/// The list beside the chat: open, and how wide.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub(super) struct Side {
    pub open: bool,
    pub width: f32,
}

impl Default for Side {
    fn default() -> Self {
        Self {
            open: true,
            width: f32::from(theme::px_size(tk::Size::ChatThreadsWidth)),
        }
    }
}

impl Side {
    fn fitted(self) -> Self {
        let (least, most) = (
            f32::from(theme::px_size(tk::Size::ChatThreadsMin)),
            f32::from(theme::px_size(tk::Size::ChatThreadsMax)),
        );
        Self {
            width: self.width.clamp(least, most),
            ..self
        }
    }

    /// As it was kept, or as it is at first.
    pub fn load(file: &Path) -> Self {
        let text = std::fs::read_to_string(file).ok();
        let kept = text.and_then(|t| serde_json::from_str::<Self>(&t).ok());
        kept.unwrap_or_default().fitted()
    }

    pub fn save(&self, file: &Path) -> std::io::Result<()> {
        if let Some(dir) = file.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let text = serde_json::to_string_pretty(self)?;
        graft_types::fs_util::write_atomic(file, text.as_bytes())
    }
}

impl History {
    /// With the list beside the chat as it was kept in `<data>/ui/chats.json`.
    pub fn in_data_dir(data: Option<&Path>) -> Self {
        let file = data.map(|d| d.join("ui").join("chats.json"));
        Self {
            side: file.as_deref().map(Side::load).unwrap_or_default(),
            file,
            ..Self::default()
        }
    }
}

/// What the divider of the list is dragged with.
#[derive(Clone)]
pub(super) struct Divider;

impl Render for Divider {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div()
    }
}

impl AssistantPanel {
    /// The panel is wide enough for the list beside the chat.
    pub(super) fn wide(&self) -> bool {
        self.width.get() >= theme::px_size(tk::Size::ChatThreadsWide)
    }

    /// The list stands beside the chat.
    pub(super) fn beside(&self) -> bool {
        self.wide() && self.history.side.open
    }

    /// The list is on screen, beside the chat or over it.
    pub(super) fn list_shown(&self) -> bool {
        self.beside() || self.history.open && !self.wide()
    }

    /// The clock button: the list beside the chat folds away or comes back; in a narrow panel it opens over the chat,
    /// or closes.
    pub(super) fn toggle_history(&mut self, cx: &mut Cx) {
        let was = self.list_shown();
        if self.wide() {
            self.history.side.open = !self.history.side.open;
            self.keep_side();
        } else {
            self.history.open = !self.history.open;
            self.history.renaming = None;
            self.history.deleting = None;
            self.history.take_focus = self.history.open;
            self.cards.refocus = !self.history.open;
        }
        if !was && self.list_shown() {
            self.history.heads = None;
            self.history.read_for = None;
        }
        self.keep_list(cx);
        cx.notify();
    }

    fn keep_side(&self) {
        if let Some(file) = &self.history.file
            && let Err(e) = self.history.side.save(file)
        {
            tracing::warn!("where the list of chats stands was not kept: {e}");
        }
    }

    /// The list over the chat closes; the one beside it stays.
    fn close_history(&mut self, cx: &mut Cx) {
        // The message box has the keyboard again.
        self.cards.refocus |= self.list_shown() && !self.wide();
        self.history.open = false;
        self.history.renaming = None;
        self.history.deleting = None;
        cx.notify();
    }

    /// Reads the list again when what it shows has changed: another chat, a new title, an answer that began or ended
    /// in any chat.
    pub(super) fn keep_list(&mut self, cx: &mut Cx) {
        let Some(assistant) = &self.assistant else {
            return;
        };
        let busy = assistant.answering().into_iter();
        let busy: Vec<(String, bool)> = busy.map(|(id, s)| (id, s == State::Queued)).collect();
        if busy != self.history.busy {
            self.history.busy = busy;
            cx.notify();
        }
        if !self.list_shown() {
            return;
        }
        let head = self.shown.as_ref().map(|s| {
            let h = &s.chat.head;
            (&h.id, &h.title, &h.updated, &h.graph, s.read_only)
        });
        let key = format!("{head:?} {:?}", self.history.busy);
        if self.history.read_for.as_ref() != Some(&key) {
            self.history.read_for = Some(key);
            self.read_history(cx);
        }
    }

    /// Reads the stored chats: many files, so not on the window's thread. What was listed stays until then.
    fn read_history(&mut self, cx: &mut Cx) {
        let Some(assistant) = self.assistant.clone() else {
            self.history.heads = Some(Vec::new());
            return;
        };
        let graph = self.graph_here(cx);
        crate::rt::call(
            cx,
            async move { assistant.chats(&graph) },
            |this, heads, cx| {
                if this.list_shown() {
                    this.history.heads = Some(heads);
                    cx.notify();
                }
            },
        );
    }

    /// The id inside the file of the workflow on screen.
    fn graph_here(&self, cx: &App) -> String {
        self.names(cx).doc.id.clone()
    }

    /// Opens a chat: one of this workflow here, one of another workflow in that workflow's tab, one whose workflow is
    /// gone or was never saved here and read-only.
    pub(super) fn open_from_history(&mut self, head: &Head, cx: &mut Cx) {
        self.close_history(cx);
        if head.graph == self.graph_here(cx) {
            return self.open_chat(&head.id, cx);
        }
        if let Some(tab) = self.tab_of(&head.graph, cx) {
            self.history.pending = Some((head.graph.clone(), head.id.clone()));
            self.graph
                .update(cx, |canvas, cx| canvas.activate_workflow(tab, cx));
            return;
        }
        if let Some(path) = head.path.clone().filter(|p| p.is_file()) {
            self.history.pending = Some((head.graph.clone(), head.id.clone()));
            let opened = self
                .graph
                .update(cx, |canvas, cx| canvas.open_workflow_path(path, cx));
            if opened {
                return;
            }
            self.history.pending = None;
            tracing::warn!("the workflow of the chat could not be opened");
        }
        self.open_chat(&head.id, cx);
    }

    /// The open tab of the workflow with this id.
    fn tab_of(&self, graph: &str, cx: &App) -> Option<usize> {
        let engine = self.bridge.read(cx).engine()?.clone();
        let tabs = self.graph.read(cx).workflows();
        tabs.iter().position(|tab| {
            let doc = tab.doc.as_ref();
            doc.and_then(|d| engine.with_session(d, |s| s.snapshot().id == graph))
                .unwrap_or(false)
        })
    }

    /// The workflow that was opened for a chat is on screen: the chat comes into it.
    pub(super) fn open_pending_chat(&mut self, cx: &mut Cx) {
        let here = self.graph_here(cx);
        if self
            .history
            .pending
            .as_ref()
            .is_some_and(|(graph, _)| *graph == here)
            && let Some((_, id)) = self.history.pending.take()
        {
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
                    this.leave_rename(cx);
                    this.read_history(cx);
                }
            },
        );
        // The whole name is selected: typing replaces it.
        crate::numeric::focus_all(&state, window, cx);
        self.history.renaming = Some((head.id.clone(), state));
        self.history._enter = Some(enter);
        self.history.deleting = None;
        cx.notify();
    }

    /// Escape in the name field: the name stays as it was.
    pub(super) fn leave_rename(&mut self, cx: &mut Cx) {
        self.history.renaming = None;
        self.history._enter = None;
        self.history.take_focus = true;
        cx.notify();
    }

    /// The bin: asks first.
    pub(super) fn ask_delete(&mut self, id: &str, cx: &mut Cx) {
        self.history.deleting = Some(id.to_owned());
        self.history.renaming = None;
        cx.notify();
    }

    /// The question before a chat is removed; it says so when the chat answers now.
    pub(super) fn delete_question(&self, id: &str) -> &'static str {
        match self.answers(id) {
            Some(_) => "This chat is answering. Stop it and remove it for good?",
            None => "Remove this chat for good?",
        }
    }

    /// Whether this chat's answer goes on (`Some(false)`) or waits for the model (`Some(true)`).
    pub(super) fn answers(&self, id: &str) -> Option<bool> {
        let mut busy = self.history.busy.iter();
        busy.find(|(chat, _)| chat == id).map(|(_, queued)| *queued)
    }

    pub(super) fn delete(&mut self, id: &str, cx: &mut Cx) {
        if let Some(assistant) = &self.assistant
            && let Err(e) = assistant.delete_chat(id)
        {
            tracing::warn!("the chat was not deleted: {e}");
        }
        self.history.deleting = None;
        // The chat on screen may be another one now.
        self.follow(cx);
        self.refresh(cx);
        self.read_history(cx);
        cx.notify();
    }

    /// "Continue in this workflow", under a chat whose workflow is not open.
    pub(super) fn continue_here(&mut self, cx: &mut Cx) {
        if let Some(talk) = &self.talk
            && let Err(e) = talk.continue_here()
        {
            tracing::warn!("the chat could not go on here: {e}");
        }
        self.refresh(cx);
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

    /// The chat that waits for its question, while one does.
    #[cfg(test)]
    pub(super) fn deleting(&self) -> Option<&str> {
        self.history.deleting.as_deref()
    }

    /// The list as it would be drawn: `(part, day, title, second line)` of each row.
    #[cfg(test)]
    pub(super) fn listed(&self, cx: &App) -> Vec<(String, String, String, String)> {
        let mut rows = Vec::new();
        for part in self.parts(cx) {
            for day in part.days {
                for head in day.chats {
                    let (title, line) = (self.row_title(&head), self.row_line(&head));
                    rows.push((part.title.to_owned(), day.label.clone(), title, line));
                }
            }
        }
        rows
    }

    /// The chats by part and day, the one on screen among them also before anything is said in it.
    fn parts(&self, cx: &App) -> Vec<days::Part> {
        let mut heads = self.history.heads.clone().unwrap_or_default();
        let here = self.graph_here(cx);
        let shown = self.shown.as_ref().map(|s| s.chat.head.clone());
        if let Some(shown) = &shown {
            match heads.iter_mut().find(|h| h.id == shown.id) {
                Some(listed) => listed.clone_from(shown),
                // A new chat: at the top of this workflow's chats at once.
                None if shown.graph == here => heads.insert(0, shown.clone()),
                None => {}
            }
        }
        let today = graft_types::fs_util::rfc3339_now();
        let zone = jiff::tz::TimeZone::system();
        let keep = shown.as_ref().map(|h| h.id.as_str());
        days::parts(heads, &here, &today, keep, &zone)
    }

    fn row_title(&self, head: &Head) -> String {
        match head.title.is_empty() {
            true => "New chat".to_owned(),
            false => head.title.clone(),
        }
    }

    /// Under the title: its workflow and when, or that it answers.
    fn row_line(&self, head: &Head) -> String {
        let zone = jiff::tz::TimeZone::system();
        let when = match self.answers(&head.id) {
            Some(false) => "Answering".to_owned(),
            Some(true) => "Waiting".to_owned(),
            None => days::clock(&head.updated, &zone),
        };
        match (head.workflow.is_empty(), when.is_empty()) {
            (true, _) => when,
            (false, true) => head.workflow.clone(),
            (false, false) => format!("{} · {when}", head.workflow),
        }
    }

    fn list_body(&mut self, cx: &mut Cx) -> AnyElement {
        if self.history.heads.is_none() {
            // The panel became wide by being moved or dragged: nothing has asked for the list yet.
            if self.history.read_for.is_none() {
                self.keep_list(cx);
            }
            return skeleton().into_any_element();
        }
        let parts = self.parts(cx);
        if parts.is_empty() {
            return div()
                .w_full()
                .p(theme::px_space(tk::Space::L))
                .text_center()
                .type_role(tk::TypeRole::Ui)
                .text_color(theme::color(tk::ColorRole::Muted))
                .child("No chats yet")
                .into_any_element();
        }
        self.parts_view(parts, cx).into_any_element()
    }

    /// The list over the chat (a narrow panel).
    pub(super) fn history_view(&mut self, window: &mut Window, cx: &mut Cx) -> Option<AnyElement> {
        let take_focus = std::mem::take(&mut self.history.take_focus);
        if !self.history.open || self.wide() {
            return None;
        }
        let focus = self.history.focus.get_or_insert_with(|| cx.focus_handle());
        let focus = focus.clone();
        if take_focus && self.asking().is_none() {
            let list = focus.clone();
            cx.defer_in(window, move |_, window, cx| window.focus(&list, cx));
        }
        let body = self.list_body(cx);
        let me = cx.entity();
        Some(
            div()
                .id("assistant-history")
                .role(Role::Dialog)
                .aria_label("Chats")
                .track_focus(&focus)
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
                    header("Chats").child(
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

    /// The list beside the chat (a wide panel), with its divider.
    pub(super) fn side_view(&mut self, cx: &mut Cx) -> Option<AnyElement> {
        if !self.beside() {
            return None;
        }
        let body = self.list_body(cx);
        let left = self.history.left.clone();
        let width = px(self.history.side.width);
        let measure = canvas(move |b, _, _| left.set(b.left()), |_, _, _, _| {})
            .absolute()
            .inset_0();
        Some(
            div()
                .id("assistant-chats")
                .role(Role::List)
                .aria_label("Chats")
                .relative()
                .flex_none()
                .w(width)
                .h_full()
                .flex()
                .flex_col()
                .border_r_1()
                .border_color(theme::color(tk::ColorRole::Border))
                .bg(theme::color(tk::ColorRole::Surface))
                .child(measure)
                .child(
                    header("Chats").child(
                        transcript::press("chats-fold", Icon::Back, "Hide the chats")
                            .on_click(cx.listener(|this, _, _, cx| this.toggle_history(cx))),
                    ),
                )
                .child(
                    div()
                        .id("assistant-chats-list")
                        .flex_1()
                        .min_h_0()
                        .w_full()
                        .overflow_y_scroll()
                        .child(body),
                )
                .child(
                    div()
                        .id("assistant-chats-divider")
                        .absolute()
                        .top_0()
                        .bottom_0()
                        .right(px(-3.0))
                        .w(px(6.0))
                        .cursor_col_resize()
                        .on_drag(Divider, |_, _, _, cx| cx.new(|_| Divider)),
                )
                .into_any_element(),
        )
    }

    /// The divider moves: the list is as wide as from its left edge to the pointer.
    pub(super) fn drag_divider(&mut self, x: Pixels, cx: &mut Cx) {
        let width = f32::from(x - self.history.left.get());
        let side = Side {
            width,
            ..self.history.side
        }
        .fitted();
        if side != self.history.side {
            self.history.side = side;
            cx.notify();
        }
    }

    /// The divider is let go: its place is kept.
    pub(super) fn drop_divider(&mut self) {
        self.keep_side();
    }

    fn parts_view(&mut self, parts: Vec<days::Part>, cx: &mut Cx) -> Div {
        let here = self.talk.as_ref().map(|t| t.chat_id());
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
                    list = list.child(self.chat_row(&head, current, cx));
                }
            }
        }
        list
    }

    fn chat_row(&mut self, head: &Head, current: bool, cx: &mut Cx) -> AnyElement {
        let key = ElementId::Name(format!("chat-{}", head.id).into());
        if let Some((id, field)) = &self.history.renaming
            && *id == head.id
        {
            return div()
                .id(key)
                .w_full()
                .py(theme::px_space(tk::Space::Xxs))
                .capture_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                    if event.keystroke.key == "escape" {
                        this.leave_rename(cx);
                        cx.stop_propagation();
                    }
                }))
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
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .child(self.delete_question(&head.id)),
                )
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
        let name = self.row_title(head);
        let line = self.row_line(head);
        let answering = self.answers(&head.id).is_some();
        let group = SharedString::from(format!("chat-group-{}", head.id));
        let saved = !head.title.is_empty();
        div()
            .id(key)
            .group(group.clone())
            .role(Role::ListItem)
            .aria_label(format!("{name}, {line}"))
            .aria_selected(current)
            .tab_index(1)
            .w_full()
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .min_h(theme::px_size(tk::Size::ListRow))
            .py(theme::px_space(tk::Space::Xxs))
            .px(theme::px_space(tk::Space::S))
            .rounded(theme::px_radius(tk::Radius::Medium))
            .cursor_pointer()
            .hover(|s| s.bg(theme::color(tk::ColorRole::Field)))
            .focus_visible(|s| s.bg(theme::color(tk::ColorRole::Field)))
            .when(current, |row| row.bg(theme::color(tk::ColorRole::Field)))
            .on_click(cx.listener(move |this, _, _, cx| this.open_from_history(&open, cx)))
            .when(answering, |row| {
                let mark = icon(Icon::Busy, tk::Size::ChatIcon, tk::ColorRole::Accent);
                row.child(crate::assistant::pulse(
                    mark,
                    ("chat-answering", hash(&head.id)),
                ))
            })
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .flex_col()
                    .child(div().truncate().type_role(tk::TypeRole::Ui).child(name))
                    .child(
                        div()
                            .truncate()
                            .type_role(tk::TypeRole::UiSmall)
                            .text_color(theme::color(tk::ColorRole::Muted))
                            .child(line),
                    ),
            )
            .when(current, |row| {
                row.child(icon(Icon::Check, tk::Size::ChatIcon, tk::ColorRole::Muted))
            })
            .when(saved, |row| {
                row.child(
                    div()
                        .flex_none()
                        .flex()
                        .gap(theme::px_space(tk::Space::Xxs))
                        .child(
                            transcript::press(
                                ("chat-rename", hash(&rename.id)),
                                Icon::Edit,
                                "Rename",
                            )
                            .on_click(cx.listener(
                                move |this, _, window, cx| {
                                    cx.stop_propagation();
                                    this.start_rename(&rename, window, cx)
                                },
                            )),
                        )
                        .child(
                            transcript::press(
                                ("chat-delete", hash(&delete)),
                                Icon::Trash,
                                "Remove",
                            )
                            .on_click(cx.listener(
                                move |this, _, _, cx| {
                                    cx.stop_propagation();
                                    this.ask_delete(&delete, cx);
                                },
                            )),
                        ),
                )
            })
            .into_any_element()
    }
}

/// The top of the list: its name and its buttons.
fn header(title: &'static str) -> Div {
    div()
        .flex_none()
        .w_full()
        .flex()
        .items_center()
        .justify_between()
        .px(theme::px_space(tk::Space::M))
        .py(theme::px_space(tk::Space::S))
        .child(div().type_role(tk::TypeRole::Title).child(title))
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
