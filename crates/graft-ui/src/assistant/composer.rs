//! The message box: text of one to eight lines, pictures, nodes and results named with "@", the button that sends or
//! stops, and what waits over it (the next message, a question before a message is changed).

use gpui_kit::component::input::{
    Backspace, Enter, Escape, IndentInline, InlineToken, InputContent, InputEvent, MoveDown,
    MoveUp, OutdentInline, Textarea, TextareaState,
};
use gpui_kit::component::tooltip::Tooltip;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_assistant::State;
use graft_assistant::chats::{Draft, Entry, TextFile};
use graft_graph::TurnEdits;
use graft_tokens as tk;
use std::ops::Range;
use std::path::{Path, PathBuf};

use super::panel::AssistantPanel;
use super::{attach, slots, transcript};
use crate::bridge::Severity;
use crate::file_dialog::{self, Purpose};
use crate::icons::{Icon, icon};
use crate::snack;
use crate::theme::{self, StyledExt as _};

/// A node the message names; pictures are cards over the text.
const NODE: &str = "node:";

#[derive(Default)]
pub(super) struct Composer {
    pub input: Option<Entity<TextareaState>>,
    typed: Option<Subscription>,
    pub pictures: Vec<PathBuf>,
    /// Text files, with their text.
    pub files: Vec<TextFile>,
    pub strip: attach::Strip,
    /// The message that is being changed, by its turn.
    pub editing: Option<String>,
    /// A changed message waits for "Keep the changes?".
    pub asking: Option<(String, Draft)>,
    pub at: Option<Mention>,
    /// The model was told that a message is coming.
    prepared: bool,
}

/// The list "@" opens.
pub(super) struct Mention {
    /// What is written for it, with the "@".
    range: Range<usize>,
    pub chosen: usize,
    pub items: Vec<Named>,
    pub(super) scroll: ScrollHandle,
}

#[derive(Clone)]
pub(super) enum Named {
    Node { id: String, title: String },
    Picture { path: PathBuf, name: String },
}

/// "@" and what follows it, up to the cursor.
fn mention(text: &str, cursor: usize) -> Option<(Range<usize>, &str)> {
    let before = text.get(..cursor)?;
    let at = before.rfind('@')?;
    let query = &before[at + 1..];
    let starts = before[..at]
        .chars()
        .next_back()
        .is_none_or(char::is_whitespace);
    (starts && !query.contains(char::is_whitespace)).then_some((at..cursor, query))
}

impl AssistantPanel {
    /// The text field, made when there is a window.
    pub(super) fn input(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Entity<TextareaState> {
        if let Some(there) = &self.composer.input {
            return there.clone();
        }
        let state = cx.new(|cx| {
            TextareaState::new(window, cx)
                .auto_grow(1, tk::chat::BOX_ROWS)
                .submit_on_enter(true)
                .placeholder("Ask for a change or something new")
        });
        let typed =
            cx.subscribe_in(
                &state,
                window,
                |this, _, event: &InputEvent, window, cx| match event {
                    InputEvent::PressEnter { shift: false, .. } => this.submit(window, cx),
                    InputEvent::Change => this.typed(cx),
                    InputEvent::Blur => {
                        this.composer.at = None;
                        cx.notify();
                    }
                    _ => {}
                },
            );
        self.composer.typed = Some(typed);
        self.composer.input = Some(state.clone());
        state
    }

    pub fn focus_box(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let input = self.input(window, cx);
        input.update(cx, |input, cx| input.focus(window, cx));
    }

    pub fn box_focused(&self, window: &Window, cx: &App) -> bool {
        let input = self.composer.input.as_ref();
        input.is_some_and(|i| i.focus_handle(cx).is_focused(window))
    }

    /// What the box holds now.
    pub(super) fn draft(&self, cx: &App) -> Draft {
        let Some(input) = &self.composer.input else {
            return Draft::default();
        };
        let input = input.read(cx);
        let tokens = input.tokens().iter().filter_map(|t| {
            let id = t.token().id().strip_prefix(NODE)?;
            Some(id.to_owned())
        });
        let mut nodes: Vec<String> = Vec::new();
        for id in tokens {
            if !nodes.contains(&id) {
                nodes.push(id);
            }
        }
        Draft {
            text: input.value().trim().to_owned(),
            pictures: self.composer.pictures.clone(),
            nodes,
            files: self.composer.files.clone(),
        }
    }

    /// Fills the box, with the cursor behind it.
    pub(super) fn fill(&mut self, draft: Draft, window: &mut Window, cx: &mut Context<Self>) {
        let names = self.names(cx);
        let mut content = InputContent::new(draft.text.clone());
        for id in &draft.nodes {
            let Some(title) = names.node(id) else {
                continue;
            };
            let text = format!("@{title}");
            if let Some(at) = draft.text.find(&text) {
                let token = InlineToken::new(format!("{NODE}{id}"), text.clone());
                if let Ok(more) = content.clone().with_token(at..at + text.len(), token) {
                    content = more;
                }
            }
        }
        self.composer.pictures = draft.pictures;
        self.composer.files = draft.files;
        self.composer.strip.refused = None;
        self.composer.at = None;
        let input = self.input(window, cx);
        input.update(cx, |input, cx| {
            input.set_value(content, window, cx);
            let end = input.value().len();
            input.set_selected_range(end..end, cx);
        });
        cx.notify();
    }

    pub(super) fn empty_box(&self, cx: &App) -> bool {
        let empty = |i: &Entity<TextareaState>| i.read(cx).value().trim().is_empty();
        self.composer.input.as_ref().is_none_or(empty)
            && self.composer.pictures.is_empty()
            && self.composer.files.is_empty()
    }

    // ---- sending -------------------------------------------------------------------------------

    /// Enter and the Send button.
    pub(super) fn submit(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let draft = self.draft(cx);
        if draft.is_empty() || self.composer.asking.is_some() || !self.all_there(cx) {
            return;
        }
        match self.composer.editing.clone() {
            Some(turn) => self.ask_again(turn, draft, window, cx),
            None => {
                self.fill(Draft::default(), window, cx);
                self.send(draft, cx);
            }
        }
    }

    pub(super) fn send(&mut self, draft: Draft, cx: &mut Context<Self>) {
        let Some(talk) = self.talk.clone() else {
            return;
        };
        // A second message written while an answer comes goes under the one that waits, not in its place.
        let waits = if self.running() {
            talk.take_next()
        } else {
            None
        };
        let draft = match waits {
            Some(first) => together(first, draft),
            None => draft,
        };
        self.before_turn(cx);
        talk.send(draft);
        self.refresh(cx);
        self.scroll.update(cx, |s, cx| s.scroll_to_end(cx));
    }

    /// Sends a message of the chat again, changed or as it was. What came after it goes; when that had changed the
    /// workflow, the user says first whether the changes stay.
    pub(super) fn ask_again(
        &mut self,
        turn: String,
        draft: Draft,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.running() {
            return;
        }
        let changed = self.changed_since(&turn);
        let back =
            |t: &String| self.talk.as_ref().map(|talk| talk.edits(t)) == Some(TurnEdits::Newest);
        if changed.first().is_some_and(back) {
            self.composer.asking = Some((turn, draft));
            cx.notify();
            return;
        }
        self.replace(turn, draft, window, cx);
    }

    /// The turns from this one on that changed the workflow, newest first.
    fn changed_since(&self, turn: &str) -> Vec<String> {
        let entries = self.shown.iter().flat_map(|s| s.chat.entries.iter().rev());
        let mut turns = Vec::new();
        for entry in entries {
            let Entry::Turn(t) = entry else { continue };
            if t.changes > 0 {
                turns.push(t.id.clone());
            }
            if t.id == turn {
                break;
            }
        }
        turns
    }

    /// The answer to "Keep the changes?".
    pub(super) fn answer_keep(&mut self, keep: bool, window: &mut Window, cx: &mut Context<Self>) {
        let Some((turn, draft)) = self.composer.asking.take() else {
            return;
        };
        if let (false, Some(talk)) = (keep, &self.talk) {
            for changed in self.changed_since(&turn) {
                if talk.edits(&changed) == TurnEdits::Newest
                    && let Some(stays) = talk.undo(&changed)
                {
                    snack::show(Severity::Info, stays, Vec::new(), cx);
                }
            }
        }
        self.replace(turn, draft, window, cx);
    }

    fn replace(&mut self, turn: String, draft: Draft, window: &mut Window, cx: &mut Context<Self>) {
        let Some(talk) = self.talk.clone() else {
            return;
        };
        self.before_turn(cx);
        if talk.edit(&turn, draft) {
            self.composer.editing = None;
            self.fill(Draft::default(), window, cx);
        }
        self.refresh(cx);
        self.scroll.update(cx, |s, cx| s.scroll_to_end(cx));
        self.focus_box(window, cx);
    }

    /// Puts a message of the chat into the box, to be changed and sent again.
    pub(super) fn edit_message(&mut self, turn: &str, window: &mut Window, cx: &mut Context<Self>) {
        let Some(draft) = self.turn(turn).map(|t| t.draft.clone()) else {
            return;
        };
        self.composer.editing = Some(turn.to_owned());
        self.fill(draft, window, cx);
        self.focus_box(window, cx);
    }

    fn leave_editing(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.composer.editing = None;
        self.composer.asking = None;
        self.fill(Draft::default(), window, cx);
    }

    /// The × on "Next": the message comes back into the box, unless something else is written there.
    pub(super) fn take_next(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let next = self.talk.as_ref().and_then(|t| t.take_next());
        if let (Some(next), true) = (next, self.empty_box(cx)) {
            self.fill(next, window, cx);
        }
        self.refresh(cx);
        self.focus_box(window, cx);
    }

    fn send_next(&mut self, cx: &mut Context<Self>) {
        if let Some(next) = self.talk.as_ref().and_then(|t| t.take_next()) {
            self.send(next, cx);
        }
    }

    // ---- keys ----------------------------------------------------------------------------------

    /// Escape in the box closes the list, then stops the turn, then leaves the message that is being changed.
    fn escape(&mut self, _: &Escape, window: &mut Window, cx: &mut Context<Self>) {
        if self.picker_open(cx) {
            return;
        }
        let composing = self
            .composer
            .input
            .as_ref()
            .is_some_and(|i| i.read(cx).is_composing());
        if composing {
            return;
        }
        if self.composer.at.take().is_some() {
        } else if self.running() {
            self.stop(cx);
        } else if self.composer.editing.is_some() {
            self.leave_editing(window, cx);
        } else {
            return;
        }
        cx.stop_propagation();
        cx.notify();
    }

    fn up(&mut self, _: &MoveUp, window: &mut Window, cx: &mut Context<Self>) {
        if self.picker_open(cx) {
            return;
        }
        if let Some(at) = &mut self.composer.at {
            at.chosen = at
                .chosen
                .checked_sub(1)
                .unwrap_or(at.items.len().saturating_sub(1));
            at.scroll.scroll_to_item(at.chosen);
        } else if self.empty_box(cx) {
            let last = self.shown.as_ref().and_then(|s| s.chat.turns().next_back());
            let Some(draft) = last.map(|t| t.draft.clone()) else {
                return;
            };
            self.fill(draft, window, cx);
        } else {
            return;
        }
        cx.stop_propagation();
        cx.notify();
    }

    /// Backspace in an empty box goes to the attachments over it.
    fn backspace(&mut self, _: &Backspace, window: &mut Window, cx: &mut Context<Self>) {
        let input = self.composer.input.as_ref();
        let empty = input.is_some_and(|i| i.read(cx).value().is_empty());
        if empty && !self.picker_open(cx) && self.to_the_tiles(window, cx) {
            cx.stop_propagation();
        }
    }

    fn down(&mut self, _: &MoveDown, _: &mut Window, cx: &mut Context<Self>) {
        if self.picker_open(cx) {
            return;
        }
        let Some(at) = &mut self.composer.at else {
            return;
        };
        at.chosen = (at.chosen + 1) % at.items.len().max(1);
        at.scroll.scroll_to_item(at.chosen);
        cx.stop_propagation();
        cx.notify();
    }

    fn enter(&mut self, enter: &Enter, window: &mut Window, cx: &mut Context<Self>) {
        if self.picker_open(cx) {
            return;
        }
        let Some(at) = &self.composer.at else { return };
        if !enter.shift {
            self.name(at.chosen, window, cx);
            cx.stop_propagation();
        }
    }

    fn tab(&mut self, _: &IndentInline, window: &mut Window, cx: &mut Context<Self>) {
        if self.picker_open(cx) {
            return;
        }
        match &self.composer.at {
            Some(at) => self.name(at.chosen, window, cx),
            None => window.focus_next(cx),
        }
        cx.stop_propagation();
    }

    // ---- "@" -----------------------------------------------------------------------------------

    fn typed(&mut self, cx: &mut Context<Self>) {
        cx.notify();
        let empty = self.empty_box(cx);
        if !empty
            && !self.composer.prepared
            && let Some(talk) = &self.talk
        {
            talk.prepare();
        }
        self.composer.prepared = !empty;
        let Some(input) = &self.composer.input else {
            return;
        };
        let input = input.read(cx);
        let text = input.value();
        let found = mention(&text, input.cursor()).filter(|(range, _)| {
            let inside = |t: &std::ops::Range<usize>| t.start < range.end && range.start < t.end;
            !input.tokens().iter().any(|t| inside(&t.range()))
        });
        let Some((range, query)) = found else {
            self.composer.at = None;
            return;
        };
        let query = query.to_lowercase();
        let fits = |name: &str| name.to_lowercase().contains(&query);
        let nodes = self.names(cx).all().into_iter();
        let nodes = nodes.map(|(id, title)| Named::Node { id, title });
        let recent = self
            .outputs
            .read(cx)
            .recent_pictures(tk::chat::RECENT_RESULTS);
        let recent = recent
            .into_iter()
            .map(|(path, name)| Named::Picture { path, name });
        let items: Vec<Named> = nodes
            .chain(recent)
            .filter(|n| match n {
                Named::Node { title, .. } => fits(title),
                Named::Picture { name, .. } => fits(name),
            })
            .collect();
        self.composer.at = (!items.is_empty()).then_some(Mention {
            range,
            chosen: 0,
            items,
            scroll: ScrollHandle::new(),
        });
    }

    /// Takes a row of the list: a node becomes a chip in the text, a result a picture over it.
    fn name(&mut self, row: usize, window: &mut Window, cx: &mut Context<Self>) {
        let Some(at) = self.composer.at.take() else {
            return;
        };
        let (Some(named), Some(input)) = (at.items.get(row), self.composer.input.clone()) else {
            return;
        };
        match named {
            Named::Node { id, title } => {
                let token = InlineToken::new(format!("{NODE}{id}"), format!("@{title}"));
                input.update(cx, |input, cx| {
                    if input
                        .replace_range_with_token(at.range, token, window, cx)
                        .is_ok()
                    {
                        input.insert(" ", window, cx);
                    }
                });
            }
            Named::Picture { path, .. } => {
                let text = input.read(cx).value();
                let left = format!("{}{}", &text[..at.range.start], &text[at.range.end..]);
                let draft = Draft {
                    text: left.trim_end().to_owned(),
                    ..self.draft(cx)
                };
                self.fill(draft, window, cx);
                self.add_pictures(vec![path.clone()], cx);
            }
        }
        self.focus_box(window, cx);
        cx.notify();
    }

    // ---- pictures ------------------------------------------------------------------------------

    fn choose_pictures(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let dir = self.graph.read(cx).inputs_folder();
        let chosen = file_dialog::open_files(Purpose::OpenAttachments, true, &dir, cx);
        cx.spawn_in(window, async move |this, cx| {
            let Some(paths) = chosen.await else { return };
            this.update_in(cx, |this, window, cx| {
                this.add_pictures(paths, cx);
                this.focus_box(window, cx);
            })
            .ok();
        })
        .detach();
    }

    /// A picture or picture files on the clipboard; text is pasted by the box itself.
    fn paste(&mut self, item: &ClipboardItem, cx: &mut Context<Self>) -> bool {
        let mut paths = Vec::new();
        for entry in item.entries() {
            match entry {
                ClipboardEntry::Image(image) if image.format != ImageFormat::Svg => {
                    match self.graph.read(cx).save_pasted(image) {
                        Ok(path) => paths.push(path),
                        Err(e) => tracing::warn!("the pasted picture was not saved: {e}"),
                    }
                }
                ClipboardEntry::ExternalPaths(files) => paths.extend_from_slice(files.paths()),
                // On Wayland, files copied in a file manager arrive as their addresses.
                ClipboardEntry::String(text) => paths.extend(attach::files_of(text.text())),
                _ => {}
            }
        }
        let took = !paths.is_empty();
        self.add_pictures(paths, cx);
        took
    }

    // ---- drawing -------------------------------------------------------------------------------

    pub(super) fn composer(&mut self, window: &mut Window, cx: &mut Context<Self>) -> Div {
        let input = self.input(window, cx);
        let running = self.running();
        let focused = input.focus_handle(cx).is_focused(window);
        let edge = match focused {
            true => tk::ColorRole::BorderActive,
            false => tk::ColorRole::Border,
        };
        let strip = self.strip(window, cx);
        let me = cx.entity().downgrade();
        let field = Textarea::new(&input)
            .appearance(false)
            .aria_label("Message to the Assistant")
            .type_role(tk::TypeRole::Read)
            .px(px(0.0))
            .py(px(0.0))
            .token(|token, _, _| chip(token.token().text().clone()))
            .on_paste(move |item, _, cx| {
                me.update(cx, |this, cx| this.paste(item, cx))
                    .unwrap_or(false)
            });
        let boxed = div()
            .id("assistant-box")
            .w_full()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::S))
            .p(theme::px_space(tk::Space::S))
            .pl(theme::px_space(tk::Space::M))
            .rounded(theme::px_radius(tk::Radius::Large))
            .border_1()
            .border_color(theme::color(edge))
            .bg(theme::color(tk::ColorRole::SurfaceRaised))
            .cursor_text()
            .on_click(cx.listener(|this, _, window, cx| this.focus_box(window, cx)))
            .children(strip)
            .child(
                div()
                    .w_full()
                    .pt(theme::px_space(tk::Space::Xxs))
                    .child(field),
            )
            .children(self.cannot_see(cx))
            .children(self.goes_with(cx))
            .child(
                div()
                    .w_full()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::Xs))
                    .child(
                        transcript::press("assistant-add", Icon::Plus, "Attach files")
                            .tab_index(0)
                            .on_click(cx.listener(|this, _, window, cx| {
                                cx.stop_propagation();
                                this.choose_pictures(window, cx)
                            })),
                    )
                    .child(slots::model_button(self, window, cx))
                    .child(div().flex_1())
                    .child(self.send_button(running, cx)),
            );
        div()
            .relative()
            .w_full()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::S))
            .capture_action(cx.listener(Self::escape))
            .capture_action(cx.listener(Self::up))
            .capture_action(cx.listener(Self::down))
            .capture_action(cx.listener(Self::backspace))
            .capture_action(cx.listener(Self::enter))
            .capture_action(cx.listener(Self::tab))
            .capture_action(cx.listener(|_, _: &OutdentInline, window, cx| {
                window.focus_prev(cx);
                cx.stop_propagation();
            }))
            // Ctrl+Enter sends too; over here it must not start the workflow.
            .on_action(cx.listener(|_, _: &Enter, _, cx| cx.stop_propagation()))
            .children(self.refusal(cx))
            .children(self.keep_or_take_back(cx))
            .children(self.next_message(running, cx))
            .children(self.editing_note(cx))
            .child(boxed)
            .children(self.named_list(cx))
    }

    fn send_button(&self, running: bool, cx: &mut Context<Self>) -> Stateful<Div> {
        let idle = !running && self.empty_box(cx);
        let label = if running {
            "Stop (Esc)"
        } else {
            "Send (Enter)"
        };
        let (fill, ink) = match idle {
            true => (tk::ColorRole::Field, tk::ColorRole::Faint),
            false => (tk::ColorRole::Foreground, tk::ColorRole::Canvas),
        };
        let side = theme::px_size(tk::Size::ChatSend);
        div()
            .id("assistant-send")
            .role(Role::Button)
            .aria_label(if running { "Stop" } else { "Send" })
            .tab_index(0)
            .size(side)
            .flex_none()
            .flex()
            .items_center()
            .justify_center()
            .rounded(theme::px_radius(tk::Radius::Full))
            .border_1()
            .border_color(transparent_black())
            .focus_visible(|s| s.border_color(theme::color(tk::ColorRole::Accent)))
            .bg(theme::color(fill))
            .child(match running {
                true => div()
                    .size(theme::px_size(tk::Size::ChatStop))
                    .rounded(theme::px_radius(tk::Radius::Small))
                    .bg(theme::color(ink))
                    .into_any_element(),
                false => icon(Icon::Send, tk::Size::ChatIcon, ink).into_any_element(),
            })
            .tooltip(move |window, cx| Tooltip::new(label).build(window, cx))
            .when(!idle, |b| {
                let lit = theme::hsla(tk::pressed_of(tk::color(fill)));
                b.cursor_pointer().hover(move |s| s.bg(lit))
            })
            .on_click(cx.listener(move |this, _, window, cx| {
                cx.stop_propagation();
                match running {
                    true => this.stop(cx),
                    false => this.submit(window, cx),
                }
                this.focus_box(window, cx);
            }))
    }

    /// Pictures in the box and a model that only reads: said before sending, with one that can look at them.
    fn cannot_see(&self, cx: &mut Context<Self>) -> Option<Div> {
        let blind = match &self.model {
            Some(Ok(model)) if !model.sees => model.title.clone(),
            _ => return None,
        };
        if self.composer.pictures.is_empty() {
            return None;
        }
        let says = format!("{blind} cannot see pictures, only their names.");
        Some(note(Icon::Info, says, true).children(slots::switch_model(self, cx)))
    }

    /// Assets the text names go to another vendor with it: said before sending.
    fn goes_with(&self, cx: &App) -> Option<Div> {
        let text = self.composer.input.as_ref()?.read(cx).value();
        let says = self.talk.as_ref()?.goes_with(&text)?;
        Some(note(Icon::Info, says, true))
    }

    /// "Next: …": written while an answer comes, sent when it has ended.
    fn next_message(&self, running: bool, cx: &mut Context<Self>) -> Option<Div> {
        let next = self.shown.as_ref()?.next.as_ref()?;
        let text = match next.text.is_empty() {
            true => match (next.pictures.len(), next.files.len()) {
                (0, n) => super::lines::count(n, "file"),
                (n, 0) => super::lines::count(n, "picture"),
                (n, m) => super::lines::count(n + m, "file"),
            },
            false => next.text.split_whitespace().collect::<Vec<_>>().join(" "),
        };
        // After a Stop or a failure it waits for a word from the user.
        let send = (!running).then(|| {
            transcript::words("assistant-next-send", "Send")
                .on_click(cx.listener(|this, _, _, cx| this.send_next(cx)))
        });
        Some(
            note(Icon::Clock, format!("Next: {text}"), false)
                .children(send)
                .child(
                    transcript::press("assistant-next-remove", Icon::Close, "Take it back")
                        .on_click(cx.listener(|this, _, window, cx| this.take_next(window, cx))),
                ),
        )
    }

    fn editing_note(&self, cx: &mut Context<Self>) -> Option<Div> {
        let editing = self.composer.editing.is_some() && self.composer.asking.is_none();
        editing.then(|| {
            note(Icon::Edit, "Sending this replaces what followed", false).child(
                transcript::press("assistant-edit-leave", Icon::Close, "Cancel (Esc)").on_click(
                    cx.listener(|this, _, window, cx| {
                        this.leave_editing(window, cx);
                        this.focus_box(window, cx);
                    }),
                ),
            )
        })
    }

    fn keep_or_take_back(&self, cx: &mut Context<Self>) -> Option<Stateful<Div>> {
        self.composer.asking.as_ref()?;
        let choice = |id: &'static str, label: &'static str, keep: bool, cx: &mut Context<Self>| {
            transcript::words(id, label).on_click(
                cx.listener(move |this, _, window, cx| this.answer_keep(keep, window, cx)),
            )
        };
        Some(
            note(Icon::Tree, "Keep the changes?", false)
                .id("assistant-keep-changes")
                .tooltip(|window, cx| {
                    Tooltip::new("The answer you replace changed the workflow").build(window, cx)
                })
                .child(choice("assistant-take-back", "Take back", false, cx))
                .child(choice("assistant-keep", "Keep", true, cx)),
        )
    }

    /// The nodes and results "@" offers, over the box.
    fn named_list(&self, cx: &mut Context<Self>) -> Option<impl IntoElement> {
        let at = self.composer.at.as_ref()?;
        let rows = at.items.iter().enumerate().map(|(i, named)| {
            let (glyph, text, what) = match named {
                Named::Node { title, .. } => (Icon::Tree, title, "Node"),
                Named::Picture { name, .. } => (Icon::Image, name, "Result"),
            };
            crate::rows::row(("assistant-named", i), i == at.chosen)
                .role(Role::ListBoxOption)
                .aria_label(format!("{text}, {what}"))
                .child(crate::rows::glyph(glyph))
                .child(crate::rows::name(text.clone()))
                .child(crate::rows::note(what))
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(move |this, _, window, cx| {
                        cx.stop_propagation();
                        window.prevent_default();
                        this.name(i, window, cx);
                    }),
                )
        });
        Some(deferred(
            div()
                .id("assistant-named-list")
                .role(Role::ListBox)
                .absolute()
                .bottom_full()
                .left_0()
                .right_0()
                .mb(theme::px_space(tk::Space::Xs))
                .max_h(theme::px_size(tk::Size::ChatListMax))
                .overflow_y_scroll()
                .track_scroll(&at.scroll)
                .occlude()
                .py(theme::px_space(tk::Space::Xs))
                .rounded(theme::px_radius(tk::Radius::Medium))
                .border_1()
                .border_color(theme::color(tk::ColorRole::Border))
                .bg(theme::color(tk::ColorRole::SurfaceRaised))
                .elevation(tk::Elevation::Popup)
                .children(rows),
        ))
    }

    /// The State says whether a turn goes on.
    pub(super) fn running(&self) -> bool {
        self.shown.as_ref().is_some_and(|s| s.state != State::Idle)
    }

    pub(super) fn stop(&mut self, cx: &mut Context<Self>) {
        if let Some(talk) = &self.talk {
            talk.stop();
        }
        self.refresh(cx);
    }
}

pub(super) fn name_of(path: &Path) -> String {
    path.file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}

/// A node named in a message.
fn chip(text: SharedString) -> Div {
    div()
        .px(theme::px_space(tk::Space::Xs))
        .rounded(theme::px_radius(tk::Radius::Small))
        .bg(theme::hsla(tk::selection_wash()))
        .text_color(theme::color(tk::ColorRole::Foreground))
        .child(text)
}

/// Two messages that wait, as one.
fn together(first: Draft, then: Draft) -> Draft {
    let mut all = first;
    if !all.text.is_empty() && !then.text.is_empty() {
        all.text.push_str("\n\n");
    }
    all.text.push_str(&then.text);
    for path in then.pictures {
        if !all.pictures.contains(&path) {
            all.pictures.push(path);
        }
    }
    for id in then.nodes {
        if !all.nodes.contains(&id) {
            all.nodes.push(id);
        }
    }
    let new = |f: &TextFile| !all.files.iter().any(|g| g.path == f.path);
    let new: Vec<TextFile> = then.files.into_iter().filter(new).collect();
    all.files.extend(new);
    all
}

/// A line over or in the box; a `whole` one goes on in more lines, with its buttons under it when they do not fit.
pub(super) fn note(glyph: Icon, text: impl Into<SharedString>, whole: bool) -> Div {
    let words = div().flex_1().child(text.into());
    let words = match whole {
        true => words.min_w(theme::px_size(tk::Size::NodeMinWidth)),
        false => words.min_w_0().truncate(),
    };
    div()
        .w_full()
        .min_h(theme::px_size(tk::Size::ChatLine))
        .flex()
        .items_center()
        .when(whole, |n| n.flex_wrap())
        .gap(theme::px_space(tk::Space::S))
        .pl(theme::px_space(tk::Space::Xs))
        .type_role(tk::TypeRole::Ui)
        .text_color(theme::color(tk::ColorRole::Muted))
        .child(icon(glyph, tk::Size::ChatIcon, tk::ColorRole::Muted))
        .child(words)
}

#[cfg(test)]
mod tests {
    use super::{Draft, TextFile, mention, together};

    #[test]
    fn a_second_message_goes_under_the_one_that_waits() {
        let file = |path: &str| TextFile {
            path: path.into(),
            ..TextFile::default()
        };
        let one = Draft {
            pictures: vec!["a.png".into()],
            files: vec![file("x.py")],
            ..Draft::from("first")
        };
        let two = Draft {
            pictures: vec!["a.png".into(), "b.png".into()],
            files: vec![file("x.py"), file("y.py")],
            ..Draft::from("second")
        };
        let both = together(one, two);
        assert_eq!(both.text, "first\n\nsecond");
        assert_eq!((both.pictures.len(), both.files.len()), (2, 2));
        assert_eq!(together(Draft::default(), "only".into()).text, "only");
    }

    #[test]
    fn what_at_means() {
        assert_eq!(mention("@", 1), Some((0..1, "")));
        assert_eq!(mention("make @Sam", 9), Some((5..9, "Sam")));
        assert_eq!(mention("make @Sam stronger", 18), None);
        assert_eq!(mention("me@example", 10), None, "an address is no name");
        assert_eq!(mention("no", 2), None);
    }
}
