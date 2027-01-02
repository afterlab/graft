//! The message box: text of one to eight lines, pictures, nodes and results named with "@", the button that sends or
//! stops, and what waits over it (the next message, a question before a message is changed).

use crate::tip::Tooltip;
use gpui_kit::base::ElementExt as _;
use gpui_kit::component::input::{
    Backspace, Enter, Escape, IndentInline, InlineToken, InputContent, InputEvent, MoveDown,
    MoveRight, MoveUp, OutdentInline, Textarea, TextareaState,
};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_assistant::State;
use graft_assistant::chats::{Draft, Entry, SaidState, TextFile};
use graft_graph::TurnEdits;
use graft_tokens as tk;
use std::cell::Cell;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use super::panel::AssistantPanel;
use super::{attach, slots, transcript};
use crate::assets_tab::at_list;
use crate::bridge::Severity;
use crate::dialog::{self, Ask};
use crate::file_dialog::{self, Purpose};
use crate::icons::{Icon, icon};
use crate::pick_list::{self, PickList};
use crate::popup;
use crate::snack;
use crate::theme::{self, StyledExt as _};

/// What the empty box says, the longest that fits is shown: before a message, and while the assistant works.
const ASKS: [&str; 3] = [
    "Ask for a change or something new",
    "Ask for a change",
    "Ask",
];
const ADDS: [&str; 3] = ["Add something while it works", "Add something", "Add"];

#[cfg(test)]
impl Composer {
    pub fn says(&self) -> &'static str {
        self.says
    }

    pub fn set_boxed(&self, width: Pixels) {
        let mut at = self.boxed.get();
        at.size.width = width;
        self.boxed.set(at);
    }
}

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
    pub at: Option<Mention>,
    /// The chat the user stopped: what was not read comes back into the box.
    pub stopped: Option<String>,
    /// What the empty box says now.
    says: &'static str,
    /// The model was told that a message is coming.
    prepared: bool,
    /// Where the box is drawn: the "@" list opens over it.
    boxed: Rc<Cell<Bounds<Pixels>>>,
}

/// The list "@" opens: the shared one, with the groups Assets, Nodes and Results.
pub(super) struct Mention {
    /// What is written for it, with the "@".
    range: Range<usize>,
    pub items: Vec<Named>,
    list: Entity<PickList>,
}

#[derive(Clone)]
pub(super) enum Named {
    Asset(at_list::Row),
    Node { id: String, title: String },
    Picture { path: PathBuf, name: String },
}

/// An asset the message names; it stays text, as in a prompt.
const ASSET: &str = "asset:";
/// How many assets "@" shows before a letter is written.
const UNASKED: usize = 5;

impl Named {
    fn item(&self, found: Option<pick_list::Item>) -> pick_list::Item {
        match self {
            Named::Asset(_) => found
                .expect("an asset has a row of its own")
                .group("Assets"),
            Named::Node { title, .. } => pick_list::Item::new(title.clone())
                .icon(Icon::Grid)
                .group("Nodes"),
            Named::Picture { name, .. } => pick_list::Item::new(name.clone())
                .icon(Icon::Image)
                .group("Results"),
        }
    }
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
                .placeholder(ASKS[0])
        });
        let typed =
            cx.subscribe_in(
                &state,
                window,
                |this, _, event: &InputEvent, window, cx| match event {
                    InputEvent::PressEnter {
                        shift: false,
                        secondary,
                    } => this.submit(*secondary, window, cx),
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

    /// Enter and the Send button. While an answer comes it steers; `after` (Ctrl+Enter) keeps it for after the answer.
    pub(super) fn submit(&mut self, after: bool, window: &mut Window, cx: &mut Context<Self>) {
        let draft = self.draft(cx);
        if draft.is_empty() || !self.all_there(cx) {
            return;
        }
        match self.composer.editing.clone() {
            Some(turn) => self.ask_again(turn, draft, window, cx),
            None => {
                self.fill(Draft::default(), window, cx);
                self.send(draft, after, cx);
            }
        }
    }

    pub(super) fn send(&mut self, draft: Draft, after: bool, cx: &mut Context<Self>) {
        let Some(talk) = self.talk.clone() else {
            return;
        };
        if !self.running() {
            self.before_turn(cx);
        }
        match after {
            true => talk.send(draft),
            false => talk.steer(draft),
        }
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
            return self.ask_keep(turn, draft, window, cx);
        }
        self.replace(turn, draft, window, cx);
    }

    /// The answer that goes had changed the workflow: whether those changes stay. The chat may move on meanwhile.
    fn ask_keep(
        &mut self,
        turn: String,
        draft: Draft,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let me = cx.entity();
        let panel = me.downgrade();
        dialog::confirm_about(&me, window, cx, move |this, _| {
            let asked = this.turn(&turn).filter(|_| !this.running())?;
            let title = match in_a_line(&asked.draft) {
                said if asked.draft.text.is_empty() => format!("Replace the answer to {said}?"),
                said => format!("Replace the answer to “{}”?", super::lines::short(&said)),
            };
            let answer = |keep: bool| {
                let (panel, turn, draft) = (panel.clone(), turn.clone(), draft.clone());
                move |window: &mut Window, cx: &mut App| {
                    let (turn, draft) = (turn.clone(), draft.clone());
                    panel
                        .update(cx, |p, cx| p.answer_keep(turn, draft, keep, window, cx))
                        .ok();
                }
            };
            let ask = Ask::new(title, "Replace")
                .text("The answer and what came after it go, and your message is sent again.")
                .text(
                    "The answer changed the workflow. Replace keeps those changes, Undo and Replace takes them back first.",
                )
                .or("take-back", "Undo and Replace", answer(false))
                .does(answer(true));
            Some(ask)
        });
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

    fn answer_keep(
        &mut self,
        turn: String,
        draft: Draft,
        keep: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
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
        self.fill(Draft::default(), window, cx);
    }

    /// A message that waits comes back into the box, before what is written there. It stays when it was read meanwhile.
    pub(super) fn take_back(&mut self, id: &str, window: &mut Window, cx: &mut Context<Self>) {
        let back = self.talk.as_ref().and_then(|t| t.take(id));
        if let Some(back) = back {
            let all = together(back, self.draft(cx));
            self.fill(all, window, cx);
        }
        self.refresh(cx);
        self.focus_box(window, cx);
    }

    pub(super) fn drop_message(&mut self, id: &str, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(talk) = &self.talk {
            talk.take(id);
        }
        self.refresh(cx);
        self.focus_box(window, cx);
    }

    /// One that was to be read on the way is kept for after the answer.
    pub(super) fn keep_said(&mut self, id: &str, cx: &mut Context<Self>) {
        if let Some(talk) = &self.talk
            && let Some(draft) = talk.take(id)
        {
            talk.send(draft);
        }
        self.refresh(cx);
    }

    pub(super) fn send_now(&mut self, id: &str, cx: &mut Context<Self>) {
        if !self.running() {
            self.before_turn(cx);
        }
        if let Some(talk) = &self.talk {
            talk.send_now(id);
        }
        self.refresh(cx);
        self.scroll.update(cx, |s, cx| s.scroll_to_end(cx));
    }

    pub(super) fn move_waiting(&mut self, id: &str, up: bool, cx: &mut Context<Self>) {
        if let Some(talk) = &self.talk {
            talk.move_waiting(id, up);
        }
        self.refresh(cx);
    }

    /// The newest message that can still be taken back.
    fn newest_unread(&self) -> Option<String> {
        let chat = &self.shown.as_ref()?.chat;
        let turn = chat.turns().next_back()?;
        let said = turn.said().filter(|s| s.state == SaidState::Waiting);
        let said = said.last().map(|s| s.id.clone());
        said.or_else(|| chat.waiting.last().map(|w| w.id.clone()))
    }

    /// What is in the box answers the question that is open.
    fn answer_with_box(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let draft = self.draft(cx);
        let Some(question) = self.answerable() else {
            return;
        };
        if draft.is_empty() || !self.all_there(cx) {
            return;
        }
        self.fill(Draft::default(), window, cx);
        self.answer_in_words(&question, draft, cx);
        self.refresh(cx);
        self.scroll.update(cx, |s, cx| s.scroll_to_end(cx));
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
        if self.list_key("escape", window, cx) {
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
        if self.list_key("up", window, cx) {
        } else if let Some(id) = self.newest_unread().filter(|_| self.empty_box(cx)) {
            // One that waits comes back before an older one is written again.
            self.take_back(&id, window, cx);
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

    fn down(&mut self, _: &MoveDown, window: &mut Window, cx: &mut Context<Self>) {
        if !self.picker_open(cx) && self.list_key("down", window, cx) {
            cx.stop_propagation();
        }
    }

    /// The Right arrow on an asset with files goes on with them; anywhere else it is the text's.
    fn right(&mut self, _: &MoveRight, window: &mut Window, cx: &mut Context<Self>) {
        if !self.picker_open(cx) && self.list_key("right", window, cx) {
            cx.stop_propagation();
        }
    }

    fn enter(&mut self, enter: &Enter, window: &mut Window, cx: &mut Context<Self>) {
        if !self.picker_open(cx) && !enter.shift && self.list_key("enter", window, cx) {
            cx.stop_propagation();
        }
    }

    fn tab(&mut self, _: &IndentInline, window: &mut Window, cx: &mut Context<Self>) {
        if self.picker_open(cx) {
            return;
        }
        if !self.list_key("tab", window, cx) {
            window.focus_next(cx);
        }
        cx.stop_propagation();
    }

    /// Passes a key to the "@" list while it is open; false when it has no use for it.
    fn list_key(&mut self, key: &'static str, window: &mut Window, cx: &mut Context<Self>) -> bool {
        let Some(list) = self.composer.at.as_ref().map(|at| at.list.clone()) else {
            return false;
        };
        let stroke = Keystroke::parse(key).expect("a key");
        list.update(cx, |list, cx| list.key(&stroke, window, cx))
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
        let query = query.to_owned();
        self.offer(range, &query, cx);
    }

    /// Shows what "@" and `query` can name, at `range` of the text.
    fn offer(&mut self, range: Range<usize>, query: &str, cx: &mut Context<Self>) {
        let low = query.to_lowercase();
        let fits = |name: &str| name.to_lowercase().contains(&low);
        let found = at_list::find(query, cx);
        // Behind a dot only the files of that asset are meant.
        let others = !query.contains('.');
        let nodes = self.names(cx).all().into_iter();
        let nodes = nodes.map(|(id, title)| Named::Node { id, title });
        let recent = self
            .outputs
            .read(cx)
            .recent_pictures(tk::chat::RECENT_RESULTS);
        let recent = recent
            .into_iter()
            .map(|(path, name)| Named::Picture { path, name });
        let rest: Vec<Named> = nodes
            .chain(recent)
            .filter(|n| match n {
                Named::Node { title, .. } => others && fits(title),
                Named::Picture { name, .. } => others && fits(name),
                Named::Asset(_) => false,
            })
            .collect();
        // A name written in full needs no list of assets. With nothing written only the first few stand here, so that
        // the nodes and results are in sight; the list's foot opens all of them.
        let (mut assets, mut rows) = (Vec::new(), Vec::new());
        if !found.done() {
            for (asset, row) in found.rows.iter().zip(found.items()) {
                let again = |n: &Named| matches!(n, Named::Asset(a) if a.asset.id == asset.asset.id && a.file == asset.file);
                if query.is_empty() && (assets.len() == UNASKED || assets.iter().any(again)) {
                    continue;
                }
                assets.push(Named::Asset(asset.clone()));
                rows.push(row);
            }
        }
        let mut rows = rows.into_iter();
        let items: Vec<Named> = assets.into_iter().chain(rest).collect();
        if items.is_empty() {
            self.composer.at = None;
            return;
        }
        let shown: Vec<pick_list::Item> = items
            .iter()
            .map(|n| n.item(matches!(n, Named::Asset(_)).then(|| rows.next()).flatten()))
            .collect();
        let trigger = self.composer.boxed.get();
        let list = match self.composer.at.take() {
            Some(at) => at.list,
            None => self.named_list(trigger, cx),
        };
        let start = range.start;
        let foot = at_list::foot(query.split('.').next().unwrap_or_default(), {
            let panel = cx.weak_entity();
            move |name, window, cx| {
                panel
                    .update(cx, |this, cx| this.write_name(start, name, window, cx))
                    .ok();
            }
        });
        list.update(cx, |list, cx| {
            list.set_trigger(trigger, cx);
            list.set_quiet(found.may_end_here());
            list.set_foot(foot);
            list.renew(shown);
            cx.notify();
        });
        self.composer.at = Some(Mention { range, items, list });
    }

    fn named_list(&self, trigger: Bounds<Pixels>, cx: &mut Context<Self>) -> Entity<PickList> {
        let (picked, more) = (cx.weak_entity(), cx.weak_entity());
        let list = PickList::beside_text(
            "Name an asset, a node or a result",
            Vec::new(),
            trigger,
            cx,
            move |row, window, cx| {
                picked
                    .update(cx, |this, cx| match row {
                        Some(row) => this.name(row, window, cx),
                        None => {
                            this.composer.at = None;
                            cx.notify();
                        }
                    })
                    .ok();
            },
        );
        list.update(cx, |list, _| {
            list.on_more(move |row, window, cx| {
                more.update(cx, |this, cx| this.open_files(row, window, cx))
                    .ok();
            })
        });
        list
    }

    /// "@mira." is written and the list goes on with the files.
    fn open_files(&mut self, row: usize, window: &mut Window, cx: &mut Context<Self>) {
        let (Some(at), Some(input)) = (&self.composer.at, self.composer.input.clone()) else {
            return;
        };
        let Some(Named::Asset(asset)) = at.items.get(row) else {
            return;
        };
        let (range, text) = (at.range.clone(), format!("{}.", asset.text()));
        input.update(cx, |input, cx| {
            input.set_selected_range(range, cx);
            input.replace(text, window, cx);
        });
        self.typed(cx);
    }

    /// "@name " where the caret is, after a space when a word stands before it.
    pub(super) fn write_at_caret(
        &mut self,
        name: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(input) = self.composer.input.clone() else {
            return;
        };
        let at = input.read(cx).cursor();
        let spaced = input.read(cx).value()[..at]
            .chars()
            .next_back()
            .is_some_and(|c| !c.is_whitespace());
        if spaced {
            input.update(cx, |input, cx| input.insert(" ", window, cx));
        }
        let at = input.read(cx).cursor();
        self.put_name(at..at, name, window, cx);
        self.focus_box(window, cx);
    }

    /// Writes the name of an asset that was just made in place of the word at `start`.
    fn write_name(
        &mut self,
        start: usize,
        name: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(input) = self.composer.input.clone() else {
            return;
        };
        let text = input.read(cx).value();
        let word = text.get(start..).and_then(|t| t.strip_prefix('@'));
        let end = word.map_or(text.len(), |w| {
            let end = w.find(|c: char| !(c.is_alphanumeric() || c == '_'));
            start + 1 + end.unwrap_or(w.len())
        });
        self.put_name(start.min(end)..end, name, window, cx);
        self.focus_box(window, cx);
    }

    /// "@name " in place of `range`, as one piece.
    fn put_name(
        &mut self,
        range: Range<usize>,
        name: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(input) = self.composer.input.clone() else {
            return;
        };
        let token = InlineToken::new(format!("{ASSET}{name}"), format!("@{name}"));
        input.update(cx, |input, cx| {
            if input
                .replace_range_with_token(range, token, window, cx)
                .is_ok()
            {
                input.insert(" ", window, cx);
            }
        });
    }

    /// Takes a row of the list: an asset or a node becomes a chip in the text, a result a picture over it.
    fn name(&mut self, row: usize, window: &mut Window, cx: &mut Context<Self>) {
        let Some(at) = self.composer.at.take() else {
            return;
        };
        let (Some(named), Some(input)) = (at.items.get(row), self.composer.input.clone()) else {
            return;
        };
        match named {
            Named::Asset(asset) => {
                let text = asset.text();
                self.put_name(at.range, &text[1..], window, cx);
            }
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

    /// What the empty box says: the longest sentence that fits where the box was drawn.
    pub(super) fn hint(&self, running: bool, window: &Window) -> &'static str {
        let all = if running { ADDS } else { ASKS };
        let width = self.composer.boxed.get().size.width;
        if width <= px(0.0) {
            return all[0];
        }
        let room = width
            - theme::px_space(tk::Space::M)
            - theme::px_space(tk::Space::S)
            // The cursor, and the edges.
            - theme::px_space(tk::Space::Xs);
        let of = tk::font(tk::TypeRole::Read);
        let font = Font {
            weight: FontWeight(f32::from(of.weight)),
            ..font(of.family)
        };
        let size = theme::scaled(of.size);
        let wide = |says: &str| {
            let run = TextRun {
                len: says.len(),
                font: font.clone(),
                color: transparent_black(),
                background_color: None,
                underline: None,
                strikethrough: None,
            };
            let text = SharedString::from(says.to_owned());
            (window.text_system().shape_line(text, size, &[run], None)).width
        };
        let fits = all.into_iter().find(|says| wide(says) <= room);
        fits.unwrap_or(all[all.len() - 1])
    }

    pub(super) fn composer(&mut self, window: &mut Window, cx: &mut Context<Self>) -> Div {
        let input = self.input(window, cx);
        let running = self.running();
        let says = self.hint(running, window);
        if self.composer.says != says {
            self.composer.says = says;
            input.update(cx, |input, cx| input.set_placeholder(says, window, cx));
        }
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
            .on_prepaint({
                let seen = self.composer.boxed.clone();
                move |bounds, _, _| seen.set(bounds)
            })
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
            .children(self.named_tiles(window, cx))
            .child(
                div()
                    .w_full()
                    .pt(theme::px_space(tk::Space::Xxs))
                    .child(field),
            )
            .children(self.cannot_see(cx))
            .child(
                div()
                    .w_full()
                    .flex()
                    // The model's name gives way to Stop; Steer goes under it with Stop when there is no room.
                    .when(running && !self.empty_box(cx), |b| b.flex_wrap())
                    .items_center()
                    .gap(theme::px_space(tk::Space::Xs))
                    .child(
                        transcript::press("assistant-add", Icon::Plus, "Attach files or an asset")
                            .debug_selector(|| "assistant-add".into())
                            .tab_index(0)
                            .on_click(cx.listener(|_, e: &ClickEvent, window, cx| {
                                cx.stop_propagation();
                                let (files, assets) = (cx.weak_entity(), cx.weak_entity());
                                let rows = vec![
                                    popup::Item::new("Attach Files…", move |window, cx| {
                                        files
                                            .update(cx, |this, cx| this.choose_pictures(window, cx))
                                            .ok();
                                    }),
                                    popup::Item::new("From Assets…", move |window, cx| {
                                        assets
                                            .update(cx, |this, cx| {
                                                this.name_from_assets(window, cx)
                                            })
                                            .ok();
                                    }),
                                ];
                                popup::open(rows, e.position(), window, cx);
                            })),
                    )
                    .child(slots::model_button(self, window, cx))
                    .child(
                        div()
                            .flex_none()
                            .ml_auto()
                            .flex()
                            .items_center()
                            .gap(theme::px_space(tk::Space::S))
                            .children(self.steer_button(running, cx))
                            .child(self.send_button(running, cx)),
                    ),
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
            .capture_action(cx.listener(Self::right))
            .capture_action(cx.listener(Self::backspace))
            .capture_action(cx.listener(Self::enter))
            .capture_action(cx.listener(Self::tab))
            .capture_action(cx.listener(|_, _: &OutdentInline, window, cx| {
                window.focus_prev(cx);
                cx.stop_propagation();
            }))
            // Ctrl+Enter is the box's; over here it must not start the workflow.
            .on_action(cx.listener(|_, _: &Enter, _, cx| cx.stop_propagation()))
            .children(self.refusal(cx))
            .children(self.waiting(running, cx))
            .children(self.editing_note(cx))
            .child(boxed)
            .children(self.composer.at.as_ref().map(|at| at.list.clone()))
    }

    fn send_button(&self, running: bool, cx: &mut Context<Self>) -> Stateful<Div> {
        let idle = !running && self.empty_box(cx);
        let label = match running {
            true if self.leaves_runs(cx) => {
                "Stop the answer (Esc). Runs that go on are stopped on their card."
            }
            true => "Stop (Esc)",
            false => "Send (Enter)",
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
                    false => this.submit(false, window, cx),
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

    /// "Steer", and what else can become of the message: beside Stop, while an answer comes and something is written.
    fn steer_button(&self, running: bool, cx: &mut Context<Self>) -> Option<Div> {
        if !running || self.empty_box(cx) {
            return None;
        }
        let (fill, ink) = (tk::ColorRole::Foreground, tk::ColorRole::Canvas);
        let lit = theme::hsla(tk::pressed_of(tk::color(fill)));
        let half = |id: &'static str, label: &'static str| {
            div()
                .id(id)
                .debug_selector(move || id.into())
                .role(Role::Button)
                .aria_label(label)
                .tab_index(0)
                .h(theme::px_size(tk::Size::ChatSend))
                .flex()
                .items_center()
                .border_1()
                .border_color(transparent_black())
                .focus_visible(|s| s.border_color(theme::color(tk::ColorRole::Accent)))
                .bg(theme::color(fill))
                .text_color(theme::color(ink))
                .type_role(tk::TypeRole::Ui)
                .cursor_pointer()
                .hover(move |s| s.bg(lit))
        };
        let round = theme::px_radius(tk::Radius::Full);
        let steer = half("assistant-steer", "Steer")
            .rounded_l(round)
            .pl(theme::px_space(tk::Space::M))
            .pr(theme::px_space(tk::Space::S))
            .child("Steer")
            .tooltip(|window, cx| {
                Tooltip::new("The assistant reads it at its next step (Enter)").build(window, cx)
            })
            .on_click(cx.listener(|this, _, window, cx| {
                cx.stop_propagation();
                this.submit(false, window, cx);
                this.focus_box(window, cx);
            }));
        let more = half("assistant-steer-more", "Other ways to send")
            .rounded_r(round)
            .px(theme::px_space(tk::Space::Xs))
            .child(icon(Icon::CaretDown, tk::Size::IconSmall, ink))
            .on_click(cx.listener(|this, e: &ClickEvent, window, cx| {
                cx.stop_propagation();
                this.ways_to_send(e.position(), window, cx);
            }));
        let parted = div().flex().flex_none().gap(px(1.0));
        Some(parted.child(steer).child(more))
    }

    fn ways_to_send(&self, at: Point<Pixels>, window: &mut Window, cx: &mut Context<Self>) {
        let (now, after, answer) = (cx.weak_entity(), cx.weak_entity(), cx.weak_entity());
        let mut rows = vec![
            popup::Item::new("Steer Now", move |window, cx| {
                now.update(cx, |this, cx| {
                    this.submit(false, window, cx);
                    this.focus_box(window, cx);
                })
                .ok();
            })
            .keys("Enter"),
            popup::Item::new("Send After This Answer", move |window, cx| {
                after
                    .update(cx, |this, cx| {
                        this.submit(true, window, cx);
                        this.focus_box(window, cx);
                    })
                    .ok();
            })
            .keys("Ctrl+Enter"),
        ];
        if self.answerable().is_some() {
            rows.push(popup::Item::new(
                "Answer the Question With This",
                move |window, cx| {
                    answer
                        .update(cx, |this, cx| this.answer_with_box(window, cx))
                        .ok();
                },
            ));
        }
        popup::open(rows, at, window, cx);
    }

    /// The messages that are sent when the answer has ended; after a failure they wait for a word from the user.
    fn waiting(&self, running: bool, cx: &mut Context<Self>) -> Option<Stateful<Div>> {
        let all = &self.shown.as_ref()?.chat.waiting;
        if all.is_empty() {
            return None;
        }
        let head = match running {
            true => "After this answer",
            false => "Not sent yet",
        };
        let many = all.len() > 1;
        let rows = all.iter().enumerate().map(|(ix, w)| {
            let text = in_a_line(&w.draft);
            let id = |what: &str| ElementId::Name(format!("waiting-{what}-{}", w.id).into());
            let (send, edit, up, down, remove) = (
                w.id.clone(),
                w.id.clone(),
                w.id.clone(),
                w.id.clone(),
                w.id.clone(),
            );
            let now = match running {
                true => "Steer with this now",
                false => "Send now",
            };
            let buttons = div()
                .flex_none()
                .ml_auto()
                .flex()
                .child(
                    transcript::press(id("send"), Icon::Send, now)
                        .on_click(cx.listener(move |this, _, _, cx| this.send_now(&send, cx))),
                )
                .child(
                    transcript::press(id("edit"), Icon::Edit, "Edit").on_click(cx.listener(
                        move |this, _, window, cx| {
                            this.take_back(&edit, window, cx);
                        },
                    )),
                )
                .when(many, |b| {
                    b.child(
                        transcript::press(id("up"), Icon::CaretUp, "Move up")
                            .when(ix == 0, |b| b.invisible())
                            .on_click(
                                cx.listener(move |this, _, _, cx| this.move_waiting(&up, true, cx)),
                            ),
                    )
                    .child(
                        transcript::press(id("down"), Icon::CaretDown, "Move down")
                            .when(ix + 1 == all.len(), |b| b.invisible())
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.move_waiting(&down, false, cx)
                            })),
                    )
                })
                .child(
                    transcript::press(id("remove"), Icon::Close, "Remove").on_click(cx.listener(
                        move |this, _, window, cx| this.drop_message(&remove, window, cx),
                    )),
                );
            div()
                .id(id("row"))
                .role(Role::ListItem)
                .aria_label(format!("{} of {}: {text}", ix + 1, all.len()))
                .w_full()
                .flex()
                .flex_wrap()
                .items_center()
                .gap_x(theme::px_space(tk::Space::S))
                .child(
                    div()
                        .flex_1()
                        .min_w(theme::px_size(tk::Size::NodeMinWidth))
                        .truncate()
                        .text_color(theme::color(tk::ColorRole::Foreground))
                        .child(text),
                )
                .child(buttons)
        });
        Some(
            div()
                .id("assistant-waiting")
                .debug_selector(|| "assistant-waiting".into())
                .role(Role::List)
                .aria_label(head)
                .w_full()
                // A long row of them scrolls: the chat stays in sight.
                .max_h(theme::px_size(tk::Size::ChatWaitingMax))
                .overflow_y_scroll()
                .flex()
                .flex_col()
                .pl(theme::px_space(tk::Space::Xs))
                .type_role(tk::TypeRole::Ui)
                .text_color(theme::color(tk::ColorRole::Muted))
                .child(note(Icon::Clock, head, false).pl(px(0.0)))
                .children(rows),
        )
    }

    fn editing_note(&self, cx: &mut Context<Self>) -> Option<Div> {
        self.composer.editing.is_some().then(|| {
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

    /// The State says whether a turn goes on.
    pub(super) fn running(&self) -> bool {
        self.shown.as_ref().is_some_and(|s| s.state != State::Idle)
    }

    pub(super) fn stop(&mut self, cx: &mut Context<Self>) {
        if let Some(talk) = &self.talk {
            self.composer.stopped = talk.is_running().then(|| talk.chat_id());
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

/// A message in one line.
fn in_a_line(draft: &Draft) -> String {
    match draft.text.is_empty() {
        true => match (draft.pictures.len(), draft.files.len()) {
            (0, n) => super::lines::count(n, "file"),
            (n, 0) => super::lines::count(n, "picture"),
            (n, m) => super::lines::count(n + m, "file"),
        },
        false => draft.text.split_whitespace().collect::<Vec<_>>().join(" "),
    }
}

/// Two messages that wait, as one.
pub(super) fn together(first: Draft, then: Draft) -> Draft {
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
