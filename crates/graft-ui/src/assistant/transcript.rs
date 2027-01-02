//! How each row of the transcript looks: the message of the user in a quiet bubble, answers as plain text, work as one
//! muted line. Rows keep their height while text streams and while the pointer passes over them.

use crate::tip::Tooltip;
use gpui_kit::component::Sizable as _;
use gpui_kit::component::bubble::{Bubble, BubbleContent, BubbleVariant};
use gpui_kit::component::clipboard::Clipboard;
use gpui_kit::component::collapsible::Collapsible;
use gpui_kit::component::marker::{Marker, MarkerContent, MarkerIcon, MarkerVariant};
use gpui_kit::component::message::MessageAlignment;
use gpui_kit::component::text::{TextView, TextViewState, TextViewStyle};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_assistant::State;
use graft_assistant::chats::{Draft, End, Entry, Part, Said, SaidState, ToolState, ToolUse, Turn};
use graft_graph::TurnEdits;
use graft_tokens as tk;

use super::panel::AssistantPanel;
use super::rows::{Gap, Key, Kind, Row};
use super::{lines, links, slots};
use crate::bridge::Severity;
use crate::icons::{Icon, icon};
use crate::moving::{Skeleton, sheen};
use crate::snack;
use crate::theme::{self, StyledExt as _};

/// A small button with an icon: under a message, over and in the box.
pub(super) fn press(id: impl Into<ElementId>, glyph: Icon, label: &'static str) -> Stateful<Div> {
    div()
        .id(id)
        .role(Role::Button)
        .aria_label(label)
        .tab_index(1)
        .size(theme::px_size(tk::Size::ChatAction))
        .flex_none()
        .flex()
        .items_center()
        .justify_center()
        .rounded(theme::px_radius(tk::Radius::Medium))
        .border_1()
        .border_color(transparent_black())
        .cursor_pointer()
        .hover(|s| s.bg(theme::color(tk::ColorRole::Field)))
        .focus_visible(|s| s.border_color(theme::color(tk::ColorRole::Accent)))
        .tooltip(move |window, cx| Tooltip::new(label).build(window, cx))
        .child(icon(glyph, tk::Size::ChatIcon, tk::ColorRole::Muted))
}

/// A small button with words.
pub(super) fn words(id: impl Into<ElementId>, label: impl Into<SharedString>) -> Stateful<Div> {
    let label: SharedString = label.into();
    div()
        .id(id)
        .role(Role::Button)
        .aria_label(label.clone())
        .tab_index(1)
        .h(theme::px_size(tk::Size::ChatAction))
        .flex_none()
        .flex()
        .items_center()
        .px(theme::px_space(tk::Space::S))
        .rounded(theme::px_radius(tk::Radius::Medium))
        .border_1()
        .border_color(theme::color(tk::ColorRole::Border))
        .cursor_pointer()
        .hover(|s| s.bg(theme::color(tk::ColorRole::Field)))
        .focus_visible(|s| s.border_color(theme::color(tk::ColorRole::Accent)))
        .type_role(tk::TypeRole::Ui)
        .text_color(theme::color(tk::ColorRole::Foreground))
        .child(label)
}

/// One muted line of work: an icon and words, with a light over them while it goes on.
pub(super) fn line(glyph: Icon, text: impl Into<SharedString>, live: bool) -> Marker {
    let words = MarkerContent::new().py(theme::scaled(tk::chat::LINE_PAD));
    let words = match live {
        true => words.child(sheen(text)),
        false => words.text(text),
    };
    Marker::new()
        .min_h(theme::px_size(tk::Size::ChatLine))
        .items_start()
        .gap(theme::px_space(tk::Space::S))
        .type_role(tk::TypeRole::Ui)
        .text_color(theme::color(tk::ColorRole::Muted))
        // Beside the first line of words.
        .icon(
            MarkerIcon::new()
                .w(theme::px_size(tk::Size::ChatIcon))
                .h(theme::px_size(tk::Size::ChatLine))
                .child(icon(glyph, tk::Size::ChatIcon, tk::ColorRole::Muted)),
        )
        .content(words)
}

/// What stands in the middle of an empty chat; in a low panel it scrolls and nothing is cut off.
pub(super) fn centred(id: &'static str, inside: Div) -> AnyElement {
    div()
        .id(id)
        .size_full()
        .overflow_y_scroll()
        .child(
            div()
                .min_h_full()
                .w_full()
                .flex()
                .flex_col()
                .items_center()
                .justify_center()
                .px(theme::px_space(tk::Space::Xl))
                .py(theme::px_space(tk::Space::L))
                .child(inside),
        )
        .into_any_element()
}

/// A quiet frame in the transcript: what changed, what went wrong.
pub(super) fn card() -> Div {
    div()
        .w_full()
        .flex()
        .flex_wrap()
        .items_center()
        .gap(theme::px_space(tk::Space::S))
        .py(theme::px_space(tk::Space::S))
        .px(theme::px_space(tk::Space::M))
        .rounded(theme::px_radius(tk::Radius::Medium))
        .border_1()
        .border_color(theme::color(tk::ColorRole::Border))
        .type_role(tk::TypeRole::Ui)
}

/// The sentence of a card; its buttons go under it when the panel is narrow.
pub(super) fn card_text(text: impl Into<SharedString>) -> Div {
    div()
        .flex_1()
        .min_w(theme::px_size(tk::Size::NodeMinWidth))
        .text_color(theme::color(tk::ColorRole::Foreground))
        .child(text.into())
}

/// Whether new words fade in. At the slow pace they are there at once: a fade draws the window with every refresh.
fn fades(row: &Row, cx: &App) -> bool {
    row.live && !crate::pace::slow(cx)
}

/// Markdown in the panel's type.
fn reading(
    state: &Entity<TextViewState>,
    live: bool,
    panel: WeakEntity<AssistantPanel>,
) -> TextView {
    let heading = |level: u8, _: Pixels| {
        let at = usize::from(level.saturating_sub(1)).min(tk::chat::HEADINGS.len() - 1);
        theme::scaled(tk::chat::HEADINGS[at])
    };
    let code = StyleRefinement::default()
        .bg(theme::color(tk::ColorRole::SurfaceSunken))
        .border_1()
        .border_color(theme::color(tk::ColorRole::Border))
        .rounded(theme::px_radius(tk::Radius::Medium))
        // The copy button stands in this room, over no code.
        .pt(theme::px_size(tk::Size::ControlRoomy));
    let style = TextViewStyle::default()
        .paragraph_gap(theme::rem_of(tk::chat::PARAGRAPH_GAP))
        .heading_font_size(heading)
        .code_block(code);
    TextView::new(state)
        .style(style)
        .selectable(true)
        .stream_fade(live)
        .code_block_actions(|block, _, _| {
            let code = block.code();
            Clipboard::new("copy-code")
                .small()
                .value(code)
                .tooltip("Copy")
        })
        .on_link_click(move |url, _, _, cx| match url.strip_prefix(links::SCHEME) {
            Some(id) => {
                panel
                    .update(cx, |this, cx| this.show_nodes(&[id.to_owned()], cx))
                    .ok();
            }
            None if url.starts_with("https://") || url.starts_with("http://") => cx.open_url(url),
            None => {}
        })
}

impl AssistantPanel {
    /// Copies `text`; a check stands in the button's place for a moment.
    fn copy(
        &self,
        of: String,
        label: &'static str,
        text: String,
        cx: &mut Context<Self>,
    ) -> Stateful<Div> {
        let copied = self.copied.as_ref() == Some(&of);
        let glyph = if copied { Icon::Check } else { Icon::Copy };
        press(ElementId::Name(format!("copy-{of}").into()), glyph, label).on_click(cx.listener(
            move |this, _, _, cx| {
                cx.write_to_clipboard(ClipboardItem::new_string(text.clone()));
                this.copied = Some(of.clone());
                let of = of.clone();
                cx.spawn(async move |this, cx| {
                    cx.background_executor().timer(tk::chat::COPIED).await;
                    this.update(cx, |this, cx| {
                        if this.copied.as_ref() == Some(&of) {
                            this.copied = None;
                            cx.notify();
                        }
                    })
                    .ok();
                })
                .detach();
                cx.notify();
            },
        ))
    }

    /// Row `ix` of the list, in the reading column.
    pub(super) fn row(
        &mut self,
        ix: usize,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let Some(row) = self.rows.get(ix).cloned() else {
            return div().into_any_element();
        };
        // Between the parts of a message the mark at its left goes on.
        let none = px(0.0);
        let (over, inside) = match row.gap {
            Gap::None => (none, none),
            Gap::Part => (none, theme::px_space(tk::Space::S)),
            Gap::Turn => (theme::px_space(tk::Space::Xl), none),
        };
        let turn = row.key.turn.clone();
        let marked = self.marked(window).is_some_and(|t| *t == turn)
            && !matches!(row.key.kind, Kind::Earlier | Kind::Switched);
        let body = self.row_body(&row, marked, window, cx);
        let body = match row.inside {
            true => under(inside, body).into_any_element(),
            false => body,
        };
        div()
            .id(ElementId::Name(
                format!("{turn}-{:?}-{}", row.key.kind, row.key.part).into(),
            ))
            .w_full()
            .flex()
            .justify_center()
            .pt(over)
            .px(theme::px_space(tk::Space::M))
            .on_hover(cx.listener(move |this, over: &bool, _, cx| this.hover(&turn, *over, cx)))
            .child(
                div()
                    .w_full()
                    .min_w_0()
                    .max_w(theme::px_size(tk::Size::ChatColumn))
                    // The message the arrow keys are on.
                    .border_l_2()
                    .pt(inside)
                    .pl(theme::px_space(tk::Space::S))
                    .pr(theme::px_space(tk::Space::S))
                    .border_color(match marked {
                        true => theme::color(tk::ColorRole::Accent),
                        false => transparent_black(),
                    })
                    .child(body),
            )
            .into_any_element()
    }

    fn row_body(
        &mut self,
        row: &Row,
        marked: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        // The snapshot itself is shared, whatever is drawn of it.
        let Some(now) = self.shown.clone() else {
            return div().into_any_element();
        };
        let turn = match now.chat.entries.get(row.entry) {
            Some(Entry::Turn(t)) => t,
            Some(Entry::Switched { model }) => {
                return separator(format!("Now using {model}")).into_any_element();
            }
            None => return div().into_any_element(),
        };
        let part = turn.parts.get(row.key.part);
        match (row.key.kind, part) {
            (Kind::Earlier, _) => {
                separator("Earlier messages are no longer read by the model").into_any_element()
            }
            (Kind::User, _) => self.message(turn, marked, cx),
            (Kind::Text, Some(Part::Text { text })) => {
                let state = self.text(row, text, turn.end.is_some(), cx);
                div()
                    .w_full()
                    .type_role(tk::TypeRole::Read)
                    .text_color(theme::color(tk::ColorRole::Foreground))
                    .child(reading(&state, fades(row, cx), cx.entity().downgrade()))
                    .into_any_element()
            }
            (Kind::Thinking, Some(Part::Thinking { text })) => self.thinking(row, text, cx),
            (Kind::Tool, Some(Part::Tool(tool))) => self.tool_line(row, tool, cx),
            (Kind::Run, Some(Part::Tool(tool))) => slots::run_card(self, row, tool, window, cx),
            (Kind::Steps, _) => {
                let text = lines::worked(&turn.parts[row.key.part..row.until]);
                self.fold_line(row, Icon::Bolt, text, cx).into_any_element()
            }
            (Kind::Status, _) => self.status(&now.state),
            (Kind::Message, Some(Part::Said(said))) => self.said(turn, said, cx),
            (Kind::Question, _) => slots::question(self, window, cx),
            (Kind::Answered, _) => {
                let said = self
                    .cards
                    .answered
                    .get(&(row.key.turn.clone(), row.key.part));
                let said = said.cloned().unwrap_or_default();
                line(Icon::Check, said, false).into_any_element()
            }
            (Kind::Changes, _) => self.changes(turn, cx),
            (Kind::End, _) => self.ended(turn, cx),
            (Kind::Actions, _) => self.actions(turn, marked, cx),
            _ => div().into_any_element(),
        }
    }

    /// The user's message: pictures over a bubble on the right, Copy and Edit under it.
    fn message(&self, turn: &Turn, marked: bool, cx: &mut Context<Self>) -> AnyElement {
        let draft = &turn.draft;
        let lit = marked || self.hovers(&turn.id);
        let id = turn.id.clone();
        self.bubble(draft, &turn.id, tk::ColorRole::Foreground, cx)
            .child(bar(lit).when(lit, |b| {
                b.child(self.copy(turn.id.clone(), "Copy", draft.text.clone(), cx))
                    .when(!self.running(), |b| {
                        b.child(
                            press(("edit-message", hash(&id)), Icon::Edit, "Edit").on_click(
                                cx.listener(move |this, _, window, cx| {
                                    this.edit_message(&id, window, cx)
                                }),
                            ),
                        )
                    })
            }))
            .into_any_element()
    }

    /// The pictures of a message over its words, at the right.
    fn bubble(&self, draft: &Draft, of: &str, ink: tk::ColorRole, cx: &mut Context<Self>) -> Div {
        let pieces = super::attach::pieces(draft);
        let text = (!draft.text.is_empty()).then(|| {
            Bubble::new()
                .alignment(MessageAlignment::End)
                .with_variant(BubbleVariant::Muted)
                .max_w(relative(tk::chat::BUBBLE_SHARE))
                .content(
                    BubbleContent::new()
                        .type_role(tk::TypeRole::Read)
                        .bg(theme::color(tk::ColorRole::Field))
                        .text_color(theme::color(ink))
                        .rounded(theme::px_radius(tk::Radius::Large))
                        .px(theme::px_space(tk::Space::M))
                        .py(theme::px_space(tk::Space::S))
                        .child(draft.text.clone()),
                )
        });
        div()
            .w_full()
            .flex()
            .flex_col()
            .items_end()
            .gap(theme::px_space(tk::Space::Xxs))
            .when(!pieces.is_empty(), |m| {
                let tiles = self.shown_pieces(pieces, of, cx).justify_end();
                m.child(tiles.pb(theme::px_space(tk::Space::Xs)))
            })
            .children(text)
    }

    /// What the user said while the answer went on, and whether it is read. Until somebody took it, it can be taken back.
    fn said(&self, turn: &Turn, said: &Said, cx: &mut Context<Self>) -> AnyElement {
        let read = said.is_read();
        let asked = self.asking_request().is_some();
        let (glyph, state) = match said.state {
            SaidState::Read if said.stopped => (
                Icon::Check,
                format!("{} stopped to read this and went on", turn.model),
            ),
            SaidState::Read => (Icon::Check, "Read".to_owned()),
            _ if asked => (Icon::Clock, "Waits for your answer".to_owned()),
            _ => (Icon::Clock, "Waiting to be read".to_owned()),
        };
        let ink = match read {
            true => tk::ColorRole::Foreground,
            false => tk::ColorRole::Muted,
        };
        let waits = said.state == SaidState::Waiting && turn.end.is_none();
        let name = |what: &str| ElementId::Name(format!("said-{what}-{}", said.id).into());
        let (edit, keep, remove) = (said.id.clone(), said.id.clone(), said.id.clone());
        self.bubble(&said.draft, &said.id, ink, cx)
            .id(name("message"))
            .role(Role::Group)
            .aria_label(format!("Your message. {state}"))
            .child(
                div()
                    .max_w_full()
                    .min_h(theme::px_size(tk::Size::ChatAction))
                    .flex()
                    .flex_wrap()
                    .justify_end()
                    .items_center()
                    .gap(theme::px_space(tk::Space::Xs))
                    .type_role(tk::TypeRole::UiSmall)
                    .text_color(theme::color(tk::ColorRole::Muted))
                    .child(icon(glyph, tk::Size::IconSmall, tk::ColorRole::Muted))
                    .child(div().min_w_0().child(state))
                    .when(waits, |b| {
                        // Together beside the words, or together under them.
                        b.child(
                            div()
                                .flex_none()
                                .flex()
                                .child(press(name("edit"), Icon::Edit, "Edit").on_click(
                                    cx.listener(move |this, _, window, cx| {
                                        this.take_back(&edit, window, cx)
                                    }),
                                ))
                                .child(
                                    press(name("keep"), Icon::ToNewest, "Send after this answer")
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.keep_said(&keep, cx)
                                        })),
                                )
                                .child(press(name("remove"), Icon::Close, "Remove").on_click(
                                    cx.listener(move |this, _, window, cx| {
                                        this.drop_message(&remove, window, cx)
                                    }),
                                )),
                        )
                    }),
            )
            .into_any_element()
    }

    /// Copy and Try again under an answer: always there under the last one.
    fn actions(&self, turn: &Turn, marked: bool, cx: &mut Context<Self>) -> AnyElement {
        let last = self.shown.as_ref().and_then(|s| s.chat.turns().next_back());
        let latest = last.is_some_and(|t| t.id == turn.id);
        let lit = marked || self.hovers(&turn.id) || latest;
        let failed = matches!(turn.end, Some(End::Failed(_)));
        let answer = answer(turn);
        let (id, draft) = (turn.id.clone(), turn.draft.clone());
        bar(lit)
            .when(lit && !answer.is_empty(), |b| {
                b.child(self.copy(format!("{id}-answer"), "Copy", answer, cx))
            })
            // A card under a failed answer has the button already.
            .when(lit && !self.running() && !(failed && latest), |b| {
                b.child(
                    press(("again", hash(&id)), Icon::Repeat, "Try again").on_click(cx.listener(
                        move |this, _, window, cx| {
                            this.ask_again(id.clone(), draft.clone(), window, cx)
                        },
                    )),
                )
            })
            .into_any_element()
    }

    /// A line that opens: an icon, words, and a caret.
    fn fold_line(
        &self,
        row: &Row,
        glyph: Icon,
        text: impl Into<SharedString>,
        cx: &mut Context<Self>,
    ) -> Stateful<Div> {
        let key = row.key.clone();
        let open = self.open.contains(&key);
        let lit = open || self.hovers(&key.turn);
        let text = text.into();
        div()
            .id("fold")
            .role(Role::Button)
            .aria_label(text.clone())
            .aria_expanded(open)
            .w_full()
            .flex()
            .gap(theme::px_space(tk::Space::Xs))
            .tab_index(1)
            .rounded(theme::px_radius(tk::Radius::Small))
            .focus_visible(|s| s.bg(theme::color(tk::ColorRole::Field)))
            .cursor_pointer()
            .child(line(glyph, text, row.live).w_auto().min_w_0())
            .child(
                div()
                    .h(theme::px_size(tk::Size::ChatLine))
                    .flex_none()
                    .flex()
                    .items_center()
                    .when(!lit, |c| c.invisible())
                    .child(icon(
                        if open {
                            Icon::CaretDown
                        } else {
                            Icon::CaretRight
                        },
                        tk::Size::IconSmall,
                        tk::ColorRole::Muted,
                    )),
            )
            .on_key_down(cx.listener({
                let key = key.clone();
                move |this, e: &KeyDownEvent, _, cx| {
                    use crate::rows::Turn;
                    if let Some(Turn::Open | Turn::Close) =
                        crate::rows::turn(&e.keystroke.key, Some(open))
                    {
                        this.unfold(&key, cx);
                        cx.stop_propagation();
                    }
                }
            }))
            .on_click(cx.listener(move |this, _, _, cx| this.unfold(&key, cx)))
    }

    fn thinking(&mut self, row: &Row, text: &str, cx: &mut Context<Self>) -> AnyElement {
        let said = match (row.live, self.thought_for(&row.key)) {
            (true, _) => "Thinking".to_owned(),
            (false, Some(s)) => format!("Thought for {}", lines::seconds(s)),
            // A chat of an earlier session.
            (false, None) => "Thought about it".to_owned(),
        };
        let head = self.fold_line(row, Icon::Clock, said, cx);
        let open = self.open.contains(&row.key);
        let text = open.then(|| self.text(row, text, false, cx));
        Collapsible::new()
            .open(open)
            .motion_id("thoughts")
            .w_full()
            .child(head)
            .content(behind(div().w_full().children(text.map(|t| {
                reading(&t, fades(row, cx), cx.entity().downgrade())
                    .type_role(tk::TypeRole::Ui)
                    .text_color(theme::color(tk::ColorRole::Muted))
            }))))
            .into_any_element()
    }

    /// The line of a tool, and behind it what was sent and what came back.
    pub(super) fn tool_line(
        &self,
        row: &Row,
        tool: &ToolUse,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let names = self.names(cx);
        let again = tool.state == ToolState::Failed && self.goes_on(row);
        let glyph = match tool.state {
            ToolState::Failed if !lines::declined(tool) => Icon::Warning,
            _ => lines::icon(&tool.name),
        };
        let said = lines::line(tool, &names, again);
        let open = self.open.contains(&row.key);
        let mut whole = Collapsible::new()
            .open(open)
            .motion_id("details")
            .w_full()
            .child(self.fold_line(row, glyph, said, cx));
        if open {
            whole = whole.content(self.details(tool, &lines::sent(tool, &names), &row.key, cx));
        }
        let looks = matches!(tool.name.as_str(), "view_workflow" | "view_result");
        if !looks || tool.pictures.is_empty() {
            return whole.into_any_element();
        }
        // What it saw of the workflow or of results, as it saw it.
        let of = format!("{}-{}", row.key.turn, row.key.part);
        let pieces = super::attach::pieces_of(&tool.pictures);
        div()
            .w_full()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xs))
            .child(whole)
            .child(self.shown_pieces(pieces, &of, cx))
            .into_any_element()
    }

    fn status(&self, state: &State) -> AnyElement {
        let model = match &self.model {
            Some(Ok(model)) => model.title.as_str(),
            _ => "the model",
        };
        let percent = |done: u32, of: u32| match of {
            0 => String::new(),
            of => format!(" {}%", (u64::from(done) * 100 / u64::from(of)).min(100)),
        };
        let long = self.since.elapsed() >= tk::chat::READING_SHOWN_AFTER;
        let (glyph, text, live) = match state {
            State::Queued => (
                Icon::Clock,
                "Waiting for another chat to finish".to_owned(),
                false,
            ),
            State::WaitingForRun => (
                Icon::Clock,
                "Waiting for the run to finish".to_owned(),
                false,
            ),
            State::Loading { done, of } => (
                Icon::Models,
                format!("Loading {model}{}", percent(*done, *of)),
                true,
            ),
            State::Reading { done, of } if long => (
                Icon::Clock,
                format!("Reading the workflow{}", percent(*done, *of)),
                true,
            ),
            State::Stopping => (Icon::Clock, "Stopping".to_owned(), false),
            _ => (Icon::Clock, "Thinking".to_owned(), true),
        };
        line(glyph, text, live).into_any_element()
    }

    /// "Changed the workflow: 3 nodes added, steps 20 to 28", with Show and Undo.
    fn changes(&self, turn: &Turn, cx: &mut Context<Self>) -> AnyElement {
        let tools = || {
            turn.parts.iter().filter_map(|p| match p {
                Part::Tool(t) => Some(t),
                _ => None,
            })
        };
        let names = self.names(cx);
        let what = self.changed.get(&turn.id).cloned();
        let what = what.unwrap_or_else(|| lines::changed_by(tools(), &names));
        let text = lines::did(turn.changes, &what, tools());
        let nodes = lines::nodes_of(tools());
        let there = nodes.iter().any(|id| names.node(id).is_some());
        let id = turn.id.clone();
        let edits = self
            .talk
            .as_ref()
            .map_or(TurnEdits::None, |t| t.edits(&turn.id));
        let (label, redo) = match edits {
            TurnEdits::Newest => (Some("Undo"), false),
            TurnEdits::Undone => (Some("Redo"), true),
            TurnEdits::Older | TurnEdits::None => (None, false),
        };
        let button = |label| {
            let button = words(("undo-turn", hash(&id)), label);
            let button = button.debug_selector(|| "undo-turn".into());
            button.on_click(cx.listener(move |this, _, _, cx| {
                let Some(talk) = &this.talk else { return };
                let stays = match redo {
                    true => talk.redo(&id),
                    false => talk.undo(&id),
                };
                if let Some(stays) = stays {
                    snack::show(Severity::Info, stays, Vec::new(), cx);
                }
                cx.notify();
            }))
        };
        let undo = label.map(button).or_else(|| {
            (edits == TurnEdits::Older).then(|| {
                let grey = tk::ColorRole::Faint;
                words(("undo-older", hash(&turn.id)), "Undo")
                    .text_color(theme::color(grey))
                    .cursor_default()
                    .aria_description(OLDER)
                    .tooltip(|window, cx| Tooltip::new(OLDER).build(window, cx))
            })
        });
        // After Undo it stays in its place, so that Redo is where Undo was.
        let show = (there || redo && !nodes.is_empty()).then(|| {
            let show = words(("show-turn", hash(&turn.id)), "Show");
            let show = show.debug_selector(|| "show-turn".into());
            match there && !redo {
                true => {
                    show.on_click(cx.listener(move |this, _, _, cx| this.show_nodes(&nodes, cx)))
                }
                false => show
                    .text_color(theme::color(tk::ColorRole::Faint))
                    .cursor_default(),
            }
        });
        card()
            .child(icon(
                Icon::Workflow,
                tk::Size::ChatIcon,
                tk::ColorRole::Muted,
            ))
            .child(card_text(text))
            .child(
                // Together beside the sentence, or together under it.
                div()
                    .flex_none()
                    .ml_auto()
                    .flex()
                    .gap(theme::px_space(tk::Space::Xs))
                    .children(show)
                    .children(undo),
            )
            .into_any_element()
    }

    /// How a turn ended when it was not with an answer, and what the user can do.
    fn ended(&self, turn: &Turn, cx: &mut Context<Self>) -> AnyElement {
        let last = self.rows.last().is_some_and(|r| r.key.turn == turn.id) && !self.running();
        let text = match &turn.end {
            Some(End::Failed(failure)) if last => return slots::trouble(self, failure, cx),
            Some(End::Failed(failure)) => failure.message.clone(),
            Some(End::Limit) => "This is taking long. Go on?".into(),
            Some(End::Repeated { message }) => message.clone(),
            Some(End::Answered) => "There was no answer".into(),
            _ => "Stopped".into(),
        };
        div()
            .w_full()
            .min_h(theme::px_size(tk::Size::ChatLine))
            .flex()
            .flex_wrap()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .type_role(tk::TypeRole::Ui)
            .text_color(theme::color(tk::ColorRole::Muted))
            .child(div().min_w_0().child(text))
            .when(last && turn.end != Some(End::Answered), |e| {
                e.child(
                    words("assistant-continue", "Continue")
                        .on_click(cx.listener(|this, _, window, cx| this.go_on(window, cx))),
                )
            })
            .into_any_element()
    }
}

const OLDER: &str = "You changed the workflow after this. Use Undo (Ctrl+Z)";

/// A chat that is being read: a message and the lines of an answer, as grey shapes.
pub(super) fn skeleton() -> Div {
    let bone = |share: f32| {
        Skeleton::new()
            .w(relative(share))
            .h(theme::px_size(tk::Size::IconSmall))
            .rounded(theme::px_radius(tk::Radius::Small))
    };
    let [bubble, lines @ ..] = tk::chat::SKELETON;
    div()
        .w_full()
        .flex()
        .flex_col()
        .gap(theme::px_space(tk::Space::M))
        .p(theme::px_space(tk::Space::L))
        .child(
            div()
                .w_full()
                .flex()
                .justify_end()
                .pb(theme::px_space(tk::Space::S))
                .child(
                    bone(bubble)
                        .h(theme::px_size(tk::Size::ControlRoomy))
                        .rounded(theme::px_radius(tk::Radius::Large)),
                ),
        )
        .children(lines.map(bone))
}

/// The text of an answer, without the work between.
fn answer(turn: &Turn) -> String {
    let texts = turn.parts.iter().filter_map(|p| match p {
        Part::Text { text } if !text.trim().is_empty() => Some(text.trim()),
        _ => None,
    });
    texts.collect::<Vec<_>>().join("\n\n")
}

/// The row of buttons under a message: it has its height also when they do not show.
/// The icons stand at the edge of the text, so the buttons around them reach over it.
fn bar(lit: bool) -> Div {
    div()
        .mx(-theme::scaled(tk::chat::ICON_INSET))
        .h(theme::px_size(tk::Size::ChatAction))
        .flex()
        .items_center()
        .gap(theme::px_space(tk::Space::Xxs))
        .when(!lit, |b| b.invisible())
}

/// A number for the id of a button, from the turn it belongs to.
fn hash(of: &str) -> u64 {
    use std::hash::{Hash as _, Hasher as _};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    of.hash(&mut h);
    h.finish()
}

fn separator(text: impl Into<SharedString>) -> Marker {
    Marker::new()
        .with_variant(MarkerVariant::Separator)
        .type_role(tk::TypeRole::UiSmall)
        .text_color(theme::color(tk::ColorRole::Muted))
        .content(MarkerContent::new().text(text).flex_shrink_1().min_w_0())
}

/// A row under the words of the line around it, with a line down from that line's icon. `gap`: the space over the row,
/// which the line crosses.
fn under(gap: Pixels, row: impl IntoElement) -> Div {
    let icon = theme::px_size(tk::Size::ChatIcon);
    div()
        .relative()
        .w_full()
        .pl(icon + theme::px_space(tk::Space::S))
        .child(
            div()
                .absolute()
                .top(-gap)
                .bottom_0()
                .left(icon / 2.0)
                .border_l_1()
                .border_color(theme::color(tk::ColorRole::Border)),
        )
        .child(row)
}

/// What a line opens: under its words, with a line at the left.
fn behind(inside: impl IntoElement) -> Div {
    let inside = div()
        .w_full()
        .py(theme::px_space(tk::Space::Xs))
        .child(inside);
    under(Pixels::ZERO, inside)
}

impl AssistantPanel {
    /// Behind the line of a tool.
    fn details(
        &self,
        tool: &ToolUse,
        sent: &[(String, String)],
        key: &Key,
        cx: &mut Context<Self>,
    ) -> Div {
        let pair = |label: &str, text: &str| {
            div()
                .w_full()
                .flex()
                .flex_wrap()
                .items_start()
                .gap_x(theme::px_space(tk::Space::S))
                .child(
                    div()
                        .w(theme::px_size(tk::Size::ChatDetailLabel))
                        .flex_none()
                        .text_color(theme::color(tk::ColorRole::Muted))
                        .child(label.to_owned()),
                )
                .child(super::cards::beside(text.to_owned()))
        };
        let mut answer: Vec<&str> = tool.result.trim().lines().collect();
        let cut = answer.len() > tk::chat::RESULT_LINES;
        answer.truncate(tk::chat::RESULT_LINES);
        let mut answer = answer.join("\n");
        if cut {
            answer.push_str("\n…");
        }
        let mut raw = serde_json::json!({
            "tool": tool.name, "arguments": tool.arguments, "result": tool.result,
        });
        let own = !tool.title.is_empty();
        if own {
            raw["title"] = tool.title.as_str().into();
        }
        let label = match own && tool.state == ToolState::Failed {
            true => "Error",
            false => "Answer",
        };
        let raw = serde_json::to_string_pretty(&raw).unwrap_or_default();
        let rows = div()
            .w_full()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xs))
            .type_role(tk::TypeRole::Ui)
            .text_color(theme::color(tk::ColorRole::Foreground))
            .children(sent.iter().map(|(label, text)| pair(label, text)))
            .when(!answer.is_empty(), |d| d.child(pair(label, &answer)))
            .child(
                div().flex().child(
                    self.copy(
                        format!("{}-{}", key.turn, key.part),
                        "Copy details",
                        raw,
                        cx,
                    )
                    .w_auto()
                    .pr(theme::px_space(tk::Space::Xs))
                    .gap(theme::px_space(tk::Space::Xs))
                    .text_color(theme::color(tk::ColorRole::Muted))
                    .child("Copy details"),
                ),
            );
        behind(rows)
    }
}
