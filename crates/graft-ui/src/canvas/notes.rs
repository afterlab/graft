//! Sticky notes: Markdown text boxes on the canvas, saved with the workflow (the layout's `notes`),
//! never run. Each is a small card above the canvas: drag its title band to move it, its corner to
//! resize it, the dot to change its colour, the cross to delete it; double-click the text to edit
//! (Escape or a press outside saves). Every change is one transaction. The text renders headings,
//! bullets, quotes and `**bold**`, `*italic*`, `code` spans.

use std::ops::Range;

use gpui_kit::component::input::{Escape, Textarea, TextareaState};
use gpui_kit::*;
use graft_graph::{EditOp, Note, Transaction};
use graft_tokens::{self as tk, ColorRole, Size, Space, TypeRole};
use graft_types::{NoteId, TokenName};

use super::view::CanvasView;
use crate::theme;

/// What a held pointer does to a note.
#[derive(Clone, Copy, PartialEq)]
enum Drag {
    Move,
    Resize,
}

/// A note under the pointer: its rectangle as saved and as dragged so far (graph units).
pub struct NoteDrag {
    id: NoteId,
    kind: Drag,
    from: Point<Pixels>,
    saved: [f32; 4],
    live: [f32; 4],
}

/// The open text editor of a note.
pub struct NoteEdit {
    id: NoteId,
    input: Entity<TextareaState>,
    /// The text the editor opened with: closing it unchanged saves nothing.
    opened: String,
}

#[derive(Default)]
pub struct Notes {
    pub edit: Option<NoteEdit>,
    pub drag: Option<NoteDrag>,
}

impl Notes {
    /// Where the open editor is, when its text is longer than the note.
    pub fn scrolls(&self, cx: &App) -> Option<Bounds<Pixels>> {
        super::controls::overflowing(self.edit.as_ref()?.input.read(cx))
    }
}

impl CanvasView {
    pub(super) fn notes_of_scope(&self) -> Vec<(NoteId, Note)> {
        let doc = self.editor.doc();
        doc.scope_layout(self.editor.scope())
            .map(|l| {
                l.notes
                    .iter()
                    .map(|(i, n)| (i.clone(), n.clone()))
                    .collect()
            })
            .unwrap_or_default()
    }

    fn note(&self, id: &NoteId) -> Option<Note> {
        self.editor
            .doc()
            .scope_layout(self.editor.scope())?
            .notes
            .get(id)
            .cloned()
    }

    fn update_note(
        &mut self,
        id: &NoteId,
        change: impl FnOnce(&mut Note),
        label: &str,
        cx: &mut Context<Self>,
    ) {
        let Some(mut note) = self.note(id) else {
            return;
        };
        let before = note.clone();
        change(&mut note);
        if note == before {
            return;
        }
        let op = EditOp::UpdateNote {
            scope: self.editor.scope().clone(),
            id: id.clone(),
            note,
        };
        self.transact(
            Transaction {
                ops: vec![op],
                label: Some(label.to_owned()),
                coalesce: None,
            },
            cx,
        );
    }

    /// "Add Note": a note at graph point `at` with its text open for typing.
    pub(super) fn add_note(&mut self, at: Point<f32>, window: &mut Window, cx: &mut Context<Self>) {
        let scope = self.editor.scope().clone();
        let id = self.editor.doc().fresh_note_id(&scope);
        let label_n = self.notes_of_scope().len() % 8 + 1;
        let note = Note {
            rect: [at.x, at.y, tk::canvas::NOTE_WIDTH, tk::canvas::NOTE_HEIGHT],
            text: String::new(),
            color: TokenName::new(format!("label{label_n}")),
            extra: Default::default(),
        };
        let op = EditOp::AddNote {
            scope,
            id: Some(id.clone()),
            note,
        };
        self.transact(
            Transaction {
                ops: vec![op],
                label: Some("Add note".to_owned()),
                coalesce: None,
            },
            cx,
        );
        self.open_note_editor(&id, window, cx);
    }

    pub(super) fn open_note_editor(&mut self, id: &NoteId, window: &mut Window, cx: &mut Context<Self>) {
        self.close_note_editor(false, window, cx);
        let Some(note) = self.note(id) else { return };
        let input = cx.new(|cx| TextareaState::new(window, cx).default_value(note.text.clone()));
        input.update(cx, |s, cx| s.focus(window, cx));
        self.notes.edit = Some(NoteEdit {
            id: id.clone(),
            input,
            opened: note.text,
        });
        cx.notify();
    }

    /// Closes the editor, saving its text as one "Edit note" entry when `save` is set.
    pub(super) fn close_note_editor(&mut self, save: bool, window: &mut Window, cx: &mut Context<Self>) {
        if self.notes.edit.is_none() {
            return;
        }
        window.focus(&self.focus, cx);
        if save {
            self.keep_note(cx);
        }
        self.notes.edit = None;
        cx.notify();
    }

    /// Closes the open note with the text typed so far.
    pub(super) fn keep_note(&mut self, cx: &mut Context<Self>) {
        let Some(edit) = self.notes.edit.take() else {
            return;
        };
        let text = edit.input.read(cx).value().to_string();
        if text != edit.opened {
            self.update_note(&edit.id, |n| n.text = text, "Edit note", cx);
        }
    }

    fn cycle_note_colour(&mut self, id: &NoteId, cx: &mut Context<Self>) {
        self.update_note(
            id,
            |n| {
                let next = super::project::label_index(&n.color).unwrap_or(0) % 8 + 1;
                n.color = TokenName::new(format!("label{next}"));
            },
            "Colour note",
            cx,
        );
    }

    fn delete_note(&mut self, id: &NoteId, window: &mut Window, cx: &mut Context<Self>) {
        if self.notes.edit.as_ref().is_some_and(|e| &e.id == id) {
            self.close_note_editor(false, window, cx);
        }
        let op = EditOp::RemoveNotes {
            scope: self.editor.scope().clone(),
            ids: vec![id.clone()],
        };
        self.transact(
            Transaction {
                ops: vec![op],
                label: Some("Delete note".to_owned()),
                coalesce: None,
            },
            cx,
        );
    }

    fn start_note_drag(
        &mut self,
        id: &NoteId,
        kind: Drag,
        from: Point<Pixels>,
        cx: &mut Context<Self>,
    ) {
        let Some(note) = self.note(id) else { return };
        self.notes.drag = Some(NoteDrag {
            id: id.clone(),
            kind,
            from,
            saved: note.rect,
            live: note.rect,
        });
        cx.notify();
    }

    fn move_note_drag(&mut self, at: Point<Pixels>, cx: &mut Context<Self>) {
        let zoom = self.viewport.zoom;
        let Some(d) = self.notes.drag.as_mut() else {
            return;
        };
        let (dx, dy) = (
            f32::from(at.x - d.from.x) / zoom,
            f32::from(at.y - d.from.y) / zoom,
        );
        let [x, y, w, h] = d.saved;
        d.live = match d.kind {
            Drag::Move => [x + dx, y + dy, w, h],
            Drag::Resize => [
                x,
                y,
                (w + dx).max(tk::canvas::NOTE_MIN_WIDTH),
                (h + dy).max(tk::canvas::NOTE_MIN_HEIGHT),
            ],
        };
        cx.notify();
    }

    fn end_note_drag(&mut self, cx: &mut Context<Self>) {
        let Some(d) = self.notes.drag.take() else {
            return;
        };
        if d.live != d.saved {
            let label = if d.kind == Drag::Move {
                "Move note"
            } else {
                "Resize note"
            };
            self.update_note(&d.id, |n| n.rect = d.live, label, cx);
        }
        cx.notify();
    }

    /// The notes of the scope as canvas children, plus the pointer catcher while one is dragged.
    pub(super) fn notes_elements(&self, cx: &mut Context<Self>) -> Vec<AnyElement> {
        let Some(canvas) = self.shared.bounds.get() else {
            return Vec::new();
        };
        let zoom = self.viewport.zoom;
        let mut out: Vec<AnyElement> = self
            .notes_of_scope()
            .into_iter()
            .map(|(id, note)| self.note_element(id, note, canvas, zoom, cx))
            .collect();
        if self.notes.drag.is_some() {
            out.push(
                div()
                    .id("note-drag")
                    .absolute()
                    .size_full()
                    .occlude()
                    .on_mouse_move(cx.listener(|this, e: &MouseMoveEvent, _, cx| {
                        this.move_note_drag(e.position, cx)
                    }))
                    .on_mouse_up(
                        MouseButton::Left,
                        cx.listener(|this, _: &MouseUpEvent, _, cx| this.end_note_drag(cx)),
                    )
                    .into_any_element(),
            );
        }
        out
    }

    fn note_element(
        &self,
        id: NoteId,
        note: Note,
        canvas: Bounds<Pixels>,
        zoom: f32,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let rect = match &self.notes.drag {
            Some(d) if d.id == id => d.live,
            _ => note.rect,
        };
        let at = self.viewport.to_screen(point(rect[0], rect[1]), canvas) - canvas.origin;
        let label = super::project::label_index(&note.color).unwrap_or(1);
        let ink = tk::color(ColorRole::Label(label));
        let title = theme::hsla(
            tk::color(tk::canvas::NODE_TITLE_ROLE).mix(ink, tk::canvas::NODE_TINT_TITLE),
        );
        let body = theme::hsla(tk::canvas::NODE_FILL.mix(ink, tk::canvas::NOTE_TINT_BODY));
        let band = px(super::geometry::title_band() * zoom);
        let pad = px(tk::space(Space::S) * zoom);
        let font = theme::zoomed_font_px(TypeRole::UiSmall, zoom);
        let grip = px(tk::size(Size::IconSmall) * zoom);
        let editing = self
            .notes
            .edit
            .as_ref()
            .filter(|e| e.id == id)
            .map(|e| e.input.clone());
        let ix = id.to_string();

        let header = div()
            .id(SharedString::from(format!("note-head-{ix}")))
            .flex()
            .items_center()
            .justify_between()
            .h(band)
            .px(pad)
            .bg(title)
            .cursor_move()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener({
                    let id = id.clone();
                    move |this, e: &MouseDownEvent, _, cx| {
                        this.start_note_drag(&id, Drag::Move, e.position, cx);
                        cx.stop_propagation();
                    }
                }),
            )
            .child(
                div()
                    .id(SharedString::from(format!("note-colour-{ix}")))
                    .size(grip)
                    .rounded_full()
                    .bg(theme::hsla(ink))
                    .cursor_pointer()
                    .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                    .on_click(cx.listener({
                        let id = id.clone();
                        move |this, _: &ClickEvent, _, cx| this.cycle_note_colour(&id, cx)
                    })),
            )
            .child(
                div()
                    .id(SharedString::from(format!("note-delete-{ix}")))
                    .cursor_pointer()
                    .text_size(font)
                    .text_color(theme::color(ColorRole::Muted))
                    .child("×")
                    .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                    .on_click(cx.listener({
                        let id = id.clone();
                        move |this, _: &ClickEvent, window, cx| this.delete_note(&id, window, cx)
                    })),
            );

        let content = match editing {
            Some(input) => div()
                .size_full()
                .on_mouse_down_out(
                    cx.listener(|this, _, window, cx| this.close_note_editor(true, window, cx)),
                )
                .capture_action(cx.listener(|this, _: &Escape, window, cx| {
                    this.close_note_editor(true, window, cx);
                    cx.stop_propagation();
                }))
                .child(
                    Textarea::new(&input)
                        .appearance(false)
                        .bordered(false)
                        .size_full()
                        .px(pad)
                        .py(pad)
                        .text_size(font),
                )
                .into_any_element(),
            None => div()
                .id(SharedString::from(format!("note-body-{ix}")))
                .size_full()
                .px(pad)
                .py(pad)
                .text_size(font)
                .text_color(theme::color(ColorRole::Foreground))
                .on_click(cx.listener({
                    let id = id.clone();
                    move |this, e: &ClickEvent, window, cx| {
                        if e.click_count() >= 2 {
                            this.open_note_editor(&id, window, cx);
                        }
                    }
                }))
                .child(markdown(&note.text, font))
                .into_any_element(),
        };

        div()
            .id(SharedString::from(format!("note-{ix}")))
            .absolute()
            .left(at.x)
            .top(at.y)
            .w(px(rect[2] * zoom))
            .h(px(rect[3] * zoom))
            .flex()
            .flex_col()
            .overflow_hidden()
            .occlude()
            .rounded(px(tk::canvas::NODE_RADIUS * zoom))
            .border_1()
            .border_color(super::paint::border_ink())
            .bg(body)
            .child(header)
            .child(div().flex_1().min_h_0().overflow_hidden().child(content))
            .child(
                div()
                    .id(SharedString::from(format!("note-size-{ix}")))
                    .absolute()
                    .right_0()
                    .bottom_0()
                    .size(grip)
                    .cursor_nwse_resize()
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener({
                            let id = id.clone();
                            move |this, e: &MouseDownEvent, _, cx| {
                                this.start_note_drag(&id, Drag::Resize, e.position, cx);
                                cx.stop_propagation();
                            }
                        }),
                    ),
            )
            .into_any_element()
    }
}

/// The note's text as stacked lines: headings, bullets and quotes by their first characters.
pub(crate) fn markdown(text: &str, font: Pixels) -> AnyElement {
    if text.trim().is_empty() {
        return div()
            .text_color(theme::color(ColorRole::Faint))
            .child("Double-click to write a note")
            .into_any_element();
    }
    let strong = FontWeight(f32::from(tk::font(TypeRole::UiSmallStrong).weight));
    let mut lines = div().flex().flex_col().gap(px(0.0));
    let mut code = false;
    for line in text.lines() {
        if line.trim_start().starts_with("```") {
            code = !code;
            continue;
        }
        let (body, bold, size, faint) = if code {
            (line.to_owned(), false, font, true)
        } else if let Some((level, rest)) = heading(line) {
            (
                rest.to_owned(),
                true,
                font * (1.0 + 0.1 * (4 - level) as f32),
                false,
            )
        } else if let Some(rest) = line
            .trim_start()
            .strip_prefix("- ")
            .or_else(|| line.trim_start().strip_prefix("* "))
        {
            (format!("• {rest}"), false, font, false)
        } else if let Some(rest) = line.strip_prefix("> ") {
            (rest.to_owned(), false, font, true)
        } else {
            (line.to_owned(), false, font, false)
        };
        let (plain, spans) = if code {
            (body, Vec::new())
        } else {
            inline(&body, strong)
        };
        let mut row = div().text_size(size).min_h(size);
        if bold {
            row = row.font_weight(strong);
        }
        if faint {
            row = row.text_color(theme::color(ColorRole::Muted));
        }
        lines = lines.child(row.child(StyledText::new(plain).with_highlights(spans)));
    }
    lines.into_any_element()
}

/// `# Title` → (1, "Title"); up to three levels.
fn heading(line: &str) -> Option<(usize, &str)> {
    let level = line.bytes().take_while(|b| *b == b'#').count();
    (1..=3)
        .contains(&level)
        .then(|| line[level..].strip_prefix(' ').map(|rest| (level, rest)))
        .flatten()
}

/// The line without its `**bold**`, `*italic*` and `` `code` `` marks, and the highlights they stand for.
fn inline(src: &str, strong: FontWeight) -> (String, Vec<(Range<usize>, HighlightStyle)>) {
    let mut out = String::with_capacity(src.len());
    let mut spans = Vec::new();
    let mut rest = src;
    while !rest.is_empty() {
        let mark = ["**", "`", "*"].into_iter().find(|m| rest.starts_with(m));
        let closed = mark.and_then(|m| rest[m.len()..].find(m).filter(|&n| n > 0).map(|n| (m, n)));
        match closed {
            Some((m, n)) => {
                let inner = &rest[m.len()..m.len() + n];
                let style = match m {
                    "**" => HighlightStyle {
                        font_weight: Some(strong),
                        ..HighlightStyle::default()
                    },
                    "*" => HighlightStyle {
                        font_style: Some(FontStyle::Italic),
                        ..HighlightStyle::default()
                    },
                    _ => HighlightStyle {
                        color: Some(theme::color(ColorRole::Muted)),
                        ..HighlightStyle::default()
                    },
                };
                spans.push((out.len()..out.len() + inner.len(), style));
                out.push_str(inner);
                rest = &rest[m.len() * 2 + n..];
            }
            None => {
                let ch = rest.chars().next().unwrap_or_default();
                out.push(ch);
                rest = &rest[ch.len_utf8()..];
            }
        }
    }
    (out, spans)
}
