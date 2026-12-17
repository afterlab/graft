//! The rows editor of HTTP request's fields: one row per form field (name, value typed or wired, kind text /
//! yes-no / list), add and remove rows. The stored text stays the JSON the node reads:
//! `[{"name": "title", "value": "Sunset", "kind": "text"}]`, a wired value as `{0}` (the node's value input 0).

use gpui_kit::component::{
    Selectable as _, Sizable as _,
    button::Button,
    input::{Input, InputState},
    menu::{DropdownMenu as _, PopupMenuItem},
};
use gpui_kit::*;
use graft_tokens as tk;
use serde_json::{Value, json};

use crate::theme::{self, StyledExt};
use crate::widgets::modal;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Text,
    YesNo,
    List,
}

impl Kind {
    const ALL: [Kind; 3] = [Kind::Text, Kind::YesNo, Kind::List];

    fn label(self) -> &'static str {
        match self {
            Kind::Text => "Text",
            Kind::YesNo => "Yes / no",
            Kind::List => "List",
        }
    }

    /// The word the stored rows use.
    pub fn stored(self) -> &'static str {
        match self {
            Kind::Text => "text",
            Kind::YesNo => "yes-no",
            Kind::List => "list",
        }
    }

    fn parse(word: &str) -> Kind {
        match word.to_ascii_lowercase().replace(['_', ' '], "-").as_str() {
            "yes-no" | "yesno" | "bool" | "boolean" => Kind::YesNo,
            "list" => Kind::List,
            _ => Kind::Text,
        }
    }
}

/// One row as the editor holds it (no entities: the part the stored text is made of).
#[derive(Clone, Debug, PartialEq)]
pub struct FieldRow {
    pub name: String,
    pub value: String,
    pub kind: Kind,
}

/// The wired value number a row's value stands for (`{2}` is 2), if it is exactly that.
pub fn wired_number(value: &str) -> Option<u32> {
    value
        .trim()
        .strip_prefix('{')?
        .strip_suffix('}')?
        .parse()
        .ok()
}

/// The rows of a stored fields text (nothing for text that is not a list of rows).
pub fn parse_rows(text: &str) -> Vec<FieldRow> {
    let Ok(Value::Array(items)) = serde_json::from_str::<Value>(text) else {
        return Vec::new();
    };
    items
        .iter()
        .map(|r| FieldRow {
            name: r
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
            value: match r.get("value") {
                Some(Value::String(s)) => s.clone(),
                Some(Value::Null) | None => String::new(),
                Some(other) => other.to_string(),
            },
            kind: Kind::parse(r.get("kind").and_then(Value::as_str).unwrap_or("text")),
        })
        .collect()
}

/// The stored text of rows: rows with neither name nor value are left out; a row with a value and no name is an
/// error naming its place.
pub fn rows_text(rows: &[FieldRow]) -> Result<String, String> {
    let mut out = Vec::new();
    for (i, r) in rows.iter().enumerate() {
        let name = r.name.trim();
        if name.is_empty() {
            if r.value.trim().is_empty() {
                continue;
            }
            return Err(format!("Field {} has a value but no name.", i + 1));
        }
        out.push(json!({"name": name, "value": r.value, "kind": r.kind.stored()}));
    }
    serde_json::to_string(&out).map_err(|e| e.to_string())
}

/// What the editor tells the shell.
pub enum FieldsEvent {
    Save(String),
    Cancel,
}

impl EventEmitter<FieldsEvent> for FieldsEditor {}

struct Line {
    name: Entity<InputState>,
    value: Entity<InputState>,
    kind: Kind,
    wired: bool,
}

pub struct FieldsEditor {
    node: String,
    lines: Vec<Line>,
    said: Option<String>,
    focus: FocusHandle,
}

impl FieldsEditor {
    pub fn new(node: String, text: &str, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let mut this = Self {
            node,
            lines: Vec::new(),
            said: None,
            focus: cx.focus_handle(),
        };
        let rows = parse_rows(text);
        if rows.is_empty() {
            this.add_line(
                FieldRow {
                    name: String::new(),
                    value: String::new(),
                    kind: Kind::Text,
                },
                window,
                cx,
            );
        }
        for r in rows {
            this.add_line(r, window, cx);
        }
        this
    }

    fn add_line(&mut self, row: FieldRow, window: &mut Window, cx: &mut Context<Self>) {
        let wired = wired_number(&row.value).is_some();
        let name = cx.new(|cx| {
            InputState::new(window, cx)
                .placeholder("name")
                .default_value(row.name.clone())
        });
        let value = cx.new(|cx| {
            InputState::new(window, cx)
                .placeholder("value")
                .default_value(row.value.clone())
        });
        self.lines.push(Line {
            name,
            value,
            kind: row.kind,
            wired,
        });
    }

    pub fn focus_first(&self, window: &mut Window, cx: &mut Context<Self>) {
        let target = self
            .lines
            .last()
            .map(|l| l.name.focus_handle(cx))
            .unwrap_or_else(|| self.focus.clone());
        window.focus(&target, cx);
    }

    /// The rows as they stand now.
    fn rows(&self, cx: &App) -> Vec<FieldRow> {
        self.lines
            .iter()
            .map(|l| FieldRow {
                name: l.name.read(cx).value().to_string(),
                value: l.value.read(cx).value().to_string(),
                kind: l.kind,
            })
            .collect()
    }

    fn add(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.add_line(
            FieldRow {
                name: String::new(),
                value: String::new(),
                kind: Kind::Text,
            },
            window,
            cx,
        );
        let last = self.lines.last().map(|l| l.name.focus_handle(cx));
        if let Some(h) = last {
            window.focus(&h, cx);
        }
        cx.notify();
    }

    fn remove(&mut self, i: usize, cx: &mut Context<Self>) {
        if i < self.lines.len() {
            self.lines.remove(i);
            cx.notify();
        }
    }

    fn set_kind(&mut self, i: usize, kind: Kind, cx: &mut Context<Self>) {
        if let Some(l) = self.lines.get_mut(i) {
            l.kind = kind;
            cx.notify();
        }
    }

    /// Wired: the value is the node's next free wired input ({0}, {1} …); typed: the value is empty again.
    fn toggle_wired(&mut self, i: usize, window: &mut Window, cx: &mut Context<Self>) {
        let used: Vec<u32> = self
            .rows(cx)
            .iter()
            .filter_map(|r| wired_number(&r.value))
            .collect();
        let Some(l) = self.lines.get_mut(i) else {
            return;
        };
        l.wired = !l.wired;
        let text = if l.wired {
            format!("{{{}}}", (0..).find(|n| !used.contains(n)).unwrap_or(0))
        } else {
            String::new()
        };
        l.value.update(cx, |s, cx| s.set_value(text, window, cx));
        cx.notify();
    }

    fn save(&mut self, cx: &mut Context<Self>) {
        match rows_text(&self.rows(cx)) {
            Ok(text) => cx.emit(FieldsEvent::Save(text)),
            Err(e) => {
                self.said = Some(e);
                cx.notify();
            }
        }
    }

    pub fn cancel(&mut self, cx: &mut Context<Self>) {
        cx.emit(FieldsEvent::Cancel);
    }
}

impl Focusable for FieldsEditor {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}

impl Render for FieldsEditor {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let view = cx.entity();
        let muted = |text: String| {
            div()
                .type_role(tk::TypeRole::Ui)
                .text_color(theme::color(tk::ColorRole::Muted))
                .child(text)
        };
        let heading = div()
            .type_role(tk::TypeRole::Title)
            .child(format!("Fields of {}", self.node));
        let help = muted("Each row is one form field. Typed: the value is sent as it is. Wired: the value comes from a wire into the node (Value 0, 1 …). List: a, b, c is sent as a JSON list; Yes / no is sent as true or false.".into());
        let n = self.lines.len();
        let rows = self.lines.iter().enumerate().map(|(i, l)| {
            let kind_view = view.clone();
            let kind = l.kind;
            let (wired_view, remove_view) = (view.clone(), view.clone());
            div()
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
                .child(
                    div().w(relative(0.28)).child(
                        Input::new(&l.name)
                            .small()
                            .aria_label(format!("Field {} name", i + 1)),
                    ),
                )
                .child(
                    div().flex_1().min_w_0().child(
                        Input::new(&l.value)
                            .small()
                            .disabled(l.wired)
                            .aria_label(format!("Field {} value", i + 1)),
                    ),
                )
                .child(
                    Button::new(("fields-wired", i))
                        .label("Wired")
                        .accessibility_label(format!("Field {}: value comes from a wire", i + 1))
                        .outline()
                        .small()
                        .selected(l.wired)
                        .on_click(move |_, window, cx| {
                            wired_view.update(cx, |this, cx| this.toggle_wired(i, window, cx))
                        }),
                )
                .child(
                    Button::new(("fields-kind", i))
                        .label(kind.label())
                        .accessibility_label(format!("Field {} kind: {}", i + 1, kind.label()))
                        .dropdown_caret(true)
                        .outline()
                        .small()
                        .dropdown_menu_with_anchor(Anchor::TopRight, move |menu, _, _| {
                            Kind::ALL.iter().fold(menu, |menu, k| {
                                let (view, k) = (kind_view.clone(), *k);
                                menu.item(
                                    PopupMenuItem::new(k.label()).checked(k == kind).on_click(
                                        move |_, _, cx| {
                                            view.update(cx, |this, cx| this.set_kind(i, k, cx))
                                        },
                                    ),
                                )
                            })
                        }),
                )
                .child(
                    Button::new(("fields-remove", i))
                        .label("Remove")
                        .accessibility_label(format!("Remove field {}", i + 1))
                        .outline()
                        .small()
                        .on_click(move |_, _, cx| {
                            remove_view.update(cx, |this, cx| this.remove(i, cx))
                        }),
                )
        });
        let (add_view, save_view, cancel_view) = (view.clone(), view.clone(), view.clone());
        let body = div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::S))
            .child(heading)
            .child(help)
            .children(rows)
            .children(self.said.clone().map(|e| {
                div()
                    .type_role(tk::TypeRole::Ui)
                    .text_color(theme::color(tk::ColorRole::Error))
                    .child(e)
            }))
            .child(
                div()
                    .flex()
                    .justify_between()
                    .pt(theme::px_space(tk::Space::S))
                    .child(
                        Button::new("fields-add")
                            .label(if n == 0 { "Add a field" } else { "Add field" })
                            .accessibility_label("Add field")
                            .outline()
                            .small()
                            .on_click(move |_, window, cx| {
                                add_view.update(cx, |this, cx| this.add(window, cx))
                            }),
                    )
                    .child(
                        div()
                            .flex()
                            .gap(theme::px_space(tk::Space::S))
                            .child(
                                Button::new("fields-cancel")
                                    .label("Cancel")
                                    .outline()
                                    .small()
                                    .on_click(move |_, _, cx| {
                                        cancel_view.update(cx, |this, cx| this.cancel(cx))
                                    }),
                            )
                            .child(Button::new("fields-save").label("Save").small().on_click(
                                move |_, _, cx| save_view.update(cx, |this, cx| this.save(cx)),
                            )),
                    ),
            );
        modal("fields-editor", 3.4, body)
    }
}

#[cfg(test)]
mod tests {
    use super::{FieldRow, Kind, parse_rows, rows_text, wired_number};

    #[test]
    fn the_stored_format_is_the_rows_as_json() {
        let rows = vec![
            FieldRow {
                name: "title".into(),
                value: "Sunset".into(),
                kind: Kind::Text,
            },
            FieldRow {
                name: "tags".into(),
                value: "sunset, sea".into(),
                kind: Kind::List,
            },
            FieldRow {
                name: "isAiGenerated".into(),
                value: "true".into(),
                kind: Kind::YesNo,
            },
            FieldRow {
                name: "caption".into(),
                value: "{0}".into(),
                kind: Kind::Text,
            },
            FieldRow {
                name: "  ".into(),
                value: "".into(),
                kind: Kind::Text,
            },
        ];
        let text = rows_text(&rows).unwrap();
        assert_eq!(
            text,
            r#"[{"name":"title","value":"Sunset","kind":"text"},{"name":"tags","value":"sunset, sea","kind":"list"},{"name":"isAiGenerated","value":"true","kind":"yes-no"},{"name":"caption","value":"{0}","kind":"text"}]"#
        );
        // What the node reads back is the same rows.
        assert_eq!(parse_rows(&text), rows[..4].to_vec());
        assert_eq!(wired_number("{0}"), Some(0));
        assert_eq!(wired_number("x {0}"), None);
    }

    #[test]
    fn a_value_without_a_name_is_refused_and_empty_rows_are_dropped() {
        let bad = vec![FieldRow {
            name: "".into(),
            value: "x".into(),
            kind: Kind::Text,
        }];
        assert!(rows_text(&bad).unwrap_err().contains("Field 1"));
        assert_eq!(
            rows_text(&[FieldRow {
                name: "".into(),
                value: "".into(),
                kind: Kind::Text
            }])
            .unwrap(),
            "[]"
        );
        assert!(parse_rows("not json").is_empty());
        // An older or hand-written row without a kind is text.
        assert_eq!(
            parse_rows(r#"[{"name":"a","value":"b"}]"#)[0].kind,
            Kind::Text
        );
    }

    #[test]
    fn the_node_reads_what_the_editor_writes() {
        let rows = vec![
            FieldRow {
                name: "tags".into(),
                value: "a, b".into(),
                kind: Kind::List,
            },
            FieldRow {
                name: "mature".into(),
                value: "no".into(),
                kind: Kind::YesNo,
            },
        ];
        let text = rows_text(&rows).unwrap();
        let fields = graft_publish::form::fields(&text, &[]).unwrap();
        assert_eq!(fields[0].value.form_text(), r#"["a","b"]"#);
        assert_eq!(fields[1].value.form_text(), "false");
    }
}
