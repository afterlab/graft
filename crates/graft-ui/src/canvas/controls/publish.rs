//! Controls of the publishing nodes: the Variable node's name (a field with the list of saved variables behind a
//! caret, a chip that says whether the name is a secret) and HTTP request's fields (a summary and the button that
//! opens the rows editor).

use gpui_kit::*;
use graft_tokens::{self as tk, ColorRole, Size, Space, TypeRole};

use super::rem::{field, rem_input};
use super::rich::chip;
use super::{RowAct, RowCtx, WidgetState, focused, id};
use crate::canvas::model::Value;
use crate::icons::{Icon, icon_rem};
use crate::theme::{self, StyledExt, rem_size, rem_space};

fn text_of(value: &Value) -> SharedString {
    match value {
        Value::Text(t) => t.clone(),
        other => other.display(None),
    }
}

/// What the saved variables say of a name: Some(secret), or None when nothing is saved under it.
pub fn kind_of(row: &RowCtx, name: &str) -> Option<bool> {
    row.actions.variables.borrow().iter().find(|v| v.name == name).map(|v| v.secret)
}

/// The Variable node's name: a field, a chip (secret, plain, or not saved yet: a click adds it in Preferences) and
/// the caret that lists the saved names.
pub fn variable(row: &RowCtx, window: &mut Window, cx: &mut App) -> AnyElement {
    let Some(state) = row.state.clone() else { return field(false).into_any_element() };
    let is_focused = focused(&state, window, cx);
    let (key, act, open) = (row.key, row.actions.act.clone(), row.actions.open_menu.clone());
    let name = text_of(row.value);
    let text = if let (true, WidgetState::Input(state)) = (is_focused, &state) {
        rem_input(state, TypeRole::Value).into_any_element()
    } else {
        let styled = StyledText::new(name.clone());
        let (layout, name) = (styled.layout().clone(), name.clone());
        let empty = name.is_empty();
        let shown = if empty { div().text_color(theme::color(ColorRole::Faint)).child("Choose a variable or type a name") } else { div().child(styled) };
        div()
            .id(id("variable-name", key))
            .h(rem_size(Size::NodeControl))
            .flex()
            .items_center()
            .px(rem_space(Space::Xs))
            .cursor_text()
            .type_role_rem(TypeRole::Value)
            .child(div().min_w_0().truncate().child(shown))
            .on_click(move |e, window, cx| {
                let at = if empty { 0 } else { super::rich::cursor_at(&layout, &name, e.position()) };
                act(RowAct::EditText(key, at, e.click_count() > 1), window, cx);
            })
            .into_any_element()
    };
    let note = match (name.is_empty(), kind_of(row, &name)) {
        (true, _) => None,
        (false, Some(true)) => Some(chip("secret".into()).into_any_element()),
        (false, Some(false)) => Some(chip("plain".into()).into_any_element()),
        (false, None) => {
            let add = name.to_string();
            Some(
                chip("not saved: add".into())
                    .id(id("variable-add", key))
                    .cursor_pointer()
                    .text_color(theme::color(ColorRole::Warn))
                    .on_click(move |_, window, cx| window.dispatch_action(Box::new(crate::actions::AddVariable { name: add.clone() }), cx))
                    .into_any_element(),
            )
        }
    };
    let caret = div()
        .id(id("variable-list", key))
        .w(rem_size(Size::NodeStepButton))
        .h_full()
        .flex_none()
        .flex()
        .items_center()
        .justify_center()
        .cursor_pointer()
        .hover(|s| s.bg(theme::hsla(tk::surface(3, tk::State::Hover))))
        .child(icon_rem(Icon::CaretDown, Size::IconSmall, ColorRole::Muted))
        .on_click(move |_, window, cx| open(key, window, cx));
    field(is_focused).child(div().flex_1().min_w_0().child(text)).children(note).child(caret).into_any_element()
}

/// "3 fields: title, tags, reviewPolicy".
pub fn fields_summary(text: &str) -> String {
    let names: Vec<String> = match serde_json::from_str::<serde_json::Value>(text) {
        Ok(serde_json::Value::Array(rows)) => rows.iter().filter_map(|r| r.get("name").and_then(|n| n.as_str()).map(str::to_owned)).collect(),
        _ => return "Not a list of fields: edit them".to_owned(),
    };
    match names.len() {
        0 => "No fields".to_owned(),
        1 => format!("1 field: {}", names[0]),
        n => format!("{n} fields: {}", names.join(", ")),
    }
}

/// HTTP request's fields: the summary, and a click opens the rows editor.
pub fn fields(row: &RowCtx) -> AnyElement {
    let (key, act) = (row.key, row.actions.act.clone());
    let summary = fields_summary(&text_of(row.value));
    field(false)
        .id(id("fields", key))
        .px(rem_space(Space::Xs))
        .gap(rem_space(Space::Xs))
        .cursor_pointer()
        .hover(|s| s.border_color(theme::color(ColorRole::BorderHover)))
        .child(icon_rem(Icon::Edit, Size::IconSmall, ColorRole::Muted))
        .child(div().flex_1().min_w_0().truncate().type_role_rem(TypeRole::Value).child(summary))
        .on_click(move |_, window, cx| act(RowAct::EditFields(key), window, cx))
        .into_any_element()
}

#[cfg(test)]
mod tests {
    use super::fields_summary;

    #[test]
    fn the_summary_names_the_rows() {
        assert_eq!(fields_summary("[]"), "No fields");
        assert_eq!(fields_summary(r#"[{"name":"title","value":"x","kind":"text"}]"#), "1 field: title");
        assert_eq!(fields_summary(r#"[{"name":"title"},{"name":"tags","kind":"list"}]"#), "2 fields: title, tags");
        assert!(fields_summary("{").starts_with("Not a list"));
    }
}
