//! gpui-kit's own controls, used as they come (`--widgets kit`): the reference the rem-only set is
//! judged against under canvas zoom.

use gpui_kit::component::input::{Input, NumberInput};
use gpui_kit::component::select::Select;
use gpui_kit::component::slider::Slider;
use gpui_kit::component::switch::Switch;
use gpui_kit::component::Sizable;
use gpui_kit::*;
use leaxer_tokens::{Size, Space, TypeRole};

use super::{RowCtx, WidgetState};
use crate::canvas::model::{Value, WidgetKind, format_step};
use crate::theme::{StyledExt, rem_size, rem_space};

fn id(prefix: &'static str, key: super::Key) -> ElementId {
    ElementId::NamedInteger(prefix.into(), u64::from(key.0) << 16 | u64::from(key.1))
}

pub fn control(row: RowCtx, _window: &mut Window, _cx: &mut App) -> AnyElement {
    let cell = div().flex_1().min_w_0().flex().items_center().gap(rem_space(Space::Xs));
    match (row.kind, row.state.clone()) {
        (WidgetKind::Slider { step, .. }, Some(WidgetState::Slider(state))) => cell
            .child(Slider::new(&state).flex_1())
            .child(
                div()
                    .w(rem_size(Size::NodeSliderValue))
                    .flex_none()
                    .flex()
                    .justify_end()
                    .type_role_rem(TypeRole::Value)
                    .child(SharedString::from(format_step(row.value.as_f64(), *step))),
            )
            .into_any_element(),
        (WidgetKind::Select { .. }, Some(WidgetState::Select(state))) => {
            cell.child(Select::new(&state).id(id("kit-select", row.key)).small()).into_any_element()
        }
        (WidgetKind::Toggle, _) => {
            let on = *row.value == Value::Bool(true);
            let (key, set) = (row.key, row.actions.set.clone());
            cell.justify_end()
                .child(Switch::new(id("kit-switch", key)).checked(on).small().on_click(move |checked, window, cx| {
                    set(key, Value::Bool(*checked), window, cx)
                }))
                .into_any_element()
        }
        (WidgetKind::Number { .. } | WidgetKind::Seed, Some(WidgetState::Input(state))) => {
            cell.child(NumberInput::new(&state).small()).into_any_element()
        }
        (WidgetKind::Text, Some(WidgetState::Input(state))) => cell.child(Input::new(&state).small()).into_any_element(),
        _ => cell.into_any_element(),
    }
}
