//! The editors of one form field: text, prompt, slider, number, choice chips, switch, seed, model
//! list and file path. Each reads and writes the field's JSON value through the panel.

use gpui_kit::component::input::{Input, Textarea};
use gpui_kit::component::slider::Slider;
use gpui_kit::component::Sizable;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use leaxer_tokens as tk;
use serde_json::{Value, json};

use super::fields::{Editor, Field, SEED_MODES, value_text};
use super::panel::AppModePanel;
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt};
use crate::widgets::{chip, human_bytes, text_button};

fn switch(id: impl Into<ElementId>, on: bool) -> Stateful<Div> {
    let track = theme::px_size(tk::Size::ToggleTrackWidth);
    div()
        .id(id)
        .w(track)
        .h(theme::px_size(tk::Size::ToggleTrackHeight))
        .flex_none()
        .flex()
        .items_center()
        .px(theme::px_space(tk::Space::Xxs))
        .rounded(theme::px_radius(tk::Radius::Large))
        .cursor_pointer()
        .bg(theme::color(if on { tk::ColorRole::Accent } else { tk::ColorRole::Field }))
        .when(on, |d| d.justify_end())
        .child(div().size(theme::px_size(tk::Size::ToggleKnob)).rounded(theme::px_radius(tk::Radius::XLarge)).bg(theme::color(tk::ColorRole::Foreground)))
}

impl AppModePanel {
    pub(super) fn render_editor(&self, ix: usize, f: &Field, cx: &mut Context<Self>) -> AnyElement {
        match &f.editor {
            Editor::Text(s) => Input::new(s).into_any_element(),
            Editor::Number(s) => div().w(theme::px_size(tk::Size::PanelMinWidth) * 0.6).child(Input::new(s)).into_any_element(),
            Editor::Prompt(s) => Textarea::new(s).into_any_element(),
            Editor::Slider(s) => {
                let shown = match f.value.as_f64() {
                    Some(v) if f.integer => format!("{}", v.round() as i64),
                    Some(v) => format!("{v:.2}"),
                    None => String::new(),
                };
                div()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::S))
                    .child(div().flex_1().child(Slider::new(s)))
                    .child(div().w(theme::px_size(tk::Size::NodeSliderValue)).flex_none().flex().justify_end().type_role(tk::TypeRole::Value).child(shown))
                    .into_any_element()
            }
            Editor::Choice(options) => options
                .iter()
                .enumerate()
                .fold(div().flex().flex_wrap().gap(theme::px_space(tk::Space::Xxs)), |d, (oi, name)| {
                    let (value, active) = (json!(name), f.value.as_str() == Some(name.as_str()));
                    d.child(text_button(("choice", ix * 64 + oi), name.clone(), active, true).on_click(cx.listener(move |this, _, _, cx| this.set_value(ix, value.clone(), cx))))
                })
                .into_any_element(),
            Editor::Toggle => {
                let on = f.value.as_bool().unwrap_or(false);
                switch(("toggle", ix), on).on_click(cx.listener(move |this, _, _, cx| this.set_value(ix, Value::Bool(!on), cx))).into_any_element()
            }
            Editor::Seed(s) => {
                let mode = f.value.get("mode").and_then(Value::as_str).unwrap_or("fixed").to_owned();
                let modes = SEED_MODES.iter().enumerate().fold(div().flex().gap(theme::px_space(tk::Space::Xxs)), |d, (mi, m)| {
                    d.child(text_button(("seed-mode", ix * 8 + mi), *m, mode == *m, true).on_click(cx.listener(move |this, _, _, cx| this.set_seed_mode(ix, m, cx))))
                });
                let dice = text_button(("seed-dice", ix), "New value", false, true).on_click(cx.listener(move |this, _, window, cx| this.roll_seed(ix, window, cx)));
                div()
                    .flex()
                    .flex_col()
                    .gap(theme::px_space(tk::Space::Xs))
                    .child(modes)
                    .child(div().flex().items_center().gap(theme::px_space(tk::Space::S)).child(div().flex_1().child(Input::new(s))).child(dice))
                    .into_any_element()
            }
            Editor::Model { kind } => {
                let current = f.value.get("name").and_then(Value::as_str).unwrap_or("").to_owned();
                let mut list = div().id(("models", ix)).flex().flex_col().max_h(theme::px_size(tk::Size::PanelMinWidth) * 0.7).overflow_y_scroll();
                let files = self.models_for(kind);
                if files.is_empty() {
                    list = list.child(div().p(theme::px_space(tk::Space::S)).text_color(theme::color(tk::ColorRole::Faint)).child(format!("No supported {kind} file found in the model folders.")));
                }
                for (mi, m) in files.into_iter().enumerate() {
                    let active = m.name == current;
                    let entry = m.clone();
                    let arch = m.detected.arch.as_ref().map(|a| crate::models::arch_label(a.as_str()));
                    list = list.child(
                        div()
                            .id(("model-choice", ix * 256 + mi))
                            .flex()
                            .items_center()
                            .gap(theme::px_space(tk::Space::S))
                            .px(theme::px_space(tk::Space::S))
                            .h(theme::px_size(tk::Size::Control))
                            .cursor_pointer()
                            .bg(if active { theme::hsla(tk::selection_wash()) } else { gpui_kit::transparent_black() })
                            .hover(|s| s.bg(theme::hsla(tk::surface(2, tk::State::Normal))))
                            .on_click(cx.listener(move |this, _, _, cx| this.choose_model(ix, &entry, cx)))
                            .child(div().flex_1().min_w_0().overflow_hidden().text_ellipsis().whitespace_nowrap().child(m.name.clone()))
                            .children(arch.map(|a| chip(a, tk::ColorRole::Accent)))
                            .child(div().type_role(tk::TypeRole::Value).text_color(theme::color(tk::ColorRole::Muted)).child(human_bytes(m.size))),
                    );
                }
                div()
                    .rounded(theme::px_radius(tk::Radius::Small))
                    .border_1()
                    .border_color(theme::color(tk::ColorRole::Border))
                    .bg(theme::color(tk::ColorRole::Field))
                    .child(list)
                    .into_any_element()
            }
            Editor::File(s) => div()
                .id(("file", ix))
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
                .p(theme::px_space(tk::Space::Xs))
                .rounded(theme::px_radius(tk::Radius::Small))
                .border_1()
                .border_dashed()
                .border_color(theme::color(tk::ColorRole::BorderHover))
                .drag_over::<ExternalPaths>(|d, _, _, _| d.border_color(theme::color(tk::ColorRole::Accent)))
                .on_drop(cx.listener(move |this, paths: &ExternalPaths, window, cx| {
                    if let Some(p) = paths.paths().first() {
                        this.set_file(ix, p, window, cx);
                    }
                }))
                .child(icon(Icon::Image, tk::Size::Icon, tk::ColorRole::Muted))
                .child(div().flex_1().min_w_0().child(Input::new(s).small()))
                .child(text_button(("file-pick", ix), "Choose...", false, true).on_click(cx.listener(move |this, _, _, cx| this.pick_file(ix, cx))))
                .into_any_element(),
            Editor::Fixed => div()
                .type_role(tk::TypeRole::Value)
                .text_color(theme::color(tk::ColorRole::Faint))
                .child(format!("{} (no editor for {})", value_text(&f.value), f.input.port.ty))
                .into_any_element(),
        }
    }

    fn roll_seed(&mut self, ix: usize, window: &mut Window, cx: &mut Context<Self>) {
        let value = uuid::Uuid::now_v7().as_u128() as u64;
        if let Some(Field { editor: Editor::Seed(state), .. }) = self.fields.get(ix) {
            state.update(cx, |s, cx| s.set_value(value.to_string(), window, cx));
        }
    }
}
