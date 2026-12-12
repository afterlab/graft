//! Drawing app mode: title, the form in its groups, Run and status, the interface outputs, and the
//! viewer with this graph's outputs (beside the form when wide, below it otherwise).

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use leaxer_tokens::{self as tk, breakpoints::Breakpoint};

use super::panel::{AppModeEvent, AppModePanel, RunState};
use crate::actions::ctx;
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt};
use crate::widgets::{message, progress_bar, section_title, text_button};

impl AppModePanel {
    fn header(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let (title, description) = self.graph.as_ref().map_or((String::new(), String::new()), |g| (g.meta.title.clone(), g.meta.description.clone()));
        let title = if title.is_empty() { "Untitled graph".to_owned() } else { title };
        div()
            .flex_none()
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .px(theme::px_space(tk::Space::M))
            .h(theme::px_size(tk::Size::TitleBar))
            .border_b_1()
            .border_color(theme::color(tk::ColorRole::Border))
            .bg(theme::color(tk::ColorRole::Surface))
            .child(icon(Icon::Sliders, tk::Size::Icon, tk::ColorRole::Accent))
            .child(div().type_role(tk::TypeRole::Title).child(title))
            .child(div().flex_1().min_w_0().overflow_hidden().text_ellipsis().whitespace_nowrap().text_color(theme::color(tk::ColorRole::Muted)).child(description))
            .child(text_button("app-start", "Start", false, true).on_click(cx.listener(|_, _, _, cx| cx.emit(AppModeEvent::ShowStart))))
            .child(text_button("app-graph", "Graph", false, true).on_click(cx.listener(|_, _, _, cx| cx.emit(AppModeEvent::ShowGraph))))
    }

    fn form(&mut self, cx: &mut Context<Self>) -> Div {
        let mut form = div().flex().flex_col().gap(theme::px_space(tk::Space::M));
        let mut group: Option<String> = None;
        for ix in 0..self.fields.len() {
            let f = &self.fields[ix];
            if group.as_deref() != Some(f.group.as_str()) {
                group = Some(f.group.clone());
                form = form.child(div().pt(theme::px_space(tk::Space::S)).child(section_title(f.group.clone())));
            }
            let editor = self.render_editor(ix, &self.fields[ix], cx);
            let f = &self.fields[ix];
            form = form.child(
                div()
                    .flex()
                    .flex_col()
                    .gap(theme::px_space(tk::Space::Xs))
                    .child(div().type_role(tk::TypeRole::Ui).text_color(theme::color(tk::ColorRole::Muted)).child(f.label.clone()))
                    .child(editor)
                    .children(f.error.clone().map(|e| div().type_role(tk::TypeRole::UiSmall).text_color(theme::color(tk::ColorRole::Error)).child(e))),
            );
        }
        form
    }

    fn outputs_list(&self) -> Option<Div> {
        let graph = self.graph.as_ref()?;
        if graph.interface.outputs.is_empty() {
            return None;
        }
        let list = graph.interface.outputs.iter().fold(div().flex().flex_wrap().gap(theme::px_space(tk::Space::Xs)), |d, o| {
            d.child(crate::widgets::chip(o.label.clone().unwrap_or_else(|| o.name.to_string()), tk::ColorRole::Muted))
        });
        Some(div().flex().flex_col().gap(theme::px_space(tk::Space::Xs)).child(section_title("Produces")).child(list))
    }

    fn run_bar(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let blocked = self.blocked(cx);
        let running = matches!(self.run, RunState::Starting | RunState::Running { .. });
        let status: Option<(tk::ColorRole, String)> = match &self.run {
            RunState::Idle => None,
            RunState::Starting => Some((tk::ColorRole::Muted, "Starting. If the engine needs approval, answer the dialog.".into())),
            RunState::Running { step, total, activity, .. } => {
                Some((tk::ColorRole::Accent, if *total > 0 { format!("{activity}: step {step} of {total}") } else { format!("Running: {activity}") }))
            }
            RunState::Done { ok, text } => Some((if *ok { tk::ColorRole::Ok } else { tk::ColorRole::Error }, text.clone())),
        };
        let fraction = match &self.run {
            RunState::Running { step, total, .. } if *total > 0 => Some(*step as f32 / *total as f32),
            _ => None,
        };
        let run = div()
            .id("app-run")
            .h(theme::px_size(tk::Size::ControlRoomy))
            .flex_1()
            .flex()
            .items_center()
            .justify_center()
            .gap(theme::px_space(tk::Space::S))
            .rounded(theme::px_radius(tk::Radius::Small))
            .type_role(tk::TypeRole::Title)
            .text_color(theme::color(tk::ColorRole::OnAccent))
            .bg(theme::color(if blocked.is_some() { tk::ColorRole::Field } else { tk::ColorRole::Accent }))
            .child(icon(Icon::Play, tk::Size::Icon, tk::ColorRole::OnAccent))
            .child(if running { "Running" } else { "Run" });
        let run = if blocked.is_none() {
            run.cursor_pointer()
                .hover(|s| s.bg(theme::color(tk::ColorRole::AccentHover)))
                .active(|s| s.bg(theme::color(tk::ColorRole::AccentPressed)))
                .on_click(cx.listener(|this, _, _, cx| this.start_run(cx)))
        } else {
            run.text_color(theme::color(tk::ColorRole::Faint))
        };
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::S))
            .child(
                div()
                    .flex()
                    .gap(theme::px_space(tk::Space::S))
                    .child(run)
                    .when(running, |d| d.child(text_button("app-cancel", "Cancel", false, true).on_click(cx.listener(|this, _, _, cx| this.cancel_run(cx))))),
            )
            .children(blocked.filter(|_| !running).map(|why| div().type_role(tk::TypeRole::UiSmall).text_color(theme::color(tk::ColorRole::Muted)).child(why)))
            .children(fraction.map(|f| progress_bar(f, tk::ColorRole::Accent)))
            .children(status.map(|(ink, text)| div().text_color(theme::color(ink)).child(text)))
            .children(self.problems.iter().map(|p| div().text_color(theme::color(tk::ColorRole::Error)).child(p.clone())))
    }
}

impl Render for AppModePanel {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.ensure_fields(window, cx);
        let wide = tk::breakpoints::classify(theme::logical_width(window)) == Breakpoint::Wide;
        let body: AnyElement = match &self.graph {
            None => message(Icon::Sliders, "Open a graph (Start screen) to run it from a form. App mode builds the form from the graph's declared inputs.", tk::ColorRole::Faint).into_any_element(),
            Some(g) if g.interface.inputs.is_empty() && g.interface.outputs.is_empty() => {
                message(Icon::Sliders, "This graph declares no inputs or outputs, so there is no form. Declare an interface on the graph to use it here.", tk::ColorRole::Faint).into_any_element()
            }
            Some(_) => {
                let form = div()
                    .id("app-form")
                    .flex_none()
                    .when(wide, |d| d.w(theme::px_size(tk::Size::PanelMinWidth) * 1.4).h_full())
                    .when(!wide, |d| d.w_full().max_h(theme::px_size(tk::Size::PanelMinWidth) * 1.6))
                    .overflow_y_scroll()
                    .flex()
                    .flex_col()
                    .gap(theme::px_space(tk::Space::M))
                    .p(theme::px_space(tk::Space::M))
                    .child(self.form(cx))
                    .children(self.outputs_list())
                    .child(self.run_bar(cx));
                let viewer = div().flex_1().min_w_0().min_h_0().border_color(theme::color(tk::ColorRole::Border)).when(wide, |d| d.border_l_1()).when(!wide, |d| d.border_t_1()).child(self.outputs.clone());
                div().size_full().flex().when(!wide, |d| d.flex_col()).child(form).child(viewer).into_any_element()
            }
        };
        div()
            .id("app-mode")
            .key_context(ctx::APP_MODE)
            .track_focus(&self.focus)
            .size_full()
            .flex()
            .flex_col()
            .bg(theme::color(tk::ColorRole::Surface))
            .text_color(theme::color(tk::ColorRole::Foreground))
            .type_role(tk::TypeRole::Ui)
            .child(self.header(cx))
            .child(div().flex_1().min_h_0().child(body))
    }
}
