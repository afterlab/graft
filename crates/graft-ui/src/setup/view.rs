//! The setup screen's view: the steps with sizes and live progress, the disk check, a failure with
//! what to do, and the buttons (start, retry, continue in the background, later).

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_core::{PlanStep, StepKey, StepState};
use graft_tokens as tk;

use super::{SetupScreen, Stage, StepView};
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt};
use crate::widgets::{chip, modal, progress_bar, text_button};

/// Bytes as the plan shows them (decimal units, like download sites).
pub(crate) fn size(bytes: u64) -> String {
    let b = bytes as f64;
    if b >= 1e9 {
        format!("{:.2} GB", b / 1e9)
    } else if b >= 1e6 {
        format!("{:.0} MB", b / 1e6)
    } else if b >= 1e3 {
        format!("{:.0} kB", b / 1e3)
    } else {
        format!("{bytes} B")
    }
}

fn muted(text: impl Into<SharedString>) -> Div {
    div().type_role(tk::TypeRole::UiSmall).text_color(theme::color(tk::ColorRole::Muted)).child(text.into())
}

impl SetupScreen {
    fn step_row(&self, step: &PlanStep) -> Div {
        let view = self.step_view(step.key);
        let (glyph, ink) = match view.state {
            StepState::Done => (Icon::Check, tk::ColorRole::Ok),
            StepState::Running => (Icon::Bolt, tk::ColorRole::Accent),
            StepState::Skipped => (Icon::Check, tk::ColorRole::Faint),
            StepState::Failed => (Icon::ErrorCircle, tk::ColorRole::Error),
            StepState::Waiting => (Icon::Clock, tk::ColorRole::Faint),
        };
        let size_text = match view.state {
            StepState::Skipped => "already here".to_string(),
            _ if step.key == StepKey::Install => String::new(),
            _ if view.total == 0 && step.bytes == 0 => String::new(),
            _ => {
                let total = if view.total > 0 { view.total } else { step.bytes };
                if view.exact && step.exact { size(total) } else { format!("about {}", size(total)) }
            }
        };
        let mut row = div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xxs))
            .py(theme::px_space(tk::Space::Xs))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::S))
                    .child(icon(glyph, tk::Size::IconSmall, ink))
                    .child(div().flex_1().min_w_0().type_role(tk::TypeRole::UiSmallStrong).child(step.title.clone()))
                    .child(div().type_role(tk::TypeRole::Value).text_color(theme::color(tk::ColorRole::Muted)).child(size_text)),
            )
            .child(div().pl(theme::px_size(tk::Size::IconSmall) + theme::px_space(tk::Space::S)).child(muted(step.detail.clone())));
        if matches!(view.state, StepState::Running | StepState::Failed) || (view.state == StepState::Done && self.stage == Stage::Running) {
            row = row.child(self.progress_line(&view));
        }
        row
    }

    fn progress_line(&self, view: &StepView) -> Div {
        let fraction = if view.total > 0 { view.done as f32 / view.total as f32 } else if view.state == StepState::Done { 1.0 } else { 0.0 };
        let bytes = if view.total > 0 { format!("{} of {}", size(view.done.min(view.total)), size(view.total)) } else { String::new() };
        let text = match (&view.current, bytes.is_empty()) {
            (Some(c), false) => format!("{bytes} - {c}"),
            (Some(c), true) => c.clone(),
            (None, _) => bytes,
        };
        let ink = if view.state == StepState::Failed { tk::ColorRole::Error } else { tk::ColorRole::Accent };
        div()
            .pl(theme::px_size(tk::Size::IconSmall) + theme::px_space(tk::Space::S))
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xxs))
            .child(progress_bar(fraction, ink))
            .child(div().type_role(tk::TypeRole::UiSmall).text_color(theme::color(tk::ColorRole::Muted)).overflow_hidden().text_ellipsis().whitespace_nowrap().child(text))
    }

    fn disk_line(&self) -> Option<Div> {
        let plan = self.plan.as_ref()?;
        if plan.is_ready() {
            return None;
        }
        let ok = plan.disk_ok();
        let text = match plan.disk_free {
            Some(free) => format!("Needs about {} free on {} - {} free", size(plan.disk_needed), plan.disk_path.display(), size(free)),
            None => format!("Needs about {} free on {} (free space unknown)", size(plan.disk_needed), plan.disk_path.display()),
        };
        Some(
            div()
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
                .child(icon(if ok { Icon::Check } else { Icon::Warning }, tk::Size::IconSmall, if ok { tk::ColorRole::Ok } else { tk::ColorRole::Error }))
                .child(div().flex_1().min_w_0().type_role(tk::TypeRole::UiSmall).text_color(theme::color(if ok { tk::ColorRole::Muted } else { tk::ColorRole::Error })).child(text)),
        )
    }

    fn failure_panel(&self) -> Option<Div> {
        let Stage::Failed(f) = &self.stage else { return None };
        let lines: Vec<&str> = f.detail.lines().map(str::trim_end).filter(|l| !l.trim().is_empty()).collect();
        let detail = lines[lines.len().saturating_sub(5)..].join("\n");
        Some(
            div()
                .flex()
                .flex_col()
                .gap(theme::px_space(tk::Space::Xs))
                .p(theme::px_space(tk::Space::S))
                .rounded(theme::px_radius(tk::Radius::Medium))
                .border_1()
                .border_color(theme::color(tk::ColorRole::Error))
                .bg(theme::color(tk::ColorRole::SurfaceSunken))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(theme::px_space(tk::Space::S))
                        .child(icon(Icon::ErrorCircle, tk::Size::IconSmall, tk::ColorRole::Error))
                        .child(div().type_role(tk::TypeRole::UiSmallStrong).text_color(theme::color(tk::ColorRole::Error)).child(f.title.clone())),
                )
                .child(div().type_role(tk::TypeRole::Ui).child(f.hint.clone()))
                .when(!detail.is_empty(), |d| d.child(div().type_role(tk::TypeRole::Value).text_color(theme::color(tk::ColorRole::Faint)).overflow_hidden().child(detail))),
        )
    }

    fn header(&self) -> Div {
        let (label, ink) = match &self.stage {
            Stage::Planning => ("Measuring downloads".to_string(), tk::ColorRole::Muted),
            Stage::Ready => ("Not set up yet".to_string(), tk::ColorRole::Warn),
            Stage::Running => (format!("Setting up - {:.0}%", self.fraction() * 100.0), tk::ColorRole::Accent),
            Stage::Done => ("Ready".to_string(), tk::ColorRole::Ok),
            Stage::Failed(_) => ("Stopped".to_string(), tk::ColorRole::Error),
        };
        div()
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .child(icon(Icon::Brand, tk::Size::IconLarge, tk::ColorRole::Accent))
            .child(div().type_role(tk::TypeRole::Title).child("Set up Python for Graft"))
            .child(div().flex_1())
            .child(chip(label, ink))
    }

    fn intro(&self) -> Div {
        let mut text = String::from(
            "Graft's model nodes (SDXL, FLUX, ControlNet, detection) run in a private Python environment that Graft downloads and manages itself. A Python installed on this computer is never used or changed. Graphs of built-in nodes keep working while this runs.",
        );
        if !self.requests.is_empty() {
            text.insert_str(0, "The graph you ran needs this environment. ");
        }
        div().type_role(tk::TypeRole::Ui).text_color(theme::color(tk::ColorRole::Muted)).child(text)
    }

    fn footer(&mut self, cx: &mut Context<Self>) -> Div {
        let total = self.plan.as_ref().map_or(0, |p| p.download_bytes);
        let (secondary, primary): (Option<&str>, Option<(String, bool)>) = match &self.stage {
            Stage::Planning => (Some("Later"), Some(("Measuring...".into(), false))),
            Stage::Ready => (Some("Later"), Some((format!("Download and set up ({})", size(total)), true))),
            Stage::Running => (None, Some(("Continue in background".into(), true))),
            Stage::Failed(_) => (Some("Later"), Some(("Retry".into(), true))),
            Stage::Done => (None, Some(("Close".into(), true))),
        };
        let status = match (&self.stage, self.started, self.finished) {
            (Stage::Running, Some(t), _) => format!("{} s - {}", t.elapsed().as_secs(), self.last_line.clone().unwrap_or_default()),
            (Stage::Done, _, Some(d)) => format!("Finished in {} s. Python is ready.", d.as_secs()),
            (Stage::Done, _, None) => "Python is ready.".into(),
            _ => String::new(),
        };
        let mut row = div()
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .child(div().flex_1().min_w_0().type_role(tk::TypeRole::UiSmall).text_color(theme::color(tk::ColorRole::Faint)).overflow_hidden().text_ellipsis().whitespace_nowrap().child(status));
        if let Some(label) = secondary {
            row = row.child(text_button("setup-later", label, false, true).border_1().border_color(theme::color(tk::ColorRole::Border)).on_click(cx.listener(|this, _, _, cx| this.close(cx))));
        }
        if let Some((label, enabled)) = primary {
            row = row.child(
                text_button("setup-primary", label, true, enabled)
                    .border_1()
                    .border_color(theme::color(tk::ColorRole::Accent))
                    .when(enabled, |b| b.on_click(cx.listener(|this, _, _, cx| this.primary(cx)))),
            );
        }
        row
    }

    /// Nothing to do: the environments that are ready, instead of an empty plan.
    fn ready_summary(&self, cx: &App) -> Div {
        let envs = self.bridge.read(cx).engine().map(|e| e.environments()).unwrap_or_default();
        let mut list = div().flex().flex_col().gap(theme::px_space(tk::Space::Xs)).child(div().type_role(tk::TypeRole::Ui).child("Python is set up. Every node can run."));
        for env in envs {
            let plugins: Vec<String> = env.plugins.iter().map(|p| p.name.clone()).collect();
            let torch = env.torch_index.as_deref().map(|s| format!("PyTorch {} build", graft_core::torch_set_label(s))).unwrap_or_else(|| "no PyTorch".into());
            let state = format!("{:?}", env.state);
            list = list.child(
                div()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::S))
                    .child(icon(Icon::Check, tk::Size::IconSmall, tk::ColorRole::Ok))
                    .child(div().flex_1().min_w_0().type_role(tk::TypeRole::UiSmallStrong).child(plugins.join(", ")))
                    .child(div().type_role(tk::TypeRole::Value).text_color(theme::color(tk::ColorRole::Muted)).child(format!("Python {} - {torch} - {state}", env.python_version))),
            );
        }
        list
    }

    fn body(&mut self, cx: &mut Context<Self>) -> Div {
        let mut steps = div().flex().flex_col();
        match &self.plan {
            Some(plan) if plan.is_ready() && self.started.is_none() => steps = steps.child(self.ready_summary(cx)),
            Some(plan) => {
                for step in plan.steps.iter().filter(|s| s.needed || s.key != StepKey::Uv) {
                    steps = steps.child(self.step_row(step));
                }
            }
            None => steps = steps.child(muted("Reading the plugins' lockfiles and measuring downloads...")),
        }
        let notes: Vec<String> = self.plan.as_ref().map(|p| p.notes.clone()).unwrap_or_default();
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::M))
            .child(self.header())
            .child(self.intro())
            .child(steps)
            .children(self.disk_line())
            .children(notes.into_iter().map(|n| div().type_role(tk::TypeRole::UiSmall).text_color(theme::color(tk::ColorRole::Faint)).child(n)))
            .children(self.failure_panel())
            .child(self.footer(cx))
    }
}

impl Render for SetupScreen {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if !self.open {
            self.was_open = false;
            return div().into_any_element();
        }
        if !self.was_open {
            let focus = self.focus.clone();
            cx.defer_in(window, move |_, window, cx| window.focus(&focus, cx));
        }
        self.was_open = true;
        let body = self.body(cx);
        div()
            .absolute()
            .inset_0()
            .child(
                modal("setup-screen", 2.6, body)
                    .key_context("Setup")
                    .track_focus(&self.focus)
                    .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                        match event.keystroke.key.as_str() {
                            "escape" => this.close(cx),
                            "enter" => this.primary(cx),
                            _ => {}
                        }
                        cx.stop_propagation();
                    })),
            )
            .into_any_element()
    }
}
