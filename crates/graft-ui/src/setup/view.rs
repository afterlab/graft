//! The setup screen's view: a title and one line, one row per step (name, size, status or progress),
//! the disk check in one line, a failure in one sentence, Details (notes, paths, uv's output, the
//! error detail) behind a toggle, and the buttons: Later and Set up, Hide while it runs, Done.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_core::{PlanStep, StepKey, StepState};
use graft_tokens as tk;

use super::{SetupScreen, Stage};
use crate::dialog::{Dialog, Width};
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt};
use crate::widgets::{chip, progress_bar, text_button};

/// Lines of the error detail Details shows.
const DETAIL_LINES: usize = 12;

/// Bytes as the plan shows them (decimal units, like download sites).
pub(crate) fn size(bytes: u64) -> String {
    let b = bytes as f64;
    if b >= 1e9 {
        format!("{:.1} GB", b / 1e9)
    } else if b >= 1e6 {
        format!("{:.0} MB", b / 1e6)
    } else if b >= 1e3 {
        format!("{:.0} kB", b / 1e3)
    } else {
        format!("{bytes} B")
    }
}

/// One line that ends in an ellipsis instead of wrapping.
fn clipped(text: impl Into<SharedString>) -> Div {
    div()
        .min_w_0()
        .overflow_hidden()
        .text_ellipsis()
        .whitespace_nowrap()
        .child(text.into())
}

fn small(text: impl Into<SharedString>, ink: tk::ColorRole) -> Div {
    clipped(text)
        .type_role(tk::TypeRole::UiSmall)
        .text_color(theme::color(ink))
}

/// The step's short name: no descriptions, no paths.
fn step_name(step: &PlanStep) -> String {
    match step.key {
        StepKey::Uv => "Installer (uv)".into(),
        StepKey::Python => step
            .title
            .split(" (")
            .next()
            .unwrap_or("Python")
            .to_string(),
        StepKey::Torch => "PyTorch".into(),
        StepKey::Packages => "Plugin packages".into(),
        StepKey::Install => "Install".into(),
    }
}

fn disk_text(download: u64, needed: u64, free: Option<u64>, ok: bool) -> String {
    let uses = match download {
        0 => format!("Uses {} on the disk", size(needed)),
        bytes => format!(
            "Downloads {}, uses {} on the disk",
            size(bytes),
            size(needed)
        ),
    };
    match free {
        Some(free) if ok => format!("{uses} ({} free)", size(free)),
        Some(free) => format!("{uses}, but only {} are free", size(free)),
        None => uses,
    }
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
        let total = if view.total > 0 {
            view.total
        } else {
            step.bytes
        };
        let approx = if view.exact && step.exact { "" } else { "~" };
        let (value, value_ink) = match view.state {
            StepState::Skipped => ("Already here".to_string(), tk::ColorRole::Faint),
            StepState::Failed => ("Failed".to_string(), tk::ColorRole::Error),
            StepState::Running if total > 0 => (
                format!("{} / {approx}{}", size(view.done.min(total)), size(total)),
                tk::ColorRole::Muted,
            ),
            StepState::Running => ("Working".to_string(), tk::ColorRole::Accent),
            StepState::Done if total > 0 && step.key != StepKey::Install => {
                (size(total), tk::ColorRole::Muted)
            }
            StepState::Done => ("Done".to_string(), tk::ColorRole::Muted),
            StepState::Waiting if total > 0 => {
                (format!("{approx}{}", size(total)), tk::ColorRole::Muted)
            }
            StepState::Waiting => (String::new(), tk::ColorRole::Muted),
        };
        let fraction = if total > 0 {
            view.done.min(total) as f32 / total as f32
        } else {
            0.0
        };
        let strong = !matches!(view.state, StepState::Skipped);
        div()
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .py(theme::px_space(tk::Space::Xs))
            .child(
                div()
                    .flex_none()
                    .child(icon(glyph, tk::Size::IconSmall, ink)),
            )
            .child(
                clipped(step_name(step))
                    .flex_1()
                    .type_role(tk::TypeRole::UiSmallStrong)
                    .text_color(theme::color(if strong {
                        tk::ColorRole::Foreground
                    } else {
                        tk::ColorRole::Muted
                    })),
            )
            .when(view.state == StepState::Running, |row| {
                row.child(
                    div()
                        .flex_none()
                        .w(theme::px_size(tk::Size::SetupProgressWidth))
                        .child(progress_bar(fraction, tk::ColorRole::Accent)),
                )
            })
            .child(
                div()
                    .flex_none()
                    .whitespace_nowrap()
                    .type_role(tk::TypeRole::Value)
                    .text_color(theme::color(value_ink))
                    .child(value),
            )
    }

    /// Which PyTorch build this computer gets, and why.
    fn build_line(&self) -> Option<Div> {
        let plan = self.plan.as_ref().filter(|p| !p.is_ready())?;
        let build = plan.build.clone().filter(|_| self.stage != Stage::Done)?;
        let glyph = icon(Icon::Info, tk::Size::IconSmall, tk::ColorRole::Faint);
        let text = div()
            .flex_1()
            .min_w_0()
            .type_role(tk::TypeRole::UiSmall)
            .text_color(theme::color(tk::ColorRole::Muted))
            .child(build);
        let row = div().flex().gap(theme::px_space(tk::Space::S));
        Some(row.child(div().flex_none().child(glyph)).child(text))
    }

    /// "Downloads 953 MB, uses 5.8 GB on the disk (72 GB free)"; the path is in Details.
    fn disk_line(&self) -> Option<Div> {
        let plan = self.plan.as_ref()?;
        if plan.is_ready() || matches!(self.stage, Stage::Done) {
            return None;
        }
        let ok = plan.disk_ok();
        let text = disk_text(plan.download_bytes, plan.disk_needed, plan.disk_free, ok);
        Some(
            div()
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
                .child(div().flex_none().child(icon(
                    if ok { Icon::Info } else { Icon::Warning },
                    tk::Size::IconSmall,
                    if ok {
                        tk::ColorRole::Faint
                    } else {
                        tk::ColorRole::Error
                    },
                )))
                .child(
                    small(
                        text,
                        if ok {
                            tk::ColorRole::Muted
                        } else {
                            tk::ColorRole::Error
                        },
                    )
                    .flex_1(),
                ),
        )
    }

    /// Warnings the user should read before pressing Set up: why the CPU build, the Windows system
    /// memory fallback.
    fn warning_lines(&self) -> Vec<Div> {
        let Some(plan) = self.plan.as_ref().filter(|_| self.stage != Stage::Done) else {
            return Vec::new();
        };
        plan.warnings
            .iter()
            .map(|w| {
                div()
                    .flex()
                    .gap(theme::px_space(tk::Space::S))
                    .child(div().flex_none().child(icon(
                        Icon::Warning,
                        tk::Size::IconSmall,
                        tk::ColorRole::Warn,
                    )))
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .type_role(tk::TypeRole::UiSmall)
                            .text_color(theme::color(tk::ColorRole::Muted))
                            .child(w.clone()),
                    )
            })
            .collect()
    }

    /// The ffmpeg offer: a button where Graft can download it (Windows), else the install command.
    fn ffmpeg_offer(&self, cx: &mut Context<Self>) -> Option<Div> {
        use super::FfmpegState::*;
        let offer = self.plan.as_ref()?.ffmpeg.clone()?;
        let (text, ink) = match &self.ffmpeg {
            Installed => ("ffmpeg installed".to_string(), tk::ColorRole::Ok),
            Downloading => ("Downloading ffmpeg…".to_string(), tk::ColorRole::Accent),
            Failed(why) => (
                format!("ffmpeg download failed: {why}"),
                tk::ColorRole::Error,
            ),
            Offered => (
                format!(
                    "ffmpeg is not installed; video and audio nodes need it. {}",
                    offer.hint
                ),
                tk::ColorRole::Muted,
            ),
        };
        let can_click = offer.downloadable && matches!(self.ffmpeg, Offered | Failed(_));
        Some(
            div()
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
                .child(div().flex_none().child(icon(
                    if self.ffmpeg == Installed {
                        Icon::Check
                    } else {
                        Icon::Info
                    },
                    tk::Size::IconSmall,
                    ink,
                )))
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .type_role(tk::TypeRole::UiSmall)
                        .text_color(theme::color(ink))
                        .child(text),
                )
                .when(can_click, |row| {
                    row.child(
                        text_button(
                            "setup-ffmpeg",
                            format!("Download ffmpeg ({})", size(offer.bytes)),
                            false,
                            true,
                        )
                        .flex_none()
                        .border_1()
                        .border_color(theme::color(tk::ColorRole::Border))
                        .on_click(cx.listener(|this, _, _, cx| this.install_ffmpeg(cx))),
                    )
                }),
        )
    }

    /// A failure: one sentence and its cause in one line (uv's root cause, the HTTP status, the
    /// step's exit code). What to do and the full technical detail are in Details.
    fn failure_line(&self) -> Option<Div> {
        let Stage::Failed(f) = &self.stage else {
            return None;
        };
        let reason = f.reason();
        let sentence = if f.title.ends_with('.') {
            f.title.clone()
        } else {
            format!("{}.", f.title)
        };
        Some(
            div()
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
                .child(div().flex_none().child(icon(
                    Icon::ErrorCircle,
                    tk::Size::IconSmall,
                    tk::ColorRole::Error,
                )))
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .flex()
                        .flex_col()
                        .child(
                            clipped(sentence)
                                .type_role(tk::TypeRole::UiSmallStrong)
                                .text_color(theme::color(tk::ColorRole::Error)),
                        )
                        .when(!reason.is_empty(), |d| {
                            d.child(
                                div()
                                    .min_w_0()
                                    .type_role(tk::TypeRole::UiSmall)
                                    .text_color(theme::color(tk::ColorRole::Muted))
                                    .child(reason),
                            )
                        }),
                ),
        )
    }

    fn header(&self) -> Div {
        let (label, ink) = match &self.stage {
            Stage::Planning => ("Checking".to_string(), tk::ColorRole::Muted),
            Stage::Ready => ("Not set up".to_string(), tk::ColorRole::Warn),
            Stage::Running => (
                format!("{:.0}%", self.fraction() * 100.0),
                tk::ColorRole::Accent,
            ),
            Stage::Done => ("Ready".to_string(), tk::ColorRole::Ok),
            Stage::Failed(_) => ("Stopped".to_string(), tk::ColorRole::Error),
        };
        let line = if self.requests.is_empty() && self.going.is_empty() {
            "Graft installs its own Python. Nothing on your system changes."
        } else {
            "Your workflow needs it. Graft installs its own Python; nothing on your system changes."
        };
        div()
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .text_color(theme::color(tk::ColorRole::Muted))
                    .child(line),
            )
            .child(chip(label, ink).flex_none())
    }

    /// Notes, paths, uv's last line and the error detail: wrapped or clipped, scrolled when long.
    fn details_panel(&self) -> Option<Stateful<Div>> {
        if !self.details {
            return None;
        }
        let mut lines: Vec<Div> = Vec::new();
        if let Stage::Failed(f) = &self.stage {
            lines.push(div().type_role(tk::TypeRole::UiSmall).child(f.hint.clone()));
            let detail: Vec<&str> = f
                .detail
                .lines()
                .map(str::trim_end)
                .filter(|l| !l.trim().is_empty())
                .collect();
            for l in &detail[detail.len().saturating_sub(DETAIL_LINES)..] {
                lines.push(
                    clipped(l.to_string())
                        .type_role(tk::TypeRole::Value)
                        .text_color(theme::color(tk::ColorRole::Faint)),
                );
            }
        }
        if let Some(line) = self
            .last_line
            .clone()
            .filter(|_| self.stage == Stage::Running)
        {
            lines.push(small(line, tk::ColorRole::Faint));
        }
        let done = self.stage == Stage::Done;
        if done {
            for env in &self.env_lines {
                lines.push(small(env.clone(), tk::ColorRole::Muted));
            }
        }
        if let Some(plan) = &self.plan {
            for note in &plan.notes {
                lines.push(
                    div()
                        .type_role(tk::TypeRole::UiSmall)
                        .text_color(theme::color(tk::ColorRole::Muted))
                        .child(note.clone()),
                );
            }
            for step in plan
                .steps
                .iter()
                .filter(|s| s.needed && !s.detail.is_empty() && !done)
            {
                lines.push(small(
                    format!("{}: {}", step_name(step), step.detail),
                    tk::ColorRole::Muted,
                ));
            }
            lines.push(small(
                format!("Folder: {}", plan.disk_path.display()),
                tk::ColorRole::Muted,
            ));
        }
        Some(
            div()
                .id("setup-details")
                .flex()
                .flex_col()
                .gap(theme::px_space(tk::Space::Xxs))
                .max_h(theme::px_size(tk::Size::SetupDetailsMaxHeight))
                .min_h_0()
                .overflow_y_scroll()
                .p(theme::px_space(tk::Space::S))
                .rounded(theme::px_radius(tk::Radius::Medium))
                .bg(theme::color(tk::ColorRole::SurfaceSunken))
                // Lines keep their height; the panel scrolls instead.
                .children(lines.into_iter().map(|line| line.flex_none())),
        )
    }

    fn details_toggle(&self, cx: &mut Context<Self>) -> Stateful<Div> {
        div()
            .id("setup-details-toggle")
            .role(Role::Button)
            .aria_label("Details")
            .aria_expanded(self.details)
            .tab_index(0)
            .rounded(theme::px_radius(tk::Radius::Small))
            .border_1()
            .border_color(transparent_black())
            .focus_visible(|d| d.border_color(theme::color(tk::ColorRole::AccentHover)))
            .flex()
            .flex_none()
            .items_center()
            .gap(theme::px_space(tk::Space::Xxs))
            .cursor_pointer()
            .text_color(theme::color(tk::ColorRole::Muted))
            .hover(|d| d.text_color(theme::color(tk::ColorRole::Foreground)))
            .child(icon(
                if self.details {
                    Icon::CaretDown
                } else {
                    Icon::CaretRight
                },
                tk::Size::IconSmall,
                tk::ColorRole::Muted,
            ))
            .child(div().type_role(tk::TypeRole::UiSmall).child("Details"))
            .on_click(cx.listener(|this, _, _, cx| {
                this.details = !this.details;
                cx.notify();
            }))
            .on_key_down(cx.listener(|this, e: &KeyDownEvent, _, cx| {
                this.details = match crate::rows::turn(&e.keystroke.key, Some(this.details)) {
                    Some(crate::rows::Turn::Open) => true,
                    Some(crate::rows::Turn::Close) => false,
                    _ => return,
                };
                cx.stop_propagation();
                cx.notify();
            }))
    }

    fn dialog(&mut self, held: &crate::dialog::Held, cx: &mut Context<Self>) -> Dialog {
        let total = self.plan.as_ref().map_or(0, |p| p.download_bytes);
        let set_up = if total > 0 {
            format!("Set up ({})", size(total))
        } else {
            "Set up".to_string()
        };
        // What closes it, and what goes on (none: closing is all there is to do).
        let (close, main): (&str, Option<(String, bool)>) = match &self.stage {
            Stage::Planning => ("Later", Some(("Set up".into(), false))),
            Stage::Ready => (
                "Later",
                Some((set_up, self.plan.as_ref().is_none_or(|p| p.disk_ok()))),
            ),
            Stage::Running => ("Hide", None),
            Stage::Failed(_) => ("Later", Some(("Retry".into(), true))),
            Stage::Done => ("Done", None),
        };
        let status = match (&self.stage, self.started, self.finished) {
            (Stage::Running, Some(t), _) => format!("{} s", t.elapsed().as_secs()),
            (Stage::Done, _, Some(d)) => format!("Done in {} s", d.as_secs()),
            _ => String::new(),
        };
        let mut steps = div().flex().flex_col();
        match &self.plan {
            Some(plan) => {
                for step in plan
                    .steps
                    .iter()
                    .filter(|s| s.needed || s.key != StepKey::Uv)
                {
                    steps = steps.child(self.step_row(step));
                }
            }
            None => steps = steps.child(small("Checking what is needed…", tk::ColorRole::Muted)),
        }
        let aside = div()
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .child(
                clipped(status)
                    .flex_1()
                    .type_role(tk::TypeRole::Value)
                    .text_color(theme::color(tk::ColorRole::Faint)),
            );
        let dialog = Dialog::new("setup-screen", "Python setup", held)
            .width(Width::Medium)
            // Enter sets up as soon as the check is done.
            .first(held.frame())
            .child(self.header())
            .child(steps)
            .children(self.warning_lines())
            .children(self.build_line())
            .children(self.disk_line())
            .children(self.ffmpeg_offer(cx))
            .children(self.failure_line())
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(theme::px_space(tk::Space::Xs))
                    .child(div().flex().child(self.details_toggle(cx)))
                    .children(
                        self.details_panel()
                            .map(|panel| crate::rows::inside_of(Pixels::ZERO, 1, panel)),
                    ),
            )
            .aside(aside)
            .cancel(close, cx.listener(|this, _: &(), _, cx| this.close(cx)));
        match main {
            Some((label, enabled)) => dialog.main(
                label,
                enabled,
                cx.listener(|this, _: &(), _, cx| this.primary(cx)),
            ),
            None => dialog,
        }
    }
}

impl Render for SetupScreen {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        match self.held.open(self.open, window, cx) {
            Some(held) => div()
                .absolute()
                .inset_0()
                .child(self.dialog(&held, cx))
                .into_any_element(),
            None => div().into_any_element(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::disk_text;

    #[test]
    fn what_is_downloaded_and_what_stays_on_the_disk_are_told_apart() {
        let text = |free, ok| disk_text(953_000_000, 5_800_000_000, free, ok);
        assert_eq!(
            text(Some(72_000_000_000), true),
            "Downloads 953 MB, uses 5.8 GB on the disk (72.0 GB free)"
        );
        assert_eq!(
            text(Some(2_000_000_000), false),
            "Downloads 953 MB, uses 5.8 GB on the disk, but only 2.0 GB are free"
        );
        assert_eq!(
            disk_text(0, 1_000_000_000, None, true),
            "Uses 1.0 GB on the disk"
        );
    }
}
