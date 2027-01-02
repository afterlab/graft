//! The resource card: GPU, VRAM and RAM, each with its value now and a thin chart of the last ten minutes, then
//! the models the workers hold as plain text. It only shows; the actions (unload, free VRAM, clear results)
//! are in the Models tab and the Run menu. It sits above the status bar, under the readings, and follows
//! them (hover to look, click to keep it open).

use gpui_kit::component::chart::AreaChart;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_engine::ResidentModel;
use graft_tokens::{self as tk, breakpoints::Breakpoint};

use super::gpu::Gpu;
use super::{Over, card_label, gib, size_text};
use crate::chrome;
use crate::shell::Shell;
use crate::theme::{self, StyledExt};

/// A young history spreads over at least this many points, so a few seconds of data stay a short curve.
const MIN_AXIS: usize = 60;

/// A point of a chart: how long ago it was read, and its value.
#[derive(Clone)]
struct Pt {
    ago: usize,
    v: f64,
}

fn points(series: &[f64]) -> Vec<Pt> {
    let n = series.len();
    series
        .iter()
        .enumerate()
        .map(|(i, v)| Pt {
            ago: n - 1 - i,
            v: *v,
        })
        .collect()
}

fn ago_text(ago: usize) -> SharedString {
    match ago {
        0 => "now".into(),
        s if s < 120 => format!("{s} s ago").into(),
        s => format!("{} min ago", s / 60).into(),
    }
}

fn percent(v: f64) -> String {
    format!("{v:.0} %")
}

fn bytes(v: f64) -> String {
    gib(v as u64)
}

/// One thin area chart on a fixed scale (0 to `max`): no grid, no axes, the newest point at the right of
/// what has been recorded.
fn chart(id: impl Into<ElementId>, series: &[f64], max: f64, fmt: fn(f64) -> String) -> Div {
    let line = theme::color(tk::ColorRole::Accent);
    div()
        .h(theme::px_size(tk::Size::MemoryChartHeight))
        .w_full()
        .child(
            AreaChart::new(points(series))
                .id(id)
                .x(|p: &Pt| ago_text(p.ago))
                .y(|p: &Pt| p.v)
                .y_domain(0.0, max)
                .point_count(series.len().max(MIN_AXIS))
                .linear()
                .stroke(line)
                .fill(line.opacity(0.14))
                .x_axis(false)
                .grid(false)
                .appear(false)
                .tooltip_title(|p: &Pt| ago_text(p.ago))
                .tooltip_value(move |_, _, v| fmt(v).into()),
        )
}

/// The block of one reading: its name, the value now, the peak, the chart.
fn block(
    name: impl Into<SharedString>,
    detail: Option<String>,
    now: String,
    peak: Option<String>,
    chart: Div,
) -> Div {
    let quiet = |t: String| {
        div()
            .type_role(tk::TypeRole::UiSmall)
            .text_color(theme::color(tk::ColorRole::Muted))
            .whitespace_nowrap()
            .child(t)
    };
    div()
        .flex()
        .flex_col()
        .gap(theme::px_space(tk::Space::Xs))
        .child(
            div()
                .flex()
                .items_baseline()
                .gap(theme::px_space(tk::Space::S))
                .child(
                    div()
                        .type_role(tk::TypeRole::Ui)
                        .text_color(theme::color(tk::ColorRole::Foreground))
                        .child(name.into()),
                )
                .children(detail.map(&quiet))
                .child(div().flex_1())
                .children(peak.map(|p| quiet(format!("peak {p}"))))
                .child(
                    div()
                        .type_role(tk::TypeRole::Value)
                        .text_color(theme::color(tk::ColorRole::Foreground))
                        .child(now),
                ),
        )
        .child(chart)
}

fn peak(series: &[f64]) -> f64 {
    series.iter().copied().fold(0.0, f64::max)
}

impl Shell {
    fn gpu_blocks(&self, ix: usize, g: &Gpu, several: bool) -> Vec<Div> {
        let h = &self.memory.history;
        let util = h.gpu_util(ix);
        let vram = h.vram_used(ix);
        let tag = if several {
            format!("GPU {ix}")
        } else {
            "GPU".into()
        };
        let power = g.power_w.map(|w| format!(" · {w} W")).unwrap_or_default();
        let gpu = block(
            tag,
            Some(g.name.clone()),
            percent(f64::from(g.util)),
            (!util.is_empty()).then(|| percent(peak(&util))),
            chart(("memory-gpu", ix), &util, 100.0, percent),
        )
        .child(
            div()
                .type_role(tk::TypeRole::UiSmall)
                .text_color(theme::color(tk::ColorRole::Muted))
                .child(format!("{}°C{power}", g.temp_c)),
        );
        let mem = block(
            "VRAM",
            Some(format!("of {}", card_label(g.vram_total))),
            gib(g.vram_used),
            (!vram.is_empty()).then(|| bytes(peak(&vram))),
            chart(("memory-vram", ix), &vram, g.vram_total as f64, bytes),
        );
        vec![gpu, mem]
    }

    /// The models the workers hold: name and size, and the state in words only when it matters.
    fn model_line(m: &ResidentModel) -> Div {
        let shown = m.label.rsplit('/').next().unwrap_or(&m.label).to_owned();
        let state = m.in_use.then_some("in use");
        div()
            .flex()
            .items_baseline()
            .gap(theme::px_space(tk::Space::S))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .truncate()
                    .type_role(tk::TypeRole::UiSmall)
                    .text_color(theme::color(tk::ColorRole::Foreground))
                    .child(shown),
            )
            .children(state.map(|s| {
                div()
                    .type_role(tk::TypeRole::UiSmall)
                    .text_color(theme::color(tk::ColorRole::Muted))
                    .child(s)
            }))
            .child(
                div()
                    .flex_none()
                    .whitespace_nowrap()
                    .type_role(tk::TypeRole::Value)
                    .text_color(theme::color(tk::ColorRole::Muted))
                    .child(size_text(m.bytes)),
            )
    }

    /// The card, when it is open: above the status bar, left edge under the segment (kept inside the window).
    pub(crate) fn memory_card(
        &self,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> Option<AnyElement> {
        if !self.memory.open() {
            return None;
        }
        let state = self.memory_state(cx);
        let width = theme::px_size(tk::Size::MemoryCardWidth);
        let gap = theme::px_space(tk::Space::S);
        let window_width = window.viewport_size().width;
        let anchor = self.memory.anchor.get();
        let left = anchor.left().min(window_width - width - gap).max(gap);

        let several = self.memory.gpu.len() > 1;
        let mut blocks: Vec<Div> = self
            .memory
            .gpu
            .iter()
            .enumerate()
            .flat_map(|(i, g)| self.gpu_blocks(i, g, several))
            .collect();
        if let Some(ram) = state.ram {
            let used = self.memory.history.ram_used();
            blocks.push(block(
                "RAM",
                Some(format!("of {}", gib(ram.total))),
                gib(ram.used),
                (!used.is_empty()).then(|| bytes(peak(&used))),
                chart("memory-ram", &used, ram.total as f64, bytes),
            ));
        }
        let mut models = state.models.clone();
        models.sort_by(|a, b| b.bytes.cmp(&a.bytes));
        let list = div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xxs))
            .child(
                div()
                    .type_role(tk::TypeRole::UiSmall)
                    .text_color(theme::color(tk::ColorRole::Faint))
                    .child("Loaded models"),
            )
            .children(if models.is_empty() {
                vec![
                    div()
                        .type_role(tk::TypeRole::UiSmall)
                        .text_color(theme::color(tk::ColorRole::Muted))
                        .child("None loaded"),
                ]
            } else {
                models.iter().map(Self::model_line).collect()
            });
        let narrow = self.breakpoint == Breakpoint::Narrow;
        Some(
            div()
                .id("memory-card")
                .child(crate::tip::popover("memory-card-mark"))
                .absolute()
                .bottom(chrome::status_bar_height())
                .left(left)
                .w(width)
                .max_w_full()
                .flex()
                .flex_col()
                .gap(theme::px_space(tk::Space::M))
                .p(theme::px_space(tk::Space::M))
                .rounded(theme::px_radius(tk::Radius::Medium))
                .border_1()
                .border_color(theme::color(tk::ColorRole::BorderHover))
                .bg(theme::color(tk::ColorRole::SurfaceRaised))
                .elevation(tk::Elevation::Popup)
                .text_color(theme::color(tk::ColorRole::Foreground))
                .occlude()
                .when(narrow, |d| d.left(gap))
                .on_hover(
                    cx.listener(|this, over: &bool, _, cx| {
                        this.memory_hover(Over::Card, *over, cx)
                    }),
                )
                .on_mouse_down_out(cx.listener(|this, _, _, cx| {
                    // A pinned card closes on a click anywhere else; the segment toggles it itself.
                    if this.memory.over_segment {
                        return;
                    }
                    this.memory_close(cx);
                }))
                .children(blocks)
                .child(list)
                .into_any_element(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::prelude::v1::test;

    #[test]
    fn points_count_back_from_now() {
        let p = points(&[1.0, 2.0, 3.0]);
        assert_eq!(p.iter().map(|p| p.ago).collect::<Vec<_>>(), vec![2, 1, 0]);
        assert!(points(&[]).is_empty());
    }

    #[test]
    fn age_reads_in_seconds_then_minutes() {
        assert_eq!(ago_text(0).as_ref(), "now");
        assert_eq!(ago_text(30).as_ref(), "30 s ago");
        assert_eq!(ago_text(300).as_ref(), "5 min ago");
    }

    #[test]
    fn peak_of_nothing_is_zero() {
        assert_eq!(peak(&[]), 0.0);
        assert_eq!(peak(&[3.0, 9.0, 4.0]), 9.0);
    }
}
